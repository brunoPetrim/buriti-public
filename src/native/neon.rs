//! Kernels NEON (ARM64) do produto linha de pesos × ativação int8.
//!
//! Cobrem os formatos do catálogo: Q8_0, Q4_0, Q5_0, Q4_K e Q6_K (os demais seguem no caminho
//! genérico). Usam só NEON básico (`vmull_s8` + `vpadalq_s16`), presente em todo ARMv8; a
//! instrução `sdot` (dotprod) ainda não é usada.
//!
//! **Como foi validado sem hardware ARM:** em testes fora do ARM, as instruções vêm de
//! `neon_emu.rs` (emulação em software), então a lógica daqui (índices, deslocamentos, ordem das
//! lanes) é executada e comparada com a referência em float. A velocidade só dá para medir em ARM
//! de verdade. E em ARM de verdade, `self_test()` roda no primeiro uso e compara cada kernel com o
//! caminho genérico; se algo divergir, o motor volta ao caminho genérico (mais lento, mas correto).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
use super::neon_emu::*;

use super::{f16_at, scale_min_k4, Act, Dtype};

/// 16 produtos int8 × int8 somados em 4 acumuladores int32.
#[inline(always)]
unsafe fn dot16(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_high_s8(a, b);
    vpadalq_s16(vpadalq_s16(acc, lo), hi)
}

/// Produto de 32 pesos (2 vetores de 16, já int8) por 32 ativações.
#[inline(always)]
unsafe fn dot32(w0: int8x16_t, w1: int8x16_t, x: *const i8) -> int32x4_t {
    dot16(dot16(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)))
}

pub unsafe fn dot_q8_0(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 34;
    assert!(a.q.len() >= nb * 32 && a.d.len() >= nb);
    let mut acc = vdupq_n_f32(0.0);
    for (i, blk) in row.chunks_exact(34).enumerate() {
        let p = blk.as_ptr().add(2) as *const i8;
        let s = dot32(vld1q_s8(p), vld1q_s8(p.add(16)), a.q.as_ptr().add(i * 32));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16_at(blk, 0) * a.d[i]);
    }
    vaddvq_f32(acc)
}

pub unsafe fn dot_q4_0(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 18;
    assert!(a.q.len() >= nb * 32 && a.d.len() >= nb);
    let (m, eight) = (vdupq_n_u8(0x0F), vdupq_n_s8(8));
    let mut acc = vdupq_n_f32(0.0);
    for (i, blk) in row.chunks_exact(18).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(2));
        // pesos 0..15 = nibbles baixos, 16..31 = nibbles altos (menos 8)
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, m)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs)), eight);
        let s = dot32(lo, hi, a.q.as_ptr().add(i * 32));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16_at(blk, 0) * a.d[i]);
    }
    vaddvq_f32(acc)
}

/// 16 bits (2 bytes) → 16 lanes: 0xFF onde o bit é 1 (lane i testa o bit i).
#[inline(always)]
unsafe fn bits16(b0: u8, b1: u8) -> uint8x16_t {
    const MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    vtstq_u8(vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1)), vld1q_u8(MASK.as_ptr()))
}

pub unsafe fn dot_q5_0(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 22;
    assert!(a.q.len() >= nb * 32 && a.d.len() >= nb);
    let (m, ten, sixteen) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x10), vdupq_n_s8(16));
    let mut acc = vdupq_n_f32(0.0);
    for (i, blk) in row.chunks_exact(22).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(6));
        // o 5º bit do peso j está no bit j de qh (bytes 2..6 do bloco): 0..15 nos bytes 2,3; 16..31 nos 4,5
        let h0 = vandq_u8(bits16(blk[2], blk[3]), ten);
        let h1 = vandq_u8(bits16(blk[4], blk[5]), ten);
        let lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m), h0)), sixteen);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(qs), h1)), sixteen);
        let s = dot32(lo, hi, a.q.as_ptr().add(i * 32));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16_at(blk, 0) * a.d[i]);
    }
    vaddvq_f32(acc)
}

/// Q4_1 (20 bytes per block: d f16, m f16, 16 bytes of nibbles; value = d*q + m, q in 0..15) for
/// N activations at once (N = 1, 4, 8). Weights are unpacked once per block and reused by the N
/// activations. Per activation: `d*sum(q*x)` goes into a vector accumulator (one fused
/// multiply-add per block) and the min term `(m*dx)*sum(x)` into a separate scalar accumulator
/// that is added at the very end, in the same order as the AVX2 macro `kernel32m!`. Every
/// activation follows exactly the same operations whatever N is, so x1/x4/x8 are bit-identical.
pub unsafe fn dot_q4_1_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 20;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 32 && a[k].d.len() >= nb && a[k].bsums.len() >= nb * 2);
    }
    let m = vdupq_n_u8(0x0F);
    let mut acc = [vdupq_n_f32(0.0); N];
    let mut acc_m = [0f32; N];
    for (i, blk) in row.chunks_exact(20).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(4));
        // weights 0..15 = low nibbles, 16..31 = high nibbles (unsigned 0..15, fit in int8)
        let lo = vreinterpretq_s8_u8(vandq_u8(qs, m));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs));
        let (dw, mw) = (f16_at(blk, 0), f16_at(blk, 2));
        for k in 0..N {
            let s = dot32(lo, hi, a[k].q.as_ptr().add(i * 32));
            acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * a[k].d[i]);
            acc_m[k] += (mw * a[k].d[i]) * (a[k].bsums[2 * i] as i32 + a[k].bsums[2 * i + 1] as i32) as f32;
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]) + acc_m[k];
    }
    out
}

/// MXFP4 (17 bytes per block: E8M0 scale, 16 bytes of E2M1 nibbles) for N activations at once (N = 1, 4, 8), the same
/// shape as `dot_q4_1_n`: weights unpacked once per block through a 16-entry byte table (`vqtbl1q_s8`), the same
/// operations per activation whatever N is, so x1/x4/x8 are bit-identical.
pub unsafe fn dot_mxfp4_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 17;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 32 && a[k].d.len() >= nb);
    }
    let (m, table) = (vdupq_n_u8(0x0F), vld1q_s8(crate::native::mxfp4::KVALUES_MXFP4.as_ptr()));
    let mut acc = [vdupq_n_f32(0.0); N];
    for (i, blk) in row.chunks_exact(17).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(1));
        // weights 0..15 = low nibbles, 16..31 = high nibbles
        let lo = vqtbl1q_s8(table, vandq_u8(qs, m));
        let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(qs));
        let dw = crate::native::mxfp4::e8m0_half(blk[0]);
        for k in 0..N {
            let s = dot32(lo, hi, a[k].q.as_ptr().add(i * 32));
            acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * a[k].d[i]);
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]);
    }
    out
}

/// Q2_K (84 bytes: 16 scale/min bytes, 64 bytes of 2-bit weights, `d` f16 at 80, `dmin` f16 at 82) for N activations at
/// once (N = 1, 4, 8). The 16 groups of 16 weights are unpacked once per block and reused by the N activations. The
/// integer sums are exact and the float step is the one of the scalar kernel (`quant_ik::dot_scalar`), so the result is
/// bit-identical to it for any N (the self-test and the tests require `==`).
pub unsafe fn dot_q2k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 84;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 256 && a[k].d.len() >= nb && a[k].bsums.len() >= nb * 16);
    }
    let m3 = vdupq_n_u8(3);
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(84).enumerate() {
        let (d, dmin) = (f16_at(blk, 80), f16_at(blk, 82));
        // group g = 16 weights: chunk c = g / 2 of 32, half g % 2; the 2-bit field (c % 4) of a 32-byte row (c / 4)
        let mut w = [vdupq_n_s8(0); 16];
        for g in 0..16 {
            let q = vld1q_u8(blk.as_ptr().add(16 + 32 * (g / 8) + 16 * (g % 2)));
            let f = match (g / 2) % 4 {
                0 => q,
                1 => vshrq_n_u8::<2>(q),
                2 => vshrq_n_u8::<4>(q),
                _ => vshrq_n_u8::<6>(q),
            };
            w[g] = vreinterpretq_s8_u8(vandq_u8(f, m3));
        }
        for k in 0..N {
            let xq = a[k].q.as_ptr().add(i * 256);
            let bs = &a[k].bsums[i * 16..i * 16 + 16];
            let mut sumi = vdupq_n_s32(0);
            let mut summ = 0i32;
            for g in 0..16 {
                let s = dot16(vdupq_n_s32(0), w[g], vld1q_s8(xq.add(16 * g)));
                sumi = vmlaq_n_s32(sumi, s, (blk[g] & 0xF) as i32);
                summ += (blk[g] >> 4) as i32 * bs[g] as i32;
            }
            acc[k] += a[k].d[i] * (d * vaddvq_s32(sumi) as f32 - dmin * summ as f32);
        }
    }
    acc
}

/// Q3_K (110 bytes: 32 bytes of high bits, 64 bytes of 2-bit weights, 12 bytes of scales, `d` f16 at 108) for N
/// activations at once; same structure and the same bit-identity requirement as `dot_q2k_n`. The weight is
/// `low2 + 4 * highbit - 4`.
pub unsafe fn dot_q3k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 110;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 256 && a[k].d.len() >= nb);
    }
    let (m3, four_u, four_s) = (vdupq_n_u8(3), vdupq_n_u8(4), vdupq_n_s8(4));
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(110).enumerate() {
        let d = f16_at(blk, 108);
        let sc = crate::native::quant_ik::q3k_scales(&blk[96..108]);
        let mut w = [vdupq_n_s8(0); 16];
        for g in 0..16 {
            let c = g / 2;
            let q = vld1q_u8(blk.as_ptr().add(32 + 32 * (c / 4) + 16 * (g % 2)));
            let f = match c % 4 {
                0 => q,
                1 => vshrq_n_u8::<2>(q),
                2 => vshrq_n_u8::<4>(q),
                _ => vshrq_n_u8::<6>(q),
            };
            let low = vandq_u8(f, m3);
            // bit c of the 32 high-bit bytes (this half): 0xFF where set, then 4 where set (low <= 3: no overlap)
            let set = vtstq_u8(vld1q_u8(blk.as_ptr().add(16 * (g % 2))), vdupq_n_u8(1 << c));
            w[g] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(low, vandq_u8(set, four_u))), four_s);
        }
        for k in 0..N {
            let xq = a[k].q.as_ptr().add(i * 256);
            let mut sumi = vdupq_n_s32(0);
            for g in 0..16 {
                let s = dot16(vdupq_n_s32(0), w[g], vld1q_s8(xq.add(16 * g)));
                sumi = vmlaq_n_s32(sumi, s, sc[g] as i32);
            }
            // the scalar kernel computes `d * sum - 0.0 * 0` here; `x - 0.0 == x` for every float, so it is `d * sum`
            acc[k] += a[k].d[i] * (d * vaddvq_s32(sumi) as f32);
        }
    }
    acc
}

/// Q2_K / Q3_K batch dispatcher (N = 1, 4, 8).
pub unsafe fn dot_ik_n<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::Q2K => dot_q2k_n::<N>(row, a),
        Dtype::Q3K => dot_q3k_n::<N>(row, a),
        _ => unreachable!("sem kernel NEON para {dtype:?}"),
    }
}

pub unsafe fn dot_q4k(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 144;
    assert!(a.q.len() >= nb * 256 && a.d.len() >= nb && a.bsums.len() >= nb * 16);
    let m4 = vdupq_n_u8(0x0F);
    let mut acc = 0f32;
    for (i, blk) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let xq = a.q.as_ptr().add(i * 256);
        let bs = &a.bsums[i * 16..i * 16 + 16];
        let mut sumi = vdupq_n_s32(0);
        let mut sum_m = 0i32;
        for g in 0..8 {
            // grupo g: 32 pesos de 4 bits; os pares de grupos (2j, 2j+1) dividem os mesmos 32 bytes
            let q = qs.add((g / 2) * 32);
            let (q0, q1) = (vld1q_u8(q), vld1q_u8(q.add(16)));
            let (w0, w1) = if g % 2 == 0 {
                (vandq_u8(q0, m4), vandq_u8(q1, m4))
            } else {
                (vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1))
            };
            let s = dot32(vreinterpretq_s8_u8(w0), vreinterpretq_s8_u8(w1), xq.add(g * 32));
            let (sc, mn) = scale_min_k4(g, scales);
            sumi = vmlaq_n_s32(sumi, s, sc);
            sum_m += mn * (bs[2 * g] as i32 + bs[2 * g + 1] as i32);
        }
        acc += a.d[i] * (d * vaddvq_s32(sumi) as f32 - dmin * sum_m as f32);
    }
    acc
}

pub unsafe fn dot_q6k(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 210;
    assert!(a.q.len() >= nb * 256 && a.d.len() >= nb);
    let (m4, m3, c32) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x03), vdupq_n_s8(32));
    let mut acc = 0f32;
    for (i, blk) in row.chunks_exact(210).enumerate() {
        let d = f16_at(blk, 208);
        let mut sumi = vdupq_n_s32(0);
        for n in 0..2 {
            let ql = blk.as_ptr().add(n * 64);
            let qh = blk.as_ptr().add(128 + n * 32);
            let sc = &blk[192 + n * 8..192 + n * 8 + 8];
            let x = a.q.as_ptr().add(i * 256 + n * 128);
            for half in 0..2 {
                // elementos l = half*16 .. half*16+16 de cada uma das 4 "partes" de 32
                let ql_a = vld1q_u8(ql.add(half * 16));
                let ql_b = vld1q_u8(ql.add(32 + half * 16));
                let qhv = vld1q_u8(qh.add(half * 16));
                let hi2 = |v: uint8x16_t| vshlq_n_u8::<4>(vandq_u8(v, m3));
                let q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_a, m4), hi2(qhv))), c32);
                let q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_b, m4), hi2(vshrq_n_u8::<2>(qhv)))), c32);
                let q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql_a), hi2(vshrq_n_u8::<4>(qhv)))), c32);
                let q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql_b), hi2(vshrq_n_u8::<6>(qhv)))), c32);
                let xo = x.add(half * 16);
                let s0 = dot16(vdupq_n_s32(0), q1, vld1q_s8(xo));
                let s1 = dot16(vdupq_n_s32(0), q2, vld1q_s8(xo.add(32)));
                let s2 = dot16(vdupq_n_s32(0), q3, vld1q_s8(xo.add(64)));
                let s3 = dot16(vdupq_n_s32(0), q4, vld1q_s8(xo.add(96)));
                sumi = vmlaq_n_s32(sumi, s0, sc[half] as i8 as i32);
                sumi = vmlaq_n_s32(sumi, s1, sc[half + 2] as i8 as i32);
                sumi = vmlaq_n_s32(sumi, s2, sc[half + 4] as i8 as i32);
                sumi = vmlaq_n_s32(sumi, s3, sc[half + 6] as i8 as i32);
            }
        }
        acc += d * a.d[i] * vaddvq_s32(sumi) as f32;
    }
    acc
}

/// Formatos que têm kernel NEON.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn supports(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Q8_0 | Dtype::Q4_0 | Dtype::Q5_0 | Dtype::Q4K | Dtype::Q6K | Dtype::Q4_1 | Dtype::MXFP4)
}

/// Batched (N = 1, 4, 8) kernel of the formats that have one: Q4_1 and MXFP4.
pub unsafe fn dot_n<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::MXFP4 => dot_mxfp4_n::<N>(row, a),
        _ => dot_q4_1_n::<N>(row, a),
    }
}

/// Despacha para o kernel NEON do formato (só chamar se `supports(dtype)`).
pub unsafe fn dot(dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    match dtype {
        Dtype::Q8_0 => dot_q8_0(row, a),
        Dtype::Q4_0 => dot_q4_0(row, a),
        Dtype::Q5_0 => dot_q5_0(row, a),
        Dtype::Q4K => dot_q4k(row, a),
        Dtype::Q6K => dot_q6k(row, a),
        Dtype::Q4_1 => dot_q4_1_n::<1>(row, [a])[0],
        Dtype::MXFP4 => dot_mxfp4_n::<1>(row, [a])[0],
        _ => unreachable!("sem kernel NEON para {dtype:?}"),
    }
}

/// Linha de pesos aleatória (com escalas f16 finitas) e ativação quantizada correspondente.
fn sample(dtype: Dtype, nblocks: usize, seed: u64) -> (Vec<u8>, Act, Vec<f32>) {
    let (be, bb) = dtype.block();
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut row: Vec<u8> = (0..nblocks * bb).map(|_| (next() & 0xFF) as u8).collect();
    let d_offsets: &[usize] = match dtype {
        Dtype::Q4K | Dtype::Q4_1 => &[0, 2],
        Dtype::MXFP4 => &[],
        Dtype::Q6K => &[208],
        Dtype::Q2K => &[80, 82],
        Dtype::Q3K => &[108],
        _ => &[0],
    };
    for b in 0..nblocks {
        for &o in d_offsets {
            row[b * bb + o] = 0x00;
            row[b * bb + o + 1] = 0x28; // f16 0x2800 = 0.03125
        }
    }
    if dtype == Dtype::MXFP4 {
        for b in 0..nblocks {
            row[b * bb] = 118 + (next() % 8) as u8; // E8M0 scale around 2^-9 .. 2^-2 (finite, ordinary)
        }
    }
    let x: Vec<f32> = (0..nblocks * be).map(|_| (next() % 20001) as f32 / 10000.0 - 1.0).collect();
    let act = Act::new(dtype, &x).expect("formato quantizado");
    (row, act, x)
}

/// Compara cada kernel NEON com o caminho genérico em dados aleatórios. Em ARM, roda uma vez no
/// primeiro uso: se algum divergir, o motor usa o caminho genérico em vez do NEON.
pub fn self_test() -> bool {
    self_test_with(|_, v| v)
}

/// `self_test` with a hook applied to every NEON result (tests use it to simulate a broken
/// kernel and prove that the self-test notices; production passes the identity).
fn self_test_with(tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    use crate::native::quant::dequant_row;
    for dtype in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K, Dtype::Q4_1, Dtype::MXFP4] {
        for seed in 1..=4u64 {
            let (row, act, x) = sample(dtype, 6, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let want = super::dot_row_q_impl(dtype, &row, &act);
            // SAFETY: ARM64 sempre tem NEON; em testes fora do ARM as instruções são emuladas.
            let got = tamper(dtype, unsafe { dot(dtype, &row, &act) });
            let mut w = vec![0f32; x.len()];
            dequant_row(dtype, &row, &mut w);
            let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            if !got.is_finite() || (got - want).abs() > 1e-4 * scale + 1e-6 {
                return false;
            }
        }
    }
    // Q4_1 batched kernels (x4, x8) must be strictly equal to the single-activation one.
    for (bdt, seed) in [Dtype::Q4_1, Dtype::MXFP4].into_iter().flat_map(|d| (1..=2u64).map(move |s| (d, s))) {
        let seed = seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let (row, a0, _) = sample(bdt, 6, seed);
        let acts: Vec<Act> = (0..8).map(|k| sample(bdt, 6, seed ^ (k + 1)).1).collect();
        let r8 = [&acts[0], &acts[1], &acts[2], &acts[3], &acts[4], &acts[5], &acts[6], &acts[7]];
        let r4 = [r8[0], r8[1], r8[2], r8[3]];
        // SAFETY: as above.
        let (g4, g8, g1) = unsafe { (dot_n::<4>(bdt, &row, r4), dot_n::<8>(bdt, &row, r8), dot_n::<1>(bdt, &row, [&a0])) };
        for k in 0..8 {
            let single = unsafe { dot_n::<1>(bdt, &row, [r8[k]]) }[0];
            if g8[k] != single || (k < 4 && g4[k] != single) || !single.is_finite() {
                return false;
            }
        }
        if !g1[0].is_finite() {
            return false;
        }
    }
    // Q2_K and Q3_K: bit-identical to the scalar kernel (the same float steps), for 1, 4 and 8 activations.
    for (dt, seed) in [Dtype::Q2K, Dtype::Q3K].into_iter().flat_map(|d| (1..=2u64).map(move |s| (d, s))) {
        let seed = seed.wrapping_mul(0xA076_1D64_78BD_642F);
        let (row, _, _) = sample(dt, 6, seed);
        let acts: Vec<Act> = (0..8).map(|k| sample(dt, 6, seed ^ (k + 1)).1).collect();
        let r8 = [&acts[0], &acts[1], &acts[2], &acts[3], &acts[4], &acts[5], &acts[6], &acts[7]];
        let r4 = [r8[0], r8[1], r8[2], r8[3]];
        let want = crate::native::quant_ik::dot_generic::<8>(dt, &row, r8);
        // SAFETY: as above.
        let (g4, g8) = unsafe { (dot_ik_n::<4>(dt, &row, r4), dot_ik_n::<8>(dt, &row, r8)) };
        for k in 0..8 {
            let g1 = tamper(dt, unsafe { dot_ik_n::<1>(dt, &row, [r8[k]]) }[0]);
            if g1.to_bits() != want[k].to_bits() || g8[k].to_bits() != want[k].to_bits() || (k < 4 && g4[k].to_bits() != want[k].to_bits()) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::quant::{dequant_row, dot_row};

    /// Os kernels NEON (emulados fora do ARM) dão o mesmo resultado que o caminho genérico.
    #[test]
    fn matches_generic() {
        assert!(self_test());
    }

    /// E ficam perto da referência em float (como os kernels AVX2), em várias sementes e tamanhos.
    #[test]
    fn matches_float_reference() {
        for dtype in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K, Dtype::Q4_1, Dtype::MXFP4] {
            for (nblocks, seed) in [(1usize, 7u64), (3, 11), (6, 13), (10, 17), (6, 19), (6, 23)] {
                let (row, act, x) = sample(dtype, nblocks, seed);
                let want = dot_row(dtype, &row, &x);
                let mut w = vec![0f32; x.len()];
                dequant_row(dtype, &row, &mut w);
                let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                let got = unsafe { dot(dtype, &row, &act) };
                assert!(
                    (got - want).abs() <= 0.02 * scale + 1e-3,
                    "{dtype:?} blocos={nblocks} semente={seed}: referência {want}, NEON {got}, escala {scale}"
                );
            }
        }
    }

    /// Q4_1 batched kernels equal the single-activation kernel bit for bit (strict `==`), also
    /// against the public `dot` entry point, for several row lengths and seeds.
    fn q4_1_batch_equals_single<const N: usize>() {
        batch_equals_single::<N>(Dtype::Q4_1);
    }

    fn batch_equals_single<const N: usize>(dt: Dtype) {
        for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17), (6, 19)] {
            let (row, _, _) = sample(dt, nblocks, seed);
            let acts: Vec<Act> = (0..N as u64).map(|k| sample(dt, nblocks, seed.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
            let refs: [&Act; N] = std::array::from_fn(|k| &acts[k]);
            let got = unsafe { dot_n::<N>(dt, &row, refs) };
            for k in 0..N {
                let single = unsafe { dot_n::<1>(dt, &row, [&acts[k]]) }[0];
                assert!(got[k] == single, "N={N} blocks={nblocks} seed={seed} act {k}: batch {} vs single {single}", got[k]);
                assert!(single == unsafe { dot(dt, &row, &acts[k]) }, "dot() differs from dot_q4_1_n::<1>");
            }
        }
    }

    #[test]
    fn neon_q4_1_x4_equals_single() {
        q4_1_batch_equals_single::<4>();
    }

    #[test]
    fn neon_q4_1_x8_equals_single() {
        q4_1_batch_equals_single::<8>();
    }

    #[test]
    fn neon_mxfp4_x4_x8_equal_single() {
        batch_equals_single::<4>(Dtype::MXFP4);
        batch_equals_single::<8>(Dtype::MXFP4);
    }

    /// Q2_K and Q3_K NEON kernels (emulated off ARM) equal the scalar kernel bit for bit for 1, 4 and 8 activations, on
    /// several row lengths and seeds, and stay near the float reference.
    #[test]
    fn neon_q2k_q3k_equal_scalar_x1_x4_x8() {
        use crate::native::quant_ik::dot_generic;
        for dt in [Dtype::Q2K, Dtype::Q3K] {
            for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17)] {
                let (row, _, x0) = sample(dt, nblocks, seed);
                let acts: Vec<Act> = (0..8u64).map(|k| sample(dt, nblocks, seed.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
                let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
                let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
                let want = dot_generic::<8>(dt, &row, r8);
                let g8 = unsafe { dot_ik_n::<8>(dt, &row, r8) };
                let g4 = unsafe { dot_ik_n::<4>(dt, &row, r4) };
                for k in 0..8 {
                    let g1 = unsafe { dot_ik_n::<1>(dt, &row, [r8[k]]) }[0];
                    assert!(g1.to_bits() == want[k].to_bits(), "{dt:?} blocks={nblocks} seed={seed} act {k}: x1 {g1} vs scalar {}", want[k]);
                    assert!(g8[k].to_bits() == want[k].to_bits(), "{dt:?} blocks={nblocks} seed={seed} act {k}: x8 {} vs scalar {}", g8[k], want[k]);
                    if k < 4 {
                        assert!(g4[k].to_bits() == want[k].to_bits(), "{dt:?} blocks={nblocks} seed={seed} act {k}: x4 {} vs scalar {}", g4[k], want[k]);
                    }
                }
                // and near the float reference (the activation of `sample` is x0 for the first call only)
                let act0 = Act::new(dt, &x0).unwrap();
                let got = unsafe { dot_ik_n::<1>(dt, &row, [&act0]) }[0];
                let reference = dot_row(dt, &row, &x0);
                let mut w = vec![0f32; x0.len()];
                dequant_row(dt, &row, &mut w);
                let scale: f32 = w.iter().zip(&x0).map(|(a, b)| (a * b).abs()).sum();
                assert!((got - reference).abs() <= 0.02 * scale + 1e-3, "{dt:?}: reference {reference}, NEON {got}");
            }
        }
    }

    /// The self-test notices a broken Q2_K or Q3_K kernel (it then falls back to the scalar path); the untouched one passes.
    #[test]
    fn self_test_detects_broken_q2k_q3k() {
        assert!(self_test_with(|_, v| v));
        for dt in [Dtype::Q2K, Dtype::Q3K] {
            assert!(!self_test_with(|d, v| if d == dt { f32::from_bits(v.to_bits() ^ 1) } else { v }), "{dt:?}: one ulp");
            assert!(!self_test_with(|d, v| if d == dt { f32::NAN } else { v }));
        }
    }

    /// Q4_1 is listed, and the NEON result matches the AVX2/generic-style reference within the
    /// self-test tolerance on a hand-sized block (all weights 15, m = 0.5, x = 1 -> known value).
    #[test]
    fn q4_1_supported_and_known_value() {
        assert!(supports(Dtype::Q4_1));
        let mut blk = vec![0xFFu8; 20]; // every nibble 15
        blk[0] = 0x00;
        blk[1] = 0x38; // d = 0.5
        blk[2] = 0x00;
        blk[3] = 0x38; // m = 0.5
        let act = Act::new(Dtype::Q4_1, &[1.0f32; 32]).unwrap();
        // 32 * (0.5*15 + 0.5) = 256
        let got = unsafe { dot_q4_1_n::<1>(&blk, [&act]) }[0];
        assert!((got - 256.0).abs() < 0.5, "got {got}");
    }

    /// The self-test notices a broken Q4_1 kernel (this is what triggers the generic fallback
    /// in `kernels::neon_ok`); the untouched kernel passes.
    #[test]
    fn self_test_detects_broken_q4_1() {
        assert!(self_test_with(|_, v| v));
        assert!(!self_test_with(|d, v| if d == Dtype::Q4_1 { v * 1.01 + 0.5 } else { v }));
        assert!(!self_test_with(|d, v| if d == Dtype::Q4_1 { f32::NAN } else { v }));
        // other formats broken are still noticed
        assert!(!self_test_with(|d, v| if d == Dtype::Q8_0 { v + 100.0 } else { v }));
    }

    /// O emulador segue a definição das instruções (conferido em casos pequenos à mão).
    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn emulator_semantics() {
        use super::super::neon_emu::*;
        unsafe {
            let a: [i8; 16] = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16];
            let b: [i8; 16] = [2; 16];
            // dot16 sobre zero = soma de a[i]*2
            let s = vaddvq_s32(dot16(vdupq_n_s32(0), a, b));
            assert_eq!(s, a.iter().map(|&v| v as i32 * 2).sum::<i32>());
            // vtst: bit 3 de 0b1000 e de 0b0111
            let t = vtstq_u8(vcombine_u8(vdup_n_u8(0b1000), vdup_n_u8(0b0111)), vdupq_n_u8(0b1000));
            assert_eq!(&t[..8], &[0xFF; 8]);
            assert_eq!(&t[8..], &[0; 8]);
            // vmull_high usa as lanes altas
            let hi = vmull_high_s8(a, b);
            assert_eq!(hi[0], 9 * 2);
            assert_eq!(hi[7], -16 * 2);
            // pares adjacentes
            let r = vpadalq_s16([10, 20, 30, 40], [1, 2, 3, 4, 5, 6, 7, 8]);
            assert_eq!(r, [13, 27, 41, 55]);
        }
    }
}
