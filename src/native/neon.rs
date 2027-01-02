//! Kernels NEON (ARM64) do produto linha de pesos × ativação int8.
//!
//! Cobrem os formatos do catálogo: Q8_0, Q4_0, Q5_0, Q4_K e Q6_K (os demais seguem no caminho
//! genérico). Dois caminhos para o produto int8: o "legacy" usa só NEON básico (`vmull_s8` +
//! `vpadalq_s16`), presente em todo ARMv8; o "dotprod" usa `sdot` (`vdotq_s32`), escolhido em tempo de
//! execução quando a CPU tem dotprod (ver `active_mode`, `BURITI_NEON_MODE`). Os kernels são escritos
//! uma vez, com um parâmetro constante `DP`, e compilados duas vezes (o dotprod com
//! `#[target_feature(enable = "dotprod")]`).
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

// NEON kernels of IQ4_XS, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M (their own self-test and switch: `iq_formats_ok`).
#[path = "neon_ik.rs"]
mod neon_ik;
#[allow(unused_imports)]
pub use neon_ik::{is_iq_format, iq_formats_ok, iq_mode_in_use, route_planted, IQ_FORMATS};
#[cfg(test)]
pub use neon_ik::iq_row;

// NEON kernels (sdot / smmla) of the REPACKED IQ layout of `repack_iq.rs` (round a77; its own switch and self-test: `neon_repack_iq::enabled`).
#[path = "neon_repack_iq.rs"]
#[allow(dead_code)]
pub mod neon_repack_iq;

// NEON kernel of Q2_0 (its own self-test and switch: `neon_q2::active`).
#[path = "neon_q2.rs"]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub mod neon_q2;

// NEON kernel of the Walsh-Hadamard transform of rotated weights (its own self-test, `kernels::fwht`).
#[path = "neon_had.rs"]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub mod neon_had;

// NEON kernels of Q1_0 and PTQ1_0 (their own self-tests, same switch: `neon_q1::active`).
#[path = "neon_q1.rs"]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub mod neon_q1;

/// 16 produtos int8 × int8 somados em 4 acumuladores int32. `DP = false`: `vmull_s8` + `vpadalq_s16`
/// (a lane i soma os elementos 2i, 2i+1, 8+2i, 9+2i); `DP = true`: `sdot` (a lane i soma os elementos 4i..4i+3).
/// A soma das 4 lanes é a mesma (inteiros exatos); só a distribuição entre as lanes muda.
#[inline(always)]
unsafe fn dot16<const DP: bool>(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    if DP {
        // SAFETY (caller): DP = true only inside the `_dp` wrappers below, which are compiled with the `dotprod`
        // feature and which `active_mode` selects only after detecting that feature at run time.
        vdotq_s32(acc, a, b)
    } else {
        let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let hi = vmull_high_s8(a, b);
        vpadalq_s16(vpadalq_s16(acc, lo), hi)
    }
}

/// Produto de 32 pesos (2 vetores de 16, já int8) por 32 ativações.
#[inline(always)]
unsafe fn dot32<const DP: bool>(w0: int8x16_t, w1: int8x16_t, x: *const i8) -> int32x4_t {
    dot16::<DP>(dot16::<DP>(vdupq_n_s32(0), w0, vld1q_s8(x)), w1, vld1q_s8(x.add(16)))
}

#[inline(always)]
unsafe fn dot_q8_0_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 34;
    for x in a {
        assert!(x.q.len() >= nb * 32 && x.d.len() >= nb);
    }
    let mut acc = [vdupq_n_f32(0.0); N];
    for (i, blk) in row.chunks_exact(34).enumerate() {
        let p = blk.as_ptr().add(2) as *const i8;
        let (lo, hi, dw) = (vld1q_s8(p), vld1q_s8(p.add(16)), f16_at(blk, 0));
        for k in 0..N {
            let s = dot32::<DP>(lo, hi, a[if plant(3) && k == 1 { 0 } else { k }].q.as_ptr().add(i * 32));
            acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * a[k].d[i]);
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]);
    }
    out
}

#[inline(always)]
unsafe fn dot_q4_0_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 18;
    for x in a {
        assert!(x.q.len() >= nb * 32 && x.d.len() >= nb);
    }
    let (m, eight) = (vdupq_n_u8(0x0F), vdupq_n_s8(8));
    let mut acc = [vdupq_n_f32(0.0); N];
    for (i, blk) in row.chunks_exact(18).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(2));
        // pesos 0..15 = nibbles baixos, 16..31 = nibbles altos (menos 8)
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, m)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs)), eight);
        let dw = f16_at(blk, 0);
        for k in 0..N {
            let s = dot32::<DP>(lo, hi, a[if plant(3) && k == 1 { 0 } else { k }].q.as_ptr().add(i * 32));
            acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * a[k].d[i]);
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]);
    }
    out
}

/// 16 bits (2 bytes) → 16 lanes: 0xFF onde o bit é 1 (lane i testa o bit i).
#[inline(always)]
unsafe fn bits16(b0: u8, b1: u8) -> uint8x16_t {
    const MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    vtstq_u8(vcombine_u8(vdup_n_u8(b0), vdup_n_u8(b1)), vld1q_u8(MASK.as_ptr()))
}

/// Table indices that spread the four `qh` bytes of a Q5_0 block (bytes 2..6 of the block) over 16 lanes: byte 2 to lanes 0..8 and
/// byte 3 to lanes 8..16 (weights 0..16), bytes 4 and 5 for weights 16..32.
const Q5_0_QH_LO: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
const Q5_0_QH_HI: [u8; 16] = [4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5];
/// Lane i tests bit i % 8.
const LANE_BIT: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

// Test hook (tests only): a deliberately planted defect, to prove that the tests fail on it. Compiles to `false`.
#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
#[inline(always)]
fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        PLANT.with(|c| c.get() == _n)
    }
    #[cfg(not(test))]
    false
}

/// Q5_0 decode (ROADMAP P19): the four `qh` bytes come from the same 16-byte load of the block head (two `tbl`, no scalar loads), and
/// the offset of 16 is part of the 5th bit: weight = nibble | 0xF0 when the bit is clear (= nibble - 16 as int8), nibble when it is set.
/// Only the integer decode differs from the previous kernel (`dot_q5_0_previous_g`, kept for the tests): same int8 weights, same bits.
#[inline(always)]
unsafe fn dot_q5_0_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 22;
    for x in a {
        assert!(x.q.len() >= nb * 32 && x.d.len() >= nb);
    }
    let (m, clear) = (vdupq_n_u8(0x0F), vdupq_n_u8(if plant(2) { 0x70 } else { 0xF0 }));
    let (bit, ilo) = (vld1q_u8(LANE_BIT.as_ptr()), vld1q_u8(Q5_0_QH_LO.as_ptr()));
    let ihi = vld1q_u8(if plant(1) { Q5_0_QH_LO.as_ptr() } else { Q5_0_QH_HI.as_ptr() });
    let mut acc = [vdupq_n_f32(0.0); N];
    for (i, blk) in row.chunks_exact(22).enumerate() {
        let head = vld1q_u8(blk.as_ptr()); // bytes 0..16: d, the 5th bits and the first ten weight bytes
        let qs = vld1q_u8(blk.as_ptr().add(6));
        // the 5th bit of weight j is bit j of qh (bytes 2..6 of the block): 0..15 in bytes 2, 3; 16..31 in 4, 5
        let t0 = vtstq_u8(vqtbl1q_u8(head, ilo), bit);
        let t1 = vtstq_u8(vqtbl1q_u8(head, ihi), bit);
        let lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m), vbicq_u8(clear, t0)));
        let hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(qs), vbicq_u8(clear, t1)));
        let dw = f16_at(blk, 0);
        for k in 0..N {
            let s = dot32::<DP>(lo, hi, a[if plant(3) && k == 1 { 0 } else { k }].q.as_ptr().add(i * 32));
            acc[k] = vfmaq_n_f32(acc[k], vcvtq_f32_s32(s), dw * a[k].d[i]);
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = vaddvq_f32(acc[k]);
    }
    out
}

/// The Q5_0 kernel as it was before P19 (scalar loads of the `qh` bytes, then `- 16`): the tests require the same bits from both, and the
/// ARM64 benchmark (`neon_repack::tests::bench_repack`) times them side by side. Tests only.
#[cfg(test)]
#[inline(always)]
unsafe fn dot_q5_0_previous_g<const DP: bool>(row: &[u8], a: &Act) -> f32 {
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
        let s = dot32::<DP>(lo, hi, a.q.as_ptr().add(i * 32));
        acc = vfmaq_n_f32(acc, vcvtq_f32_s32(s), f16_at(blk, 0) * a.d[i]);
    }
    vaddvq_f32(acc)
}

/// Q4_1 (20 bytes per block: d f16, m f16, 16 bytes of nibbles; value = d*q + m, q in 0..15) for
/// N activations at once (N = 1, 4, 8). Weights are unpacked once per block and reused by the N
/// activations. Per activation the lanes are first added into ONE integer per block (exact), then two
/// scalar accumulators take one fused multiply-add per block each: `(d*dx) * sum(q*x)` and
/// `m * (dx*sum(x))`; they are added at the very end. This is the float step of the repacked kernel
/// (`neon_repack.rs`, round a59) and of its scalar reference `ref_dot_b32`, so the three give the same
/// bits, for any N and in both integer modes: which layout a tensor has (it depends on the free RAM for
/// a model in memory) never changes an answer. Until 2026-12-25 the lanes were accumulated separately.
#[inline(always)]
unsafe fn dot_q4_1_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 20;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 32 && a[k].d.len() >= nb && a[k].bsums.len() >= nb * 2);
    }
    let m = vdupq_n_u8(0x0F);
    let mut acc = [0f32; N];
    let mut acc_m = [0f32; N];
    for (i, blk) in row.chunks_exact(20).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(4));
        // weights 0..15 = low nibbles, 16..31 = high nibbles (unsigned 0..15, fit in int8)
        let lo = vreinterpretq_s8_u8(vandq_u8(qs, m));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs));
        let (dw, mw) = (f16_at(blk, 0), f16_at(blk, 2));
        for k in 0..N {
            let s = dot32::<DP>(lo, hi, a[k].q.as_ptr().add(i * 32));
            let sx = (a[k].bsums[2 * i] as i32 + a[k].bsums[2 * i + 1] as i32) as f32;
            acc[k] = (dw * a[k].d[i]).mul_add(vaddvq_s32(s) as f32, acc[k]);
            acc_m[k] = mw.mul_add(a[k].d[i] * sx, acc_m[k]);
        }
    }
    let mut out = [0f32; N];
    for k in 0..N {
        out[k] = acc[k] + acc_m[k];
    }
    out
}

/// MXFP4 (17 bytes per block: E8M0 scale, 16 bytes of E2M1 nibbles) for N activations at once (N = 1, 4, 8), the same
/// shape as `dot_q4_1_n`: weights unpacked once per block through a 16-entry byte table (`vqtbl1q_s8`), the same
/// operations per activation whatever N is, so x1/x4/x8 are bit-identical.
#[inline(always)]
unsafe fn dot_mxfp4_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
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
            let s = dot32::<DP>(lo, hi, a[k].q.as_ptr().add(i * 32));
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
#[inline(always)]
unsafe fn dot_q2k_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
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
                let s = dot16::<DP>(vdupq_n_s32(0), w[g], vld1q_s8(xq.add(16 * g)));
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
#[inline(always)]
unsafe fn dot_q3k_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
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
                let s = dot16::<DP>(vdupq_n_s32(0), w[g], vld1q_s8(xq.add(16 * g)));
                sumi = vmlaq_n_s32(sumi, s, sc[g] as i32);
            }
            // the scalar kernel computes `d * sum - 0.0 * 0` here; `x - 0.0 == x` for every float, so it is `d * sum`
            acc[k] += a[k].d[i] * (d * vaddvq_s32(sumi) as f32);
        }
    }
    acc
}

/// Q5_1 (24 bytes per block: d f16, m f16, qh u32, 16 bytes of nibbles; value = d*q + m, q = nibble | bit << 4 in 0..31) for N
/// activations at once (N = 1, 4, 8). Unlike `dot_q4_1_n_g` this kernel reduces the int32 lanes to ONE integer per block before any
/// float step and then does exactly the float operations of the scalar path (`dot_row_q_impl`): `acc += a.d * (d * s + m * xsum)`,
/// blocks in order, plain multiplies and adds (never fused). Integer sums are exact, so the result is BIT-IDENTICAL to the scalar
/// reference, for every N and in both integer modes (the self-test and the tests require `==`). Used for the MLX 5-bit path.
#[inline(always)]
unsafe fn dot_q5_1_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 24;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 32 && a[k].d.len() >= nb && a[k].bsums.len() >= nb * 2);
    }
    let (m4, ten) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x10));
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(24).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(8));
        // the 5th bit of weight j is bit j of qh (bytes 4..8): weights 0..15 in bytes 4, 5; 16..31 in bytes 6, 7
        let h0 = vandq_u8(bits16(blk[4], blk[5]), ten);
        let h1 = vandq_u8(bits16(blk[6], blk[7]), ten);
        let lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qs, m4), h0));
        let hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(qs), h1));
        let (dw, mw) = (f16_at(blk, 0), f16_at(blk, 2));
        for k in 0..N {
            let s = vaddvq_s32(dot32::<DP>(lo, hi, a[k].q.as_ptr().add(i * 32)));
            let xsum = a[k].bsums[2 * i] as i32 + a[k].bsums[2 * i + 1] as i32;
            acc[k] += a[k].d[i] * (dw * s as f32 + mw * xsum as f32);
        }
    }
    acc
}

/// IQ4_NL (18 bytes per block: d f16, 16 bytes of nibbles that index the 16-entry table `KVALUES_IQ4NL`) for N activations at once.
/// The weights come from the table by `vqtbl1q_s8` (like MXFP4); the integer total per block is reduced first and the float step is
/// the one of the scalar path (`quant_ik::dot_scalar`: `acc += a.d * (d * sum)`; its `- dmin * 0` term is `- 0.0`, which changes no
/// float), so the result is BIT-IDENTICAL to the scalar reference for every N and both integer modes.
#[inline(always)]
unsafe fn dot_iq4nl_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 18;
    for k in 0..N {
        assert!(a[k].q.len() >= nb * 32 && a[k].d.len() >= nb);
    }
    let (m4, table) = (vdupq_n_u8(0x0F), vld1q_s8(crate::native::ggml_tables::KVALUES_IQ4NL.as_ptr()));
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(18).enumerate() {
        let qs = vld1q_u8(blk.as_ptr().add(2));
        // weights 0..15 = low nibbles, 16..31 = high nibbles, both through the table
        let lo = vqtbl1q_s8(table, vandq_u8(qs, m4));
        let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(qs));
        let d = f16_at(blk, 0);
        for k in 0..N {
            let s = vaddvq_s32(dot32::<DP>(lo, hi, a[k].q.as_ptr().add(i * 32)));
            acc[k] += a[k].d[i] * (d * s as f32);
        }
    }
    acc
}

/// Q5_K (176 bytes: d, dmin, 12 bytes of scales, 32 bytes of 5th bits, 128 bytes of nibbles): the same as `dot_q4k_g` with the 5th
/// bit of group g taken from bit g of the 32 `qh` bytes. The float step is that of the scalar path (`dot_row_q_impl`), so the result is
/// BIT-IDENTICAL to it (the lanes are reduced to an integer first). x1 only, as the other K formats; the batch comes from the repack.
#[inline(always)]
unsafe fn dot_q5k_g<const DP: bool>(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 176;
    assert!(a.q.len() >= nb * 256 && a.d.len() >= nb && a.bsums.len() >= nb * 16);
    let (m4, ten) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x10));
    let mut acc = 0f32;
    for (i, blk) in row.chunks_exact(176).enumerate() {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let scales = &blk[4..16];
        let qh = blk.as_ptr().add(16);
        let (h0, h1) = (vld1q_u8(qh), vld1q_u8(qh.add(16)));
        let qs = blk.as_ptr().add(48);
        let xq = a.q.as_ptr().add(i * 256);
        let bs = &a.bsums[i * 16..i * 16 + 16];
        let mut sumi = vdupq_n_s32(0);
        let mut sum_m = 0i32;
        for g in 0..8 {
            let q = qs.add((g / 2) * 32);
            let (q0, q1) = (vld1q_u8(q), vld1q_u8(q.add(16)));
            let (n0, n1) = if g % 2 == 0 { (vandq_u8(q0, m4), vandq_u8(q1, m4)) } else { (vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1)) };
            let bit = vdupq_n_u8(1u8 << g);
            let w0 = vorrq_u8(n0, vandq_u8(vtstq_u8(h0, bit), ten));
            let w1 = vorrq_u8(n1, vandq_u8(vtstq_u8(h1, bit), ten));
            let s = dot32::<DP>(vreinterpretq_s8_u8(w0), vreinterpretq_s8_u8(w1), xq.add(g * 32));
            let (sc, mn) = scale_min_k4(g, scales);
            sumi = vmlaq_n_s32(sumi, s, sc);
            sum_m += mn * (bs[2 * g] as i32 + bs[2 * g + 1] as i32);
        }
        acc += a.d[i] * (d * vaddvq_s32(sumi) as f32 - dmin * sum_m as f32);
    }
    acc
}

#[inline(always)]
unsafe fn dot_q4k_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 144;
    for x in a {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb && x.bsums.len() >= nb * 16);
    }
    let m4 = vdupq_n_u8(0x0F);
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(144).enumerate() {
        let (d, dmin) = (f16_at(blk, 0), f16_at(blk, 2));
        let scales = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let mut sumi = [vdupq_n_s32(0); N];
        let mut sum_m = [0i32; N];
        for g in 0..8 {
            // grupo g: 32 pesos de 4 bits; os pares de grupos (2j, 2j+1) dividem os mesmos 32 bytes
            let q = qs.add((g / 2) * 32);
            let (q0, q1) = (vld1q_u8(q), vld1q_u8(q.add(16)));
            let (w0, w1) = if g % 2 == 0 {
                (vandq_u8(q0, m4), vandq_u8(q1, m4))
            } else {
                (vshrq_n_u8::<4>(q0), vshrq_n_u8::<4>(q1))
            };
            let (w0, w1) = (vreinterpretq_s8_u8(w0), vreinterpretq_s8_u8(w1));
            let (sc, mn) = scale_min_k4(g, scales);
            for k in 0..N {
                let s = dot32::<DP>(w0, w1, a[k].q.as_ptr().add(i * 256 + g * 32));
                sumi[k] = vmlaq_n_s32(sumi[k], s, sc);
                let bs = &a[if plant(4) && k == 1 { 0 } else { k }].bsums[i * 16..i * 16 + 16];
                sum_m[k] += mn * (bs[2 * g] as i32 + bs[2 * g + 1] as i32);
            }
        }
        for k in 0..N {
            acc[k] += a[k].d[i] * (d * vaddvq_s32(sumi[k]) as f32 - dmin * sum_m[k] as f32);
        }
    }
    acc
}

#[inline(always)]
unsafe fn dot_q6k_n_g<const DP: bool, const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / 210;
    for x in a {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb);
    }
    let (m4, m3, c32) = (vdupq_n_u8(0x0F), vdupq_n_u8(0x03), vdupq_n_s8(32));
    let mut acc = [0f32; N];
    for (i, blk) in row.chunks_exact(210).enumerate() {
        let d = f16_at(blk, 208);
        let mut sumi = [vdupq_n_s32(0); N];
        for n in 0..2 {
            let ql = blk.as_ptr().add(n * 64);
            let qh = blk.as_ptr().add(128 + n * 32);
            let sc = &blk[192 + n * 8..192 + n * 8 + 8];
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
                let scale = [sc[half] as i8 as i32, sc[half + 2] as i8 as i32, sc[half + 4] as i8 as i32, sc[half + 6] as i8 as i32];
                for k in 0..N {
                    let xo = a[k].q.as_ptr().add(i * 256 + n * 128 + half * 16);
                    let s0 = dot16::<DP>(vdupq_n_s32(0), q1, vld1q_s8(xo));
                    let s1 = dot16::<DP>(vdupq_n_s32(0), q2, vld1q_s8(xo.add(32)));
                    let s2 = dot16::<DP>(vdupq_n_s32(0), q3, vld1q_s8(xo.add(64)));
                    let s3 = dot16::<DP>(vdupq_n_s32(0), q4, vld1q_s8(xo.add(96)));
                    let t = vmlaq_n_s32(vmlaq_n_s32(sumi[k], s0, scale[0]), s1, scale[1]);
                    sumi[k] = vmlaq_n_s32(vmlaq_n_s32(t, s2, scale[2]), s3, if plant(5) && N > 1 { scale[2] } else { scale[3] });
                }
            }
        }
        for k in 0..N {
            acc[k] += d * a[k].d[i] * vaddvq_s32(sumi[k]) as f32;
        }
    }
    acc
}


/// Q8_0, one activation, over the ORIGINAL row, with the float step of the repacked layout (one integer per block, one fused multiply-add:
/// `neon_repack::ref_dot_b32`), so that a tensor repacked for the prompt can be read from the file for one token with the same bits
/// (`BURITI_ARM_PLAIN_DECODE=1`).
#[inline(always)]
unsafe fn dot_q8_0_exact_g<const DP: bool>(row: &[u8], a: &Act) -> f32 {
    let nb = row.len() / 34;
    assert!(a.q.len() >= nb * 32 && a.d.len() >= nb);
    let mut acc = 0f32;
    for (i, blk) in row.chunks_exact(34).enumerate() {
        let p = blk.as_ptr().add(2) as *const i8;
        let s = vaddvq_s32(dot32::<DP>(vld1q_s8(p), vld1q_s8(p.add(16)), a.q.as_ptr().add(i * 32)));
        let dx = a.d[if plant(6) { 0 } else { i }];
        acc = (f16_at(blk, 0) * dx).mul_add(s as f32, acc);
    }
    acc
}

// ---- Entry points: one `legacy` (vmull/vpadal, every ARMv8) and one `_dp` (sdot, needs dotprod) per kernel ----
// The `_dp` functions carry `#[target_feature(enable = "dotprod")]` on aarch64 (off ARM they are the emulated version).
// Calling one is only sound after `cpu_has_dotprod()`; `dot_mode`/`dot_n_mode`/`dot_ik_n_mode` below are the only callers.

pub unsafe fn dot_q8_0(row: &[u8], a: &Act) -> f32 {
    dot_q8_0_n_g::<false, 1>(row, [a])[0]
}
pub unsafe fn dot_q8_0_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q8_0_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q4_0(row: &[u8], a: &Act) -> f32 {
    dot_q4_0_n_g::<false, 1>(row, [a])[0]
}
pub unsafe fn dot_q4_0_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4_0_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q5_0(row: &[u8], a: &Act) -> f32 {
    dot_q5_0_n_g::<false, 1>(row, [a])[0]
}
pub unsafe fn dot_q5_0_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q5_0_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q4k(row: &[u8], a: &Act) -> f32 {
    dot_q4k_n_g::<false, 1>(row, [a])[0]
}
pub unsafe fn dot_q4k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4k_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q6k(row: &[u8], a: &Act) -> f32 {
    dot_q6k_n_g::<false, 1>(row, [a])[0]
}
pub unsafe fn dot_q6k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q6k_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q5k(row: &[u8], a: &Act) -> f32 {
    dot_q5k_g::<false>(row, a)
}
pub unsafe fn dot_q5_1_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q5_1_n_g::<false, N>(row, a)
}
pub unsafe fn dot_iq4nl_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_iq4nl_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q4_1_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4_1_n_g::<false, N>(row, a)
}
pub unsafe fn dot_mxfp4_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_mxfp4_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q2k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q2k_n_g::<false, N>(row, a)
}
pub unsafe fn dot_q3k_n<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q3k_n_g::<false, N>(row, a)
}

#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q8_0_dp(row: &[u8], a: &Act) -> f32 {
    dot_q8_0_n_g::<true, 1>(row, [a])[0]
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q8_0_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q8_0_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q4_0_dp(row: &[u8], a: &Act) -> f32 {
    dot_q4_0_n_g::<true, 1>(row, [a])[0]
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q4_0_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4_0_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q5_0_dp(row: &[u8], a: &Act) -> f32 {
    dot_q5_0_n_g::<true, 1>(row, [a])[0]
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q5_0_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q5_0_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
unsafe fn dot_q8_0_exact_dp(row: &[u8], a: &Act) -> f32 {
    dot_q8_0_exact_g::<true>(row, a)
}
/// Q8_0 and Q6_K, the two formats whose repacked kernel loses to the plain one with ONE activation on a core with i8mm (0.82 and 0.94 of its speed
/// in the micro-benchmark of a Neoverse N2, ROADMAP 117): the plain `sdot` kernel, with the bits of the repacked one.
///
/// # Safety
/// The CPU must have `dotprod` (a repacked ARM64 tensor only exists there), or the instructions are emulated (tests).
pub unsafe fn dot_plain_decode(dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    match dtype {
        Dtype::Q8_0 => dot_q8_0_exact_dp(row, a),
        Dtype::Q6K => dot_q6k_dp(row, a),
        _ => unreachable!("plain_decode covers Q8_0 and Q6_K"),
    }
}
#[cfg(test)]
pub(super) unsafe fn dot_q5_0_previous(row: &[u8], a: &Act) -> f32 {
    dot_q5_0_previous_g::<false>(row, a)
}
#[cfg(test)]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub(super) unsafe fn dot_q5_0_previous_dp(row: &[u8], a: &Act) -> f32 {
    dot_q5_0_previous_g::<true>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q4k_dp(row: &[u8], a: &Act) -> f32 {
    dot_q4k_n_g::<true, 1>(row, [a])[0]
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q4k_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4k_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q6k_dp(row: &[u8], a: &Act) -> f32 {
    dot_q6k_n_g::<true, 1>(row, [a])[0]
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q6k_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q6k_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q5k_dp(row: &[u8], a: &Act) -> f32 {
    dot_q5k_g::<true>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q5_1_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q5_1_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_iq4nl_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_iq4nl_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q4_1_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q4_1_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_mxfp4_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_mxfp4_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q2k_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q2k_n_g::<true, N>(row, a)
}
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "dotprod"))]
pub unsafe fn dot_q3k_n_dp<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_q3k_n_g::<true, N>(row, a)
}

/// Which int8 dot-product instructions the kernels use.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// `vmull_s8` + `vpadalq_s16`: plain NEON, every ARMv8.
    Legacy,
    /// `sdot` (`vdotq_s32`): needs the `dotprod` feature (ARMv8.2-A and later).
    Dotprod,
}

/// What `BURITI_NEON_MODE` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    Auto,
    Legacy,
    Dotprod,
}

/// Parses the value of `BURITI_NEON_MODE` (`legacy`, `dotprod`; anything else, or unset, means the best available).
pub fn parse_want(v: Option<&str>) -> Want {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("legacy") => Want::Legacy,
        Some("dotprod") => Want::Dotprod,
        _ => Want::Auto,
    }
}

/// Pure decision: the dotprod kernels run only if the CPU has the feature, they passed the self-test (against the generic path
/// and against the legacy kernels), and the diagnostic switch does not force `legacy`. Never falls to the generic path from here:
/// the legacy NEON kernels are the fallback (the generic one is decided by `neon_ok`).
pub fn choose_mode(want: Want, cpu_has_dotprod: bool, selftest_ok: bool) -> Mode {
    if want != Want::Legacy && cpu_has_dotprod && selftest_ok {
        Mode::Dotprod
    } else {
        Mode::Legacy
    }
}

#[cfg(target_arch = "aarch64")]
fn cpu_has_dotprod() -> bool {
    std::arch::is_aarch64_feature_detected!("dotprod")
}
#[cfg(not(target_arch = "aarch64"))]
fn cpu_has_dotprod() -> bool {
    false // off ARM (tests) the kernels are emulated and the tests pick the mode explicitly
}

/// The mode in use, decided once per process (`BURITI_NEON_MODE` is read here; environment only, never the web interface).
pub fn active_mode() -> Mode {
    static M: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let want = parse_want(std::env::var("BURITI_NEON_MODE").ok().as_deref());
        let has = cpu_has_dotprod();
        let ok = want != Want::Legacy && has && self_test_mode(Mode::Dotprod) && dotprod_matches_legacy(|_, v| v);
        let mode = choose_mode(want, has, ok);
        #[cfg(target_arch = "aarch64")]
        {
            let why = if want == Want::Legacy {
                "forced by BURITI_NEON_MODE=legacy"
            } else if !has {
                if want == Want::Dotprod { "BURITI_NEON_MODE=dotprod ignored: this CPU has no dotprod" } else { "no dotprod on this CPU" }
            } else if !ok {
                "warning: the dotprod kernels failed the self-test, using the legacy NEON kernels (slower)"
            } else {
                "dotprod detected, self-test passed"
            };
            eprintln!("[native] NEON kernels: {} ({why})", if mode == Mode::Dotprod { "dotprod (sdot)" } else { "legacy (vmull)" });
        }
        mode
    })
}

/// Formatos que têm kernel NEON.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn supports(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Q8_0 | Dtype::Q4_0 | Dtype::Q5_0 | Dtype::Q4K | Dtype::Q6K | Dtype::Q4_1 | Dtype::MXFP4) || is_new_format(dtype)
}

/// The five main formats as a batch (a69): one row is decoded ONCE for the N activations. Until then the plain path of a core without i8mm (the
/// Apple M1) decoded it again for each token of a prompt. Same operations per activation, so x1 = x4 = x8 bit for bit (self-test and tests).
pub const BATCH_MAIN: [Dtype; 5] = [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K];

/// Batched (N = 1, 4, 8) kernel of the formats that have one (`BATCH_MAIN`, Q4_1, Q5_1 and MXFP4), in the mode in use.
pub unsafe fn dot_n<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    dot_n_mode::<N>(active_mode(), dtype, row, a)
}

/// Same as `dot_n` in an explicit mode (`Mode::Dotprod` only after `cpu_has_dotprod()`, or off ARM where it is emulated).
pub unsafe fn dot_n_mode<const N: usize>(mode: Mode, dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match (mode, dtype) {
        (Mode::Legacy, Dtype::MXFP4) => dot_mxfp4_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q5_1) => dot_q5_1_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q8_0) => dot_q8_0_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q4_0) => dot_q4_0_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q5_0) => dot_q5_0_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q4K) => dot_q4k_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q6K) => dot_q6k_n::<N>(row, a),
        (Mode::Legacy, _) => dot_q4_1_n::<N>(row, a),
        (Mode::Dotprod, Dtype::MXFP4) => dot_mxfp4_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q5_1) => dot_q5_1_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q8_0) => dot_q8_0_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q4_0) => dot_q4_0_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q5_0) => dot_q5_0_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q4K) => dot_q4k_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q6K) => dot_q6k_n_dp::<N>(row, a),
        (Mode::Dotprod, _) => dot_q4_1_n_dp::<N>(row, a),
    }
}

/// Q2_K / Q3_K batch dispatcher (N = 1, 4, 8), in the mode in use.
pub unsafe fn dot_ik_n<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    // the IQ kernels run in the mode their own self-test verified (`iq_mode_in_use`), the others in the mode in use
    let mode = if is_iq_format(dtype) { iq_mode_in_use() } else { active_mode() };
    dot_ik_n_mode::<N>(mode, dtype, row, a)
}

/// Same as `dot_ik_n` in an explicit mode.
pub unsafe fn dot_ik_n_mode<const N: usize>(mode: Mode, dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match (mode, dtype) {
        (Mode::Legacy, Dtype::Q2K) => dot_q2k_n::<N>(row, a),
        (Mode::Legacy, Dtype::Q3K) => dot_q3k_n::<N>(row, a),
        (Mode::Dotprod, Dtype::Q2K) => dot_q2k_n_dp::<N>(row, a),
        (Mode::Dotprod, Dtype::Q3K) => dot_q3k_n_dp::<N>(row, a),
        (Mode::Legacy, Dtype::IQ4NL) => dot_iq4nl_n::<N>(row, a),
        (Mode::Dotprod, Dtype::IQ4NL) => dot_iq4nl_n_dp::<N>(row, a),
        (m, d) if neon_ik::is_iq_format(d) => neon_ik::dot_n_mode::<N>(m, d, row, a),
        _ => unreachable!("no NEON kernel for {dtype:?}"),
    }
}

/// Despacha para o kernel NEON do formato (só chamar se `supports(dtype)`), no modo em uso.
pub unsafe fn dot(dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    dot_mode(active_mode(), dtype, row, a)
}

/// Igual a `dot`, num modo explícito.
pub unsafe fn dot_mode(mode: Mode, dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    match (mode, dtype) {
        (Mode::Legacy, Dtype::Q8_0) => dot_q8_0(row, a),
        (Mode::Legacy, Dtype::Q4_0) => dot_q4_0(row, a),
        (Mode::Legacy, Dtype::Q5_0) => dot_q5_0(row, a),
        (Mode::Legacy, Dtype::Q4K) => dot_q4k(row, a),
        (Mode::Legacy, Dtype::Q6K) => dot_q6k(row, a),
        (Mode::Legacy, Dtype::Q4_1) => dot_q4_1_n::<1>(row, [a])[0],
        (Mode::Legacy, Dtype::MXFP4) => dot_mxfp4_n::<1>(row, [a])[0],
        (Mode::Legacy, Dtype::Q5_1) => dot_q5_1_n::<1>(row, [a])[0],
        (Mode::Legacy, Dtype::IQ4NL) => dot_iq4nl_n::<1>(row, [a])[0],
        (Mode::Legacy, Dtype::Q5K) => dot_q5k(row, a),
        (Mode::Dotprod, Dtype::Q5_1) => dot_q5_1_n_dp::<1>(row, [a])[0],
        (Mode::Dotprod, Dtype::IQ4NL) => dot_iq4nl_n_dp::<1>(row, [a])[0],
        (Mode::Dotprod, Dtype::Q5K) => dot_q5k_dp(row, a),
        (Mode::Dotprod, Dtype::Q8_0) => dot_q8_0_dp(row, a),
        (Mode::Dotprod, Dtype::Q4_0) => dot_q4_0_dp(row, a),
        (Mode::Dotprod, Dtype::Q5_0) => dot_q5_0_dp(row, a),
        (Mode::Dotprod, Dtype::Q4K) => dot_q4k_dp(row, a),
        (Mode::Dotprod, Dtype::Q6K) => dot_q6k_dp(row, a),
        (Mode::Dotprod, Dtype::Q4_1) => dot_q4_1_n_dp::<1>(row, [a])[0],
        (Mode::Dotprod, Dtype::MXFP4) => dot_mxfp4_n_dp::<1>(row, [a])[0],
        _ => unreachable!("no NEON kernel for {dtype:?}"),
    }
}

/// The formats added after the first NEON kernels (Q5_1 and IQ4_NL: ROADMAP item 33; Q5_K: item 34): bit-identical to the scalar path.
/// They have their own self-test and their own switch (`new_formats_ok`): if one of them failed on a real CPU, only these formats would
/// go back to the generic path, not the older NEON kernels.
pub const NEW_FORMATS: [Dtype; 3] = [Dtype::Q5_1, Dtype::IQ4NL, Dtype::Q5K];

pub fn is_new_format(dtype: Dtype) -> bool {
    NEW_FORMATS.contains(&dtype)
}

/// Single, 4- and 8-activation results of a new format in an explicit mode (Q5_K has no batch kernel: it loops over the x1 kernel,
/// which is what the engine does with it).
unsafe fn dot_new_x<const N: usize>(mode: Mode, dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::Q5_1 => dot_n_mode::<N>(mode, dtype, row, a),
        Dtype::IQ4NL => dot_ik_n_mode::<N>(mode, dtype, row, a),
        _ => std::array::from_fn(|k| dot_mode(mode, dtype, row, a[k])),
    }
}

/// The self-test of the new formats in one mode: every kernel (1, 4 and 8 activations) must equal the generic path BIT FOR BIT (the
/// integer sums are exact and the float step is the scalar one). `tamper` is applied to every NEON result (tests only).
pub fn self_test_new_mode_with(mode: Mode, tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    for dtype in NEW_FORMATS {
        for seed in 1..=3u64 {
            let seed = seed.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            let (row, _, _) = sample(dtype, 6, seed);
            let acts: Vec<Act> = (0..8).map(|k| sample(dtype, 6, seed ^ (2 * k + 2)).1).collect();
            let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
            let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
            // SAFETY: the caller runs this only where the mode's instructions exist (ARM64 with the feature) or are emulated (tests).
            let (g8, g4) = unsafe { (dot_new_x::<8>(mode, dtype, &row, r8), dot_new_x::<4>(mode, dtype, &row, r4)) };
            for k in 0..8 {
                let want = super::dot_row_q_impl(dtype, &row, &acts[k]);
                let g1 = tamper(dtype, unsafe { dot_new_x::<1>(mode, dtype, &row, [r8[k]]) }[0]);
                if !want.is_finite() || g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
                    return false;
                }
            }
        }
    }
    true
}

/// Are the NEON kernels of the new formats usable in this process? Decided once: they must pass the self-test in the mode the other
/// kernels run in (`active_mode`; a dotprod failure of the older kernels already moved that mode to legacy). Off ARM64: false (tests
/// call the kernels directly).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn new_formats_ok() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            let mode = active_mode();
            let ok = self_test_new_mode_with(mode, |_, v| v);
            let names = "Q5_1, IQ4_NL and Q5_K";
            if ok {
                eprintln!("[native] NEON kernels for {names}: {} (self-test passed, bit-identical to the generic path)", if mode == Mode::Dotprod { "dotprod (sdot)" } else { "legacy (vmull)" });
            } else {
                eprintln!("[native] warning: the NEON kernels for {names} failed the self-test; those formats use the generic path (slower)");
            }
            ok
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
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
        Dtype::Q4K | Dtype::Q4_1 | Dtype::Q5_1 | Dtype::Q5K => &[0, 2],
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
    let act = Act::new(dtype, &x).expect("quantized format");
    (row, act, x)
}

/// Compara cada kernel NEON com o caminho genérico em dados aleatórios. Em ARM, roda uma vez no
/// primeiro uso: se algum divergir, o motor usa o caminho genérico em vez do NEON.
/// This checks the legacy (vmull) kernels, which every ARM64 CPU runs; the dotprod kernels have their own check
/// (`self_test_mode(Mode::Dotprod)` plus `dotprod_matches_legacy`, run by `active_mode`), and a failure there falls back to the
/// legacy kernels, not to the generic path.
pub fn self_test() -> bool {
    self_test_with(|_, v| v)
}

/// The self-test of the kernels of one mode, against the generic path.
pub fn self_test_mode(mode: Mode) -> bool {
    self_test_mode_with(mode, |_, v| v)
}

/// `self_test` with a hook applied to every NEON result (tests use it to simulate a broken
/// kernel and prove that the self-test notices; production passes the identity).
fn self_test_with(tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    self_test_mode_with(Mode::Legacy, tamper)
}

fn self_test_mode_with(mode: Mode, tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    use crate::native::quant::dequant_row;
    for dtype in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K, Dtype::Q4_1, Dtype::MXFP4] {
        for seed in 1..=4u64 {
            let (row, act, x) = sample(dtype, 6, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let want = super::dot_row_q_impl(dtype, &row, &act);
            // SAFETY: ARM64 sempre tem NEON; em testes fora do ARM as instruções são emuladas.
            let got = tamper(dtype, unsafe { dot_mode(mode, dtype, &row, &act) });
            let mut w = vec![0f32; x.len()];
            dequant_row(dtype, &row, &mut w);
            let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            if !got.is_finite() || (got - want).abs() > 1e-4 * scale + 1e-6 {
                return false;
            }
        }
    }
    // The batched kernels (x4, x8) must be strictly equal to the single-activation one.
    for (bdt, seed) in [Dtype::Q4_1, Dtype::MXFP4].into_iter().chain(BATCH_MAIN).flat_map(|d| (1..=2u64).map(move |s| (d, s))) {
        let seed = seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let (row, a0, _) = sample(bdt, 6, seed);
        let acts: Vec<Act> = (0..8).map(|k| sample(bdt, 6, seed ^ (2 * k + 2)).1).collect();
        let r8 = [&acts[0], &acts[1], &acts[2], &acts[3], &acts[4], &acts[5], &acts[6], &acts[7]];
        let r4 = [r8[0], r8[1], r8[2], r8[3]];
        // SAFETY: as above.
        let (g4, g8, g1) = unsafe { (dot_n_mode::<4>(mode, bdt, &row, r4), dot_n_mode::<8>(mode, bdt, &row, r8), dot_n_mode::<1>(mode, bdt, &row, [&a0])) };
        for k in 0..8 {
            let single = unsafe { dot_n_mode::<1>(mode, bdt, &row, [r8[k]]) }[0];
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
        let acts: Vec<Act> = (0..8).map(|k| sample(dt, 6, seed ^ (2 * k + 2)).1).collect();
        let r8 = [&acts[0], &acts[1], &acts[2], &acts[3], &acts[4], &acts[5], &acts[6], &acts[7]];
        let r4 = [r8[0], r8[1], r8[2], r8[3]];
        let want = crate::native::quant_ik::dot_generic::<8>(dt, &row, r8);
        // SAFETY: as above.
        let (g4, g8) = unsafe { (dot_ik_n_mode::<4>(mode, dt, &row, r4), dot_ik_n_mode::<8>(mode, dt, &row, r8)) };
        for k in 0..8 {
            let g1 = tamper(dt, unsafe { dot_ik_n_mode::<1>(mode, dt, &row, [r8[k]]) }[0]);
            if g1.to_bits() != want[k].to_bits() || g8[k].to_bits() != want[k].to_bits() || (k < 4 && g4[k].to_bits() != want[k].to_bits()) {
                return false;
            }
        }
    }
    true
}

/// Formats whose kernel reduces the int32 lanes to a scalar integer before any float step (Q4_K, Q6_K, Q2_K, Q3_K): the lane
/// layout of `sdot` differs from the legacy one, but the integer total is exact, so dotprod and legacy are bit-identical.
/// The other formats (Q8_0, Q4_0, Q5_0, Q4_1, MXFP4) convert each lane to float and accumulate per lane, so the float rounding
/// order differs between the layouts: equal within float rounding only (see DECISION-DRAFT).
fn lanes_reduced_to_integer(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Q4K | Dtype::Q6K | Dtype::Q2K | Dtype::Q3K)
}

/// Cross-check of the dotprod kernels against the legacy ones on the same data, for 1, 4 and 8 activations: strict equality
/// where the formats allow it, a tight float tolerance elsewhere. `tamper` is applied to the dotprod result (tests only).
pub fn dotprod_matches_legacy(tamper: impl Fn(Dtype, f32) -> f32) -> bool {
    let close = |dtype: Dtype, got: f32, want: f32, scale: f32| {
        if !got.is_finite() || !want.is_finite() {
            return false;
        }
        if lanes_reduced_to_integer(dtype) {
            got.to_bits() == want.to_bits()
        } else {
            (got - want).abs() <= 1e-5 * scale + 1e-7
        }
    };
    for dtype in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4K, Dtype::Q6K, Dtype::Q4_1, Dtype::MXFP4, Dtype::Q2K, Dtype::Q3K] {
        for seed in 1..=3u64 {
            let seed = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let (row, _, x0) = sample(dtype, 6, seed);
            let acts: Vec<Act> = (0..8).map(|k| sample(dtype, 6, seed ^ (2 * k + 2)).1).collect();
            let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
            let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
            let mut w = vec![0f32; x0.len()];
            crate::native::quant::dequant_row(dtype, &row, &mut w);
            let scale: f32 = w.iter().zip(&x0).map(|(a, b)| (a * b).abs()).sum();
            // SAFETY: the caller only runs this where dotprod exists or is emulated (tests).
            unsafe {
                let (l8, l4, d8, d4) = if matches!(dtype, Dtype::Q2K | Dtype::Q3K) {
                    (
                        dot_ik_n_mode::<8>(Mode::Legacy, dtype, &row, r8),
                        dot_ik_n_mode::<4>(Mode::Legacy, dtype, &row, r4),
                        dot_ik_n_mode::<8>(Mode::Dotprod, dtype, &row, r8),
                        dot_ik_n_mode::<4>(Mode::Dotprod, dtype, &row, r4),
                    )
                } else if matches!(dtype, Dtype::Q4_1 | Dtype::MXFP4) || BATCH_MAIN.contains(&dtype) {
                    (
                        dot_n_mode::<8>(Mode::Legacy, dtype, &row, r8),
                        dot_n_mode::<4>(Mode::Legacy, dtype, &row, r4),
                        dot_n_mode::<8>(Mode::Dotprod, dtype, &row, r8),
                        dot_n_mode::<4>(Mode::Dotprod, dtype, &row, r4),
                    )
                } else {
                    unreachable!("a format of the list above without a batch kernel")
                };
                for k in 0..8 {
                    let single = tamper(dtype, dot_mode_any(Mode::Dotprod, dtype, &row, r8[k]));
                    if !close(dtype, single, l8[k], scale) || !close(dtype, tamper(dtype, d8[k]), l8[k], scale) {
                        return false;
                    }
                    // the dotprod batch kernels equal the dotprod single-activation kernel strictly
                    if d8[k].to_bits() != dot_mode_any(Mode::Dotprod, dtype, &row, r8[k]).to_bits() {
                        return false;
                    }
                    if k < 4 && (!close(dtype, tamper(dtype, d4[k]), l4[k], scale) || d4[k].to_bits() != d8[k].to_bits()) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Single-activation result for any NEON format in an explicit mode (the K-quants of the ik family go through their batch kernel).
unsafe fn dot_mode_any(mode: Mode, dtype: Dtype, row: &[u8], a: &Act) -> f32 {
    match dtype {
        Dtype::Q2K | Dtype::Q3K | Dtype::IQ4NL => dot_ik_n_mode::<1>(mode, dtype, row, [a])[0],
        _ => dot_mode(mode, dtype, row, a),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::quant::{dequant_row, dot_row};

    fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
        PLANT.with(|c| c.set(n));
        let r = f();
        PLANT.with(|c| c.set(0));
        r
    }

    /// Previous and current Q5_0 kernel on the same data, both integer modes: same bits?
    fn q5_0_same(row: &[u8], act: &Act) -> bool {
        // SAFETY: NEON is part of ARMv8; `sdot` only where the CPU has it; off ARM64 the instructions are emulated.
        unsafe {
            let mut same = dot_q5_0(row, act).to_bits() == dot_q5_0_previous(row, act).to_bits();
            #[cfg(target_arch = "aarch64")]
            let dp = std::arch::is_aarch64_feature_detected!("dotprod");
            #[cfg(not(target_arch = "aarch64"))]
            let dp = true;
            if dp {
                same &= dot_q5_0_dp(row, act).to_bits() == dot_q5_0_previous_dp(row, act).to_bits();
            }
            same
        }
    }

    /// The P19 decode gives the bits of the previous kernel: random blocks, all bits set, and ONE 5th bit set at a time (every one of the
    /// 32 positions), with activations that differ from element to element.
    #[test]
    fn q5_0_decode_equals_the_previous_kernel_bit_for_bit() {
        for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17), (28, 19)] {
            let (mut row, act, _) = sample(Dtype::Q5_0, nblocks, seed);
            assert!(q5_0_same(&row, &act), "random, {nblocks} blocks");
            for b in row.chunks_exact_mut(22) {
                b[2..].fill(0xFF);
            }
            assert!(q5_0_same(&row, &act), "all bits set, {nblocks} blocks");
        }
        let (_, act, _) = sample(Dtype::Q5_0, 1, 23);
        for j in 0..32 {
            let mut blk = [0u8; 22];
            blk[1] = 0x28;
            blk[2 + j / 8] = 1 << (j % 8);
            assert!(q5_0_same(&blk, &act), "5th bit of weight {j}");
        }
    }

    /// Teeth: a wrong table (the high half reads the bytes of the low half) and a wrong offset constant are caught by the comparison and by
    /// the self-test that runs on a real CPU (which is what sends a broken kernel back to the generic path).
    #[test]
    fn q5_0_planted_decode_bugs_are_caught() {
        let (row, act, _) = sample(Dtype::Q5_0, 6, 29);
        for n in [1u8, 2] {
            assert!(q5_0_same(&row, &act), "unplanted must pass");
            assert!(!with_plant(n, || q5_0_same(&row, &act)), "plant {n} was not caught");
            assert!(!with_plant(n, self_test), "plant {n} was not caught by the self-test");
        }
    }

    fn a69_batch_same(mode: Mode, dtype: Dtype, nblocks: usize) -> bool {
        let (row, _, _) = sample(dtype, nblocks, 41);
        let acts: Vec<Act> = (0..8).map(|k| sample(dtype, nblocks, 101 + 2 * k).1).collect();
        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
        // SAFETY: emulated off ARM; on ARM the caller asks only for the modes the CPU has
        let (g8, g4) = unsafe { (dot_n_mode::<8>(mode, dtype, &row, r8), dot_n_mode::<4>(mode, dtype, &row, r4)) };
        (0..8).all(|k| {
            let one = unsafe { dot_mode(mode, dtype, &row, r8[k]) }.to_bits();
            g8[k].to_bits() == one && (k > 3 || g4[k].to_bits() == one)
        })
    }

    fn a69_modes() -> Vec<Mode> {
        if cfg!(not(target_arch = "aarch64")) || cpu_has_dotprod() { vec![Mode::Legacy, Mode::Dotprod] } else { vec![Mode::Legacy] }
    }

    /// One row decoded once for 4 or 8 tokens gives the bits of one token at a time (a prompt read in a batch = token by token), in both modes;
    /// and a batch kernel that mixes up two tokens is caught, also by the self-test that runs on the real CPU.
    #[test]
    fn a69_batch_equals_one_at_a_time() {
        for mode in a69_modes() {
            for dtype in BATCH_MAIN {
                for nblocks in [1usize, 2, 3, 7] {
                    assert!(a69_batch_same(mode, dtype, nblocks), "{mode:?} {dtype:?} {nblocks}");
                }
            }
            for (n, dtype) in [(3u8, Dtype::Q8_0), (3, Dtype::Q4_0), (3, Dtype::Q5_0), (4, Dtype::Q4K), (5, Dtype::Q6K)] {
                assert!(!with_plant(n, || a69_batch_same(mode, dtype, 3)), "plant {n} {dtype:?}");
                assert!(!with_plant(n, || self_test_mode(mode)), "plant {n} {dtype:?} passed the self-test");
            }
        }
    }

    /// `BURITI_ARM_PLAIN_DECODE`: the row of the file gives the bits of the repacked tensor (its scalar reference).
    #[test]
    fn a69_plain_decode_gives_the_bits_of_the_repacked_tensor() {
        use super::super::neon_repack::neon_reference; // the same path in the ARM64 check crate
        use crate::native::repack::ArmKind;
        if !a69_modes().contains(&Mode::Dotprod) {
            return;
        }
        let same = |dtype, kind, seed| {
            let (row, act, _) = sample(dtype, 5, seed);
            unsafe { dot_plain_decode(dtype, &row, &act) }.to_bits() == neon_reference(kind, &row, &act).to_bits()
        };
        for seed in 1..20 {
            assert!(same(Dtype::Q8_0, ArmKind::Q8_0, seed) && same(Dtype::Q6K, ArmKind::Q6K, seed), "{seed}");
        }
        assert!(!with_plant(6, || same(Dtype::Q8_0, ArmKind::Q8_0, 1)));
    }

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

    // ---------------------------------------------------------------------------------------------------------------
    // dotprod (sdot) kernels: emulated off ARM by `vdotq_s32` of neon_emu.rs; on ARM the same tests run the real instruction.
    // ---------------------------------------------------------------------------------------------------------------

    /// Semantics of `vdotq_s32` on a hand-computed example: lane i sums the 4 consecutive products 4i..4i+3.
    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn vdotq_s32_semantics_by_hand() {
        use super::super::neon_emu::*;
        let a: [i8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let b: [i8; 16] = [1, -1, 1, -1, 2, 2, 2, 2, -3, 0, 3, 0, 127, -128, 127, -128];
        // lane0 = 1-2+3-4 = -2; lane1 = 2*(5+6+7+8) = 52; lane2 = -27+0+33+0 = 6;
        // lane3 = 127*13 - 128*14 + 127*15 - 128*16 = 1651 - 1792 + 1905 - 2048 = -284
        assert_eq!(vdotq_s32([10, 20, 30, 40], a, b), [8, 72, 36, -244]);
        assert_eq!(vdotq_s32([0; 4], a, b), [-2, 52, 6, -284]);
        // a lane-order bug (what a wrong emulation would do: the pairs of the vmull layout) gives a different answer
        let wrong = |acc: [i32; 4], a: [i8; 16], b: [i8; 16]| {
            let mut r = acc;
            for i in 0..4 {
                for j in [2 * i, 2 * i + 1, 8 + 2 * i, 9 + 2 * i] {
                    r[i] += a[j] as i32 * b[j] as i32;
                }
            }
            r
        };
        assert_ne!(wrong([0; 4], a, b), [-2, 52, 6, -284], "the planted wrong lane order must not match the by-hand values");
        // extremes do not overflow: 4 * (-128 * -128) per lane
        assert_eq!(vdotq_s32([0; 4], [-128; 16], [-128; 16]), [65536; 4]);
        assert_eq!(vdotq_s32([0; 4], [-128; 16], [127; 16]), [-65024; 4]);
    }

    #[cfg(target_arch = "aarch64")]
    unsafe fn lv32(x: [i32; 4]) -> int32x4_t {
        vld1q_s32(x.as_ptr())
    }
    #[cfg(target_arch = "aarch64")]
    unsafe fn lv8(x: [i8; 16]) -> int8x16_t {
        vld1q_s8(x.as_ptr())
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe fn lv32(x: [i32; 4]) -> [i32; 4] {
        x
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe fn lv8(x: [i8; 16]) -> [i8; 16] {
        x
    }

    /// The dot16 of the two modes: the total over the 4 lanes is the same integer (exact), also for the extreme values.
    #[test]
    fn dot16_modes_have_the_same_total() {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut cases: Vec<([i8; 16], [i8; 16])> = vec![([-128; 16], [-128; 16]), ([127; 16], [-128; 16]), ([-128; 16], [127; 16]), ([127; 16], [127; 16])];
        for _ in 0..500 {
            let mut a = [0i8; 16];
            let mut b = [0i8; 16];
            for i in 0..16 {
                a[i] = (next() & 0xFF) as u8 as i8;
                b[i] = match next() % 5 {
                    0 => -128,
                    1 => 127,
                    _ => (next() & 0xFF) as u8 as i8,
                };
            }
            cases.push((a, b));
        }
        for (a, b) in cases {
            let want: i32 = a.iter().zip(&b).map(|(&x, &y)| x as i32 * y as i32).sum();
            unsafe {
                // the emulator (x86) takes plain arrays, the real intrinsics (ARM64) take vector types: `lv32`/`lv8` build either one
                let acc = lv32([7, -9, 100, 3]);
                let (va, vb) = (lv8(a), lv8(b));
                let l = dot16::<false>(acc, va, vb);
                let d = dot16::<true>(acc, va, vb);
                assert_eq!(vaddvq_s32(l), want + 101);
                assert_eq!(vaddvq_s32(d), want + 101);
                assert_eq!(vaddvq_s32(dot32::<true>(va, vb, [3i8; 32].as_ptr())), vaddvq_s32(dot32::<false>(va, vb, [3i8; 32].as_ptr())));
            }
        }
    }

    /// Every kernel and every N: dotprod equals legacy (strictly for the formats that reduce the lanes to an integer; the
    /// other formats within float rounding), the dotprod batch kernels equal the dotprod single kernel strictly, on random data.
    #[test]
    fn dotprod_matches_legacy_random() {
        assert!(dotprod_matches_legacy(|_, v| v));
        assert!(self_test_mode(Mode::Dotprod));
        assert!(self_test_mode(Mode::Legacy));
    }

    /// Strict equality, with teeth: for the integer-reduced formats (Q4_K, Q6_K, Q2_K, Q3_K) the result bits are the same in both
    /// modes, for 1, 4 and 8 activations, on random rows and on extreme rows (weights and activations at -128/127).
    #[test]
    fn dotprod_bit_identical_to_legacy_integer_formats() {
        for dt in [Dtype::Q4K, Dtype::Q6K, Dtype::Q2K, Dtype::Q3K] {
            for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17)] {
                for extreme in [false, true] {
                    let (mut row, _, _) = sample(dt, nblocks, seed);
                    let mut acts: Vec<Act> = (0..8u64).map(|k| sample(dt, nblocks, seed.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
                    if extreme {
                        // all weight bits set (max quant values) and activations at the int8 extremes
                        let (_, bb) = dt.block();
                        for (i, v) in row.iter_mut().enumerate() {
                            let off = i % bb;
                            let is_scale = match dt {
                                Dtype::Q4K => off < 4,
                                Dtype::Q6K => off >= 208,
                                Dtype::Q2K => off >= 80,
                                _ => off >= 108,
                            };
                            if !is_scale && (seed + i as u64) % 3 != 0 {
                                *v = 0xFF;
                            }
                        }
                        for (k, a) in acts.iter_mut().enumerate() {
                            for (j, q) in a.q.iter_mut().enumerate() {
                                *q = if (j + k) % 2 == 0 { -128 } else { 127 };
                            }
                            // keep the bsums consistent with q (they feed the min terms of Q4_K / Q2_K)
                            let n = a.bsums.len();
                            for g in 0..n {
                                a.bsums[g] = a.q[g * 16..g * 16 + 16].iter().map(|&v| v as i16).sum();
                            }
                        }
                    }
                    let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
                    let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
                    unsafe {
                        for k in 0..8 {
                            let (l1, d1) = if matches!(dt, Dtype::Q2K | Dtype::Q3K) {
                                (dot_ik_n_mode::<1>(Mode::Legacy, dt, &row, [r8[k]])[0], dot_ik_n_mode::<1>(Mode::Dotprod, dt, &row, [r8[k]])[0])
                            } else {
                                (dot_mode(Mode::Legacy, dt, &row, r8[k]), dot_mode(Mode::Dotprod, dt, &row, r8[k]))
                            };
                            assert!(l1.to_bits() == d1.to_bits(), "{dt:?} extreme={extreme} blocks={nblocks} act {k}: legacy {l1} vs dotprod {d1}");
                        }
                        if matches!(dt, Dtype::Q2K | Dtype::Q3K) {
                            let (l8, d8) = (dot_ik_n_mode::<8>(Mode::Legacy, dt, &row, r8), dot_ik_n_mode::<8>(Mode::Dotprod, dt, &row, r8));
                            let (l4, d4) = (dot_ik_n_mode::<4>(Mode::Legacy, dt, &row, r4), dot_ik_n_mode::<4>(Mode::Dotprod, dt, &row, r4));
                            for k in 0..8 {
                                assert!(l8[k].to_bits() == d8[k].to_bits(), "{dt:?} x8 act {k}");
                                if k < 4 {
                                    assert!(l4[k].to_bits() == d4[k].to_bits(), "{dt:?} x4 act {k}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Q8_0, Q4_0, Q5_0, Q4_1 and MXFP4 convert each int32 lane to float, so the two lane layouts round differently: the
    /// dotprod result stays within float rounding of the legacy one (1e-5 of the sum of absolute terms) also on the extreme
    /// values, and the dotprod batch kernels equal the dotprod single kernel strictly.
    #[test]
    fn dotprod_close_to_legacy_lane_float_formats() {
        for dt in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4_1, Dtype::MXFP4] {
            for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (13, 17)] {
                for extreme in [false, true] {
                    let (row, _, x0) = sample(dt, nblocks, seed);
                    let mut acts: Vec<Act> = (0..8u64).map(|k| sample(dt, nblocks, seed.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
                    if extreme {
                        for (k, a) in acts.iter_mut().enumerate() {
                            for (j, q) in a.q.iter_mut().enumerate() {
                                *q = if (j + k) % 2 == 0 { -128 } else { 127 };
                            }
                            for g in 0..a.bsums.len() {
                                a.bsums[g] = a.q[g * 16..g * 16 + 16].iter().map(|&v| v as i16).sum();
                            }
                        }
                    }
                    let mut w = vec![0f32; x0.len()];
                    dequant_row(dt, &row, &mut w);
                    let scale: f32 = w.iter().map(|a| a.abs() * 1.01).sum::<f32>().max(1e-3);
                    let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
                    unsafe {
                        for k in 0..8 {
                            let l = dot_mode(Mode::Legacy, dt, &row, r8[k]);
                            let d = dot_mode(Mode::Dotprod, dt, &row, r8[k]);
                            assert!((l - d).abs() <= 1e-5 * scale, "{dt:?} extreme={extreme} act {k}: legacy {l} dotprod {d}");
                        }
                        if matches!(dt, Dtype::Q4_1 | Dtype::MXFP4) {
                            let d8 = dot_n_mode::<8>(Mode::Dotprod, dt, &row, r8);
                            let d4 = dot_n_mode::<4>(Mode::Dotprod, dt, &row, std::array::from_fn(|k| r8[k]));
                            for k in 0..8 {
                                let single = dot_n_mode::<1>(Mode::Dotprod, dt, &row, [r8[k]])[0];
                                assert!(d8[k].to_bits() == single.to_bits(), "{dt:?} dotprod x8 act {k}");
                                if k < 4 {
                                    assert!(d4[k].to_bits() == single.to_bits(), "{dt:?} dotprod x4 act {k}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The dotprod self-test and the cross-check have teeth: a broken dotprod kernel is noticed (one ulp for the strict
    /// formats, a large error for the others, NaN), and the legacy self-test is not affected by the dotprod hook.
    #[test]
    fn dotprod_self_test_detects_broken_kernels() {
        assert!(dotprod_matches_legacy(|_, v| v));
        for dt in [Dtype::Q4K, Dtype::Q6K, Dtype::Q2K, Dtype::Q3K] {
            assert!(!dotprod_matches_legacy(|d, v| if d == dt { f32::from_bits(v.to_bits() ^ 1) } else { v }), "{dt:?}: one ulp must be seen");
        }
        for dt in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4_1, Dtype::MXFP4] {
            assert!(!dotprod_matches_legacy(|d, v| if d == dt { v * 1.001 + 0.01 } else { v }), "{dt:?}: a 0.1% error must be seen");
            assert!(!dotprod_matches_legacy(|d, v| if d == dt { f32::NAN } else { v }));
        }
        assert!(!self_test_mode_with(Mode::Dotprod, |d, v| if d == Dtype::Q8_0 { v + 100.0 } else { v }));
    }

    /// Mode selection: the diagnostic switch, the CPU feature and the self-test verdict. A failed dotprod falls to legacy
    /// (never to the generic path from here), `legacy` forces legacy, and dotprod needs the CPU feature.
    #[test]
    fn mode_choice_and_env_parsing() {
        assert_eq!(parse_want(None), Want::Auto);
        assert_eq!(parse_want(Some("legacy")), Want::Legacy);
        assert_eq!(parse_want(Some(" DotProd ")), Want::Dotprod);
        assert_eq!(parse_want(Some("")), Want::Auto);
        assert_eq!(parse_want(Some("sve")), Want::Auto);
        assert_eq!(choose_mode(Want::Auto, true, true), Mode::Dotprod);
        assert_eq!(choose_mode(Want::Dotprod, true, true), Mode::Dotprod);
        assert_eq!(choose_mode(Want::Legacy, true, true), Mode::Legacy);
        assert_eq!(choose_mode(Want::Auto, true, false), Mode::Legacy, "self-test failed: legacy kernels");
        assert_eq!(choose_mode(Want::Dotprod, false, true), Mode::Legacy, "no dotprod on the CPU");
        assert_eq!(choose_mode(Want::Auto, false, false), Mode::Legacy);
        // off ARM the process mode is always legacy (the dotprod kernels run only when a test asks for them)
        #[cfg(not(target_arch = "aarch64"))]
        assert_eq!(active_mode(), Mode::Legacy);
    }

    /// Q5_1, IQ4_NL and Q5_K (ROADMAP items 33 and 34): the NEON kernels equal the generic (scalar) path BIT FOR BIT, for 1, 4 and 8
    /// activations, in both integer modes, on random rows and on extreme rows (all weight bits set, activations at -128/127).
    #[test]
    fn new_formats_equal_scalar_bit_for_bit() {
        for mode in [Mode::Legacy, Mode::Dotprod] {
            for dt in NEW_FORMATS {
                for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17)] {
                    for extreme in [false, true] {
                        let (mut row, _, _) = sample(dt, nblocks, seed);
                        let mut acts: Vec<Act> = (0..8u64).map(|k| sample(dt, nblocks, seed.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
                        if extreme {
                            let (_, bb) = dt.block();
                            for (i, v) in row.iter_mut().enumerate() {
                                let off = i % bb;
                                let n_head = if dt == Dtype::IQ4NL { 2 } else { 4 }; // the f16 scale(s) stay finite
                                if off >= n_head && (seed + i as u64) % 3 != 0 {
                                    *v = 0xFF;
                                }
                            }
                            for (k, a) in acts.iter_mut().enumerate() {
                                for (j, q) in a.q.iter_mut().enumerate() {
                                    *q = if (j + k) % 2 == 0 { -128 } else { 127 };
                                }
                                for g in 0..a.bsums.len() {
                                    a.bsums[g] = a.q[g * 16..g * 16 + 16].iter().map(|&v| v as i16).sum();
                                }
                            }
                        }
                        let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
                        let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
                        let (g8, g4) = unsafe { (dot_new_x::<8>(mode, dt, &row, r8), dot_new_x::<4>(mode, dt, &row, r4)) };
                        for k in 0..8 {
                            let want = super::super::dot_row_q_impl(dt, &row, &acts[k]);
                            let g1 = unsafe { dot_new_x::<1>(mode, dt, &row, [r8[k]]) }[0];
                            assert!(want.is_finite(), "{dt:?}: reference not finite");
                            assert!(g1.to_bits() == want.to_bits(), "{mode:?} {dt:?} extreme={extreme} blocks={nblocks} act {k}: x1 {g1} vs scalar {want}");
                            assert!(g8[k].to_bits() == want.to_bits(), "{mode:?} {dt:?} extreme={extreme} blocks={nblocks} act {k}: x8 {} vs scalar {want}", g8[k]);
                            if k < 4 {
                                assert!(g4[k].to_bits() == want.to_bits(), "{mode:?} {dt:?} extreme={extreme} blocks={nblocks} act {k}: x4 {} vs scalar {want}", g4[k]);
                            }
                        }
                        // the single public entry point (what the engine calls) agrees too
                        let top = unsafe { dot_mode(mode, dt, &row, r8[0]) };
                        assert!(top.to_bits() == g8[0].to_bits(), "{dt:?}: dot_mode differs from the batch kernel");
                    }
                }
            }
        }
    }

    /// Teeth for the layout of the new formats: flipping ANY single byte of a block (in several ways) changes the answer of the
    /// kernel exactly as it changes the scalar answer (a wrong index, shift or bit of `qh` would break equality for some byte), and
    /// most single-byte changes do change the answer (the test is not blind).
    #[test]
    fn new_formats_every_byte_of_a_block_is_read_correctly() {
        for dt in NEW_FORMATS {
            let (_, bb) = dt.block();
            let (row0, _, _) = sample(dt, 3, 9);
            let acts: Vec<Act> = (0..4u64).map(|k| sample(dt, 3, 9u64.wrapping_mul(31).wrapping_add(k * 977)).1).collect();
            let base: Vec<f32> = acts.iter().map(|a| super::super::dot_row_q_impl(dt, &row0, a)).collect();
            let mut changed = 0usize;
            let mut total = 0usize;
            for p in 0..bb {
                for flip in [0x01u8, 0x10, 0x80, 0xFF] {
                    let mut row = row0.clone();
                    row[bb + p] ^= flip; // the middle block
                    for mode in [Mode::Legacy, Mode::Dotprod] {
                        let got = unsafe { dot_new_x::<4>(mode, dt, &row, [&acts[0], &acts[1], &acts[2], &acts[3]]) };
                        for k in 0..4 {
                            let want = super::super::dot_row_q_impl(dt, &row, &acts[k]);
                            assert!(got[k].to_bits() == want.to_bits(), "{mode:?} {dt:?}: byte {p} ^ {flip:#x}, act {k}: NEON {} vs scalar {want}", got[k]);
                        }
                    }
                    total += 1;
                    if base.iter().zip(&acts).any(|(b, a)| b.to_bits() != super::super::dot_row_q_impl(dt, &row, a).to_bits()) {
                        changed += 1;
                    }
                }
            }
            assert!(changed * 10 >= total * 9, "{dt:?}: only {changed} of {total} single-byte changes alter the result: the test is too blind");
        }
    }

    /// The self-test of the new formats passes in both modes and has teeth (one ulp, NaN, per format); the older self-tests are not
    /// affected by the new formats' hook.
    #[test]
    fn new_formats_self_test_has_teeth() {
        for mode in [Mode::Legacy, Mode::Dotprod] {
            assert!(self_test_new_mode_with(mode, |_, v| v));
            for dt in NEW_FORMATS {
                assert!(!self_test_new_mode_with(mode, |d, v| if d == dt { f32::from_bits(v.to_bits() ^ 1) } else { v }), "{mode:?} {dt:?}: one ulp");
                assert!(!self_test_new_mode_with(mode, |d, v| if d == dt { f32::NAN } else { v }), "{mode:?} {dt:?}: NaN");
            }
        }
        assert!(self_test());
        assert!(is_new_format(Dtype::Q5_1) && is_new_format(Dtype::IQ4NL) && is_new_format(Dtype::Q5K) && !is_new_format(Dtype::Q4K));
        assert!(supports(Dtype::Q5_1) && supports(Dtype::IQ4NL) && supports(Dtype::Q5K));
    }

    /// And the new kernels stay near the float reference (the activation quantization is common to every engine).
    #[test]
    fn new_formats_near_float_reference() {
        for dt in NEW_FORMATS {
            for (nblocks, seed) in [(1usize, 7u64), (3, 11), (6, 13), (10, 17)] {
                let (row, act, x) = sample(dt, nblocks, seed);
                let want = dot_row(dt, &row, &x);
                let mut w = vec![0f32; x.len()];
                dequant_row(dt, &row, &mut w);
                let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
                let got = unsafe { dot_mode_any(Mode::Dotprod, dt, &row, &act) };
                assert!((got - want).abs() <= 0.02 * scale + 1e-3, "{dt:?} blocks={nblocks}: reference {want}, NEON {got}, scale {scale}");
            }
        }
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
            let s = vaddvq_s32(dot16::<false>(vdupq_n_s32(0), a, b));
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
