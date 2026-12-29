//! Optional 8-bit KV cache (`kv_type = "q8_0"`): K and V are stored as Q8_0-like blocks (32 values = one f16 scale + 32 signed
//! bytes, 34 bytes instead of 64 for f16: 53% of the f16 size) and the attention reads them directly.
//!
//! It is an APPROXIMATION (rounding error of up to half a step of each block, `amax / 254`), unlike the default f16 cache, so it
//! is opt-in. The blocks run along the head dimension (`head_dim` must be a multiple of 32; the other models keep the f16 cache).
//! Batch prefill and token-by-token decoding call the very same quantizer and the very same attention function, so the cache
//! bytes and the results are identical between them (the tests demand it), exactly as for the f16 cache.

use super::{
    f16::f32_to_f16,
    kvq4::Q4Blk,
    quant::f16_to_f32,
    vmath::{attend_group_capped, attend_group_q8_capped, MAX_HEAD_DIM},
};

/// Values per block.
pub const QB: usize = 32;

/// One block: the f16 scale (bits) and 32 quantized values; `value = scale * q`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Q8Blk {
    pub d: u16,
    pub q: [i8; QB],
}

impl Q8Blk {
    pub const ZERO: Q8Blk = Q8Blk { d: 0, q: [0; QB] };
}

/// Bytes one block takes (a block of 32 f16 values takes 64).
pub const BLOCK_BYTES: usize = std::mem::size_of::<Q8Blk>();

/// Which cache the user asked for. Anything but `"q8_0"` means f16.
pub fn is_q8(kv_type: &str) -> bool {
    kv_type.trim().eq_ignore_ascii_case("q8_0")
}

/// The one rule for "can this model keep an 8-bit cache?" (the engine's `Model::supports_kv_q8` and the memory plans use it, so a
/// plan equals what really happens): `head_dim` a multiple of 32 and within the attention scratch, and not a model with the
/// recurrent layers of Qwen3.5 (`hybrid`) or gpt-oss.
pub fn eligible(head_dim: usize, hybrid_or_oss: bool) -> bool {
    head_dim % QB == 0 && head_dim > 0 && head_dim <= MAX_HEAD_DIM && !hybrid_or_oss
}

/// `eligible` from what a GGUF header says: the architecture name (`general.architecture`) and the head dimension.
pub fn eligible_arch(arch: &str, head_dim: u64) -> bool {
    eligible(usize::try_from(head_dim).unwrap_or(usize::MAX), matches!(arch, "qwen35" | "qwen35moe" | "qwen3next" | "qwen4exp" | "gpt-oss" | "deepseek2" | "mistral4" | "gemma4" | "lfm2" | "lfm2moe" | "lfm3" | "bailingmoe3" | "nemotron_h" | "nemotron_h_moe" | "nemochonk" | "laguna" | "minicpm5_moe"))
}

/// Memory plan: the bytes of a KV cache that takes `f16_bytes` as f16, when it is 8-bit blocks instead (34 bytes per 32 values
/// against 64: 53.1%). Whole blocks only, since `head_dim` is a multiple of 32 whenever this applies.
pub fn plan_bytes(f16_bytes: u64, q8: bool) -> u64 {
    if q8 {
        (f16_bytes as u128 * BLOCK_BYTES as u128 / (QB as u128 * 2)) as u64
    } else {
        f16_bytes
    }
}

/// Quantizes `src` (a multiple of 32 values) into `dst` (`src.len() / 32` blocks). The scale is rounded to f16 FIRST and the
/// values are quantized with that rounded scale, so the stored pair is self-consistent.
pub fn quantize_row(src: &[f32], dst: &mut [Q8Blk]) {
    debug_assert_eq!(src.len(), dst.len() * QB);
    for (blk, x) in dst.iter_mut().zip(src.chunks_exact(QB)) {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = f16_to_f32(f32_to_f16(amax / 127.0));
        blk.d = f32_to_f16(d);
        if d == 0.0 {
            blk.q = [0; QB];
            continue;
        }
        let inv = 1.0 / d;
        for (q, &v) in blk.q.iter_mut().zip(x) {
            *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

/// The values of one block (reference for the tests and for the generic attention).
#[inline]
pub fn dequant_block(b: &Q8Blk, out: &mut [f32]) {
    let d = f16_to_f32(b.d);
    for (o, &q) in out.iter_mut().zip(&b.q) {
        *o = d * q as f32;
    }
}

/// Where the K and V rows of one layer are: f16 (the default), Q8 blocks or Q4 blocks (`kvq4.rs`; `rot`: they were rotated).
pub enum KvView<'a> {
    F16 { k: &'a [u16], v: &'a [u16] },
    Q8 { k: &'a [Q8Blk], v: &'a [Q8Blk] },
    Q4 { k: &'a [Q4Blk], v: &'a [Q4Blk], rot: bool },
}

impl KvView<'_> {
    /// One token's attention for a KV head group, over the positions `t0 ..= t0 + pos_rel` (`t0` is the start of the sliding
    /// window, 0 for a full layer). Same contract as `vmath::attend_group_capped`, with `kv_dim` in values (not in blocks).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn attend(&self, q: &[f32], t0: usize, pos_rel: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
        match self {
            KvView::F16 { k, v } => attend_group_capped(q, &k[t0 * kv_dim..], &v[t0 * kv_dim..], pos_rel, g, group, hd, kv_dim, scale, cap, scores, out),
            KvView::Q8 { k, v } => {
                let o = t0 * kv_dim / QB;
                attend_group_q8_capped(q, &k[o..], &v[o..], pos_rel, g, group, hd, kv_dim, scale, cap, scores, out)
            }
            KvView::Q4 { k, v, rot } => {
                let o = t0 * kv_dim / QB;
                super::kvq4::attend(q, &k[o..], &v[o..], pos_rel, g, group, hd, kv_dim, scale, cap, *rot, scores, out)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    /// The planner rule: q8 only for a multiple of 32 within the scratch, never for the hybrid models and gpt-oss; the size is
    /// 34/64 of the f16 one, exactly.
    #[test]
    fn plan_rule_and_size() {
        for (hd, special, want) in [(64usize, false, true), (128, false, true), (256, false, true), (96, false, true), (80, false, false), (64, true, false), (0, false, false), (544, false, false), (50, false, false)] {
            assert_eq!(eligible(hd, special), want, "head_dim {hd} special {special}");
        }
        assert!(eligible_arch("llama", 64) && eligible_arch("gemma3", 256) && eligible_arch("qwen3", 128));
        assert!(!eligible_arch("qwen35", 256) && !eligible_arch("qwen35moe", 256) && !eligible_arch("qwen3next", 256) && !eligible_arch("gpt-oss", 64) && !eligible_arch("lfm2", 64));
        assert_eq!(plan_bytes(64 * 1000, true), 34 * 1000);
        assert_eq!(plan_bytes(64 * 1000, false), 64 * 1000);
        assert_eq!(plan_bytes(0, true), 0);
        assert_eq!(plan_bytes(u64::MAX / 2, true), ((u64::MAX / 2) as u128 * 34 / 64) as u64, "no overflow");
    }

    #[test]
    fn block_is_34_bytes() {
        assert_eq!(BLOCK_BYTES, 34);
    }

    /// Round trip: every value is within half a quantization step of the original, zeros stay zeros, the peak is exact to the
    /// scale's f16 rounding, and tiny or huge blocks do not produce NaN or overflow.
    #[test]
    fn roundtrip_error_is_half_a_step() {
        let mut s = 5u64;
        for scale in [1e-3f32, 1.0, 40.0, 3000.0, 1e6] {
            let x: Vec<f32> = (0..256).map(|_| lcg(&mut s) * scale).collect();
            let mut blks = vec![Q8Blk::ZERO; 8];
            quantize_row(&x, &mut blks);
            for (b, xs) in blks.iter().zip(x.chunks(QB)) {
                let mut y = [0f32; QB];
                dequant_block(b, &mut y);
                let d = f16_to_f32(b.d);
                for (a, c) in xs.iter().zip(&y) {
                    assert!((a - c).abs() <= 0.5 * d * 1.0001 + 1e-30, "scale {scale}: {a} vs {c} (step {d})");
                    assert!(c.is_finite());
                }
            }
        }
        // a block whose peak is below ~4e-6 (its scale would be an f16 subnormal or zero) is stored as zeros: a documented limit,
        // far below any real K/V value
        let mut b = [Q8Blk::ZERO];
        quantize_row(&[1e-7; QB], &mut b);
        assert_eq!(b[0], Q8Blk::ZERO);
        quantize_row(&[0.0; QB], &mut b);
        assert_eq!(b[0], Q8Blk::ZERO);
    }

    /// The attention on the q8 cache equals the attention on the f16 cache of the DEQUANTIZED values (the same numbers go in),
    /// so the only approximation is the storage rounding; AVX2 and generic paths agree.
    #[test]
    fn q8_attention_equals_f16_attention_of_the_dequantized_cache() {
        use crate::native::f16::f32_to_f16;
        let mut s = 9u64;
        for (group, hd, pos, n_kv, g, t0) in [(4usize, 64usize, 37usize, 2usize, 1usize, 0usize), (7, 64, 100, 3, 2, 5), (2, 128, 20, 2, 0, 0), (6, 32, 0, 1, 0, 0), (1, 96, 70, 2, 1, 9)] {
            let kv_dim = n_kv * hd;
            let n = t0 + pos + 3;
            let kx: Vec<f32> = (0..n * kv_dim).map(|_| lcg(&mut s) * 2.0).collect();
            let vx: Vec<f32> = (0..n * kv_dim).map(|_| lcg(&mut s)).collect();
            let (mut kq, mut vq) = (vec![Q8Blk::ZERO; n * kv_dim / QB], vec![Q8Blk::ZERO; n * kv_dim / QB]);
            for t in 0..n {
                quantize_row(&kx[t * kv_dim..(t + 1) * kv_dim], &mut kq[t * kv_dim / QB..(t + 1) * kv_dim / QB]);
                quantize_row(&vx[t * kv_dim..(t + 1) * kv_dim], &mut vq[t * kv_dim / QB..(t + 1) * kv_dim / QB]);
            }
            let deq = |b: &[Q8Blk]| -> Vec<u16> {
                let mut f = vec![0f32; b.len() * QB];
                for (i, blk) in b.iter().enumerate() {
                    dequant_block(blk, &mut f[i * QB..(i + 1) * QB]);
                }
                f.iter().map(|&v| f32_to_f16(v)).collect()
            };
            // (the f16 copy of a dequantized value is not exact, so compare with a tolerance: the point is the same numbers)
            let (kd, vd) = (deq(&kq), deq(&vq));
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            for cap in [0.0f32, 3.0] {
                let (mut s1, mut s2) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
                let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
                KvView::Q8 { k: &kq, v: &vq }.attend(&q, t0, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1);
                KvView::F16 { k: &kd, v: &vd }.attend(&q, t0, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
                for (a, b) in o1.iter().zip(&o2) {
                    assert!((a - b).abs() <= 2e-3 * (1.0 + b.abs()), "group={group} hd={hd} pos={pos} t0={t0} cap={cap}: {a} vs {b}");
                }
            }
        }
    }

    /// The generic (non-SIMD) q8 attention gives the same numbers as the AVX2 one.
    #[test]
    fn q8_attention_generic_matches_simd() {
        use crate::native::vmath::{attend_group_q8_capped, attend_group_q8_generic};
        let mut s = 21u64;
        for (group, hd, pos) in [(4usize, 64usize, 50usize), (3, 128, 9), (1, 32, 0), (5, 96, 33)] {
            let (n_kv, g) = (2usize, 1usize);
            let kv_dim = n_kv * hd;
            let n = pos + 2;
            let kx: Vec<f32> = (0..n * kv_dim).map(|_| lcg(&mut s) * 2.0).collect();
            let (mut kq, mut vq) = (vec![Q8Blk::ZERO; n * kv_dim / QB], vec![Q8Blk::ZERO; n * kv_dim / QB]);
            for t in 0..n {
                quantize_row(&kx[t * kv_dim..(t + 1) * kv_dim], &mut kq[t * kv_dim / QB..(t + 1) * kv_dim / QB]);
                let vx: Vec<f32> = (0..kv_dim).map(|_| lcg(&mut s)).collect();
                quantize_row(&vx, &mut vq[t * kv_dim / QB..(t + 1) * kv_dim / QB]);
            }
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let (mut s1, mut s2) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
            let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
            attend_group_q8_capped(&q, &kq, &vq, pos, g, group, hd, kv_dim, scale, 0.0, &mut s1, &mut o1);
            attend_group_q8_generic(&q, &kq, &vq, pos, g, group, hd, kv_dim, scale, 0.0, &mut s2, &mut o2);
            for (a, b) in o1.iter().zip(&o2) {
                assert!((a - b).abs() <= 2e-5 * (1.0 + b.abs()), "group={group} hd={hd} pos={pos}: {a} vs {b}");
            }
        }
    }
}
