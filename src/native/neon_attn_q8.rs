//! NEON attention for the 8-bit (q8_0) KV cache (ARM64; ROADMAP item 16). `attend_group_q8_capped` fell back to the generic code on ARM;
//! this is the NEON twin of `attend_group_q8_avx2` built on the f16 NEON attention of `neon_attn.rs` (D215): the K rows of four
//! positions are expanded to f32 once (`d * q`, one multiply, exact as in `expand_q8`: an int8 converts to f32 exactly and the block
//! scale is applied by one rounding), the scores are done by `neon_attn::score_lanes_x4` / `score_lanes` (the SAME functions as the
//! f16 attention), and the weighted sum of V keeps its accumulators in registers over all positions, expanding each V block in registers.
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware and no speed was measured (every speed
//! statement is "expected, not measured"). Shown, through the emulator of `neon_emu.rs` on x86 and the aarch64 type check of
//! `tools/verify-neon-aarch64/lib.rs`: the kernel equals, bit for bit, `attend_group_q8_reference_lanes` (plain Rust with the lane
//! arithmetic below), and stays within the usual tolerance (2e-5 relative) of the generic code `attend_group_q8_generic`. It is NOT
//! bit-identical to the generic code (fused multiply-adds and lane sums, like the f16 NEON and the q8 AVX2 attention), and no
//! change to the generic path is needed: the q8 cache is an approximation by design and one function serves a batch and a single
//! token, so they agree bit for bit. At run time on ARM64 the first use runs `self_test`; a failure or `BURITI_FORCE_GENERIC` sends
//! the attention back to the generic path.
//!
//! **Arithmetic (the contract of the reference).** Same as `neon_attn.rs` for the f16 cache, with every cache value replaced by
//! `f16_to_f32(block.d) * (q as f32)` (computed once per value, not fused with anything). Score: 4 accumulators of 4 lanes, `a_i =
//! fma(q, k, a_i)` per 16 dimensions, one 8-dimension remainder to `a0` and `a1`, `((a0 + a1) + (a2 + a3))` lane by lane, then
//! `((v0 + v1) + (v2 + v3)) * scale`. Output element (j, d) starts at 0 and receives `fma(p_t, v_t[d], acc)` for t = 0, 1, 2, ...
//! The softmax and the soft capping are the scalar functions of `vmath.rs`.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "neon_emu.rs"]
mod emu;
#[cfg(not(target_arch = "aarch64"))]
use emu::*;

use super::neon_attn::{score_lanes, score_lanes_x4};
use super::{Q8Blk, MAX_HEAD_DIM, QB};
use crate::native::quant::f16_to_f32;

// Test hook (tests only); see `neon_gdn.rs`. Environment variable: `BURITI_PLANT_A21_Q8ATTN=<n>`.
#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn env_plant() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A21_Q8ATTN").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
}
#[inline(always)]
fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        PLANT.with(|c| c.get() == _n) || env_plant() == _n
    }
    #[cfg(not(test))]
    false
}

/// 8 signed bytes at `p` as two f32 vectors times the block scale `d` (lanes 0..4 and 4..8; exact conversion, then one multiply).
#[inline(always)]
unsafe fn expand8(p: *const i8, d: f32) -> (float32x4_t, float32x4_t) {
    let s16 = vmovl_s8(vld1_s8(p));
    let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(s16)));
    let hi = vcvtq_f32_s32(vmovl_high_s16(s16));
    if plant(1) {
        // planted: the halves swapped
        return (vmulq_n_f32(hi, d), vmulq_n_f32(lo, d));
    }
    (vmulq_n_f32(lo, d), vmulq_n_f32(hi, d))
}

/// The `hd / 32` blocks at `src` expanded to `hd` f32 at `dst`.
#[inline(always)]
unsafe fn expand_row(src: *const Q8Blk, dst: *mut f32, hd: usize) {
    for b in 0..hd / QB {
        let blk = src.add(b);
        let d = f16_to_f32((*blk).d);
        for c in 0..4 {
            let (lo, hi) = expand8((*blk).q.as_ptr().add(c * 8), d);
            vst1q_f32(dst.add(b * QB + c * 8), lo);
            vst1q_f32(dst.add(b * QB + c * 8 + 4), hi);
        }
    }
}

/// One pass of the weighted sum of V: `J` heads times ONE block (32 dimensions) from block `blk0` of every position's row (`blk_stride`
/// blocks per position), accumulated in registers over all `np` positions. `sc` = the softmax weights of the first head (head stride
/// `np`), `o` = its output (head stride `hd`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_pass_q8<const J: usize>(vq: *const Q8Blk, blk0: usize, blk_stride: usize, sc: *const f32, np: usize, o: *mut f32, hd: usize) {
    let mut acc = [[vdupq_n_f32(0.0); 8]; J];
    for t in 0..np {
        let blk = vq.add(t * blk_stride + blk0);
        let d = if plant(3) { 1.0 } else { f16_to_f32((*blk).d) };
        let mut v = [vdupq_n_f32(0.0); 8];
        for c in 0..4 {
            let (lo, hi) = expand8((*blk).q.as_ptr().add(c * 8), d);
            v[2 * c] = lo;
            v[2 * c + 1] = hi;
        }
        for j in 0..J {
            let p = *sc.add((if plant(2) { J - 1 - j } else { j }) * np + t);
            for w in 0..8 {
                acc[j][w] = vfmaq_n_f32(acc[j][w], v[w], p);
            }
        }
    }
    for j in 0..J {
        for w in 0..8 {
            vst1q_f32(o.add(j * hd + w * 4), acc[j][w]);
        }
    }
}

/// `attend_group_q8_capped` on ARM64 (see the module comment). Same contract and bounds as the generic function; `hd` must be a multiple
/// of 32 and at most `MAX_HEAD_DIM`, `kv_dim` a multiple of 32 (the caller checks).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attend_group_q8_neon(q: &[f32], kc: &[Q8Blk], vc: &[Q8Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    assert!(hd <= MAX_HEAD_DIM && hd % QB == 0 && hd > 0 && kv_dim % QB == 0);
    let np = pos + 1;
    assert!(q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * np);
    assert!(kc.len() >= (pos * kv_dim + (g + 1) * hd) / QB && vc.len() >= (pos * kv_dim + (g + 1) * hd) / QB);
    let bs = kv_dim / QB; // blocks per position
    let hb = g * hd / QB; // first block of the head inside a position
    let mut buf = [0f32; MAX_HEAD_DIM];
    // 1) scores
    let mut t = 0;
    if np >= 4 {
        let mut buf4 = [0f32; 4 * MAX_HEAD_DIM];
        while t + 4 <= np {
            for r in 0..4 {
                expand_row(kc.as_ptr().add((t + r) * bs + hb), buf4.as_mut_ptr().add(r * MAX_HEAD_DIM), hd);
            }
            for j in 0..group {
                let v = score_lanes_x4(q.as_ptr().add(j * hd), buf4.as_ptr(), hd);
                let p01 = vpaddq_f32(v[0], v[1]);
                let p23 = vpaddq_f32(v[2], v[3]);
                let s = if plant(5) { vpaddq_f32(p23, p01) } else { vpaddq_f32(p01, p23) };
                vst1q_f32(scores.as_mut_ptr().add(j * np + t), vmulq_n_f32(s, scale));
            }
            t += 4;
        }
    }
    while t < np {
        if plant(4) && t + 1 == np && np > 4 {
            break; // planted: the last tail position is left unscored
        }
        expand_row(kc.as_ptr().add(t * bs + hb), buf.as_mut_ptr(), hd);
        for j in 0..group {
            let v = score_lanes(q.as_ptr().add(j * hd), buf.as_ptr(), hd);
            let p = vpaddq_f32(v, v);
            *scores.get_unchecked_mut(j * np + t) = vgetq_lane_f32::<0>(vpaddq_f32(p, p)) * scale;
        }
        t += 1;
    }
    // 2) soft capping and the softmax of every head: the scalar functions (the same code on every path)
    super::soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        super::softmax_scalar(&mut scores[j * np..(j + 1) * np]);
    }
    // 3) the weighted sum of V: two heads and one block (32 dimensions) per pass
    let mut j0 = 0;
    while j0 < group {
        let jn = (group - j0).min(2);
        for cb in 0..hd / QB {
            let sc = scores.as_ptr().add(j0 * np);
            let o = out.as_mut_ptr().add(j0 * hd + cb * QB);
            if jn == 2 {
                pv_pass_q8::<2>(vc.as_ptr(), hb + cb, bs, sc, np, o, hd);
            } else {
                pv_pass_q8::<1>(vc.as_ptr(), hb + cb, bs, sc, np, o, hd);
            }
        }
        j0 += jn;
    }
}

/// The reference: plain Rust with the arithmetic order of the module comment (fused multiply-adds through `f32::mul_add`). The kernel
/// must equal it BIT FOR BIT. Used by the self-test and by the tests.
#[allow(clippy::too_many_arguments)]
pub fn attend_group_q8_reference_lanes(q: &[f32], kc: &[Q8Blk], vc: &[Q8Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    let np = pos + 1;
    let row = |c: &[Q8Blk], t: usize| -> Vec<f32> {
        let b0 = (t * kv_dim + g * hd) / QB;
        let mut r = Vec::with_capacity(hd);
        for blk in &c[b0..b0 + hd / QB] {
            let d = f16_to_f32(blk.d);
            for &x in &blk.q {
                r.push(d * x as f32);
            }
        }
        r
    };
    for t in 0..np {
        let k = row(kc, t);
        for j in 0..group {
            let qj = &q[j * hd..(j + 1) * hd];
            let mut a = [[0f32; 4]; 4];
            let mut c = 0;
            while c + 16 <= hd {
                for i in 0..4 {
                    for l in 0..4 {
                        a[i][l] = qj[c + 4 * i + l].mul_add(k[c + 4 * i + l], a[i][l]);
                    }
                }
                c += 16;
            }
            if c + 8 <= hd {
                for i in 0..2 {
                    for l in 0..4 {
                        a[i][l] = qj[c + 4 * i + l].mul_add(k[c + 4 * i + l], a[i][l]);
                    }
                }
            }
            let v: Vec<f32> = (0..4).map(|l| (a[0][l] + a[1][l]) + (a[2][l] + a[3][l])).collect();
            scores[j * np + t] = ((v[0] + v[1]) + (v[2] + v[3])) * scale;
        }
    }
    super::soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        super::softmax_scalar(&mut scores[j * np..(j + 1) * np]);
    }
    for j in 0..group {
        let mut acc = vec![0f32; hd];
        for t in 0..np {
            let v = row(vc, t);
            for d in 0..hd {
                acc[d] = scores[j * np + t].mul_add(v[d], acc[d]);
            }
        }
        out[j * hd..(j + 1) * hd].copy_from_slice(&acc);
    }
}

/// Deterministic test data: queries and Q8 blocks (random bytes, f16 scales of different sizes).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn sample(group: usize, hd: usize, pos: usize, n_kv: usize, seed: u64) -> (Vec<f32>, Vec<Q8Blk>, Vec<Q8Blk>) {
    use crate::native::f16::f32_to_f16;
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let kv_dim = n_kv * hd;
    let ctx = pos + 4;
    let mut blocks = |n: usize, amp: f32| -> Vec<Q8Blk> {
        (0..n)
            .map(|_| {
                let mut b = Q8Blk::ZERO;
                b.d = f32_to_f16(amp * (1 + next() % 100) as f32 / 12700.0);
                for x in b.q.iter_mut() {
                    *x = ((next() % 255) as i64 - 127) as i8;
                }
                b
            })
            .collect()
    };
    let kc = blocks(ctx * kv_dim / QB, 2.0);
    let vc = blocks(ctx * kv_dim / QB, 1.0);
    let q: Vec<f32> = (0..group * hd).map(|_| ((next() % 20001) as f32 / 10000.0) - 1.0).collect();
    (q, kc, vc)
}

/// Run once at the first use on ARM64: the kernel against the reference (exactly) and against the generic code (tolerance), on cases with
/// full 4-position blocks, a tail, an odd number of heads, soft capping and several blocks per head.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn self_test() -> bool {
    for (group, hd, pos, cap) in [(3usize, 96usize, 10usize, 0.0f32), (2, 64, 5, 3.0), (1, 32, 0, 0.0)] {
        let (n_kv, g) = (2usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 0xC0FF_EE11 ^ (hd as u64 * 31 + pos as u64));
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut s1, mut s2, mut s3) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
        let (mut o1, mut o2, mut o3) = (vec![0f32; group * hd], vec![0f32; group * hd], vec![0f32; group * hd]);
        // SAFETY: NEON is part of ARMv8; on other CPUs (tests) the instructions are emulated.
        unsafe { attend_group_q8_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1) };
        attend_group_q8_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
        super::attend_group_q8_generic(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s3, &mut o3);
        if o1.iter().zip(&o2).any(|(a, b)| a.to_bits() != b.to_bits()) || s1.iter().zip(&s2).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return false;
        }
        if o1.iter().zip(&o3).any(|(a, b)| !a.is_finite() || (a - b).abs() > 2e-5 * (1.0 + b.abs())) {
            return false;
        }
    }
    true
}

/// Is the NEON q8 attention in use in this process? ARM64 only; decided once (`BURITI_FORCE_GENERIC` and a failed self-test switch it off).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            if crate::native::force_generic() {
                return false;
            }
            let ok = self_test();
            if ok {
                eprintln!("[native] NEON attention (q8_0 KV cache): on (self-test passed)");
            } else {
                eprintln!("[native] warning: the NEON q8 attention failed the self-test; using the generic attention (slower)");
            }
            ok
        })
    }
    #[cfg(not(target_arch = "aarch64"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
        PLANT.with(|c| c.set(n));
        let r = f();
        PLANT.with(|c| c.set(0));
        r
    }

    /// (kernel scores and output, reference scores and output) for one case.
    fn run_both(group: usize, hd: usize, pos: usize, cap: f32, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let (n_kv, g) = (2usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, seed);
        let scale = 1.0 / (hd as f32).sqrt();
        let np = pos + 1;
        let (mut s1, mut s2) = (vec![0f32; group * np], vec![0f32; group * np]);
        let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
        unsafe { attend_group_q8_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1) };
        attend_group_q8_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
        (s1, o1, s2, o2)
    }

    fn identical(r: &(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)) -> bool {
        r.0.iter().zip(&r.2).all(|(a, b)| a.to_bits() == b.to_bits()) && r.1.iter().zip(&r.3).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    /// Shapes: heads (odd and even, 1 and 7), head sizes of 1 to 4 blocks, positions with and without a 4-position tail, soft capping.
    const CASES: [(usize, usize, usize, f32); 12] = [(1, 32, 0, 0.0), (2, 32, 3, 0.0), (3, 64, 4, 0.0), (4, 64, 5, 3.0), (7, 64, 37, 0.0), (2, 96, 8, 0.0), (3, 96, 10, 3.0), (1, 128, 1, 0.0), (5, 128, 19, 0.0), (6, 128, 33, 2.0), (2, 32, 6, 0.0), (3, 64, 9, 0.0)];

    #[test]
    fn neon_q8_attention_equals_the_lane_reference_bit_for_bit() {
        for (i, (group, hd, pos, cap)) in CASES.iter().enumerate() {
            assert!(identical(&run_both(*group, *hd, *pos, *cap, 40 + i as u64)), "group={group} hd={hd} pos={pos} cap={cap}");
        }
    }

    #[test]
    fn neon_q8_attention_matches_the_generic_code_within_tolerance() {
        for (i, (group, hd, pos, cap)) in CASES.iter().enumerate() {
            let (n_kv, g) = (2usize, 1usize);
            let kv_dim = n_kv * hd;
            let (q, kc, vc) = sample(*group, *hd, *pos, n_kv, 90 + i as u64);
            let scale = 1.0 / (*hd as f32).sqrt();
            let np = pos + 1;
            let (mut s1, mut s2) = (vec![0f32; group * np], vec![0f32; group * np]);
            let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
            unsafe { attend_group_q8_neon(&q, &kc, &vc, *pos, g, *group, *hd, kv_dim, scale, *cap, &mut s1, &mut o1) };
            super::super::attend_group_q8_generic(&q, &kc, &vc, *pos, g, *group, *hd, kv_dim, scale, *cap, &mut s2, &mut o2);
            for (a, b) in o1.iter().zip(&o2) {
                assert!(a.is_finite() && (a - b).abs() <= 2e-5 * (1.0 + b.abs()), "group={group} hd={hd} pos={pos}: {a} vs {b}");
            }
        }
    }

    /// The blocks must really be read as `d * q` with the scale of the block of the right head and position: an independent check of the
    /// reference itself, with one position and one head (the output is exactly the V row, since the only weight is 1).
    #[test]
    fn one_position_returns_the_dequantized_v_row() {
        let (group, hd, pos, n_kv, g) = (1usize, 64usize, 0usize, 2usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 7);
        let mut sc = vec![0f32; 1];
        let mut out = vec![0f32; hd];
        unsafe { attend_group_q8_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, 0.125, 0.0, &mut sc, &mut out) };
        for b in 0..hd / QB {
            let blk = &vc[(g * hd) / QB + b];
            let d = f16_to_f32(blk.d);
            for i in 0..QB {
                assert_eq!(out[b * QB + i].to_bits(), (d * blk.q[i] as f32).to_bits(), "block {b} lane {i}");
            }
        }
    }

    #[test]
    fn self_test_passes_on_the_emulator() {
        assert!(self_test());
    }

    /// Every planted defect must change the bits on at least one case.
    #[test]
    fn planted_defects_are_caught() {
        for p in 1..=5u8 {
            let caught = with_plant(p, || CASES.iter().enumerate().any(|(i, (group, hd, pos, cap))| !identical(&run_both(*group, *hd, *pos, *cap, 40 + i as u64))));
            assert!(caught, "planted defect {p} was not caught");
            assert!(!with_plant(p, self_test), "self-test passed with planted defect {p}");
        }
    }
}
