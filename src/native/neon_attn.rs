//! NEON attention for the f16 KV cache (ARM64; ROADMAP item 31). `attend_group` fell back to the scalar code on ARM; this is the same
//! design as the x86 kernel of D211/D212: the scores of FOUR positions per pass (the four K rows are converted from f16 once for the
//! whole head group, every query vector is loaded once per four positions, the four horizontal sums are done together), and the
//! weighted sum of V with the accumulators kept in registers over all positions (two heads and up to 32 dimensions per pass).
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware. What is proven, through the emulator of
//! `neon_emu.rs` on x86 and by the aarch64 type-check of `tools/verify-neon-aarch64/lib.rs`: (1) the kernel gives, bit for bit, the
//! result of `attend_group_reference_lanes`, a plain-Rust function with the same arithmetic order (the same lane layout, the same fused
//! multiply-adds through `f32::mul_add`, the same reductions), for many head groups, head sizes, positions and soft capping; (2) the
//! score of a position does not depend on how the positions are blocked (the 4-position pass and the 1-position tail do the same
//! operations, so a token processed alone or inside a prefill batch gets the same bits: both go through this ONE function); (3) it
//! stays within the usual tolerance of the scalar code (`attention_matches_scalar` uses 2e-5 relative). Speed is NOT known: every speed
//! statement is "expected, not measured". At run time on ARM64 the first use runs `self_test` (the kernel against the reference, exactly,
//! and against the scalar code within the tolerance); a failure sends attention back to the scalar path (slower, correct).
//!
//! **Arithmetic (the contract of the reference).** Score of (head j, position t): 4 accumulators of 4 lanes `a0..a3`; for each block of
//! 16 dimensions `a_i = fma(q[c + 4i ..], k[c + 4i ..], a_i)`; one remaining block of 8 dimensions (head sizes are multiples of 8) goes to
//! `a0` and `a1`; then `v = (a0 + a1) + (a2 + a3)` lane by lane, `s = ((v0 + v1) + (v2 + v3)) * scale` (the `faddp` tree). The softmax
//! and the soft capping are the scalar functions of `vmath.rs` (exact `exp`; the same code on every path). Output element (j, d) starts at
//! 0 and receives `fma(p_t, v_t[d], acc)` for t = 0, 1, 2, ... in this order, whatever the blocking by heads and dimensions.
//! f16 -> f32 is `fcvtl` / `fcvtl2` (exact, like the project's conversion for every finite value).

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "neon_emu.rs"]
mod emu;
#[cfg(not(target_arch = "aarch64"))]
use emu::*;

use super::MAX_HEAD_DIM;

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

// a75: the cache hint of the strided reads. A token reads one head (`hd` f16) of EVERY position, slices `kv_dim` u16 apart; the kernel asks
// for the slices `BURITI_ATTN_PREFETCH` positions ahead (the switch and the default of the x86 kernel: `vmath::attn_prefetch`, 0 = off),
// in the K loop and in the V loop. A hint changes no value: every bit-for-bit test of this file runs with it. The instruction is the `prfm`
// of `armperf.rs` (a no-op off ARM64, so the emulated tests run the same code path without it). Nothing here ran on ARM hardware.
#[cfg(test)]
thread_local! {
    /// Tests: the distance on this thread (`None` = the environment).
    static PF_OVERRIDE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Tests: rows that the kernel asked for on this thread (one `hint_span` each), K and V together.
    static HINTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Test hook (tests only, id read once from `BURITI_PLANT_A75_PFHINT`): 3 = the hint is issued even with distance 0, 4 = no hint at all
/// (1 and 2 are the same two in the block route of `vmath.rs`). Compiles to `false`.
#[allow(unused_variables)]
#[inline(always)]
fn pf_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A75_PFHINT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// Positions ahead of the hint; 0 = none.
#[inline(always)]
fn hint_distance() -> usize {
    #[cfg(test)]
    let d = PF_OVERRIDE.with(|c| c.get()).unwrap_or_else(super::attn_prefetch);
    #[cfg(not(test))]
    let d = super::attn_prefetch();
    if pf_plant(4) {
        0
    } else if d == 0 && pf_plant(3) {
        8
    } else {
        d
    }
}

/// Tests: counts `n` hinted rows. Nothing outside the tests.
#[inline(always)]
fn count_hints(_n: usize) {
    #[cfg(test)]
    HINTS.with(|c| c.set(c.get() + _n));
}

/// Asks for the cache lines that hold `bytes` bytes from `p` on (one hint per 64 bytes, and the line of the last byte: a slice that does
/// not start on a line boundary ends on one more line). Only a hint: the address may lie past the end of the cache, it is never read.
#[inline(always)]
fn hint_span(p: *const u16, bytes: usize) {
    let p = p as *const u8;
    crate::native::armperf::prefetch_block(p, bytes);
    crate::native::armperf::prefetch_read(p.wrapping_add(bytes.saturating_sub(1)));
}

/// 8 f16 (the 16 bytes at `p`) as two f32 vectors: `fcvtl` and `fcvtl2` on ARM64 (inline assembly: the intrinsic needs the unstable
/// `float16x4_t`), the project's conversion elsewhere (emulation for the tests).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn cvt8(p: *const u16) -> (float32x4_t, float32x4_t) {
    let h = vld1q_u16(p);
    let (lo, hi): (float32x4_t, float32x4_t);
    std::arch::asm!("fcvtl {lo:v}.4s, {h:v}.4h", "fcvtl2 {hi:v}.4s, {h:v}.8h", h = in(vreg) h, lo = out(vreg) lo, hi = out(vreg) hi, options(pure, nomem, nostack));
    (lo, hi)
}
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
unsafe fn cvt8(p: *const u16) -> (float32x4_t, float32x4_t) {
    use crate::native::quant::f16_to_f32;
    let f = |i: usize| f16_to_f32(*p.add(i));
    ([f(0), f(1), f(2), f(3)], [f(4), f(5), f(6), f(7)])
}

/// `hd` f16 values at `src` converted to f32 at `dst` (`hd` is a multiple of 8).
#[inline(always)]
unsafe fn convert_row(src: *const u16, dst: *mut f32, hd: usize) {
    if scalar_stage() == 3 {
        for i in 0..hd {
            *dst.add(i) = crate::native::quant::f16_to_f32(*src.add(i));
        }
        return;
    }
    let mut c = 0;
    while c < hd {
        let (lo, hi) = cvt8(src.add(c));
        vst1q_f32(dst.add(c), lo);
        vst1q_f32(dst.add(c + 4), hi);
        c += 8;
    }
}

/// The accumulator state of one score: `v = (a0 + a1) + (a2 + a3)` (4 lanes), before the horizontal sum.
#[inline(always)]
pub(super) unsafe fn score_lanes(q: *const f32, k: *const f32, hd: usize) -> float32x4_t {
    let z = vdupq_n_f32(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let mut c = 0;
    while c + 16 <= hd {
        a0 = vfmaq_f32(a0, vld1q_f32(q.add(c)), vld1q_f32(k.add(c)));
        a1 = vfmaq_f32(a1, vld1q_f32(q.add(c + 4)), vld1q_f32(k.add(c + 4)));
        a2 = vfmaq_f32(a2, vld1q_f32(q.add(c + 8)), vld1q_f32(k.add(c + 8)));
        a3 = vfmaq_f32(a3, vld1q_f32(q.add(c + 12)), vld1q_f32(k.add(c + 12)));
        c += 16;
    }
    if c + 8 <= hd && !plant(1) {
        a0 = vfmaq_f32(a0, vld1q_f32(q.add(c)), vld1q_f32(k.add(c)));
        a1 = vfmaq_f32(a1, vld1q_f32(q.add(c + 4)), vld1q_f32(k.add(c + 4)));
    }
    vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))
}

/// The same for four K rows (`k` + r * `MAX_HEAD_DIM`): every row does exactly the operations of `score_lanes`, with the 16 accumulators
/// in registers and every query vector loaded once for the four rows.
#[inline(always)]
pub(super) unsafe fn score_lanes_x4(q: *const f32, k: *const f32, hd: usize) -> [float32x4_t; 4] {
    let z = vdupq_n_f32(0.0);
    let mut a = [[z; 4]; 4];
    let mut c = 0;
    while c + 16 <= hd {
        for i in 0..4 {
            let qv = vld1q_f32(q.add(c + 4 * i));
            for r in 0..4 {
                a[r][i] = vfmaq_f32(a[r][i], qv, vld1q_f32(k.add(r * MAX_HEAD_DIM + c + 4 * i)));
            }
        }
        c += 16;
    }
    if c + 8 <= hd && !plant(1) {
        for i in 0..2 {
            let qv = vld1q_f32(q.add(c + 4 * i));
            for r in 0..4 {
                a[r][i] = vfmaq_f32(a[r][i], qv, vld1q_f32(k.add(r * MAX_HEAD_DIM + c + 4 * i)));
            }
        }
    }
    [0, 1, 2, 3].map(|r| vaddq_f32(vaddq_f32(a[r][0], a[r][1]), vaddq_f32(a[r][2], a[r][3])))
}

/// One pass of the weighted sum of V: `J` heads times `W * 4` dimensions (`W` even) from element `base` of every position's row,
/// accumulated in registers over all `np` positions. `sc` = the softmax weights of the first head (head stride `np`), `o` = its output
/// (head stride `hd`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_pass<const J: usize, const W: usize>(vc: *const u16, base: usize, kv_dim: usize, sc: *const f32, np: usize, o: *mut f32, hd: usize) {
    let mut acc = [[vdupq_n_f32(0.0); W]; J];
    let pf = hint_distance();
    if pf != 0 {
        count_hints(np);
    }
    for t in 0..np {
        let vp = vc.add(t * kv_dim + base);
        if pf != 0 {
            // a75: the same columns (`W * 4` f16) of the row `pf` positions ahead (a hint only)
            hint_span(vp.wrapping_add(pf * kv_dim), W * 8);
        }
        let mut v = [vdupq_n_f32(0.0); W];
        for w2 in 0..W / 2 {
            let (lo, hi) = cvt8(vp.add(w2 * 8));
            v[2 * w2] = lo;
            v[2 * w2 + 1] = hi;
        }
        for j in 0..J {
            let p = *sc.add((if plant(2) { J - 1 - j } else { j }) * np + t);
            for w in 0..W {
                acc[j][w] = vfmaq_n_f32(acc[j][w], v[w], p);
            }
        }
    }
    for j in 0..J {
        for w in 0..W {
            vst1q_f32(o.add(j * hd + w * 4), acc[j][w]);
        }
    }
}

/// Diagnostic only, `BURITI_NEON_ATTN_SCALAR_STAGE=scores|pv` (environment only, read once): ONE stage of the NEON attention is replaced by the
/// plain scalar code (sequential sums, no fused multiply-add) while the other stage stays NEON. Run on the machine that shows a wrong answer
/// (the Apple M1 with the SEA-LION model), the stage whose replacement restores the golden answer is the one to fix. 0 = none, 1 = scores, 2 = pv, 3 = cvt (see below).
/// 3 = cvt: the f16 to f32 conversion of the K rows (the scores path) by the project's scalar conversion instead of the `fcvtl` instructions.
#[cfg(test)]
thread_local! {
    static STAGE_OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

pub fn scalar_stage() -> u8 {
    #[cfg(test)]
    if let Some(s) = STAGE_OVERRIDE.with(|c| c.get()) {
        return s;
    }
    static S: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *S.get_or_init(|| match std::env::var("BURITI_NEON_ATTN_SCALAR_STAGE").ok().as_deref() {
        Some("scores") => 1,
        Some("pv") => 2,
        Some("cvt") => 3,
        _ => 0,
    })
}

/// `attend_group_capped` for the f16 cache on ARM64 (see the module comment). Same contract and same bounds as the scalar function;
/// `hd` must be a multiple of 8 and at most `MAX_HEAD_DIM` (the caller checks).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attend_group_neon(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    assert!(hd <= MAX_HEAD_DIM && hd % 8 == 0 && hd > 0);
    let np = pos + 1;
    assert!(q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * np);
    assert!(kc.len() >= pos * kv_dim + (g + 1) * hd && vc.len() >= pos * kv_dim + (g + 1) * hd);
    let mut buf = [0f32; MAX_HEAD_DIM];
    let stage = scalar_stage();
    // 1) scores
    let mut t = 0;
    if stage == 1 {
        // diagnostic stage: the scores by the scalar code (sequential dot product), everything else stays NEON
        for tt in 0..np {
            for j in 0..group {
                let mut acc = 0f32;
                for d in 0..hd {
                    acc += q[j * hd + d] * crate::native::quant::f16_to_f32(kc[tt * kv_dim + g * hd + d]);
                }
                scores[j * np + tt] = acc * scale;
            }
        }
        t = np;
    }
    if np >= 4 && t == 0 {
        let mut buf4 = [0f32; 4 * MAX_HEAD_DIM];
        let pf = hint_distance();
        while t + 4 <= np {
            if pf != 0 {
                // a75: the K slices of the four positions `pf` rows ahead (a hint only: no value depends on it)
                for r in 0..4 {
                    hint_span(kc.as_ptr().wrapping_add((t + pf + r) * kv_dim + g * hd), hd * 2);
                }
                count_hints(4);
            }
            for r in 0..4 {
                convert_row(kc.as_ptr().add((t + r) * kv_dim + g * hd), buf4.as_mut_ptr().add(r * MAX_HEAD_DIM), hd);
            }
            for j in 0..group {
                let v = score_lanes_x4(q.as_ptr().add(j * hd), buf4.as_ptr(), hd);
                // the horizontal sums of the four rows together: the `faddp` tree of every row, (l0 + l1) + (l2 + l3)
                let p01 = vpaddq_f32(v[0], v[1]);
                let p23 = vpaddq_f32(v[2], v[3]);
                let s = if plant(3) { vpaddq_f32(p23, p01) } else { vpaddq_f32(p01, p23) };
                vst1q_f32(scores.as_mut_ptr().add(j * np + t), vmulq_n_f32(s, scale));
            }
            t += 4;
        }
    }
    while t < np {
        convert_row(kc.as_ptr().add(t * kv_dim + g * hd), buf.as_mut_ptr(), hd);
        for j in 0..group {
            let v = score_lanes(q.as_ptr().add(j * hd), buf.as_ptr(), hd);
            let p = vpaddq_f32(v, v);
            *scores.get_unchecked_mut(j * np + t) = vgetq_lane_f32::<0>(vpaddq_f32(p, p)) * scale;
        }
        t += 1;
    }
    // 2) soft capping (Gemma 2) and the softmax of every head: the scalar functions (the same code on every path)
    super::soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        super::softmax_scalar(&mut scores[j * np..(j + 1) * np]);
    }
    if stage == 2 {
        // diagnostic stage: the weighted sum of V by the scalar code (sequential, not fused)
        for j in 0..group {
            for d in 0..hd {
                let mut acc = 0f32;
                for tt in 0..np {
                    acc += scores[j * np + tt] * crate::native::quant::f16_to_f32(vc[tt * kv_dim + g * hd + d]);
                }
                out[j * hd + d] = acc;
            }
        }
        return;
    }
    // 3) the weighted sum of V; two heads and up to 32 dimensions per pass; every output element keeps the same order of operations
    let mut j0 = 0;
    while j0 < group {
        let jn = (group - j0).min(2);
        let mut c = 0;
        while c < hd {
            let w = ((hd - c) / 4).min(8);
            let base = g * hd + c;
            let sc = scores.as_ptr().add(j0 * np);
            let o = out.as_mut_ptr().add(j0 * hd + c);
            match (jn, w) {
                (2, 8) => pv_pass::<2, 8>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (2, 6) => pv_pass::<2, 6>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (2, 4) => pv_pass::<2, 4>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (2, _) => pv_pass::<2, 2>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (_, 8) => pv_pass::<1, 8>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (_, 6) => pv_pass::<1, 6>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                (_, 4) => pv_pass::<1, 4>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
                _ => pv_pass::<1, 2>(vc.as_ptr(), base, kv_dim, sc, np, o, hd),
            }
            c += w * 4;
        }
        j0 += jn;
    }
}

/// The reference: plain Rust with the arithmetic order of the module comment (a different, simple implementation of the same contract;
/// fused multiply-adds through `f32::mul_add`). The kernel must equal it BIT FOR BIT. Used by the self-test and by the tests.
#[allow(clippy::too_many_arguments)]
pub fn attend_group_reference_lanes(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    use crate::native::quant::f16_to_f32;
    let np = pos + 1;
    for t in 0..np {
        let k: Vec<f32> = kc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd].iter().map(|&h| f16_to_f32(h)).collect();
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
        for d in 0..hd {
            let mut acc = 0f32;
            for t in 0..np {
                acc = scores[j * np + t].mul_add(f16_to_f32(vc[t * kv_dim + g * hd + d]), acc);
            }
            out[j * hd + d] = acc;
        }
    }
}

/// Deterministic test data: f16 K and V rows, queries.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn sample(group: usize, hd: usize, pos: usize, n_kv: usize, seed: u64) -> (Vec<f32>, Vec<u16>, Vec<u16>) {
    use crate::native::f16::f32_to_f16;
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s % 20001) as f32 / 10000.0) - 1.0
    };
    let kv_dim = n_kv * hd;
    let ctx = pos + 4;
    let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(next() * 2.0)).collect();
    let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(next())).collect();
    let q: Vec<f32> = (0..group * hd).map(|_| next()).collect();
    (q, kc, vc)
}

/// Run once at the first use on ARM64: the kernel against the reference (exactly) and against the scalar code (tolerance), on a case
/// that has full 4-position blocks, a tail, an odd number of heads and a head size with the 8-dimension remainder. A failure turns
/// the NEON attention off (the scalar path keeps running).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn self_test() -> bool {
    // the last two cases have the shapes of real models (Gemma 3: head size 256, 2 query heads per KV head; Llama: 128, 4) and a longer cache
    for (group, hd, pos, cap) in [(3usize, 72usize, 10usize, 0.0f32), (2, 64, 5, 3.0), (1, 24, 0, 0.0), (2, 256, 37, 0.0), (4, 128, 150, 0.0)] {
        let (n_kv, g) = (2usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 0x9E37_79B9 ^ (hd as u64 * 31 + pos as u64));
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut s1, mut s2, mut s3) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
        let (mut o1, mut o2, mut o3) = (vec![0f32; group * hd], vec![0f32; group * hd], vec![0f32; group * hd]);
        // SAFETY: NEON is part of ARMv8; on other CPUs (tests) the instructions are emulated.
        unsafe { attend_group_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1) };
        attend_group_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
        super::attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s3, &mut o3);
        // A diagnostic stage (BURITI_NEON_ATTN_SCALAR_STAGE=scores|pv) replaces part of the kernel by the scalar code, so it can no longer equal the
        // lane reference bit for bit; the CI run of 25/12/2026 lost both variants to exactly this (the self-test failed and the whole attention fell
        // back to scalar, which proved nothing). With a stage active only the tolerance check against the scalar code below applies.
        if scalar_stage() == 0 && (o1.iter().zip(&o2).any(|(a, b)| a.to_bits() != b.to_bits()) || s1.iter().zip(&s2).any(|(a, b)| a.to_bits() != b.to_bits())) {
            return false;
        }
        if o1.iter().zip(&o3).any(|(a, b)| !a.is_finite() || (a - b).abs() > 2e-5 * (1.0 + b.abs())) {
            return false;
        }
    }
    true
}

/// Diagnosis (`BURITI_DIAG_NEON_ATTN=1`, only by environment variable): after every NEON attention call the same call runs through the scalar
/// code and the two outputs are compared; the first calls that differ by more than 1e-4 (relative) are printed with their shape and values,
/// then a count. It exists to find out WHY the Apple M1 gives another first token than the golden of the other CPUs (ROADMAP 103) with the
/// real model's data, which the self-test (small synthetic cases) did not reproduce. Slow (a second attention per call): diagnosis only.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn diag_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_DIAG_NEON_ATTN").map(|v| v == "1").unwrap_or(false) || layers_enabled())
}

/// `BURITI_DIAG_NEON_LAYERS=1` (environment only, diagnosis): the diagnosis above also keeps the worst difference per LAYER and prints a table with it, to
/// see whether the error of the NEON attention sits in particular layers (the global ones, the first, the last) or is spread evenly.
pub fn layers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_DIAG_NEON_LAYERS").map(|v| v == "1").unwrap_or(false))
}

static LAYER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Called by the layer loops of the model (one relaxed store per layer; the attention of the layer runs after it).
pub fn set_layer(l: usize) {
    LAYER.store(l, std::sync::atomic::Ordering::Relaxed);
}

/// The comparison of `diag_enabled`: `out` is what the NEON kernel just wrote for `group` heads.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub fn diag_compare(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, out: &[f32]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static BAD: AtomicUsize = AtomicUsize::new(0);
    static SHOWN: AtomicUsize = AtomicUsize::new(0);
    let np = pos + 1;
    let (mut s2, mut o2) = (vec![0f32; group * np], vec![0f32; group * hd]);
    super::attend_group_scalar(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
    let n = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
    // The norm-aware measure: the largest absolute difference against the size (rms) of the head output of the scalar code. Gemma 3 normalizes the
    // attention output (post-attention RMSNorm), so an output of tiny size is scaled UP afterwards: a difference of 1e-6 on an output of size 1e-5 is
    // invisible to the relative measure below (1 + |b|) and can still change the answer. Counts per threshold and the worst case are kept for the summary.
    {
        use std::sync::Mutex;
        struct Stats {
            over: [usize; 4],
            worst_norm: (f32, usize, usize, f32),
            tiny: usize,
        }
        static ST: Mutex<Stats> = Mutex::new(Stats { over: [0; 4], worst_norm: (0.0, 0, 0, 0.0), tiny: 0 });
        for j in 0..group {
            let (a, b) = (&out[j * hd..(j + 1) * hd], &o2[j * hd..(j + 1) * hd]);
            let rms = (b.iter().map(|x| x * x).sum::<f32>() / hd as f32).sqrt();
            let maxd = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let rel = maxd / rms.max(1e-30);
            if layers_enabled() {
                use std::sync::Mutex as M2;
                static PL: M2<Vec<(f32, usize, usize)>> = M2::new(Vec::new());
                if let Ok(mut t) = PL.lock() {
                    let li = LAYER.load(Ordering::Relaxed).min(255);
                    if t.len() <= li {
                        t.resize(li + 1, (0.0, 0, 0));
                    }
                    let e = &mut t[li];
                    e.0 = e.0.max(rel);
                    e.1 += (rel > 1e-5) as usize;
                    e.2 += 1;
                    if n % 2500 == 0 && j == 0 {
                        let mut ranked: Vec<(usize, f32, usize)> = t.iter().enumerate().filter(|(_, r)| r.2 > 0).map(|(i, r)| (i, r.0, r.1)).collect();
                        ranked.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap_or(std::cmp::Ordering::Equal));
                        let top: Vec<String> = ranked.iter().take(8).map(|(i, w, o)| format!("L{i}:{w:.0e}/{o}")).collect();
                        // short on purpose: the report keeps about 230 characters of a log line
                        eprintln!("[native] NEON LAYERS worst rel diff/heads over 1e-5, {n} calls, {} layers: {}", ranked.len(), top.join(" "));
                    }
                }
            }
            if let Ok(mut s) = ST.lock() {
                for (i, th) in [1e-6f32, 1e-5, 1e-4, 1e-3].iter().enumerate() {
                    if rel > *th {
                        s.over[i] += 1;
                    }
                }
                if rms < 1e-3 {
                    s.tiny += 1;
                }
                if rel > s.worst_norm.0 {
                    s.worst_norm = (rel, n, pos, rms);
                }
                if n == 1 || n % 5000 == 0 {
                    eprintln!(
                        "[native] NEON attention DIAG (norm-aware, per head against the head output rms): after {n} calls, heads with max|diff|/rms above 1e-6: {}, 1e-5: {}, 1e-4: {}, 1e-3: {}; heads with rms below 1e-3: {}; worst {:e} (call {}, pos {}, rms {:e})",
                        s.over[0], s.over[1], s.over[2], s.over[3], s.tiny, s.worst_norm.0, s.worst_norm.1, s.worst_norm.2, s.worst_norm.3
                    );
                }
            }
        }
    }
    let mut worst = (0usize, 0f32);
    let mut bad = false;
    for (i, (a, b)) in out[..group * hd].iter().zip(&o2).enumerate() {
        let d = (a - b).abs() / (1.0 + b.abs());
        if !a.is_finite() || d > 1e-4 {
            bad = true;
        }
        if !(d <= worst.1) {
            worst = (i, d);
        }
    }
    if bad {
        let nb = BAD.fetch_add(1, Ordering::Relaxed) + 1;
        if SHOWN.fetch_add(1, Ordering::Relaxed) < 10 {
            let kmax = (0..np).flat_map(|t| kc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd].iter()).map(|&h| crate::native::quant::f16_to_f32(h).abs()).fold(0f32, f32::max);
            eprintln!(
                "[native] NEON attention DIAG: call {n} differs from the scalar code: pos {pos}, kv head {g}, group {group}, head size {hd}, kv_dim {kv_dim}, scale {scale}, cap {cap}; worst element (head {}, dim {}) neon {} scalar {} (relative diff {}); largest |K| {kmax}; bad calls so far {nb}",
                worst.0 / hd,
                worst.0 % hd,
                out[worst.0],
                o2[worst.0],
                worst.1
            );
        }
    } else if n == 1 || n % 20000 == 0 {
        eprintln!("[native] NEON attention DIAG: {n} calls compared, {} differ (largest relative diff of this call {})", BAD.load(Ordering::Relaxed), worst.1);
    }
}

/// Test hook (tests only, id read once from `BURITI_PLANT_A45_NEONATTN`): a planted defect in `off_reason`. Compiles to `false`.
#[allow(unused_variables)]
fn a45_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A45_NEONATTN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// Test hook (tests only, id read once from `BURITI_PLANT_A45_NEONCHK`): a planted defect in the runtime check. Compiles to `false`.
#[allow(unused_variables)]
fn chk_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A45_NEONCHK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// Pure decision (ROADMAP 103): why the NEON attention must NOT run, or `None` when it may (the self-test still decides after that).
/// `no_attn`: `BURITI_NO_NEON_ATTN=1` (always wins); `force_off`: `BURITI_NEON_ATTN=0` (diagnostic). On by default everywhere since 0.9.6 (owner,
/// 2026-12-27): on the M1 of the CI it answers 2.2 times faster (Qwen3 0.6B, 18.5 to 41.2 tokens per second), and the one text that changed with it
/// (SEA-LION v4 4B, prompt `pt`) changes just as often on x86 with random noise of 1e-6 (D516), so it is no evidence of a defect; the kernel is not
/// proven free of one either. On macOS it therefore keeps the runtime check of `needs_check`. `macos` is an argument only so that the tests can ask.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn off_reason(macos: bool, no_attn: bool, force_off: bool) -> Option<&'static str> {
    if no_attn && !a45_plant(1) {
        return Some("BURITI_NO_NEON_ATTN=1");
    }
    if force_off && !a45_plant(2) {
        return Some("BURITI_NEON_ATTN=0");
    }
    if (a45_plant(3) && macos) || (a45_plant(4) && !macos) {
        return Some("planted");
    }
    None
}

/// Pure decision: does the runtime check (the first calls of every shape run through the NEON kernel AND the scalar code) apply? Only on macOS,
/// unless `BURITI_NEON_ATTN=1` (`force_on`: on WITHOUT the check, diagnostic) or `BURITI_DIAG_NEON_ATTN=1` (`diag`: compares EVERY call itself).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn needs_check(macos: bool, force_on: bool, diag: bool) -> bool {
    (macos || chk_plant(5)) && !force_on && !diag
}

/// How many distinct shapes the check remembers (a model has one or two head shapes times about a dozen position classes). Past this, an
/// unknown shape runs the scalar code (safe, bounded, never allocates a table entry).
const MAX_KEYS: usize = 128;
/// Calls of every shape key checked against the scalar code (at least; a new position class is a new key, so its first calls are checked too).
const CHECKS_PER_KEY: u32 = 4;
/// The tolerance of the RUNTIME check for a head of up to 256 values, relative to `1 + |scalar|`. It is five times the self-test's
/// (a75): the self-test runs on fixed data, the runtime check on whatever the model computes, and a correct kernel went past 2e-5 twice
/// on real processors: heads of 512 gave 2.94e-5 and 2.98e-5 on an Apple M1 (CI of 0.9.8) and heads of 256 gave 2.03e-5 and 2.11e-5 on an
/// Apple M5 (a "Help us" report of 0.9.11: Gemma 3 270M ran every default process with the scalar attention, about half the speed). A
/// wrong kernel is far outside either value (the planted ones differ by about 1e-2).
const RUNTIME_TOL: f32 = 1e-4;

/// The tolerance of the runtime check for one head size. The rounding of a dot product grows with its number of terms, so heads longer than 256
/// get proportionally more.
fn check_tol(hd: usize) -> f32 {
    let long = if chk_plant(8) { 1.0 } else { (hd as f32 / 256.0).max(1.0) };
    RUNTIME_TOL * long
}

/// What distinguishes a call for the check: head size, group size, kv width, soft capping on/off and a coarse class of the number of positions
/// (the bit length of it: 1, 2-3, 4-7, ...). The sliding window of a layer shows up as a different number of positions.
#[derive(Clone, Copy, PartialEq, Debug)]
struct ShapeKey {
    hd: u32,
    group: u32,
    kv_dim: u32,
    class: u8,
    capped: bool,
}

/// What `Guard::attend` did.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Verdict {
    /// The NEON kernel ran alone (check off, or the shape is already proven).
    Neon,
    /// The scalar code ran alone (the attention was switched off by a failed check, or the key table was full).
    Scalar,
    /// Both ran; `ok` = they agreed within the tolerance. The NEON result is kept then, the scalar one when they did not.
    Checked { ok: bool },
}

/// The arguments of one `attend_group` call.
pub(crate) struct Call<'a> {
    pub q: &'a [f32],
    pub kc: &'a [u16],
    pub vc: &'a [u16],
    pub pos: usize,
    pub g: usize,
    pub group: usize,
    pub hd: usize,
    pub kv_dim: usize,
    pub scale: f32,
    pub cap: f32,
}

/// The runtime check (macOS): a small table of shape keys with a counter each, a process-wide "tripped" flag and a once-only log line.
pub(crate) struct Guard {
    keys: std::sync::Mutex<Vec<(ShapeKey, u32)>>,
    tripped: std::sync::atomic::AtomicBool,
    logged: std::sync::atomic::AtomicBool,
    /// Tests only (`observer`): a failed check is reported, the NEON result stays and nothing is switched off.
    observe: bool,
}

impl Guard {
    pub(crate) const fn new() -> Self {
        Guard::with(false)
    }

    const fn with(observe: bool) -> Self {
        Guard { keys: std::sync::Mutex::new(Vec::new()), tripped: std::sync::atomic::AtomicBool::new(false), logged: std::sync::atomic::AtomicBool::new(false), observe }
    }

    /// The guard of the test process. All the tests share it: a check that fails in ONE test used to switch the attention off for every test that was
    /// running, and a comparison of bits in the middle of its work failed (macOS CI of 0.9.7: two tests of `forced_tests.rs` in one run, another one
    /// of `gemma3_scale_tests.rs` in the next run of the same code). A wrong kernel is still caught by the tests that compare it with a reference.
    #[cfg(test)]
    pub(crate) const fn observer() -> Self {
        Guard::with(true)
    }

    /// Has a check failed (the NEON attention is off for the rest of the process)?
    #[allow(dead_code)]
    pub(crate) fn is_tripped(&self) -> bool {
        self.tripped.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Counts a call of `key`: `Some(calls before this one)`, or `None` when the table is full and the key is new.
    fn count(&self, key: ShapeKey) -> Option<u32> {
        let mut keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = keys.iter_mut().find(|e| e.0 == key) {
            let before = e.1;
            e.1 = e.1.saturating_add(1);
            return Some(before);
        }
        if keys.len() >= MAX_KEYS && !chk_plant(6) {
            return None;
        }
        if keys.is_empty() {
            keys.reserve_exact(MAX_KEYS);
        }
        keys.push((key, 1));
        Some(0)
    }

    /// Runs one attention call. `check`: apply the runtime check (`needs_check`); `neon` runs the NEON kernel (writes scores and output).
    /// A checked call that agrees returns the NEON result, the same bits as every later call: until 0.9.6 it returned the scalar one, so the first calls of a
    /// shape differed in the last digits from the next ones, and the same prompt gave other bits the second time (seen in the macOS CI). Any difference
    /// beyond `check_tol` returns the scalar result, trips the process-wide flag and logs once; every later call uses the scalar code.
    pub(crate) fn attend(&self, check: bool, c: &Call, neon: &dyn Fn(&mut [f32], &mut [f32]), scores: &mut [f32], out: &mut [f32]) -> Verdict {
        use std::sync::atomic::Ordering::Relaxed;
        let scalar = |s: &mut [f32], o: &mut [f32]| super::attend_group_scalar(c.q, c.kc, c.vc, c.pos, c.g, c.group, c.hd, c.kv_dim, c.scale, c.cap, s, o);
        if self.tripped.load(Relaxed) {
            scalar(scores, out);
            return Verdict::Scalar;
        }
        if !check {
            neon(scores, out);
            return Verdict::Neon;
        }
        let np = c.pos + 1;
        let key = ShapeKey { hd: c.hd as u32, group: c.group as u32, kv_dim: c.kv_dim as u32, class: (usize::BITS - np.leading_zeros()) as u8, capped: c.cap != 0.0 };
        match self.count(key) {
            None => {
                scalar(scores, out);
                Verdict::Scalar
            }
            Some(n) if n >= CHECKS_PER_KEY || chk_plant(1) => {
                neon(scores, out);
                Verdict::Neon
            }
            Some(_) => {
                neon(scores, out);
                let (mut s2, mut o2) = (vec![0f32; c.group * np], vec![0f32; c.group * c.hd]);
                scalar(&mut s2, &mut o2);
                let tol = if chk_plant(3) { RUNTIME_TOL * 1e6 } else { check_tol(c.hd) };
                let mut worst = 0f32;
                let mut bad = false;
                for (a, b) in out[..c.group * c.hd].iter().zip(&o2) {
                    let d = (a - b).abs() / (1.0 + b.abs());
                    if !a.is_finite() || d > tol {
                        bad = true;
                    }
                    if !(d <= worst) {
                        worst = d;
                    }
                }
                if bad && self.observe {
                    // straight to the handle, because the output of a passing test is hidden; tools/ci-report.js looks for this text
                    use std::io::Write;
                    let who = std::thread::current().name().unwrap_or("a thread of the pool").to_string();
                    let finite = o2.iter().all(|v| v.is_finite());
                    let line = format!("[native] NEON CHECK FAILED in '{who}': head size {}, group {}, positions {np}, kv_dim {}, cap {}, relative difference {worst}, scalar result finite: {finite}\n", c.hd, c.group, c.kv_dim, c.cap);
                    let _ = std::io::stderr().write_all(line.as_bytes());
                    return Verdict::Checked { ok: false };
                }
                if (bad && !chk_plant(2)) || chk_plant(7) {
                    scores[..c.group * np].copy_from_slice(&s2);
                    out[..c.group * c.hd].copy_from_slice(&o2);
                }
                if bad {
                    if !chk_plant(4) {
                        self.tripped.store(true, Relaxed);
                    }
                    if !self.logged.swap(true, Relaxed) {
                        eprintln!(
                            "[native] NEON attention switched off for this process: the runtime check found a difference from the scalar code (head size {}, group {}, positions {}, kv_dim {}, cap {}): relative difference {} is above {}; the scalar attention runs from now on",
                            c.hd, c.group, np, c.kv_dim, c.cap, worst, tol
                        );
                    }
                }
                Verdict::Checked { ok: !bad }
            }
        }
    }
}

#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[cfg(not(test))]
static GUARD: Guard = Guard::new();
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[cfg(test)]
static GUARD: Guard = Guard::observer();

/// Has the runtime check switched the NEON attention off for the rest of this process? The "Help us" battery asks after each model (a75).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn tripped() -> bool {
    GUARD.is_tripped()
}

/// Is the runtime check on in this process (read once)? See `needs_check`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn check_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| needs_check(cfg!(target_os = "macos"), std::env::var("BURITI_NEON_ATTN").map(|v| v == "1").unwrap_or(false), diag_enabled()))
}

/// The NEON attention as `vmath` calls it (ARM64): the diagnosis mode compares every call as before; otherwise the guard decides (macOS: the
/// first calls of every shape are checked against the scalar code, and a difference switches the attention off for the process).
///
/// # Safety
/// Same as `attend_group_neon`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn attend_guarded(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    if diag_enabled() {
        attend_group_neon(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out);
        diag_compare(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, out);
        return;
    }
    let c = Call { q, kc, vc, pos, g, group, hd, kv_dim, scale, cap };
    // SAFETY: the caller's contract of `attend_group_neon`; the bounds are asserted inside it.
    let neon = |s: &mut [f32], o: &mut [f32]| unsafe { attend_group_neon(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, s, o) };
    GUARD.attend(check_enabled(), &c, &neon, scores, out);
}

/// Is the NEON attention in use in this process? ARM64 only; decided once (`BURITI_FORCE_GENERIC`, `BURITI_NO_NEON_ATTN=1`, `BURITI_NEON_ATTN=0` and
/// a failed self-test switch it off). `BURITI_NO_NEON_ATTN` (2026-12-23) switches off ONLY the attention. On macOS it is on but guarded by the runtime
/// check (`Guard`); `BURITI_NEON_ATTN=1` turns the check off, `BURITI_DIAG_NEON_ATTN=1` compares every call.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            if crate::native::force_generic() {
                return false;
            }
            let var = |n: &str, want: &str| std::env::var(n).map(|v| v == want).unwrap_or(false);
            if let Some(why) = off_reason(cfg!(target_os = "macos"), var("BURITI_NO_NEON_ATTN", "1"), var("BURITI_NEON_ATTN", "0")) {
                eprintln!("[native] NEON attention (f16 KV cache): off ({why}, the scalar attention runs)");
                return false;
            }
            let ok = self_test();
            if ok {
                eprintln!("[native] NEON attention (f16 KV cache): on (self-test passed{})", if check_enabled() { "; runtime check against the scalar code on the first calls of every shape" } else { "" });
            } else {
                eprintln!("[native] warning: the NEON attention failed the self-test; using the scalar attention (slower)");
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

    fn with_stage<R>(n: u8, f: impl FnOnce() -> R) -> R {
        STAGE_OVERRIDE.with(|c| c.set(Some(n)));
        let r = f();
        STAGE_OVERRIDE.with(|c| c.set(None));
        r
    }

    /// A53-STAGE: the diagnostic stages (BURITI_NEON_ATTN_SCALAR_STAGE). cvt (3) is bit-identical to the normal kernel (the conversion is exact either way);
    /// scores (1) gives the SCORES of the scalar code bit for bit; pv (2) stays within the tolerance of the scalar code. Each differs from the normal run
    /// somewhere (the stages are not no-ops), so a stage that silently did nothing fails here.
    #[test]
    fn a53_scalar_stages_replace_exactly_one_stage() {
        let (group, hd, pos, n_kv, g) = (2usize, 256usize, 37usize, 2usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 0xA53);
        let scale = 1.0 / (hd as f32).sqrt();
        let run = |stage: u8| {
            let (mut s, mut o) = (vec![0f32; group * (pos + 1)], vec![0f32; group * hd]);
            with_stage(stage, || unsafe { attend_group_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut s, &mut o) });
            (s, o)
        };
        let (s0, o0) = run(0);
        let (s1, o1) = run(1);
        let (s2, o2) = run(2);
        let (s3, o3) = run(3);
        let (mut ss, mut os) = (vec![0f32; group * (pos + 1)], vec![0f32; group * hd]);
        super::super::attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut ss, &mut os);
        assert!(s3.iter().zip(&s0).all(|(a, b)| a.to_bits() == b.to_bits()) && o3.iter().zip(&o0).all(|(a, b)| a.to_bits() == b.to_bits()), "cvt stage must be bit-identical");
        assert!(s1.iter().zip(&ss).all(|(a, b)| a.to_bits() == b.to_bits()), "scores stage must give the scalar scores bit for bit");
        assert!(s0.iter().zip(&ss).any(|(a, b)| a.to_bits() != b.to_bits()), "the NEON scores must differ from the scalar ones somewhere, or the stage proves nothing");
        assert!(s2.iter().zip(&s0).all(|(a, b)| a.to_bits() == b.to_bits()), "pv stage leaves the scores NEON");
        for o in [&o1, &o2] {
            assert!(o.iter().zip(&os).all(|(a, b)| (a - b).abs() <= 2e-5 * (1.0 + b.abs())));
        }
        assert!(o2.iter().zip(&o0).any(|(a, b)| a.to_bits() != b.to_bits()), "the pv stage must differ from the fused NEON sum somewhere");
    }

    fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
        PLANT.with(|c| c.set(n));
        let r = f();
        PLANT.with(|c| c.set(0));
        r
    }

    /// ROADMAP 103: the table of the default. The attention is ON everywhere by default (macOS under the runtime check); `BURITI_NO_NEON_ATTN=1` and
    /// `BURITI_NEON_ATTN=0` switch it off; the check applies on macOS only, and not with `BURITI_NEON_ATTN=1` or `BURITI_DIAG_NEON_ATTN=1`.
    /// Plant ids 1 to 4 of `BURITI_PLANT_A45_NEONATTN` (the executable run once per id) must fail this test; ids 5 of `BURITI_PLANT_A45_NEONCHK` too.
    #[test]
    fn a45_neonattn_default_table() {
        // (macos, no_attn, force_off) -> off?
        let table = [
            (true, false, false, false),
            (true, false, true, true),
            (true, true, false, true),
            (true, true, true, true),
            (false, false, false, false),
            (false, false, true, true),
            (false, true, false, true),
            (false, true, true, true),
        ];
        for (macos, no, off, expect) in table {
            assert_eq!(off_reason(macos, no, off).is_some(), expect, "macos={macos} BURITI_NO_NEON_ATTN={no} BURITI_NEON_ATTN=0:{off}");
        }
        assert!(off_reason(true, false, true).unwrap().contains("BURITI_NEON_ATTN=0"), "the reason names the switch");
        assert!(off_reason(false, true, false).unwrap().contains("BURITI_NO_NEON_ATTN"));
        // (macos, BURITI_NEON_ATTN=1, BURITI_DIAG_NEON_ATTN=1) -> is the runtime check applied?
        for (macos, force_on, diag, expect) in [
            (true, false, false, true),
            (true, true, false, false),
            (true, false, true, false),
            (true, true, true, false),
            (false, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
        ] {
            assert_eq!(needs_check(macos, force_on, diag), expect, "macos={macos} force_on={force_on} diag={diag}");
        }
    }

    /// Data of one call for the check tests.
    struct Data {
        q: Vec<f32>,
        kc: Vec<u16>,
        vc: Vec<u16>,
        pos: usize,
        group: usize,
        hd: usize,
        kv_dim: usize,
        cap: f32,
    }
    fn data(group: usize, hd: usize, pos: usize, n_kv: usize, cap: f32) -> Data {
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 0x51 + (hd * 13 + pos) as u64);
        Data { q, kc, vc, pos, group, hd, kv_dim: n_kv * hd, cap }
    }
    /// One call through the guard. `perturb`: the "kernel" adds 0.01 to the first output element (a wrong kernel, planted through the closure).
    /// Returns the verdict, the output and the scalar output of the same call.
    fn call(guard: &Guard, check: bool, perturb: bool, d: &Data) -> (Verdict, Vec<f32>, Vec<f32>) {
        let scale = 1.0 / (d.hd as f32).sqrt();
        let np = d.pos + 1;
        let c = Call { q: &d.q, kc: &d.kc, vc: &d.vc, pos: d.pos, g: 0, group: d.group, hd: d.hd, kv_dim: d.kv_dim, scale, cap: d.cap };
        let neon = |s: &mut [f32], o: &mut [f32]| {
            unsafe { attend_group_neon(&d.q, &d.kc, &d.vc, d.pos, 0, d.group, d.hd, d.kv_dim, scale, d.cap, s, o) };
            if perturb {
                o[0] += 0.01;
            }
        };
        let (mut s, mut o) = (vec![0f32; d.group * np], vec![0f32; d.group * d.hd]);
        let v = guard.attend(check, &c, &neon, &mut s, &mut o);
        let (mut s2, mut o2) = (vec![0f32; d.group * np], vec![0f32; d.group * d.hd]);
        super::super::attend_group_scalar(&d.q, &d.kc, &d.vc, d.pos, 0, d.group, d.hd, d.kv_dim, scale, d.cap, &mut s2, &mut o2);
        (v, o, o2)
    }
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// (a) A correct kernel passes the check and stays on: the first CHECKS_PER_KEY calls of a key are checked (the kernel's own result comes back,
    /// bit for bit what the later calls give), the next ones run the kernel alone, and the first call of a new position class (a new key) is checked again.
    #[test]
    fn a45_neonchk_a_correct_kernel_passes_and_stays_on() {
        let g = Guard::new();
        let d = data(2, 256, 37, 2, 0.0);
        let alone = call(&Guard::new(), false, false, &d).1;
        assert_ne!(bits(&alone), bits(&call(&Guard::new(), false, false, &d).2), "this shape must tell the two results apart, or the test proves nothing");
        for i in 0..CHECKS_PER_KEY {
            let (v, o, _) = call(&g, true, false, &d);
            assert_eq!(v, Verdict::Checked { ok: true }, "call {i}");
            assert_eq!(bits(&o), bits(&alone), "a checked call returns the bits of the later calls, call {i}");
        }
        for _ in 0..3 {
            let (v, o, _) = call(&g, true, false, &d);
            assert_eq!(v, Verdict::Neon);
            assert_eq!(bits(&o), bits(&alone));
        }
        // a new position class (37 -> 100 positions: 6 bits to 7 bits) is checked from its first call
        let d2 = data(2, 256, 100, 2, 0.0);
        assert_eq!(call(&g, true, false, &d2).0, Verdict::Checked { ok: true });
        // another head size and group, with soft capping
        let d3 = data(4, 128, 20, 2, 3.0);
        assert_eq!(call(&g, true, false, &d3).0, Verdict::Checked { ok: true });
        assert!(!g.is_tripped());
        assert!(!g.logged.load(std::sync::atomic::Ordering::Relaxed));
    }

    /// (b) A wrong kernel result is detected on a checked call: the scalar result is returned, the process-wide flag turns the attention off, every
    /// later call (also of another shape) runs the scalar code, and the log line is written once.
    #[test]
    fn a45_neonchk_a_wrong_kernel_is_detected_and_switches_off() {
        let g = Guard::new();
        let d = data(2, 256, 37, 2, 0.0);
        let (v, o, scalar) = call(&g, true, true, &d);
        assert_eq!(v, Verdict::Checked { ok: false });
        assert_eq!(bits(&o), bits(&scalar), "the scalar result is the one used");
        assert!(g.is_tripped(), "the flag is set");
        assert!(g.logged.load(std::sync::atomic::Ordering::Relaxed), "the line was logged");
        for other in [&d, &data(4, 128, 20, 2, 0.0)] {
            let (v, o, scalar) = call(&g, true, true, other);
            assert_eq!(v, Verdict::Scalar, "after the trip every call is scalar");
            assert_eq!(bits(&o), bits(&scalar));
        }
        // a wrong result from the 3rd checked call of a key (the first two were fine) is still caught
        let g2 = Guard::new();
        assert_eq!(call(&g2, true, false, &d).0, Verdict::Checked { ok: true });
        assert_eq!(call(&g2, true, false, &d).0, Verdict::Checked { ok: true });
        assert_eq!(call(&g2, true, true, &d).0, Verdict::Checked { ok: false });
        assert!(g2.is_tripped());
        // a non-finite result is a difference too
        let g3 = Guard::new();
        let c = Call { q: &d.q, kc: &d.kc, vc: &d.vc, pos: d.pos, g: 0, group: d.group, hd: d.hd, kv_dim: d.kv_dim, scale: 0.0625, cap: 0.0 };
        let nan = |s: &mut [f32], o: &mut [f32]| {
            unsafe { attend_group_neon(&d.q, &d.kc, &d.vc, d.pos, 0, d.group, d.hd, d.kv_dim, 0.0625, 0.0, s, o) };
            o[1] = f32::NAN;
        };
        let (mut s, mut o) = (vec![0f32; d.group * (d.pos + 1)], vec![0f32; d.group * d.hd]);
        assert_eq!(g3.attend(true, &c, &nan, &mut s, &mut o), Verdict::Checked { ok: false });
        assert!(o.iter().all(|x| x.is_finite()), "the scalar result replaced the NaN");
    }

    /// The rounding seen with a correct kernel is accepted (2.11e-5 with heads of 256 on an M5, 2.98e-5 with heads of 512 on an M1); a
    /// difference above the limit of the head size is refused, and a longer head gets proportionally more, never a shorter one.
    #[test]
    fn a72_neonchk_the_tolerance_follows_the_length_of_the_head() {
        for (hd, err, want) in [(256usize, 1.5e-5f32, true), (256, 2.11e-5, true), (256, 9e-5, true), (256, 1.5e-4, false), (512, 2.98e-5, true), (512, 1.5e-4, true), (512, 3e-4, false), (64, 1.5e-4, false)] {
            let g = Guard::new();
            let d = data(2, hd, 8, 1, 0.0);
            let c = Call { q: &d.q, kc: &d.kc, vc: &d.vc, pos: d.pos, g: 0, group: d.group, hd: d.hd, kv_dim: d.kv_dim, scale: 0.0625, cap: 0.0 };
            let off = |s: &mut [f32], o: &mut [f32]| {
                super::super::attend_group_scalar(&d.q, &d.kc, &d.vc, d.pos, 0, d.group, d.hd, d.kv_dim, 0.0625, 0.0, s, o);
                o[1] += err * (1.0 + o[1].abs());
            };
            let (mut s, mut o) = (vec![0f32; d.group * (d.pos + 1)], vec![0f32; d.group * d.hd]);
            assert_eq!(g.attend(true, &c, &off, &mut s, &mut o), Verdict::Checked { ok: want }, "head {hd}, difference {err}");
            assert_eq!(g.is_tripped(), !want);
        }
    }

    /// (c) The key table is bounded: past MAX_KEYS distinct shapes it does not grow and an unknown shape runs the scalar code (never the unchecked kernel).
    #[test]
    fn a45_neonchk_the_key_table_is_bounded() {
        let g = Guard::new();
        let mut verdicts = std::collections::HashMap::new();
        let mut n = 0usize;
        'outer: for group in 1..=8usize {
            for n_kv in 1..=24usize {
                let d = data(group, 8, 1, n_kv, 0.0);
                let (v, o, scalar) = call(&g, true, false, &d);
                *verdicts.entry(format!("{v:?}")).or_insert(0usize) += 1;
                if matches!(v, Verdict::Scalar) {
                    assert_eq!(bits(&o), bits(&scalar));
                }
                n += 1;
                if n >= MAX_KEYS + 20 {
                    break 'outer;
                }
            }
        }
        let len = g.keys.lock().unwrap().len();
        assert_eq!(len, MAX_KEYS, "the table is full and no longer");
        assert_eq!(verdicts.get("Scalar").copied(), Some(20), "the 20 shapes past the limit ran the scalar code: {verdicts:?}");
        // a known key is still counted and still reaches the unchecked state
        let d = data(1, 8, 1, 1, 0.0);
        for _ in 0..CHECKS_PER_KEY + 1 {
            call(&g, true, false, &d);
        }
        assert_eq!(call(&g, true, false, &d).0, Verdict::Neon);
        assert_eq!(g.keys.lock().unwrap().len(), MAX_KEYS);
    }

    /// The guard of the test process reports a wrong kernel and changes nothing for the other tests: the kernel's result stays, nothing is switched off.
    #[test]
    fn a71_neonchk_the_guard_of_the_tests_reports_and_switches_nothing_off() {
        let g = Guard::observer();
        let d = data(2, 256, 37, 2, 0.0);
        let wrong = call(&Guard::new(), false, true, &d).1;
        let (v, o, _) = call(&g, true, true, &d);
        assert_eq!(v, Verdict::Checked { ok: false });
        assert_eq!(bits(&o), bits(&wrong), "the kernel's result stays");
        assert!(!g.is_tripped());
        assert_eq!(call(&g, true, false, &d).0, Verdict::Checked { ok: true }, "the next call is an ordinary one");
    }

    /// (d) Where the check does not apply (any platform but macOS: `needs_check(false, ..)`), nothing is checked, remembered or logged: the kernel
    /// result is used as it is, even a wrong one (the guard is not a second opinion there).
    #[test]
    fn a45_neonchk_nothing_is_checked_off_macos() {
        let check = needs_check(false, false, false);
        assert!(!check);
        let g = Guard::new();
        let d = data(2, 256, 37, 2, 0.0);
        for perturb in [false, true] {
            let (v, o, scalar) = call(&g, check, perturb, &d);
            assert_eq!(v, Verdict::Neon);
            if perturb {
                assert_ne!(bits(&o), bits(&scalar), "the (wrong) kernel result is used unchanged");
            }
        }
        assert!(g.keys.lock().unwrap().is_empty(), "no key was recorded");
        assert!(!g.is_tripped());
        assert!(!g.logged.load(std::sync::atomic::Ordering::Relaxed));
        // and on macOS the same wrong kernel IS caught
        assert!(needs_check(true, false, false));
        assert_eq!(call(&Guard::new(), needs_check(true, false, false), true, &d).0, Verdict::Checked { ok: false });
    }

    /// Runs the kernel and the reference on the same data; returns (scores equal, output equal) bit for bit.
    fn run_both(group: usize, hd: usize, pos: usize, cap: f32, seed: u64) -> (bool, bool) {
        let (n_kv, g) = (3usize, 1usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, seed);
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut s1, mut s2) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
        let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
        unsafe { attend_group_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1) };
        attend_group_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
        (s1.iter().zip(&s2).all(|(a, b)| a.to_bits() == b.to_bits()), o1.iter().zip(&o2).all(|(a, b)| a.to_bits() == b.to_bits()))
    }

    /// Runs `f` with the hint distance `d` on this thread; returns its result and the rows it hinted.
    fn with_pf<R>(d: usize, f: impl FnOnce() -> R) -> (R, usize) {
        PF_OVERRIDE.with(|c| c.set(Some(d)));
        HINTS.with(|c| c.set(0));
        let r = f();
        PF_OVERRIDE.with(|c| c.set(None));
        (r, HINTS.with(|c| c.get()))
    }

    /// a75: the cache hint of the K and V loops. The cache ends exactly at the last element the last position reads, so the hints of the
    /// last positions ask for rows that do not exist (an address only): the kernel gives, bit for bit, the lane reference with the hint
    /// on and off, stays within the tolerance of the scalar code, and the number of rows asked for is the expected one: with a distance,
    /// four per 4-position pass of the scores and one per position in every pass of the weighted sum; with distance 0, none.
    /// Planted (`BURITI_PLANT_A75_PFHINT`): 3 = the hint is issued with distance 0 too, 4 = no hint at all.
    #[test]
    fn a75_neon_attention_hints_ahead_and_changes_no_bit() {
        let (group, hd, pos, n_kv) = (2usize, 128usize, 36usize, 2usize);
        let (g, kv_dim, np) = (n_kv - 1, n_kv * hd, pos + 1);
        let (q, mut kc, mut vc) = sample(group, hd, pos, n_kv, 0xA75);
        kc.truncate(pos * kv_dim + (g + 1) * hd);
        vc.truncate(pos * kv_dim + (g + 1) * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let run = |d: usize| {
            with_pf(d, || {
                let (mut s, mut o) = (vec![0f32; group * np], vec![0f32; group * hd]);
                unsafe { attend_group_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut s, &mut o) };
                (s, o)
            })
        };
        let (mut sr, mut or) = (vec![0f32; group * np], vec![0f32; group * hd]);
        attend_group_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sr, &mut or);
        let (mut ss, mut os) = (vec![0f32; group * np], vec![0f32; group * hd]);
        super::super::attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut ss, &mut os);
        // two heads and 32 dimensions per pass of the weighted sum: one pair of heads times 128 / 32 passes
        let v_passes = group.div_ceil(2) * (hd / 32);
        for d in [1usize, 8, 64] {
            let ((s, o), hints) = run(d);
            assert_eq!(bits(&s), bits(&sr), "distance {d}: scores");
            assert_eq!(bits(&o), bits(&or), "distance {d}: output");
            assert!(o.iter().zip(&os).all(|(a, b)| (a - b).abs() <= 2e-5 * (1.0 + b.abs())), "distance {d}: against the scalar code");
            assert_eq!(hints, 4 * (np / 4) + np * v_passes, "distance {d}: rows asked for (K + V)");
        }
        let ((s, o), hints) = run(0);
        assert_eq!(hints, 0, "distance 0 switches the hint off");
        assert_eq!(bits(&s), bits(&sr));
        assert_eq!(bits(&o), bits(&or));
    }

    /// The core claim: the NEON kernel (emulated off ARM64) gives, bit for bit, the reference of the same arithmetic order, for head groups
    /// of 1 to 8, head sizes with and without the 8-dimension remainder, every position count around the blocks of four, with and
    /// without soft capping.
    #[test]
    fn neon_attention_equals_the_lane_reference_bit_for_bit() {
        for (group, hd) in [(1usize, 8usize), (2, 24), (3, 40), (4, 64), (5, 72), (7, 96), (8, 128), (3, 256)] {
            for pos in [0usize, 1, 2, 3, 4, 5, 7, 8, 11, 30] {
                for cap in [0.0f32, 3.0] {
                    let (s, o) = run_both(group, hd, pos, cap, (group * 1000 + hd * 7 + pos) as u64);
                    assert!(s, "scores differ: group={group} hd={hd} pos={pos} cap={cap}");
                    assert!(o, "output differs: group={group} hd={hd} pos={pos} cap={cap}");
                }
            }
        }
        // a longer context (many blocks) for the common shapes
        for (group, hd, pos) in [(4usize, 64usize, 101usize), (7, 128, 64)] {
            let (s, o) = run_both(group, hd, pos, 0.0, 77);
            assert!(s && o, "group={group} hd={hd} pos={pos}");
        }
    }

    /// And within the usual tolerance of the scalar attention (the existing `attention_matches_scalar` bound).
    #[test]
    fn neon_attention_matches_the_scalar_code_within_tolerance() {
        for (group, hd, pos) in [(4usize, 64usize, 37usize), (7, 64, 100), (3, 128, 20), (6, 64, 0), (1, 64, 5), (3, 72, 9)] {
            let (n_kv, g) = (3usize, 1usize);
            let kv_dim = n_kv * hd;
            let (q, kc, vc) = sample(group, hd, pos, n_kv, 11 + hd as u64);
            let scale = 1.0 / (hd as f32).sqrt();
            for cap in [0.0f32, 3.0] {
                let (mut s1, mut s2) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
                let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
                unsafe { attend_group_neon(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s1, &mut o1) };
                super::super::attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut s2, &mut o2);
                for (a, b) in o1.iter().zip(&o2) {
                    assert!((a - b).abs() <= 2e-5 * (1.0 + b.abs()), "group={group} hd={hd} pos={pos} cap={cap}: {a} vs {b}");
                }
            }
        }
    }

    /// The 4 lanes of a vector, on both targets (the emulator uses arrays, ARM64 uses vector types).
    unsafe fn lanes_of(v: float32x4_t) -> [f32; 4] {
        let mut o = [0f32; 4];
        vst1q_f32(o.as_mut_ptr(), v);
        o
    }

    /// The score of a position does not depend on how the positions are blocked: the four-row kernel plus the joint horizontal sum give,
    /// for each row, the very bits of the one-row kernel plus its own horizontal sum (so a token alone and a token inside a prefill batch,
    /// a position in a block of four and a position in the tail, all agree), for head sizes with and without the 8-dimension remainder.
    #[test]
    fn a_score_does_not_depend_on_the_blocking() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed % 20001) as f32 / 10000.0 - 1.0) * 3.0
        };
        for hd in [8usize, 16, 24, 40, 64, 72, 128, 256] {
            for _ in 0..20 {
                let q: Vec<f32> = (0..hd).map(|_| next()).collect();
                let mut k = vec![0f32; 4 * MAX_HEAD_DIM];
                for r in 0..4 {
                    for d in 0..hd {
                        k[r * MAX_HEAD_DIM + d] = next();
                    }
                }
                unsafe {
                    let v4 = score_lanes_x4(q.as_ptr(), k.as_ptr(), hd);
                    let s4 = lanes_of(vpaddq_f32(vpaddq_f32(v4[0], v4[1]), vpaddq_f32(v4[2], v4[3])));
                    for r in 0..4 {
                        let v1 = score_lanes(q.as_ptr(), k.as_ptr().add(r * MAX_HEAD_DIM), hd);
                        let p = vpaddq_f32(v1, v1);
                        let one = vgetq_lane_f32::<0>(vpaddq_f32(p, p));
                        assert_eq!(s4[r].to_bits(), one.to_bits(), "hd={hd} row {r}");
                        assert_eq!(lanes_of(v4[r]).map(f32::to_bits), lanes_of(v1).map(f32::to_bits), "hd={hd} row {r}: the lanes before the sum");
                    }
                }
            }
        }
    }

    /// Teeth: a planted defect in each part (the 8-dimension remainder of the score, the head order of the weighted sum, the lane order
    /// of the four horizontal sums) breaks the bit-for-bit comparison, and the self-test sees it; the unplanted run passes.
    #[test]
    fn planted_defects_are_caught() {
        assert!(self_test());
        for (n, group, hd, pos) in [(1u8, 3usize, 72usize, 9usize), (2, 3, 64, 9), (3, 3, 64, 9)] {
            let (s, o) = run_both(group, hd, pos, 0.0, 5);
            assert!(s && o, "unplanted must pass");
            let (s, o) = with_plant(n, || run_both(group, hd, pos, 0.0, 5));
            assert!(!(s && o), "plant {n} was not caught");
            assert!(!with_plant(n, self_test), "plant {n} was not caught by the self-test");
        }
    }

    /// The reference itself is not vacuous: a different but plausible order (a plain sequential sum) gives different bits on some
    /// inputs, so equality with the reference is a real statement about the order.
    #[test]
    fn the_order_matters_for_the_bits() {
        let (group, hd, pos, n_kv, g) = (2usize, 64usize, 20usize, 2usize, 0usize);
        let kv_dim = n_kv * hd;
        let (q, kc, vc) = sample(group, hd, pos, n_kv, 3);
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut s1, mut s2) = (vec![0f32; group * (pos + 1)], vec![0f32; group * (pos + 1)]);
        let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
        attend_group_reference_lanes(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut s1, &mut o1);
        super::super::attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut s2, &mut o2);
        assert!(o1.iter().zip(&o2).any(|(a, b)| a.to_bits() != b.to_bits()), "the scalar order and the lane order must differ in some bit");
    }

    /// The conversion helper and the reductions follow the definitions (worked by hand). Off ARM64 only: on ARM the intrinsics take vector types.
    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn emulated_pieces_by_hand() {
        // f16 -> f32: 1.0, -2.0, the smallest subnormal 2^-24, the largest finite 65504, 0, -0, 0.333251953125, 100
        let h: [u16; 8] = [0x3C00, 0xC000, 0x0001, 0x7BFF, 0x0000, 0x8000, 0x3555, 0x5640];
        let (lo, hi) = unsafe { cvt8(h.as_ptr()) };
        assert_eq!(lo[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(lo[1].to_bits(), (-2.0f32).to_bits());
        assert_eq!(lo[2].to_bits(), (2.0f32).powi(-24).to_bits());
        assert_eq!(lo[3].to_bits(), 65504.0f32.to_bits());
        assert_eq!(hi[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(hi[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(hi[2].to_bits(), 0.333251953125f32.to_bits());
        assert_eq!(hi[3].to_bits(), 100.0f32.to_bits());
        // faddp: pairwise sums; the two-step tree equals (l0 + l1) + (l2 + l3)
        let v = [1e8f32, 1.0, -1e8, 1.0];
        let p = vpaddq_f32(v, v);
        assert_eq!(p, [1e8 + 1.0, -1e8 + 1.0, 1e8 + 1.0, -1e8 + 1.0]);
        assert_eq!(vgetq_lane_f32::<0>(vpaddq_f32(p, p)).to_bits(), ((1e8f32 + 1.0) + (-1e8f32 + 1.0)).to_bits());
        // four rows together = each row alone
        let rows = [[1.0f32, 2.0, 3.0, 4.0], [1e8, 1.0, -1e8, 1.0], [0.1, 0.2, 0.3, 0.4], [-5.0, 6.0, -7.0, 8.0]];
        let s = vpaddq_f32(vpaddq_f32(rows[0], rows[1]), vpaddq_f32(rows[2], rows[3]));
        for r in 0..4 {
            let one = vpaddq_f32(rows[r], rows[r]);
            assert_eq!(s[r].to_bits(), vgetq_lane_f32::<0>(vpaddq_f32(one, one)).to_bits(), "row {r}");
            assert_eq!(s[r].to_bits(), ((rows[r][0] + rows[r][1]) + (rows[r][2] + rows[r][3])).to_bits());
        }
        // fused: one rounding (the emulation is `mul_add`)
        let f = vfmaq_f32([-1.0; 4], [1.0 + f32::EPSILON; 4], [1.0 + f32::EPSILON; 4]);
        assert_eq!(f[0].to_bits(), ((1.0f32 + f32::EPSILON).mul_add(1.0 + f32::EPSILON, -1.0)).to_bits());
    }
}
