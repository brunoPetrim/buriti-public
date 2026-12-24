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
    for t in 0..np {
        let vp = vc.add(t * kv_dim + base);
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
    // 1) scores
    let mut t = 0;
    if np >= 4 {
        let mut buf4 = [0f32; 4 * MAX_HEAD_DIM];
        while t + 4 <= np {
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
        if o1.iter().zip(&o2).any(|(a, b)| a.to_bits() != b.to_bits()) || s1.iter().zip(&s2).any(|(a, b)| a.to_bits() != b.to_bits()) {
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
    *ON.get_or_init(|| std::env::var("BURITI_DIAG_NEON_ATTN").map(|v| v == "1").unwrap_or(false))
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

/// Is the NEON attention in use in this process? ARM64 only; decided once (`BURITI_FORCE_GENERIC`, the diagnostic `BURITI_NO_NEON_ATTN=1` and a failed self-test
/// switch it off). `BURITI_NO_NEON_ATTN` (2026-12-23) switches off ONLY the attention: the macOS runner gives a different first token from the Windows golden with
/// every matrix kernel (sdot, vmull) and gives the golden only with everything off, so the attention is the one part all the wrong runs share.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *OK.get_or_init(|| {
            if crate::native::force_generic() {
                return false;
            }
            if std::env::var("BURITI_NO_NEON_ATTN").map(|v| v == "1").unwrap_or(false) {
                eprintln!("[native] NEON attention (f16 KV cache): off (BURITI_NO_NEON_ATTN=1, the scalar attention runs)");
                return false;
            }
            let ok = self_test();
            if ok {
                eprintln!("[native] NEON attention (f16 KV cache): on (self-test passed)");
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

    fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
        PLANT.with(|c| c.set(n));
        let r = f();
        PLANT.with(|c| c.set(0));
        r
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
