//! NEON kernel for the Gated DeltaNet recurrence of Qwen3.5 / Qwen3-Next (ARM64; ROADMAP item 16). On ARM64 `gdn_head` fell back to
//! `gdn_head_generic`; this is the NEON twin of `gdn_head_avx2` (the x86 kernel).
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware and no speed was measured (every speed
//! statement is "expected, not measured"). What is shown: through the emulator of `neon_emu.rs` on x86 and the aarch64 type check of
//! `tools/verify-neon-aarch64/lib.rs`, the kernel gives, BIT FOR BIT, the result of `gdn_head_generic` (state and output) for many
//! head sizes (including sizes that are not a multiple of 8, with the scalar tail), strides and token counts, and a batch equals the
//! tokens one by one. At run time on ARM64 the first use runs `self_test` (the kernel against `gdn_head_reference`, a plain-Rust copy
//! of the generic arithmetic, exactly); a failure, or `BURITI_FORCE_GENERIC`, sends the recurrence back to the generic path.
//!
//! **Arithmetic (the contract; NO fused multiply-add anywhere, on purpose, the same as the AVX2 kernel).** Per row `j` of the `S x S`
//! state and per token: `row *= exp(g)`; `dot = M[j] . k` with 8 accumulators (lane `l` of two 4-lane vectors `lo`, `hi` accumulates
//! the products `x[8c + l] * y[8c + l]`, one multiply and one add each), reduced as `((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7))`,
//! plus a sequential scalar tail for the `S % 8` last elements; `d = (v[j] - dot) * beta`; `row += d * k` (multiply, then add);
//! `out[j] = (M[j] . q) * (1 / sqrt(S))` with the same dot. This is exactly `dot8` of `qwen35.rs`, so the order of the summation
//! needs NO change in the generic path.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "neon_emu.rs"]
mod emu;
#[cfg(not(target_arch = "aarch64"))]
use emu::*;

// Test hook (tests only): a deliberately planted defect, to prove that the tests fail on it. Compiles to `false` in the program.
// Two ways to switch one on: the thread-local (the planted-defect test of this file) or the environment variable
// `BURITI_PLANT_A21_GDN=<n>` (the lead runs each plant from the built test executable).
#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn env_plant() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A21_GDN").ok().and_then(|s| s.parse().ok()).unwrap_or(0))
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

/// `dot8`'s final reduction of the two accumulator vectors: `((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7))`.
#[inline(always)]
unsafe fn red(lo: float32x4_t, hi: float32x4_t) -> f32 {
    let h = vaddq_f32(lo, hi); // [a0+a4, a1+a5, a2+a6, a3+a7]
    if plant(5) {
        // planted: another association of the same four numbers
        return vgetq_lane_f32::<0>(h) + (vgetq_lane_f32::<1>(h) + (vgetq_lane_f32::<2>(h) + vgetq_lane_f32::<3>(h)));
    }
    let p = vpaddq_f32(h, h); // [h0+h1, h2+h3, h0+h1, h2+h3]
    vgetq_lane_f32::<0>(p) + vgetq_lane_f32::<1>(p)
}

/// One value head of the Gated DeltaNet over `n` tokens, state `m` updated in place (same contract as `gdn_head`; the caller checked
/// the bounds: `m.len() >= s * s`, `out.len() >= n * s`, the row strides cover `n` tokens).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub unsafe fn gdn_head_neon(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], beta: &[f32], out: &mut [f32]) {
    assert!(m.len() >= s * s && out.len() >= n * s && g.len() >= n && beta.len() >= n);
    if n > 0 {
        assert!(q.len() >= (n - 1) * q_stride + s && k.len() >= (n - 1) * k_stride + s && v.len() >= (n - 1) * v_stride + s);
    }
    let scale = if plant(1) { 1.0 } else { 1.0 / (s as f32).sqrt() };
    let nv = s / 8;
    let tail_from = nv * 8;
    let eg: Vec<f32> = (0..n).map(|t| g[t].exp()).collect();
    let z = vdupq_n_f32(0.0);
    for j in 0..s {
        let row = m.as_mut_ptr().add(j * s);
        for t in 0..n {
            let kt = k.as_ptr().add(t * k_stride);
            let qt = q.as_ptr().add(t * q_stride);
            let e = if plant(2) && j % 2 == 1 { 1.0 } else { eg[t] };
            // decay and `M k`
            let (mut lo, mut hi) = (z, z);
            for c in 0..nv {
                let o = c * 8;
                let r0 = vmulq_n_f32(vld1q_f32(row.add(o)), e);
                let r1 = vmulq_n_f32(vld1q_f32(row.add(o + 4)), e);
                vst1q_f32(row.add(o), r0);
                vst1q_f32(row.add(o + 4), r1);
                lo = vaddq_f32(lo, vmulq_f32(r0, vld1q_f32(kt.add(o))));
                hi = vaddq_f32(hi, vmulq_f32(r1, vld1q_f32(kt.add(o + 4))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = if plant(7) { *row.add(i) } else { *row.add(i) * eg[t] };
                *row.add(i) = r;
                tail += r * *kt.add(i);
            }
            let dot = red(lo, hi) + tail;
            let vj = *v.get_unchecked(t * v_stride + j);
            let d = if plant(3) {
                (dot - vj) * beta[t]
            } else if plant(6) {
                vj - dot
            } else {
                (vj - dot) * beta[t]
            };
            // `M += d k^T` and `M q`
            let (mut lo, mut hi) = (z, z);
            for c in 0..nv {
                let o = c * 8;
                let r0 = vaddq_f32(vld1q_f32(row.add(o)), vmulq_n_f32(vld1q_f32(kt.add(o)), d));
                let r1 = vaddq_f32(vld1q_f32(row.add(o + 4)), vmulq_n_f32(vld1q_f32(kt.add(o + 4)), d));
                vst1q_f32(row.add(o), r0);
                vst1q_f32(row.add(o + 4), r1);
                lo = vaddq_f32(lo, vmulq_f32(r0, vld1q_f32(qt.add(o))));
                hi = vaddq_f32(hi, vmulq_f32(r1, vld1q_f32(qt.add(o + 4))));
            }
            let mut tail = 0f32;
            for i in tail_from..s {
                let r = *row.add(i) + d * *kt.add(i);
                *row.add(i) = r;
                if !plant(4) {
                    tail += r * *qt.add(i);
                }
            }
            *out.get_unchecked_mut(t * s + j) = (red(lo, hi) + tail) * scale;
        }
    }
}

/// `dot8` of `qwen35.rs` (8 accumulators, a fixed reduction, then the sequential tail).
fn dot8_ref(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for l in 0..8 {
            acc[l] += x[l] * y[l];
        }
    }
    let mut tail = 0f32;
    for (x, y) in ra.iter().zip(rb) {
        tail += x * y;
    }
    ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7])) + tail
}

/// The reference of the self-test: plain Rust, token by token, the arithmetic of `gdn_head_generic` (no vector types). A test of
/// `qwen35_tests.rs` proves it equals `gdn_head_generic` bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn gdn_head_reference(s: usize, n: usize, m: &mut [f32], q: &[f32], q_stride: usize, k: &[f32], k_stride: usize, v: &[f32], v_stride: usize, g: &[f32], beta: &[f32], out: &mut [f32]) {
    let scale = 1.0 / (s as f32).sqrt();
    let mut delta = vec![0f32; s];
    for t in 0..n {
        let (qt, kt, vt) = (&q[t * q_stride..t * q_stride + s], &k[t * k_stride..t * k_stride + s], &v[t * v_stride..t * v_stride + s]);
        let eg = g[t].exp();
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            for x in row.iter_mut() {
                *x *= eg;
            }
            delta[j] = (vt[j] - dot8_ref(row, kt)) * beta[t];
        }
        for j in 0..s {
            let row = &mut m[j * s..(j + 1) * s];
            for (x, kk) in row.iter_mut().zip(kt) {
                *x += delta[j] * kk;
            }
            out[t * s + j] = dot8_ref(row, qt) * scale;
        }
    }
}

/// Deterministic test data: (q, k, v, g, beta, m0), with row strides `s + 3`.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn sample(s: usize, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st % 20001) as f32 / 10000.0) - 1.0
    };
    let stride = s + 3;
    let q = (0..n.max(1) * stride).map(|_| next()).collect();
    let k = (0..n.max(1) * stride).map(|_| next()).collect();
    let v = (0..n.max(1) * stride).map(|_| next() * 2.0).collect();
    let g = (0..n.max(1)).map(|_| -next().abs() * 0.5).collect();
    let b = (0..n.max(1)).map(|_| 0.5 + next() * 0.25).collect();
    let m = (0..s * s).map(|_| next() * 0.7).collect();
    (q, k, v, g, b, m)
}

/// Run once at the first use on ARM64: the kernel against the reference, exactly (state and output), on sizes with and without the
/// scalar tail and with a batch of several tokens. A failure turns the NEON recurrence off (the generic path keeps running).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub fn self_test() -> bool {
    for (s, n) in [(20usize, 3usize), (16, 1), (8, 4), (5, 2)] {
        let (q, k, v, g, b, m0) = sample(s, n, 0x51ED_2705 ^ (s as u64 * 131 + n as u64));
        let stride = s + 3;
        let (mut m1, mut m2) = (m0.clone(), m0);
        let (mut o1, mut o2) = (vec![0f32; n * s], vec![0f32; n * s]);
        // SAFETY: NEON is part of ARMv8; on other CPUs (tests) the instructions are emulated.
        unsafe { gdn_head_neon(s, n, &mut m1, &q, stride, &k, stride, &v, stride, &g, &b, &mut o1) };
        gdn_head_reference(s, n, &mut m2, &q, stride, &k, stride, &v, stride, &g, &b, &mut o2);
        if m1.iter().zip(&m2).any(|(a, c)| a.to_bits() != c.to_bits()) || o1.iter().zip(&o2).any(|(a, c)| a.to_bits() != c.to_bits()) {
            return false;
        }
    }
    true
}

/// Is the NEON recurrence in use in this process? ARM64 only; decided once (`BURITI_FORCE_GENERIC` and a failed self-test switch it off).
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
                eprintln!("[native] NEON Gated DeltaNet recurrence: on (self-test passed)");
            } else {
                eprintln!("[native] warning: the NEON Gated DeltaNet recurrence failed the self-test; using the generic path (slower)");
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

    /// Runs the kernel and the reference over `n` tokens in chunks of `chunk`; `true` when state and output are identical bit for bit.
    fn same(s: usize, n: usize, chunk: usize, seed: u64) -> bool {
        let (q, k, v, g, b, m0) = sample(s, n, seed);
        let stride = s + 3;
        let (mut m1, mut m2) = (m0.clone(), m0);
        let (mut o1, mut o2) = (vec![0f32; n * s], vec![0f32; n * s]);
        let mut t = 0;
        while t < n {
            let c = chunk.min(n - t);
            unsafe { gdn_head_neon(s, c, &mut m1, &q[t * stride..], stride, &k[t * stride..], stride, &v[t * stride..], stride, &g[t..t + c], &b[t..t + c], &mut o1[t * s..(t + c) * s]) };
            t += c;
        }
        gdn_head_reference(s, n, &mut m2, &q, stride, &k, stride, &v, stride, &g, &b, &mut o2);
        m1.iter().zip(&m2).all(|(a, c)| a.to_bits() == c.to_bits()) && o1.iter().zip(&o2).all(|(a, c)| a.to_bits() == c.to_bits())
    }

    const SHAPES: [(usize, usize); 9] = [(1, 3), (5, 2), (8, 1), (13, 4), (16, 3), (20, 5), (24, 2), (64, 7), (128, 3)];

    #[test]
    fn neon_recurrence_equals_the_reference_bit_for_bit() {
        for (i, (s, n)) in SHAPES.iter().enumerate() {
            assert!(same(*s, *n, *n, 100 + i as u64), "S={s} n={n}");
        }
    }

    /// A batch equals the tokens one by one (CLAUDE.md principle 1), any split.
    #[test]
    fn neon_recurrence_batch_equals_sequential() {
        for (s, n) in [(20usize, 7usize), (64, 5), (13, 6)] {
            for chunk in [1usize, 2, 7] {
                assert!(same(s, n, chunk, 300 + s as u64), "S={s} n={n} chunk={chunk}");
            }
        }
    }

    #[test]
    fn self_test_passes_on_the_emulator() {
        assert!(self_test());
    }

    /// Every planted defect must change the bits on at least one shape (the shapes have tails, odd rows, several tokens).
    #[test]
    fn planted_defects_are_caught() {
        for p in 1..=7u8 {
            let caught = with_plant(p, || SHAPES.iter().enumerate().any(|(i, (s, n))| !same(*s, *n, *n, 100 + i as u64)));
            assert!(caught, "planted defect {p} was not caught");
        }
        assert!(self_test(), "the planted switch must be off again");
    }

    #[test]
    fn the_self_test_fails_on_a_planted_defect() {
        for p in [1u8, 2, 3, 4, 5, 6, 7] {
            assert!(!with_plant(p, self_test), "self-test passed with planted defect {p}");
        }
    }
}
