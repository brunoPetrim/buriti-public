//! NEON attention for the 4-bit KV cache (`kvq4.rs`, ARM64). The arithmetic is the contract of that module and the results equal
//! `attend_generic` BIT FOR BIT: the scores are exact integer dot products (`vmull` + `vpadal`, which every ARM64 processor has; no
//! `sdot`) and the weighted sum of V is a multiplication and an addition per lane, not fused.
//!
//! Nothing here ran on ARM hardware when it was written and no speed was measured. On x86 the tests run it through the emulator of
//! `neon_emu.rs`; at run time on ARM64 the first use runs `self_test`, and a failure or `BURITI_FORCE_GENERIC` keeps the generic path.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(not(target_arch = "aarch64"))]
#[allow(dead_code)]
#[path = "neon_emu.rs"]
mod emu;
#[cfg(not(target_arch = "aarch64"))]
use emu::*;

use super::{plant, Q4Blk, QBlk, MAX_BLOCKS, QB};
use crate::native::quant::f16_to_f32;

/// The signed codes of a block: values 0..16 and 16..32.
#[inline(always)]
unsafe fn codes(b: &Q4Blk) -> (int8x16_t, int8x16_t) {
    let x = vld1q_u8(b.q.as_ptr());
    let eight = vdupq_n_s8(8);
    (vsubq_s8(vreinterpretq_s8_u8(vandq_u8(x, vdupq_n_u8(15))), eight), vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(x)), eight))
}

/// 16 signed bytes as four f32 vectors.
#[inline(always)]
unsafe fn widen(x: int8x16_t) -> [float32x4_t; 4] {
    let lo = vmovl_s8(vget_low_s8(x));
    let hi = vmull_high_s8(x, vdupq_n_s8(1));
    [vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vcvtq_f32_s32(vmovl_high_s16(lo)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vcvtq_f32_s32(vmovl_high_s16(hi))]
}

/// Weighted sum of one block of V for `J` heads, the sums in registers over all positions.
#[inline(always)]
unsafe fn pv<const J: usize>(vc: &[Q4Blk], bs: usize, sc: &[f32], np: usize, o: &mut [f32], hd: usize) {
    let mut acc = [[vdupq_n_f32(0.0); 8]; J];
    for t in 0..np {
        let blk = &vc[t * bs];
        let (lo, hi) = codes(blk);
        let (a, b) = if plant(23) { (widen(hi), widen(lo)) } else { (widen(lo), widen(hi)) };
        let f = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
        let d = f16_to_f32(blk.d);
        for j in 0..J {
            let w = sc[j * np + t] * d;
            for i in 0..8 {
                acc[j][i] = vaddq_f32(acc[j][i], vmulq_n_f32(f[i], w));
            }
        }
    }
    for j in 0..J {
        let row = &mut o[j * hd..][..QB];
        for i in 0..8 {
            vst1q_f32(row.as_mut_ptr().add(i * 4), acc[j][i]);
        }
    }
}

/// `attend_generic` with NEON; same contract, the caller checked the bounds.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn attend_neon(q: &[QBlk], kc: &[Q4Blk], vc: &[Q4Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    let (np, nb, bs) = (pos + 1, hd / QB, kv_dim / QB);
    let hb = g * nb;
    let zero = vdupq_n_s8(0);
    let mut u = [[(zero, zero); 4]; MAX_BLOCKS];
    let mut d = [[0f32; 4]; MAX_BLOCKS];
    let mut t = 0;
    while t < np {
        let n = (np - t).min(4);
        for r in 0..n {
            for (b, blk) in kc[(t + r) * bs + hb..][..nb].iter().enumerate() {
                u[b][r] = codes(blk);
                d[b][r] = f16_to_f32(blk.d);
            }
        }
        for j in 0..group {
            let mut s = vdupq_n_f32(0.0);
            for (b, qb) in q[j * nb..(j + 1) * nb].iter().enumerate() {
                let (ql, qh) = (vld1q_s8(qb.q.as_ptr()), vld1q_s8(qb.q.as_ptr().add(16)));
                let mut a = [vdupq_n_s32(0); 4];
                for r in 0..4 {
                    let (kl, kh) = u[b][r];
                    let mut x = vpadalq_s16(vdupq_n_s32(0), vmull_s8(vget_low_s8(kl), vget_low_s8(ql)));
                    x = vpadalq_s16(x, vmull_high_s8(kl, ql));
                    if !plant(22) {
                        x = vpadalq_s16(x, vmull_s8(vget_low_s8(kh), vget_low_s8(qh)));
                        x = vpadalq_s16(x, vmull_high_s8(kh, qh));
                    }
                    a[r] = x;
                }
                let i = if plant(21) { vpaddq_s32(vpaddq_s32(a[0], a[2]), vpaddq_s32(a[1], a[3])) } else { vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3])) };
                let dq = if plant(24) { q[j * nb].d } else { qb.d };
                let dd = vmulq_n_f32(vld1q_f32(d[b].as_ptr()), dq);
                s = vaddq_f32(s, vmulq_f32(dd, vcvtq_f32_s32(i)));
            }
            let mut four = [0f32; 4];
            vst1q_f32(four.as_mut_ptr(), vmulq_n_f32(s, scale));
            scores[j * np + t..][..n].copy_from_slice(&four[..n]);
        }
        t += n;
    }
    super::weights(&mut scores[..group * np], np, cap);
    let mut j = 0;
    while j < group {
        let jn = (group - j).min(2);
        for b in 0..nb {
            let sc = &scores[j * np..];
            let o = &mut out[j * hd + b * QB..];
            if jn == 2 {
                pv::<2>(&vc[hb + b..], bs, sc, np, o, hd);
            } else {
                pv::<1>(&vc[hb + b..], bs, sc, np, o, hd);
            }
        }
        j += jn;
    }
}

/// The kernel against the generic code, exactly, on shapes with and without a rest of positions and heads.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn self_test() -> bool {
    [(3usize, 96usize, 10usize, 0.0f32), (2, 64, 5, 3.0), (1, 32, 0, 0.0), (4, 128, 7, 0.0)].iter().enumerate().all(|(i, &(group, hd, pos, cap))| {
        let (q, kc, vc) = super::sample(group, hd, pos, 2, 71 + i as u64);
        let (np, scale) = (pos + 1, 1.0 / (hd as f32).sqrt());
        let (mut s1, mut s2) = (vec![0f32; group * np], vec![0f32; group * np]);
        let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
        // SAFETY: NEON is part of ARMv8; on other processors (tests) the instructions are emulated.
        unsafe { attend_neon(&q, &kc, &vc, pos, 1, group, hd, 2 * hd, scale, cap, &mut s1, &mut o1) };
        super::attend_generic(&q, &kc, &vc, pos, 1, group, hd, 2 * hd, scale, cap, &mut s2, &mut o2);
        s1.iter().zip(&s2).chain(o1.iter().zip(&o2)).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
    })
}

/// Is the NEON kernel in use in this process? ARM64 only; decided once.
#[cfg(target_arch = "aarch64")]
pub(crate) fn enabled() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        if crate::native::force_generic() {
            return false;
        }
        let ok = self_test();
        if ok {
            eprintln!("[native] NEON attention (q4_0 KV cache): on (self-test passed)");
        } else {
            eprintln!("[native] warning: the NEON q4 attention failed the self-test; using the generic attention (slower)");
        }
        ok
    })
}
