//! NEON (ARM64) kernel of the Walsh-Hadamard transform of `hadamard.rs`, the same bits as its generic code (`fwht_generic`): the same additions and
//! subtractions, no fused operation. Child module of `neon.rs`. Without ARM hardware the tests run it on the emulator (`neon_emu.rs`); on a real ARM CPU
//! `self_test` compares it with the generic code once, and a difference sends the transform back to the generic code.

use super::*;

/// The normalized transform of `b` in place, natural order. The passes of 1 and 2 are scalar (they stay inside four values), the others use registers.
///
/// # Safety
/// NEON is part of ARMv8; the length of `b` is a power of two.
pub unsafe fn fwht(b: &mut [f32], scale: f32, planted: bool) {
    let n = b.len();
    assert!(n >= 4 && n.is_power_of_two());
    for c in b.chunks_exact_mut(4) {
        let (p, q, r, s) = (c[0] + c[1], c[0] - c[1], c[2] + c[3], c[2] - c[3]);
        (c[0], c[1], c[2], c[3]) = (p + r, q + s, p - r, q - s);
    }
    let p = b.as_mut_ptr();
    let mut h = 4;
    while h < n {
        for c in (0..n).step_by(2 * h) {
            for j in (c..c + h).step_by(4) {
                let (x, y) = (vld1q_f32(p.add(j)), vld1q_f32(p.add(j + h)));
                vst1q_f32(p.add(j), vaddq_f32(x, y));
                // planted: the difference the wrong way round
                vst1q_f32(p.add(j + h), if planted { vsubq_f32(y, x) } else { vsubq_f32(x, y) });
            }
        }
        h *= 2;
    }
    for i in (0..n).step_by(4) {
        vst1q_f32(p.add(i), vmulq_n_f32(vld1q_f32(p.add(i)), scale));
    }
}

/// Does the kernel give the bits of `generic` for blocks of 4 to 4096 values?
pub fn self_test(generic: impl Fn(&mut [f32], f32), planted: bool) -> bool {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for bits in 2..=12 {
        let x: Vec<f32> = (0..1usize << bits)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 20001) as f32 / 10000.0 - 1.0
            })
            .collect();
        let scale = 1.0 / (x.len() as f32).sqrt();
        let (mut a, mut b) = (x.clone(), x);
        generic(&mut a, scale);
        // SAFETY: NEON exists on every ARMv8 CPU (emulated in the tests elsewhere); the length is a power of two.
        unsafe { fwht(&mut b, scale, planted) };
        if a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits()) {
            return false;
        }
    }
    true
}
