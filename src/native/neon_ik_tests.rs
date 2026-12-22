//! Tests of the NEON kernels of the IQ formats (`neon_ik.rs`). Off ARM the instructions are emulated (`neon_emu.rs`); on ARM the same
//! tests run the real ones. Every kernel must equal the scalar path of `quant_ik.rs` bit for bit, for 1, 4 and 8 activations, in both
//! integer modes; the hand-computed blocks prove the decoding rules independently of the scalar code.

use super::*;

#[cfg(target_arch = "aarch64")]
unsafe fn arr8(v: int8x16_t) -> [i8; 16] {
    let mut o = [0i8; 16];
    vst1q_s8(o.as_mut_ptr(), v);
    o
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn arr8(v: [i8; 16]) -> [i8; 16] {
    v
}
#[cfg(target_arch = "aarch64")]
unsafe fn lu8(x: [u8; 16]) -> uint8x16_t {
    vld1q_u8(x.as_ptr())
}
#[cfg(not(target_arch = "aarch64"))]
unsafe fn lu8(x: [u8; 16]) -> [u8; 16] {
    x
}

fn with_plant<R>(n: u8, f: impl FnOnce() -> R) -> R {
    IQ_PLANT.with(|c| c.set(n));
    let r = f();
    IQ_PLANT.with(|c| c.set(0));
    r
}

/// The integer modes to test: legacy always; dotprod where the CPU has it (off ARM it is emulated).
fn modes() -> Vec<Mode> {
    #[cfg(target_arch = "aarch64")]
    let dp = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let dp = true;
    if dp {
        vec![Mode::Legacy, Mode::Dotprod]
    } else {
        vec![Mode::Legacy]
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

fn acts_for(dt: Dtype, nblocks: usize, seed: u64) -> Vec<Act> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    (0..8).map(|_| Act::new(dt, &(0..nblocks * 256).map(|_| rng.f()).collect::<Vec<f32>>()).expect("quantized format")).collect()
}

/// Does any kernel (1, 4, 8 activations) of the format differ in bits from the scalar path on this row?
fn differs(mode: Mode, dt: Dtype, row: &[u8], acts: &[Act]) -> bool {
    let r8: [&Act; 8] = std::array::from_fn(|k| &acts[k]);
    let r4: [&Act; 4] = std::array::from_fn(|k| &acts[k]);
    // SAFETY: NEON is part of ARMv8; sdot only where `modes()` allowed it; off ARM the instructions are emulated.
    let (g8, g4) = unsafe { (dot_n_mode::<8>(mode, dt, row, r8), dot_n_mode::<4>(mode, dt, row, r4)) };
    for k in 0..8 {
        let want = oracle(dt, row, &acts[k]);
        let g1 = unsafe { dot_n_mode::<1>(mode, dt, row, [r8[k]]) }[0];
        if g1.to_bits() != want.to_bits() || g8[k].to_bits() != want.to_bits() || (k < 4 && g4[k].to_bits() != want.to_bits()) {
            return true;
        }
    }
    false
}

#[test]
fn block_sizes_match_the_formats() {
    for dt in IQ_FORMATS {
        let (be, bb) = dt.block();
        assert_eq!(be, 256, "{dt:?}");
        assert_eq!(bb, block_bytes(dt as u8), "{dt:?}");
        assert!(is_iq_format(dt));
    }
    assert!(!is_iq_format(Dtype::IQ4NL) && !is_iq_format(Dtype::Q2K) && !is_iq_format(Dtype::Q4K));
}

/// The five intrinsics added to the emulator, on hand-computed values (wrapping behaviour included).
#[cfg(not(target_arch = "aarch64"))]
#[test]
fn new_emulated_intrinsics_by_hand() {
    let mut a = [0u8; 16];
    let mut b = [0u8; 16];
    a[..4].copy_from_slice(&[0xFF, 0x0F, 0xAA, 0x00]);
    b[..4].copy_from_slice(&[0x0F, 0x0F, 0x55, 0xFF]);
    let x = veorq_u8(a, b);
    assert_eq!(&x[..4], &[0xF0, 0x00, 0xFF, 0xFF]);
    assert_eq!(&x[4..], &[0u8; 12]);

    let mut s = [0i8; 16];
    s[..4].copy_from_slice(&[-1, -128, 127, 0]);
    let u = vreinterpretq_u8_s8(s);
    assert_eq!(&u[..4], &[255, 128, 127, 0]);

    let mut v = [0i8; 16];
    v[..8].copy_from_slice(&[1, -1, 16, -16, 15, -128, 127, 0]);
    // 1<<3 = 8; -1<<3 = -8; 16<<3 = 128 -> -128; -16<<3 = 0xF0<<3 = 0x780 -> 0x80 -> -128; 15<<3 = 120; 0x80<<3 -> 0; 127<<3 = 0x3F8 -> 0xF8 = -8
    assert_eq!(&vshlq_n_s8::<3>(v)[..8], &[8, -8, -128, -128, 120, 0, -8, 0]);

    let mut p = [0i8; 16];
    let mut q = [0i8; 16];
    p[..4].copy_from_slice(&[127, -128, 100, -100]);
    q[..4].copy_from_slice(&[1, -1, 100, -100]);
    // 128 -> -128; -129 -> 127; 200 -> -56; -200 -> 56
    assert_eq!(&vaddq_s8(p, q)[..4], &[-128, 127, -56, 56]);

    assert_eq!(vdup_n_s8(-3), [-3i8; 8]);
}

/// The sign step on hand-computed values: bit j of the first byte negates lane j, bit j of the second lane 8 + j.
#[test]
fn signs_by_hand() {
    let g: [u8; 16] = std::array::from_fn(|i| i as u8 + 1);
    // SAFETY: NEON is part of ARMv8; off ARM the instructions are emulated.
    unsafe {
        let got = arr8(signed(lu8(g), 0b0000_0101, 0b1000_0010));
        assert_eq!(got, [-1, 2, -3, 4, 5, 6, 7, 8, 9, -10, 11, 12, 13, 14, 15, -16]);
        // no sign bits: unchanged; all bits: every lane negated
        let plain: [i8; 16] = std::array::from_fn(|i| i as i8 + 1);
        let negated: [i8; 16] = std::array::from_fn(|i| -(i as i8 + 1));
        assert_eq!(arr8(signed(lu8(g), 0, 0)), plain);
        assert_eq!(arr8(signed(lu8(g), 0xFF, 0xFF)), negated);
        // a swap of the two bytes (planted defect 1) gives another vector
        let swapped = with_plant(1, || arr8(signed(lu8(g), 0b0000_0101, 0b1000_0010)));
        assert_ne!(swapped, [-1, 2, -3, 4, 5, 6, 7, 8, 9, -10, 11, 12, 13, 14, 15, -16]);
    }
}

fn hand_act() -> Act {
    Act { q: vec![1i8; 256], d: vec![1.0], bsums: vec![16i16; 16], bp: vec![0i32; 4] }
}

/// One block per format built by hand (scale 1.0, every activation 1): the expected float is computed from the format's rules, not from the
/// scalar code. Variants flip one rule at a time (a sign, a delta, a scale), so that each rule of the decode is read by an expected number.
#[test]
fn blocks_by_hand() {
    const ONE: [u8; 2] = [0x00, 0x3C]; // f16 1.0
    struct Case {
        dt: Dtype,
        set: fn(&mut Vec<u8>),
        want: f32,
        what: &'static str,
    }
    fn base(dt: Dtype) -> Vec<u8> {
        let mut b = vec![0u8; dt.block().1];
        if dt == Dtype::IQ1M {
            // f16 1.0 = 0x3C00: nibbles 0, 0, 0xC, 0x3 in the top nibbles of the four scale words; the scales themselves stay 0 (-> 1)
            b[52..56].copy_from_slice(&[0x00, 0xC0, 0x00, 0x30]);
        } else {
            b[..2].copy_from_slice(&ONE);
        }
        b
    }
    let cases: Vec<Case> = vec![
        // IQ4_XS: ls = 1 | (2 << 4) = 33 -> scale 1; every nibble 8 -> table value 1; sum 256
        Case { dt: Dtype::IQ4XS, set: |b| { b[2] = 0xAA; b[3] = 0xAA; b[4..8].fill(0x11); b[8..].fill(0x88); }, want: 256.0, what: "iq4_xs plain" },
        // the first chunk (32 weights) with scale 2 instead of 1: 256 + 32
        Case { dt: Dtype::IQ4XS, set: |b| { b[2] = 0xAA; b[3] = 0xAA; b[4..8].fill(0x11); b[4] = 0x12; b[8..].fill(0x88); }, want: 288.0, what: "iq4_xs scale of chunk 0" },
        // grid 0 = 4 4 4 4 per entry, scale 1, d * 0.25: 1024 * 0.25
        Case { dt: Dtype::IQ3XXS, set: |_| {}, want: 256.0, what: "iq3_xxs plain" },
        // sign index 1 (byte 129: weights 0 and 7 of the first 8 negative): 1024 - 2 * 4 * 2 = 1008, * 0.25
        Case { dt: Dtype::IQ3XXS, set: |b| b[66] = 1, want: 252.0, what: "iq3_xxs sign" },
        // grid 0 = 1 1 1 1, scale 1
        Case { dt: Dtype::IQ3S, set: |_| {}, want: 256.0, what: "iq3_s plain" },
        Case { dt: Dtype::IQ3S, set: |b| b[74] = 0x81, want: 252.0, what: "iq3_s sign" },
        // grid 0 = eight 8s: 2048 * 0.125
        Case { dt: Dtype::IQ2XXS, set: |_| {}, want: 256.0, what: "iq2_xxs plain" },
        Case { dt: Dtype::IQ2XXS, set: |b| b[6] = 1, want: 252.0, what: "iq2_xxs sign" },
        Case { dt: Dtype::IQ2XS, set: |_| {}, want: 256.0, what: "iq2_xs plain" },
        // v = 512: grid index 0, sign index 1
        Case { dt: Dtype::IQ2XS, set: |b| b[3] = 0x02, want: 252.0, what: "iq2_xs sign" },
        Case { dt: Dtype::IQ2S, set: |_| {}, want: 256.0, what: "iq2_s plain" },
        Case { dt: Dtype::IQ2S, set: |b| b[34] = 0x81, want: 252.0, what: "iq2_s sign" },
        // grid 0 = eight -1: weight 8 * -1 + 1 = -7, scale 1: -1792 * 0.125
        Case { dt: Dtype::IQ1S, set: |_| {}, want: -224.0, what: "iq1_s plain" },
        // delta -1 on chunk 0 (bit 15 of its qh word): 32 weights of -9: -1568 - 288 = -1856, * 0.125
        Case { dt: Dtype::IQ1S, set: |b| b[35] = 0x80, want: -232.0, what: "iq1_s delta" },
        Case { dt: Dtype::IQ1M, set: |_| {}, want: -224.0, what: "iq1_m plain" },
        // delta -1 on the first 8 weights (bit 3 of its qh byte): 8 weights of -9 instead of -7: -1792 - 16, * 0.125
        Case { dt: Dtype::IQ1M, set: |b| b[32] = 0x08, want: -226.0, what: "iq1_m delta" },
    ];
    for c in cases {
        let mut blk = base(c.dt);
        (c.set)(&mut blk);
        let act = hand_act();
        let acts4 = [&act, &act, &act, &act];
        let want = oracle(c.dt, &blk, &act);
        assert_eq!(want, c.want, "{}: the hand-computed number disagrees with the scalar path", c.what);
        for mode in modes() {
            // SAFETY: as above.
            let g1 = unsafe { dot_n_mode::<1>(mode, c.dt, &blk, [&act]) };
            let g4 = unsafe { dot_n_mode::<4>(mode, c.dt, &blk, acts4) };
            assert_eq!(g1[0], c.want, "{} x1 {mode:?}", c.what);
            assert_eq!(g4, [c.want; 4], "{} x4 {mode:?}", c.what);
        }
    }
}

/// Random rows and extreme rows (every weight bit set, activations at +-127): bit-identical to the scalar path, 1, 4 and 8 activations,
/// both modes, several row lengths.
#[test]
fn every_format_equals_the_scalar_path_bit_for_bit() {
    for mode in modes() {
        for dt in IQ_FORMATS {
            for (nblocks, seed) in [(1usize, 3u64), (2, 5), (6, 7), (7, 11), (13, 17)] {
                for extreme in [false, true] {
                    let mut row = iq_row(dt, nblocks, seed);
                    let mut acts = acts_for(dt, nblocks, seed);
                    if extreme {
                        let bb = dt.block().1;
                        for blk in row.chunks_exact_mut(bb) {
                            blk.fill(0xFF);
                            fix_scale(dt, blk);
                        }
                        for (k, a) in acts.iter_mut().enumerate() {
                            for (j, q) in a.q.iter_mut().enumerate() {
                                *q = if (j + k) % 2 == 0 { -127 } else { 127 };
                            }
                            // the scalar and AVX2 paths read the block sums too: rebuild them as `Act::new` does
                            a.bsums = a.q.chunks_exact(16).map(|c| c.iter().map(|&v| v as i16).sum()).collect();
                            a.bp = a.bsums
                                .chunks_exact(4)
                                .map(|c| {
                                    let p = |x: i16, y: i16| (x as i32 + y as i32) as i16 as u16 as u32;
                                    (p(c[0], c[1]) | (p(c[2], c[3]) << 16)) as i32
                                })
                                .collect();
                        }
                    }
                    assert!(!differs(mode, dt, &row, &acts), "{mode:?} {dt:?} extreme={extreme} blocks={nblocks}: a NEON result differs from the scalar path");
                }
            }
        }
    }
}

/// Teeth for the layout: a change of any single byte of a block (several patterns) changes the NEON answer exactly as it changes the scalar
/// one, and most changes alter the answer (the test is not blind). The f16 scale (and the scale nibbles that carry the IQ1_M one) are left
/// alone so the float stays finite.
#[test]
fn every_byte_of_a_block_is_read_correctly() {
    for dt in IQ_FORMATS {
        let (_, bb) = dt.block();
        let row0 = iq_row(dt, 3, 9);
        let acts = acts_for(dt, 3, 9);
        let base: Vec<f32> = acts.iter().map(|a| oracle(dt, &row0, a)).collect();
        let (mut changed, mut total) = (0usize, 0usize);
        for p in 0..bb {
            for flip in [0x01u8, 0x10, 0x80, 0xFF] {
                let in_scale = if dt == Dtype::IQ1M { p >= 48 && p % 2 == 1 && flip & 0xF0 != 0 } else { p < 2 };
                if in_scale {
                    continue;
                }
                let mut row = row0.clone();
                row[bb + p] ^= flip; // the middle block
                for mode in modes() {
                    assert!(!differs(mode, dt, &row, &acts), "{mode:?} {dt:?}: byte {p} ^ {flip:#x}");
                }
                total += 1;
                if base.iter().zip(&acts).any(|(b, a)| b.to_bits() != oracle(dt, &row, a).to_bits()) {
                    changed += 1;
                }
            }
        }
        assert!(changed * 10 >= total * 9, "{dt:?}: only {changed} of {total} single-byte changes alter the result: the test is too blind");
    }
}

/// The self-test passes in both modes and has teeth: one ulp of one format, a NaN, and a self-test of another format's hook.
#[test]
fn the_self_test_has_teeth() {
    for mode in modes() {
        assert!(self_test_mode_with(mode, |_, v| v));
        for dt in IQ_FORMATS {
            assert!(!self_test_mode_with(mode, |d, v| if d == dt { f32::from_bits(v.to_bits() ^ 1) } else { v }), "{mode:?} {dt:?}: one ulp");
            assert!(!self_test_mode_with(mode, |d, v| if d == dt { f32::NAN } else { v }), "{mode:?} {dt:?}: NaN");
        }
    }
}

/// Every planted defect of the kernels (1 to 12) changes the bits of at least one format in at least one mode and width; with none planted
/// nothing differs. (13, the routing one, is checked by the routing test in `kernels.rs`.)
#[test]
fn planted_defects_are_caught() {
    let caught = |p: u8| {
        with_plant(p, || {
            modes().into_iter().any(|mode| {
                IQ_FORMATS.into_iter().any(|dt| {
                    let (row, acts) = (iq_row(dt, 3, 21), acts_for(dt, 3, 21));
                    differs(mode, dt, &row, &acts)
                })
            })
        })
    };
    assert!(!caught(0), "the baseline must be clean");
    for p in 1..=12u8 {
        assert!(caught(p), "planted defect {p} was not caught");
    }
    assert!(self_test_mode_with(Mode::Legacy, |_, v| v), "the planted switch must be off again");
}

/// Off ARM the IQ routes use the mode of the other kernels, and a planted routing defect is visible to `route_planted`.
#[test]
fn the_routing_switch_is_off_by_default() {
    for dt in IQ_FORMATS {
        assert!(!route_planted(dt));
    }
    assert!(with_plant(13, || route_planted(Dtype::IQ2S) && !route_planted(Dtype::IQ3S)));
}
