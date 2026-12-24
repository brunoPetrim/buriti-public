//! NVFP4 (ggml type 40, `nvfp4.rs`) tests: the type table, the UE4M3 scale decoding of all 256 bytes, hand-worked blocks (all 16 E2M1 codes, the
//! nibble order, the position of every byte, scale extremes, a zero scale), the float reference, the kernels of 1, 4 and 8 activations (strict
//! equality, exactness on exact data), the reading of a tensor from a GGUF, and the outer scale of the expert tensors (`OuterScale`).
//! The expected values come from the definition written out in `spec_*` below (E2M1 sign / exponent / mantissa, the UE4M3 formula of
//! `ggml_ue4m3_to_fp32`), NOT from the tables of the engine. WRITTEN, TESTED ONLY ON SYNTHETIC DATA: no real NVFP4 tensor was read.
//! Plants (`tools/plants.js`, family A47_NVFP4): `BURITI_PLANT_A47_NVFP4=<1..20>` must make a test of this file (or of the Inkling 2 tests with
//! "nvfp4" in their name) fail; the list of the ids is in `nvfp4.rs`.

use super::{load_tensor, matmat_mm};
use crate::native::gguf::{self, Dtype};
use crate::native::kernels::{dot_row_q, dot_row_q_impl, dot_row_q_x4, dot_row_q_x8, nvfp4_dot_generic, Act};
use crate::native::nvfp4::{dequant_block, ue4m3_half, OuterScale};
use crate::native::quant::{dequant_row, dot_row};

const BLK: usize = 36;

/// The E2M1 value of a 4-bit code from the format definition (sign, 2 exponent bits, 1 mantissa bit).
fn spec_value(code: u8) -> f64 {
    let (s, e, m) = ((code >> 3) & 1, (code >> 1) & 3, code & 1);
    let mag = if e == 0 { m as f64 * 0.5 } else { (1.0 + m as f64 * 0.5) * 2f64.powi(e as i32 - 1) };
    if s == 1 {
        -mag
    } else {
        mag
    }
}

/// The UE4M3 value of a scale byte (NOT halved: a weight is the E2M1 value times this; the engine keeps the doubled E2M1 table and halves the
/// scale, `ggml_ue4m3_to_fp32`), in f64: 0 for 0x00 and 0x7F, the sign bit ignored.
fn spec_scale(x: u8) -> f64 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (exp, man) = (((x >> 3) & 0xF) as i32, (x & 7) as f64);
    if exp == 0 {
        man * 2f64.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f64.powi(exp - 7)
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

/// Weight `e` (0..64) of a block as the format defines it: sub-block `e / 16`, position `p = e % 16`; `p < 8` is the low nibble of
/// `qs[8 * s + p]`, `p >= 8` the high nibble of `qs[8 * s + p - 8]`.
fn spec_weight(blk: &[u8], e: usize) -> f64 {
    let (s, p) = (e / 16, e % 16);
    let byte = blk[4 + 8 * s + p % 8];
    let code = if p < 8 { byte & 0xF } else { byte >> 4 };
    spec_value(code) * spec_scale(blk[s])
}

/// f64 reference of a row times a float vector over `spec_weight`.
fn spec_dot(row: &[u8], x: &[f32]) -> f64 {
    let mut acc = 0f64;
    for (b, blk) in row.chunks_exact(BLK).enumerate() {
        for e in 0..64 {
            acc += spec_weight(blk, e) * x[b * 64 + e] as f64;
        }
    }
    acc
}

/// A row of `nb` random blocks: ordinary scales (exponent field 4..=12, any mantissa, sometimes the sign bit), random nibbles.
fn random_row(rng: &mut Rng, nb: usize) -> Vec<u8> {
    let mut row: Vec<u8> = (0..nb * BLK).map(|_| (rng.next() & 0xFF) as u8).collect();
    for b in 0..nb {
        for s in 0..4 {
            let exp = 4 + (rng.next() % 9) as u8;
            row[b * BLK + s] = (exp << 3) | (rng.next() % 8) as u8 | if rng.next() % 5 == 0 { 0x80 } else { 0 };
        }
    }
    row
}

#[test]
fn nvfp4_the_type_is_ggml_40_with_36_byte_blocks_of_64() {
    assert_eq!(Dtype::NVFP4.ggml_id(), 40);
    assert_eq!(Dtype::NVFP4.block(), (64, 36));
    assert_eq!(Dtype::NAMES[Dtype::NVFP4 as usize], "NVFP4");
    assert_eq!(Dtype::from_ggml(40), Some(Dtype::NVFP4));
    assert!(!Dtype::NVFP4.is_ik(), "NVFP4 must not go through the Q2_K/IQ code");
    // the neighbours keep their ids (the enum order moved: the ids must not)
    assert_eq!((Dtype::MXFP4.ggml_id(), Dtype::Q1_0.ggml_id(), Dtype::Q2K.ggml_id(), Dtype::IQ1M.ggml_id()), (39, 41, 10, 29));
    assert_eq!(Dtype::COUNT, Dtype::NAMES.len());
    assert_eq!(crate::quantize::kernels::ggml_id(Dtype::NVFP4), 40);
    assert!(!crate::quantize::kernels::can_produce(Dtype::NVFP4), "the engine reads this format, it does not write it");
    // the GGUF builder accepts whole blocks and refuses a row that does not tile
    let mut b = gguf::GgufBuilder::with_capacity(0);
    b.add_tensor("w", &[128, 3], Dtype::NVFP4, &vec![0x11u8; 6 * BLK]).unwrap();
    assert!(b.add_tensor("bad", &[96, 1], Dtype::NVFP4, &vec![0u8; 2 * BLK]).is_err(), "96 is not whole blocks of 64");
    assert!(b.add_tensor("short", &[64, 1], Dtype::NVFP4, &[0u8; 35]).is_err(), "35 bytes is not a block");
}

#[test]
fn nvfp4_the_ue4m3_scale_of_all_256_bytes() {
    for x in 0..=255u8 {
        assert_eq!(ue4m3_half(x) as f64, spec_scale(x) / 2.0, "byte {x:#04x}");
    }
    // hand-worked: exp 7 man 0 is 1.0, halved 0.5; exp 8 man 0 is 2.0, halved 1.0; the largest E4M3 (0x7E = 448) halved is 224
    assert_eq!(ue4m3_half(0x38), 0.5);
    assert_eq!(ue4m3_half(0x40), 1.0);
    assert_eq!(ue4m3_half(0x44), 1.5); // (1 + 4/8) * 2^1 / 2
    assert_eq!(ue4m3_half(0x7E), 224.0);
    // subnormals: man * 2^-9 / 2
    assert_eq!(ue4m3_half(0x01), 2f32.powi(-10));
    assert_eq!(ue4m3_half(0x07), 7.0 * 2f32.powi(-10));
    // zero and the NaN pattern are zero; the sign bit is ignored (0x80 + x reads as x, except 0x80 itself which is 0 and 0xFF which is 240)
    assert_eq!(ue4m3_half(0x00), 0.0);
    assert_eq!(ue4m3_half(0x7F), 0.0);
    assert_eq!(ue4m3_half(0x80), 0.0);
    assert_eq!(ue4m3_half(0x81), ue4m3_half(0x01));
    assert_eq!(ue4m3_half(0xB8), 0.5);
    assert_eq!(ue4m3_half(0xFF), 240.0);
    assert!((0..=255u8).all(|x| ue4m3_half(x) >= 0.0 && ue4m3_half(x).is_finite()));
}

#[test]
fn nvfp4_all_16_code_points_with_the_low_nibble_first_in_each_sub_block() {
    let mags = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    // the spec itself: the eight magnitudes, spelled out
    assert_eq!((0..8).map(|c| spec_value(c) as f32).collect::<Vec<_>>(), mags);
    // scales 1.0, 2.0, 0.5, 2^-9 (bytes 0x38, 0x40, 0x30, 0x01); every sub-block holds codes j (low nibble) and 8 + j (high nibble) in byte j
    let mut blk = vec![0u8; BLK];
    blk[..4].copy_from_slice(&[0x38, 0x40, 0x30, 0x01]);
    for s in 0..4 {
        for j in 0..8 {
            blk[4 + 8 * s + j] = j as u8 | ((8 + j as u8) << 4);
        }
    }
    let sc = [1.0f32, 2.0, 0.5, 2f32.powi(-9)];
    let mut out = [0f32; 64];
    dequant_block(&blk, &mut out);
    for s in 0..4 {
        for j in 0..8 {
            assert_eq!(out[16 * s + j], mags[j] * sc[s], "low nibble, sub-block {s} byte {j}");
            assert_eq!(out[16 * s + 8 + j], -mags[j] * sc[s], "high nibble, sub-block {s} byte {j}");
        }
    }
    // the same with the nibbles the other way round: the low nibble now holds the negatives
    for s in 0..4 {
        for j in 0..8 {
            blk[4 + 8 * s + j] = (8 + j as u8) | ((j as u8) << 4);
        }
    }
    dequant_block(&blk, &mut out);
    for s in 0..4 {
        for j in 0..8 {
            assert_eq!(out[16 * s + j], -mags[j] * sc[s]);
            assert_eq!(out[16 * s + 8 + j], mags[j] * sc[s]);
        }
    }
    // and the engine agrees with the spec on random blocks too
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    for _ in 0..50 {
        let row = random_row(&mut rng, 1);
        dequant_block(&row, &mut out);
        for e in 0..64 {
            assert_eq!(out[e] as f64, spec_weight(&row, e), "element {e}");
        }
    }
}

#[test]
fn nvfp4_one_nonzero_byte_lands_on_the_right_two_weights() {
    // the byte 4 + 13 is sub-block 1, j = 5: low nibble -> element 16 + 5, high nibble -> element 16 + 8 + 5
    let mut blk = vec![0u8; BLK];
    blk[..4].copy_from_slice(&[0x40, 0x40, 0x40, 0x40]); // scale 2.0 everywhere
    blk[4 + 13] = 0x77; // code 7 = 6.0 in both nibbles: 12.0 with the scale
    let mut out = [0f32; 64];
    dequant_block(&blk, &mut out);
    for e in 0..64 {
        let want = if e == 21 || e == 29 { 12.0 } else { 0.0 };
        assert_eq!(out[e], want, "element {e}");
    }
    // a zero scale kills its sub-block only
    blk[4..].fill(0x77);
    blk[1] = 0x00;
    dequant_block(&blk, &mut out);
    for e in 0..64 {
        assert_eq!(out[e], if (16..32).contains(&e) { 0.0 } else { 12.0 }, "element {e}");
    }
}

#[test]
fn nvfp4_every_byte_of_a_block_is_read() {
    // scales 0.5 on every sub-block, every nibble code 1 (0.5): flip each scale byte's exponent and each nibble
    let mut base = vec![0x11u8; BLK];
    base[..4].fill(0x38);
    let mut out0 = [0f32; 64];
    dequant_block(&base, &mut out0);
    let x: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 0.25).collect();
    let act = Act::new(Dtype::NVFP4, &x).unwrap();
    let dot0 = dot_row_q(Dtype::NVFP4, &base, &act);
    for i in 0..BLK {
        let masks: Vec<u8> = if i < 4 { vec![0x08] } else { vec![0x01, 0x10] };
        for mask in masks {
            let mut b = base.clone();
            b[i] ^= mask;
            let mut out = [0f32; 64];
            dequant_block(&b, &mut out);
            assert!(out != out0, "flipping {mask:#04x} of byte {i} changed no weight");
            assert!(dot_row_q(Dtype::NVFP4, &b, &act) != dot0, "flipping {mask:#04x} of byte {i} did not change the dot product");
            // and it changed only the weights it should: the 16 of its sub-block (scale byte) or exactly one weight (a nibble)
            let changed = (0..64).filter(|&e| out[e] != out0[e]).count();
            assert_eq!(changed, if i < 4 { 16 } else { 1 }, "byte {i} mask {mask:#04x}");
        }
    }
}

/// Integer activations with |max| = 127 in every block of 32 give an `Act` with scale exactly 1 and the values unchanged, and the scales used here keep
/// every partial sum exact (see the bounds in the comment of `exact_row`): the kernels must then EQUAL the f64 reference bit for bit.
fn exact_row(rng: &mut Rng, nb: usize) -> Vec<u8> {
    // exponent fields 7..=9 (scales 0.25 .. 3.75), so a sub-block sum is at most 16 * 12 * 127 and every product has at most 4 mantissa bits:
    // with at most 6 blocks every partial sum is a multiple of 2^-4 below 2^18, i.e. 22 bits
    let mut row = random_row(rng, nb);
    for b in 0..nb {
        for s in 0..4 {
            row[b * BLK + s] = ((7 + (rng.next() % 3) as u8) << 3) | (rng.next() % 8) as u8;
        }
    }
    row
}

fn exact_x(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|i| if i % 32 == 0 { 127.0 } else { (rng.next() % 15) as f32 - 7.0 }).collect()
}

#[test]
fn nvfp4_kernels_equal_the_reference_exactly_on_exact_data() {
    let mut rng = Rng(0xA5A5_1234_9876_4321);
    for nb in [1usize, 2, 3, 4, 5, 6] {
        for trial in 0..8 {
            let row = exact_row(&mut rng, nb);
            let x = exact_x(&mut rng, nb * 64);
            let act = Act::new(Dtype::NVFP4, &x).unwrap();
            let want = spec_dot(&row, &x) as f32;
            // the float reference of the engine (dequantize, then a float dot) agrees
            assert_eq!(dot_row(Dtype::NVFP4, &row, &x), want, "float reference, nb {nb} trial {trial}");
            let acts: Vec<&Act> = vec![&act; 8];
            let k1 = dot_row_q(Dtype::NVFP4, &row, &act);
            let k4 = dot_row_q_x4(Dtype::NVFP4, &row, [acts[0], acts[1], acts[2], acts[3]]);
            let k8 = dot_row_q_x8(Dtype::NVFP4, &row, std::array::from_fn(|i| acts[i]));
            let kg = dot_row_q_impl(Dtype::NVFP4, &row, &act);
            assert_eq!(k1, want, "dispatch x1, nb {nb} trial {trial}");
            assert_eq!(kg, want, "generic, nb {nb} trial {trial}");
            assert!(k4.iter().all(|v| *v == want), "x4 {k4:?} vs {want}");
            assert!(k8.iter().all(|v| *v == want), "x8 {k8:?} vs {want}");
        }
    }
}

/// A block worked out by hand, end to end through the kernel. Scale bytes 0x38, 0x40, 0x30, 0x44 are the values 1.0, 2.0, 0.5, 3.0; every
/// sub-block holds the codes 0..8 in the low nibbles and 8..16 in the high nibbles, so its weights are `scale * [0, .5, 1, 1.5, 2, 3, 4, 6,
/// -0, -.5, -1, -1.5, -2, -3, -4, -6]`, which sum to zero. The activation is one value on a whole sub-block (1 on sub-blocks 0 and 2, 2 on 1 and
/// 3) except for a 127 at the start of each block of 32 (it sets the activation scale to exactly 1 and meets a weight of 0), so the dot product
/// is 0; then single elements are changed and the change in the result is worked out by hand.
#[test]
fn nvfp4_a_hand_worked_dot_product() {
    let mut blk = vec![0u8; BLK];
    blk[..4].copy_from_slice(&[0x38, 0x40, 0x30, 0x44]);
    for s in 0..4 {
        for j in 0..8 {
            blk[4 + 8 * s + j] = j as u8 | ((8 + j as u8) << 4); // codes j and 8 + j
        }
    }
    let mut x = vec![0f32; 64];
    for (i, v) in x.iter_mut().enumerate() {
        *v = if i % 32 == 0 {
            127.0
        } else if (i / 16) % 2 == 0 {
            1.0
        } else {
            2.0
        };
    }
    let act = Act::new(Dtype::NVFP4, &x).unwrap();
    assert_eq!(spec_dot(&blk, &x), 0.0, "the hand arithmetic: every sub-block cancels");
    assert_eq!(dot_row_q(Dtype::NVFP4, &blk, &act), 0.0);
    // x[1] = 4 instead of 1 at the weight 0.5 * 1.0 of sub-block 0 (position 1, code 1): +0.5 * 3 = 1.5
    x[1] = 4.0;
    assert_eq!(dot_row_q(Dtype::NVFP4, &blk, &Act::new(Dtype::NVFP4, &x).unwrap()), 1.5);
    // x[19] = 6 instead of 2 at sub-block 1 position 3 (code 3 = 1.5, scale 2.0, weight 3.0): +3 * 4 = 12 more
    x[19] = 6.0;
    assert_eq!(dot_row_q(Dtype::NVFP4, &blk, &Act::new(Dtype::NVFP4, &x).unwrap()), 13.5);
    // x[41] = -3 instead of 1 at sub-block 2 position 9 of the SECOND activation block (code 9 = -0.5, scale 0.5, weight -0.25): -0.25 * -4 = +1
    x[41] = -3.0;
    assert_eq!(dot_row_q(Dtype::NVFP4, &blk, &Act::new(Dtype::NVFP4, &x).unwrap()), 14.5);
    // x[60] = 5 instead of 2 at sub-block 3 position 12 (code 12 = -2, scale 3.0, weight -6): -6 * 3 = -18
    x[60] = 5.0;
    let act = Act::new(Dtype::NVFP4, &x).unwrap();
    assert_eq!(dot_row_q(Dtype::NVFP4, &blk, &act), -3.5);
    assert_eq!(spec_dot(&blk, &x), -3.5);
    // all four kernels agree on the hand number
    assert_eq!(dot_row_q_x4(Dtype::NVFP4, &blk, [&act, &act, &act, &act]), [-3.5; 4]);
    assert_eq!(dot_row_q_x8(Dtype::NVFP4, &blk, std::array::from_fn(|_| &act)), [-3.5; 8]);
    assert_eq!(dot_row_q_impl(Dtype::NVFP4, &blk, &act), -3.5);
}

/// Random activations and scales: close to the float reference (the noise of the activation quantization only), the x4 and x8 kernels
/// bit-identical to the single one for every activation, and the kernel compiled without AVX2 identical to the dispatched one.
#[test]
fn nvfp4_kernels_1_4_8_are_strictly_equal_and_close_to_the_reference() {
    let mut rng = Rng(0x1357_9BDF_2468_ACE0);
    for nb in [1usize, 2, 3, 5, 6, 7, 9, 13, 14] {
        for trial in 0..8 {
            let row = random_row(&mut rng, nb);
            let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..nb * 64).map(|_| rng.f() * 3.0).collect()).collect();
            let acts: Vec<Act> = xs.iter().map(|x| Act::new(Dtype::NVFP4, x).unwrap()).collect();
            let r8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
            let r4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
            let k4 = dot_row_q_x4(Dtype::NVFP4, &row, r4);
            let k8 = dot_row_q_x8(Dtype::NVFP4, &row, r8);
            let g8 = nvfp4_dot_generic::<8>(&row, r8);
            let mut w = vec![0f32; nb * 64];
            dequant_row(Dtype::NVFP4, &row, &mut w);
            for k in 0..8 {
                let single = dot_row_q(Dtype::NVFP4, &row, &acts[k]);
                assert_eq!(k8[k].to_bits(), single.to_bits(), "x8 act {k} nb {nb} trial {trial}");
                assert_eq!(g8[k].to_bits(), single.to_bits(), "no-SIMD x8 act {k} nb {nb} trial {trial}");
                assert_eq!(dot_row_q_impl(Dtype::NVFP4, &row, &acts[k]).to_bits(), single.to_bits(), "generic act {k} nb {nb} trial {trial}");
                if k < 4 {
                    assert_eq!(k4[k].to_bits(), single.to_bits(), "x4 act {k} nb {nb} trial {trial}");
                }
                let reference = dot_row(Dtype::NVFP4, &row, &xs[k]);
                let scale: f32 = w.iter().zip(&xs[k]).map(|(a, b)| (a * b).abs()).sum();
                assert!((single - reference).abs() <= 0.02 * scale + 1e-6, "act {k}: kernel {single}, reference {reference}, scale {scale}");
                // the f64 definition agrees with the float reference of the engine to rounding
                assert!((reference as f64 - spec_dot(&row, &xs[k])).abs() <= 1e-4 * scale as f64 + 1e-6);
            }
        }
    }
}

#[test]
fn nvfp4_a_zero_scale_and_extreme_scales_stay_finite_and_exact() {
    // all positive, so no cancellation and a relative tolerance means something
    let x: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 0.05).collect();
    let act = Act::new(Dtype::NVFP4, &x).unwrap();
    // all scales zero on the largest codes: exactly 0 in every kernel
    let mut row = vec![0x77u8; BLK];
    row[..4].fill(0x00);
    assert_eq!(dot_row_q(Dtype::NVFP4, &row, &act), 0.0);
    // the NaN pattern 0x7F is read as zero too
    row[..4].fill(0x7F);
    assert_eq!(dot_row_q(Dtype::NVFP4, &row, &act), 0.0);
    // the largest scale (0x7E = 224 halved) on the largest code: finite, the same in every kernel, equal to the f64 definition
    row[..4].fill(0x7E);
    let v = dot_row_q(Dtype::NVFP4, &row, &act);
    assert!(v.is_finite());
    let a4 = dot_row_q_x4(Dtype::NVFP4, &row, [&act, &act, &act, &act]);
    assert!(a4.iter().all(|r| r.to_bits() == v.to_bits()));
    let want = spec_dot(&row, &x);
    assert!((v as f64 - want).abs() <= 0.02 * want.abs() + 1e-6, "kernel {v}, definition {want}");
    // the tiniest scale (subnormal UE4M3 0x01) on the largest code: tiny, finite, close to the definition
    row[..4].fill(0x01);
    let t = dot_row_q(Dtype::NVFP4, &row, &act);
    let want = spec_dot(&row, &x);
    assert!(t.is_finite() && (t as f64 - want).abs() <= 0.02 * want.abs() + 1e-9, "tiny scale: kernel {t}, definition {want}");
    // one zero sub-block among live ones drops exactly its 16 products
    row[..4].copy_from_slice(&[0x40, 0x00, 0x40, 0x40]);
    let part = dot_row_q(Dtype::NVFP4, &row, &act);
    let full = {
        let mut r2 = row.clone();
        r2[1] = 0x40;
        dot_row_q(Dtype::NVFP4, &r2, &act)
    };
    assert!(part != full, "a zero scale in sub-block 1 must change the result");
}

// ---- a tensor read from a GGUF and multiplied through the same path as the model (`matmat_mm`) ----

#[test]
fn nvfp4_a_gguf_tensor_goes_through_matmat_like_the_row_kernels() {
    let (cols, rows) = (192usize, 7usize);
    let mut rng = Rng(0xFEED_FACE_1234_5678);
    let data = random_row(&mut rng, rows * cols / 64);
    let mut b = gguf::GgufBuilder::with_capacity(0);
    b.add_tensor("w", &[cols, rows], Dtype::NVFP4, &data).unwrap();
    let g = b.finish();
    let t = load_tensor(&g, "w").unwrap();
    assert_eq!((t.rows, t.cols, t.row_bytes), (rows, cols, cols / 64 * BLK));
    assert_eq!(t.dtype, Dtype::NVFP4);
    // a file whose columns do not tile into 64 is refused by the loader, not read past the end
    let mut b2 = gguf::GgufBuilder::with_capacity(0);
    assert!(b2.add_tensor("w", &[96, 2], Dtype::NVFP4, &vec![0u8; 2 * BLK * 2]).is_err());
    let rb = t.row_bytes;
    for n in [1usize, 3, 4, 8, 9, 11] {
        let xs: Vec<f32> = (0..n * cols).map(|_| rng.f() * 2.0).collect();
        let mut out = vec![0f32; n * rows];
        matmat_mm(&g.mmap[..], &t, &xs, n, rows, &mut out);
        for i in 0..n {
            let act = Act::new(Dtype::NVFP4, &xs[i * cols..(i + 1) * cols]).unwrap();
            for r in 0..rows {
                let row = &data[r * rb..(r + 1) * rb];
                let single = dot_row_q(Dtype::NVFP4, row, &act);
                assert_eq!(out[i * rows + r].to_bits(), single.to_bits(), "n {n} token {i} row {r}");
                let reference = spec_dot(row, &xs[i * cols..(i + 1) * cols]);
                let mag: f64 = (0..cols).map(|c| (spec_weight(&row[c / 64 * BLK..(c / 64 + 1) * BLK], c % 64) * xs[i * cols + c] as f64).abs()).sum();
                assert!((out[i * rows + r] as f64 - reference).abs() <= 0.02 * mag + 1e-6, "n {n} token {i} row {r}: {} vs {reference}", out[i * rows + r]);
            }
        }
    }
}

// ---- the outer scale ----

#[test]
fn nvfp4_the_outer_scale_shapes_and_what_they_do() {
    // classification, as the CPU kernel of llama.cpp reads the three shapes
    assert_eq!(OuterScale::from_values(vec![0.5], 6, 4), Ok(OuterScale::Tensor(0.5)));
    assert_eq!(OuterScale::from_values(vec![1.0, 2.0, 3.0, 4.0], 6, 4), Ok(OuterScale::Expert(vec![1.0, 2.0, 3.0, 4.0])));
    let ch: Vec<f32> = (0..24).map(|i| i as f32).collect();
    assert_eq!(OuterScale::from_values(ch.clone(), 6, 4), Ok(OuterScale::Channel { rows: 6, v: ch }));
    assert!(OuterScale::from_values(vec![1.0, 2.0, 3.0], 6, 4).is_err(), "3 values fit nothing");
    assert!(OuterScale::from_values(vec![f32::NAN], 6, 4).is_err());
    assert!(OuterScale::from_values(vec![1.0, f32::INFINITY, 1.0, 1.0], 6, 4).is_err());
    // one value for one expert is a single value
    assert_eq!(OuterScale::from_values(vec![2.0], 6, 1), Ok(OuterScale::Tensor(2.0)));

    // 2 tokens x 3 rows of ones
    let ones = || vec![1.0f32; 6];
    let mut o = ones();
    OuterScale::One.apply(2, 0, &mut o, 2, 3);
    assert_eq!(o, ones());
    let mut o = ones();
    OuterScale::Tensor(0.5).apply(2, 0, &mut o, 2, 3);
    assert_eq!(o, vec![0.5; 6]);
    // per expert: expert 2 of [1, 2, 3, 4] multiplies every output by 3
    let mut o = ones();
    OuterScale::Expert(vec![1.0, 2.0, 3.0, 4.0]).apply(2, 0, &mut o, 2, 3);
    assert_eq!(o, vec![3.0; 6]);
    // per channel [rows = 6, experts = 4]: expert 1 starts at 6; a slice of 3 rows that starts at row 3 reads the entries 6 + 3 .. 6 + 6
    let v: Vec<f32> = (0..24).map(|i| 1.0 + i as f32).collect();
    let sc = OuterScale::Channel { rows: 6, v };
    let mut o = ones();
    sc.apply(1, 3, &mut o, 2, 3);
    assert_eq!(o, vec![10.0, 11.0, 12.0, 10.0, 11.0, 12.0]);
    let mut o = ones();
    sc.apply(1, 0, &mut o, 2, 3);
    assert_eq!(o, vec![7.0, 8.0, 9.0, 7.0, 8.0, 9.0]);
    // it multiplies, it does not divide
    let mut o = vec![4.0f32; 3];
    OuterScale::Expert(vec![0.25, 8.0]).apply(1, 0, &mut o, 1, 3);
    assert_eq!(o, vec![32.0; 3]);
}
