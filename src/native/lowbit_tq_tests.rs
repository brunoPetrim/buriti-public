//! Tests of the TQ1_0 / TQ2_0 weight formats (`lowbit.rs`; ggml types 34 and 35; format layout from llama.cpp b13683, MIT).
//!
//! The expectations do NOT come from the engine's decoder: the hand-computed blocks are written out in the tests, `spec_block`
//! re-reads the layout in another way (TQ1_0: the trits are the base-3 digits of `floor(byte * 243 / 256)`, not the multiply-and-shift
//! of the decoder; TQ2_0: the code is a division by a power of four, and the element is mapped back to its byte), and the encoders of
//! the round-trip tests follow the quantizers of ggml (`quantize_row_tq1_0_ref`, `quantize_row_tq2_0_ref`).
//! No real file of these formats was read when the tests were written; the comparison with llama.cpp on a real file is a separate run.
//! Plants (test-only defects, `tools/plants.js`): `BURITI_PLANT_A73_TQ` 1..10 (the Rust code) and `BURITI_PLANT_A57_LBAVX` 10..13 (the
//! AVX2 kernel of these two formats).
//!
//! a77: these formats multiply with a 16-BIT activation by default (`Act::new_tq`, the TQ section of `lowbit.rs`). The tests of the 16-bit
//! path are the `a77_tq16_*` ones at the end of the kernel part (plants `BURITI_PLANT_A77_TQ16` 1..7). The `a73_tq_*` kernel tests now
//! build their activations with an explicit width, so they do not depend on `BURITI_TQ_ACT8` / `BURITI_ACT_GGML`: the ones whose data is
//! exact only at 8 bits (|max| = 127 per group) ask for the old 8-bit activation, the others run BOTH widths, so the plants of the old
//! kernels (A73_TQ 8..10, A57_LBAVX 13) are still caught.

use crate::native::gguf::Dtype;
use crate::native::kernels::{dot_row_q, dot_row_q_impl, dot_row_q_x4, dot_row_q_x8, Act};
use crate::native::model::Model;
use crate::native::quant::{dequant_block, dequant_row, dot_row};

const FORMATS: [Dtype; 2] = [Dtype::TQ1_0, Dtype::TQ2_0];

/// Where the f16 scale sits in a block: after `qs[48]` and `qh[4]` (TQ1_0), after `qs[64]` (TQ2_0).
fn d_off(dt: Dtype) -> usize {
    if dt == Dtype::TQ1_0 {
        52
    } else {
        64
    }
}

fn f16le(v: f32) -> [u8; 2] {
    crate::native::f16::f32_to_f16(v).to_le_bytes()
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

/// A row of `nb` random blocks with finite, ordinary scales. `pow2`: the scales are powers of two (the exact-data tests).
fn random_row(dt: Dtype, rng: &mut Rng, nb: usize, pow2: bool) -> Vec<u8> {
    let bb = dt.block().1;
    let mut row: Vec<u8> = (0..nb * bb).map(|_| (rng.next() & 0xFF) as u8).collect();
    for b in 0..nb {
        let d = if pow2 { [0.125f32, 0.25, 0.5, 1.0, 2.0][(rng.next() % 5) as usize] } else { (rng.next() % 2000 + 1) as f32 / 1000.0 };
        row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(d));
    }
    row
}

/// The base-3 digits of a trit byte as -1/0/+1, first trit first: `q = floor(byte * 243 / 256)` written in 5 digits.
fn spec_trits(b: u8) -> [i8; 5] {
    let mut q = (b as u32 * 243) / 256;
    let mut d = [0i8; 5];
    for n in (0..5).rev() {
        d[n] = (q % 3) as i8 - 1;
        q /= 3;
    }
    d
}

/// (byte of the block, digit of that byte) that holds element `e`.
fn home(dt: Dtype, e: usize) -> (usize, usize) {
    if dt == Dtype::TQ2_0 {
        let (h, r) = (e / 128, e % 128);
        (h * 32 + r % 32, r / 32)
    } else if e < 160 {
        (e % 32, e / 32)
    } else if e < 240 {
        (32 + (e - 160) % 16, (e - 160) / 16)
    } else {
        (48 + (e - 240) % 4, (e - 240) / 4)
    }
}

/// The 256 values of a block, read element by element through `home`.
fn spec_block(dt: Dtype, blk: &[u8]) -> Vec<f64> {
    let o = d_off(dt);
    let d = crate::native::quant::f16_to_f32(u16::from_le_bytes([blk[o], blk[o + 1]])) as f64;
    (0..256)
        .map(|e| {
            let (byte, digit) = home(dt, e);
            if dt == Dtype::TQ2_0 {
                ((blk[byte] as u32 / 4u32.pow(digit as u32)) % 4) as f64 * d - d
            } else {
                spec_trits(blk[byte])[digit] as f64 * d
            }
        })
        .collect()
}

fn dequant_one(dt: Dtype, blk: &[u8]) -> Vec<f32> {
    let mut out = vec![0f32; 256];
    dequant_block(dt, blk, &mut out);
    out
}

// ---- encoders following the quantizers of ggml ----

fn amax(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

/// `quantize_row_tq2_0_ref`: per block, `d` = largest magnitude, codes `round(x / d) + 1`, element `m + n * 32` of a half in bits `2 * n` of byte `m`.
fn enc_tq2(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in vals.chunks_exact(256) {
        let d = amax(x);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut blk = vec![0u8; 66];
        for h in 0..2 {
            for m in 0..32 {
                let mut q = 0u8;
                for n in 0..4 {
                    let xi = (x[h * 128 + m + n * 32] * id).round() as i32 + 1;
                    q += ((xi & 3) as u8) << (2 * n);
                }
                blk[h * 32 + m] = q;
            }
        }
        blk[64..66].copy_from_slice(&f16le(d));
        out.extend(blk);
    }
    out
}

/// A group of trits (first one most significant) as the byte ggml stores: the ceiling of `q * 256 / 243`.
fn trit_byte(q: u32) -> u8 {
    ((q * 256 + 242) / 243) as u8
}

/// `quantize_row_tq1_0_ref`: 32 bytes of five trits, 16 bytes of five trits, 4 bytes of four trits (shifted to the top).
fn enc_tq1(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in vals.chunks_exact(256) {
        let d = amax(x);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let xi = |e: usize| ((x[e] * id).round() as i32 + 1) as u32;
        let mut blk = vec![0u8; 54];
        for m in 0..32 {
            blk[m] = trit_byte((0..5).fold(0, |q, n| q * 3 + xi(m + n * 32)));
        }
        for m in 0..16 {
            blk[32 + m] = trit_byte((0..5).fold(0, |q, n| q * 3 + xi(160 + m + n * 16)));
        }
        for j in 0..4 {
            blk[48 + j] = trit_byte((0..4).fold(0, |q, m| q * 3 + xi(240 + j + m * 4)) * 3);
        }
        blk[52..54].copy_from_slice(&f16le(d));
        out.extend(blk);
    }
    out
}

fn encode(dt: Dtype, vals: &[f32]) -> Vec<u8> {
    if dt == Dtype::TQ1_0 {
        enc_tq1(vals)
    } else {
        enc_tq2(vals)
    }
}

// =====================================================================================================================
// the type table and the layout
// =====================================================================================================================

#[test]
fn a73_tq_the_types_are_ggml_34_and_35_with_blocks_of_256() {
    for (dt, id, name, block) in [(Dtype::TQ1_0, 34u32, "TQ1_0", (256usize, 54usize)), (Dtype::TQ2_0, 35, "TQ2_0", (256, 66))] {
        assert_eq!(dt.ggml_id(), id);
        assert_eq!(dt.block(), block);
        assert_eq!(Dtype::NAMES[dt as usize], name);
        assert!(!dt.is_ik(), "{name} is not one of the K or IQ formats");
        assert!(Act::new(dt, &[0.5f32; 256]).is_some(), "{name} is multiplied in integers");
    }
    assert_eq!(Dtype::COUNT, Dtype::NAMES.len());
}

/// TQ2_0 by hand: every code 0 is -d; one byte with the codes 0, 1, 2, 3 from the low bits up feeds the elements 0, 32, 64, 96 of its half.
#[test]
fn a73_tq_a_hand_computed_tq2_0_block() {
    let mut blk = vec![0u8; 66];
    blk[0] = 0b11_10_01_00;
    blk[33] = 0b00_00_00_10;
    blk[64..66].copy_from_slice(&f16le(0.5));
    let mut want = vec![-0.5f32; 256];
    want[32] = 0.0;
    want[64] = 0.5;
    want[96] = 1.0;
    want[129] = 0.5;
    assert_eq!(dequant_one(Dtype::TQ2_0, &blk), want);
}

/// TQ1_0 by hand: a byte 0 is five trits 0 (-d), 255 is five trits 2 (+d), 86 is the trits 1, 0, 0, 0, 0 (the ceiling of 81 * 256 / 243).
#[test]
fn a73_tq_a_hand_computed_tq1_0_block() {
    let mut blk = vec![0u8; 54];
    blk[0] = 255;
    blk[1] = 86;
    blk[32] = 255;
    blk[47] = 86;
    blk[50] = 255;
    blk[51] = 86;
    blk[52..54].copy_from_slice(&f16le(2.0));
    let mut want = vec![-2.0f32; 256];
    for n in 0..5 {
        want[n * 32] = 2.0;
        want[160 + n * 16] = 2.0;
    }
    want[1] = 0.0;
    want[160 + 15] = 0.0;
    for n in 0..4 {
        want[240 + n * 4 + 2] = 2.0;
    }
    want[243] = 0.0;
    assert_eq!(dequant_one(Dtype::TQ1_0, &blk), want);
}

/// Changing ONE byte from "all lowest" to "all highest" changes exactly the elements that live in it, and no other.
#[test]
fn a73_tq_every_byte_feeds_exactly_its_own_elements() {
    for dt in FORMATS {
        let bb = dt.block().1;
        let mut base = vec![0u8; bb];
        base[d_off(dt)..d_off(dt) + 2].copy_from_slice(&f16le(1.0));
        let w0 = dequant_one(dt, &base);
        let mut seen = vec![0usize; 256];
        for pos in 0..d_off(dt) {
            let mut b = base.clone();
            b[pos] = 0xFF;
            let w = dequant_one(dt, &b);
            let changed: Vec<usize> = (0..256).filter(|&e| w[e] != w0[e]).collect();
            let want: Vec<usize> = (0..256).filter(|&e| home(dt, e).0 == pos).collect();
            assert_eq!(changed, want, "{dt:?} byte {pos}");
            let per = if dt == Dtype::TQ2_0 || pos >= 48 { 4 } else { 5 };
            assert_eq!(changed.len(), per, "{dt:?} byte {pos}");
            for e in changed {
                seen[e] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "{dt:?}: every element lives in exactly one byte");
    }
}

#[test]
fn a73_tq_the_scale_bytes_scale_the_whole_block() {
    let mut rng = Rng(7);
    for dt in FORMATS {
        let mut blk = random_row(dt, &mut rng, 1, true);
        blk[d_off(dt)..d_off(dt) + 2].copy_from_slice(&f16le(1.0));
        let one = dequant_one(dt, &blk);
        blk[d_off(dt)..d_off(dt) + 2].copy_from_slice(&f16le(0.25));
        let quarter = dequant_one(dt, &blk);
        assert!(one.iter().any(|v| *v != 0.0));
        assert!(one.iter().zip(&quarter).all(|(a, b)| *b == *a * 0.25), "{dt:?}");
    }
}

#[test]
fn a73_tq_dequantization_equals_the_spec_on_random_blocks() {
    let mut rng = Rng(0x7157_0001);
    for dt in FORMATS {
        let bb = dt.block().1;
        for _ in 0..200 {
            let blk = random_row(dt, &mut rng, 1, false);
            let (got, want) = (dequant_one(dt, &blk), spec_block(dt, &blk));
            for e in 0..256 {
                assert_eq!(got[e], want[e] as f32, "{dt:?} element {e}");
            }
        }
        // every value of a byte at one position of each kind
        for pos in [0usize, 31, 32, 47, 48, 51].into_iter().filter(|p| *p < d_off(dt)) {
            for v in 0..=255u8 {
                let mut blk = vec![0x5Au8; bb];
                blk[d_off(dt)..d_off(dt) + 2].copy_from_slice(&f16le(1.0));
                blk[pos] = v;
                let (got, want) = (dequant_one(dt, &blk), spec_block(dt, &blk));
                assert!(got.iter().zip(&want).all(|(a, b)| *a == *b as f32), "{dt:?} byte {pos} = {v}");
            }
        }
    }
}

/// Ternary values written by the quantizers of ggml come back exactly, element by element.
#[test]
fn a73_tq_the_encoders_round_trip_through_the_decoders() {
    let mut rng = Rng(0x7157_0002);
    for dt in FORMATS {
        for s in [1.0f32, 0.5, 0.0371] {
            let s = crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(s));
            let mut vals: Vec<f32> = (0..3 * 256).map(|_| (rng.next() % 3) as f32 * s - s).collect();
            // every block holds the largest magnitude, so its scale is `s`
            for b in 0..3 {
                vals[b * 256 + 7] = s;
            }
            let row = encode(dt, &vals);
            assert_eq!(row.len(), 3 * dt.block().1);
            let mut back = vec![0f32; vals.len()];
            dequant_row(dt, &row, &mut back);
            assert_eq!(back, vals, "{dt:?} scale {s}");
        }
        // a block of zeros: scale 0, every value 0
        let row = encode(dt, &[0f32; 256]);
        assert!(dequant_one(dt, &row).iter().all(|v| *v == 0.0), "{dt:?}");
    }
}

#[test]
#[should_panic(expected = "shorter than the row")]
fn a73_tq_an_activation_shorter_than_the_row_is_refused() {
    let mut rng = Rng(3);
    let row = random_row(Dtype::TQ2_0, &mut rng, 2, false);
    let act = Act::new(Dtype::TQ2_0, &[0.5f32; 256]).unwrap();
    dot_row_q(Dtype::TQ2_0, &row, &act);
}

/// The OLD activation (a77: now only with `BURITI_TQ_ACT8=1` or `BURITI_ACT_GGML=1`; here by the explicit argument) is still the Q8_0 one,
/// bit for bit. Before a77 this test read `Act::new`, which now gives the 16-bit activation (`a77_tq16_the_activation_has_16_bits_in_blocks_of_32`).
#[test]
fn a73_tq_the_8_bit_activation_is_the_q8_0_one_with_blocks_of_32() {
    let mut rng = Rng(99);
    let x: Vec<f32> = (0..512).map(|_| rng.f() * 2.0).collect();
    let q8 = Act::new(Dtype::Q8_0, &x).unwrap();
    for dt in FORMATS {
        let a = Act::new_tq(dt, &x, false);
        assert_eq!(a.q.len(), 512, "{dt:?}");
        assert_eq!(a.q, q8.q, "{dt:?}");
        assert_eq!(a.bsums, q8.bsums, "{dt:?}");
        assert_eq!(a.d.len(), 512 / 32, "{dt:?}: one scale per 32 values");
        assert!(a.d.iter().zip(&q8.d).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

// =====================================================================================================================
// the kernels: 1, 4 and 8 activations, strict equality; the float reference; the AVX2 kernel
// =====================================================================================================================

/// Integer activations with |max| = 127 in every group of 32 give an 8-bit `Act` with scale exactly 1 and the values unchanged; with
/// power-of-two weight scales every partial sum is exact, so the kernels must EQUAL the f64 reference bit for bit.
/// (a77: the data is exact at 8 bits only, so the activation is the explicit 8-bit one; `a77_tq16_kernels_equal_the_float_reference_exactly_on_exact_data`
/// is the same test for the 16-bit activation, with |max| = 32767.)
#[test]
fn a73_tq_kernels_equal_the_float_reference_exactly_on_exact_data() {
    let mut rng = Rng(0xA5A5_7357_9876_4321);
    for dt in FORMATS {
        let bb = dt.block().1;
        for nb in [1usize, 2, 3, 5, 8] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, true);
                let x: Vec<f32> = (0..nb * 256).map(|i| if i % 32 == 5 { 127.0 } else { (rng.next() % 255) as i32 as f32 - 127.0 }).collect();
                let act = Act::new_tq(dt, &x, false);
                let mut want = 0f64;
                for (b, blk) in row.chunks_exact(bb).enumerate() {
                    let w = spec_block(dt, blk);
                    for j in 0..256 {
                        want += w[j] * x[b * 256 + j] as f64;
                    }
                }
                let want = want as f32;
                assert_eq!(dot_row(dt, &row, &x), want, "{dt:?} float path, nb {nb} trial {trial}");
                let k4 = dot_row_q_x4(dt, &row, [&act; 4]);
                let k8 = dot_row_q_x8(dt, &row, [&act; 8]);
                assert_eq!(dot_row_q(dt, &row, &act), want, "{dt:?} dispatch x1, nb {nb} trial {trial}");
                assert_eq!(dot_row_q_impl(dt, &row, &act), want, "{dt:?} generic, nb {nb} trial {trial}");
                assert!(k4.iter().all(|v| *v == want), "{dt:?} x4 {k4:?} vs {want}");
                assert!(k8.iter().all(|v| *v == want), "{dt:?} x8 {k8:?} vs {want}");
            }
        }
    }
}

/// Random activations and scales: close to the float reference (the quantization noise of the activation only); the x4 and x8
/// kernels and the generic path bit-identical to the single one, for every activation.
#[test]
fn a73_tq_kernels_1_4_8_are_strictly_equal_and_close_to_the_reference() {
    let mut rng = Rng(0x2468_7357_1357_9BDF);
    for (dt, wide) in [(Dtype::TQ1_0, false), (Dtype::TQ2_0, false), (Dtype::TQ1_0, true), (Dtype::TQ2_0, true)] {
        for nb in [1usize, 2, 3, 5, 7] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, false);
                let xs: Vec<Vec<f32>> = (0..8).map(|k| (0..nb * 256).map(|_| rng.f() * (1.0 + k as f32)).collect()).collect();
                let acts: Vec<Act> = xs.iter().map(|x| Act::new_tq(dt, x, wide)).collect();
                let r8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
                let r4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
                let (k4, k8) = (dot_row_q_x4(dt, &row, r4), dot_row_q_x8(dt, &row, r8));
                let mut w = vec![0f32; nb * 256];
                dequant_row(dt, &row, &mut w);
                for k in 0..8 {
                    let single = dot_row_q(dt, &row, &acts[k]);
                    assert_eq!(k8[k].to_bits(), single.to_bits(), "{dt:?} x8 act {k} nb {nb} trial {trial}");
                    if k < 4 {
                        assert_eq!(k4[k].to_bits(), single.to_bits(), "{dt:?} x4 act {k} nb {nb} trial {trial}");
                    }
                    let generic = dot_row_q_impl(dt, &row, &acts[k]);
                    assert_eq!(generic.to_bits(), single.to_bits(), "{dt:?} generic vs dispatch, act {k} nb {nb} trial {trial}");
                    let reference = dot_row(dt, &row, &xs[k]);
                    let scale: f32 = w.iter().zip(&xs[k]).map(|(a, b)| (a * b).abs()).sum();
                    assert!((single - reference).abs() <= 0.02 * scale + 1e-6, "{dt:?} act {k}: kernel {single}, reference {reference}, scale {scale}");
                }
            }
        }
    }
}

/// One activation alone in the block: the activation 127 at `j` (int8 127 with scale exactly 1) and zeros elsewhere gives 127 times weight `j`.
/// (The explicit 8-bit activation; `a77_tq16_one_weight_at_a_time` is the 16-bit one.)
#[test]
fn a73_tq_one_weight_at_a_time() {
    let mut rng = Rng(0x7157_0003);
    for dt in FORMATS {
        let row = random_row(dt, &mut rng, 1, true);
        let w = spec_block(dt, &row);
        for j in 0..256 {
            let x: Vec<f32> = (0..256).map(|i| if i == j { 127.0 } else { 0.0 }).collect();
            let act = Act::new_tq(dt, &x, false);
            assert_eq!(dot_row_q(dt, &row, &act), (w[j] * 127.0) as f32, "{dt:?} element {j}");
        }
    }
}

/// The AVX2 kernel against the Rust code, bit for bit: every value of every byte of a block, several block counts, and the largest sums
/// (all codes at their top against activations of +127 and -127). Without AVX2 both sides are the Rust code.
#[test]
fn a73_tq_avx2_equals_the_rust_code_bit_for_bit() {
    #[cfg(target_arch = "x86_64")]
    {
        let off = |k: &str| std::env::var_os(k).is_none();
        if off("BURITI_FORCE_GENERIC") && off("BURITI_NO_LOWBIT_AVX2") && ["A46_Q2", "A46_Q1", "A46_PTQ", "A73_TQ"].iter().all(|f| off(&format!("BURITI_PLANT_{f}"))) && off("BURITI_PLANT_A70_BONSAI") {
            let cpu = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c");
            assert_eq!(crate::native::kernels::lowbit_avx2_answers(), cpu, "the dispatch must use the AVX2 kernels on this CPU");
        }
    }
    fn same(dt: Dtype, row: &[u8], r8: [&Act; 8], what: &str) {
        use crate::native::kernels::lowbit_dot_generic as gen;
        let r4: [&Act; 4] = std::array::from_fn(|i| r8[i + 2]);
        let (g8, g4) = (gen::<8>(dt, row, r8), gen::<4>(dt, row, r4));
        let (k8, k4) = (dot_row_q_x8(dt, row, r8), dot_row_q_x4(dt, row, r4));
        for k in 0..8 {
            assert_eq!(k8[k].to_bits(), g8[k].to_bits(), "{dt:?} x8 act {k}, {what}: {} vs {}", k8[k], g8[k]);
            let (one, want) = (dot_row_q(dt, row, r8[k]), gen::<1>(dt, row, [r8[k]])[0]);
            assert_eq!(one.to_bits(), want.to_bits(), "{dt:?} x1 act {k}, {what}: {one} vs {want}");
            if k < 4 {
                assert_eq!(k4[k].to_bits(), g4[k].to_bits(), "{dt:?} x4 act {k}, {what}: {} vs {}", k4[k], g4[k]);
            }
        }
    }
    let mut rng = Rng(0x5717_BEEF_0A73_0001);
    // a77: both widths of the activation (the old 8-bit kernel and the 16-bit one), each against the Rust code of its own width
    for (dt, wide) in [(Dtype::TQ1_0, false), (Dtype::TQ2_0, false), (Dtype::TQ1_0, true), (Dtype::TQ2_0, true)] {
        let bb = dt.block().1;
        let acts_of = |rng: &mut Rng, n: usize| -> Vec<Act> {
            (0..8).map(|k| Act::new_tq(dt, &(0..n).map(|_| rng.f() * (0.5 + k as f32)).collect::<Vec<f32>>(), wide)).collect()
        };
        let acts = acts_of(&mut rng, 3 * 256);
        for pos in 0..d_off(dt) {
            for v in 0..=255u8 {
                let nb = 1 + (v as usize + pos) % 3;
                let mut row = random_row(dt, &mut rng, nb, false);
                row[(nb - 1) * bb + pos] = v;
                same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("byte {pos} = {v}, {nb} blocks, wide {wide}"));
            }
        }
        for nb in 1..=9 {
            let acts = acts_of(&mut rng, nb * 256);
            let row = random_row(dt, &mut rng, nb, false);
            same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("{nb} blocks, wide {wide}"));
        }
        // the largest sums of a group: they must not wrap in i16 (8-bit activation) or in i32 (16-bit activation)
        for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
            let mut row = vec![fill; 3 * bb];
            for b in 0..3 {
                row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(0.37));
            }
            for sign in [1.0f32, -1.0] {
                let act = Act::new_tq(dt, &vec![sign * 3.1; 3 * 256], wide);
                if wide {
                    assert!(act.q.is_empty() && act.bsums.len() == 3 * 256 && act.bsums.iter().all(|q| *q == sign as i16 * 32767));
                } else {
                    assert!(act.q.len() == 3 * 256 && act.q.iter().all(|q| *q == sign as i8 * 127));
                }
                same(dt, &row, [&act; 8], &format!("fill {fill:#x}, sign {sign}, wide {wide}"));
            }
        }
    }
}

/// The activations of a batch do not mix: the same activation gives the same bits in every slot, beside any others.
#[test]
fn a73_tq_an_activation_does_not_depend_on_the_others_in_the_batch() {
    let mut rng = Rng(0x7157_0004);
    for (dt, wide) in [(Dtype::TQ1_0, false), (Dtype::TQ2_0, false), (Dtype::TQ1_0, true), (Dtype::TQ2_0, true)] {
        let row = random_row(dt, &mut rng, 3, false);
        let acts: Vec<Act> = (0..9).map(|k| Act::new_tq(dt, &(0..3 * 256).map(|_| rng.f() * (1.0 + k as f32)).collect::<Vec<f32>>(), wide)).collect();
        let alone = dot_row_q(dt, &row, &acts[8]);
        for slot in 0..8 {
            let r8: [&Act; 8] = std::array::from_fn(|i| if i == slot { &acts[8] } else { &acts[i] });
            assert_eq!(dot_row_q_x8(dt, &row, r8)[slot].to_bits(), alone.to_bits(), "{dt:?} slot {slot} wide {wide}");
        }
    }
}

// =====================================================================================================================
// a77: the 16-bit activation of the ternary formats (the default). Plants `BURITI_PLANT_A77_TQ16` 1..7:
//   1 both quantizers round to 127 levels      -> a77_tq16_close_to_the_float_reference_where_8_bits_are_not (and the activation test)
//   2 the Rust kernel adds where the weight is -1 -> a77_tq16_close_to_the_float_reference_where_8_bits_are_not
//   3 the Rust kernel takes the activation scale of the first group of the block -> the same test
//   4 the Rust kernel of 4 activations multiplies in another order -> a77_tq16_kernels_1_4_8_and_the_avx2_kernel_are_strictly_equal
//   5 the scalar quantizer (the generic path) keeps 127 levels -> a77_tq16_the_activation_has_16_bits_in_blocks_of_32 (and the reference test)
//   6, 7 the AVX2 kernel (high half of a group; the halves of a block) -> a77_tq16_kernels_1_4_8_and_the_avx2_kernel_are_strictly_equal
//        and a77_tq16_one_weight_at_a_time (they need a CPU with AVX2)
// =====================================================================================================================

/// The 16-bit activation: shape, scale, values, rounding of ties, a block of zeros, a tail, and the scalar quantizer against the
/// dispatched one (AVX2 where the CPU has it). Also: `Act::new` follows the switches, and the class of the ternary formats is their own.
#[test]
fn a77_tq16_the_activation_has_16_bits_in_blocks_of_32() {
    let mut rng = Rng(0x0A77_0001);
    let x: Vec<f32> = (0..512).map(|i| rng.f() * if i / 32 % 3 == 0 { 40.0 } else { 0.01 }).collect();
    for dt in FORMATS {
        let a = Act::new_tq(dt, &x, true);
        assert!(a.q.is_empty() && a.bp.is_empty(), "{dt:?}: the 16-bit activation has no int8 data");
        assert_eq!(a.bsums.len(), 512, "{dt:?}: one i16 per value");
        assert_eq!(a.d.len(), 512 / 32, "{dt:?}: one scale per 32 values");
        for b in 0..16 {
            let xb = &x[b * 32..b * 32 + 32];
            let am = amax(xb);
            assert_eq!(a.d[b].to_bits(), (am / 32767.0).to_bits(), "{dt:?} block {b}: the scale is amax / 32767");
            let id = 32767.0f32 / am;
            let mut top = 0i32;
            for j in 0..32 {
                let got = a.bsums[b * 32 + j];
                assert_eq!(got, (xb[j] * id).round_ties_even().clamp(-32767.0, 32767.0) as i16, "{dt:?} block {b} value {j}");
                // independent of the formula: the value read back is within half a step (and a little float slack) of the input
                assert!((got as f64 * a.d[b] as f64 - xb[j] as f64).abs() <= 0.51 * a.d[b] as f64, "{dt:?} block {b} value {j}: {got} * {} against {}", a.d[b], xb[j]);
                top = top.max((got as i32).abs());
            }
            assert_eq!(top, 32767, "{dt:?} block {b}: the largest value of a block uses the whole range");
        }
        // the scalar quantizer (the only one without AVX2) gives the same bits as the dispatched one
        let s = Act::new_tq16_scalar(&x);
        assert_eq!(s.bsums, a.bsums, "{dt:?}: scalar quantizer against the dispatched one");
        assert!(s.q.is_empty() && s.d.len() == a.d.len() && s.d.iter().zip(&a.d).all(|(p, q)| p.to_bits() == q.to_bits()), "{dt:?}");
    }
    // exact ties go to the even value in both quantizers; amax 32767 makes the scale exactly 1
    let mut t = vec![0f32; 32];
    t[..8].copy_from_slice(&[32767.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.5]);
    for a in [Act::new_tq(Dtype::TQ1_0, &t, true), Act::new_tq16_scalar(&t)] {
        assert_eq!(a.d, vec![1.0f32]);
        assert_eq!(&a.bsums[..8], &[32767i16, 0, 2, 2, 0, -2, -2, 4]);
        assert!(a.bsums[8..].iter().all(|v| *v == 0));
    }
    // a block of zeros, a block too small for a finite 32767 / amax, and values after the last whole block
    let mut z = vec![0f32; 32 + 32 + 32 + 8];
    z[32..64].fill(1e-40);
    z[64..96].fill(-2.0);
    z[96..].fill(5.0);
    for a in [Act::new_tq(Dtype::TQ2_0, &z, true), Act::new_tq16_scalar(&z)] {
        assert_eq!(a.bsums.len(), z.len());
        assert_eq!(a.d.len(), 3);
        assert_eq!(a.d[0], 0.0);
        assert!(a.bsums[..64].iter().all(|v| *v == 0), "zeros and a vanishing block quantize to zeros");
        assert!(a.bsums[64..96].iter().all(|v| *v == -32767));
        assert!(a.bsums[96..].iter().all(|v| *v == 0), "the tail after the last whole block stays 0");
    }
    // `Act::new` follows the switches (read once per process): 16 bits unless BURITI_TQ_ACT8 or BURITI_ACT_GGML is set
    let on = |k: &str| std::env::var_os(k).is_some_and(|v| v != "0" && !v.is_empty());
    let want_wide = !on("BURITI_TQ_ACT8") && !on("BURITI_ACT_GGML");
    for dt in FORMATS {
        let (a, e) = (Act::new(dt, &x).unwrap(), Act::new_tq(dt, &x, want_wide));
        assert_eq!(a.q.is_empty(), want_wide, "{dt:?}: the default width");
        assert!(a.q == e.q && a.bsums == e.bsums && a.d.iter().zip(&e.d).all(|(p, q)| p.to_bits() == q.to_bits()), "{dt:?}");
    }
    // the class: a Q8_0 tensor on the same input keeps its int8 activation whatever the order of the requests, the ternary one its own
    for tq_first in [false, true] {
        let mut ac = crate::native::kernels::ActCache::default();
        let mut shapes = Vec::new();
        let order = if tq_first { [Dtype::TQ1_0, Dtype::Q8_0, Dtype::TQ2_0, Dtype::Q8_0] } else { [Dtype::Q8_0, Dtype::TQ2_0, Dtype::Q8_0, Dtype::TQ1_0] };
        for dt in order {
            let a = ac.get(dt, &x).unwrap();
            shapes.push((dt, a.q.len(), a.bsums.len()));
        }
        for (dt, nq, ns) in shapes {
            if dt == Dtype::Q8_0 {
                assert_eq!((nq, ns), (512, 512 / 16), "Q8_0 keeps the int8 activation (tq first: {tq_first})");
            } else if want_wide {
                assert_eq!((nq, ns), (0, 512), "{dt:?} reads the 16-bit activation (tq first: {tq_first})");
            } else {
                assert_eq!(nq, 512, "{dt:?} with the 8-bit switch (tq first: {tq_first})");
            }
        }
    }
}

/// THE POINT OF THE 16-BIT ACTIVATION. Against the f64 product of the dequantized row and the float input:
///   the rounding of one value is at most half a step, 0.5 * amax(group) / 32767, so the error of a row is at most
///       0.5 / 32767 * B,   B = sum over the row of |w| * amax(group of the value)          (1.53e-5 * B)
///   plus float slack: the scales (`32767 / amax` times `amax / 32767` is 1 within 2.4e-7) and at most 64 float additions and two
///   multiplications per group, each within 6e-8 of a partial sum that is at most B                                    (< 0.5e-5 * B)
/// so every path must be within `B / 32767` (3.05e-5 * B, a margin of 1.5 over the worst case).
/// The 8-bit activation cannot keep that: its step is 258 times larger. With errors uniform in half a step the error of a row of `n`
/// non-zero trits has a standard deviation of `sqrt(n / 12) / 127` against a tolerance of `n / 32767` (in units of scale times amax): the
/// ratio is 74.5 / sqrt(n), that is 5.7 for one block (n about 170) and 3.3 for three, so the 8-bit path misses the tolerance in roughly
/// 8 cases out of 10. The test requires it to miss in MORE THAN HALF of the cases on the same data, so a "16-bit" activation that really
/// has 8 bits of precision (plants 1 and 5) cannot pass the first assertion. Plants 2 and 3 break the Rust kernel by far more than this.
#[test]
fn a77_tq16_close_to_the_float_reference_where_8_bits_are_not() {
    use crate::native::kernels::lowbit_dot_generic as gen;
    let mut rng = Rng(0x0A77_1616_2468_ACE1);
    let (mut cases, mut fails8) = (0usize, 0usize);
    for dt in FORMATS {
        for nb in [1usize, 2, 3] {
            for trial in 0..40 {
                let row = random_row(dt, &mut rng, nb, false);
                let mut w = vec![0f32; nb * 256];
                dequant_row(dt, &row, &mut w);
                for k in 0..8 {
                    let x: Vec<f32> = (0..nb * 256).map(|_| rng.f() * (0.25 + k as f32)).collect();
                    let reference: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
                    let group_max: Vec<f64> = x.chunks_exact(32).map(|g| amax(g) as f64).collect();
                    let bound: f64 = w.iter().enumerate().map(|(j, v)| v.abs() as f64 * group_max[j / 32]).sum();
                    let tol = bound / 32767.0;
                    let (wide, scalar, narrow) = (Act::new_tq(dt, &x, true), Act::new_tq16_scalar(&x), Act::new_tq(dt, &x, false));
                    let paths = [
                        ("dispatch", dot_row_q(dt, &row, &wide)),
                        ("the Rust code", gen::<1>(dt, &row, [&wide])[0]),
                        ("the Rust code, 4 activations", gen::<4>(dt, &row, [&wide; 4])[2]),
                        ("dispatch, 8 activations", dot_row_q_x8(dt, &row, [&wide; 8])[5]),
                        ("dispatch, scalar quantizer", dot_row_q(dt, &row, &scalar)),
                        ("the Rust code, scalar quantizer", gen::<1>(dt, &row, [&scalar])[0]),
                    ];
                    for (what, got) in paths {
                        let err = (got as f64 - reference).abs();
                        assert!(err <= tol, "{dt:?} nb {nb} trial {trial} act {k}, {what}: {got} against {reference}, error {err} over the tolerance {tol}");
                    }
                    cases += 1;
                    if (dot_row_q(dt, &row, &narrow) as f64 - reference).abs() > tol {
                        fails8 += 1;
                    }
                }
            }
        }
    }
    println!("TQ16 reference: {cases} cases, the 8-bit activation misses the 16-bit tolerance in {fails8}");
    assert!(fails8 * 2 > cases, "the tolerance must be one the 8-bit activation cannot keep: it missed only {fails8} of {cases}");
}

/// 16-bit activations whose values are integers with |max| = 32767 in every group quantize to themselves with scale exactly 1. With the
/// weight scales 0.5, 1 and 2 every term is a multiple of 0.5 and the sum of the magnitudes of a row of at most 3 blocks is at most
/// 24 groups * (32767 + 31 * 1023) * 4 (a code 3 at scale 2) = 6_190_080, that is 12_380_160 halves, below 2^24: every partial sum is exact
/// in f32 in any order, so every path must EQUAL the f64 reference.
#[test]
fn a77_tq16_kernels_equal_the_float_reference_exactly_on_exact_data() {
    use crate::native::kernels::lowbit_dot_generic as gen;
    let mut rng = Rng(0x0A77_5A5A_1234_4321);
    for dt in FORMATS {
        let bb = dt.block().1;
        for nb in [1usize, 2, 3] {
            for trial in 0..8 {
                let mut row = random_row(dt, &mut rng, nb, true);
                for b in 0..nb {
                    let d = [0.5f32, 1.0, 2.0][(rng.next() % 3) as usize];
                    row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(d));
                }
                let x: Vec<f32> = (0..nb * 256).map(|i| if i % 32 == 5 { 32767.0 } else { (rng.next() % 2047) as i32 as f32 - 1023.0 }).collect();
                let act = Act::new_tq(dt, &x, true);
                assert!(act.d.iter().all(|d| *d == 1.0) && act.bsums.iter().zip(&x).all(|(q, v)| *q as f32 == *v), "{dt:?}: the activation is exact");
                let mut want = 0f64;
                for (b, blk) in row.chunks_exact(bb).enumerate() {
                    let w = spec_block(dt, blk);
                    for j in 0..256 {
                        want += w[j] * x[b * 256 + j] as f64;
                    }
                }
                let want = want as f32;
                assert_eq!(dot_row(dt, &row, &x), want, "{dt:?} float path, nb {nb} trial {trial}");
                assert_eq!(dot_row_q(dt, &row, &act), want, "{dt:?} dispatch x1, nb {nb} trial {trial}");
                assert_eq!(dot_row_q_impl(dt, &row, &act), want, "{dt:?} generic, nb {nb} trial {trial}");
                let (k4, k8) = (dot_row_q_x4(dt, &row, [&act; 4]), dot_row_q_x8(dt, &row, [&act; 8]));
                assert!(k4.iter().all(|v| *v == want), "{dt:?} x4 {k4:?} vs {want}");
                assert!(k8.iter().all(|v| *v == want), "{dt:?} x8 {k8:?} vs {want}");
                let (g4, g8) = (gen::<4>(dt, &row, [&act; 4]), gen::<8>(dt, &row, [&act; 8]));
                assert!(g4.iter().all(|v| *v == want) && g8.iter().all(|v| *v == want), "{dt:?} the Rust code x4 {g4:?} x8 {g8:?} vs {want}");
            }
        }
    }
}

/// Strict equality (bits, not a tolerance) of the 16-bit kernels: 1, 4 and 8 activations, the dispatch (AVX2 where the CPU has it) and the
/// Rust code, on random rows and on the adversarial ones: every weight at its top or at its bottom against activations that are all at
/// +amax or all at -amax, all-zero weights, an all-zero activation, a group of zeros inside an ordinary activation, groups whose
/// magnitudes are six orders apart, a block of weights with scale 0, and every block count from 1 to 9 (a row is always whole blocks of
/// 256: the formats do not allow another length).
#[test]
fn a77_tq16_kernels_1_4_8_and_the_avx2_kernel_are_strictly_equal() {
    fn same(dt: Dtype, row: &[u8], r8: [&Act; 8], what: &str) {
        use crate::native::kernels::lowbit_dot_generic as gen;
        let r4: [&Act; 4] = std::array::from_fn(|i| r8[i + 3]);
        let (g8, g4) = (gen::<8>(dt, row, r8), gen::<4>(dt, row, r4));
        let (k8, k4) = (dot_row_q_x8(dt, row, r8), dot_row_q_x4(dt, row, r4));
        for k in 0..8 {
            let want = gen::<1>(dt, row, [r8[k]])[0].to_bits();
            assert_eq!(dot_row_q(dt, row, r8[k]).to_bits(), want, "{dt:?} dispatch x1 act {k}, {what}");
            assert_eq!(dot_row_q_impl(dt, row, r8[k]).to_bits(), want, "{dt:?} generic entry act {k}, {what}");
            assert_eq!(g8[k].to_bits(), want, "{dt:?} the Rust code x8 act {k}, {what}");
            assert_eq!(k8[k].to_bits(), want, "{dt:?} dispatch x8 act {k}, {what}");
            if (3..7).contains(&k) {
                assert_eq!(g4[k - 3].to_bits(), want, "{dt:?} the Rust code x4 act {k}, {what}");
                assert_eq!(k4[k - 3].to_bits(), want, "{dt:?} dispatch x4 act {k}, {what}");
            }
        }
    }
    let mut rng = Rng(0x0A77_BEEF_0A77_0003);
    for dt in FORMATS {
        let bb = dt.block().1;
        let random_acts = |rng: &mut Rng, n: usize| -> Vec<Act> {
            (0..8).map(|k| Act::new_tq(dt, &(0..n).map(|_| rng.f() * (0.5 + k as f32)).collect::<Vec<f32>>(), true)).collect()
        };
        for nb in 1..=9 {
            for _ in 0..12 {
                let acts = random_acts(&mut rng, nb * 256);
                let row = random_row(dt, &mut rng, nb, false);
                same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("{nb} random blocks"));
            }
        }
        // adversarial activations for rows of 3 blocks
        let n = 3 * 256;
        let mut hard: Vec<(String, Act)> = Vec::new();
        for sign in [1.0f32, -1.0] {
            let a = Act::new_tq(dt, &vec![sign * 3.1; n], true);
            assert!(a.bsums.iter().all(|q| *q == sign as i16 * 32767), "every value at the end of the range");
            hard.push((format!("all at {sign} * amax"), a));
        }
        hard.push(("all zeros".into(), Act::new_tq(dt, &vec![0f32; n], true)));
        let mut hole: Vec<f32> = (0..n).map(|_| rng.f()).collect();
        hole[32..64].fill(0.0);
        hole[9 * 32..10 * 32].fill(0.0);
        hard.push(("two groups of zeros".into(), Act::new_tq(dt, &hole, true)));
        let far: Vec<f32> = (0..n).map(|i| rng.f() * [1e-3f32, 1e3, 1.0][i / 32 % 3]).collect();
        hard.push(("groups six orders apart".into(), Act::new_tq(dt, &far, true)));
        let spike: Vec<f32> = (0..n).map(|i| if i % 32 == (i / 32) % 32 { -7.0 } else { 0.0 }).collect();
        hard.push(("one value per group".into(), Act::new_tq(dt, &spike, true)));
        let mixed = random_acts(&mut rng, n);
        let mut rows: Vec<(String, Vec<u8>)> = Vec::new();
        for fill in [0xFFu8, 0x00, 0xAA, 0x55, 128] {
            let mut row = vec![fill; 3 * bb];
            for b in 0..3 {
                row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(0.37));
            }
            rows.push((format!("fill {fill:#x}"), row));
        }
        let mut dead = random_row(dt, &mut rng, 3, false);
        dead[bb + d_off(dt)..bb + d_off(dt) + 2].copy_from_slice(&f16le(0.0));
        rows.push(("a block with scale 0".into(), dead));
        rows.push(("random".into(), random_row(dt, &mut rng, 3, false)));
        for (rname, row) in &rows {
            for (aname, act) in &hard {
                same(dt, row, [act; 8], &format!("{rname}, {aname}"));
                // the hard activation beside ordinary ones, in every slot of the x4 window
                same(dt, row, std::array::from_fn(|i| if i == 4 { act } else { &mixed[i] }), &format!("{rname}, {aname} in slot 4"));
                if aname == "all zeros" {
                    assert_eq!(dot_row_q(dt, row, act), 0.0, "{dt:?} {rname}: zeros give zero");
                }
            }
        }
        // all-zero weights (TQ2_0: every code 1; TQ1_0: the byte 128 is the digits 1 1 1 1 1) give zero against anything
        let zero_w = if dt == Dtype::TQ2_0 { &rows[3].1 } else { &rows[4].1 };
        for a in &mixed {
            assert_eq!(dot_row_q(dt, zero_w, a), 0.0, "{dt:?}: all-zero weights");
        }
    }
}

/// NO OVERFLOW AT THE BOUND. The largest group sum the formats can produce: 32 values of +-32767 against 32 weights of +2 (TQ2_0, the
/// code 3 that ggml reads as +2d) is 32 * 2 * 32767 = 2_097_088, and with trits 32 * 32767 = 1_048_544. Both fit in i32 (the AVX2 `madd`
/// lanes hold at most 2 * 2 * 32767 each) and are below 2^24, so the conversion to f32 is exact. With scale 1 on both sides the row is
/// `blocks * 256 * w * q`, exact in f32 (a multiple of 32767 * 64 with a small factor), and every path must return exactly that.
#[test]
fn a77_tq16_the_largest_sums_do_not_overflow() {
    use crate::native::kernels::lowbit_dot_generic as gen;
    assert!(32i64 * 2 * 32767 == 2_097_088 && 2_097_088 < (1 << 24) && 2_097_088 < i32::MAX as i64);
    for dt in FORMATS {
        let bb = dt.block().1;
        // fill 0xFF: every TQ2_0 code is 3 (+2), every TQ1_0 trit is 2 (+1); fill 0: every weight is -1 in both
        for (fill, w) in [(0xFFu8, if dt == Dtype::TQ2_0 { 2.0f64 } else { 1.0 }), (0x00, -1.0)] {
            for nb in [1usize, 3, 8] {
                let mut row = vec![fill; nb * bb];
                for b in 0..nb {
                    row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(1.0));
                }
                assert!(spec_block(dt, &row[..bb]).iter().all(|v| *v == w), "{dt:?} fill {fill:#x}: every weight is {w}");
                for sign in [1.0f32, -1.0] {
                    let act = Act::new_tq(dt, &vec![sign * 32767.0; nb * 256], true);
                    assert!(act.d.iter().all(|d| *d == 1.0) && act.bsums.iter().all(|q| *q == sign as i16 * 32767));
                    let exact = (nb * 256) as f64 * w * sign as f64 * 32767.0;
                    let want = exact as f32;
                    assert_eq!(want as f64, exact, "the expected value is exact in f32");
                    let what = format!("{dt:?} fill {fill:#x} sign {sign} blocks {nb}");
                    assert_eq!(dot_row_q(dt, &row, &act), want, "{what}: dispatch x1");
                    assert_eq!(dot_row_q_impl(dt, &row, &act), want, "{what}: generic entry");
                    assert!(dot_row_q_x4(dt, &row, [&act; 4]).iter().all(|v| *v == want), "{what}: dispatch x4");
                    assert!(dot_row_q_x8(dt, &row, [&act; 8]).iter().all(|v| *v == want), "{what}: dispatch x8");
                    assert!(gen::<1>(dt, &row, [&act]).iter().chain(&gen::<4>(dt, &row, [&act; 4])).chain(&gen::<8>(dt, &row, [&act; 8])).all(|v| *v == want), "{what}: the Rust code");
                }
            }
        }
    }
}

/// One activation alone in the row: 32767 at `j` (scale exactly 1) and zeros elsewhere gives 32767 times weight `j`, for every `j` of two
/// blocks, in every path: each element of the widened weights and each lane of the group sums is read at its own place.
#[test]
fn a77_tq16_one_weight_at_a_time() {
    use crate::native::kernels::lowbit_dot_generic as gen;
    let mut rng = Rng(0x0A77_0005);
    for dt in FORMATS {
        let bb = dt.block().1;
        let row = random_row(dt, &mut rng, 2, true);
        let w: Vec<f64> = row.chunks_exact(bb).flat_map(|blk| spec_block(dt, blk)).collect();
        for j in 0..512 {
            let x: Vec<f32> = (0..512).map(|i| if i == j { 32767.0 } else { 0.0 }).collect();
            let act = Act::new_tq(dt, &x, true);
            let want = (w[j] * 32767.0) as f32;
            assert_eq!(dot_row_q(dt, &row, &act), want, "{dt:?} element {j}: dispatch x1");
            assert_eq!(gen::<1>(dt, &row, [&act])[0], want, "{dt:?} element {j}: the Rust code");
            assert!(dot_row_q_x4(dt, &row, [&act; 4]).iter().all(|v| *v == want), "{dt:?} element {j}: x4");
            assert!(dot_row_q_x8(dt, &row, [&act; 8]).iter().all(|v| *v == want), "{dt:?} element {j}: x8");
        }
    }
}

/// The two widths do not mix in one call: the kernel follows the first activation and refuses an 8-bit one beside it.
#[test]
#[should_panic(expected = "8-bit activation")]
fn a77_tq16_a_batch_of_mixed_widths_is_refused() {
    let mut rng = Rng(5);
    let row = random_row(Dtype::TQ1_0, &mut rng, 1, false);
    let (wide, narrow) = (Act::new_tq(Dtype::TQ1_0, &[0.5f32; 256], true), Act::new_tq(Dtype::TQ1_0, &[0.5f32; 256], false));
    dot_row_q_x4(Dtype::TQ1_0, &row, [&wide, &wide, &narrow, &wide]);
}

/// A 16-bit activation shorter than the row is refused, as the 8-bit one is.
#[test]
#[should_panic(expected = "shorter than the row")]
fn a77_tq16_an_activation_shorter_than_the_row_is_refused() {
    let mut rng = Rng(3);
    let row = random_row(Dtype::TQ2_0, &mut rng, 2, false);
    let act = Act::new_tq(Dtype::TQ2_0, &[0.5f32; 256], true);
    dot_row_q(Dtype::TQ2_0, &row, &act);
}


// =====================================================================================================================
// a tiny model with these weights: the format end to end
// =====================================================================================================================

mod model_level {
    use super::super::lora_tests::{assert_batches_equal_sequential, bpe_vocab, prompt, vocab_size, write_gguf, Tn, F32, HD, KVH, L};
    use super::super::new_arch_tests::{lcg, tmp_path, W};
    use super::*;

    // every matrix needs a multiple of 256 columns: a tiny model 256 wide
    const E2: usize = 256;
    const H2: usize = 16;
    const FF2: usize = 256;

    fn targets(i: usize) -> [(String, usize, usize); 7] {
        let p = |x: &str| format!("blk.{i}.{x}.weight");
        [
            (p("attn_q"), H2 * HD, E2),
            (p("attn_k"), KVH * HD, E2),
            (p("attn_v"), KVH * HD, E2),
            (p("attn_output"), E2, H2 * HD),
            (p("ffn_gate"), FF2, E2),
            (p("ffn_up"), FF2, E2),
            (p("ffn_down"), E2, FF2),
        ]
    }

    fn weights(arch: &str, seed: u64) -> Vec<(String, usize, usize, Vec<f32>)> {
        let mut s = seed;
        let mut out = Vec::new();
        let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
            let k = 1.5 / (cols as f32).sqrt() * 1.7;
            out.push((name, rows, cols, (0..rows * cols).map(|_| lcg(s) * k).collect::<Vec<f32>>()));
        };
        mat("token_embd.weight".into(), vocab_size(arch), E2, &mut s);
        for i in 0..L {
            for (n, r, c) in targets(i) {
                mat(n, r, c, &mut s);
            }
        }
        let mut norm = |name: String, s: &mut u64| out.push((name, 1, E2, (0..E2).map(|_| 1.0 + lcg(s) * 0.3).collect::<Vec<f32>>()));
        norm("output_norm.weight".into(), &mut s);
        for i in 0..L {
            for n in ["attn_norm", "ffn_norm"] {
                norm(format!("blk.{i}.{n}.weight"), &mut s);
            }
        }
        out
    }

    fn is_proj(n: &str) -> bool {
        (n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm")) || n == "token_embd.weight"
    }

    /// Writes the model with the projections AND the tied embedding in format `dt` (`None`: F32 everywhere).
    fn write(w: &[(String, usize, usize, Vec<f32>)], dt: Option<Dtype>, arch: &str, path: &std::path::Path) {
        let mut h = W::default();
        h.str("general.architecture", arch);
        let k = |s: &str| format!("{arch}.{s}");
        h.u32(&k("block_count"), L as u32);
        h.u32(&k("context_length"), 512);
        h.u32(&k("embedding_length"), E2 as u32);
        h.u32(&k("feed_forward_length"), FF2 as u32);
        h.u32(&k("attention.head_count"), H2 as u32);
        h.u32(&k("attention.head_count_kv"), KVH as u32);
        h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
        h.f32(&k("rope.freq_base"), 10000.0);
        bpe_vocab(&mut h, arch);
        let ts: Vec<Tn> = w
            .iter()
            .map(|(n, r, c, v)| {
                let dims = if *r == 1 && n.contains("norm") { vec![*c] } else { vec![*c, *r] };
                match dt {
                    Some(dt) if is_proj(n) => Tn { name: n.clone(), dims, ty: dt.ggml_id(), data: encode(dt, v) },
                    _ => Tn { name: n.clone(), dims, ty: F32, data: v.iter().flat_map(|x| x.to_le_bytes()).collect() },
                }
            })
            .collect();
        write_gguf(&h, &ts, path);
    }

    /// The model in format `dt`, and the same model with F32 weights holding the DEQUANTIZED values of the first.
    fn pair(dt: Dtype, arch: &str, seed: u64) -> (Model, Model) {
        let base = weights(arch, seed);
        let (pq, pf) = (tmp_path("tq-model"), tmp_path("tq-model-f32"));
        write(&base, Some(dt), arch, &pq);
        let deq: Vec<_> = base
            .iter()
            .map(|(n, r, c, v)| {
                if is_proj(n) {
                    let mut o = vec![0f32; v.len()];
                    dequant_row(dt, &encode(dt, v), &mut o);
                    (n.clone(), *r, *c, o)
                } else {
                    (n.clone(), *r, *c, v.clone())
                }
            })
            .collect();
        write(&deq, None, arch, &pf);
        let m = (Model::load_with(&pq, false).unwrap(), Model::load_with(&pf, false).unwrap());
        std::fs::remove_file(&pq).ok();
        std::fs::remove_file(&pf).ok();
        m
    }

    #[test]
    fn a73_tq_prefill_in_batches_equals_token_by_token_strictly() {
        for dt in FORMATS {
            for arch in ["llama", "qwen2"] {
                let (m, _) = pair(dt, arch, 91);
                assert_batches_equal_sequential(&m, &format!("{dt:?} {arch}")).unwrap();
            }
        }
    }

    #[test]
    fn a73_tq_the_model_matches_the_same_weights_in_f32() {
        for dt in FORMATS {
            let (m, f) = pair(dt, "llama", 92);
            let toks = prompt();
            let (mut a, mut b) = (m.new_session(128), f.new_session(128));
            for (i, &t) in toks.iter().enumerate() {
                let last = i + 1 == toks.len();
                m.forward(&mut a, t, i, last);
                f.forward(&mut b, t, i, last);
            }
            let (la, lb) = (&a.logits, &b.logits);
            let top = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap()).unwrap().0;
            let mx = lb.iter().fold(0f32, |m, v| m.max(v.abs()));
            let worst = la.iter().zip(lb.iter()).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
            assert!(worst <= 0.08 * mx.max(1.0), "{dt:?}: worst logit gap {worst} (max |logit| {mx})");
            // the best token of one model is, in the other, within the worst gap of the best (a near tie may flip the order)
            assert!(lb[top(la)] >= lb[top(lb)] - 2.0 * worst, "{dt:?}: the best token differs by more than the gap");
            // the comparison is not empty: the ternary path really ran (its logits are not bit-equal to F32's)
            assert!(la.iter().zip(lb.iter()).any(|(x, y)| x.to_bits() != y.to_bits()), "{dt:?}");
        }
    }
}
