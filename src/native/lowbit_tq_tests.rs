//! Tests of the TQ1_0 / TQ2_0 weight formats (`lowbit.rs`; ggml types 34 and 35; format layout from llama.cpp b13683, MIT).
//!
//! The expectations do NOT come from the engine's decoder: the hand-computed blocks are written out in the tests, `spec_block`
//! re-reads the layout in another way (TQ1_0: the trits are the base-3 digits of `floor(byte * 243 / 256)`, not the multiply-and-shift
//! of the decoder; TQ2_0: the code is a division by a power of four, and the element is mapped back to its byte), and the encoders of
//! the round-trip tests follow the quantizers of ggml (`quantize_row_tq1_0_ref`, `quantize_row_tq2_0_ref`).
//! No real file of these formats was read when the tests were written; the comparison with llama.cpp on a real file is a separate run.
//! Plants (test-only defects, `tools/plants.js`): `BURITI_PLANT_A73_TQ` 1..10 (the Rust code) and `BURITI_PLANT_A57_LBAVX` 10..13 (the
//! AVX2 kernel of these two formats).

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

#[test]
fn a73_tq_the_activation_is_the_q8_0_one_with_blocks_of_32() {
    let mut rng = Rng(99);
    let x: Vec<f32> = (0..512).map(|_| rng.f() * 2.0).collect();
    let q8 = Act::new(Dtype::Q8_0, &x).unwrap();
    for dt in FORMATS {
        let a = Act::new(dt, &x).unwrap();
        assert_eq!(a.q, q8.q, "{dt:?}");
        assert_eq!(a.d.len(), 512 / 32, "{dt:?}: one scale per 32 values");
        assert!(a.d.iter().zip(&q8.d).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

// =====================================================================================================================
// the kernels: 1, 4 and 8 activations, strict equality; the float reference; the AVX2 kernel
// =====================================================================================================================

/// Integer activations with |max| = 127 in every group of 32 give an `Act` with scale exactly 1 and the values unchanged; with
/// power-of-two weight scales every partial sum is exact, so the kernels must EQUAL the f64 reference bit for bit.
#[test]
fn a73_tq_kernels_equal_the_float_reference_exactly_on_exact_data() {
    let mut rng = Rng(0xA5A5_7357_9876_4321);
    for dt in FORMATS {
        let bb = dt.block().1;
        for nb in [1usize, 2, 3, 5, 8] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, true);
                let x: Vec<f32> = (0..nb * 256).map(|i| if i % 32 == 5 { 127.0 } else { (rng.next() % 255) as i32 as f32 - 127.0 }).collect();
                let act = Act::new(dt, &x).unwrap();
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
    for dt in FORMATS {
        for nb in [1usize, 2, 3, 5, 7] {
            for trial in 0..6 {
                let row = random_row(dt, &mut rng, nb, false);
                let xs: Vec<Vec<f32>> = (0..8).map(|k| (0..nb * 256).map(|_| rng.f() * (1.0 + k as f32)).collect()).collect();
                let acts: Vec<Act> = xs.iter().map(|x| Act::new(dt, x).unwrap()).collect();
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
#[test]
fn a73_tq_one_weight_at_a_time() {
    let mut rng = Rng(0x7157_0003);
    for dt in FORMATS {
        let row = random_row(dt, &mut rng, 1, true);
        let w = spec_block(dt, &row);
        for j in 0..256 {
            let x: Vec<f32> = (0..256).map(|i| if i == j { 127.0 } else { 0.0 }).collect();
            let act = Act::new(dt, &x).unwrap();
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
    for dt in FORMATS {
        let bb = dt.block().1;
        let acts_of = |rng: &mut Rng, n: usize| -> Vec<Act> {
            (0..8).map(|k| Act::new(dt, &(0..n).map(|_| rng.f() * (0.5 + k as f32)).collect::<Vec<f32>>()).unwrap()).collect()
        };
        let acts = acts_of(&mut rng, 3 * 256);
        for pos in 0..d_off(dt) {
            for v in 0..=255u8 {
                let nb = 1 + (v as usize + pos) % 3;
                let mut row = random_row(dt, &mut rng, nb, false);
                row[(nb - 1) * bb + pos] = v;
                same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("byte {pos} = {v}, {nb} blocks"));
            }
        }
        for nb in 1..=9 {
            let acts = acts_of(&mut rng, nb * 256);
            let row = random_row(dt, &mut rng, nb, false);
            same(dt, &row, std::array::from_fn(|i| &acts[i]), &format!("{nb} blocks"));
        }
        // the largest sums of a group: they must not wrap in i16
        for fill in [0xFFu8, 0x00, 0xAA, 0x55] {
            let mut row = vec![fill; 3 * bb];
            for b in 0..3 {
                row[b * bb + d_off(dt)..b * bb + d_off(dt) + 2].copy_from_slice(&f16le(0.37));
            }
            for sign in [1.0f32, -1.0] {
                let act = Act::new(dt, &vec![sign * 3.1; 3 * 256]).unwrap();
                assert!(act.q.iter().all(|q| *q == sign as i8 * 127));
                same(dt, &row, [&act; 8], &format!("fill {fill:#x}, sign {sign}"));
            }
        }
    }
}

/// The activations of a batch do not mix: the same activation gives the same bits in every slot, beside any others.
#[test]
fn a73_tq_an_activation_does_not_depend_on_the_others_in_the_batch() {
    let mut rng = Rng(0x7157_0004);
    for dt in FORMATS {
        let row = random_row(dt, &mut rng, 3, false);
        let acts: Vec<Act> = (0..9).map(|k| Act::new(dt, &(0..3 * 256).map(|_| rng.f() * (1.0 + k as f32)).collect::<Vec<f32>>()).unwrap()).collect();
        let alone = dot_row_q(dt, &row, &acts[8]);
        for slot in 0..8 {
            let r8: [&Act; 8] = std::array::from_fn(|i| if i == slot { &acts[8] } else { &acts[i] });
            assert_eq!(dot_row_q_x8(dt, &row, r8)[slot].to_bits(), alone.to_bits(), "{dt:?} slot {slot}");
        }
    }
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
