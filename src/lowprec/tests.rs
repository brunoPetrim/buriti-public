//! Tests of the FP8 conversion and of the measurement (round a72, DS-7).
//!
//! The reference of the conversion is built HERE by another route than `fp8.rs`: `onnx_e4m3` and `onnx_e5m2` evaluate the formulas of
//! the ONNX document ("Float stored in 8 bits", `docs/docsgen/source/technical/float8.md` at tag v1.17.0, tables "Float8 types" and
//! "Float8 types values") bit by bit in f64, with their own literal constants; `fp8::decode` extracts the fields and builds the f32
//! from its bits. The rounding is checked against a search of the nearest value over that table. The anchors (448, 57344, 2^-6, ...)
//! are the rows of Table 1 of arXiv:2209.05433.
//!
//! Planted bugs (`BURITI_PLANT_A72_FP8=n`, see `mod.rs`) and the test that catches each: 1, 2, 7, 9 `a72_fp8_every_code_equals_the_onnx_formula`;
//! 3, 4 `a72_fp8_encode_is_the_nearest_code_ties_to_even`; 5 `a72_fp8_saturation_and_the_strict_conversion`; 6
//! `a72_fp8_small_values_and_the_sign_of_zero`; 8 `a72_fp8_a_nan_stays_a_nan`; 10, 11 `a72_fp8_the_error_of_weights_with_a_known_answer`;
//! 12, 13, 14 `a72_fp8_the_scan_of_a_small_file`.

use std::sync::atomic::AtomicBool;
use std::time::Duration;

// the activation side (round a74): a child of this module, so that it checks its rounding against the table search below
#[path = "act_tests.rs"]
mod act_tests;

use super::fp8::{decode, encode, encode_f64, Layout, Overflow, LAYOUTS};
use super::measure::{self, amax, fp8_sums, rel, sample_rows, Limits};
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, TensorInfo};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ref {
    Num(f64),
    Inf,
    Nan,
}

fn bit(c: u8, i: u32) -> f64 {
    ((c >> i) & 1) as f64
}

fn sign(c: u8) -> f64 {
    if c & 0x80 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// E4M3FN: bias 7, NaN `S.1111.111`, no infinity; exponent not zero: `(-1)^S 2^(sum b_i 2^(i-3) - 7) (1 + sum b_i 2^(i-3))`;
/// exponent zero: `(-1)^S 2^-6 sum b_i 2^(i-3)`.
fn onnx_e4m3(c: u8) -> Ref {
    if c & 0x7F == 0b111_1111 {
        return Ref::Nan;
    }
    let exp: i32 = (3..=6).map(|i| ((c >> i) & 1) as i32 * (1 << (i - 3))).sum();
    let man: f64 = (0..=2u32).map(|i| bit(c, i) * 2f64.powi(i as i32 - 3)).sum();
    Ref::Num(if exp != 0 { sign(c) * 2f64.powi(exp - 7) * (1.0 + man) } else { sign(c) * 2f64.powi(-6) * man })
}

/// E5M2: bias 15, infinity `S.11111.00`, NaN `S.11111.{01,10,11}`; exponent not zero: `(-1)^S 2^(sum b_i 2^(i-2) - 15) (1 + sum b_i 2^(i-2))`;
/// exponent zero: `(-1)^S 2^-14 sum b_i 2^(i-2)`.
fn onnx_e5m2(c: u8) -> Ref {
    if c & 0x7F == 0b111_1100 {
        return Ref::Inf;
    }
    if c & 0b111_1100 == 0b111_1100 {
        return Ref::Nan;
    }
    let exp: i32 = (2..=6).map(|i| ((c >> i) & 1) as i32 * (1 << (i - 2))).sum();
    let man: f64 = (0..=1u32).map(|i| bit(c, i) * 2f64.powi(i as i32 - 2)).sum();
    Ref::Num(if exp != 0 { sign(c) * 2f64.powi(exp - 15) * (1.0 + man) } else { sign(c) * 2f64.powi(-14) * man })
}

fn table(l: Layout) -> Vec<Ref> {
    (0..=255u8).map(|c| if l == Layout::E4M3 { onnx_e4m3(c) } else { onnx_e5m2(c) }).collect()
}

/// The positive finite code nearest to `x` by a search over the table; of two equally near, the one with an even mantissa.
fn nearest(l: Layout, x: f64) -> u8 {
    let t = table(l);
    let (mut best, mut bd) = (0u8, f64::INFINITY);
    for c in 0u8..0x80 {
        if let Ref::Num(v) = t[c as usize] {
            let d = (x - v).abs();
            if d < bd || (d == bd && c & 1 == 0) {
                best = c;
                bd = d;
            }
        }
    }
    best
}

#[test]
fn a72_fp8_every_code_equals_the_onnx_formula() {
    for l in LAYOUTS {
        let t = table(l);
        let (mut fin, mut inf, mut nan) = (0, 0, 0);
        for c in 0..=255u8 {
            let got = decode(l, c);
            match t[c as usize] {
                Ref::Num(v) => {
                    fin += 1;
                    assert_eq!(got as f64, v, "{} code {c:#04x}", l.name());
                    assert_eq!(got.is_sign_negative(), c & 0x80 != 0, "{} code {c:#04x}: the sign (the two zeros differ)", l.name());
                }
                Ref::Inf => {
                    inf += 1;
                    assert!(got.is_infinite() && got.is_sign_negative() == (c & 0x80 != 0), "{} code {c:#04x} is an infinity", l.name());
                }
                Ref::Nan => {
                    nan += 1;
                    assert!(got.is_nan(), "{} code {c:#04x} is a NaN, decode gave {got}", l.name());
                }
            }
        }
        // E4M3: 254 numbers and 2 NaN; E5M2: 248 numbers, 2 infinities, 6 NaN
        let want = if l == Layout::E4M3 { (254, 0, 2) } else { (248, 2, 6) };
        assert_eq!((fin, inf, nan), want, "{}", l.name());
        // the positive finite codes are ordered like their values
        for c in 1..=l.max_code() {
            assert!(decode(l, c) > decode(l, c - 1), "{} code {c:#04x} is not above the one before", l.name());
        }
    }
}

#[test]
fn a72_fp8_the_rows_of_the_paper_table() {
    let p = |k: i32| 2f32.powi(k);
    // E4M3: max normal S.1111.110, min normal S.0001.000, max subnormal S.0000.111, min subnormal S.0000.001
    assert_eq!(decode(Layout::E4M3, 0b0_1111_110), 448.0);
    assert_eq!(decode(Layout::E4M3, 0b1_1111_110), -448.0);
    assert_eq!(decode(Layout::E4M3, 0b0_0001_000), p(-6));
    assert_eq!(decode(Layout::E4M3, 0b0_0000_111), 0.875 * p(-6));
    assert_eq!(decode(Layout::E4M3, 0b0_0000_001), p(-9));
    assert_eq!(decode(Layout::E4M3, 0b0_0111_000), 1.0);
    assert_eq!(Layout::E4M3.max_finite(), 448.0);
    assert_eq!(Layout::E4M3.inf_code(), None);
    // E5M2: max normal S.11110.11, min normal S.00001.00, max subnormal S.00000.11, min subnormal S.00000.01
    assert_eq!(decode(Layout::E5M2, 0b0_11110_11), 57344.0);
    assert_eq!(decode(Layout::E5M2, 0b0_00001_00), p(-14));
    assert_eq!(decode(Layout::E5M2, 0b0_00000_11), 0.75 * p(-14));
    assert_eq!(decode(Layout::E5M2, 0b0_00000_01), p(-16));
    assert_eq!(decode(Layout::E5M2, 0b0_01111_00), 1.0);
    assert_eq!(Layout::E5M2.max_finite(), 57344.0);
    assert_eq!(decode(Layout::E5M2, 0b0_11111_00), f32::INFINITY);
    assert_eq!(decode(Layout::E5M2, 0b1_11111_00), f32::NEG_INFINITY);
}

#[test]
fn a72_fp8_encode_is_the_nearest_code_ties_to_even() {
    for l in LAYOUTS {
        let t = table(l);
        let mut ties = 0;
        for c in 0..l.max_code() {
            let (Ref::Num(a), Ref::Num(b)) = (t[c as usize], t[c as usize + 1]) else { panic!("{} code {c:#04x}: not a number", l.name()) };
            for (k, x) in [a, (a + b) / 2.0, a + (b - a) * 0.25, a + (b - a) * 0.49, a + (b - a) * 0.51, a + (b - a) * 0.75, b].into_iter().enumerate() {
                let want = nearest(l, x);
                if k == 1 {
                    // the middle: the even one of the two neighbours
                    assert_eq!(want, if c & 1 == 0 { c } else { c + 1 }, "the search itself, {} {c:#04x}", l.name());
                    ties += 1;
                }
                for o in [Overflow::Saturate, Overflow::Strict] {
                    assert_eq!(encode_f64(l, x, o), want, "{} {x} ({o:?}), between codes {c:#04x} and {:#04x}", l.name(), c + 1);
                    assert_eq!(encode_f64(l, -x, o), want | 0x80, "{} -{x} ({o:?})", l.name());
                }
                if k <= 1 || k == 6 {
                    // these points are exact in f32: the f32 entry gives the same
                    assert_eq!(x as f32 as f64, x);
                    assert_eq!(encode(l, x as f32, Overflow::Saturate), want, "{} {x} as f32", l.name());
                }
            }
        }
        assert_eq!(ties, l.max_code() as usize);
    }
    // a few written by hand (E4M3 has steps of 1/8 from 1 to 2, E5M2 of 1/4)
    assert_eq!(decode(Layout::E4M3, encode(Layout::E4M3, 1.0625, Overflow::Saturate)), 1.0, "tie, down to the even mantissa 000");
    assert_eq!(decode(Layout::E4M3, encode(Layout::E4M3, 1.1875, Overflow::Saturate)), 1.25, "tie, up to the even mantissa 010");
    assert_eq!(decode(Layout::E4M3, encode(Layout::E4M3, 1.07, Overflow::Saturate)), 1.125);
    assert_eq!(decode(Layout::E5M2, encode(Layout::E5M2, 1.125, Overflow::Saturate)), 1.0, "tie, down to the even mantissa 00");
    assert_eq!(decode(Layout::E5M2, encode(Layout::E5M2, 1.375, Overflow::Saturate)), 1.5, "tie, up to the even mantissa 10");
    assert_eq!(decode(Layout::E5M2, encode(Layout::E5M2, -1.2, Overflow::Saturate)), -1.25);
}

#[test]
fn a72_fp8_every_code_survives_a_round_trip() {
    for l in LAYOUTS {
        let t = table(l);
        for c in 0..=255u8 {
            match t[c as usize] {
                Ref::Nan => {}
                Ref::Inf => {
                    assert_eq!(encode(l, decode(l, c), Overflow::Strict), c, "{} {c:#04x}", l.name());
                    assert_eq!(encode(l, decode(l, c), Overflow::Saturate), (c & 0x80) | l.max_code(), "{} {c:#04x}", l.name());
                }
                Ref::Num(_) => {
                    for o in [Overflow::Saturate, Overflow::Strict] {
                        assert_eq!(encode(l, decode(l, c), o), c, "{} {c:#04x} ({o:?})", l.name());
                    }
                }
            }
        }
    }
}

#[test]
fn a72_fp8_small_values_and_the_sign_of_zero() {
    for l in LAYOUTS {
        let min = decode(l, 1) as f64; // the smallest subnormal
        for o in [Overflow::Saturate, Overflow::Strict] {
            assert_eq!(encode(l, 0.0, o), 0x00, "{}", l.name());
            assert_eq!(encode(l, -0.0, o), 0x80, "{}: -0 stays -0", l.name());
            assert_eq!(encode_f64(l, min / 2.0, o), 0x00, "{}: half of the smallest value is a tie, to the even code 0", l.name());
            assert_eq!(encode_f64(l, min * 0.51, o), 0x01, "{}", l.name());
            assert_eq!(encode_f64(l, min * 1.5, o), 0x02, "{}: a tie between codes 1 and 2", l.name());
            assert_eq!(encode(l, f32::MIN_POSITIVE, o), 0x00, "{}", l.name());
            assert_eq!(encode(l, f32::from_bits(1), o), 0x00, "{}: the smallest f32 subnormal", l.name());
            assert_eq!(encode(l, -1e-30, o), 0x80, "{}: a tiny negative value keeps its sign", l.name());
            assert_eq!(encode_f64(l, 5e-324, o), 0x00, "{}: the smallest f64 subnormal", l.name());
        }
        assert_eq!(decode(l, 0x80).to_bits(), (-0.0f32).to_bits(), "{}", l.name());
        assert_eq!(decode(l, 0x00).to_bits(), 0.0f32.to_bits(), "{}", l.name());
    }
}

#[test]
fn a72_fp8_saturation_and_the_strict_conversion() {
    use Overflow::{Saturate, Strict};
    let (a, b) = (Layout::E4M3, Layout::E5M2);
    // E4M3: the largest value is 448 (mantissa 110); the next step would be 480, so 464 is a tie that goes DOWN to the even 448
    for o in [Saturate, Strict] {
        assert_eq!(encode(a, 448.0, o), 0x7E);
        assert_eq!(encode(a, 463.9, o), 0x7E);
        assert_eq!(encode(a, 464.0, o), 0x7E, "[x] is 448: it still fits");
        assert_eq!(encode(a, -464.0, o), 0xFE);
    }
    for x in [464.5f32, 465.0, 480.0, 1e30, f32::MAX, f32::INFINITY] {
        assert_eq!(encode(a, x, Saturate), 0x7E, "E4M3 {x} saturates");
        assert_eq!(encode(a, -x, Saturate), 0xFE, "E4M3 -{x} saturates");
        assert!(decode(a, encode(a, x, Strict)).is_nan(), "E4M3 {x} without saturation is a NaN (the layout has no infinity)");
        assert!(decode(a, encode(a, -x, Strict)).is_nan(), "E4M3 -{x} without saturation is a NaN");
    }
    // E5M2: the largest value is 57344 (mantissa 11); the next step is 65536, so 61440 is a tie that goes UP, out of the range
    for o in [Saturate, Strict] {
        assert_eq!(encode(b, 57344.0, o), 0x7B);
        assert_eq!(encode(b, 61439.0, o), 0x7B);
        assert_eq!(encode(b, -61439.0, o), 0xFB);
    }
    for x in [61440.0f32, 65536.0, 1e30, f32::MAX, f32::INFINITY] {
        assert_eq!(encode(b, x, Saturate), 0x7B, "E5M2 {x} saturates");
        assert_eq!(encode(b, -x, Saturate), 0xFB, "E5M2 -{x} saturates");
        assert_eq!(encode(b, x, Strict), 0x7C, "E5M2 {x} without saturation is the infinity");
        assert_eq!(encode(b, -x, Strict), 0xFC, "E5M2 -{x} without saturation is the negative infinity");
    }
    assert_eq!(encode_f64(b, 1e300, Saturate), 0x7B);
    assert_eq!(encode_f64(a, -1e300, Saturate), 0xFE);
}

#[test]
fn a72_fp8_a_nan_stays_a_nan() {
    for l in LAYOUTS {
        for o in [Overflow::Saturate, Overflow::Strict] {
            for x in [f32::NAN, -f32::NAN] {
                let c = encode(l, x, o);
                assert!(decode(l, c).is_nan(), "{} ({o:?}): code {c:#04x} is not a NaN", l.name());
                assert_eq!(c & 0x7F, 0x7F, "{}: the all-ones pattern", l.name());
            }
        }
    }
    assert!(table(Layout::E5M2)[0x7C] == Ref::Inf && table(Layout::E5M2)[0x7F] == Ref::Nan);
}

fn close(got: Option<f64>, want: f64) -> bool {
    got.is_some_and(|g| (g - want).abs() <= 1e-12 * want.abs().max(1e-300))
}

/// 448 is the largest weight, so the scale of E4M3 is 1 and the one of E5M2 is 128 (a power of two: nothing else changes).
const KNOWN: [f32; 5] = [448.0, 1.0, 1.0625, 1.125, 3.0];
const KNOWN_REF2: f64 = 448.0 * 448.0 + 1.0 + 1.0625 * 1.0625 + 1.125 * 1.125 + 9.0;
/// E4M3 (steps of 1/8 at 1): only 1.0625 moves, to 1.0.
const KNOWN_E4: f64 = 0.0625 * 0.0625;
/// E5M2 (steps of 1/4 at 1): 1.0625 moves to 1.0 and 1.125, a tie, to 1.0.
const KNOWN_E5: f64 = 0.0625 * 0.0625 + 0.125 * 0.125;

#[test]
fn a72_fp8_the_error_of_weights_with_a_known_answer() {
    assert_eq!(amax(&KNOWN), 448.0);
    assert_eq!(amax(&[-3.0, 2.0, f32::NAN, f32::INFINITY]), 3.0);
    let (s4, s5) = (fp8_sums(Layout::E4M3, &KNOWN, 448.0), fp8_sums(Layout::E5M2, &KNOWN, 448.0));
    assert_eq!((s4.n, s5.n), (5, 5));
    assert_eq!(s4.ref2, KNOWN_REF2);
    assert_eq!((s4.err2, s5.err2), (KNOWN_E4, KNOWN_E5));
    assert!(close(rel(&s4), (KNOWN_E4 / KNOWN_REF2).sqrt()), "E4M3: {:?}", rel(&s4));
    assert!(close(rel(&s5), (KNOWN_E5 / KNOWN_REF2).sqrt()), "E5M2: {:?}", rel(&s5));
    // small weights: with the scale of the tensor (2^20 and 2^27 here) every one is exact; without it they would all become zero
    let p = 2f32.powi(-12);
    let tiny = [1.75 * p, p, -1.5 * p];
    for l in LAYOUTS {
        let s = fp8_sums(l, &tiny, amax(&tiny));
        assert_eq!(rel(&s), Some(0.0), "{}: exact after the scale", l.name());
    }
    // nothing to compare with, and weights that are not numbers
    assert_eq!(rel(&fp8_sums(Layout::E4M3, &[0.0, 0.0], 0.0)), None);
    assert_eq!(fp8_sums(Layout::E4M3, &[f32::NAN, 1.0, f32::INFINITY], 1.0).n, 1);
}

#[test]
fn a72_fp8_which_rows_are_read() {
    let lim = Limits::page();
    assert_eq!(sample_rows(30, 1024, &lim), vec![(0, 30)], "a small tensor is read whole");
    assert_eq!(sample_rows(36, 1024, &lim), vec![(0, 36)]);
    assert_eq!(sample_rows(1000, 1024, &lim), vec![(333, 12), (666, 12)]);
    assert_eq!(sample_rows(1000, 8192, &lim), vec![(333, 4), (666, 4)], "long rows: fewer of them");
    assert_eq!(sample_rows(1000, 1_000_000, &lim), vec![(333, 1), (666, 1)], "never less than one row");
    assert_eq!(sample_rows(37, 1024, &lim), vec![(12, 12), (24, 12)], "the two runs do not overlap");
    assert_eq!(sample_rows(1, 4, &lim), vec![(0, 1)]);
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Four tensors the builder accepts and one of a type the engine does not know.
fn small_file() -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    // F32, 2 rows of the weights with the known answer
    b.add_tensor("blk.0.w", &[5, 2], Dtype::F32, &f32_bytes(&[KNOWN, KNOWN].concat())).unwrap();
    // F16, 3 rows of 448, 224, 112, 56 (0x5F00, 0x5B00, 0x5700, 0x5300): exact in both layouts
    let half: Vec<u8> = (0..3).flat_map(|_| [0x5F00u16, 0x5B00, 0x5700, 0x5300]).flat_map(|h| h.to_le_bytes()).collect();
    b.add_tensor("blk.0.exact", &[4, 3], Dtype::F16, &half).unwrap();
    // Q8_0, 2 rows of one block: the scale 1.0 as f16 (0x3C00) and 32 weights of 16
    let mut q8 = Vec::new();
    for _ in 0..2 {
        q8.extend_from_slice(&0x3C00u16.to_le_bytes());
        q8.extend_from_slice(&[16u8; 32]);
    }
    b.add_tensor("blk.0.q", &[32, 2], Dtype::Q8_0, &q8).unwrap();
    // one dimension: not a weight matrix
    b.add_tensor("norm.weight", &[8], Dtype::F32, &f32_bytes(&[1.0; 8])).unwrap();
    let mut g = b.finish();
    g.tensors.insert("odd".to_string(), TensorInfo { dims: vec![4, 4], ggml_type: 999, offset: 0 });
    g
}

#[test]
fn a72_fp8_the_scan_of_a_small_file() {
    let g = small_file();
    let r = measure::measure(&g, &Limits::page(), &AtomicBool::new(false)).expect("not cancelled");
    assert_eq!((r.tensors, r.measured, r.skipped, r.partial), (5, 3, 1, false));
    assert_eq!(r.elements, 10 + 12 + 64 + 8);
    assert_eq!(r.file_bytes, 40 + 24 + 68 + 32);
    assert_eq!(r.fp8_bytes, (10 + 4) + (12 + 4) + (64 + 4) + 32, "one byte per weight and a scale per matrix; the other tensors as they are");
    // the rows, the largest first
    let names: Vec<&str> = r.rows.iter().map(|x| x.format).collect();
    assert_eq!(names, vec!["F32", "Q8_0", "F16"]);
    let (f32r, q8r, f16r) = (&r.rows[0], &r.rows[1], &r.rows[2]);
    assert_eq!((f32r.tensors, f32r.elements, f32r.bytes, f32r.fp8_bytes), (2, 18, 72, 14 + 32));
    assert_eq!((q8r.tensors, q8r.elements, q8r.bytes, q8r.fp8_bytes), (1, 64, 68, 68));
    assert_eq!((f16r.tensors, f16r.elements, f16r.bytes, f16r.fp8_bytes), (1, 12, 24, 16));
    // what each row was compared with
    assert_eq!((f32r.reference(), f16r.reference()), ("file", "file"));
    assert_eq!(q8r.reference(), "dequantized", "a quantized tensor has no floating-point original in the file");
    // the errors: the F32 matrix has the known answer, the other two are exact
    let (e4, e5) = ((KNOWN_E4 / KNOWN_REF2).sqrt(), (KNOWN_E5 / KNOWN_REF2).sqrt());
    assert!(close(f32r.e4m3(), e4) && close(f32r.e5m2(), e5), "{:?} {:?}", f32r.e4m3(), f32r.e5m2());
    assert_eq!((q8r.e4m3(), q8r.e5m2(), f16r.e4m3(), f16r.e5m2()), (Some(0.0), Some(0.0), Some(0.0), Some(0.0)));
    assert_eq!(r.worst.as_ref().map(|w| w.0.as_str()), Some("blk.0.w"));
    assert!(close(r.worst.as_ref().map(|w| w.1), e4) && close(r.worst.as_ref().map(|w| w.2), e5));
    // the whole file: the changes and the weights of every tensor pooled (each tensor counts by its size), not a mean of the three
    let exact = 3.0 * (448.0f64 * 448.0 + 224.0 * 224.0 + 112.0 * 112.0 + 56.0 * 56.0);
    let q = 64.0 * 16.0 * 16.0;
    let ref2 = 2.0 * KNOWN_REF2 + exact + q;
    assert!(close(r.e4m3, (2.0 * KNOWN_E4 / ref2).sqrt()), "{:?}", r.e4m3);
    assert!(close(r.e5m2, (2.0 * KNOWN_E5 / ref2).sqrt()), "{:?}", r.e5m2);

    // the JSON of the route: the names the page reads
    let v = measure::to_json("m.gguf", &r);
    let keys = |x: &serde_json::Value| x.as_object().map(|o| o.keys().cloned().collect::<std::collections::BTreeSet<_>>()).unwrap_or_default();
    let set = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<std::collections::BTreeSet<_>>();
    assert_eq!(keys(&v), set(&["available", "model", "tensors", "measured", "skipped", "partial", "ms", "elements", "file_bytes", "bpw", "fp8_bytes", "e4m3", "e5m2", "worst", "sample", "rows"]));
    assert_eq!(keys(&v["rows"][0]), set(&["format", "reference", "tensors", "elements", "bytes", "bpw", "fp8_bytes", "e4m3", "e5m2"]));
    assert_eq!(keys(&v["worst"]), set(&["name", "e4m3", "e5m2"]));
    assert_eq!(v["available"], true);
    assert_eq!(v["model"], "m.gguf");
    assert_eq!(v["file_bytes"], 164);
    assert_eq!(v["fp8_bytes"], 130);
    assert_eq!(v["rows"][1]["format"], "Q8_0");
    assert_eq!(v["rows"][1]["reference"], "dequantized");
    assert_eq!(v["rows"][1]["bpw"], 8.5);
    assert_eq!(v["rows"][0]["bpw"], 32.0);
    assert_eq!(v["sample"]["runs"], 2);
    assert_eq!(v["sample"]["rows"], 12);
    assert!(close(v["bpw"].as_f64(), 164.0 * 8.0 / 94.0));
    assert_eq!(measure::unavailable("busy"), serde_json::json!({ "available": false, "reason": "busy" }));
}

#[test]
fn a72_fp8_the_scan_can_be_cancelled_and_has_a_time_limit() {
    let g = small_file();
    assert!(measure::measure(&g, &Limits::page(), &AtomicBool::new(true)).is_none(), "cancelled before the first tensor");
    // no time at all: the sizes are complete (they come from the header), the errors are missing, and the answer says so
    let none = Limits { time: Duration::ZERO, ..Limits::page() };
    let r = measure::measure(&g, &none, &AtomicBool::new(false)).expect("not cancelled");
    assert!(r.partial);
    assert_eq!((r.measured, r.file_bytes, r.fp8_bytes), (0, 164, 130));
    assert_eq!((r.e4m3, r.e5m2), (None, None));
    assert_eq!(measure::to_json("m.gguf", &r)["e4m3"], serde_json::Value::Null);
}

#[test]
fn a72_fp8_a_tensor_outside_the_file_is_skipped_not_read() {
    let mut g = small_file();
    let len = g.mmap.len();
    g.tensors.insert("beyond".to_string(), TensorInfo { dims: vec![4, 4], ggml_type: Dtype::F32.ggml_id(), offset: len - 8 });
    g.tensors.insert("huge".to_string(), TensorInfo { dims: vec![usize::MAX / 2, 16], ggml_type: Dtype::F32.ggml_id(), offset: 0 });
    g.tensors.insert("ragged".to_string(), TensorInfo { dims: vec![33, 2], ggml_type: Dtype::Q8_0.ggml_id(), offset: 0 });
    let r = measure::measure(&g, &Limits::page(), &AtomicBool::new(false)).expect("not cancelled");
    assert_eq!((r.tensors, r.measured, r.skipped), (8, 3, 4));
    assert_eq!(r.file_bytes, 164);
}

#[test]
fn a72_fp8_the_route_is_for_the_owner_only_and_a_missing_file_fails_cleanly() {
    assert_eq!(crate::lan::route_row("/api/lowprec/model"), Some(crate::lan::RouteClass::Manage));
    assert_eq!(crate::lan::route_row("/api/lowprec"), Some(crate::lan::RouteClass::Manage));
    let v = super::api::scan(std::path::Path::new("a72-no-such-file.gguf"), &Limits::page(), &AtomicBool::new(false));
    assert_eq!(v, measure::unavailable("failed"));
    assert!(super::api::key_of(std::path::Path::new("a72-no-such-file.gguf")).is_none());
}

/// A real file: `BURITI_TEST_MODEL=<file.gguf>` and run this test alone with `--ignored --nocapture`. It reads a sample of the weights
/// and does not run the model. It prints the JSON of the route and the time; the bounds are loose on purpose (E4M3 has 3 mantissa bits:
/// a change of a few percent is expected, and E5M2, with 2, changes more).
#[test]
#[ignore]
fn a72_fp8_real_file() {
    let Ok(path) = std::env::var("BURITI_TEST_MODEL") else {
        eprintln!("BURITI_TEST_MODEL is not set: nothing measured");
        return;
    };
    let t0 = std::time::Instant::now();
    let v = super::api::scan(std::path::Path::new(&path), &Limits::page(), &AtomicBool::new(false));
    println!("{}", serde_json::to_string_pretty(&v).unwrap());
    println!("wall time: {} ms (the first scan of a file that is not in the page cache includes the disk)", t0.elapsed().as_millis());
    assert_eq!(v["available"], true, "{v}");
    let (a, b) = (v["e4m3"].as_f64().expect("e4m3"), v["e5m2"].as_f64().expect("e5m2"));
    assert!(a > 0.0 && a < 0.2, "E4M3 {a}");
    assert!(b > a && b < 0.4, "E5M2 {b} against E4M3 {a}");
    assert!(v["measured"].as_u64().unwrap() > 0);
}
