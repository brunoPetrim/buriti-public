//! FP8 in software: the two 8-bit floating-point layouts E4M3 and E5M2, encode (round to nearest, ties to even) and decode.
//!
//! This is a conversion for MEASURING what the format would do to the weights of a model (`measure.rs`). It is not a kernel: nothing
//! in the engine computes in FP8, and no processor the project targets has FP8 arithmetic.
//!
//! Sources (read over the network on 2026-12-29; the bit layout below was written from them, not from memory):
//! * ONNX, "Float stored in 8 bits", file `docs/docsgen/source/technical/float8.md` at tag `v1.17.0` of github.com/onnx/onnx:
//!   section "E4M3FN and E5M2" (the tables "Float8 types" and "Float8 types values") and section "Cast" (the two tables, with and without
//!   saturation). The ONNX names of the two layouts here are `E4M3FN` and `E5M2`.
//! * Micikevicius et al., "FP8 Formats for Deep Learning", arXiv:2209.05433, Table 1 "Details of FP8 Binary Formats" and sections 2 and 3.1.
//!
//! What the two documents define, with `S` the sign bit and the remaining 7 bits split into exponent and mantissa:
//!
//! | | E4M3 | E5M2 |
//! |---|---|---|
//! | exponent bias | 7 | 15 |
//! | infinities | none | `S.11111.00` |
//! | NaN | `S.1111.111` | `S.11111.{01,10,11}` |
//! | zeros | `S.0000.000` | `S.00000.00` |
//! | largest finite | `S.1111.110` = 1.75 * 2^8 = 448 | `S.11110.11` = 1.75 * 2^15 = 57344 |
//! | smallest normal | `S.0001.000` = 2^-6 | `S.00001.00` = 2^-14 |
//! | largest subnormal | `S.0000.111` = 0.875 * 2^-6 | `S.00000.11` = 0.75 * 2^-14 |
//! | smallest subnormal | `S.0000.001` = 2^-9 | `S.00000.01` = 2^-16 |
//!
//! Value of a code (ONNX, "Float8 types values"): exponent field `e` not zero: `(-1)^S * 2^(e - bias) * (1 + m / 2^M)`; exponent field
//! zero: `(-1)^S * 2^(1 - bias) * (m / 2^M)`, with `m` the mantissa field and `M` its width (3 or 2). E4M3 is NOT the IEEE rule: its
//! top exponent holds ordinary numbers except for the single mantissa pattern `111` (the paper, section 3.1: "Infinities are not
//! represented" and "we retain only one mantissa bit-pattern for NaNs").
//!
//! Conversion to FP8 (ONNX, "Cast"): the nearest FP8 value, ties to even ("RNE"), and two ways to treat what does not fit:
//! * `Overflow::Saturate` (the first table): `[x] > FLT_MAX` gives `FLT_MAX`, `Inf` gives `FLT_MAX`, with the sign kept; `-0` stays `-0`;
//! * `Overflow::Strict` (the second table): `[x] > FLT_MAX` and `Inf` give NaN in E4M3 and `Inf` in E5M2.
//! `[x]` is x rounded to the mantissa width, so a value a little above the largest finite one still rounds down to it.
//!
//! Choices this file makes where the documents leave room (stated, not hidden): a NaN is written as `S.1111.111` / `S.11111.11` with the
//! sign of the input (E5M2 has three NaN mantissas; the all-ones one is used); in the saturating table ONNX lists only "NaN -> NaN".

use super::plant;

/// One of the two layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// 1 sign bit, 4 exponent bits, 3 mantissa bits (ONNX `E4M3FN`).
    E4M3,
    /// 1 sign bit, 5 exponent bits, 2 mantissa bits (ONNX `E5M2`).
    E5M2,
}

/// What a value outside the range becomes (ONNX "Cast", the two tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overflow {
    Saturate,
    Strict,
}

pub const LAYOUTS: [Layout; 2] = [Layout::E4M3, Layout::E5M2];

impl Layout {
    pub fn name(self) -> &'static str {
        match self {
            Layout::E4M3 => "E4M3",
            Layout::E5M2 => "E5M2",
        }
    }

    /// Width of the mantissa field.
    #[inline(always)]
    pub fn mbits(self) -> u32 {
        match self {
            Layout::E4M3 => 3,
            Layout::E5M2 => 2,
        }
    }

    /// The exponent bias ("Float8 types", row "Exponent bias").
    #[inline(always)]
    pub fn bias(self) -> i32 {
        match self {
            Layout::E4M3 => {
                if plant(1) {
                    8
                } else {
                    7
                }
            }
            Layout::E5M2 => {
                if plant(2) {
                    16
                } else {
                    15
                }
            }
        }
    }

    /// The code of the largest finite positive value: `0.1111.110` and `0.11110.11`.
    #[inline(always)]
    pub fn max_code(self) -> u8 {
        match self {
            Layout::E4M3 => 0x7E,
            Layout::E5M2 => 0x7B,
        }
    }

    /// The largest finite value: 448 and 57344.
    pub fn max_finite(self) -> f32 {
        decode(self, self.max_code())
    }

    /// The code written for a positive NaN.
    #[inline(always)]
    pub fn nan_code(self) -> u8 {
        0x7F
    }

    /// The code of positive infinity, for the layout that has one (`0.11111.00`).
    #[inline(always)]
    pub fn inf_code(self) -> Option<u8> {
        match self {
            Layout::E4M3 => None,
            Layout::E5M2 => Some(0x7C),
        }
    }
}

/// 2^k as f32, exact, for the normal range.
#[inline(always)]
fn pow2_f32(k: i32) -> f32 {
    debug_assert!((-126..=127).contains(&k));
    f32::from_bits(((k + 127) as u32) << 23)
}

/// 2^k as f64, exact, for the normal range.
#[inline(always)]
fn pow2_f64(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The value of a code. Exact: every FP8 value is an f32. A NaN code gives a NaN (negative for the codes with the sign bit).
pub fn decode(l: Layout, code: u8) -> f32 {
    let m = l.mbits();
    let e = ((code & 0x7F) >> m) as i32;
    let f = (code & ((1u8 << m) - 1)) as i32;
    let top = (1i32 << (7 - m)) - 1;
    let mag = if e == top && special(l, f) {
        match l {
            // E4M3: the only special pattern is the all-ones mantissa, a NaN (plant 7 reads the top exponent like IEEE)
            Layout::E4M3 => {
                if plant(7) && f == 0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
            Layout::E5M2 => {
                if f == 0 {
                    f32::INFINITY
                } else {
                    f32::NAN
                }
            }
        }
    } else if e == 0 && !plant(9) {
        // exponent field zero: 2^(1 - bias) * (f / 2^M)
        f as f32 * pow2_f32(1 - l.bias() - m as i32)
    } else {
        // 2^(e - bias) * (1 + f / 2^M)
        ((1i32 << m) + f) as f32 * pow2_f32(e - l.bias() - m as i32)
    };
    if code & 0x80 != 0 {
        -mag
    } else {
        mag
    }
}

/// Is `S.<top exponent>.f` a special value (not an ordinary number)?
#[inline(always)]
fn special(l: Layout, f: i32) -> bool {
    match l {
        Layout::E4M3 => f == 7 || plant(7),
        Layout::E5M2 => true,
    }
}

/// The FP8 code nearest to `x` (ties to even).
#[inline]
pub fn encode(l: Layout, x: f32, o: Overflow) -> u8 {
    encode_f64(l, x as f64, o)
}

/// Like `encode`, from an f64 (the measurement multiplies a weight by the scale of its tensor in f64 first, so that the product is
/// rounded once, here, and not twice).
pub fn encode_f64(l: Layout, x: f64, o: Overflow) -> u8 {
    let sign: u8 = if x.is_sign_negative() { 0x80 } else { 0 };
    if x.is_nan() {
        // plant 8 writes the infinity pattern of E5M2 for a NaN
        return sign | if plant(8) && l == Layout::E5M2 { 0x7C } else { l.nan_code() };
    }
    let a = x.abs();
    if a == 0.0 {
        // "-0 -> -0" (plant 6 drops the sign of zero)
        return if plant(6) { 0 } else { sign };
    }
    let over = |o: Overflow| -> u8 {
        match o {
            Overflow::Saturate => sign | l.max_code(),
            Overflow::Strict => sign | l.inf_code().unwrap_or(l.nan_code()),
        }
    };
    if a.is_infinite() {
        return over(o);
    }
    let m = l.mbits() as i32;
    let bias = l.bias();
    let emin = 1 - bias; // the exponent of the smallest normal binade, which the subnormals share
    // floor(log2(a)) from the bits (an f64 subnormal reads as -1023 and is lifted to `emin` like every small value)
    let mut e = ((((a.to_bits() >> 52) & 0x7FF) as i32) - 1023).max(emin);
    // the spacing of the FP8 values in this binade is 2^(e - M); n = a / spacing is exact (a division by a power of two)
    let n = a / pow2_f64(e - m);
    let fl = n.floor();
    let frac = n - fl;
    let mut r = fl as u64; // 0 ..= 2^(M+1) - 1
    let up = if plant(4) {
        false // truncation
    } else if plant(3) {
        frac >= 0.5 // ties away from zero
    } else {
        frac > 0.5 || (frac == 0.5 && (r & 1) == 1)
    };
    if up {
        r += 1;
    }
    if r == 1u64 << (m + 1) {
        // rounded up into the next binade
        r = 1u64 << m;
        e += 1;
    }
    // below 2^M only in the lowest binade: a subnormal (exponent field 0) or zero
    let (field, mant) = if r < (1u64 << m) { (0i64, r as i64) } else { ((e + bias) as i64, (r - (1u64 << m)) as i64) };
    let code = (field << m) | mant; // positive finite codes are ordered like their values
    if code > l.max_code() as i64 {
        // plant 5: the saturating conversion does not saturate
        return over(if plant(5) { Overflow::Strict } else { o });
    }
    sign | code as u8
}

/// `x` after a trip through FP8 with the scale `s` (`code = encode(x * s)`, value = `decode(code) / s`), in f64.
#[inline]
pub fn round_trip(l: Layout, x: f32, s: f64) -> f64 {
    decode(l, encode_f64(l, x as f64 * s, Overflow::Saturate)) as f64 / s
}
