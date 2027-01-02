//! The low-bit weight formats of llama.cpp b13683: `Q1_0` (ggml type 41), `Q2_0` (42) and `PTQ1_0` (143, ternary, group 128), and the older
//! ternary formats `TQ1_0` (34) and `TQ2_0` (35), blocks of 256 (their own section below).
//! Format layout from llama.cpp (ggml-common.h, ggml-quants.c, ggml-cpu/quants.c), MIT licence; the semantics are re-written
//! here in Rust, no code is copied.
//!
//! Blocks (all little endian; `d` is an f16 scale):
//! - `Q1_0`: 128 weights, 18 bytes: `d` (bytes 0..2), `qs[16]` (bytes 2..18). Weight `j` is bit `j % 8` of `qs[j / 8]`;
//!   a set bit means `+d`, a clear bit `-d`.
//! - `Q2_0`: 64 weights, 18 bytes: `d` (bytes 0..2), `qs[16]` (bytes 2..18). Weight `j` is the 2-bit code
//!   `(qs[j / 4] >> (2 * (j % 4))) & 3`; the value is `(code - 1) * d`, so codes 0, 1, 2, 3 mean -d, 0, +d, +2d (the quantizer
//!   of ggml never writes 3, but the dot product of ggml reads it, so this engine does too).
//! - `PTQ1_0`: 128 trits, 28 bytes: `qs[24]`, `qh[2]`, `d`. Every byte of `qs` and `qh` holds FIVE (qs) or FOUR (qh) trits in
//!   base 3, stored as a fraction of 256 (a "ceiling division by 243"): trit `n` of a byte `b` is
//!   `((b * 3^n mod 256) * 3) >> 8` (0, 1, 2 for -1, 0, +1). The trits of `qs` are not in element order: `qs` is cut into stages of
//!   32, 16 and 8 bytes (only whole stages that still fit, so 16 + 8 here), and a stage of `c` bytes at `j` gives the elements
//!   `n * c + m` (trit `n` of byte `j + m`) of its own run of `5 * c` elements; then `qh[h]` trit `n` is element `120 + 2 * n + h`.
//!
//! - `PQ2_0` (142, only in the PrismML fork of llama.cpp, branch `prism`, `ggml-common.h` `block_pq2_0`): 128 weights, 34 bytes: `d`, `qs[32]`; the codes of
//!   `Q2_0`, one scale for 128 weights.
//!
//! The position of `d` was an assumption when this module was written; it is now checked on real files: the `Q2_0`, `PQ2_0` and `PTQ1_0` files of Ternary
//! Bonsai 2 2B hold the same weights, and read with these layouts they are equal (a70, 755 rows of 151 tensors). `Q1_0` and `Q2_0` were
//! taken to start with `d` (as `Q4_0`, `Q8_0`) and `PTQ1_0` to end with it (as `TQ1_0`: `qs`, `qh`, `d`). The three offsets are
//! the constants `*_D` below and the ignored test `real_file_layout_sanity` of `lowbit_tests.rs` checks them against a real file.
//!
//! (`TQ1_0` and `TQ2_0` multiply with a 16-bit activation since a77: their section below. What follows is about the other formats.)
//! The activation of all three formats is the same int8 `Act` with blocks of 32 as `Q8_0` (the `vec_dot_type` of ggml is Q8_0),
//! so one block of weights covers 4 (`Q1_0`, `PTQ1_0`) or 2 (`Q2_0`) activation blocks. The weights of a block are decoded once into
//! int8 values (`decode`, shared by the float and the integer path) and the `N` activations of a call (1, 4 or 8) are multiplied
//! against that one decode, group of 32 by group of 32, with ONE float accumulator per activation and the SAME order of float
//! operations for every `N`: the results of 1, 4 and 8 activations are bit-identical by construction. The integer part of a group is
//! exact (at most 32 * 2 * 127 per group), so the AVX2 kernels of `lowbit_avx2.rs` (same order of float operations) give the same bits.
//! The formats are never repacked.

use super::{gguf::Dtype, kernels::Act, quant::f16_to_f32};

#[cfg(target_arch = "x86_64")]
#[path = "lowbit_avx2.rs"]
mod avx2;

const KQ1: u8 = 0;
const KQ2: u8 = 1;
const KPTQ: u8 = 2;
const KPQ2: u8 = 3;

/// Byte offset of the f16 scale and of the quants in a block.
const Q1_D: usize = 0;
const Q1_QS: usize = 2;
const Q2_D: usize = 0;
const Q2_QS: usize = 2;
const PTQ_D: usize = 26;
const PTQ_QS: usize = 0;
const PTQ_QH: usize = 24;

/// 3^n as the u8 the C code multiplies with (243 is the largest power below 256).
const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];

#[inline(always)]
pub(super) fn is_lowbit(d: Dtype) -> bool {
    matches!(d, Dtype::Q1_0 | Dtype::Q2_0 | Dtype::PTQ1_0 | Dtype::PQ2_0 | Dtype::TQ1_0 | Dtype::TQ2_0)
}

/// Activation block size of the format (the `Act` of Q8_0: blocks of 32); planted tests may break it.
pub(super) fn act_block(d: Dtype) -> usize {
    let wrong = match d {
        Dtype::Q2_0 => plant_q2(8),
        Dtype::Q1_0 => plant_q1(7),
        Dtype::PQ2_0 | Dtype::TQ1_0 | Dtype::TQ2_0 => false,
        _ => plant_ptq(9),
    };
    if wrong {
        256
    } else {
        32
    }
}

// ---- test plants: ids 1..n per family, read once per process from BURITI_PLANT_A46_Q2 / _Q1 / _PTQ (always false outside tests) ----

#[allow(unused_variables)]
fn plant_q2(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A46_Q2").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

#[allow(unused_variables)]
fn plant_q1(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A46_Q1").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

#[allow(unused_variables)]
fn plant_ptq(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A46_PTQ").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// (weights per block, bytes per block) of a format, as `Dtype::block`.
#[inline(always)]
const fn dims<const K: u8>() -> (usize, usize) {
    match K {
        KQ1 => (128, 18),
        KQ2 => (64, 18),
        KPQ2 => (128, 34),
        _ => (128, 28),
    }
}

/// The f16 scale of a block.
#[inline(always)]
fn scale<const K: u8>(blk: &[u8]) -> f32 {
    let off = match K {
        KQ1 => {
            if plant_q1(3) {
                16
            } else {
                Q1_D
            }
        }
        KQ2 => {
            if plant_q2(3) {
                16
            } else {
                Q2_D
            }
        }
        // planted 12: the scale read from the end of the block
        KPQ2 => {
            if super::hadamard::plant() == 12 {
                32
            } else {
                Q2_D
            }
        }
        _ => {
            if plant_ptq(5) {
                0
            } else {
                PTQ_D
            }
        }
    };
    f16_to_f32(u16::from_le_bytes([blk[off], blk[off + 1]]))
}

/// One trit byte-fraction to -1, 0 or +1: `((v * 3) >> 8) - 1`.
#[inline(always)]
fn trit(v: u32) -> i8 {
    let xi = ((v * 3) >> 8) as i8;
    if plant_ptq(4) {
        xi
    } else {
        xi - 1
    }
}

/// The weights of one block in element order as small integers: -1/+1 (Q1_0), -1..2 (Q2_0, PQ2_0), -1/0/+1 (PTQ1_0). Only the first
/// `dims::<K>().0` entries are written.
#[inline(always)]
fn decode<const K: u8>(blk: &[u8], out: &mut [i8; 128]) {
    match K {
        KQ1 => {
            let qs = &blk[Q1_QS..Q1_QS + 16];
            let (inv, msb) = (plant_q1(1), plant_q1(2));
            for b in 0..16 {
                let byte = qs[b];
                for c in 0..8 {
                    let sh = if msb { 7 - c } else { c };
                    let set = (byte >> sh) & 1 == 1;
                    out[b * 8 + c] = if set != inv { 1 } else { -1 };
                }
            }
        }
        KQ2 => {
            let qs = &blk[Q2_QS..Q2_QS + 16];
            let (raw, rev) = (plant_q2(1), plant_q2(2));
            for b in 0..16 {
                let byte = qs[b];
                for c in 0..4 {
                    let sh = if rev { 2 * (3 - c) } else { 2 * c };
                    let code = ((byte >> sh) & 3) as i8;
                    out[b * 4 + c] = if raw { code } else { code - 1 };
                }
            }
        }
        KPQ2 => {
            for (o, byte) in out.chunks_exact_mut(4).zip(&blk[Q2_QS..Q2_QS + 32]) {
                for (c, v) in o.iter_mut().enumerate() {
                    *v = ((byte >> (2 * c)) & 3) as i8 - 1;
                }
            }
        }
        _ => {
            let qs = &blk[PTQ_QS..PTQ_QS + 24];
            let qh = &blk[PTQ_QH..PTQ_QH + 2];
            let stages: [usize; 3] = if plant_ptq(2) { [32, 8, 16] } else { [32, 16, 8] };
            let untruncated = plant_ptq(1);
            // a trit of a byte: the C code multiplies in u8 (wrapping); the planted defect keeps the carry
            let mul = |b: u8, n: usize| -> u32 {
                if untruncated {
                    b as u32 * POW3[n] as u32
                } else {
                    b.wrapping_mul(POW3[n]) as u32
                }
            };
            let mut o = 0;
            let mut j = 0;
            for c in stages {
                while j + c <= qs.len() {
                    for n in 0..5 {
                        for m in 0..c {
                            out[o] = trit(mul(qs[j + m], n));
                            o += 1;
                        }
                    }
                    j += c;
                }
            }
            if plant_ptq(3) {
                for h in 0..2 {
                    for n in 0..4 {
                        out[o] = trit(mul(qh[h], n));
                        o += 1;
                    }
                }
            } else {
                for n in 0..4 {
                    for h in 0..2 {
                        out[o] = trit(mul(qh[h], n));
                        o += 1;
                    }
                }
            }
            debug_assert_eq!(o, 128);
        }
    }
}


// ---- TQ1_0 and TQ2_0 (ggml types 34 and 35): ternary weights in blocks of 256 ----
//
// Layout from llama.cpp b13683 (ggml-common.h `block_tq1_0`, `block_tq2_0`; ggml-quants.c `dequantize_row_tq1_0`, `dequantize_row_tq2_0`), MIT
// licence; the semantics are re-written here, no code is copied.
// - `TQ2_0`: 256 weights, 66 bytes: `qs[64]`, then the f16 scale `d`. The block is two halves of 32 bytes; in half `h` the element
//   `h * 128 + l * 32 + m` is the 2-bit code `(qs[h * 32 + m] >> (2 * l)) & 3` and its value is `(code - 1) * d` (codes 0, 1, 2 for -d, 0, +d;
//   the quantizer never writes 3, the decoder of ggml reads it as +2d and so does this one).
// - `TQ1_0`: 256 weights, 54 bytes: `qs[48]`, `qh[4]`, then `d`. A byte holds trits in base 3 as a fraction of 256, exactly as `PTQ1_0`
//   above (trit `n` of a byte `b` is `((b * 3^n mod 256) * 3) >> 8`). Elements 0..160 are trit `n` of byte `m` of the first 32 bytes at
//   `n * 32 + m`; elements 160..240 are trit `n` of byte `32 + m` (16 bytes) at `160 + n * 16 + m`; elements 240..256 are trit `n` (0..4) of
//   `qh[j]` at `240 + n * 4 + j`. The fifth trit of a `qh` byte is not used.
// ggml multiplies both against a Q8_K activation (blocks of 256). This engine walks them like the other formats of this file: activation
// blocks of 32, eight groups per block of weights, ONE float accumulator per activation and the same order of float operations for 1, 4
// and 8 activations and in the AVX2 kernel. ARM64 runs this Rust code (no NEON kernel of these two formats).
//
// The activation (a77). By default it has 16 BITS: `q16 = round_ties_even(x * 32767 / amax)` per block of 32, clamped to +-32767, scale
// `amax / 32767` (`quantize16_scalar`; `Act::new_tq` of kernels.rs keeps the values in `Act::bsums` and leaves `Act::q` empty). A ternary
// weight only adds, subtracts or skips an activation, so the wider activation costs no multiplication, and its rounding (a relative step of
// 1/32767 instead of 1/127) stops being a source of error: a model whose big matrices are all ternary (Maple) was unstable with the 8-bit
// one. The price is twice the activation bytes read per row. The kernels: `dot_tq16_k` here and `dot_tq16` of lowbit_avx2.rs.
//   order of the sums, the same in every path: per block of weights `i`, per group `g` (0..8), per activation `k`:
//       s = sum over the 32 values of the group of w * q16          exact in i32
//       acc[k] += (dw[i] * d[k][i * 8 + g]) * s as f32              one float accumulator per activation, group after group
//   bound: |w| <= 2 (a code 3 of TQ2_0 reads as +2, as in ggml), |q16| <= 32767, so |s| <= 32 * 2 * 32767 = 2_097_088: it fits in i32 and
//   is below 2^24, so `s as f32` is exact too. (With trits only, |s| <= 32 * 32767 = 1_048_544.)
// The old 8-bit activation (the Q8_0 one) is still here, bit for bit: `dot_tq_k` and `dot_tq` of lowbit_avx2.rs, reached with
// `BURITI_TQ_ACT8=1` or `BURITI_ACT_GGML=1` (`kernels::tq_act16`). The kernels follow the SHAPE of the activation they get (`tq_wide`), so
// a caller cannot pair a kernel with the wrong data.

pub(super) const TQ1_BYTES: usize = 54;
pub(super) const TQ2_BYTES: usize = 66;
const TQ1_QH: usize = 48;
pub(super) const TQ1_D: usize = 52;
pub(super) const TQ2_D: usize = 64;

/// Test plants of the TQ formats: `BURITI_PLANT_A73_TQ=<n>`, ids 1..10, read once per process (always false outside tests).
#[allow(unused_variables)]
fn plant_tq(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A73_TQ").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// The f16 scale of a TQ block.
#[inline(always)]
fn scale_tq(two: bool, blk: &[u8]) -> f32 {
    // planted 7: the scale read from the start of the block
    let off = if plant_tq(7) {
        0
    } else if two {
        TQ2_D
    } else {
        TQ1_D
    };
    f16_to_f32(u16::from_le_bytes([blk[off], blk[off + 1]]))
}

/// The 256 weights of one TQ block in element order as small integers (-1, 0, +1; a code 3 of TQ2_0 gives 2).
#[inline(always)]
fn decode_tq(two: bool, blk: &[u8], out: &mut [i8; 256]) {
    if two {
        // planted 1: the code without the -1; 2: the codes of a byte read from the top; 3: byte after byte, as Q2_0
        let (raw, rev, bytemajor) = (plant_tq(1), plant_tq(2), plant_tq(3));
        for h in 0..2 {
            for l in 0..4 {
                let sh = 2 * if rev { 3 - l } else { l };
                for m in 0..32 {
                    let code = ((blk[h * 32 + m] >> sh) & 3) as i8;
                    let at = if bytemajor { h * 128 + m * 4 + l } else { h * 128 + l * 32 + m };
                    out[at] = if raw { code } else { code - 1 };
                }
            }
        }
    } else {
        // planted 4: the multiplication keeps the carry; 5: the stage of 16 bytes starts at byte 16; 6: qh byte after byte
        let untruncated = plant_tq(4);
        let mul = |b: u8, n: usize| -> u32 {
            if untruncated {
                b as u32 * POW3[n] as u32
            } else {
                b.wrapping_mul(POW3[n]) as u32
            }
        };
        let mut o = 0;
        for n in 0..5 {
            for m in 0..32 {
                out[o] = trit(mul(blk[m], n));
                o += 1;
            }
        }
        let s16 = if plant_tq(5) { 16 } else { 32 };
        for n in 0..5 {
            for m in 0..16 {
                out[o] = trit(mul(blk[s16 + m], n));
                o += 1;
            }
        }
        if plant_tq(6) {
            for j in 0..4 {
                for n in 0..4 {
                    out[o] = trit(mul(blk[TQ1_QH + j], n));
                    o += 1;
                }
            }
        } else {
            for n in 0..4 {
                for j in 0..4 {
                    out[o] = trit(mul(blk[TQ1_QH + j], n));
                    o += 1;
                }
            }
        }
        debug_assert_eq!(o, 256);
    }
}

/// One row of TQ weights times `N` activations: the float operations of `dot_k`, eight groups of 32 per block.
#[inline(always)]
fn dot_tq_k<const N: usize>(two: bool, row: &[u8], a: [&Act; N]) -> [f32; N] {
    let bb = if two { TQ2_BYTES } else { TQ1_BYTES };
    let nb = row.len() / bb;
    for x in &a {
        assert!(x.q.len() >= nb * 256 && x.d.len() >= nb * 8, "the activation is shorter than the row");
    }
    // planted 8: every group multiplies the weights of group 0; 9: the activation scale of the block, not of the group; 10: another order
    // of the float operations for 8 activations
    let (p_grp, p_idx, p_ord) = (plant_tq(8), plant_tq(9), plant_tq(10));
    let mut acc = [0f32; N];
    let mut full = [0i8; 256];
    for (i, blk) in row.chunks_exact(bb).enumerate() {
        decode_tq(two, blk, &mut full);
        let dw = scale_tq(two, blk);
        for g in 0..8 {
            let gi = i * 8 + g;
            let gsrc = if p_grp { 0 } else { g };
            let w = &full[gsrc * 32..gsrc * 32 + 32];
            let di = if p_idx { i * 8 } else { gi };
            for k in 0..N {
                let xq = &a[k].q[gi * 32..gi * 32 + 32];
                let mut s = 0i32;
                for j in 0..32 {
                    s += w[j] as i32 * xq[j] as i32;
                }
                if p_ord && N == 8 {
                    acc[k] += dw * (a[k].d[di] * s as f32);
                } else {
                    acc[k] += dw * a[k].d[di] * s as f32;
                }
            }
        }
    }
    acc
}

/// Test plants of the 16-bit activation of the TQ formats: `BURITI_PLANT_A77_TQ16=<n>`, ids 1..7, read once per process (always false
/// outside tests). 1: both quantizers round to 127 levels; 2: the generic kernel adds where the weight is -1; 3: the generic kernel takes
/// the activation scale of the first group of the block; 4: the generic kernel of 4 activations multiplies in another order; 5: the scalar
/// quantizer (the generic path) keeps 127 levels; 6 and 7: the AVX2 kernel (lowbit_avx2.rs).
#[allow(unused_variables)]
fn plant_t16(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A77_TQ16").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// Whether the activations of a call are the 16-bit ones of `Act::new_tq` (values in `bsums`, `q` empty). An empty input is "not wide":
/// both kernels return zeros for it.
#[inline(always)]
fn tq_wide<const N: usize>(a: &[&Act; N]) -> bool {
    a.first().is_some_and(|x| x.q.is_empty() && !x.bsums.is_empty())
}

/// The 16-bit activation of the TQ formats, scalar (the only one on ARM64 and the reserve on x86): per block of 32, `amax`, the scale
/// `amax / 32767` pushed to `d`, and `q = round_ties_even(x * (32767 / amax))` clamped to +-32767. A block of zeros (or one so small that
/// `32767 / amax` is not finite) gives zeros. Values after the last whole block of 32 stay 0, as in the 8-bit quantizer.
pub(super) fn quantize16_scalar(x: &[f32], q: &mut [i16], d: &mut Vec<f32>) {
    // planted 1 and 5: 127 levels (the precision of the 8-bit activation in 16-bit storage)
    let levels = if plant_t16(1) || plant_t16(5) { 127.0f32 } else { 32767.0 };
    for (xb, qb) in x.chunks_exact(32).zip(q.chunks_exact_mut(32)) {
        let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
        let id = levels / amax;
        let id = if id.is_finite() { id } else { 0.0 };
        d.push(amax / levels);
        for (o, v) in qb.iter_mut().zip(xb) {
            *o = (v * id).round_ties_even().clamp(-levels, levels) as i16;
        }
    }
}

/// `quantize16_scalar` with AVX2: the same values and scales, bit for bit (a test compares them).
///
/// # Safety
/// The CPU must have AVX2, FMA and F16C.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn quantize16_avx2(x: &[f32], q: &mut [i16], d: &mut Vec<f32>) {
    avx2::quantize16(x, q, d, if plant_t16(1) { 127.0 } else { 32767.0 })
}

/// One row of TQ weights times `N` 16-bit activations (the header of this section has the order of the sums and the bound).
#[inline(always)]
fn dot_tq16_k<const N: usize>(two: bool, row: &[u8], a: [&Act; N]) -> [f32; N] {
    let bb = if two { TQ2_BYTES } else { TQ1_BYTES };
    let nb = row.len() / bb;
    for x in &a {
        assert!(x.q.is_empty(), "the 16-bit kernel of TQ got an 8-bit activation");
        assert!(x.bsums.len() >= nb * 256 && x.d.len() >= nb * 8, "the activation is shorter than the row");
    }
    // planted 2: -1 adds; 3: the activation scale of the first group of the block; 4: another order of the float operations for 4 activations
    let (p_sign, p_idx, p_ord) = (plant_t16(2), plant_t16(3), plant_t16(4));
    let mut acc = [0f32; N];
    let mut full = [0i8; 256];
    for (i, blk) in row.chunks_exact(bb).enumerate() {
        decode_tq(two, blk, &mut full);
        if p_sign {
            for v in full.iter_mut() {
                *v = if *v == -1 { 1 } else { *v };
            }
        }
        let dw = scale_tq(two, blk);
        for g in 0..8 {
            let gi = i * 8 + g;
            let w = &full[g * 32..g * 32 + 32];
            let di = if p_idx { i * 8 } else { gi };
            for k in 0..N {
                let xq = &a[k].bsums[gi * 32..gi * 32 + 32];
                // |s| <= 32 * 2 * 32767 = 2_097_088 (see the header): no overflow, and exact as f32
                let mut s = 0i32;
                for j in 0..32 {
                    s += w[j] as i32 * xq[j] as i32;
                }
                if p_ord && N == 4 {
                    acc[k] += dw * (a[k].d[di] * s as f32);
                } else {
                    acc[k] += dw * a[k].d[di] * s as f32;
                }
            }
        }
    }
    acc
}

/// Float reference: dequantizes ONE block (`dtype.block().1` bytes) into `dtype.block().0` floats.
pub(super) fn dequant_block(dtype: Dtype, blk: &[u8], out: &mut [f32]) {
    if matches!(dtype, Dtype::TQ1_0 | Dtype::TQ2_0) {
        let two = dtype == Dtype::TQ2_0;
        let mut w = [0i8; 256];
        decode_tq(two, blk, &mut w);
        let d = scale_tq(two, blk);
        for j in 0..256 {
            out[j] = w[j] as f32 * d;
        }
        return;
    }
    let mut full = [0i8; 128];
    match dtype {
        Dtype::Q1_0 => {
            decode::<KQ1>(blk, &mut full);
            let d = scale::<KQ1>(blk);
            for j in 0..128 {
                out[j] = full[j] as f32 * d;
            }
        }
        Dtype::Q2_0 => {
            decode::<KQ2>(blk, &mut full);
            let d = scale::<KQ2>(blk);
            for j in 0..64 {
                out[j] = full[j] as f32 * d;
            }
        }
        Dtype::PQ2_0 => {
            decode::<KPQ2>(blk, &mut full);
            let d = scale::<KPQ2>(blk);
            for j in 0..128 {
                out[j] = full[j] as f32 * d;
            }
        }
        Dtype::PTQ1_0 => {
            decode::<KPTQ>(blk, &mut full);
            let d = scale::<KPTQ>(blk);
            for j in 0..128 {
                out[j] = full[j] as f32 * d;
            }
        }
        _ => unreachable!("not a low-bit format"),
    }
}

/// One row of weights times `N` activations (`N` = 1, 4 or 8 in the engine; any N works and gives the same bits per activation).
#[inline(always)]
fn dot_k<const N: usize, const K: u8>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let (be, bb) = dims::<K>();
    let gpb = be / 32; // groups of 32 per block: 4 (2 in Q2_0)
    let nb = row.len() / bb;
    for x in &a {
        assert!(x.q.len() >= nb * be && x.d.len() >= nb * gpb, "the activation is shorter than the row");
    }
    let (p_grp, p_idx, p_ord, p_tamper) = match K {
        KQ2 => (plant_q2(4), plant_q2(5), plant_q2(7), plant_q2(6)),
        KQ1 => (plant_q1(4), plant_q1(5), plant_q1(6), plant_q1(8)),
        KPQ2 => (false, false, false, false),
        _ => (plant_ptq(6), plant_ptq(7), plant_ptq(8), false),
    };
    let mut acc = [0f32; N];
    let mut full = [0i8; 128];
    for (i, blk) in row.chunks_exact(bb).enumerate() {
        decode::<K>(blk, &mut full);
        if p_tamper {
            // planted: the dot product reads weights the float reference does not (Q2_0: code 3 as +1; Q1_0: all signs flipped)
            for v in full[..be].iter_mut() {
                *v = if K == KQ2 { (*v).min(1) } else { -*v };
            }
        }
        let dw = scale::<K>(blk);
        for g in 0..gpb {
            let gi = i * gpb + g;
            let gsrc = if p_grp { 0 } else { g };
            let w = &full[gsrc * 32..gsrc * 32 + 32];
            let di = if p_idx { i } else { gi };
            for k in 0..N {
                let xq = &a[k].q[gi * 32..gi * 32 + 32];
                let mut s = 0i32;
                for j in 0..32 {
                    s += w[j] as i32 * xq[j] as i32;
                }
                if p_ord && N == 8 {
                    acc[k] += dw * (a[k].d[di] * s as f32);
                } else {
                    acc[k] += dw * a[k].d[di] * s as f32;
                }
            }
        }
    }
    acc
}

/// Whether the AVX2 kernels may answer: not with `BURITI_NO_LOWBIT_AVX2=1` (diagnostic, environment only, read once: the generic code as
/// before), and not while a defect of the generic code is planted, which they would hide.
#[cfg(target_arch = "x86_64")]
pub(super) fn use_avx2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let set = |k: &str| std::env::var(k).is_ok_and(|v| !matches!(v.trim(), "" | "0"));
        let planted = cfg!(test) && (super::hadamard::plant() == 12 || ["BURITI_PLANT_A46_Q2", "BURITI_PLANT_A46_Q1", "BURITI_PLANT_A46_PTQ", "BURITI_PLANT_A73_TQ"].iter().any(|k| set(k)));
        !set("BURITI_NO_LOWBIT_AVX2") && !planted
    })
}

/// The AVX2 kernels for the format `dtype` (one of the three), for `N` = 1, 4 or 8.
///
/// # Safety
/// The CPU must have AVX2 and F16C.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn dot_avx2<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::Q1_0 => avx2::dot::<N, KQ1>(row, a),
        Dtype::Q2_0 => avx2::dot::<N, KQ2>(row, a),
        Dtype::PTQ1_0 => avx2::dot::<N, KPTQ>(row, a),
        Dtype::PQ2_0 => avx2::dot::<N, KPQ2>(row, a),
        Dtype::TQ1_0 | Dtype::TQ2_0 => {
            let two = dtype == Dtype::TQ2_0;
            if tq_wide(&a) {
                avx2::dot_tq16::<N>(two, row, a)
            } else {
                avx2::dot_tq::<N>(two, row, a)
            }
        }
        _ => unreachable!("not a low-bit format"),
    }
}

/// `dot_k` for the format `dtype` (one of the three). Inlined into the AVX2 wrapper of `kernels.rs`.
#[inline(always)]
pub(super) fn dot<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    match dtype {
        Dtype::Q1_0 => dot_k::<N, KQ1>(row, a),
        Dtype::Q2_0 => dot_k::<N, KQ2>(row, a),
        Dtype::PTQ1_0 => dot_k::<N, KPTQ>(row, a),
        Dtype::PQ2_0 => dot_k::<N, KPQ2>(row, a),
        Dtype::TQ1_0 | Dtype::TQ2_0 => {
            let two = dtype == Dtype::TQ2_0;
            if tq_wide(&a) {
                dot_tq16_k::<N>(two, row, a)
            } else {
                dot_tq_k::<N>(two, row, a)
            }
        }
        _ => unreachable!("not a low-bit format"),
    }
}
