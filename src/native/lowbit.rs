//! The low-bit weight formats of llama.cpp b13683: `Q1_0` (ggml type 41), `Q2_0` (42) and `PTQ1_0` (143, ternary, group 128).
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
    matches!(d, Dtype::Q1_0 | Dtype::Q2_0 | Dtype::PTQ1_0 | Dtype::PQ2_0)
}

/// Activation block size of the format (the `Act` of Q8_0: blocks of 32); planted tests may break it.
pub(super) fn act_block(d: Dtype) -> usize {
    let wrong = match d {
        Dtype::Q2_0 => plant_q2(8),
        Dtype::Q1_0 => plant_q1(7),
        Dtype::PQ2_0 => false,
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

/// Float reference: dequantizes ONE block (`dtype.block().1` bytes) into `dtype.block().0` floats.
pub(super) fn dequant_block(dtype: Dtype, blk: &[u8], out: &mut [f32]) {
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
        let planted = cfg!(test) && (super::hadamard::plant() == 12 || ["BURITI_PLANT_A46_Q2", "BURITI_PLANT_A46_Q1", "BURITI_PLANT_A46_PTQ"].iter().any(|k| set(k)));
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
        _ => unreachable!("not a low-bit format"),
    }
}
