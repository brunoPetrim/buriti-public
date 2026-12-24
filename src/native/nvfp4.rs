//! NVFP4 weight format (ggml type 40) of llama.cpp b13683, as stored by the unsloth GGUF of Inkling 2 Mini for its expert tensors.
//! Format from `ggml-common.h` (`block_nvfp4`), `ggml-quants.c` (`dequantize_row_nvfp4`), `ggml-cpu/quants.c`
//! (`ggml_vec_dot_nvfp4_q8_0_generic`) and `ggml-impl.h` (`ggml_ue4m3_to_fp32`), MIT licence; the semantics are re-written here in
//! Rust, no code is copied. WRITTEN, TESTED ONLY ON SYNTHETIC DATA: no real NVFP4 tensor was read when this module was written.
//!
//! Layout of one block (36 bytes, 64 weights, little endian):
//! - bytes 0..4: four UE4M3 scales, one per sub-block of 16 weights (`d[4]`);
//! - bytes 4..36: 32 bytes of E2M1 nibbles (`qs[32]`), 8 bytes per sub-block. Inside sub-block `s` weight `j` (0..8) is the LOW nibble of
//!   `qs[8 * s + j]` and weight `j + 8` is the HIGH nibble of the same byte (the Q4_0 pairing at the scale of 16 weights, NOT the
//!   16/16 split across 32 of MXFP4).
//!
//! The E2M1 nibble table is the one of MXFP4 (`kvalues_mxfp4`, the values DOUBLED: 0, 1, 2, 3, 4, 6, 8, 12 and the same with the sign bit).
//! A scale byte is an unsigned E4M3 value (4 exponent bits, bias 7, 3 mantissa bits) that ggml HALVES to pair with the doubled table:
//! `ue4m3_half(x) = 0` for `x == 0` and for `x == 0x7F` (the NaN pattern, read as zero); otherwise with `exp = (x >> 3) & 15` and `man = x & 7`:
//! `exp == 0` (subnormal): `man * 2^-9 / 2`; else `(1 + man / 8) * 2^(exp - 7) / 2`. The SIGN bit (0x80) is ignored (a TODO in ggml;
//! it is read like this on purpose, to give the same bits as the llama.cpp this engine is checked against). A weight is
//! `ue4m3_half(d[s]) * kvalues[nibble]`.
//!
//! The activation of the format is the int8 `Act` of Q8_0 with blocks of 32 (the `vec_dot_type` of ggml is Q8_0): one block of weights covers
//! TWO activation blocks and sub-block `s` of block `i` multiplies activation block `2 * i + s / 2`, elements `(s % 2) * 16 .. + 16`. The
//! dot product follows `ggml_vec_dot_nvfp4_q8_0_generic`: per sub-block an exact integer sum of 16 products, then
//! `acc += ue4m3_half(d[s]) * y.d * sum` in float, in the order block, sub-block. The same code serves 1, 4 and 8 activations (one float
//! accumulator per activation, the same order of operations), so the three give bit-identical results by construction; compiling it with
//! AVX2 enabled (`kernels.rs`, no intrinsics) cannot change a bit either, and ARM runs the same code without a NEON kernel (state: generic).
//! The format is never repacked.
//!
//! The per-tensor OUTER SCALE (`blk.N.ffn_gate_up_exps.scale`, `blk.N.ffn_down_exps.scale`, F32; see `OuterScale`) is a separate tensor of the
//! GGUF: llama.cpp multiplies the output of the matrix product by it (`ggml_mul_mat_id_ext`, `ggml_compute_forward_mul_mat_id_scale`).

use super::{kernels::Act, mxfp4::KVALUES_MXFP4};

/// Bytes of one block and weights in it.
const BLOCK_BYTES: usize = 36;
const BLOCK_ELEMS: usize = 64;
/// Offset of the nibbles in a block.
const QS: usize = 4;

/// Test-only planted defects (`BURITI_PLANT_A47_NVFP4=<id>`, 1..=20, read once per process; always false outside the tests):
/// 1 subnormal scales read as normal, 2 the scale is not halved, 3 byte 0x7F is not zero, 4 the sign bit of a scale is honoured,
/// 5 the nibbles are swapped, 6 every sub-block uses the first scale, 7 the nibbles are read from byte 0, 8 the dot product reads the
/// activation block `2i` for both halves, 9 it ignores the offset of the second half, 10 the float order of 8 activations differs,
/// 11 code 13 is -4 instead of -1.5, 12 the dot product skips the last sub-block, 13 the outer scale ignores the expert,
/// 14 the per-channel outer scale ignores the row offset, 15 the single-value outer scale is not applied, 16 the outer scale divides,
/// 17 the down projection is not scaled (`inkling2/mod.rs`), 18 the up half is not scaled (`inkling2/mod.rs`), 19 the high nibble lands at
/// `j + 4`, 20 neighbouring sub-blocks swap their scales.
#[allow(unused_variables)]
pub(crate) fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A47_NVFP4").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// `2^e` for `-126 <= e <= 127`, exactly.
#[inline(always)]
fn pow2(e: i32) -> f32 {
    f32::from_bits(((e + 127) as u32) << 23)
}

/// The halved UE4M3 scale of a byte (`ggml_ue4m3_to_fp32`), exactly: every result is a 4-bit mantissa times a power of two.
#[inline(always)]
pub(super) fn ue4m3_half(x: u8) -> f32 {
    let zero = if plant(3) { x == 0 } else { x == 0 || x == 0x7F };
    if zero {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as i32;
    let raw = if exp == 0 && !plant(1) {
        man as f32 * pow2(-9)
    } else {
        // (1 + man / 8) * 2^(exp - 7); for the planted subnormal case exp = 0 gives 2^-7
        (8 + man) as f32 * pow2(exp - 10)
    };
    let v = if plant(2) { raw } else { raw * 0.5 };
    if plant(4) && x & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// The doubled E2M1 value of a 4-bit code.
#[inline(always)]
fn kv(code: u8) -> i8 {
    if plant(11) && code == 13 {
        -8
    } else {
        KVALUES_MXFP4[code as usize]
    }
}

/// The scale of sub-block `s` of a block.
#[inline(always)]
fn sub_scale(blk: &[u8], s: usize) -> f32 {
    let si = if plant(6) {
        0
    } else if plant(20) {
        s ^ 1
    } else {
        s
    };
    ue4m3_half(blk[si])
}

/// The 64 doubled E2M1 weights of a block in element order.
#[inline(always)]
fn weights(blk: &[u8], w: &mut [i8; BLOCK_ELEMS]) {
    let qs0 = if plant(7) { 0 } else { QS };
    let hi_at = if plant(19) { 4 } else { 8 };
    for s in 0..4 {
        for j in 0..8 {
            let q = blk[qs0 + s * 8 + j];
            let (lo, hi) = if plant(5) { (q >> 4, q & 0xF) } else { (q & 0xF, q >> 4) };
            w[s * 16 + j] = kv(lo);
            w[s * 16 + j + hi_at] = kv(hi);
        }
    }
}

/// Float reference: dequantizes one 36-byte block into 64 floats (`dequantize_row_nvfp4`: `v * d`).
pub(super) fn dequant_block(blk: &[u8], out: &mut [f32]) {
    let mut w = [0i8; BLOCK_ELEMS];
    weights(blk, &mut w);
    for s in 0..4 {
        let d = sub_scale(blk, s);
        for e in 0..16 {
            out[s * 16 + e] = w[s * 16 + e] as f32 * d;
        }
    }
}

/// One row of weights times `N` activations (`N` = 1, 4 or 8 in the engine; any N gives the same bits per activation). `row` holds whole
/// blocks (a trailing partial block is ignored, as everywhere in the engine: the loader checks that the columns tile into blocks).
#[inline(always)]
pub(super) fn dot<const N: usize>(row: &[u8], a: [&Act; N]) -> [f32; N] {
    let nb = row.len() / BLOCK_BYTES;
    for x in &a {
        assert!(x.q.len() >= nb * BLOCK_ELEMS && x.d.len() >= nb * 2, "the activation is shorter than the row");
    }
    let mut acc = [0f32; N];
    let mut w = [0i8; BLOCK_ELEMS];
    for (i, blk) in row.chunks_exact(BLOCK_BYTES).enumerate() {
        weights(blk, &mut w);
        for s in 0..4 {
            if s == 3 && plant(12) {
                continue;
            }
            let d = sub_scale(blk, s);
            let gi = if plant(8) { 2 * i } else { 2 * i + s / 2 };
            let off = if plant(9) { 0 } else { (s % 2) * 16 };
            let ws = &w[s * 16..s * 16 + 16];
            for k in 0..N {
                let xq = &a[k].q[gi * 32 + off..gi * 32 + off + 16];
                let mut sum = 0i32;
                for j in 0..16 {
                    sum += ws[j] as i32 * xq[j] as i32;
                }
                if N == 8 && plant(10) {
                    acc[k] += d * (a[k].d[gi] * sum as f32);
                } else {
                    acc[k] += d * a[k].d[gi] * sum as f32;
                }
            }
        }
    }
    acc
}

// ---------------------------------------------------------------------------------------------------------------------
// the outer scale
// ---------------------------------------------------------------------------------------------------------------------

/// The F32 `.scale` tensor that goes with a stacked expert tensor (`blk.N.ffn_*_exps.weight` -> `blk.N.ffn_*_exps.scale`). llama.cpp
/// (`ggml_mul_mat_id_ext`, b13683) accepts three shapes and multiplies the output of the matrix product of the selected expert by it
/// (`ggml_compute_forward_mul_mat_id_scale`: `dst[i0] *= s`):
/// - one value (`Tensor`): the same for every expert and row;
/// - one value per expert (`Expert`, `[n_expert]`): the one the Inkling 2 converter writes (`amax / outer_scale_denominator` per expert);
/// - one value per output row and expert (`Channel`, `[rows, n_expert]`, expert-major in memory).
///
/// For a fused gate/up tensor `rows` is `2 * n_ff` and the first `n_ff` rows are the gate: `apply` takes the first row of the slice it scales.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OuterScale {
    /// no scale tensor (1.0)
    One,
    Tensor(f32),
    Expert(Vec<f32>),
    Channel { rows: usize, v: Vec<f32> },
}

impl OuterScale {
    /// Classifies the values of a `.scale` tensor like the CPU kernel does: `rows * n_expert` values are per-channel, `n_expert` values per
    /// expert, one value per tensor; anything else (or a value that is not finite) is refused.
    pub(crate) fn from_values(v: Vec<f32>, rows: usize, n_expert: usize) -> Result<OuterScale, String> {
        if v.iter().any(|x| !x.is_finite()) {
            return Err("a scale tensor holds a value that is not finite".into());
        }
        if rows > 1 && v.len() == rows * n_expert {
            Ok(OuterScale::Channel { rows, v })
        } else if v.len() == n_expert && n_expert > 1 {
            Ok(OuterScale::Expert(v))
        } else if v.len() == 1 {
            Ok(OuterScale::Tensor(v[0]))
        } else {
            Err(format!("a scale tensor of {} values fits neither one value, {n_expert} experts nor {rows} x {n_expert}", v.len()))
        }
    }

    /// Multiplies `out` (`m` tokens x `nrows` rows, token-major: the layout of `matmat`) by the scale of `expert`. `row0` is the index, in the
    /// full tensor, of the first row of `out` (0 for the gate and the down projection, `n_ff` for the up half of a fused gate/up tensor).
    pub(crate) fn apply(&self, expert: usize, row0: usize, out: &mut [f32], m: usize, nrows: usize) {
        debug_assert_eq!(out.len(), m * nrows);
        let ex = if plant(13) { 0 } else { expert };
        let mul = |x: &mut f32, s: f32| {
            if plant(16) {
                *x /= s;
            } else {
                *x *= s;
            }
        };
        match self {
            OuterScale::One => {}
            OuterScale::Tensor(s) => {
                if !plant(15) {
                    out.iter_mut().for_each(|x| mul(x, *s));
                }
            }
            OuterScale::Expert(v) => {
                let s = v[ex];
                out.iter_mut().for_each(|x| mul(x, s));
            }
            OuterScale::Channel { rows, v } => {
                for t in 0..m {
                    for r in 0..nrows {
                        let ri = if plant(14) { r } else { row0 + r };
                        mul(&mut out[t * nrows + r], v[ex * rows + ri]);
                    }
                }
            }
        }
    }
}
