//! MLX test fixtures: the INDEPENDENT reference quantizer (owner: T2). SPEC.md section 5 is the algorithm.
//! It shares no code with `mlx::repack_q4_1` (the packer here writes the stream bit by bit).

use crate::errcode::coded;
use crate::hfmodel::safetensors::StDtype;

/// A matrix quantized by the reference quantizer: what an MLX folder stores, plus the integer codes for exact assertions.
pub struct QuantizedRef {
    /// `rows x (cols * bits / 32)` little-endian u32 words as bytes
    pub packed: Vec<u8>,
    /// `rows x (cols / group)` scales / biases in `scale_dtype`, little-endian
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
    /// the code of every element, row-major (`rows * cols`)
    pub q: Vec<u8>,
}

fn cast(v: f32, dtype: StDtype) -> Result<Vec<u8>, String> {
    match dtype {
        StDtype::F32 => Ok(v.to_le_bytes().to_vec()),
        StDtype::F16 => Ok(crate::native::f16::f32_to_f16(v).to_le_bytes().to_vec()),
        StDtype::BF16 => Ok(crate::hfmodel::testkit::bf16_bytes(&[v])),
        _ => Err(coded("err_st_dtype", &[], "quantize_ref: scale dtype must be F16, BF16 or F32")),
    }
}

/// Quantizes `w` (row-major `rows x cols`) as `mlx` does (SPEC.md section 5, float32 math, scales/biases cast to
/// `scale_dtype`): per group `n_bins = 2^bits - 1`, `scale = max((max - min) / n_bins, 1e-7)`, negated when
/// `|min| <= |max|`; `edge` = the larger-magnitude extreme; `q0 = rint(edge / scale)`; when `q0 != 0` then
/// `scale = edge / q0` and `bias = edge`; `q = clip(rint((w - bias) / scale), 0, n_bins)`. The codes use the f32 scale; what
/// is stored is the rounded scale/bias.
pub fn quantize_ref(w: &[f32], rows: usize, cols: usize, bits: u32, group: usize, scale_dtype: StDtype) -> Result<QuantizedRef, String> {
    if !matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) {
        return Err(coded("err_mlx_bits", &[&bits.to_string()], "quantize_ref: bits must be 2, 3, 4, 5, 6 or 8"));
    }
    if !matches!(group, 32 | 64 | 128) || cols == 0 || cols % group != 0 || (cols * bits as usize) % 32 != 0 || w.len() != rows * cols {
        return Err(coded("err_mlx_group", &[&group.to_string()], "quantize_ref: bad group or shape"));
    }
    let n_bins = ((1u32 << bits) - 1) as f32;
    let eps = 1e-7f32;
    let mut q = vec![0u8; rows * cols];
    let (mut scales, mut biases) = (Vec::new(), Vec::new());
    for r in 0..rows {
        for g in 0..cols / group {
            let base = r * cols + g * group;
            let grp = &w[base..base + group];
            let w_min = grp.iter().copied().fold(f32::INFINITY, f32::min);
            let w_max = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mask = w_min.abs() > w_max.abs();
            let mut scale = ((w_max - w_min) / n_bins).max(eps);
            if !mask {
                scale = -scale;
            }
            let edge = if mask { w_min } else { w_max };
            let q0 = (edge / scale).round_ties_even();
            let mut bias = 0.0f32;
            if q0 != 0.0 {
                scale = edge / q0;
                bias = edge;
            }
            for (i, v) in grp.iter().enumerate() {
                q[base + i] = ((v - bias) / scale).round_ties_even().clamp(0.0, n_bins) as u8;
            }
            scales.extend(cast(scale, scale_dtype)?);
            biases.extend(cast(bias, scale_dtype)?);
        }
    }
    // little-endian bit stream, bit by bit: element i of a row owns stream bits [i*bits, (i+1)*bits), LSB first
    let row_bytes = cols * bits as usize / 8;
    let mut packed = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        for c in 0..cols {
            for k in 0..bits as usize {
                if (q[r * cols + c] >> k) & 1 == 1 {
                    let p = c * bits as usize + k;
                    packed[r * row_bytes + p / 8] |= 1 << (p % 8);
                }
            }
        }
    }
    Ok(QuantizedRef { packed, scales, biases, q })
}
