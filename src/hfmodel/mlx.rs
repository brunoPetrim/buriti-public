//! MLX affine quantization -> the engine's Q4_1 rows (task T2). SPEC.md (R1) defines the exact packing.
//!
//! An MLX 4-bit tensor is `U32 [rows, cols/8]` words (element k of a row = nibble `k % 8` of word `k / 8`, little-endian
//! bit stream) plus `scales`/`biases` `[rows, cols/group]`; the value is `scale * q + bias`. The engine's Q4_1 block is
//! `d f16 | m f16 | 16 bytes` (32 values, low nibble = element j, high nibble = element j + 16; value `d * q + m`), so a
//! 4-bit tensor maps one to one: a group of 64 becomes two blocks with the same d and m. Nothing is requantized; the only
//! lossy step is bf16 -> f16 for scales/biases (counted in `RepackReport`). An 8-bit tensor cannot map one to one (Q8_0 has no
//! bias): `requantize_q8_0` dequantizes and quantizes again (D154).

use super::safetensors::StDtype;
use crate::native::gguf::Dtype;
use crate::errcode::coded;

/// Bits and group size of ONE quantized tensor, derived from its shapes (`bits = 32 * packed_cols / cols`,
/// `group = cols / scales_cols`); `config.json` `quantization` is only a cross-check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantSpec {
    pub bits: u32,
    pub group: usize,
}

/// What a repack changed: how many scales/biases were rounded bf16 -> f16 and the largest relative error of that rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RepackReport {
    pub scales_rounded: usize,
    pub max_rel_error: f32,
}

fn bad_size(what: &str) -> String {
    coded("err_st_bounds", &[what], format!("MLX tensor size mismatch: {what}"))
}

fn scale_range(what: &str) -> String {
    coded("err_mlx_scale_range", &[what], format!("MLX {what} does not fit the f16 range"))
}

fn dtype_size(d: StDtype) -> Result<usize, String> {
    match d {
        StDtype::F16 | StDtype::BF16 => Ok(2),
        StDtype::F32 => Ok(4),
        _ => Err(coded("err_st_dtype", &[], "MLX scales/biases must be F16, BF16 or F32")),
    }
}

/// The value at index `i` of a little-endian array of `d`. The caller checked the length.
fn half_at(b: &[u8], i: usize, d: StDtype) -> Result<f32, String> {
    match d {
        StDtype::F16 => Ok(crate::native::quant::f16_to_f32(u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))),
        StDtype::BF16 => Ok(f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16)),
        StDtype::F32 => Ok(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])),
        _ => Err(coded("err_st_dtype", &[], "MLX scales/biases must be F16, BF16 or F32")),
    }
}

/// f32 -> f16 bits for a scale or bias: exact when it fits, else nearest (ties to even). Not finite, magnitude above 65504
/// is `err_mlx_scale_range`. A nonzero value below half the smallest f16 subnormal (about 3e-8) becomes zero (counted as
/// rounded, relative error 1): its effect on a weight is at most 15 * 3e-8 (4-bit), far below weight noise. Real DWQ files have
/// such scales (Qwen3-4B-Instruct-2507-4bit-DWQ-2510: 2 of 125.7 million; the old refusal made the whole model unloadable).
/// Returns (bits, rounded, relative error).
fn to_f16_checked(v: f32, what: &str) -> Result<(u16, bool, f32), String> {
    if !v.is_finite() || v.abs() > 65504.0 {
        return Err(scale_range(what));
    }
    let h = crate::native::f16::f32_to_f16(v);
    let back = crate::native::quant::f16_to_f32(h);
    let rounded = back != v;
    let rel = if rounded { ((back - v) / v).abs() } else { 0.0 };
    Ok((h, rounded, rel))
}

/// MLX 4-bit affine -> Q4_1 rows (20 bytes per 32 values; a group of 64 becomes two blocks with the same d and m), rows
/// optionally permuted (`row_perm[r_out] = r`: rows of weight, scales and biases move together). `out` has
/// `rows * cols / 32 * 20` bytes; `packed` has `rows * cols / 2`. A scale or bias that does not fit f16 is
/// `err_mlx_scale_range`; a group other than 32/64/128 (or `cols % group != 0`) is `err_mlx_group`. This function is 4-bit
/// only (`spec_of` / `requantize_q8_0` give `err_mlx_bits` for the other widths).
#[allow(clippy::too_many_arguments)]
pub fn repack_q4_1(
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out: &mut [u8],
) -> Result<RepackReport, String> {
    if !matches!(group, 32 | 64 | 128) || cols == 0 || cols % group != 0 {
        return Err(coded("err_mlx_group", &[&group.to_string(), &cols.to_string()], "unsupported MLX group size"));
    }
    let gpr = cols / group; // groups per row
    let (ssz, bsz) = (dtype_size(scale_dtype)?, dtype_size(bias_dtype)?);
    let n_groups = rows.checked_mul(gpr).ok_or_else(|| bad_size("groups"))?;
    let packed_row = cols / 2; // bytes of one row (4 bits per element)
    if packed.len() != rows.checked_mul(packed_row).ok_or_else(|| bad_size("weight"))?
        || scales.len() != n_groups.checked_mul(ssz).ok_or_else(|| bad_size("scales"))?
        || biases.len() != n_groups.checked_mul(bsz).ok_or_else(|| bad_size("biases"))?
        || out.len() != rows.checked_mul(cols / 32 * 20).ok_or_else(|| bad_size("output"))?
    {
        return Err(bad_size("weight/scales/biases/output length"));
    }
    if let Some(p) = row_perm {
        if p.len() != rows || p.iter().any(|&r| r as usize >= rows) {
            return Err(bad_size("row permutation"));
        }
    }
    let mut rep = RepackReport::default();
    let mut note = |r: (u16, bool, f32)| -> u16 {
        if r.1 {
            rep.scales_rounded += 1;
        }
        if r.2 > rep.max_rel_error {
            rep.max_rel_error = r.2;
        }
        r.0
    };
    let blocks_per_group = group / 32;
    let blocks_per_row = cols / 32;
    for r_out in 0..rows {
        let r = row_perm.map_or(r_out, |p| p[r_out] as usize);
        let wrow = &packed[r * packed_row..(r + 1) * packed_row];
        let orow = &mut out[r_out * blocks_per_row * 20..(r_out + 1) * blocks_per_row * 20];
        for g in 0..gpr {
            let gi = r * gpr + g; // scales and biases follow the weight row
            let d = note(to_f16_checked(half_at(scales, gi, scale_dtype)?, "scale")?);
            let m = note(to_f16_checked(half_at(biases, gi, bias_dtype)?, "bias")?);
            for bk in 0..blocks_per_group {
                let b = g * blocks_per_group + bk;
                let blk = &mut orow[b * 20..(b + 1) * 20];
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&m.to_le_bytes());
                // 32 elements = 16 source bytes; element k is nibble k%2 of byte k/2 (word k/8 of the stream, little-endian)
                let src = &wrow[b * 16..(b + 1) * 16];
                let q = |k: usize| (src[k / 2] >> (4 * (k & 1))) & 0xF;
                for j in 0..16 {
                    blk[4 + j] = q(j) | (q(j + 16) << 4);
                }
            }
        }
    }
    Ok(rep)
}

/// `bits`/`group` of one tensor from the shapes of `<path>.weight` (U32 `[rows, cols*bits/32]`) and `<path>.scales`
/// (`[rows, cols/group]`), checked against the optional global default of `config.json`. `err_mlx_bits` (not 4 in v1) /
/// `err_mlx_group` (not 32/64/128, or the shapes are inconsistent).
///
/// `cols` is not an argument, so the shapes alone are ambiguous (`[r,112]`/`[r,14]` is 4-bit g64, 2-bit g128 or 8-bit g32).
/// Every (bits in {2,3,4,5,6,8}, group in {32,64,128}) consistent with the shapes is a candidate. The config default wins
/// when it is one; an override of another tensor does not match it, so then the candidate with the default's group wins
/// (for one group the bits are unique), then group 64 (the MLX default), then 32, then 128. The caller that knows `cols`
/// from the architecture must compare it with `weight_shape[1] * 32 / bits`.
pub fn spec_of(weight_shape: &[usize], scales_shape: &[usize], cfg_default: Option<QuantSpec>) -> Result<QuantSpec, String> {
    let group_err = || coded("err_mlx_group", &[], "MLX weight and scales shapes are inconsistent or the group size is not 32, 64 or 128");
    let (rows, pc, srows, sc) = match (weight_shape, scales_shape) {
        ([a, b], [c, d]) => (*a, *b, *c, *d),
        _ => return Err(group_err()),
    };
    if rows != srows || pc == 0 || sc == 0 {
        return Err(group_err());
    }
    let mut cands: Vec<QuantSpec> = Vec::new();
    for bits in [2u32, 3, 4, 5, 6, 8] {
        let Some(total) = pc.checked_mul(32) else { continue };
        if total % bits as usize != 0 {
            continue;
        }
        let cols = total / bits as usize;
        if cols % sc != 0 {
            continue;
        }
        let group = cols / sc;
        if matches!(group, 32 | 64 | 128) {
            cands.push(QuantSpec { bits, group });
        }
    }
    let pick = cfg_default
        .and_then(|c| cands.iter().copied().find(|x| *x == c))
        .or_else(|| cfg_default.and_then(|c| cands.iter().copied().find(|x| x.group == c.group)))
        .or_else(|| [64usize, 32, 128].iter().find_map(|g| cands.iter().copied().find(|x| x.group == *g)));
    let Some(spec) = pick else { return Err(group_err()) };
    check_bits(spec.bits)?;
    Ok(spec)
}

/// The engine block format a tensor of `bits` bits is loaded as (D137, D154 and the wider table of this task):
/// 2, 3 and 4 bits -> `Q4_1` (codes 0..15 hold the 0..3, 0..7 or 0..15 codes unchanged: EXACT, but 2 and 3 bits are widened
/// to 4, 5 bits per weight), 5 bits -> `Q5_1` (EXACT, 6 bits per weight), 6 and 8 bits -> `Q8_0` (requantized: the engine has
/// no 8-bit or 6-bit format with a bias; NOT exact, see `requantize_q8_0_bits`). Anything else is `err_mlx_bits`.
pub fn target_dtype(bits: u32) -> Result<Dtype, String> {
    match bits {
        2..=4 => Ok(Dtype::Q4_1),
        5 => Ok(Dtype::Q5_1),
        6 | 8 => Ok(Dtype::Q8_0),
        _ => Err(coded("err_mlx_bits", &[&bits.to_string()], format!("{bits}-bit MLX models are not supported (2, 3, 4, 5, 6 and 8 are)"))),
    }
}

/// 2, 3, 4, 5, 6 and 8 bits are supported (`target_dtype`); anything else (1, 7, ...) is `err_mlx_bits`.
pub fn check_bits(bits: u32) -> Result<(), String> {
    target_dtype(bits).map(|_| ())
}

/// One MLX tensor into the engine format of `target_dtype(bits)`: the single entry the loader calls.
#[allow(clippy::too_many_arguments)]
pub fn convert_tensor(
    bits: u32,
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out: &mut [u8],
) -> Result<RepackReport, String> {
    match target_dtype(bits)? {
        Dtype::Q8_0 => requantize_q8_0_bits(bits, packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out),
        _ if bits == 4 => repack_q4_1(packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out),
        _ => repack_affine(bits, packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out),
    }
}

/// The codes of one row from MLX's little-endian bit stream: element `c` owns stream bits `[c*bits, (c+1)*bits)`, LSB first,
/// stream bit `p` = bit `p % 8` of byte `p / 8` (the u32 words in file order are little-endian, so words and bytes agree).
/// 2, 4 and 8 bits never straddle a byte; 3, 5 and 6 do (3-bit: 8 values in 3 bytes; 5-bit: 8 in 5 bytes; 6-bit: 4 in 3
/// bytes), so a code is read through a 16-bit window. `wrow` has `out.len() * bits / 8` bytes (checked by the callers).
fn unpack_codes(wrow: &[u8], bits: u32, out: &mut [u8]) {
    let bits = bits as usize;
    if bits == 8 {
        out.copy_from_slice(&wrow[..out.len()]);
        return;
    }
    let mask = (1u32 << bits) - 1;
    for (c, o) in out.iter_mut().enumerate() {
        let p = c * bits;
        let (byte, sh) = (p / 8, p % 8);
        let lo = wrow[byte] as u32;
        // test fault 14: the byte after a straddling code is not read (the planted bug for the unaligned widths)
        let hi = if sh + bits > 8 && !super::arch::fault(14) { wrow[byte + 1] as u32 } else { 0 };
        *o = (((lo | (hi << 8)) >> sh) & mask) as u8;
    }
}

/// Shared argument checks of the packers: returns (groups per row, scale size, bias size).
#[allow(clippy::too_many_arguments)]
fn check_args(
    bits: u32,
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out_len: usize,
    out_row_bytes: usize,
) -> Result<(usize, usize, usize), String> {
    if !matches!(group, 32 | 64 | 128) || cols == 0 || cols % group != 0 {
        return Err(coded("err_mlx_group", &[&group.to_string(), &cols.to_string()], "unsupported MLX group size"));
    }
    let gpr = cols / group;
    let (ssz, bsz) = (dtype_size(scale_dtype)?, dtype_size(bias_dtype)?);
    let n_groups = rows.checked_mul(gpr).ok_or_else(|| bad_size("groups"))?;
    let in_row = cols.checked_mul(bits as usize).ok_or_else(|| bad_size("weight"))? / 8;
    if packed.len() != rows.checked_mul(in_row).ok_or_else(|| bad_size("weight"))?
        || scales.len() != n_groups.checked_mul(ssz).ok_or_else(|| bad_size("scales"))?
        || biases.len() != n_groups.checked_mul(bsz).ok_or_else(|| bad_size("biases"))?
        || out_len != rows.checked_mul(out_row_bytes).ok_or_else(|| bad_size("output"))?
    {
        return Err(bad_size("weight/scales/biases/output length"));
    }
    if let Some(p) = row_perm {
        if p.len() != rows || p.iter().any(|&r| r as usize >= rows) {
            return Err(bad_size("row permutation"));
        }
    }
    Ok((gpr, ssz, bsz))
}

/// MLX 2-, 3-, 4- and 5-bit affine -> Q4_1 rows (`bits <= 4`, 20 bytes per 32 values) or Q5_1 rows (`bits == 5`, 24 bytes:
/// `d f16 | m f16 | qh u32 | 16 bytes`, low nibble = low 4 bits of element j, high nibble = those of element j + 16, bit j of
/// `qh` = bit 4 of element j and bit j + 16 that of element j + 16; value `d * q + m`). The mapping is EXACT: the codes are
/// copied (they fit the format) and d, m are the group's scale and bias; the only lossy step is bf16 -> f16 for the scale and
/// bias (counted in the report, as for 4 bits). The price of 2 and 3 bits is size: they take 5 bits per weight (Q4_1),
/// not 2 or 3. A group of 64 or 128 becomes 2 or 4 blocks with the same d and m. Rows may be permuted like `repack_q4_1`.
#[allow(clippy::too_many_arguments)]
pub fn repack_affine(
    bits: u32,
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out: &mut [u8],
) -> Result<RepackReport, String> {
    if !(2..=5).contains(&bits) {
        return Err(coded("err_mlx_bits", &[&bits.to_string()], format!("repack_affine takes 2 to 5 bits, not {bits}")));
    }
    let blk_bytes = if bits == 5 { 24 } else { 20 };
    let blocks_per_row = cols / 32;
    let (gpr, _, _) = check_args(bits, packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out.len(), blocks_per_row * blk_bytes)?;
    let mut rep = RepackReport::default();
    let mut note = |r: (u16, bool, f32)| -> u16 {
        if r.1 {
            rep.scales_rounded += 1;
        }
        if r.2 > rep.max_rel_error {
            rep.max_rel_error = r.2;
        }
        r.0
    };
    let in_row = cols * bits as usize / 8;
    let blocks_per_group = group / 32;
    let mut codes = vec![0u8; cols];
    for r_out in 0..rows {
        let r = row_perm.map_or(r_out, |p| p[r_out] as usize);
        unpack_codes(&packed[r * in_row..(r + 1) * in_row], bits, &mut codes);
        let orow = &mut out[r_out * blocks_per_row * blk_bytes..(r_out + 1) * blocks_per_row * blk_bytes];
        for g in 0..gpr {
            let gi = r * gpr + g;
            let d = note(to_f16_checked(half_at(scales, gi, scale_dtype)?, "scale")?);
            let m = note(to_f16_checked(half_at(biases, gi, bias_dtype)?, "bias")?);
            for bk in 0..blocks_per_group {
                let b = g * blocks_per_group + bk;
                let blk = &mut orow[b * blk_bytes..(b + 1) * blk_bytes];
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&m.to_le_bytes());
                let c = &codes[b * 32..b * 32 + 32];
                if bits == 5 {
                    let mut qh = 0u32;
                    for j in 0..16 {
                        blk[8 + j] = (c[j] & 15) | ((c[j + 16] & 15) << 4);
                        qh |= (((c[j] >> 4) & 1) as u32) << j | (((c[j + 16] >> 4) & 1) as u32) << (j + 16);
                    }
                    if super::arch::fault(13) {
                        qh = 0; // test fault 13: the fifth bit is dropped (the planted bug of the Q5_1 mapping)
                    }
                    blk[4..8].copy_from_slice(&qh.to_le_bytes());
                } else {
                    for j in 0..16 {
                        blk[4 + j] = c[j] | (c[j + 16] << 4);
                    }
                }
            }
        }
    }
    Ok(rep)
}

/// Exact form of `spec_of` for a caller that knows `cols` (the input width from the architecture): no ambiguity.
/// `bits = 32 * packed_cols / cols`, `group = cols / scales_cols`; same errors as `spec_of`.
pub fn spec_with_cols(weight_shape: &[usize], scales_shape: &[usize], cols: usize) -> Result<QuantSpec, String> {
    let group_err = || coded("err_mlx_group", &[], "MLX weight and scales shapes are inconsistent or the group size is not 32, 64 or 128");
    let (rows, pc, srows, sc) = match (weight_shape, scales_shape) {
        ([a, b], [c, d]) => (*a, *b, *c, *d),
        _ => return Err(group_err()),
    };
    if rows != srows || pc == 0 || sc == 0 || cols == 0 || cols % sc != 0 {
        return Err(group_err());
    }
    let group = cols / sc;
    if !matches!(group, 32 | 64 | 128) {
        return Err(group_err());
    }
    let total = pc.checked_mul(32).ok_or_else(group_err)?;
    if total % cols != 0 {
        return Err(group_err());
    }
    let bits = (total / cols) as u32;
    check_bits(bits)?;
    Ok(QuantSpec { bits, group })
}

/// MLX 8-bit affine -> Q8_0 rows (34 bytes per 32 values), rows optionally permuted like `repack_q4_1` (D154). The 8-bit
/// case of `requantize_q8_0_bits`.
///
/// This is NOT exact: an MLX group stores `scale * q + bias` (uint8 codes with a per-group bias) and Q8_0 has int8 codes with
/// a scale only, so no mapping keeps the values. Every 32-block is dequantized (in f64, cast to f32, the same as
/// `dequant_ref`) and quantized again with the engine's Q8_0 quantizer (`amax / 127`, round to nearest). The block step
/// becomes `amax / 127`, which is the source step `(max - min) / 255` when the block is symmetric and at most twice that
/// when the bias sits at one end of the range; each value moves by at most half the new step. The scale of a block must fit
/// f16 after the division (`err_mlx_scale_range` otherwise); `packed` has `rows * cols` bytes (an 8-bit element is one byte
/// of the little-endian word stream), `out` has `rows * cols / 32 * 34`.
#[allow(clippy::too_many_arguments)]
pub fn requantize_q8_0(
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out: &mut [u8],
) -> Result<RepackReport, String> {
    requantize_q8_0_bits(8, packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out)
}

/// MLX 6- or 8-bit affine -> Q8_0 (the same requantization, for any width up to 8; `packed` is the bit stream of
/// `rows * cols * bits / 8` bytes). For 6 bits the extra error is smaller than for 8: the source step is range / 63 and the
/// new one at most range / 127, so each value moves by at most about a quarter of the source step to a half; the size
/// is 8.5 bits per weight against the file's 6.5.
#[allow(clippy::too_many_arguments)]
pub fn requantize_q8_0_bits(
    bits: u32,
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    group: usize,
    row_perm: Option<&[u32]>,
    out: &mut [u8],
) -> Result<RepackReport, String> {
    if !matches!(bits, 6 | 8) {
        return Err(coded("err_mlx_bits", &[&bits.to_string()], format!("requantize_q8_0_bits takes 6 or 8 bits, not {bits}")));
    }
    let blocks_per_row = cols / 32;
    let (gpr, _, _) = check_args(bits, packed, scales, scale_dtype, biases, bias_dtype, rows, cols, group, row_perm, out.len(), blocks_per_row * 34)?;
    let mut rep = RepackReport::default();
    let in_row = cols * bits as usize / 8;
    let mut codes = vec![0u8; cols];
    let mut vals = [0f32; 32];
    for r_out in 0..rows {
        let r = row_perm.map_or(r_out, |p| p[r_out] as usize);
        unpack_codes(&packed[r * in_row..(r + 1) * in_row], bits, &mut codes);
        let orow = &mut out[r_out * blocks_per_row * 34..(r_out + 1) * blocks_per_row * 34];
        for b in 0..blocks_per_row {
            let gi = r * gpr + (b * 32) / group; // scales and biases follow the weight row
            let (s, bi) = (half_at(scales, gi, scale_dtype)? as f64, half_at(biases, gi, bias_dtype)? as f64);
            if !s.is_finite() || !bi.is_finite() {
                return Err(scale_range("scale or bias"));
            }
            let bi = if super::arch::fault(10) { 0.0 } else { bi }; // test fault 10: the planted bug (bias dropped)
            let mut amax = 0f32;
            for (j, v) in vals.iter_mut().enumerate() {
                *v = (s * codes[b * 32 + j] as f64 + bi) as f32;
                if !v.is_finite() {
                    return Err(scale_range("dequantized value"));
                }
                amax = amax.max(v.abs());
            }
            let blk = &mut orow[b * 34..(b + 1) * 34];
            crate::quantize::kernels::quantize_row(Dtype::Q8_0, &vals, blk);
            // a block whose scale underflows f16 (all |weights| below about 4e-6) becomes zeros: harmless, like the 4-bit case
            // report: relative error of the stored block scale against amax / 127
            let d_f16 = crate::native::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let d = amax / 127.0;
            if d != 0.0 {
                let rel = ((d_f16 - d) / d).abs();
                if rel > 0.0 {
                    rep.scales_rounded += 1;
                }
                if rel > rep.max_rel_error {
                    rep.max_rel_error = rel;
                }
            }
        }
    }
    Ok(rep)
}

/// A half/bfloat/float value as f64 without sharing code with `native::quant` (independent reference).
fn ref_value(b: &[u8], i: usize, d: StDtype) -> Result<f64, String> {
    match d {
        StDtype::F32 => Ok(f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as f64),
        StDtype::BF16 => Ok(f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16) as f64),
        StDtype::F16 => {
            let h = u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32;
            let (neg, e, m) = ((h >> 15) & 1 == 1, ((h >> 10) & 31) as i32, (h & 1023) as f64);
            let mag = if e == 0 {
                m * 2f64.powi(-24)
            } else if e == 31 {
                if m == 0.0 {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else {
                (1.0 + m / 1024.0) * 2f64.powi(e - 15)
            };
            Ok(if neg { -mag } else { mag })
        }
        _ => Err(coded("err_st_dtype", &[], "MLX scales/biases must be F16, BF16 or F32")),
    }
}

/// Independent float reference (tests): `out[r * cols + c] = scale * q + bias` for any `bits` in 2..=8 (continuous
/// little-endian bit stream, SPEC.md section 3). Written so that it shares no code with `repack_q4_1`.
#[allow(clippy::too_many_arguments)]
pub fn dequant_ref(
    packed: &[u8],
    scales: &[u8],
    scale_dtype: StDtype,
    biases: &[u8],
    bias_dtype: StDtype,
    rows: usize,
    cols: usize,
    bits: u32,
    group: usize,
    out: &mut [f32],
) -> Result<(), String> {
    if !(2..=8).contains(&bits) {
        return Err(coded("err_mlx_bits", &[&bits.to_string()], format!("{bits}-bit MLX models are not supported")));
    }
    if group == 0 || cols == 0 || cols % group != 0 || cols.checked_mul(bits as usize).is_none_or(|n| n % 32 != 0) {
        return Err(coded("err_mlx_group", &[&group.to_string(), &cols.to_string()], "unsupported MLX group size"));
    }
    let gpr = cols / group;
    let (ssz, bsz) = (dtype_size(scale_dtype)?, dtype_size(bias_dtype)?);
    let row_bytes = cols * bits as usize / 8;
    let ok = rows.checked_mul(row_bytes) == Some(packed.len())
        && rows.checked_mul(gpr).and_then(|n| n.checked_mul(ssz)) == Some(scales.len())
        && rows.checked_mul(gpr).and_then(|n| n.checked_mul(bsz)) == Some(biases.len())
        && rows.checked_mul(cols) == Some(out.len());
    if !ok {
        return Err(bad_size("dequant_ref length"));
    }
    for r in 0..rows {
        let words = &packed[r * row_bytes..(r + 1) * row_bytes];
        for c in 0..cols {
            // stream bit p of the row lives in byte p/8, bit p%8 (little-endian words = bytes in file order)
            let mut q = 0u32;
            for k in 0..bits as usize {
                let p = c * bits as usize + k;
                q |= (((words[p / 8] >> (p % 8)) & 1) as u32) << k;
            }
            let gi = r * gpr + c / group;
            let (s, b) = (ref_value(scales, gi, scale_dtype)?, ref_value(biases, gi, bias_dtype)?);
            out[r * cols + c] = (s * q as f64 + b) as f32;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfmodel::testkit::{bf16_bytes, f16_bytes, rand_f32};
    use crate::hfmodel::testkit_mlx::quantize_ref;
    use crate::native::gguf::Dtype;

    fn code(e: &str) -> String {
        crate::errcode::parse(e).map(|p| p.0).unwrap_or_else(|| e.to_string())
    }

    fn words(b: &[u8]) -> Vec<String> {
        b.chunks_exact(4).map(|c| format!("{:08X}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect()
    }

    fn hex_words(s: &str) -> Vec<u8> {
        s.split_whitespace().flat_map(|w| u32::from_str_radix(w, 16).unwrap().to_le_bytes()).collect()
    }

    fn half(b: &[u8]) -> u16 {
        u16::from_le_bytes([b[0], b[1]])
    }

    /// Brute-force nearest f16 (ties to the even pattern) of a finite value inside the f16 range, as bits.
    fn nearest_f16(v: f64) -> u16 {
        let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
        let a = v.abs();
        let val = |h: u16| ref_value(&h.to_le_bytes(), 0, StDtype::F16).unwrap();
        // largest h in 0..=0x7BFF with val(h) <= a
        let (mut lo, mut hi) = (0u16, 0x7BFFu16);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if val(mid) <= a {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let h = if lo < 0x7BFF {
            let (dl, dh) = (a - val(lo), val(lo + 1) - a);
            if dl < dh || (dl == dh && lo % 2 == 0) {
                lo
            } else {
                lo + 1
            }
        } else {
            lo
        };
        sign | h
    }

    fn half_bytes(h: u16) -> [u8; 2] {
        h.to_le_bytes()
    }

    fn q41_deq(out: &[u8]) -> Vec<f32> {
        let mut v = vec![0f32; out.len() / 20 * 32];
        crate::native::quant::dequant_row(Dtype::Q4_1, out, &mut v);
        v
    }

    // ---- SPEC.md section 7 (A is ground truth by hand, B..F are regression vectors of the spec) ----

    #[test]
    fn example_a_by_hand() {
        let w: Vec<f32> = (0..64).map(|i| 0.5 * (i % 16) as f32 - 3.5).collect();
        let packed = hex_words("89ABCDEF 01234567 89ABCDEF 01234567 89ABCDEF 01234567 89ABCDEF 01234567");
        let (scales, biases) = (vec![0x00, 0xB8], vec![0x00, 0x44]); // -0.5, 4.0 in f16
        // the hand numbers are also what the reference quantizer produces
        let r = quantize_ref(&w, 1, 64, 4, 64, StDtype::F16).unwrap();
        assert_eq!((r.packed.clone(), r.scales.clone(), r.biases.clone()), (packed.clone(), scales.clone(), biases.clone()));
        let mut out = vec![0u8; 40];
        let rep = repack_q4_1(&packed, &scales, StDtype::F16, &biases, StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
        assert_eq!(rep, RepackReport::default());
        for b in 0..2 {
            let blk = &out[b * 20..(b + 1) * 20];
            assert_eq!((half(&blk[0..2]), half(&blk[2..4])), (0xB800, 0x4400));
            // element j has q = 15 - (j % 16), also for j + 16: both nibbles equal
            for j in 0..16 {
                assert_eq!(blk[4 + j], 0x11 * (15 - j as u8), "block {b} byte {j}");
            }
        }
        assert_eq!(q41_deq(&out), w, "A reconstructs with zero error");
    }

    fn vec_b() -> Vec<f32> {
        (0..64).map(|i| (i as f32 - 16.0) / 8.0).collect()
    }

    #[test]
    fn examples_b_to_e() {
        let b = quantize_ref(&vec_b(), 1, 64, 4, 64, StDtype::F16).unwrap();
        assert_eq!(words(&b.packed).join(" "), "DDEEEEFF BBCCCCDD 9AAAABBB 78888999 66667777 44445555 22233334 00011112");
        assert_eq!((half(&b.scales), half(&b.biases)), (0xB846, 0x45E0));
        let c: Vec<f32> = vec_b().iter().map(|v| -v).collect();
        let c = quantize_ref(&c, 1, 64, 4, 64, StDtype::F16).unwrap();
        assert_eq!(c.packed, b.packed);
        assert_eq!((half(&c.scales), half(&c.biases)), (0x3846, 0xC5E0));
        let d = quantize_ref(&[0.75; 64], 1, 64, 4, 64, StDtype::F16).unwrap();
        assert_eq!((half(&d.scales), half(&d.biases), d.packed.iter().all(|x| *x == 0)), (0x8002, 0x3A00, true));
        let e = quantize_ref(&[0.0; 64], 1, 64, 4, 64, StDtype::F16).unwrap();
        assert_eq!((half(&e.scales), half(&e.biases), e.packed.iter().all(|x| *x == 0)), (0x8002, 0x0000, true));
        // B/C/D/E through repack and back: the dequantized values equal the reference decoder (first values of the spec for B)
        for x in [&b, &c, &d, &e] {
            let mut out = vec![0u8; 40];
            repack_q4_1(&x.packed, &x.scales, StDtype::F16, &x.biases, StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
            let mut r = vec![0f32; 64];
            dequant_ref(&x.packed, &x.scales, StDtype::F16, &x.biases, StDtype::F16, 1, 64, 4, 64, &mut r).unwrap();
            assert_eq!(q41_deq(&out), r);
        }
        let mut r = vec![0f32; 64];
        dequant_ref(&b.packed, &b.scales, StDtype::F16, &b.biases, StDtype::F16, 1, 64, 4, 64, &mut r).unwrap();
        assert_eq!(&r[..2], &[-2.1376953125, -2.1376953125]);
        assert_eq!(&r[2..6], &[-1.603515625; 4]);
        assert_eq!(&r[6..8], &[-1.0693359375; 2]);
        assert_eq!(r[63], 5.875);
    }

    #[test]
    fn example_f_other_bit_widths() {
        let f: Vec<f32> = (0..64).map(|i| ((((i * 37) % 64) as i32 - 20) as f32) / 16.0).collect();
        assert_eq!(&f[..4], &[-1.25, 1.0625, -0.625, 1.6875]);
        let cases: [(u32, u16, u16, &str, &[u8]); 4] = [
            (6, 0xAC00, 0x4160, "AB4356BF DC97F211 539783A0 9B0252AF D887B11D 1293B363 8BC15E9F D4B77019 D19FA322 BB805A8F D0A73315 909B93E1", &[63, 26, 53, 16, 43, 6, 33, 60]),
            (5, 0xB018, 0x4160, "075469BF 1A1B0BEC 48B7571E 23AA34D0 150F967A 265BAB8F 12593B70 0AA7CB3D 333617D8 912C9DB8", &[31, 13, 26, 8, 21, 3, 16, 29]),
            (3, 0xB84D, 0x4160, "B3F0D59F 310D5D8A 1567E1AB 56621CBC F86ACFC3 86AEC539", &[7, 3, 6, 2, 5, 1, 4, 7]),
            (2, 0xBD60, 0x4160, "7499E267 26789D22 9E27499D 89D26749", &[3, 1, 2, 1, 2, 0, 2, 3]),
        ];
        for (bits, s, b, w, q8) in cases {
            let r = quantize_ref(&f, 1, 64, bits, 64, StDtype::F16).unwrap();
            assert_eq!(words(&r.packed).join(" "), w, "{bits}-bit words");
            assert_eq!((half(&r.scales), half(&r.biases)), (s, b), "{bits}-bit scale/bias");
            assert_eq!(&r.q[..8], q8, "{bits}-bit q");
            // the independent decoder reads the spec's words back to the same codes
            let mut d = vec![0f32; 64];
            dequant_ref(&hex_words(w), &r.scales, StDtype::F16, &r.biases, StDtype::F16, 1, 64, bits, 64, &mut d).unwrap();
            let sc = ref_value(&r.scales, 0, StDtype::F16).unwrap();
            let bi = ref_value(&r.biases, 0, StDtype::F16).unwrap();
            for i in 0..64 {
                assert_eq!(d[i], (sc * r.q[i] as f64 + bi) as f32, "{bits}-bit element {i}");
            }
        }
        let r8 = quantize_ref(&f, 1, 64, 8, 64, StDtype::F16).unwrap();
        assert_eq!(half(&r8.scales), 0xA3E8);
        assert_eq!(&r8.q[..8], &[255, 105, 214, 65, 174, 24, 134, 243]);
        assert_eq!(&words(&r8.packed)[..4].join(" "), "41D669FF F38618AE A235CA5D 51E7790C");
    }

    // ---- repack against the independent reference ----

    fn check_repack(rows: usize, cols: usize, group: usize, dtype: StDtype, amp: f32, seed: u64, perm: Option<&[u32]>) {
        let w = rand_f32(seed, rows * cols, amp);
        let r = quantize_ref(&w, rows, cols, 4, group, dtype).unwrap();
        let mut out = vec![0u8; rows * cols / 32 * 20];
        let rep = repack_q4_1(&r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, group, perm, &mut out).unwrap();
        let gpr = cols / group;
        let bpr = cols / 32;
        for r_out in 0..rows {
            let src = perm.map_or(r_out, |p| p[r_out] as usize);
            for c in 0..cols {
                let (blk, k) = (c / 32, c % 32);
                let b = &out[(r_out * bpr + blk) * 20..][..20];
                let nib = if k < 16 { b[4 + k] & 15 } else { b[4 + k - 16] >> 4 };
                assert_eq!(nib, r.q[src * cols + c], "q at row {r_out} col {c}");
                // d and m are the f16 of the group's scale/bias (exact for f16, nearest for bf16)
                let gi = src * gpr + c / group;
                let (sv, bv) = match dtype {
                    StDtype::F16 => (half(&r.scales[2 * gi..]) as u64, half(&r.biases[2 * gi..]) as u64),
                    _ => (
                        nearest_f16(ref_value(&r.scales, gi, dtype).unwrap()) as u64,
                        nearest_f16(ref_value(&r.biases, gi, dtype).unwrap()) as u64,
                    ),
                };
                assert_eq!((half(&b[0..2]) as u64, half(&b[2..4]) as u64), (sv, bv), "d/m at row {r_out} col {c}");
            }
        }
        // the engine's Q4_1 payload decoded by dequant_row equals the reference reconstruction in f64 of the SAME f16 values
        let deq = q41_deq(&out);
        let (mut max_diff, mut max_tol) = (0f64, 0f64);
        for r_out in 0..rows {
            let src = perm.map_or(r_out, |p| p[r_out] as usize);
            for c in 0..cols {
                let gi = src * gpr + c / group;
                let blk = &out[(r_out * bpr + c / 32) * 20..];
                let (d, m) = (ref_value(&blk[0..2], 0, StDtype::F16).unwrap(), ref_value(&blk[2..4], 0, StDtype::F16).unwrap());
                let q = r.q[src * cols + c] as f64;
                assert_eq!(deq[r_out * cols + c], (d * q + m) as f32, "dequant_row row {r_out} col {c}");
                // and it stays within the f16 rounding of the original reconstruction
                let (s0, b0) = (ref_value(&r.scales, gi, dtype).unwrap(), ref_value(&r.biases, gi, dtype).unwrap());
                let orig = s0 * q + b0;
                max_diff = max_diff.max((deq[r_out * cols + c] as f64 - orig).abs());
                max_tol = max_tol.max((d - s0).abs() * 15.0 + (m - b0).abs());
            }
        }
        assert!(max_diff <= max_tol + 1e-6, "{max_diff} vs {max_tol}");
        if dtype == StDtype::F16 {
            assert_eq!(rep, RepackReport::default());
            // F16 case: the engine decode equals dequant_ref strictly
            let mut dr = vec![0f32; rows * cols];
            // unpermuted reference, permuted by row
            dequant_ref(&r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, 4, group, &mut dr).unwrap();
            for r_out in 0..rows {
                let src = perm.map_or(r_out, |p| p[r_out] as usize);
                assert_eq!(&deq[r_out * cols..(r_out + 1) * cols], &dr[src * cols..(src + 1) * cols]);
            }
        }
    }

    #[test]
    fn repack_matches_reference_all_groups_and_dtypes() {
        for (i, group) in [32usize, 64, 128].into_iter().enumerate() {
            for dtype in [StDtype::F16, StDtype::BF16, StDtype::F32] {
                check_repack(5, 256, group, dtype, 0.7, 10 + i as u64, None);
            }
        }
        // a row of one 32-wide group, and a 640-wide row (g32 and g64 only: 640 = 5 * 128)
        check_repack(3, 32, 32, StDtype::F16, 3.0, 77, None);
        check_repack(2, 640, 64, StDtype::BF16, 0.02, 78, None);
        check_repack(2, 640, 128, StDtype::F16, 5.0, 79, None);
    }

    #[test]
    fn repack_q4_1_is_the_one_the_spec_calls_repack() {
        // the name the T3 contract uses: Q4_1 payload of a 2-row tensor equals the by-hand layout for example A, row 1 = row 0
        let packed = hex_words("89ABCDEF 01234567 89ABCDEF 01234567 89ABCDEF 01234567 89ABCDEF 01234567");
        let (mut p2, mut s2, mut b2) = (packed.clone(), vec![0x00, 0xB8], vec![0x00, 0x44]);
        p2.extend(&packed);
        s2.extend([0x00, 0xB8]);
        b2.extend([0x00, 0x44]);
        let mut out = vec![0u8; 80];
        repack_q4_1(&p2, &s2, StDtype::F16, &b2, StDtype::F16, 2, 64, 64, None, &mut out).unwrap();
        assert_eq!(&out[..40], &out[40..]);
    }

    #[test]
    fn repack_q4_1_example_and_reference() {
        // named per the contract (T3 waits for this one): the by-hand example A, then the full reference comparison
        example_a_by_hand();
        repack_matches_reference_all_groups_and_dtypes();
    }

    #[test]
    fn row_permutation_moves_weight_scales_and_biases_together() {
        let perm = [3u32, 0, 5, 1, 4, 2];
        for dtype in [StDtype::F16, StDtype::BF16] {
            check_repack(6, 128, 64, dtype, 1.0, 31, Some(&perm));
            check_repack(6, 128, 32, dtype, 1.0, 32, Some(&perm));
        }
        // identity permutation == no permutation
        let w = rand_f32(5, 4 * 64, 1.0);
        let r = quantize_ref(&w, 4, 64, 4, 64, StDtype::F16).unwrap();
        let (mut a, mut b) = (vec![0u8; 160], vec![0u8; 160]);
        repack_q4_1(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, None, &mut a).unwrap();
        repack_q4_1(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, Some(&[0, 1, 2, 3]), &mut b).unwrap();
        assert_eq!(a, b);
        // not a valid permutation input: wrong length / out of range
        let mut c = vec![0u8; 160];
        for p in [&[0u32, 1, 2][..], &[0, 1, 2, 4][..]] {
            let e = repack_q4_1(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, Some(p), &mut c).unwrap_err();
            assert_eq!(code(&e), "err_st_bounds");
        }
    }

    #[test]
    fn f16_conversion_is_exact_and_nearest() {
        // every finite f16 survives f16 -> f32 -> f16
        for h in 0..=0xFFFFu16 {
            if (h >> 10) & 31 == 31 {
                continue;
            }
            let v = ref_value(&h.to_le_bytes(), 0, StDtype::F16).unwrap() as f32;
            assert_eq!(crate::native::quant::f16_to_f32(h), v);
            match to_f16_checked(v, "x") {
                Ok((b, rounded, rel)) => assert_eq!((b, rounded, rel), (h, false, 0.0), "pattern {h:04X}"),
                Err(_) => panic!("finite f16 {h:04X} refused"),
            }
        }
        // every bf16 inside the range: nearest f16 (brute force), or the error when a nonzero value becomes zero
        let mut rounded_seen = 0;
        for h in 0..=0xFFFFu16 {
            let v = f32::from_bits((h as u32) << 16);
            if !v.is_finite() || v.abs() > 65504.0 {
                assert_eq!(code(&to_f16_checked(v, "x").unwrap_err()), "err_mlx_scale_range", "bf16 {h:04X}");
                continue;
            }
            let near = nearest_f16(v as f64);
            if v != 0.0 && near & 0x7FFF == 0 {
                // underflow: flushed to (signed) zero, counted as rounded with relative error 1
                assert_eq!(to_f16_checked(v, "x").unwrap(), (near, true, 1.0), "bf16 {h:04X} underflow");
                continue;
            }
            let (b, rounded, rel) = to_f16_checked(v, "x").unwrap();
            assert_eq!(b, near, "bf16 {h:04X} = {v}");
            if rounded {
                rounded_seen += 1;
                assert!(rel > 0.0 && rel <= 1.0, "rel {rel} for {v}");
            }
        }
        assert!(rounded_seen > 100, "the subnormal-f16 region has to be exercised ({rounded_seen})");
    }

    #[test]
    fn bf16_scales_round_and_are_counted() {
        // 1e-5 is a bf16 value with more precision than the f16 subnormals have: rounded and counted
        let (scales, biases) = (bf16_bytes(&[3.3e-6]), bf16_bytes(&[0.5]));
        let mut out = vec![0u8; 40];
        let rep = repack_q4_1(&[0u8; 32], &scales, StDtype::BF16, &biases, StDtype::BF16, 1, 64, 64, None, &mut out).unwrap();
        let v = ref_value(&scales, 0, StDtype::BF16).unwrap();
        let near = ref_value(&half_bytes(nearest_f16(v)), 0, StDtype::F16).unwrap();
        assert_eq!(rep.scales_rounded, 1, "{rep:?}");
        assert!((rep.max_rel_error as f64 - ((near - v) / v).abs()).abs() < 1e-6 && rep.max_rel_error > 0.0, "{rep:?}");
        assert_eq!(half(&out[0..2]), nearest_f16(v));
        // ordinary bf16 values (normal in f16) are exact: nothing rounded
        let w = rand_f32(3, 128, 1.0);
        let r = quantize_ref(&w, 2, 64, 4, 64, StDtype::BF16).unwrap();
        let mut out = vec![0u8; 80];
        let rep = repack_q4_1(&r.packed, &r.scales, StDtype::BF16, &r.biases, StDtype::BF16, 2, 64, 64, None, &mut out).unwrap();
        assert_eq!(rep, RepackReport::default());
    }

    #[test]
    fn scale_out_of_f16_range_is_refused() {
        let packed = vec![0u8; 32];
        let mut out = vec![0u8; 40];
        let run = |s: Vec<u8>, sd: StDtype, b: Vec<u8>, bd: StDtype, out: &mut [u8]| repack_q4_1(&packed, &s, sd, &b, bd, 1, 64, 64, None, out);
        let ok_s = f16_bytes(&[0.5]);
        // bf16 scale 1e5 and bf16 bias -1e5
        assert_eq!(code(&run(bf16_bytes(&[1e5]), StDtype::BF16, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_mlx_scale_range");
        assert_eq!(code(&run(ok_s.clone(), StDtype::F16, bf16_bytes(&[-1e5]), StDtype::BF16, &mut out).unwrap_err()), "err_mlx_scale_range");
        // bf16 65536 (the bf16 nearest to 65504) is out of range; f32 70000 too
        assert_eq!(code(&run(bf16_bytes(&[65536.0]), StDtype::BF16, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_mlx_scale_range");
        assert_eq!(code(&run(f32::to_le_bytes(70000.0).to_vec(), StDtype::F32, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_mlx_scale_range");
        // a nonzero value that becomes zero in f16 is flushed to zero, not refused (real DWQ files have them)
        let rep = run(bf16_bytes(&[8.38e-9]), StDtype::BF16, ok_s.clone(), StDtype::F16, &mut out).unwrap();
        assert_eq!(rep.scales_rounded, 1);
        assert_eq!(half(&out[0..2]) & 0x7FFF, 0);
        // NaN and inf
        assert_eq!(code(&run(bf16_bytes(&[f32::NAN]), StDtype::BF16, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_mlx_scale_range");
        assert_eq!(code(&run(vec![0x00, 0x7C], StDtype::F16, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_mlx_scale_range");
        // zero stays zero, the largest f16 passes, the edges of the range
        assert!(run(bf16_bytes(&[0.0]), StDtype::BF16, f16_bytes(&[65504.0]), StDtype::F16, &mut out).is_ok());
        assert!(run(f32::to_le_bytes(-65504.0).to_vec(), StDtype::F32, bf16_bytes(&[0.0]), StDtype::BF16, &mut out).is_ok());
        // the other dtypes are not scales
        assert_eq!(code(&run(vec![0; 4], StDtype::U32, ok_s.clone(), StDtype::F16, &mut out).unwrap_err()), "err_st_dtype");
    }

    #[test]
    fn bad_group_and_sizes_are_refused() {
        let packed = vec![0u8; 64];
        let (s, b) = (f16_bytes(&[1.0, 1.0]), f16_bytes(&[0.0, 0.0]));
        let mut out = vec![0u8; 80];
        let e = |g: usize, cols: usize, p: &[u8], s: &[u8], out: &mut [u8]| {
            code(&repack_q4_1(p, s, StDtype::F16, &b, StDtype::F16, 1, cols, g, None, out).unwrap_err())
        };
        assert_eq!(e(16, 128, &packed, &s, &mut out), "err_mlx_group");
        assert_eq!(e(48, 128, &packed, &s, &mut out), "err_mlx_group");
        assert_eq!(e(0, 128, &packed, &s, &mut out), "err_mlx_group");
        assert_eq!(e(64, 96, &packed, &s, &mut out), "err_mlx_group", "cols % group != 0");
        assert_eq!(e(64, 0, &packed, &s, &mut out), "err_mlx_group");
        // lengths
        assert_eq!(e(64, 128, &packed[1..], &s, &mut out[..80]), "err_st_bounds");
        assert_eq!(e(64, 128, &packed, &s[2..], &mut out[..80]), "err_st_bounds");
        assert_eq!(e(64, 128, &packed, &s, &mut out[..79]), "err_st_bounds");
        assert!(repack_q4_1(&packed, &s, StDtype::F16, &b, StDtype::F16, 1, 128, 64, None, &mut out).is_ok());
        // huge sizes never overflow or panic
        let huge = repack_q4_1(&[], &[], StDtype::F16, &[], StDtype::F16, usize::MAX, 64, 64, None, &mut []);
        assert_eq!(code(&huge.unwrap_err()), "err_st_bounds");
    }

    // ---- spec_of / requantize_q8_0 ----

    #[test]
    fn spec_of_real_shapes_and_refusals() {
        let d = Some(QuantSpec { bits: 4, group: 64 });
        let ok = QuantSpec { bits: 4, group: 64 };
        // Qwen2.5-0.5B (embed, down_proj), Llama-3.2-1B, Qwen3-8B lm_head, from the real headers of SPEC.md section 8
        assert_eq!(spec_of(&[151936, 112], &[151936, 14], d), Ok(ok));
        assert_eq!(spec_of(&[896, 608], &[896, 76], d), Ok(ok));
        assert_eq!(spec_of(&[128256, 256], &[128256, 32], d), Ok(ok));
        assert_eq!(spec_of(&[151936, 512], &[151936, 64], None), Ok(ok), "no config default: group 64 is the MLX default");
        // 4-bit g32 and g128 are found by the shapes (896 cols)
        // (with the default of the config they come from; the shapes alone also fit 2-bit g64 / 2-bit g256)
        assert_eq!(spec_of(&[10, 112], &[10, 28], Some(QuantSpec { bits: 4, group: 32 })), Ok(QuantSpec { bits: 4, group: 32 }));
        assert_eq!(spec_of(&[10, 112], &[10, 7], Some(QuantSpec { bits: 4, group: 128 })), Ok(QuantSpec { bits: 4, group: 128 }));
        // knowing cols removes the ambiguity: the same shapes, any default
        assert_eq!(spec_with_cols(&[10, 112], &[10, 28], 896), Ok(QuantSpec { bits: 4, group: 32 }));
        assert_eq!(spec_with_cols(&[10, 112], &[10, 14], 896), Ok(ok));
        assert_eq!(spec_with_cols(&[10, 112], &[10, 7], 896), Ok(QuantSpec { bits: 4, group: 128 }));
        assert_eq!(spec_with_cols(&[10, 224], &[10, 14], 896), Ok(QuantSpec { bits: 8, group: 64 }));
        // the other widths of this task: 6-bit (168 words), 3-bit (84), 2-bit (56), 5-bit (140) of the same 896 columns
        for (pc, bits) in [(168usize, 6u32), (84, 3), (56, 2), (140, 5)] {
            assert_eq!(spec_with_cols(&[10, pc], &[10, 14], 896), Ok(QuantSpec { bits, group: 64 }), "pc {pc}");
        }
        // 7 bits (196 words) and 1 bit (28 words) have no format: refused with the width
        for (pc, bits) in [(196usize, "7"), (28, "1")] {
            let e = spec_with_cols(&[10, pc], &[10, 14], 896).unwrap_err();
            let (c, args, _) = crate::errcode::parse(&e).unwrap();
            assert_eq!((c.as_str(), args.as_slice()), ("err_mlx_bits", &[bits.to_string()][..]), "pc {pc}");
        }
        assert_eq!(code(&spec_with_cols(&[10, 112], &[10, 56], 896).unwrap_err()), "err_mlx_group");
        assert_eq!(code(&spec_with_cols(&[10, 113], &[10, 14], 896).unwrap_err()), "err_mlx_group");
        // 8-bit (896 cols, g64) is supported since D154 (the config default is 4-bit g64: same group wins)
        assert_eq!(spec_of(&[10, 224], &[10, 14], d), Ok(QuantSpec { bits: 8, group: 64 }));
        assert_eq!(spec_of(&[10, 224], &[10, 14], Some(QuantSpec { bits: 8, group: 64 })), Ok(QuantSpec { bits: 8, group: 64 }));
        // the same shapes through spec_of (no cols; the config default 4-bit g64 picks the group 64 candidate)
        for (pc, bits) in [(168usize, 6u32), (84, 3), (56, 2), (140, 5)] {
            assert_eq!(spec_of(&[10, pc], &[10, 14], d), Ok(QuantSpec { bits, group: 64 }), "pc {pc}");
        }
        // inconsistent shapes: rank, rows, no (bits, group) fits
        for (w, s) in [(&[10usize, 112][..], &[10usize, 5][..]), (&[10, 112], &[11, 14]), (&[10, 112, 1], &[10, 14]), (&[10], &[10, 14]), (&[10, 0], &[10, 14]), (&[10, 112], &[10, 0])] {
            assert_eq!(code(&spec_of(w, s, d).unwrap_err()), "err_mlx_group", "{w:?} {s:?}");
        }
        // group 16 / 48 shapes: no candidate with those groups
        assert!(spec_of(&[10, 56], &[10, 56], d).is_err());
    }

    // ---- 8-bit -> Q8_0 (D154) ----

    /// Plain reference of the Q8_0 block bytes of the values (the engine's quantizer, written again).
    fn q8_ref(v: &[f32]) -> Vec<u8> {
        let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut o = crate::native::f16::f32_to_f16(d).to_le_bytes().to_vec();
        o.extend(v.iter().map(|x| (x * id).round() as i8 as u8));
        o
    }

    fn check_q8(rows: usize, cols: usize, group: usize, dtype: StDtype, amp: f32, seed: u64, perm: Option<&[u32]>) -> RepackReport {
        check_q8_bits(8, rows, cols, group, dtype, amp, seed, perm)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_q8_bits(bits: u32, rows: usize, cols: usize, group: usize, dtype: StDtype, amp: f32, seed: u64, perm: Option<&[u32]>) -> RepackReport {
        let w = rand_f32(seed, rows * cols, amp);
        let r = quantize_ref(&w, rows, cols, bits, group, dtype).unwrap();
        let mut out = vec![0u8; rows * cols / 32 * 34];
        let rep = requantize_q8_0_bits(bits, &r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, group, perm, &mut out).unwrap();
        // the independent decoder of the MLX layout gives the values the folder means
        let mut deq = vec![0f32; rows * cols];
        dequant_ref(&r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, bits, group, &mut deq).unwrap();
        let bpr = cols / 32;
        for r_out in 0..rows {
            let src = perm.map_or(r_out, |p| p[r_out] as usize);
            for b in 0..bpr {
                let want = q8_ref(&deq[src * cols + b * 32..src * cols + b * 32 + 32]);
                assert_eq!(&out[(r_out * bpr + b) * 34..][..34], &want[..], "block {b} of row {r_out}");
            }
        }
        // bounded extra error: every value moved by at most half the new step (plus the f16 rounding of the step)
        let mut dec = vec![0f32; rows * cols];
        crate::native::quant::dequant_row(Dtype::Q8_0, &out, &mut dec);
        for r_out in 0..rows {
            let src = perm.map_or(r_out, |p| p[r_out] as usize);
            for b in 0..bpr {
                let blk = &deq[src * cols + b * 32..src * cols + b * 32 + 32];
                let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
                let d = amax / 127.0;
                for j in 0..32 {
                    let e = (dec[r_out * cols + b * 32 + j] - blk[j]).abs();
                    assert!(e <= d * 0.5 * 1.01 + amax * 1e-3, "error {e} > half step {d}");
                }
            }
        }
        rep
    }

    #[test]
    fn requantize_q8_0_matches_the_plain_reference_and_the_error_bound() {
        for (i, group) in [32usize, 64, 128].into_iter().enumerate() {
            for dtype in [StDtype::F16, StDtype::BF16, StDtype::F32] {
                check_q8(5, 256, group, dtype, 0.7, 40 + i as u64, None);
            }
        }
        check_q8(3, 32, 32, StDtype::F16, 3.0, 91, None);
        check_q8(2, 640, 64, StDtype::BF16, 0.02, 92, None);
        // a constant group (scale 1e-7 floor, bias = the value) and an all-zero row
        let w = vec![0.75f32; 64];
        let r = quantize_ref(&w, 1, 64, 8, 64, StDtype::F16).unwrap();
        let mut out = vec![0u8; 68];
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
        let mut dec = vec![0f32; 64];
        crate::native::quant::dequant_row(Dtype::Q8_0, &out, &mut dec);
        assert!(dec.iter().all(|v| (v - 0.75).abs() < 0.75 / 127.0), "{dec:?}");
        let r = quantize_ref(&[0.0; 64], 1, 64, 8, 64, StDtype::F16).unwrap();
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
        assert!(out.iter().all(|b| *b == 0));
    }

    #[test]
    fn requantize_q8_0_moves_rows_with_the_permutation() {
        let perm = [3u32, 0, 5, 1, 4, 2];
        for dtype in [StDtype::F16, StDtype::BF16] {
            check_q8(6, 128, 64, dtype, 1.0, 51, Some(&perm));
            check_q8(6, 128, 32, dtype, 1.0, 52, Some(&perm));
        }
        let r = quantize_ref(&rand_f32(5, 4 * 64, 1.0), 4, 64, 8, 64, StDtype::F16).unwrap();
        let (mut a, mut b) = (vec![0u8; 4 * 68], vec![0u8; 4 * 68]);
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, None, &mut a).unwrap();
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, Some(&[0, 1, 2, 3]), &mut b).unwrap();
        assert_eq!(a, b);
        for p in [&[0u32, 1, 2][..], &[0, 1, 2, 4][..]] {
            let e = requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 64, 64, Some(p), &mut a).unwrap_err();
            assert_eq!(code(&e), "err_st_bounds");
        }
    }

    #[test]
    fn requantize_q8_0_refuses_bad_input() {
        let packed = vec![0u8; 128];
        let (s, b) = (f16_bytes(&[1.0, 1.0]), f16_bytes(&[0.0, 0.0]));
        let mut out = vec![0u8; 4 * 34];
        let run = |g: usize, cols: usize, p: &[u8], s: &[u8], b: &[u8], out: &mut [u8]| code(&requantize_q8_0(p, s, StDtype::F16, b, StDtype::F16, 1, cols, g, None, out).unwrap_err());
        assert_eq!(run(16, 128, &packed, &s, &b, &mut out), "err_mlx_group");
        assert_eq!(run(64, 96, &packed, &s, &b, &mut out), "err_mlx_group");
        assert_eq!(run(64, 128, &packed[1..], &s, &b, &mut out), "err_st_bounds");
        assert_eq!(run(64, 128, &packed, &s[2..], &b, &mut out), "err_st_bounds");
        assert_eq!(run(64, 128, &packed, &s, &b, &mut out[1..]), "err_st_bounds");
        assert!(requantize_q8_0(&packed, &s, StDtype::F16, &b, StDtype::F16, 1, 128, 64, None, &mut out).is_ok());
        // a scale that makes a dequantized value infinite / NaN, and a block scale that underflows f16
        let inf = vec![0xFF, 0x7B]; // 65504
        let e = requantize_q8_0(&packed, &f16_bytes(&[1.0, 1.0]), StDtype::F16, &f16_bytes(&[f32::NAN, 0.0]), StDtype::F16, 1, 128, 64, None, &mut out).unwrap_err();
        assert_eq!(code(&e), "err_mlx_scale_range");
        let _ = inf;
        let tiny = vec![1u8; 128];
        // all weights far below the f16 resolution: the block becomes zeros instead of refusing the model
        assert!(requantize_q8_0(&tiny, &bf16_bytes(&[1e-30, 1e-30]), StDtype::BF16, &bf16_bytes(&[0.0, 0.0]), StDtype::BF16, 1, 128, 64, None, &mut out).is_ok());
        // huge sizes never overflow or panic
        let huge = requantize_q8_0(&[], &[], StDtype::F16, &[], StDtype::F16, usize::MAX, 64, 64, None, &mut []);
        assert_eq!(code(&huge.unwrap_err()), "err_st_bounds");
    }

    #[test]
    fn eight_bit_is_exact_when_the_block_is_one_step_grid() {
        // symmetric group: bias = -127.5 * scale does not exist in MLX (bias is an edge), but a group whose codes are 0 and 255 only
        // maps to Q8_0 values -amax / +amax: a hand check of the bound that the doc states (step <= 2x the source step)
        let w: Vec<f32> = (0..64).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
        let r = quantize_ref(&w, 1, 64, 8, 64, StDtype::F16).unwrap();
        let mut out = vec![0u8; 68];
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
        let mut dec = vec![0f32; 64];
        crate::native::quant::dequant_row(Dtype::Q8_0, &out, &mut dec);
        for (a, b) in dec.iter().zip(&w) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
    }

    // ---- dequant_ref itself (any bits) ----

    #[test]
    fn dequant_ref_any_bits_roundtrips_the_reference_quantizer() {
        for bits in [2u32, 3, 4, 5, 6, 8] {
            for group in [32usize, 64, 128] {
                let (rows, cols) = (3, 256);
                let w = rand_f32(900 + bits as u64, rows * cols, 1.0);
                let r = quantize_ref(&w, rows, cols, bits, group, StDtype::BF16).unwrap();
                let mut out = vec![0f32; rows * cols];
                dequant_ref(&r.packed, &r.scales, StDtype::BF16, &r.biases, StDtype::BF16, rows, cols, bits, group, &mut out).unwrap();
                for i in 0..rows * cols {
                    let gi = (i / cols) * (cols / group) + (i % cols) / group;
                    let s = ref_value(&r.scales, gi, StDtype::BF16).unwrap();
                    let b = ref_value(&r.biases, gi, StDtype::BF16).unwrap();
                    assert_eq!(out[i], (s * r.q[i] as f64 + b) as f32);
                    // and the value is close to the original (within about half a step plus the bf16 rounding of scale/bias)
                    let n_bins = ((1u64 << bits) - 1) as f64;
                    let tol = s.abs() * (1.0 + n_bins / 128.0) + b.abs() / 128.0 + 1e-6;
                    assert!(((out[i] - w[i]) as f64).abs() <= tol, "bits {bits} i {i}");
                }
            }
        }
        for (bits, ok) in [(1u32, false), (9, false), (7, true)] {
            let mut o = vec![0f32; 32];
            let r = dequant_ref(&[0u8; 28], &f16_bytes(&[1.0]), StDtype::F16, &f16_bytes(&[0.0]), StDtype::F16, 1, 32, bits, 32, &mut o);
            assert_eq!(r.is_ok(), ok, "bits {bits}: {r:?}");
        }
    }

    // ---- 2, 3, 5 and 6 bits (this task) ----

    /// Hand-derived layouts of the widths that straddle bytes: codes written as the stream they make, LSB first.
    #[test]
    fn unpack_codes_hand_layouts() {
        let un = |bytes: &[u8], bits: u32, n: usize| {
            let mut o = vec![0u8; n];
            unpack_codes(bytes, bits, &mut o);
            o
        };
        // 3 bits: codes 0..7 = 0 | 1<<3 | 2<<6 | ... | 7<<21 = 0xFAC688 -> bytes 88 C6 FA (three bytes for eight codes)
        assert_eq!(un(&[0x88, 0xC6, 0xFA], 3, 8), [0, 1, 2, 3, 4, 5, 6, 7]);
        // 6 bits: codes 1,2,3,4 = 1 | 2<<6 | 3<<12 | 4<<18 = 0x103081 -> bytes 81 30 10 (three bytes for four codes)
        assert_eq!(un(&[0x81, 0x30, 0x10], 6, 4), [1, 2, 3, 4]);
        // 5 bits: codes 1..8 in five bytes 41 0C 52 CC 41; and 31,0,17,2,9,30,1,16 in 1F 44 91 7C 80
        assert_eq!(un(&[0x41, 0x0C, 0x52, 0xCC, 0x41], 5, 8), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(un(&[0x1F, 0x44, 0x91, 0x7C, 0x80], 5, 8), [31, 0, 17, 2, 9, 30, 1, 16]);
        // 2 bits (4 codes per byte, LSB first): 0b11_10_01_00 = 0xE4
        assert_eq!(un(&[0xE4], 2, 4), [0, 1, 2, 3]);
        // the aligned widths: 4 bits (low nibble first) and 8 bits
        assert_eq!(un(&[0x21, 0x43], 4, 4), [1, 2, 3, 4]);
        assert_eq!(un(&[9, 200], 8, 2), [9, 200]);
    }

    /// The unpacker against the independent quantizer's codes for every width, row length and many rows (rows do not share
    /// bytes: a row has `cols * bits / 8` bytes).
    #[test]
    fn unpack_codes_equals_the_reference_codes() {
        for bits in [2u32, 3, 4, 5, 6, 8] {
            for cols in [32usize, 64, 96, 160] {
                let (rows, group) = (3, 32);
                let w = rand_f32(100 + bits as u64 + cols as u64, rows * cols, 1.0);
                let r = quantize_ref(&w, rows, cols, bits, group, StDtype::F16).unwrap();
                let row_bytes = cols * bits as usize / 8;
                for row in 0..rows {
                    let mut got = vec![0u8; cols];
                    unpack_codes(&r.packed[row * row_bytes..(row + 1) * row_bytes], bits, &mut got);
                    assert_eq!(&got[..], &r.q[row * cols..(row + 1) * cols], "{bits} bits, {cols} cols, row {row}");
                }
            }
        }
    }

    fn deq_blocks(dtype: Dtype, out: &[u8], n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        crate::native::quant::dequant_row(dtype, out, &mut v);
        v
    }

    /// The exact mappings (2, 3, 4 -> Q4_1; 5 -> Q5_1): codes and f16 scales equal the reference's, and the engine's own
    /// decoder returns `d * q + m` of those; for f16 scales also equal to the independent `dequant_ref` of the file.
    #[allow(clippy::too_many_arguments)]
    fn check_exact(bits: u32, rows: usize, cols: usize, group: usize, dtype: StDtype, amp: f32, seed: u64, perm: Option<&[u32]>) {
        let w = rand_f32(seed, rows * cols, amp);
        let r = quantize_ref(&w, rows, cols, bits, group, dtype).unwrap();
        let (target, blk) = if bits == 5 { (Dtype::Q5_1, 24) } else { (Dtype::Q4_1, 20) };
        assert_eq!(target_dtype(bits).unwrap(), target);
        let mut out = vec![0u8; rows * cols / 32 * blk];
        let rep = repack_affine(bits, &r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, group, perm, &mut out).unwrap();
        let deq = deq_blocks(target, &out, rows * cols);
        let (gpr, bpr) = (cols / group, cols / 32);
        let mut dr = vec![0f32; rows * cols];
        dequant_ref(&r.packed, &r.scales, dtype, &r.biases, dtype, rows, cols, bits, group, &mut dr).unwrap();
        for r_out in 0..rows {
            let src = perm.map_or(r_out, |p| p[r_out] as usize);
            for c in 0..cols {
                let b = &out[(r_out * bpr + c / 32) * blk..][..blk];
                let (d, m) = (ref_value(&b[0..2], 0, StDtype::F16).unwrap(), ref_value(&b[2..4], 0, StDtype::F16).unwrap());
                let q = r.q[src * cols + c] as f64;
                assert_eq!(deq[r_out * cols + c], (d * q + m) as f32, "{bits}-bit decode row {r_out} col {c}");
                let gi = src * gpr + c / group;
                let (s0, b0) = (ref_value(&r.scales, gi, dtype).unwrap(), ref_value(&r.biases, gi, dtype).unwrap());
                // within the f16 rounding of the original scale and bias (zero when they are f16)
                let tol = (d - s0).abs() * q + (m - b0).abs() + 1e-6;
                assert!((deq[r_out * cols + c] as f64 - (s0 * q + b0)).abs() <= tol, "{bits}-bit row {r_out} col {c}");
                if dtype == StDtype::F16 {
                    assert_eq!(deq[r_out * cols + c], dr[src * cols + c], "{bits}-bit vs dequant_ref, row {r_out} col {c}");
                }
            }
        }
        if dtype == StDtype::F16 {
            assert_eq!(rep, RepackReport::default());
        }
    }

    #[test]
    fn two_three_five_bit_are_exact_against_the_float_reference() {
        for bits in [2u32, 3, 5] {
            for (i, group) in [32usize, 64, 128].into_iter().enumerate() {
                for dtype in [StDtype::F16, StDtype::BF16, StDtype::F32] {
                    check_exact(bits, 5, 256, group, dtype, 0.7, 200 + i as u64 + bits as u64, None);
                }
            }
            check_exact(bits, 3, 32, 32, StDtype::F16, 3.0, 277, None);
            check_exact(bits, 2, 640, 64, StDtype::BF16, 0.02, 278, None);
            check_exact(bits, 2, 640, 128, StDtype::F16, 5.0, 279, None);
            check_exact(bits, 6, 128, 64, StDtype::F16, 1.0, 280, Some(&[3, 0, 5, 1, 4, 2]));
            check_exact(bits, 6, 128, 32, StDtype::BF16, 1.0, 281, Some(&[3, 0, 5, 1, 4, 2]));
        }
        // the generic packer at 4 bits equals the dedicated one byte for byte
        let r = quantize_ref(&rand_f32(7, 4 * 128, 1.0), 4, 128, 4, 64, StDtype::F16).unwrap();
        let (mut a, mut b) = (vec![0u8; 4 * 128 / 32 * 20], vec![0u8; 4 * 128 / 32 * 20]);
        repack_q4_1(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 128, 64, Some(&[2, 0, 3, 1]), &mut a).unwrap();
        repack_affine(4, &r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 4, 128, 64, Some(&[2, 0, 3, 1]), &mut b).unwrap();
        assert_eq!(a, b);
    }

    /// Hand-built Q5_1 block: codes 0..31 in one group of 32 (scale 0.5, bias -8): the bytes follow the layout of the engine.
    #[test]
    fn q5_1_block_by_hand() {
        let codes: Vec<u8> = (0..32).collect();
        // pack as MLX 5-bit: the stream of 32 codes, 160 bits = 20 bytes
        let mut packed = vec![0u8; 20];
        for (c, q) in codes.iter().enumerate() {
            for k in 0..5 {
                if (q >> k) & 1 == 1 {
                    packed[(c * 5 + k) / 8] |= 1 << ((c * 5 + k) % 8);
                }
            }
        }
        let mut out = vec![0u8; 24];
        repack_affine(5, &packed, &f16_bytes(&[0.5]), StDtype::F16, &f16_bytes(&[-8.0]), StDtype::F16, 1, 32, 32, None, &mut out).unwrap();
        assert_eq!(&out[0..4], &[0x00, 0x38, 0x00, 0xC8], "d = 0.5 and m = -8 in f16");
        // elements 16..31 have the fifth bit set: bits 16..31 of qh
        assert_eq!(&out[4..8], &[0x00, 0x00, 0xFF, 0xFF]);
        // byte j: low nibble = (j & 15) of element j, high nibble = (j + 16) & 15 = j
        for j in 0..16u8 {
            assert_eq!(out[8 + j as usize], j | (j << 4), "byte {j}");
        }
        let d = deq_blocks(Dtype::Q5_1, &out, 32);
        for (i, v) in d.iter().enumerate() {
            assert_eq!(*v, 0.5 * i as f32 - 8.0);
        }
    }

    /// 6 bits through Q8_0: the same twin comparison as 8 bits (dequantize, requantize) and the half-step bound.
    #[test]
    fn six_bit_requantizes_into_q8_0_like_the_plain_reference() {
        for (i, group) in [32usize, 64, 128].into_iter().enumerate() {
            for dtype in [StDtype::F16, StDtype::BF16, StDtype::F32] {
                check_q8_bits(6, 5, 256, group, dtype, 0.7, 300 + i as u64, None);
            }
        }
        check_q8_bits(6, 3, 32, 32, StDtype::F16, 3.0, 391, None);
        check_q8_bits(6, 6, 128, 64, StDtype::BF16, 1.0, 392, Some(&[3, 0, 5, 1, 4, 2]));
        // the dedicated 8-bit entry and the generic one agree
        let r = quantize_ref(&rand_f32(8, 2 * 64, 1.0), 2, 64, 8, 64, StDtype::F16).unwrap();
        let (mut a, mut b) = (vec![0u8; 2 * 68], vec![0u8; 2 * 68]);
        requantize_q8_0(&r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 2, 64, 64, None, &mut a).unwrap();
        requantize_q8_0_bits(8, &r.packed, &r.scales, StDtype::F16, &r.biases, StDtype::F16, 2, 64, 64, None, &mut b).unwrap();
        assert_eq!(a, b);
        // other widths are refused here
        let e = requantize_q8_0_bits(5, &[0u8; 40], &f16_bytes(&[1.0]), StDtype::F16, &f16_bytes(&[0.0]), StDtype::F16, 1, 64, 64, None, &mut [0u8; 68]).unwrap_err();
        assert_eq!(code(&e), "err_mlx_bits");
    }

    #[test]
    fn convert_tensor_picks_the_format_and_refuses_the_rest() {
        let (w, s, b) = (vec![0u8; 8 * 64 * 6 / 8], f16_bytes(&[1.0; 8 * 1]), f16_bytes(&[0.0; 8 * 1]));
        // one row of 64 columns, group 64 (one scale each), for each width
        for (bits, blk, ty) in [(2u32, 20usize, Dtype::Q4_1), (3, 20, Dtype::Q4_1), (4, 20, Dtype::Q4_1), (5, 24, Dtype::Q5_1), (6, 34, Dtype::Q8_0), (8, 34, Dtype::Q8_0)] {
            let mut out = vec![0u8; 2 * blk];
            let packed = &w[..64 * bits as usize / 8];
            convert_tensor(bits, packed, &s[..2], StDtype::F16, &b[..2], StDtype::F16, 1, 64, 64, None, &mut out).unwrap();
            assert_eq!(target_dtype(bits).unwrap(), ty);
        }
        for bits in [0u32, 1, 7, 9, 16] {
            let e = convert_tensor(bits, &[], &[], StDtype::F16, &[], StDtype::F16, 0, 64, 64, None, &mut []).unwrap_err();
            let (c, args, _) = crate::errcode::parse(&e).unwrap();
            assert_eq!((c.as_str(), args.as_slice()), ("err_mlx_bits", &[bits.to_string()][..]));
        }
        // bad sizes of the new packers never panic
        let (s2, b2) = (f16_bytes(&[1.0, 1.0]), f16_bytes(&[0.0, 0.0]));
        let mut out = vec![0u8; 4 * 24];
        for bits in [2u32, 3, 5] {
            let n = 128 * bits as usize / 8;
            let run = |p: &[u8], s: &[u8], o: &mut [u8]| code(&repack_affine(bits, p, s, StDtype::F16, &b2, StDtype::F16, 1, 128, 64, None, o).unwrap_err());
            let ok_len = 128 / 32 * if bits == 5 { 24 } else { 20 };
            assert_eq!(run(&vec![0u8; n - 1], &s2, &mut out[..ok_len]), "err_st_bounds");
            assert_eq!(run(&vec![0u8; n], &s2[2..], &mut out[..ok_len]), "err_st_bounds");
            assert_eq!(run(&vec![0u8; n], &s2, &mut out[..ok_len - 1]), "err_st_bounds");
            assert!(repack_affine(bits, &vec![0u8; n], &s2, StDtype::F16, &b2, StDtype::F16, 1, 128, 64, None, &mut out[..ok_len]).is_ok());
            let huge = repack_affine(bits, &[], &[], StDtype::F16, &[], StDtype::F16, usize::MAX, 64, 64, None, &mut []);
            assert_eq!(code(&huge.unwrap_err()), "err_st_bounds");
        }
        assert_eq!(code(&repack_affine(6, &[], &[], StDtype::F16, &[], StDtype::F16, 0, 64, 64, None, &mut []).unwrap_err()), "err_mlx_bits");
    }

    /// Teeth for the unpacker (fault 14) at this level: the planted bug changes the codes of every straddling width.
    #[test]
    fn unpack_fault_is_visible_on_straddling_widths_only() {
        for (bits, straddles) in [(2u32, false), (3, true), (4, false), (5, true), (6, true), (8, false)] {
            let w = rand_f32(55 + bits as u64, 64, 1.0);
            let r = quantize_ref(&w, 1, 64, bits, 32, StDtype::F16).unwrap();
            let mut got = vec![0u8; 64];
            crate::hfmodel::arch::FAULT.with(|f| f.set(14));
            unpack_codes(&r.packed, bits, &mut got);
            crate::hfmodel::arch::FAULT.with(|f| f.set(0));
            assert_eq!(got != r.q, straddles, "{bits} bits");
        }
    }

    // ---- measured error of the mappings on synthetic weights (the numbers of the decision) ----

    /// Gaussian weights (Box-Muller over the test generator), rows x cols.
    fn gauss(seed: u64, n: usize, sd: f32) -> Vec<f32> {
        let (a, b) = (rand_f32(seed, n, 1.0), rand_f32(seed ^ 0x9E37_79B9, n, 1.0));
        a.iter().zip(&b).map(|(u, v)| {
            let (u, v) = (((u + 1.0) / 2.0).max(1e-6), (v + 1.0) / 2.0);
            sd * (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
        }).collect()
    }

    fn rms(a: &[f32], b: &[f32]) -> f64 {
        (a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
    }

    /// For each width: the error of the MLX file against the float original (what the format already costs), and the error that
    /// LOADING adds (loaded against the dequantized file). The exact mappings add nothing; 6 and 8 bits through Q8_0 add a
    /// bounded amount. Also the alternatives considered for 6 bits (Q6_K, Q5_1) to justify the choice.
    #[test]
    fn measured_reconstruction_error_of_the_mappings() {
        let (rows, cols, group) = (64usize, 1024usize, 64usize);
        let w = gauss(4242, rows * cols, 0.02);
        let n = rows * cols;
        let wrms = (w.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / n as f64).sqrt();
        eprintln!("MEASURE gaussian weights {rows}x{cols}, group {group}, bf16 scales; errors are rms as a percentage of the weight rms");
        eprintln!("MEASURE bits  target  bytes/32w  file-vs-float%  load-vs-file%  load-vs-float%");
        let mut rows_out = Vec::new();
        for bits in [2u32, 3, 4, 5, 6, 8] {
            let r = quantize_ref(&w, rows, cols, bits, group, StDtype::BF16).unwrap();
            let mut deq = vec![0f32; n];
            dequant_ref(&r.packed, &r.scales, StDtype::BF16, &r.biases, StDtype::BF16, rows, cols, bits, group, &mut deq).unwrap();
            let target = target_dtype(bits).unwrap();
            let blk = target.block().1;
            let mut out = vec![0u8; n / 32 * blk];
            convert_tensor(bits, &r.packed, &r.scales, StDtype::BF16, &r.biases, StDtype::BF16, rows, cols, group, None, &mut out).unwrap();
            let loaded = deq_blocks(target, &out, n);
            let (e_file, e_load, e_tot) = (rms(&deq, &w) / wrms * 100.0, rms(&loaded, &deq) / wrms * 100.0, rms(&loaded, &w) / wrms * 100.0);
            eprintln!("MEASURE {bits:>4}  {target:?}  {blk:>9}  {e_file:>14.3}  {e_load:>13.4}  {e_tot:>14.3}");
            rows_out.push((bits, e_file, e_load, e_tot));
        }
        for (bits, e_file, e_load, e_tot) in &rows_out {
            if matches!(bits, 2 | 3 | 4 | 5) {
                // only the bf16 -> f16 rounding of scale and bias: far below the format's own error
                assert!(*e_load < e_file * 0.01 + 0.05, "{bits}-bit: loading added {e_load}% on top of {e_file}%");
            } else {
                // Q8_0 requantization: a bounded share of the file's own error
                assert!(*e_load < e_file * 1.0 + 0.1, "{bits}-bit: loading added {e_load}% on top of {e_file}%");
                assert!(*e_tot < e_file * 1.5, "{bits}-bit total {e_tot}% against the file {e_file}%");
            }
        }
        // the alternatives for 6 bits, from the same dequantized file values
        let r = quantize_ref(&w, rows, cols, 6, group, StDtype::BF16).unwrap();
        let mut deq = vec![0f32; n];
        dequant_ref(&r.packed, &r.scales, StDtype::BF16, &r.biases, StDtype::BF16, rows, cols, 6, group, &mut deq).unwrap();
        let e_file = rms(&deq, &w) / wrms * 100.0;
        let mut alt = Vec::new();
        for (name, ty) in [("Q8_0", Dtype::Q8_0), ("Q6_K", Dtype::Q6K), ("Q5_1", Dtype::Q5_1)] {
            let (be, bb) = ty.block();
            let mut out = vec![0u8; n / be * bb];
            crate::quantize::kernels::quantize_row(ty, &deq, &mut out);
            let l = deq_blocks(ty, &out, n);
            let (e_add, e_tot) = (rms(&l, &deq) / wrms * 100.0, rms(&l, &w) / wrms * 100.0);
            eprintln!("MEASURE 6-bit alternative {name}: {:.2} bits/weight, adds {e_add:.4}% (file {e_file:.3}%), total {e_tot:.3}%", bb as f64 * 8.0 / be as f64);
            alt.push((name, e_add));
        }
        assert!(alt[0].1 < alt[1].1 && alt[0].1 < alt[2].1, "Q8_0 must add the least error: {alt:?}");
    }
}
