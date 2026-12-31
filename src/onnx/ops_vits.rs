//! The four operators the VITS graphs of the single-language voices need and the interpreter did not have (a74): `Ceil`, `GatherND`,
//! `GatherElements` and `ReduceL2`. The graphs are the exports of Coqui-trained VITS models (Hausa, Igbo, Yoruba, Bengali from the
//! OpenVoiceOS exports; Khmer from its maker); their stochastic duration predictor reads a rational-quadratic spline through `NonZero`,
//! `GatherND`, `GatherElements` and `ScatterND`, the duration is rounded up with `Ceil`, and the Khmer file keeps its weight
//! normalisation in the graph (`ReduceL2` over each convolution weight).
//!
//! Semantics, from the ONNX operator pages (`docs/Operators.md`):
//! - `Ceil`: the smallest whole number not below each value.
//! - `GatherND` (`batch_dims` 0 only): `indices` is `[..., k]`, `k <= rank(data)`; each tuple picks `data[i0, ..., i{k-1}]`, a slice of
//!   shape `data.shape[k..]`. Output `indices.shape[..-1] + data.shape[k..]`. NO tuple at all (an `indices` of shape `[0, k]`) is the
//!   COMMON case of these graphs (no value outside the interval of the spline): the output is empty, not an error.
//! - `GatherElements`: `indices` has the rank of `data`; `out[p] = data[p with its axis coordinate replaced by indices[p]]`; the output
//!   has the shape of `indices`.
//! - `ReduceL2`: `sqrt(sum(x^2))` over the axes (attribute `axes`, or the second input from opset 18; none = all), `keepdims` 1 by default.
//!
//! Negative indices count from the end. What is refused instead of guessed: `batch_dims` other than 0, an index outside its axis.
//!
//! Planted defects (tests only, `BURITI_PLANT_A74_VOICES=<n>`, read once per process): 1 to 7 here, 10 to 25 in `audiogen/vits.rs`.

use super::graph::Node;
use super::ops_basic::{need, opt};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

pub(crate) const OPS: &[&str] = &["Ceil", "GatherND", "GatherElements", "ReduceL2"];

/// True when the planted defect `n` is on: `BURITI_PLANT_A74_VOICES=<n>` (read once per process). Outside the tests it is always false
/// and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn vplant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A74_VOICES").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn vplant(_n: u32) -> bool {
    false
}

pub(crate) fn run(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    match node.op.as_str() {
        "Ceil" => ceil(need(ins, 0, "Ceil")?),
        "GatherND" => gather_nd(node, need(ins, 0, "GatherND")?, need(ins, 1, "GatherND")?),
        "GatherElements" => gather_elements(node, need(ins, 0, "GatherElements")?, need(ins, 1, "GatherElements")?),
        _ => reduce_l2(node, ins),
    }
}

fn ceil(x: &Tensor) -> R<Tensor> {
    let v = x.f32s().map_err(|_| format!("onnx: Ceil needs a float32 input, got {}", x.type_name()))?;
    // planted: rounds down
    let f: fn(f32) -> f32 = if vplant(1) { f32::floor } else { f32::ceil };
    Ok(Tensor::of_f32(x.shape.clone(), v.iter().map(|&a| f(a)).collect()))
}

/// An index that may be negative (counted from the end), checked against the size of its axis.
fn wrap(i: i64, dim: usize, op: &str, no_wrap: bool) -> R<usize> {
    let j = if i < 0 && !no_wrap { i + dim as i64 } else { i };
    if j < 0 || j >= dim as i64 {
        return Err(format!("onnx: {op}: index {i} is outside an axis of size {dim}"));
    }
    Ok(j as usize)
}

/// Row-major strides of a shape, in elements.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut st = vec![1usize; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        st[d] = st[d + 1].saturating_mul(shape[d + 1]);
    }
    st
}

/// Copies the elements at `picks` (flat offsets) of the data of `x`, keeping its element type.
fn pick(x: &Tensor, picks: &[usize], op: &str) -> R<TensorData> {
    macro_rules! arm {
        ($var:ident, $v:expr) => {
            TensorData::$var(picks.iter().map(|&p| $v[p]).collect())
        };
    }
    Ok(match &x.data {
        TensorData::F32(v) => arm!(F32, v),
        TensorData::I64(v) => arm!(I64, v),
        TensorData::I32(v) => arm!(I32, v),
        TensorData::I8(v) => arm!(I8, v),
        TensorData::U8(v) => arm!(U8, v),
        TensorData::Bool(v) => arm!(Bool, v),
        TensorData::F16(v) => arm!(F16, v),
        TensorData::I4(_) | TensorData::U4(_) => return Err(format!("onnx: {op} does not take 4-bit tensors")),
    })
}

fn gather_nd(node: &Node, data: &Tensor, indices: &Tensor) -> R<Tensor> {
    if node.int("batch_dims", 0)? != 0 {
        return Err("onnx: GatherND with batch_dims other than 0 is not supported".to_string());
    }
    let r = data.shape.len();
    let q = indices.shape.len();
    if r == 0 || q == 0 {
        return Err("onnx: GatherND needs data and indices with at least one dimension".to_string());
    }
    let k = indices.shape[q - 1];
    if k == 0 || k > r {
        return Err(format!("onnx: GatherND: the last dimension of indices ({k}) must be between 1 and the rank of the data ({r})"));
    }
    let idx = indices.ints()?;
    let tuples: usize = indices.shape[..q - 1].iter().product();
    let inner: usize = data.shape[k..].iter().product();
    let mut shape: Vec<usize> = indices.shape[..q - 1].to_vec();
    shape.extend_from_slice(&data.shape[k..]);
    check_bytes(checked_numel(&shape)?, 8)?;
    let st = strides(&data.shape);
    let mut picks: Vec<usize> = Vec::with_capacity(tuples * inner);
    for t in 0..tuples {
        let mut off = 0usize;
        for j in 0..k {
            // planted 2: the coordinates of a tuple are read in the reverse order
            let (src, dim) = if vplant(2) { (idx[t * k + (k - 1 - j)], data.shape[j]) } else { (idx[t * k + j], data.shape[j]) };
            off += wrap(src, dim, "GatherND", vplant(3))? * st[j];
        }
        for m in 0..inner {
            picks.push(off + m);
        }
    }
    Ok(Tensor { shape, data: pick(data, &picks, "GatherND")? })
}

fn gather_elements(node: &Node, data: &Tensor, indices: &Tensor) -> R<Tensor> {
    let r = data.shape.len();
    if r == 0 {
        return Err("onnx: GatherElements needs data with at least one dimension".to_string());
    }
    if indices.shape.len() != r {
        return Err(format!("onnx: GatherElements: indices must have the rank of the data ({r}), got the shape {:?}", indices.shape));
    }
    let a = node.int("axis", 0)?;
    let a2 = if a < 0 { a + r as i64 } else { a };
    if a2 < 0 || a2 >= r as i64 {
        return Err(format!("onnx: GatherElements: axis {a} is outside the rank {r}"));
    }
    // planted 4: the axis is ignored (always the first)
    let axis = if vplant(4) { 0 } else { a2 as usize };
    for d in 0..r {
        if d != axis && indices.shape[d] > data.shape[d] {
            return Err(format!("onnx: GatherElements: indices are larger than the data in dimension {d}"));
        }
    }
    let idx = indices.ints()?;
    check_bytes(idx.len(), 8)?;
    let st = strides(&data.shape);
    let mut picks: Vec<usize> = Vec::with_capacity(idx.len());
    let mut coord = vec![0usize; r];
    for &iv in idx.iter() {
        let mut off = 0usize;
        for d in 0..r {
            let c = if d == axis { wrap(iv, data.shape[axis], "GatherElements", vplant(5))? } else { coord[d] };
            off += c * st[d];
        }
        picks.push(off);
        // the next position of the indices tensor, row-major
        for d in (0..r).rev() {
            coord[d] += 1;
            if coord[d] < indices.shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    Ok(Tensor { shape: indices.shape.clone(), data: pick(data, &picks, "GatherElements")? })
}

fn reduce_l2(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "ReduceL2")?;
    let v = x.f32s().map_err(|_| format!("onnx: ReduceL2 needs a float32 input, got {}", x.type_name()))?;
    let rank = x.shape.len();
    // planted 7: the reduced dimensions are always kept
    let keep = node.int("keepdims", 1)? != 0 || vplant(7);
    let axes: Option<Vec<i64>> = match opt(ins, 1) {
        Some(t) => Some(t.ints()?),
        None => node.ints("axes")?,
    };
    let mut reduced = vec![false; rank];
    match axes {
        Some(a) if !a.is_empty() => {
            for &ax in &a {
                let j = if ax < 0 { ax + rank as i64 } else { ax };
                if j < 0 || j >= rank as i64 {
                    return Err(format!("onnx: ReduceL2: axis {ax} is outside the rank {rank}"));
                }
                reduced[j as usize] = true;
            }
        }
        _ => {
            if node.int("noop_with_empty_axes", 0)? != 0 {
                return Ok(x.clone());
            }
            for f in reduced.iter_mut() {
                *f = true;
            }
        }
    }
    let keep_shape: Vec<usize> = (0..rank).map(|i| if reduced[i] { 1 } else { x.shape[i] }).collect();
    let out_shape: Vec<usize> = if keep { keep_shape.clone() } else { (0..rank).filter(|&i| !reduced[i]).map(|i| x.shape[i]).collect() };
    let out_n = checked_numel(&keep_shape)?;
    check_bytes(out_n, 8)?;
    let out_st = strides(&keep_shape);
    // the sum of squares in f64: a weight of a few thousand values keeps all the digits float32 can show
    let mut acc = vec![0f64; out_n];
    if !v.is_empty() && out_n > 0 {
        let mut coord = vec![0usize; rank];
        for &val in v.iter() {
            let mut o = 0usize;
            for d in 0..rank {
                if !reduced[d] {
                    o += coord[d] * out_st[d];
                }
            }
            acc[o] += f64::from(val) * f64::from(val);
            for d in (0..rank).rev() {
                coord[d] += 1;
                if coord[d] < x.shape[d] {
                    break;
                }
                coord[d] = 0;
            }
        }
    }
    // planted 6: the square root is left out
    let out: Vec<f32> = acc.iter().map(|&s| if vplant(6) { s as f32 } else { s.sqrt() as f32 }).collect();
    Tensor::new(out_shape, TensorData::F32(out))
}
