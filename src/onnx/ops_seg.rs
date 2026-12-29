//! Operators added by a70 (round of 2026-12-28) for BEN3 (background removal) and the mask decoder of SAM 2.1: `OneHot`, `Flatten`, `Size`.
//! Written from the operator documents of ONNX (`docs/Operators.md` of onnx/onnx): OneHot 11, Flatten 13, Size 13.
//!
//! The executor knows this file by one line in `supported` and one arm in `run_node` (`exec.rs`).
//!
//! Planted defects of the whole lot (tests only, `BURITI_PLANT_A70_SEG=<n>`, read once per process): the table is `PLANTS` in `ops_seg_tests.rs`.

use super::graph::Node;
use super::ops_basic::need;
use super::ops_extra::{norm, tmap};
use super::tensor::{check_bytes, checked_numel, elem_bytes, R};
use super::types::{Tensor, TensorData};

/// The operators of this file.
pub(crate) const SEG_OPS: &[&str] = &["OneHot", "Flatten", "Size"];

/// True when the planted defect `n` of the family A70_SEG is on. Outside the tests it is always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant70(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A70_SEG").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant70(_n: u32) -> bool {
    false
}

/// Runs a node whose operator is in `SEG_OPS`.
pub(crate) fn run(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let t = match node.op.as_str() {
        "OneHot" => one_hot(node, need(ins, 0, "OneHot")?, need(ins, 1, "OneHot")?, need(ins, 2, "OneHot")?)?,
        "Flatten" => flatten(need(ins, 0, "Flatten")?, node.int("axis", 1)?)?,
        "Size" => size(need(ins, 0, "Size")?),
        op => return Err(format!("onnx: unsupported operator {op}")),
    };
    Ok(vec![t])
}

/// The elements of an index or depth tensor as `i64`. ONNX allows any number type; a float is accepted when it is a whole number.
fn whole(t: &Tensor, what: &str) -> R<Vec<i64>> {
    match &t.data {
        TensorData::F32(v) => v
            .iter()
            .map(|&x| if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.0e15 { Ok(x as i64) } else { Err(format!("onnx: OneHot: the {what} has a value that is not a whole number")) })
            .collect(),
        _ => t.ints(),
    }
}

fn one_hot_vec<T: Copy>(values: &[T], idx: &[i64], depth: usize, outer: usize, inner: usize) -> Vec<T> {
    let (off, on) = (values[0], values[1]);
    let mut out = vec![off; outer * depth * inner];
    for o in 0..outer {
        for i in 0..inner {
            let v = idx[o * inner + i];
            // a negative index counts from the end; an index outside [-depth, depth - 1] gives a column of `off`
            let k = if v < 0 && !plant70(1) { v + depth as i64 } else { v };
            if k >= 0 && (k as u64) < depth as u64 {
                out[(o * depth + k as usize) * inner + i] = on;
            } else if plant70(2) && depth > 0 {
                out[(o * depth + k.rem_euclid(depth as i64) as usize) * inner + i] = on; // planted: an index outside the range wraps around
            }
        }
    }
    out
}

/// ONNX `OneHot`: the new axis (default: the last one) has `depth` cells; `values` is `[off, on]` and gives the type of the result.
fn one_hot(node: &Node, indices: &Tensor, depth: &Tensor, values: &Tensor) -> R<Tensor> {
    let d = whole(depth, "depth")?;
    if d.len() != 1 || d[0] < 0 {
        return Err("onnx: OneHot: the depth must be one number that is not negative".to_string());
    }
    let depth = usize::try_from(d[0]).map_err(|_| "onnx: OneHot: the depth is too large".to_string())?;
    if values.numel() != 2 {
        return Err(format!("onnx: OneHot: values needs two elements [off, on], got {}", values.numel()));
    }
    let idx = whole(indices, "indices")?;
    let axis = norm(node.int("axis", -1)?, indices.shape.len() + 1, "OneHot")?;
    let mut shape = indices.shape.clone();
    shape.insert(axis, depth);
    check_bytes(checked_numel(&shape)?, elem_bytes(&values.data))?;
    let outer: usize = indices.shape[..axis].iter().product();
    let inner: usize = indices.shape[axis..].iter().product();
    let data = tmap!(values, v => one_hot_vec(v, &idx, depth, outer, inner));
    Tensor::new(shape, data)
}

/// ONNX `Flatten`: always two dimensions, the product of the dimensions before `axis` and the product of the others. `axis` may equal the rank
/// (the second dimension is then 1); a scalar becomes `[1, 1]`.
pub(crate) fn flatten(x: &Tensor, axis: i64) -> R<Tensor> {
    let rank = x.shape.len() as i64;
    let raw = if plant70(3) { 1 } else { axis };
    let axis = if raw < 0 { raw + rank } else { raw };
    // a scalar has rank 0: the default axis 1 is out of its range [0, 0] by the letter, every runtime gives [1, 1]
    let axis = if rank == 0 && (axis == 0 || axis == 1) { 0 } else { axis };
    if axis < 0 || axis > rank {
        return Err(format!("onnx: Flatten: axis {raw} is outside the rank {rank}"));
    }
    let a = axis as usize;
    let first = checked_numel(&x.shape[..a])?;
    let second = checked_numel(&x.shape[a..])?;
    Ok(Tensor { shape: vec![first, second], data: x.data.clone() })
}

/// ONNX `Size`: the number of elements, an `int64` scalar.
fn size(x: &Tensor) -> Tensor {
    let n = if plant70(4) { x.shape.len() } else { x.numel() };
    Tensor::of_i64(Vec::new(), vec![n as i64])
}
