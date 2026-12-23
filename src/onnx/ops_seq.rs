//! The sequence operators (a41, Canora): SequenceEmpty, SequenceInsert, SequenceAt, SplitToSequence and ConcatFromSequence, and the
//! stacking of the scan outputs of a Loop. A sequence is a list of tensors of one element type (their shapes may differ); the
//! executor carries it as `Value::S`. A bad input is an English `Err`, never a panic.

use super::a41_canora_plant;
use super::graph::Node;
use super::ops_basic::concat_axis;
use super::ops_extra::{norm, tmap};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

/// The longest sequence the interpreter builds.
pub(crate) const MAX_SEQ_LEN: usize = 1 << 20;

/// SequenceEmpty: the attribute `dtype`, when present, must be an integer (the sequence itself carries no element type until a tensor
/// is inserted).
pub(crate) fn sequence_empty_check(node: &Node) -> R<()> {
    node.int("dtype", 1)?;
    Ok(())
}

fn seq_pos(pos: i64, n: usize, upper_inclusive: bool, op: &str) -> R<usize> {
    let len = n as i64;
    let p = if pos < 0 { pos + len } else { pos };
    let limit = if upper_inclusive { len } else { len - 1 };
    if p < 0 || p > limit {
        return Err(format!("onnx: {op}: position {pos} is outside a sequence of {n} tensors"));
    }
    Ok(p as usize)
}

/// SequenceInsert: the sequence with `t` inserted at `pos` (default: at the end; negative counts from the end).
pub(crate) fn sequence_insert(mut seq: Vec<Tensor>, t: Tensor, pos: Option<&Tensor>) -> R<Vec<Tensor>> {
    if seq.len() >= MAX_SEQ_LEN {
        return Err(format!("onnx: SequenceInsert: a sequence cannot hold more than {MAX_SEQ_LEN} tensors"));
    }
    if let Some(first) = seq.first() {
        if first.elem_type() != t.elem_type() && !a41_canora_plant(31) {
            return Err(format!("onnx: SequenceInsert: the tensor is {} but the sequence holds {}", t.type_name(), first.type_name()));
        }
    }
    let at = match pos {
        Some(p) if !a41_canora_plant(12) => seq_pos(p.scalar_i64()?, seq.len(), true, "SequenceInsert")?,
        Some(p) => {
            // the planted defect: the position is read and then ignored
            seq_pos(p.scalar_i64()?, seq.len(), true, "SequenceInsert")?;
            seq.len()
        }
        None => seq.len(),
    };
    seq.insert(at, t);
    Ok(seq)
}

/// SequenceAt: the tensor at `pos` (negative counts from the end).
pub(crate) fn sequence_at(seq: &[Tensor], pos: &Tensor) -> R<Tensor> {
    let raw = pos.scalar_i64()?;
    let p = if a41_canora_plant(13) {
        // the planted defect: a negative position is not counted from the end
        if raw < 0 {
            return Err("onnx: SequenceAt: a negative position".to_string());
        }
        seq_pos(raw, seq.len(), false, "SequenceAt")?
    } else {
        seq_pos(raw, seq.len(), false, "SequenceAt")?
    };
    Ok(seq[p].clone())
}

/// `len` entries of `x` along `ax` from `start` (the axis is dropped when `keep` is false, which needs `len == 1`).
pub(crate) fn narrow(x: &Tensor, ax: usize, start: usize, len: usize, keep: bool) -> R<Tensor> {
    let dim = x.shape[ax];
    if start.checked_add(len).map_or(true, |e| e > dim) {
        return Err("onnx: a slice of an axis is outside it".to_string());
    }
    let outer: usize = x.shape[..ax].iter().product();
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut shape = x.shape.clone();
    shape[ax] = len;
    if !keep {
        if len != 1 {
            return Err("onnx: an axis can only be dropped from slices of one entry".to_string());
        }
        shape.remove(ax);
    }
    check_bytes(outer.checked_mul(len).and_then(|v| v.checked_mul(inner)).ok_or_else(|| "onnx: a tensor is too large".to_string())?, 8)?;
    let data = tmap!(x, v => {
        let mut o = Vec::with_capacity(outer * len * inner);
        for oi in 0..outer {
            let s = (oi * dim + start) * inner;
            o.extend_from_slice(&v[s..s + len * inner]);
        }
        o
    });
    Ok(Tensor { shape, data })
}

/// SplitToSequence: cuts `x` along `axis` into a sequence. Without `split` every entry becomes one tensor (the axis is kept with size
/// 1 when `keepdims` is 1, the default, and dropped when it is 0); a scalar `split` gives chunks of that length (the last may be
/// shorter); a 1-D `split` lists the lengths (they must add up to the size of the axis).
pub(crate) fn split_to_sequence(node: &Node, x: &Tensor, split: Option<&Tensor>) -> R<Vec<Tensor>> {
    let rank = x.shape.len();
    if rank == 0 {
        return Err("onnx: SplitToSequence needs an input with at least one dimension".to_string());
    }
    let axis = norm(node.int("axis", 0)?, rank, "SplitToSequence")?;
    let keep = node.int("keepdims", 1)? != 0 || a41_canora_plant(14);
    let dim = x.shape[axis];
    let mut lens: Vec<usize> = Vec::new();
    let mut each_one = false;
    match split {
        None => {
            if dim > MAX_SEQ_LEN {
                return Err(format!("onnx: SplitToSequence: more than {MAX_SEQ_LEN} pieces"));
            }
            each_one = true;
            lens = vec![1; dim];
        }
        Some(s) if s.shape.is_empty() => {
            let c = s.scalar_i64()?;
            if c <= 0 {
                return Err("onnx: SplitToSequence: the split length must be positive".to_string());
            }
            let c = c as usize;
            let mut left = dim;
            while left > 0 {
                if lens.len() >= MAX_SEQ_LEN {
                    return Err(format!("onnx: SplitToSequence: more than {MAX_SEQ_LEN} pieces"));
                }
                let l = left.min(c);
                lens.push(l);
                left -= l;
            }
            if a41_canora_plant(15) && lens.last().is_some_and(|&l| l < c) {
                // the planted defect: a shorter last chunk is dropped
                lens.pop();
            }
        }
        Some(s) => {
            let v = s.ints()?;
            if v.len() > MAX_SEQ_LEN {
                return Err(format!("onnx: SplitToSequence: more than {MAX_SEQ_LEN} pieces"));
            }
            let mut sum: usize = 0;
            for &l in &v {
                if l < 0 {
                    return Err("onnx: SplitToSequence: a split length is negative".to_string());
                }
                sum = sum.checked_add(l as usize).ok_or_else(|| "onnx: SplitToSequence: the split lengths are too large".to_string())?;
                lens.push(l as usize);
            }
            if sum != dim {
                return Err(format!("onnx: SplitToSequence: the split lengths add up to {sum}, the axis has {dim}"));
            }
        }
    }
    if lens.len() > MAX_SEQ_LEN {
        return Err(format!("onnx: SplitToSequence: more than {MAX_SEQ_LEN} pieces"));
    }
    let mut out: Vec<Tensor> = Vec::with_capacity(lens.len());
    let mut start = 0usize;
    for &l in &lens {
        out.push(narrow(x, axis, start, l, keep || !each_one)?);
        start += l;
    }
    Ok(out)
}

/// A copy of `t` with a new axis of size 1 at `axis`.
fn with_new_axis(t: &Tensor, axis: usize) -> Tensor {
    let mut shape = t.shape.clone();
    shape.insert(axis, 1);
    Tensor { shape, data: t.data.clone() }
}

/// Joins tensors along a NEW axis `axis` (0 to rank).
pub(crate) fn stack_at(ts: &[Tensor], axis: usize) -> R<Tensor> {
    if ts.is_empty() {
        return Err("onnx: there is nothing to stack".to_string());
    }
    if axis > ts[0].shape.len() {
        return Err("onnx: the axis of a stack is outside the rank".to_string());
    }
    let wide: Vec<Tensor> = ts.iter().map(|t| with_new_axis(t, axis)).collect();
    let refs: Vec<&Tensor> = wide.iter().collect();
    concat_axis(&refs, axis as i64)
}

/// ConcatFromSequence: the tensors of the sequence joined along `axis` (`new_axis` 0) or stacked along a new `axis` (`new_axis` 1).
pub(crate) fn concat_from_sequence(node: &Node, seq: &[Tensor]) -> R<Tensor> {
    if seq.is_empty() {
        return Err("onnx: ConcatFromSequence: the sequence is empty".to_string());
    }
    let axis = match node.attr("axis") {
        Some(super::proto::AttrVal::Int(a)) => *a,
        _ => return Err("onnx: ConcatFromSequence needs the attribute axis".to_string()),
    };
    let new_axis = node.int("new_axis", 0)? != 0 && !a41_canora_plant(16);
    if new_axis {
        let rank = seq[0].shape.len() as i64;
        let a = if axis < 0 { axis + rank + 1 } else { axis };
        if a < 0 || a > rank {
            return Err(format!("onnx: ConcatFromSequence: axis {axis} is outside the rank {rank} plus one"));
        }
        stack_at(seq, a as usize)
    } else {
        let refs: Vec<&Tensor> = seq.iter().collect();
        concat_axis(&refs, axis)
    }
}

/// Stacks the values one scan output of a Loop took in each iteration (new axis 0). With no iteration the result is an empty float32
/// tensor of shape `[0]`, because no element type is known.
pub(crate) fn stack_scan(ts: &[Tensor]) -> R<Tensor> {
    if ts.is_empty() {
        return Ok(Tensor { shape: vec![0], data: TensorData::F32(Vec::new()) });
    }
    for t in ts {
        if t.elem_type() != ts[0].elem_type() || t.shape != ts[0].shape {
            return Err("onnx: Loop: a scan output has a different type or shape in two iterations".to_string());
        }
    }
    let mut check = vec![ts.len()];
    check.extend_from_slice(&ts[0].shape);
    checked_numel(&check)?;
    if a41_canora_plant(17) {
        // the planted defect: the iterations are stacked in reverse order
        let rev: Vec<Tensor> = ts.iter().rev().cloned().collect();
        return stack_at(&rev, 0);
    }
    stack_at(ts, 0)
}
