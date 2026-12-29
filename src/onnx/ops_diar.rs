//! Operators the speaker models need and the interpreter did not have (a70, ROADMAP item 150): `LogSoftmax`, `Flatten` and the 1-D `MaxPool`.
//! They are the ones of `pyannote-segmentation-3.0` (opset 17) and of the WeSpeaker ResNet34 (opset 14); see `src/diar/`.
//!
//! What is refused instead of guessed: a `LogSoftmax` over an axis that is not the last one (its meaning changed at opset 13 and a node does not
//! know its opset; over the last axis both meanings are the same), and a 1-D `MaxPool` with `Indices`, `ceil_mode` or `auto_pad`.

use rayon::prelude::*;

use super::graph::Node;
use super::ops_basic::need;
use super::ops_extra::norm;
use super::pool;
use super::tensor::{check_bytes, checked_numel, R};
use super::types::Tensor;
use crate::diar::plant;

/// The operators of this file (`MaxPool` was already in the table for its 2-D form).
pub(crate) const OPS: &[&str] = &["LogSoftmax", "Flatten"];

pub(crate) fn run(node: &Node, x: &Tensor) -> R<Tensor> {
    match node.op.as_str() {
        "LogSoftmax" => log_softmax(node, x),
        _ => flatten(node, x),
    }
}

/// `x - log(sum(exp(x)))` along the last axis, computed from the maximum so that large logits do not overflow.
fn log_softmax(node: &Node, x: &Tensor) -> R<Tensor> {
    let v = x.f32s()?;
    let rank = x.shape.len();
    if rank == 0 {
        return Err("onnx: LogSoftmax needs an input with at least one dimension".to_string());
    }
    let axis = norm(node.int("axis", -1)?, rank, "LogSoftmax")?;
    if axis + 1 != rank {
        return Err("onnx: LogSoftmax is supported over the last axis only".to_string());
    }
    let n = x.shape[rank - 1];
    let mut out = v.to_vec();
    if n > 0 {
        for row in out.chunks_exact_mut(n) {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mx = if plant(1) { 0.0 } else { mx }; // planted: large logits overflow
            let sum: f32 = row.iter().map(|&a| (a - mx).exp()).sum();
            let ln = sum.ln();
            for a in row.iter_mut() {
                *a = *a - mx - ln;
            }
        }
    }
    Ok(Tensor::of_f32(x.shape.clone(), out))
}

/// `[d0 .. d(axis-1)]` and `[d(axis) ..]` become one dimension each; the data does not move.
fn flatten(node: &Node, x: &Tensor) -> R<Tensor> {
    let rank = x.shape.len() as i64;
    let a = node.int("axis", 1)?;
    let axis = if a < 0 { a + rank } else { a };
    // the axis may be equal to the rank: everything goes to the first dimension
    if axis < 0 || axis > rank {
        return Err(format!("onnx: Flatten: the axis {a} is outside a tensor of {rank} dimensions"));
    }
    let axis = if plant(2) { 0 } else { axis as usize }; // planted: the first dimension is swallowed
    let shape = vec![checked_numel(&x.shape[..axis])?, checked_numel(&x.shape[axis..])?];
    Tensor::new(shape, x.data.clone())
}

/// `MaxPool`: the 1-D form here (`[N, C, L]`), any other rank in `pool.rs`.
pub(crate) fn max_pool_any(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let x = need(ins, 0, "MaxPool")?;
    if x.shape.len() == 3 {
        max_pool1d(node, x).map(|t| vec![t])
    } else {
        pool::max_pool(node, ins)
    }
}

/// One positive number of a list attribute with exactly one entry.
fn single(node: &Node, name: &str, default: usize) -> R<usize> {
    match node.ints(name)? {
        None => Ok(default),
        Some(v) if v.len() == 1 && v[0] >= 1 => Ok(v[0] as usize),
        Some(v) => Err(format!("onnx: MaxPool: {name} = {v:?} does not fit an input of shape [N, C, L]")),
    }
}

fn max_pool1d(node: &Node, x: &Tensor) -> R<Tensor> {
    let v = x.f32s()?;
    if node.attr("kernel_shape").is_none() {
        return Err("onnx: MaxPool needs the attribute kernel_shape".to_string());
    }
    if node.outputs.get(1).is_some_and(|s| !s.is_empty()) || node.int("ceil_mode", 0)? != 0 || !matches!(node.string("auto_pad", "NOTSET")?.as_str(), "" | "NOTSET") {
        return Err("onnx: 1-D MaxPool: Indices, ceil_mode and auto_pad are not supported".to_string());
    }
    let (k, stride, dil) = (single(node, "kernel_shape", 1)?, single(node, "strides", 1)?, single(node, "dilations", 1)?);
    let (pb, pe) = match node.ints("pads")? {
        None => (0, 0),
        Some(p) if p.len() == 2 && p.iter().all(|&a| a >= 0 && (a as usize) < k.max(1)) => (p[0] as usize, p[1] as usize),
        Some(p) => return Err(format!("onnx: 1-D MaxPool: pads = {p:?} are not supported")),
    };
    let (n, c, len) = (x.shape[0], x.shape[1], x.shape[2]);
    let span = dil.saturating_mul(k - 1).saturating_add(1);
    if n == 0 || c == 0 || len == 0 || len + pb + pe < span {
        return Err("onnx: MaxPool: the window is larger than the padded input".to_string());
    }
    let ol = (len + pb + pe - span) / stride + 1;
    check_bytes(checked_numel(&[n, c, ol])?, 4)?;
    let mut out = vec![f32::NEG_INFINITY; n * c * ol];
    out.par_chunks_mut(ol).zip(v.par_chunks(len)).for_each(|(o, row)| {
        for (i, best) in o.iter_mut().enumerate() {
            for b in 0..k {
                // planted: the last cell of every window is not looked at
                if plant(3) && b + 1 == k {
                    continue;
                }
                let at = i * stride + b * dil;
                if at >= pb && at - pb < len && row[at - pb] > *best {
                    *best = row[at - pb];
                }
            }
        }
    });
    Ok(Tensor::of_f32(vec![n, c, ol], out))
}
