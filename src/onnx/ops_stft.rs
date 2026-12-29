//! The two operators the Kokoro graph needs and the interpreter did not have (a71): `STFT` and `NonZero`.
//!
//! `STFT` (ai.onnx, since opset 17; the operator page of ONNX, `docs/Operators.md#STFT`): input `signal` `[batch, length]` or
//! `[batch, length, 1]`, the scalar `frame_step`, an optional `window` of `frame_length` values, an optional scalar `frame_length` (then the length
//! of the window decides), attribute `onesided` (1 by default). Frame `f` starts at `f * frame_step`, no padding: `(length - frame_length) /
//! frame_step + 1` frames. Output `[batch, frames, bins, 2]`: the real and the imaginary part of `sum(w[n] x[n] e^(-2 pi i k n / N))`, `bins =
//! N / 2 + 1` when one-sided. The transform is the plain sum with a table of cosines and sines: the frames of this family are 20 samples long,
//! where a fast transform would not win anything.
//!
//! What is refused instead of guessed: a complex signal, a window of another length, a frame longer than `MAX_FRAME`.

use rayon::prelude::*;

use super::a71_stft_plant as plant;
use super::graph::Node;
use super::ops_basic::{need, opt};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

pub(crate) const OPS: &[&str] = &["STFT", "NonZero"];

/// The longest frame taken (the plain sum costs frame x bins for each frame).
const MAX_FRAME: usize = 4096;

pub(crate) fn run(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    match node.op.as_str() {
        "STFT" => stft(node, ins),
        _ => non_zero(need(ins, 0, "NonZero")?),
    }
}

fn positive(t: &Tensor, what: &str) -> R<usize> {
    match usize::try_from(t.scalar_i64()?) {
        Ok(v) if v > 0 => Ok(v),
        _ => Err(format!("onnx: STFT: {what} must be a positive number")),
    }
}

fn stft(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "STFT")?;
    let step = positive(need(ins, 1, "STFT")?, "frame_step")?;
    let window = match opt(ins, 2) {
        Some(w) if w.shape.len() == 1 => Some(w.f32s()?),
        Some(w) => return Err(format!("onnx: STFT: the window must have one dimension, got the shape {:?}", w.shape)),
        None => None,
    };
    let n = match (opt(ins, 3), window) {
        (Some(t), _) => positive(t, "frame_length")?,
        (None, Some(w)) => w.len(),
        (None, None) => return Err("onnx: STFT needs a window or a frame_length".to_string()),
    };
    if n == 0 || n > MAX_FRAME {
        return Err(format!("onnx: STFT: a frame of {n} samples is not supported (1 to {MAX_FRAME})"));
    }
    if window.is_some_and(|w| w.len() != n) {
        return Err("onnx: STFT: the window and frame_length have different lengths".to_string());
    }
    let (batch, len) = match x.shape.as_slice() {
        [b, l] | [b, l, 1] => (*b, *l),
        s => return Err(format!("onnx: STFT takes a real signal [batch, length] or [batch, length, 1], got the shape {s:?}")),
    };
    let v = x.f32s()?;
    if len < n {
        return Err("onnx: STFT: the signal is shorter than one frame".to_string());
    }
    let frames = (len - n) / step + 1;
    let bins = if node.int("onesided", 1)? != 0 { n / 2 + 1 } else { n };
    let shape = vec![batch, frames, bins, 2];
    let total = checked_numel(&shape)?;
    check_bytes(total, 4)?;
    // cos and sin of 2 pi k n / N, times the window; the angle is reduced in whole numbers first, so the table has no error of large angles
    let sign = if plant(1) { 1.0 } else { -1.0 }; // planted: the inverse sign (the phase is mirrored)
    let mut table: Vec<(f32, f32)> = Vec::with_capacity(bins * n);
    for k in 0..bins {
        for t in 0..n {
            let a = 2.0 * std::f64::consts::PI * ((k * t) % n) as f64 / n as f64;
            let w = match window {
                Some(w) if !plant(2) => f64::from(w[t]), // planted: the window is left out
                _ => 1.0,
            };
            table.push(((a.cos() * w) as f32, (sign * a.sin() * w) as f32));
        }
    }
    let mut out = vec![0f32; total];
    if total > 0 {
        let hop = if plant(3) { step + 1 } else { step }; // planted: the frames drift
        out.par_chunks_mut(bins * 2).enumerate().for_each(|(i, o)| {
            let (b, f) = (i / frames, i % frames);
            let sig = &v[b * len..(b + 1) * len];
            let at = (f * hop).min(len - n);
            let frame = &sig[at..at + n];
            for (k, c) in o.chunks_exact_mut(2).enumerate() {
                let (mut re, mut im) = (0f32, 0f32);
                for (&s, &(cs, sn)) in frame.iter().zip(&table[k * n..(k + 1) * n]) {
                    re += s * cs;
                    im += s * sn;
                }
                c[0] = re;
                c[1] = im;
            }
        });
    }
    Tensor::new(shape, TensorData::F32(out))
}

/// The indices of the elements that are not zero, in row-major order: `[rank, count]`, one ROW per dimension (`numpy.nonzero`).
fn non_zero(x: &Tensor) -> R<Tensor> {
    let hits: Vec<usize> = match &x.data {
        TensorData::Bool(v) => v.iter().enumerate().filter(|(_, &b)| b).map(|(i, _)| i).collect(),
        TensorData::F32(v) => v.iter().enumerate().filter(|(_, &b)| b != 0.0).map(|(i, _)| i).collect(),
        TensorData::I64(v) => v.iter().enumerate().filter(|(_, &b)| b != 0).map(|(i, _)| i).collect(),
        TensorData::I32(v) => v.iter().enumerate().filter(|(_, &b)| b != 0).map(|(i, _)| i).collect(),
        TensorData::U8(v) => v.iter().enumerate().filter(|(_, &b)| b != 0).map(|(i, _)| i).collect(),
        TensorData::I8(v) => v.iter().enumerate().filter(|(_, &b)| b != 0).map(|(i, _)| i).collect(),
        _ => return Err(format!("onnx: NonZero does not take {}", x.type_name())),
    };
    let rank = x.shape.len();
    if rank == 0 {
        return Err("onnx: NonZero of a scalar is not supported".to_string());
    }
    check_bytes(checked_numel(&[rank, hits.len()])?, 8)?;
    let mut out = vec![0i64; rank * hits.len()];
    for (j, &flat) in hits.iter().enumerate() {
        let mut rest = flat;
        for d in (0..rank).rev() {
            let i = rest % x.shape[d];
            rest /= x.shape[d];
            // planted: one row per element instead of one row per dimension
            let at = if plant(4) { j * rank + d } else { d * hits.len() + j };
            out[at] = i as i64;
        }
    }
    Ok(Tensor::of_i64(vec![rank, hits.len()], out))
}
