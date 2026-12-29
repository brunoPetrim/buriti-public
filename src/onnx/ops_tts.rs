//! The operators a43 added for the Supertonic 3 graphs (the four float32 ONNX files of the text-to-speech model): Erf, PRelu, Split, Tile and
//! BatchNormalization (inference only). They work on float32 data (Split and Tile move any type the interpreter stores). A bad input is an
//! English `Err`, never a panic, and every size is checked.

use rayon::prelude::*;

use super::a43_tts_plant;
use super::graph::Node;
use super::ops_basic::{bcast2, need};
use super::ops_extra::{norm, tmap};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

// ------------------------------------------------------------------------------------------------ Erf

/// The error function in f64, to about 1e-15: `erf(x) = 2/sqrt(pi) * exp(-x^2) * sum 2^n x^(2n+1) / (1*3*5*...*(2n+1))`, a series of positive
/// terms (no cancellation). From |x| = 6 on, erfc is below 2e-17 and the result is 1.
pub(crate) fn erf64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let a = x.abs();
    if a >= 6.0 {
        return if x < 0.0 { -1.0 } else { 1.0 };
    }
    let a2 = a * a;
    let mut term = a;
    let mut sum = a;
    let mut n = 1.0f64;
    loop {
        term *= 2.0 * a2 / (2.0 * n + 1.0);
        sum += term;
        n += 1.0;
        if term < sum * 1e-17 || n > 400.0 {
            break;
        }
    }
    // the product can land one rounding step above 1 near |x| = 6: the function never leaves [0, 1]
    let mut v = (std::f64::consts::FRAC_2_SQRT_PI * (-a2).exp() * sum).min(1.0);
    if a43_tts_plant(1) {
        v = 1.0 - (-a2 * 1.27).exp(); // planted: a rough curve instead of the real erf
    }
    if x < 0.0 {
        -v
    } else {
        v
    }
}

/// ONNX `Erf` on a float32 tensor.
pub(crate) fn erf(x: &Tensor) -> R<Tensor> {
    let v = x.f32s().map_err(|_| format!("onnx: Erf needs a float32 input, got {}", x.type_name()))?;
    // a70: from |x| = 4 on the result rounds to 1 in float32 (erfc(4) = 1.5e-8, half a step below 1 is 3.0e-8), so the series is not needed there
    let one = |&t: &f32| if t.abs() >= 4.0 && !a43_tts_plant(1) { 1f32.copysign(t) } else { erf64(t as f64) as f32 };
    let out: Vec<f32> = if v.len() >= 1 << 14 { v.par_iter().map(one).collect() } else { v.iter().map(one).collect() };
    Ok(Tensor::of_f32(x.shape.clone(), out))
}

// ------------------------------------------------------------------------------------------------ PRelu

/// ONNX `PRelu`: `x` where `x > 0`, else `slope * x`; the slope is broadcast to the data (unidirectionally: the result has the shape of `x`).
pub(crate) fn prelu(x: &Tensor, slope: &Tensor) -> R<Tensor> {
    let xv = x.f32s().map_err(|_| format!("onnx: PRelu needs a float32 input, got {}", x.type_name()))?;
    let sv = slope.f32s().map_err(|_| format!("onnx: PRelu needs a float32 slope, got {}", slope.type_name()))?;
    let (out, shape) = bcast2(xv, &x.shape, sv, &slope.shape, |v, s| if v > 0.0 { v } else if a43_tts_plant(2) { v } else { s * v })?;
    if shape != x.shape {
        return Err(format!("onnx: PRelu: the slope of shape {:?} cannot be broadcast to the data of shape {:?}", slope.shape, x.shape));
    }
    Ok(Tensor::of_f32(shape, out))
}

// ------------------------------------------------------------------------------------------------ Split

/// `len` indices of the axis starting at `start`, for every outer block: the data of one output of Split.
fn take_axis<T: Copy>(v: &[T], outer: usize, dim: usize, inner: usize, start: usize, len: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        let base = (o * dim + start) * inner;
        out.extend_from_slice(&v[base..base + len * inner]);
    }
    out
}

/// ONNX `Split` (opset 13 with the `split` input, opset 18 with `num_outputs`). Without sizes the axis is cut in equal parts; when it does not
/// divide evenly the last part is smaller (opset 18). The number of outputs is the number of output names of the node.
pub(crate) fn split(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let x = need(ins, 0, "Split")?;
    if x.shape.is_empty() {
        return Err("onnx: Split needs an input with at least one dimension".to_string());
    }
    let axis = norm(node.int("axis", 0)?, x.shape.len(), "Split")?;
    let dim = x.shape[axis];
    let n_out = node.outputs.len();
    if n_out == 0 {
        return Err("onnx: Split has no output".to_string());
    }
    let sizes: Vec<usize> = match ins.get(1).copied().flatten() {
        Some(s) => {
            let v = s.ints()?;
            if v.len() != n_out {
                return Err(format!("onnx: Split: {} sizes for {n_out} outputs", v.len()));
            }
            let mut out = Vec::with_capacity(v.len());
            for &k in &v {
                if k < 0 {
                    return Err("onnx: Split: a size is negative".to_string());
                }
                out.push(k as usize);
            }
            out
        }
        None => {
            let n = match node.attr("num_outputs") {
                Some(_) => node.int("num_outputs", n_out as i64)?.max(0) as usize,
                None => n_out,
            };
            if n == 0 || n != n_out {
                return Err(format!("onnx: Split: num_outputs {n} does not match the {n_out} outputs"));
            }
            let chunk = dim.div_ceil(n);
            let mut out = Vec::with_capacity(n);
            let mut left = dim;
            for _ in 0..n {
                let k = chunk.min(left);
                out.push(k);
                left -= k;
            }
            out
        }
    };
    if sizes.iter().sum::<usize>() != dim {
        return Err(format!("onnx: Split: the sizes {sizes:?} do not add up to the dimension {dim} of axis {axis}"));
    }
    let outer: usize = x.shape[..axis].iter().product();
    let inner: usize = x.shape[axis + 1..].iter().product();
    let mut res = Vec::with_capacity(n_out);
    let mut start = 0usize;
    for &len in &sizes {
        let mut shape = x.shape.clone();
        shape[axis] = len;
        let skip = a43_tts_plant(3) && start > 0; // planted: every part after the first repeats the first part's start
        let st = if skip { 0 } else { start };
        let data = tmap!(x, v => take_axis(v, outer, dim, inner, st, len));
        res.push(Tensor::new(shape, data)?);
        start += len;
    }
    Ok(res)
}

// ------------------------------------------------------------------------------------------------ Tile

/// ONNX `Tile`: the data repeated `repeats[i]` times along axis `i`.
pub(crate) fn tile(x: &Tensor, repeats: &Tensor) -> R<Tensor> {
    let reps = repeats.ints()?;
    if reps.len() != x.shape.len() {
        return Err(format!("onnx: Tile: {} repeats for the rank {}", reps.len(), x.shape.len()));
    }
    let mut out_shape = Vec::with_capacity(reps.len());
    for (&d, &r) in x.shape.iter().zip(reps.iter()) {
        if r < 0 {
            return Err("onnx: Tile: a repeat is negative".to_string());
        }
        out_shape.push(d.checked_mul(r as usize).ok_or_else(|| "onnx: Tile: the result is too large".to_string())?);
    }
    let n = checked_numel(&out_shape)?;
    check_bytes(n, 8)?;
    let rank = x.shape.len();
    // source index of every output element: walk the output in row-major order, keeping the source coordinate of each axis
    let src_strides: Vec<usize> = {
        let mut s = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            s[i] = s[i + 1] * x.shape[i + 1].max(1);
        }
        s
    };
    let mut idx: Vec<usize> = Vec::with_capacity(n);
    if n > 0 {
        let mut pos = vec![0usize; rank];
        for _ in 0..n {
            let mut src = 0usize;
            for a in 0..rank {
                let p = if a43_tts_plant(4) { pos[a].min(x.shape[a] - 1) } else { pos[a] % x.shape[a] };
                src += p * src_strides[a];
            }
            idx.push(src);
            for a in (0..rank).rev() {
                pos[a] += 1;
                if pos[a] < out_shape[a] {
                    break;
                }
                pos[a] = 0;
            }
        }
    }
    let data = tmap!(x, v => idx.iter().map(|&i| v[i]).collect());
    Tensor::new(out_shape, data)
}

// ------------------------------------------------------------------------------------------------ Pad, constant mode

/// ONNX `Pad` with `mode = constant`: `pads` is `[begin_0, ..., begin_{r-1}, end_0, ..., end_{r-1}]`; a negative value crops; the new cells hold `fill`.
pub(crate) fn pad_constant_t<T: Copy>(x: &[T], shape: &[usize], pads: &[i64], fill: T) -> R<(Vec<T>, Vec<usize>)> {
    let rank = shape.len();
    if pads.len() != 2 * rank {
        return Err(format!("onnx: Pad: {} pads for the rank {rank} (2 x rank are needed)", pads.len()));
    }
    let mut out_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        let d = shape[i] as i64 + pads[i] + pads[rank + i];
        if d < 0 {
            return Err("onnx: Pad: a negative pad crops more than the axis holds".to_string());
        }
        out_shape.push(d as usize);
    }
    let n = checked_numel(&out_shape)?;
    check_bytes(n, std::mem::size_of::<T>().max(1))?;
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return Ok((out, out_shape));
    }
    // row-major strides of the source
    let mut src_stride = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        src_stride[i] = src_stride[i + 1] * shape[i + 1].max(1);
    }
    let mut pos = vec![0usize; rank];
    for _ in 0..n {
        let mut inside = true;
        let mut src = 0usize;
        for a in 0..rank {
            let p = pos[a] as i64 - pads[a];
            if p < 0 || p >= shape[a] as i64 {
                inside = false;
                break;
            }
            src += p as usize * src_stride[a];
        }
        out.push(if inside { x[src] } else { fill });
        for a in (0..rank).rev() {
            pos[a] += 1;
            if pos[a] < out_shape[a] {
                break;
            }
            pos[a] = 0;
        }
    }
    Ok((out, out_shape))
}

/// The tensor of the data and the value of `constant_value` (a one-element tensor of the data's type; absent = 0).
pub(crate) fn pad_constant(x: &Tensor, pads: &[i64], value: Option<&Tensor>) -> R<Tensor> {
    let plant = a43_tts_plant(6);
    match &x.data {
        TensorData::F32(v) => {
            let fill = match value {
                Some(c) if !plant => c.scalar_f32()?,
                _ => 0.0,
            };
            let (o, s) = pad_constant_t(v, &x.shape, pads, fill)?;
            Tensor::new(s, TensorData::F32(o))
        }
        TensorData::I64(v) => {
            let fill = match value {
                Some(c) if !plant => c.scalar_i64()?,
                _ => 0,
            };
            let (o, s) = pad_constant_t(v, &x.shape, pads, fill)?;
            Tensor::new(s, TensorData::I64(o))
        }
        TensorData::Bool(v) => {
            let (o, s) = pad_constant_t(v, &x.shape, pads, false)?;
            Tensor::new(s, TensorData::Bool(o))
        }
        _ => Err(format!("onnx: Pad in constant mode does not take a {} tensor", x.type_name())),
    }
}

// ------------------------------------------------------------------------------------------------ BatchNormalization

/// ONNX `BatchNormalization` in inference mode: `(x - mean) / sqrt(var + epsilon) * scale + B` per channel (axis 1). Training mode is refused.
pub(crate) fn batch_norm(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    if node.int("training_mode", 0)? != 0 {
        return Err("onnx: BatchNormalization: the training mode is not supported".to_string());
    }
    if node.outputs.len() > 1 {
        return Err("onnx: BatchNormalization: only the first output (inference mode) is supported".to_string());
    }
    let x = need(ins, 0, "BatchNormalization")?;
    let xv = x.f32s().map_err(|_| format!("onnx: BatchNormalization needs a float32 input, got {}", x.type_name()))?;
    let scale = need(ins, 1, "BatchNormalization")?.f32s()?;
    let bias = need(ins, 2, "BatchNormalization")?.f32s()?;
    let mean = need(ins, 3, "BatchNormalization")?.f32s()?;
    let var = need(ins, 4, "BatchNormalization")?.f32s()?;
    let eps = node.float("epsilon", 1e-5)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err("onnx: BatchNormalization: epsilon must be a finite non-negative number".to_string());
    }
    if x.shape.len() < 2 {
        return Err("onnx: BatchNormalization needs an input of shape [N, C, ...]".to_string());
    }
    let c = x.shape[1];
    if scale.len() != c || bias.len() != c || mean.len() != c || var.len() != c {
        return Err(format!("onnx: BatchNormalization: scale, B, mean and var must have {c} values (one per channel)"));
    }
    let spatial: usize = x.shape[2..].iter().product();
    let mut out = vec![0f32; xv.len()];
    if spatial > 0 && c > 0 {
        for (i, (y, &v)) in out.iter_mut().zip(xv.iter()).enumerate() {
            let ch = (i / spatial) % c;
            let inv = if a43_tts_plant(5) { 1.0 / (var[ch] + eps) } else { 1.0 / (var[ch] + eps).sqrt() };
            *y = (v - mean[ch]) * inv * scale[ch] + bias[ch];
        }
    }
    Ok(Tensor::of_f32(x.shape.clone(), out))
}
