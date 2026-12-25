//! `Resize` and `Upsample` on NCHW float32 tensors (a56, conv2d lot): `nearest` (the four `nearest_mode` values) and `linear` (bilinear), with
//! every `coordinate_transformation_mode` of ONNX except `tf_crop_and_resize`.
//!
//! The older `Resize` of `wire.rs` (any rank, scales computed as `out / in` in float32) stays for the other cases: `resize_any` sends a tensor of
//! rank 4 whose batch and channel sizes do not change to the code here, everything else to `wire.rs`. The code here uses the scale the model
//! gives (`scales` input) when there is one, otherwise `out / in`; the coordinates are worked out in f64 (onnxruntime uses f32: the two can
//! differ only where a coordinate is within a rounding error of a half, and then only for a scale that is not a power of two).
//!
//! Formulas (`x` is the output index, `scale` the scale of the axis, `in` and `out` the sizes):
//! * `half_pixel`: `(x + 0.5) / scale - 0.5`;  `pytorch_half_pixel`: the same when `out > 1`, else 0;
//! * `align_corners`: `x * (in - 1) / (out - 1)` (0 when `out = 1`);  `asymmetric`: `x / scale`;  `tf_half_pixel_for_nn`: `(x + 0.5) / scale`;
//! * `half_pixel_symmetric`: `offset + (x + 0.5) / scale - 0.5` with `offset = in/2 * (1 - out / (in * scale))`.
//!
//! `nearest` rounds that coordinate with `nearest_mode` (`round_prefer_floor` by default, `round_prefer_ceil`, `floor`, `ceil`) and clamps it to
//! `0..in`; `linear` clamps it to `0..=in-1` and mixes the two neighbours. The output size is `sizes`, or `floor(in * scale)`.

use rayon::prelude::*;

use super::conv2d::plant;
use super::graph::Node;
use super::ops_basic::{need, opt};
use super::proto::AttrVal;
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};
use super::{ops_extra, ops_nn, wire};

/// The coordinate in the input of the output cell `o`.
fn orig_coord(coord: &str, o: usize, inn: usize, out: usize, scale: f64) -> R<f64> {
    let of = o as f64;
    Ok(match coord {
        "half_pixel" => (of + 0.5) / scale - 0.5,
        "pytorch_half_pixel" => {
            if out > 1 {
                (of + 0.5) / scale - 0.5
            } else {
                0.0
            }
        }
        "align_corners" => {
            if out > 1 {
                of * (inn as f64 - 1.0) / (out as f64 - 1.0)
            } else {
                0.0
            }
        }
        "asymmetric" => of / scale,
        "tf_half_pixel_for_nn" => (of + 0.5) / scale,
        "half_pixel_symmetric" => {
            let adjustment = out as f64 / (inn as f64 * scale);
            let center = inn as f64 / 2.0;
            center * (1.0 - adjustment) + (of + 0.5) / scale - 0.5
        }
        other => return Err(format!("onnx: Resize: coordinate_transformation_mode {other} is not supported")),
    })
}

/// The input cell a `nearest` output cell reads.
fn nearest_index(xo: f64, mode: &str, inn: usize) -> R<usize> {
    let fl = xo.floor();
    let tie = xo - fl == 0.5;
    // planted: the tie goes the other way (round_prefer_floor and round_prefer_ceil swapped)
    let mode = match (mode, plant(8)) {
        ("round_prefer_floor", true) => "round_prefer_ceil",
        ("round_prefer_ceil", true) => "round_prefer_floor",
        (m, _) => m,
    };
    let v = match mode {
        "floor" => fl,
        "ceil" => xo.ceil(),
        "round_prefer_floor" => {
            if tie {
                fl
            } else {
                xo.round()
            }
        }
        "round_prefer_ceil" => {
            if tie {
                fl + 1.0
            } else {
                xo.round()
            }
        }
        other => return Err(format!("onnx: Resize: nearest_mode {other} is not supported")),
    };
    if v.is_nan() {
        return Ok(0);
    }
    Ok((v as isize).clamp(0, inn as isize - 1) as usize)
}

/// The two input cells and their weights for a `linear` output cell.
fn linear_taps(xo: f64, inn: usize) -> (usize, usize, f32, f32) {
    let x = if xo.is_nan() { 0.0 } else { xo.clamp(0.0, (inn - 1) as f64) };
    let i0 = x.floor() as usize;
    let i1 = (i0 + 1).min(inn - 1);
    let f = (x - i0 as f64) as f32;
    (i0, i1, 1.0 - f, f)
}

/// Resizes the two spatial axes of `[N, C, H, W]` data. `scale_hw` are the scales of the axes; `mode` is `nearest` or `linear`.
fn resize_hw(xv: &[f32], shape: [usize; 4], out_hw: [usize; 2], scale_hw: [f64; 2], coord: &str, mode: &str, nearest: &str) -> R<Vec<f32>> {
    let [n, c, h, w] = shape;
    let [oh, ow] = out_hw;
    if shape.iter().any(|&d| d == 0) || oh == 0 || ow == 0 {
        return Err("onnx: Resize: no dimension may be zero".to_string());
    }
    if checked_numel(&shape)? != xv.len() {
        return Err("onnx: Resize: the input length does not match its shape".to_string());
    }
    let total = checked_numel(&[n, c, oh, ow])?;
    check_bytes(total, 4)?;
    // planted: for the linear mode the half_pixel and asymmetric formulas are exchanged
    let coord = match (coord, mode == "linear" && plant(6)) {
        ("half_pixel", true) => "asymmetric",
        ("asymmetric", true) => "half_pixel",
        (c, _) => c,
    };
    let mut out = vec![0f32; total];
    if mode == "nearest" {
        let mut my = Vec::with_capacity(oh);
        for o in 0..oh {
            my.push(nearest_index(orig_coord(coord, o, h, oh, scale_hw[0])?, nearest, h)?);
        }
        let mut mx = Vec::with_capacity(ow);
        for o in 0..ow {
            mx.push(nearest_index(orig_coord(coord, o, w, ow, scale_hw[1])?, nearest, w)?);
        }
        out.par_chunks_mut(ow).enumerate().for_each(|(r, row)| {
            let (plane, y) = (r / oh, r % oh);
            let src = &xv[plane * h * w + my[y] * w..plane * h * w + (my[y] + 1) * w];
            for (o, v) in row.iter_mut().enumerate() {
                *v = src[mx[o]];
            }
        });
    } else {
        let mut my = Vec::with_capacity(oh);
        for o in 0..oh {
            my.push(linear_taps(orig_coord(coord, o, h, oh, scale_hw[0])?, h));
        }
        let mut mx = Vec::with_capacity(ow);
        for o in 0..ow {
            mx.push(linear_taps(orig_coord(coord, o, w, ow, scale_hw[1])?, w));
        }
        out.par_chunks_mut(ow).enumerate().for_each(|(r, row)| {
            let (plane, y) = (r / oh, r % oh);
            let (y0, y1, wy0, wy1) = my[y];
            let r0 = &xv[plane * h * w + y0 * w..plane * h * w + (y0 + 1) * w];
            let r1 = &xv[plane * h * w + y1 * w..plane * h * w + (y1 + 1) * w];
            for (o, v) in row.iter_mut().enumerate() {
                let (x0, x1, wx0, wx1) = mx[o];
                let top = wx0 * r0[x0] + wx1 * r0[x1];
                let bot = wx0 * r1[x0] + wx1 * r1[x1];
                *v = wy0 * top + wy1 * bot;
            }
        });
    }
    Ok(out)
}

/// The size of one axis from a scale: `floor(in * scale)`.
fn scaled_size(inn: usize, s: f64) -> R<usize> {
    let d = (inn as f64 * s).floor();
    if !d.is_finite() || !(0.0..=4.0e9).contains(&d) {
        return Err("onnx: Resize: a scale gives a size that is not valid".to_string());
    }
    Ok(d as usize)
}

/// `Resize` of the executor: rank 4 with the same batch and channel sizes takes the path here, the rest the older code of `wire.rs`.
pub(crate) fn resize_any(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Resize")?;
    let mode = node.string("mode", "nearest")?;
    if x.shape.len() == 4 && (mode == "nearest" || mode == "linear") {
        if let Some(t) = resize4(node, ins, x, &mode)? {
            return Ok(t);
        }
    }
    wire::resize(node, ins)
}

fn resize4(node: &Node, ins: &[Option<&Tensor>], x: &Tensor, mode: &str) -> R<Option<Tensor>> {
    let coord = node.string("coordinate_transformation_mode", "half_pixel")?;
    if coord == "tf_crop_and_resize" {
        return Err("onnx: Resize: coordinate_transformation_mode tf_crop_and_resize is not supported".to_string());
    }
    if node.int("antialias", 0)? != 0 || node.int("exclude_outside", 0)? != 0 {
        return Err("onnx: Resize: antialias and exclude_outside are not supported".to_string());
    }
    if node.attr("axes").is_some() {
        return Err("onnx: Resize: the attribute axes is not supported".to_string());
    }
    let nearest = node.string("nearest_mode", "round_prefer_floor")?;
    let scales = opt(ins, 2).filter(|t| t.numel() > 0);
    let sizes = opt(ins, 3).filter(|t| t.numel() > 0);
    if scales.is_some() && sizes.is_some() {
        return Err("onnx: Resize takes scales or sizes, not both".to_string());
    }
    let mut out_shape = [0usize; 4];
    let mut sc = [1f64; 4];
    if let Some(sz) = sizes {
        let v = sz.ints()?;
        if v.len() != 4 {
            return Err("onnx: Resize: sizes must have one value per dimension".to_string());
        }
        for i in 0..4 {
            out_shape[i] = usize::try_from(v[i]).map_err(|_| "onnx: Resize: a size is negative".to_string())?;
            sc[i] = out_shape[i] as f64 / x.shape[i] as f64;
        }
    } else if let Some(s) = scales {
        let v = s.f32s()?;
        if v.len() != 4 {
            return Err("onnx: Resize: scales must have one value per dimension".to_string());
        }
        for i in 0..4 {
            sc[i] = v[i] as f64;
            out_shape[i] = scaled_size(x.shape[i], sc[i])?;
        }
    } else {
        return Err("onnx: Resize needs scales or sizes".to_string());
    }
    if out_shape[0] != x.shape[0] || out_shape[1] != x.shape[1] {
        return Ok(None);
    }
    if sc[2..].iter().any(|&s| !(s > 0.0) || !s.is_finite()) {
        return Err("onnx: Resize: a scale must be positive".to_string());
    }
    let shape = [x.shape[0], x.shape[1], x.shape[2], x.shape[3]];
    let out = resize_hw(x.f32s()?, shape, [out_shape[2], out_shape[3]], [sc[2], sc[3]], &coord, mode, &nearest)?;
    Ok(Some(Tensor::new(out_shape.to_vec(), TensorData::F32(out))?))
}

/// `Upsample` (opsets 7 to 9, replaced by Resize): the scales are the second input (opset 9) or the attribute `scales` (opset 7); the mode is
/// `nearest` or `linear` (`bilinear` in opset 7); the coordinates are `asymmetric` and the nearest rounding is `floor`.
pub(crate) fn upsample(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Upsample")?;
    let mode = match node.string("mode", "nearest")?.as_str() {
        "nearest" => "nearest",
        "linear" | "bilinear" => "linear",
        other => return Err(format!("onnx: Upsample: the mode {other} is not supported")),
    };
    let sc: Vec<f32> = match opt(ins, 1) {
        Some(t) => t.f32s()?.to_vec(),
        None => match node.attr("scales") {
            Some(AttrVal::Floats(v)) => v.clone(),
            _ => return Err("onnx: Upsample needs scales (the second input or the attribute scales)".to_string()),
        },
    };
    let rank = x.shape.len();
    if sc.len() != rank || sc.iter().any(|&s| !(s > 0.0) || !s.is_finite()) {
        return Err("onnx: Upsample: scales must be positive and have one value per dimension".to_string());
    }
    let mut out_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        out_shape.push(scaled_size(x.shape[i], sc[i] as f64)?);
    }
    check_bytes(checked_numel(&out_shape)?, 4)?;
    let xv = x.f32s()?;
    let out = if rank == 4 && out_shape[0] == x.shape[0] && out_shape[1] == x.shape[1] {
        resize_hw(xv, [x.shape[0], x.shape[1], x.shape[2], x.shape[3]], [out_shape[2], out_shape[3]], [sc[2] as f64, sc[3] as f64], "asymmetric", mode, "floor")?
    } else if mode == "nearest" {
        ops_nn::resize_nearest(xv, &x.shape, &out_shape, "asymmetric", "floor")?
    } else {
        ops_extra::resize_linear(xv, &x.shape, &out_shape, Some(sc.as_slice()), "asymmetric")?
    };
    Tensor::new(out_shape, TensorData::F32(out))
}
