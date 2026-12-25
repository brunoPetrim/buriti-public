//! 2-D pooling of the pure-Rust ONNX interpreter (a56, conv2d lot): `MaxPool` (with the optional `Indices` output), `AveragePool`,
//! `GlobalAveragePool` and `GlobalMaxPool` on NCHW float32 tensors.
//!
//! Attributes handled: `kernel_shape` (required), `strides`, `dilations`, `pads` (`[top, left, bottom, right]`), `auto_pad` (`NOTSET`,
//! `VALID`, `SAME_UPPER`, `SAME_LOWER`), `ceil_mode`, `count_include_pad` (AveragePool), `storage_order` (MaxPool: 0 only when `Indices` is
//! asked for).
//!
//! Output size: `floor((in + pad_begin + pad_end - dil*(k-1) - 1) / stride) + 1`, or the ceiling with `ceil_mode = 1`; with `ceil_mode` the
//! last window must start inside the input or in the left padding (a window that would start in the right padding is dropped, the rule of
//! PyTorch and of onnxruntime). The padding of a MaxPool never wins (it is minus infinity); an AveragePool divides by the number of cells
//! of the window that are inside the input, or, with `count_include_pad = 1`, inside the padded input.
//!
//! One plane `(batch item, channel)` is one parallel task; inside it the order of the work is fixed, so the bits never depend on the number of
//! threads (a maximum does not depend on the order at all; the sums of AveragePool are added in the order kernel row, kernel column).

use rayon::prelude::*;

use super::conv2d::{pair, plant, resolve_pads, span};
use super::graph::Node;
use super::ops_basic::need;
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

struct PGeo {
    k: [usize; 2],
    stride: [usize; 2],
    dil: [usize; 2],
    /// `[top, left, bottom, right]`.
    pads: [usize; 4],
}

/// The output length of one axis (see the module comment).
fn out_len(inn: usize, k: usize, stride: usize, dil: usize, pb: usize, pe: usize, ceil: bool) -> R<usize> {
    let span = dil.saturating_mul(k - 1).saturating_add(1);
    let padded = inn + pb + pe;
    if padded < span {
        return Err("onnx: pooling: the window is larger than the padded input".to_string());
    }
    let num = padded - span;
    let ceil = ceil && !plant(4);
    let mut o = if ceil { num.div_ceil(stride) } else { num / stride } + 1;
    if ceil && (o - 1) * stride >= inn + pb {
        o -= 1;
    }
    Ok(o)
}

/// Reads the attributes of a pooling node on a tensor of rank 4 and gives the geometry and the output size `[OH, OW]`.
fn geometry(node: &Node, x: &Tensor) -> R<(PGeo, [usize; 2])> {
    if x.shape.len() != 4 {
        return Err(format!("onnx: {} needs an input of shape [N, C, H, W] (2-D pooling only)", node.op));
    }
    if x.shape.iter().any(|&d| d == 0) {
        return Err(format!("onnx: {}: no dimension may be zero", node.op));
    }
    if node.attr("kernel_shape").is_none() {
        return Err(format!("onnx: {} needs the attribute kernel_shape", node.op));
    }
    let k = pair(node, "kernel_shape", 1, 1)?;
    let stride = pair(node, "strides", 1, 1)?;
    let dil = pair(node, "dilations", 1, 1)?;
    let k_eff = [dil[0].saturating_mul(k[0] - 1).saturating_add(1), dil[1].saturating_mul(k[1] - 1).saturating_add(1)];
    let pads = resolve_pads(node, [x.shape[2], x.shape[3]], k_eff, stride)?;
    let ceil = node.int("ceil_mode", 0)? != 0;
    let oh = out_len(x.shape[2], k[0], stride[0], dil[0], pads[0], pads[2], ceil)?;
    let ow = out_len(x.shape[3], k[1], stride[1], dil[1], pads[1], pads[3], ceil)?;
    Ok((PGeo { k, stride, dil, pads }, [oh, ow]))
}

// ------------------------------------------------------------------------------------------------ MaxPool

/// The maximum of every window of one plane (`x` is `h * w`, `out` is `oh * ow`). Padding is ignored.
fn max_plane(x: &[f32], h: usize, w: usize, g: &PGeo, oh: usize, ow: usize, out: &mut [f32]) {
    // planted: the padding counts as a zero
    out.fill(if plant(11) { 0.0 } else { f32::NEG_INFINITY });
    let (pt, pl) = (g.pads[0] as isize, g.pads[1] as isize);
    for y in 0..oh {
        let orow = &mut out[y * ow..(y + 1) * ow];
        for a in 0..g.k[0] {
            let iy = (y * g.stride[0] + a * g.dil[0]) as isize - pt;
            if iy < 0 || iy >= h as isize {
                continue;
            }
            let xrow = &x[iy as usize * w..(iy as usize + 1) * w];
            for b in 0..g.k[1] {
                let off = (b * g.dil[1]) as isize - pl;
                let (lo, hi) = span(off, ow, g.stride[1], w);
                if lo >= hi {
                    continue;
                }
                if g.stride[1] == 1 {
                    let start = (lo as isize + off) as usize;
                    for (o, &v) in orow[lo..hi].iter_mut().zip(&xrow[start..start + (hi - lo)]) {
                        if v > *o {
                            *o = v;
                        }
                    }
                } else {
                    for ox in lo..hi {
                        let v = xrow[((ox * g.stride[1]) as isize + off) as usize];
                        if v > orow[ox] {
                            orow[ox] = v;
                        }
                    }
                }
            }
        }
    }
}

/// Like `max_plane` and also the flat index (into the whole input tensor, row-major, `base` is the first index of the plane) of the first
/// maximum of every window in the order kernel row, kernel column.
#[allow(clippy::too_many_arguments)]
fn max_plane_idx(x: &[f32], h: usize, w: usize, g: &PGeo, oh: usize, ow: usize, base: i64, out: &mut [f32], idx: &mut [i64]) {
    let (pt, pl) = (g.pads[0] as isize, g.pads[1] as isize);
    for y in 0..oh {
        for ox in 0..ow {
            let mut best = if plant(11) { 0.0 } else { f32::NEG_INFINITY };
            let mut at: i64 = base;
            for a in 0..g.k[0] {
                let iy = (y * g.stride[0] + a * g.dil[0]) as isize - pt;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                for b in 0..g.k[1] {
                    let ix = (ox * g.stride[1] + b * g.dil[1]) as isize - pl;
                    if ix < 0 || ix >= w as isize {
                        continue;
                    }
                    let v = x[iy as usize * w + ix as usize];
                    if v > best {
                        best = v;
                        at = base + (iy as usize * w + ix as usize) as i64;
                    }
                }
            }
            out[y * ow + ox] = best;
            idx[y * ow + ox] = at;
        }
    }
}

/// `MaxPool`: outputs `Y` and, when the node names a second output, `Indices` (int64).
pub(crate) fn max_pool(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let x = need(ins, 0, "MaxPool")?;
    let xv = x.f32s()?;
    let (g, [oh, ow]) = geometry(node, x)?;
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    let want_idx = node.outputs.get(1).is_some_and(|s| !s.is_empty());
    if want_idx && node.int("storage_order", 0)? != 0 {
        return Err("onnx: MaxPool: Indices with storage_order 1 are not supported".to_string());
    }
    let osz = oh * ow;
    let total = checked_numel(&[n, c, oh, ow])?;
    check_bytes(total, if want_idx { 12 } else { 4 })?;
    let mut out = vec![0f32; total];
    let shape = vec![n, c, oh, ow];
    if !want_idx {
        out.par_chunks_mut(osz).enumerate().for_each(|(i, o)| max_plane(&xv[i * h * w..(i + 1) * h * w], h, w, &g, oh, ow, o));
        return Ok(vec![Tensor::new(shape, TensorData::F32(out))?]);
    }
    let mut idx = vec![0i64; total];
    out.par_chunks_mut(osz).zip(idx.par_chunks_mut(osz)).enumerate().for_each(|(i, (o, ix))| {
        max_plane_idx(&xv[i * h * w..(i + 1) * h * w], h, w, &g, oh, ow, (i * h * w) as i64, o, ix);
    });
    Ok(vec![Tensor::new(shape.clone(), TensorData::F32(out))?, Tensor::new(shape, TensorData::I64(idx))?])
}

// ------------------------------------------------------------------------------------------------ AveragePool

/// For every output position of one axis: how many window taps are counted (`include_pad`: inside the padded input; else inside the input).
fn counts(n_out: usize, inn: usize, k: usize, stride: usize, dil: usize, pb: usize, pe: usize, include_pad: bool) -> Vec<usize> {
    (0..n_out)
        .map(|o| {
            (0..k)
                .filter(|&b| {
                    let pos = (o * stride + b * dil) as isize - pb as isize;
                    if include_pad {
                        pos < (inn + pe) as isize
                    } else {
                        pos >= 0 && pos < inn as isize
                    }
                })
                .count()
        })
        .collect()
}

/// `AveragePool` (float32).
pub(crate) fn average_pool(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "AveragePool")?;
    let xv = x.f32s()?;
    let (g, [oh, ow]) = geometry(node, x)?;
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    // planted: count_include_pad is read the wrong way round
    let include_pad = (node.int("count_include_pad", 0)? != 0) != plant(12);
    let total = checked_numel(&[n, c, oh, ow])?;
    check_bytes(total, 4)?;
    let cnt_h = counts(oh, h, g.k[0], g.stride[0], g.dil[0], g.pads[0], g.pads[2], include_pad);
    let cnt_w = counts(ow, w, g.k[1], g.stride[1], g.dil[1], g.pads[1], g.pads[3], include_pad);
    let (pt, pl) = (g.pads[0] as isize, g.pads[1] as isize);
    let mut out = vec![0f32; total];
    out.par_chunks_mut(oh * ow).enumerate().for_each(|(i, plane)| {
        let xp = &xv[i * h * w..(i + 1) * h * w];
        for y in 0..oh {
            let orow = &mut plane[y * ow..(y + 1) * ow];
            for a in 0..g.k[0] {
                let iy = (y * g.stride[0] + a * g.dil[0]) as isize - pt;
                if iy < 0 || iy >= h as isize {
                    continue;
                }
                let xrow = &xp[iy as usize * w..(iy as usize + 1) * w];
                for b in 0..g.k[1] {
                    let off = (b * g.dil[1]) as isize - pl;
                    let (lo, hi) = span(off, ow, g.stride[1], w);
                    if lo >= hi {
                        continue;
                    }
                    if g.stride[1] == 1 {
                        let start = (lo as isize + off) as usize;
                        for (o, &v) in orow[lo..hi].iter_mut().zip(&xrow[start..start + (hi - lo)]) {
                            *o += v;
                        }
                    } else {
                        for ox in lo..hi {
                            orow[ox] += xrow[((ox * g.stride[1]) as isize + off) as usize];
                        }
                    }
                }
            }
            for (ox, o) in orow.iter_mut().enumerate() {
                let d = cnt_h[y] * cnt_w[ox];
                *o = if d > 0 { *o / d as f32 } else { 0.0 };
            }
        }
    });
    Tensor::new(vec![n, c, oh, ow], TensorData::F32(out))
}

/// The output length rule for the tests that want to call it directly (the checks of the kernels are written in `conv2d_tests.rs`).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn out_len_for_tests(inn: usize, k: usize, stride: usize, dil: usize, pb: usize, pe: usize, ceil: bool) -> usize {
    out_len(inn, k, stride, dil, pb, pe, ceil).unwrap()
}

// ------------------------------------------------------------------------------------------------ Global pools

/// `GlobalAveragePool` (`max = false`) and `GlobalMaxPool` (`max = true`): the mean (summed in f64, in memory order) or the maximum of all the
/// spatial positions of every `(batch item, channel)` plane; the result is `[N, C, 1, ..., 1]`.
pub(crate) fn global_pool(x: &Tensor, max: bool) -> R<Tensor> {
    let xv = x.f32s()?;
    if x.shape.len() < 3 {
        return Err("onnx: GlobalAveragePool and GlobalMaxPool need an input of shape [N, C, ...]".to_string());
    }
    let (n, c) = (x.shape[0], x.shape[1]);
    let sp: usize = x.shape[2..].iter().product();
    if n == 0 || c == 0 || sp == 0 {
        return Err("onnx: a global pool needs every dimension to be at least 1".to_string());
    }
    let mut out = vec![0f32; n * c];
    out.par_iter_mut().enumerate().for_each(|(i, o)| {
        let p = &xv[i * sp..(i + 1) * sp];
        *o = if max {
            let mut m = f32::NEG_INFINITY;
            for &v in p {
                if v > m {
                    m = v;
                }
            }
            m
        } else {
            let mut s = 0f64;
            for &v in p {
                s += v as f64;
            }
            (s / sp as f64) as f32
        };
    });
    let mut shape = vec![n, c];
    shape.extend(std::iter::repeat(1).take(x.shape.len() - 2));
    Tensor::new(shape, TensorData::F32(out))
}
