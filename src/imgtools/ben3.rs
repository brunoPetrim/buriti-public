//! Background removal with BEN3 (`PramaLLC/BEN3`, the open version), a second choice beside U2-Netp (a70).
//!
//! Ported from `ben3.py` of the model repository (commit 65375e59851e9ce58ca5033bfa44f4ff75aa00d5) and from the graph itself:
//! * the picture is resized to 1024 x 1024 with Lanczos over 8 x 8 pixels (`cv2.INTER_LANCZOS4`, no averaging when it shrinks), the bytes are
//!   divided by 255 and go in as NCHW RGB; the mean and the standard deviation are applied INSIDE the graph;
//! * the graph gives three candidate masks (`masks`, already 0..1) and one score for each (`scores`); the mask with the best score is taken
//!   (`select_hypothesis`). The makers' commercial version joins the three with a fusion network that is not part of the open files;
//! * the mask is resized to the picture (bilinear, half-pixel centres), clamped to 0..1 and becomes the alpha channel. It is NOT stretched to
//!   0..1 as the one of U2-Netp is.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::onnx::ops_seg::plant70;
use crate::v1_images::Rgb;

use super::{net::Net, pixels, removebg::Removed};

/// The catalog id.
pub const ID: &str = "ben3";
/// The side of the square the model sees.
pub const SIDE: usize = 1024;
/// Memory of the model beyond the picture: 0.43 GB of weights and 1.6 GB of live values at the widest point of the graph (added up from the
/// shapes of the graph, not measured), with room for the copies of the operators.
pub const MODEL_BYTES: u64 = 2700 << 20;

/// The 8 weights of the Lanczos kernel (a = 4) for a sample that lies `x` (0..1) after the fourth pixel; they add up to one.
/// `sinc(d) * sinc(d / 4)` with `d` the distance to each pixel, divided by the sum, which is what `interpolateLanczos4` of OpenCV computes.
pub fn lanczos4(x: f64) -> [f32; 8] {
    use std::f64::consts::PI;
    let mut w = [0f64; 8];
    for (i, v) in w.iter_mut().enumerate() {
        let d = x + 3.0 - i as f64;
        *v = if d.abs() < 1e-6 { 1.0 } else { (PI * d).sin() * (PI * d / 4.0).sin() * 4.0 / (PI * PI * d * d) };
    }
    let sum: f64 = if plant70(16) { 1.05 } else { w.iter().sum() }; // planted: the weights do not add up to one
    w.map(|v| (v / sum) as f32)
}

/// For each output position: the first of the 8 source pixels (it may lie outside: the edge is repeated) and their weights.
fn axis(src: usize, dst: usize) -> Vec<(isize, [f32; 8])> {
    let scale = src as f64 / dst as f64;
    (0..dst)
        .map(|o| {
            let f = (o as f64 + 0.5) * scale - 0.5;
            let lo = f.floor();
            (lo as isize - 3, lanczos4(f - lo))
        })
        .collect()
}

/// `cv2.resize(..., interpolation=cv2.INTER_LANCZOS4)` of an RGB picture (OpenCV rounds its weights to 11 bits: one level of difference is possible).
pub fn lanczos4_resize(img: &Rgb, dw: usize, dh: usize) -> Rgb {
    let (xs, ys) = (axis(img.w, dw), axis(img.h, dh));
    let clampi = |v: isize, n: usize| v.clamp(0, n as isize - 1) as usize;
    let mut mid = vec![0f32; dw * img.h * 3];
    for (row, out) in img.data.chunks_exact(img.w * 3).zip(mid.chunks_exact_mut(dw * 3)) {
        for (px, (lo, w)) in out.chunks_exact_mut(3).zip(&xs) {
            for (k, &c) in w.iter().enumerate() {
                let at = clampi(lo + k as isize, img.w) * 3;
                for j in 0..3 {
                    px[j] += c * row[at + j] as f32;
                }
            }
        }
    }
    let stride = dw * 3;
    let mut data = vec![0u8; stride * dh];
    let mut acc = vec![0f32; stride];
    for (out, (lo, w)) in data.chunks_exact_mut(stride).zip(&ys) {
        acc.fill(0.0);
        for (k, &c) in w.iter().enumerate() {
            let y = clampi(lo + k as isize, img.h);
            for (a, &p) in acc.iter_mut().zip(&mid[y * stride..(y + 1) * stride]) {
                *a += c * p;
            }
        }
        for (o, &a) in out.iter_mut().zip(&acc) {
            *o = a.round().clamp(0.0, 255.0) as u8;
        }
    }
    Rgb { w: dw, h: dh, data }
}

/// The input of the graph: `3 * 1024 * 1024` floats in 0..1, NCHW, RGB.
pub fn input_of(img: &Rgb) -> Vec<f32> {
    let small = lanczos4_resize(img, SIDE, SIDE);
    let mut out = Vec::with_capacity(3 * SIDE * SIDE);
    for c in 0..3 {
        out.extend(small.data.chunks_exact(3).map(|p| p[c] as f32 / 255.0));
    }
    out
}

/// The position of the best score (the first one on a tie, as `argmax`).
pub fn best_of(scores: &[f32]) -> usize {
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] {
            best = i;
        }
    }
    best
}

fn cancelled() -> String {
    crate::errcode::coded("err_cancelled", &[], "Cancelled.")
}

/// Runs the model once and returns the picture with its background made transparent.
pub fn remove_background(img: &Rgb, net: &dyn Net, cancel: &AtomicBool) -> Result<Removed, String> {
    if img.w == 0 || img.h == 0 || img.data.len() != img.w * img.h * 3 {
        return Err("the picture has the wrong size".to_string());
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(cancelled());
    }
    let outs = net
        .infer_named(input_of(img), [1, 3, SIDE, SIDE], &["masks", "scores"], cancel)
        .map_err(|e| if cancel.load(Ordering::SeqCst) { cancelled() } else { e })?;
    let [(masks, shape), (scores, _)] = outs.as_slice() else {
        return Err("the model gave the wrong number of outputs".to_string());
    };
    let plane = SIDE * SIDE;
    if scores.is_empty() || masks.len() != scores.len() * plane {
        return Err(format!("the model output has shape {shape:?} and {} scores", scores.len()));
    }
    if scores.iter().chain(masks).any(|v| !v.is_finite()) {
        return Err("the model output has values that are not numbers".to_string());
    }
    let k = if plant70(8) { 0 } else { best_of(scores) }; // planted: always the first mask
    let mask = &masks[k * plane..(k + 1) * plane];
    let stretched: Vec<f32>;
    let mask = if plant70(9) {
        stretched = pixels::normalise_mask(mask, SIDE)?; // planted: stretched to 0..1 as for U2-Netp
        stretched.as_slice()
    } else {
        mask
    };
    let alpha = pixels::alpha_for(mask, SIDE, img.w, img.h);
    let rgba = pixels::compose_rgba(img, &alpha)?;
    Ok(Removed { rgba, alpha })
}
