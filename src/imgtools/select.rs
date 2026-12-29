//! Selecting one object of a photo with points: SAM 2.1 Hiera tiny (a70). No HTTP here (`select_api.rs`).
//!
//! The model is two ONNX graphs. The first reads the picture once and gives three sets of features; the second turns the features and the
//! points into three candidate masks of 256 x 256 with one score each, in a fraction of the time, so every new point is quick.
//!
//! Ported from the image processor and the processor files of the export (`onnx-community/sam2.1-hiera-tiny-ONNX`, commit
//! b9034919d2d898944252ac8984061e0efa48ed21) and from the two graphs:
//! * the picture is resized straight to 1024 x 1024 (bilinear with averaging when it shrinks, the sides are not kept in proportion), divided by
//!   255 and normalised with the ImageNet mean and standard deviation, NCHW RGB;
//! * a point is given in pixels of that 1024 x 1024 square (the graph adds half a pixel itself), label 1 = part of the object, 0 = not part of it.
//!   No box is given: `input_boxes` has zero boxes and the graph adds the padding point itself;
//! * the masks are numbers around zero: they are resized to the picture (bilinear) and a pixel above 0 belongs to the object.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::onnx::{ops_seg::plant70, Session, Tensor, TensorData};
use crate::v1_images::{self, Rgb};

use super::pixels::{self, U2_MEAN, U2_STD};

/// The side of the square the model sees.
pub const SIDE: usize = 1024;
/// The side of a mask of the model.
pub const MASK_SIDE: usize = 256;
/// The most points of one selection.
pub const MAX_POINTS: usize = 32;
/// Memory of the model while it reads a picture, beyond the picture: 134 MB of weights and 524 MB of live values at the widest point of the
/// graph (added up from the shapes of the graph, not measured), with room for the copies of the operators.
pub const MODEL_BYTES: u64 = 1000 << 20;

/// A point in pixels of the picture; `on`: part of the object, or not part of it.
#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub on: bool,
}

/// The candidate masks: `scores.len()` planes of `MASK_SIDE * MASK_SIDE` numbers around zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Masks {
    pub scores: Vec<f32>,
    pub logits: Vec<f32>,
}

/// The graph that reads the picture.
pub trait Encoder: Send + Sync {
    fn encode(&self, input: Vec<f32>, cancel: &AtomicBool) -> Result<Vec<Tensor>, String>;
}

/// The graph that turns points into masks. `coords` has two numbers per point (in the 1024 square), `labels` one.
pub trait Decoder: Send + Sync {
    fn decode(&self, features: &[Tensor], coords: Vec<f32>, labels: Vec<i64>, cancel: &AtomicBool) -> Result<Masks, String>;
}

/// Loads the two graphs. The tests give their own.
pub trait SelLoader: Send + Sync {
    fn encoder(&self, file: &Path) -> Result<Box<dyn Encoder>, String>;
    fn decoder(&self, file: &Path) -> Result<Box<dyn Decoder>, String>;
}

// ------------------------------------------------------------------------------------------------ the real graphs

pub struct OnnxSelLoader;

impl SelLoader for OnnxSelLoader {
    fn encoder(&self, file: &Path) -> Result<Box<dyn Encoder>, String> {
        Ok(Box::new(OnnxEncoder(Session::load(file)?)))
    }
    fn decoder(&self, file: &Path) -> Result<Box<dyn Decoder>, String> {
        Ok(Box::new(OnnxDecoder(Session::load(file)?)))
    }
}

const FEATURES: [&str; 3] = ["image_embeddings.0", "image_embeddings.1", "image_embeddings.2"];

struct OnnxEncoder(Session);

fn take(outs: &mut Vec<(String, Tensor)>, name: &str) -> Result<Tensor, String> {
    let at = outs.iter().position(|(n, _)| n == name).ok_or_else(|| format!("the model has no output named {name}"))?;
    Ok(outs.swap_remove(at).1)
}

fn floats(t: Tensor, name: &str) -> Result<Vec<f32>, String> {
    match t.data {
        TensorData::F32(v) => Ok(v),
        _ => Err(format!("the model output {name} is not float32")),
    }
}

impl Encoder for OnnxEncoder {
    fn encode(&self, input: Vec<f32>, cancel: &AtomicBool) -> Result<Vec<Tensor>, String> {
        let t = Tensor { shape: vec![1, 3, SIDE, SIDE], data: TensorData::F32(input) };
        let mut outs = self.0.run(&[("pixel_values", t)], 0, cancel)?;
        FEATURES.iter().map(|n| take(&mut outs, n)).collect()
    }
}

struct OnnxDecoder(Session);

impl Decoder for OnnxDecoder {
    fn decode(&self, features: &[Tensor], coords: Vec<f32>, labels: Vec<i64>, cancel: &AtomicBool) -> Result<Masks, String> {
        let n = labels.len();
        if features.len() != FEATURES.len() || coords.len() != 2 * n {
            return Err("the points or the features have the wrong size".to_string());
        }
        let mut ins = vec![
            ("input_points", Tensor { shape: vec![1, 1, n, 2], data: TensorData::F32(coords) }),
            ("input_labels", Tensor { shape: vec![1, 1, n], data: TensorData::I64(labels) }),
            ("input_boxes", Tensor { shape: vec![1, 0, 4], data: TensorData::F32(Vec::new()) }),
        ];
        for (name, t) in FEATURES.iter().zip(features) {
            ins.push((*name, t.clone()));
        }
        let mut outs = self.0.run(&ins, 0, cancel)?;
        let scores = floats(take(&mut outs, "iou_scores")?, "iou_scores")?;
        let logits = floats(take(&mut outs, "pred_masks")?, "pred_masks")?;
        Ok(Masks { scores, logits })
    }
}

// ------------------------------------------------------------------------------------------------ pure pieces

/// The input of the first graph: `3 * 1024 * 1024` floats, NCHW, RGB, normalised.
pub fn input_of(img: &Rgb) -> Vec<f32> {
    let small = v1_images::resize(img, SIDE, SIDE);
    let mut out = Vec::with_capacity(3 * SIDE * SIDE);
    for c in 0..3 {
        let (mean, std) = if plant70(10) { (0.0, 1.0) } else { (U2_MEAN[c], U2_STD[c]) }; // planted: not normalised
        out.extend(small.data.chunks_exact(3).map(|p| (p[c] as f32 / 255.0 - mean) / std));
    }
    out
}

/// True when the list can be used: 1 to `MAX_POINTS` points, all inside a picture of `w * h`.
pub fn points_ok(points: &[Point], w: usize, h: usize) -> bool {
    !points.is_empty() && points.len() <= MAX_POINTS && points.iter().all(|p| p.x >= 0.0 && p.y >= 0.0 && p.x <= w as f32 && p.y <= h as f32)
}

/// The points as the second graph wants them: coordinates in the 1024 square and labels.
pub fn points_of(points: &[Point], w: usize, h: usize) -> (Vec<f32>, Vec<i64>) {
    let (kx, ky) = if plant70(11) { (1.0, 1.0) } else { (SIDE as f32 / w as f32, SIDE as f32 / h as f32) };
    let coords = points.iter().flat_map(|p| [p.x * kx, p.y * ky]).collect();
    let labels = points.iter().map(|p| (p.on != plant70(12)) as i64).collect();
    (coords, labels)
}

/// The candidates from the best score to the worst.
pub fn ranking(scores: &[f32]) -> Vec<usize> {
    let mut v: Vec<usize> = (0..scores.len()).collect();
    v.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    if plant70(13) {
        v.reverse(); // planted: the worst first
    }
    v
}

/// The mask `which` at `w * h`: 1 where the object is.
pub fn mask_at(m: &Masks, which: usize, w: usize, h: usize) -> Vec<u8> {
    let n = MASK_SIDE * MASK_SIDE;
    let plane = &m.logits[which * n..(which + 1) * n];
    pixels::resize_plane(plane, MASK_SIDE, MASK_SIDE, w, h).iter().map(|&v| (v > 0.0) as u8).collect()
}

/// The alpha plane of a cut-out: opaque on the object, transparent outside, and the average of the 3 x 3 neighbours on the edge, so that the edge
/// is not a staircase.
pub fn soft_alpha(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let mut sum = 0u32;
            for yy in y0..=y1 {
                sum += mask[yy * w + x0..=yy * w + x1].iter().map(|&v| v as u32).sum::<u32>();
            }
            let n = ((y1 - y0 + 1) * (x1 - x0 + 1)) as u32;
            let a = ((sum * 255 + n / 2) / n) as u8;
            out[y * w + x] = if plant70(14) { 255 - a } else { a }; // planted: inverted
        }
    }
    out
}

/// The size of the mask the page draws over the photo: the picture, or smaller with the longest side `cap`.
pub fn preview_size(w: usize, h: usize, cap: usize) -> (usize, usize) {
    let longest = w.max(h).max(1);
    if longest <= cap {
        return (w, h);
    }
    let k = cap as f64 / longest as f64;
    (((w as f64 * k).round() as usize).max(1), ((h as f64 * k).round() as usize).max(1))
}

// ------------------------------------------------------------------------------------------------ an open picture

/// A picture the first graph has read; the second graph waits for points.
pub struct Opened {
    pub img: Rgb,
    features: Vec<Tensor>,
    decoder: Box<dyn Decoder>,
}

fn cancelled() -> String {
    crate::errcode::coded("err_cancelled", &[], "Cancelled.")
}

impl Opened {
    /// Loads the first graph, reads the picture, lets that graph go and loads the second one. `progress(done)` of 2 steps.
    pub fn new(img: Rgb, encoder: &Path, decoder: &Path, loader: &dyn SelLoader, cancel: &AtomicBool, progress: &dyn Fn(usize)) -> Result<Opened, String> {
        let stop = |e: String| if cancel.load(Ordering::SeqCst) { cancelled() } else { e };
        let enc = loader.encoder(encoder)?;
        progress(1);
        let features = enc.encode(input_of(&img), cancel).map_err(stop)?;
        drop(enc);
        if cancel.load(Ordering::SeqCst) {
            return Err(cancelled());
        }
        let decoder = loader.decoder(decoder)?;
        progress(2);
        Ok(Opened { img, features, decoder })
    }

    /// The candidates for these points (`points_ok` was checked by the caller).
    pub fn masks(&self, points: &[Point], cancel: &AtomicBool) -> Result<Masks, String> {
        let (coords, labels) = points_of(points, self.img.w, self.img.h);
        let m = self.decoder.decode(&self.features, coords, labels, cancel)?;
        if m.scores.is_empty() || m.logits.len() != m.scores.len() * MASK_SIDE * MASK_SIDE {
            return Err(format!("the model gave {} scores and {} values", m.scores.len(), m.logits.len()));
        }
        if m.scores.iter().chain(&m.logits).any(|v| !v.is_finite()) {
            return Err("the model output has values that are not numbers".to_string());
        }
        Ok(m)
    }
}
