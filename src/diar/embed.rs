//! A vector for every local speaker of every window: the ResNet trunk, then the mean and the deviation of its output over the frames where that
//! speaker talks alone, then the last layer.
//!
//! The pooling is the one of the graph (`TSTP` of WeSpeaker: the deviation divides by `n - 1` and adds 1e-8 under the root) with the frames
//! chosen by the segmentation, as `StatsPool` of pyannote.audio 3.3.2 does with weights of 0 and 1.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use super::fbank::{self, SHIFT};
use super::nets::{EmbNet, MELS};
use super::segment::{FRAMES, FRAME_CENTRE, FRAME_STEP, STEP, WINDOW};
use super::{check, cluster, plant, Mode, MIN_CLEAN_FRAMES};

/// Feature frames per trunk column (three layers with stride two).
pub(crate) const DOWN: usize = 8;
/// Feature frames of a block of the shared trunk (10 s, what the network saw in the references), and the margin on each side.
pub(crate) const BLOCK: usize = 1000;
pub(crate) const MARGIN: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SpeakerVector {
    pub window: usize,
    pub local: usize,
    /// frames where this speaker talks alone
    pub clean: usize,
    /// one unit long
    pub v: Vec<f32>,
}

/// A piece of the trunk output: `cols` columns of `rows` values stored by row; column 0 is the column `first` of the grid.
struct Piece {
    rows: usize,
    cols: usize,
    first: usize,
    data: Vec<f32>,
}

/// The columns (from `from` on, below `total`) that fall on a clean frame. Column `j` sees the audio around `j * 1280 + 200 + origin` samples from the
/// start of the window.
fn columns(clean: &[bool], origin: i64, from: usize, total: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for j in from..total {
        let at = (j * DOWN * SHIFT + fbank::FRAME / 2) as i64 + origin;
        if at >= WINDOW as i64 {
            break;
        }
        let f = ((at as f64 - FRAME_CENTRE) / FRAME_STEP as f64).round();
        if at >= 0 && f >= 0.0 && (f as usize) < FRAMES && (clean[f as usize] || plant(6)) {
            out.push(j);
        }
    }
    out
}

/// The mean and the deviation of the chosen columns.
fn pool(at: &dyn Fn(usize) -> Option<(usize, usize)>, pieces: &BTreeMap<usize, Piece>, cols: &[usize]) -> Result<Vec<f32>, String> {
    let rows = pieces.values().next().map_or(0, |p| p.rows);
    let mut where_ = Vec::with_capacity(cols.len());
    for &j in cols {
        let (k, c) = at(j).ok_or("a frame of the speaker vector model is missing")?;
        where_.push((&pieces[&k], c));
    }
    let n = cols.len() as f64;
    let mut out = vec![0f32; rows * 2];
    for r in 0..rows {
        let val = |&(p, c): &(&Piece, usize)| f64::from(p.data[r * p.cols + c]);
        let mean = where_.iter().map(val).sum::<f64>() / n;
        let sq = where_.iter().map(|w| (val(w) - mean).powi(2)).sum::<f64>();
        let var = sq / if plant(7) { n } else { n - 1.0 };
        out[r] = mean as f32;
        out[rows + r] = (var + 1e-8).sqrt() as f32;
    }
    Ok(out)
}

/// Runs the trunk over the feature frames `s..e`; `first` is the grid column of frame `s`.
fn trunk(net: &dyn EmbNet, feats: &[f32], s: usize, e: usize, first: usize, cancel: &AtomicBool) -> Result<Piece, String> {
    check(cancel)?;
    let mut x = feats[s * MELS..e * MELS].to_vec();
    fbank::remove_mean(&mut x);
    let (rows, cols, data) = net.trunk(x, e - s, cancel)?;
    if rows == 0 || cols != (e - s).div_ceil(DOWN) || data.len() != rows * cols {
        return Err(format!("the speaker vector model gave {cols} columns for {} frames", e - s));
    }
    Ok(Piece { rows, cols, first, data })
}

/// The feature frames the shared trunk reads for block `b` of a recording of `total` frames: the block with its margins, and never much less than a
/// whole block (a short last block borrows from the one before, or its mean would be that of a few words).
pub(crate) fn block_span(b: usize, total: usize) -> (usize, usize) {
    let s = (b * BLOCK).saturating_sub(MARGIN).min(total.saturating_sub(BLOCK)) / DOWN * DOWN;
    (s, ((b + 1) * BLOCK + MARGIN).min(total))
}

pub(crate) fn speaker_vectors(net: &dyn EmbNet, audio: &[i16], windows: &[Vec<u8>], mode: Mode, cancel: &AtomicBool) -> Result<Vec<SpeakerVector>, String> {
    let feats = fbank::fbank(audio);
    let frames = fbank::frame_count(audio.len());
    let per_block = BLOCK / DOWN;
    let grid = frames.div_ceil(DOWN);
    let mut out = Vec::new();
    let mut blocks: BTreeMap<usize, Piece> = BTreeMap::new();
    for (w, mask) in windows.iter().enumerate() {
        let start = w * STEP / SHIFT; // a window starts on a feature frame
        let end = (start + fbank::frame_count(WINDOW)).min(frames);
        if start >= end {
            continue;
        }
        let mut own: BTreeMap<usize, Piece> = BTreeMap::new();
        for local in 0..3 {
            let bit = 1u8 << local;
            let clean: Vec<bool> = mask.iter().map(|&m| if plant(5) { m & bit != 0 } else { m == bit }).collect();
            let n = clean.iter().filter(|&&c| c).count();
            if n < MIN_CLEAN_FRAMES {
                continue;
            }
            let stats = match mode {
                Mode::Shared => {
                    let cols = columns(&clean, -((w * STEP) as i64), (start / DOWN).saturating_sub(1), grid);
                    if cols.len() < 2 {
                        continue;
                    }
                    for b in cols.iter().map(|j| j / per_block) {
                        if !blocks.contains_key(&b) {
                            let (s, e) = block_span(b, frames);
                            let first = if plant(15) { b * per_block } else { s / DOWN };
                            blocks.insert(b, trunk(net, &feats, s, e, first, cancel)?);
                        }
                    }
                    let at = |j: usize| blocks.get(&(j / per_block)).and_then(|p| j.checked_sub(p.first).filter(|&c| c < p.cols)).map(|c| (j / per_block, c));
                    pool(&at, &blocks, &cols)?
                }
                Mode::Exact => {
                    let cols = columns(&clean, 0, 0, (end - start).div_ceil(DOWN));
                    if cols.len() < 2 {
                        continue;
                    }
                    if own.is_empty() {
                        own.insert(0, trunk(net, &feats, start, end, 0, cancel)?);
                    }
                    pool(&|j| Some((0, j)), &own, &cols)?
                }
            };
            let mut v = net.project(&stats)?;
            cluster::normalise(&mut v);
            out.push(SpeakerVector { window: w, local, clean: n, v });
        }
        // the windows only move forward: a block that ends before this one is not needed again
        blocks.retain(|&b, _| (b + 1) * BLOCK > start);
    }
    Ok(out)
}
