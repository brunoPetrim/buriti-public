//! The log-mel features of the speaker vector model: Kaldi's `fbank` with 80 bands, frames of 25 ms every 10 ms, a Hamming window and no dither, as
//! WeSpeaker computes them for this model (`wespeaker/cli/speaker.py`). The arithmetic follows torchaudio v2.5.1 `compliance/kaldi.py`
//! (BSD 2-Clause, copyright (c) 2017 Facebook Inc.): samples in the 16-bit range, frames that fit entirely in the audio only, the mean of
//! each frame removed, pre-emphasis 0.97, a 512-point power spectrum, triangles in the mel scale from 20 Hz to 8000 Hz, logarithm.
//!
//! The mean over time is removed later (`remove_mean`), over the piece the network sees.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::{nets::MELS, plant};

pub(crate) const FRAME: usize = 400;
pub(crate) const SHIFT: usize = 160;
const FFT: usize = 512;
const PREEMPH: f32 = 0.97;

/// Frames of a recording (only the ones that fit entirely).
pub(crate) fn frame_count(len: usize) -> usize {
    if len < FRAME {
        0
    } else {
        (len - FRAME) / SHIFT + 1
    }
}

struct Tables {
    window: Vec<f32>,
    /// cos and sin of -2 pi k / FFT for k < FFT / 2
    tw: Vec<(f32, f32)>,
    /// per band: the first bin and its weights
    banks: Vec<(usize, Vec<f32>)>,
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let tau = std::f64::consts::TAU;
        let window = (0..FRAME).map(|i| (0.54 - 0.46 * (tau * i as f64 / (FRAME - 1) as f64).cos()) as f32).collect();
        let tw = (0..FFT / 2).map(|k| { let a = -tau * k as f64 / FFT as f64; (a.cos() as f32, a.sin() as f32) }).collect();
        let (lo, hi) = (mel(20.0), mel(super::RATE as f64 / 2.0));
        let delta = (hi - lo) / (MELS + 1) as f64;
        let banks = (0..MELS)
            .map(|b| {
                let (left, centre, right) = (lo + b as f64 * delta, lo + (b + 1) as f64 * delta, lo + (b + 2) as f64 * delta);
                // the last bin (the Nyquist frequency) belongs to no triangle
                let w: Vec<f32> = (0..FFT / 2)
                    .map(|k| {
                        let m = mel(k as f64 * super::RATE as f64 / FFT as f64);
                        ((m - left) / (centre - left)).min((right - m) / (right - centre)).max(0.0) as f32
                    })
                    .collect();
                let first = w.iter().position(|&v| v > 0.0).unwrap_or(0);
                let last = w.iter().rposition(|&v| v > 0.0).map_or(first, |p| p + 1);
                (first, w[first..last].to_vec())
            })
            .collect();
        Tables { window, tw, banks }
    })
}

/// In-place radix-2 transform of `FFT` complex numbers.
fn fft(re: &mut [f32; FFT], im: &mut [f32; FFT], tw: &[(f32, f32)]) {
    let mut j = 0;
    for i in 1..FFT {
        let mut bit = FFT >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= FFT {
        let (half, skip) = (len / 2, FFT / len);
        for start in (0..FFT).step_by(len) {
            for k in 0..half {
                let (c, s) = tw[k * skip];
                let (a, b) = (start + k, start + k + half);
                let (tr, ti) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                (re[b], im[b]) = (re[a] - tr, im[a] - ti);
                re[a] += tr;
                im[a] += ti;
            }
        }
        len *= 2;
    }
}

/// `frame_count` rows of `MELS` log energies.
pub(crate) fn fbank(audio: &[i16]) -> Vec<f32> {
    let t = tables();
    let mut out = vec![0f32; frame_count(audio.len()) * MELS];
    out.par_chunks_mut(MELS).enumerate().for_each(|(f, row)| {
        let src = &audio[f * SHIFT..f * SHIFT + FRAME];
        let mean = (src.iter().map(|&s| i64::from(s)).sum::<i64>() as f64 / FRAME as f64) as f32;
        let (mut re, mut im) = ([0f32; FFT], [0f32; FFT]);
        for i in 0..FRAME {
            let x = f32::from(src[i]) - mean;
            // the first sample has no neighbour: Kaldi uses the sample itself
            let before = f32::from(src[i.saturating_sub(1)]) - mean;
            let k = if plant(8) { 0.0 } else { PREEMPH };
            re[i] = (x - k * before) * t.window[i];
        }
        fft(&mut re, &mut im, &t.tw);
        for (o, (first, w)) in row.iter_mut().zip(&t.banks) {
            let e: f32 = w.iter().enumerate().map(|(i, g)| g * (re[first + i] * re[first + i] + im[first + i] * im[first + i])).sum();
            *o = e.max(f32::EPSILON).ln();
        }
    });
    out
}

/// Takes the mean over time out of every band.
pub(crate) fn remove_mean(feats: &mut [f32]) {
    let n = feats.len() / MELS;
    if n == 0 {
        return;
    }
    let mut mean = [0f64; MELS];
    for row in feats.chunks_exact(MELS) {
        for (m, &v) in mean.iter_mut().zip(row) {
            *m += f64::from(v);
        }
    }
    for row in feats.chunks_exact_mut(MELS) {
        for (v, m) in row.iter_mut().zip(&mean) {
            *v -= (m / n as f64) as f32;
        }
    }
}
