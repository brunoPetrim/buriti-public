//! The front end of Qwen3-ASR: the cut of long audio at quiet points and the log-mel of a clip.
//!
//! References, both read as text and rewritten here:
//! - the spectrogram: `mtmd_audio_preprocessor_qwen3a::process` of llama.cpp b13683 (`tools/mtmd/mtmd-audio.cpp`, MIT), which
//!   states that it follows `WhisperFeatureExtractor(truncation=False)`: 200 samples mirrored at BOTH ends, the last frame
//!   dropped (`n / 160` frames), and the floor `max - 8` taken over the frames kept of the whole clip;
//! - the cut: `split_audio_into_chunks` of `qwen_asr/inference/utils.py` (QwenLM/Qwen3-ASR, Apache 2.0, commit
//!   7c6daf77a2421100f5fb066495372c00129d39ff).

use rayon::prelude::*;

use super::plant;
use crate::native::audio::mel::{mel_filters, MelBug, HOP, N_BINS, N_FFT, SAMPLE_RATE};

/// `MIN_ASR_INPUT_SECONDS`: a shorter clip is completed with silence.
pub const MIN_SAMPLES: usize = SAMPLE_RATE / 2;
/// `search_expand_sec` and `min_window_ms` of the cut.
const SEARCH: usize = 5 * SAMPLE_RATE;
const QUIET: usize = SAMPLE_RATE / 10;

/// A spectrogram: the value of band `m` at frame `t` is `data[m * n + t]`.
pub struct Mel {
    pub n: usize,
    pub data: Vec<f32>,
}

/// The sample ranges of a clip cut every `max` samples or so, each time at the quietest point of the 5 s around the mark.
pub fn split(x: &[f32], max: usize) -> Vec<(usize, usize)> {
    split_with(x, max, SEARCH, QUIET)
}

pub(super) fn split_with(x: &[f32], max: usize, search: usize, win: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while x.len() - at > max {
        let cut = at + max;
        let (lo, hi) = (cut.saturating_sub(search).max(at), (cut + search).min(x.len()));
        let to = if hi - lo <= win { cut } else { lo + quietest(&x[lo..hi], win) };
        let to = to.clamp(at + 1, x.len());
        out.push((at, to));
        at = to;
    }
    out.push((at, x.len()));
    out
}

/// The quietest sample inside the quietest stretch of `win` samples (the first one among equals).
fn quietest(x: &[f32], win: usize) -> usize {
    let level = |i: usize| f64::from(x[i].abs()) * if plant(17) { -1.0 } else { 1.0 };
    let mut sum: f64 = (0..win).map(level).sum();
    let (mut best, mut at) = (sum, 0);
    for i in 1..=x.len() - win {
        sum += level(i + win - 1) - level(i - 1);
        if sum < best {
            (best, at) = (sum, i);
        }
    }
    (at..at + win).reduce(|a, b| if level(b) < level(a) { b } else { a }).unwrap_or(at)
}

/// The log-mel of a whole clip of at least `MIN_SAMPLES` samples (`transcribe` completes a shorter one).
pub fn log_mel(x: &[f32], n_mel: usize) -> Result<Mel, String> {
    if x.len() < MIN_SAMPLES {
        return Err("the audio is too short".into());
    }
    let len = x.len() as isize;
    let at = |i: isize| -> f64 {
        let j = match i {
            i if i < 0 => -i,
            i if i >= len && plant(1) => return 0.0,
            i if i >= len => 2 * len - 2 - i,
            i => i,
        };
        f64::from(x[j as usize])
    };
    let n = x.len() / HOP + usize::from(plant(2));
    let turn = |q: usize| 2.0 * std::f64::consts::PI * q as f64 / N_FFT as f64;
    let cos: Vec<f64> = (0..N_FFT).map(|q| turn(q).cos()).collect();
    let sin: Vec<f64> = (0..N_FFT).map(|q| turn(q).sin()).collect();
    let filters = mel_filters(n_mel, MelBug::None);
    const HALF: usize = N_FFT / 2;
    let mut frames = vec![0f32; n * n_mel]; // one row per frame
    frames.par_chunks_mut(n_mel).enumerate().for_each(|(t, out)| {
        let from = (t * HOP) as isize - HALF as isize;
        let y: Vec<f64> = (0..N_FFT).map(|j| at(from + j as isize) * (0.5 - 0.5 * cos[j])).collect();
        // a real signal: the samples `j` and `400 - j` share one cosine and one sine
        let even: Vec<f64> = (0..=HALF).map(|j| if j == 0 || j == HALF { y[j] } else { y[j] + y[N_FFT - j] }).collect();
        let odd: Vec<f64> = (0..HALF).map(|j| if j == 0 { 0.0 } else { y[j] - y[N_FFT - j] }).collect();
        let power: Vec<f64> = (0..N_BINS)
            .map(|k| {
                let re: f64 = even.iter().enumerate().map(|(j, v)| v * cos[j * k % N_FFT]).sum();
                let im: f64 = odd.iter().enumerate().map(|(j, v)| v * sin[j * k % N_FFT]).sum();
                re * re + im * im
            })
            .collect();
        for (m, o) in out.iter_mut().enumerate() {
            let e: f64 = filters[m * N_BINS..(m + 1) * N_BINS].iter().zip(&power).map(|(f, p)| f64::from(*f) * p).sum();
            *o = e.max(1e-10).log10() as f32;
        }
    });
    let top = |v: &[f32]| v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let whole = top(&frames);
    let mut data = vec![0f32; n_mel * n];
    for (t, row) in frames.chunks_exact(n_mel).enumerate() {
        let max = if plant(3) { top(row) } else { whole };
        for (m, v) in row.iter().enumerate() {
            data[m * n + t] = (v.max(max - 8.0) + 4.0) / 4.0;
        }
    }
    Ok(Mel { n, data })
}
