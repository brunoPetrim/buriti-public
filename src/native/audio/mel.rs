//! Log-mel spectrogram exactly as llama.cpp b12606 builds it for Voxtral (`mtmd_audio_preprocessor_whisper` in
//! `tools/mtmd/mtmd-audio.cpp` and `mtmd_audio_log_mel` in `mtmd-subcontext.cpp`; read as text, rewritten here). (D100)
//!
//! 16 kHz mono input; 400-sample periodic Hann window, hop 160, no centering of the usual kind: the signal is placed after
//! 200 samples that mirror its own start (`x[200] .. x[1]`) and is followed by 30 s plus 200 samples of zeros. Power
//! spectrum (201 bins), 128 Slaney mel filters with Slaney area normalisation (0 to 8000 Hz), `log10(max(e, 1e-10))`, then
//! the Whisper scaling **over the whole clip** (not per chunk): floor at `max - 8`, then `(v + 4) / 4`. The result is cut
//! into chunks of 3000 frames (30 s); the last chunk is completed by the zero padding.

use rayon::prelude::*;

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_BINS: usize = N_FFT / 2 + 1;
/// frames of one 30 s chunk
pub const CHUNK_FRAMES: usize = 3000;
const REFLECT: usize = N_FFT / 2;

/// Defects the tests plant on purpose (`MelBug::None` in production).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MelBug {
    #[default]
    None,
    /// HTK mel scale instead of Slaney
    HtkScale,
    /// no area normalisation of the filters
    NoAreaNorm,
    /// symmetric Hann window instead of periodic
    SymmetricWindow,
    /// zeros instead of the mirrored samples before the signal
    NoReflectPad,
    /// floor at `max - 8` computed per chunk instead of over the whole clip
    PerChunkMax,
}

/// `n_mel × N_BINS` filter weights (row = mel band).
pub fn mel_filters(n_mel: usize, bug: MelBug) -> Vec<f32> {
    let htk = bug == MelBug::HtkScale;
    let (min_log_hz, lin_slope) = (1000.0f64, 3.0 / 200.0);
    let min_log_mel = min_log_hz * lin_slope;
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |f: f64| {
        if htk {
            2595.0 * (1.0 + f / 700.0).log10()
        } else if f < min_log_hz {
            f * lin_slope
        } else {
            min_log_mel + (f / min_log_hz).ln() / log_step
        }
    };
    let to_hz = |m: f64| {
        if htk {
            700.0 * (10f64.powf(m / 2595.0) - 1.0)
        } else if m < min_log_mel {
            m / lin_slope
        } else {
            min_log_hz * ((m - min_log_mel) * log_step).exp()
        }
    };
    let (lo, hi) = (to_mel(0.0), to_mel(SAMPLE_RATE as f64 / 2.0));
    let points: Vec<f64> = (0..n_mel + 2).map(|i| to_hz(lo + (hi - lo) * (i as f64 / (n_mel + 1) as f64))).collect();
    let bin_hz = SAMPLE_RATE as f64 / N_FFT as f64;
    let mut out = vec![0f32; n_mel * N_BINS];
    for m in 0..n_mel {
        let (left, center, right) = (points[m], points[m + 1], points[m + 2]);
        let norm = if bug == MelBug::NoAreaNorm { 1.0 } else { 2.0 / (right - left).max(1e-30) };
        for k in 0..N_BINS {
            let f = k as f64 * bin_hz;
            let w = if f >= left && f <= center {
                (f - left) / (center - left).max(1e-30)
            } else if f > center && f <= right {
                (right - f) / (right - center).max(1e-30)
            } else {
                0.0
            };
            out[m * N_BINS + k] = (w * norm) as f32;
        }
    }
    out
}

/// Number of 30 s chunks a clip of `n_samples` becomes (at least one for any non-empty clip).
pub fn n_chunks(n_samples: usize) -> usize {
    if n_samples == 0 {
        return 0;
    }
    // llama.cpp pads clips shorter than the reflection to 201 samples, and counts a partial frame
    let n = n_samples.max(REFLECT + 1);
    ((n - 1) / HOP + 1).div_ceil(CHUNK_FRAMES)
}

/// The log-mel of a whole clip, already cut into 30 s chunks.
pub struct Mel {
    pub n_mel: usize,
    /// each chunk is `n_mel × CHUNK_FRAMES`, planar: value of band `m` at frame `t` in `m * CHUNK_FRAMES + t`
    pub chunks: Vec<Vec<f32>>,
}

pub fn log_mel(samples: &[f32], n_mel: usize, bug: MelBug) -> Result<Mel, String> {
    log_mel_with(samples, n_mel, None, bug)
}

/// `log_mel` with the filter bank of a model file (`n_mel x 201`, row per band) instead of the computed one.
pub fn log_mel_with(samples: &[f32], n_mel: usize, file_filters: Option<&[f32]>, bug: MelBug) -> Result<Mel, String> {
    if samples.is_empty() {
        return Err("the audio is empty".into());
    }
    if n_mel == 0 || n_mel > 256 {
        return Err(format!("invalid number of mel bands: {n_mel}"));
    }
    // far beyond any real audio; also keeps the squared values and their sums finite
    if samples.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
        return Err("the audio has invalid sample values".into());
    }
    let n = samples.len().max(REFLECT + 1);
    let sample = |i: usize| samples.get(i).copied().unwrap_or(0.0);
    // signal as the frames see it: [mirror of x[1..=200]] [x] [zeros: 30 s + 200]
    let total = n + SAMPLE_RATE * 30 + 2 * REFLECT;
    let mut padded = vec![0f32; total];
    for (i, p) in padded.iter_mut().take(REFLECT).enumerate() {
        *p = if bug == MelBug::NoReflectPad { 0.0 } else { sample(REFLECT - i) };
    }
    for i in 0..n {
        padded[REFLECT + i] = sample(i);
    }

    let denom = if bug == MelBug::SymmetricWindow { N_FFT - 1 } else { N_FFT };
    let window: Vec<f32> = (0..N_FFT)
        .map(|i| (0.5 * (1.0 - ((2.0 * std::f64::consts::PI * i as f64 / denom as f64) as f32).cos() as f64)) as f32)
        .collect();
    let theta = |q: usize| 2.0 * std::f64::consts::PI * q as f64 / N_FFT as f64;
    let cos: Vec<f32> = (0..N_FFT).map(|q| theta(q).cos() as f32).collect();
    let sin: Vec<f32> = (0..N_FFT).map(|q| theta(q).sin() as f32).collect();
    let filters = match file_filters {
        Some(f) if f.len() == n_mel * N_BINS && f.iter().all(|v| v.is_finite() && v.abs() < 1e6) => f.to_vec(),
        Some(_) => return Err("the model file has invalid mel filters".into()),
        None => mel_filters(n_mel, bug),
    };
    // each filter is non-zero only in a short range of bins
    let span: Vec<(usize, usize)> = (0..n_mel)
        .map(|m| {
            let row = &filters[m * N_BINS..(m + 1) * N_BINS];
            let a = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let b = row.iter().rposition(|&w| w != 0.0).map_or(a, |p| p + 1);
            (a, b)
        })
        .collect();

    let chunks_n = n_chunks(samples.len());
    let n_frames = chunks_n * CHUNK_FRAMES; // never more than the (total - N_FFT) / HOP + 1 frames of the padded signal
    debug_assert!(n_frames <= (total - N_FFT) / HOP + 1);
    let silent = 1e-10f32.ln() * (1.0 / 10f32.ln());
    let mut frames = vec![silent; n_frames * n_mel]; // frame-major
    frames.par_chunks_mut(n_mel).enumerate().for_each(|(t, out)| {
        let x = &padded[t * HOP..t * HOP + N_FFT];
        if x.iter().all(|&v| v == 0.0) {
            return; // silence (most of the padding): every band is at the floor
        }
        let mut wx = [0f64; N_FFT];
        for j in 0..N_FFT {
            wx[j] = (window[j] * x[j]) as f64;
        }
        let mut power = [0f32; N_BINS];
        for (k, p) in power.iter_mut().enumerate() {
            let (mut re, mut im, mut q) = (0f64, 0f64, 0usize);
            for &v in &wx {
                re += v * cos[q] as f64;
                im += v * sin[q] as f64;
                q += k;
                if q >= N_FFT {
                    q -= N_FFT;
                }
            }
            *p = (re * re + im * im) as f32;
        }
        for (m, o) in out.iter_mut().enumerate() {
            let (a, b) = span[m];
            let e: f64 = (a..b).map(|k| power[k] as f64 * filters[m * N_BINS + k] as f64).sum();
            *o = (e as f32).max(1e-10).ln() * (1.0 / 10f32.ln());
        }
    });

    // Whisper scaling over the whole clip. The frames past the last chunk are silence, which cannot raise the maximum.
    let max_of = |v: &[f32]| v.iter().copied().fold(silent, f32::max);
    let global = max_of(&frames);
    let chunks = (0..chunks_n)
        .map(|c| {
            let part = &frames[c * CHUNK_FRAMES * n_mel..(c + 1) * CHUNK_FRAMES * n_mel];
            let floor = if bug == MelBug::PerChunkMax { max_of(part) } else { global } - 8.0;
            let mut planar = vec![0f32; n_mel * CHUNK_FRAMES];
            for t in 0..CHUNK_FRAMES {
                for m in 0..n_mel {
                    planar[m * CHUNK_FRAMES + t] = (part[t * n_mel + m].max(floor) + 4.0) / 4.0;
                }
            }
            planar
        })
        .collect();
    Ok(Mel { n_mel, chunks })
}
