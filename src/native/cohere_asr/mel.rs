//! The front end of Cohere Transcribe 2: long audio cut at quiet points, dither, pre-emphasis, log-mel and per-band
//! normalisation. Rewritten from `feature_extraction_cohere_asr.py` of Hugging Face transformers (Apache 2.0; commit
//! dd59f2d81565e947553c77d5ab2b17a4bfaf2068), whose names are kept in the comments.
//!
//! The spectrogram is computed in f64 and rounded once (the reference computes it in f32): the difference is of the size of
//! the f32 rounding.

use rayon::prelude::*;

use super::plant;
use crate::native::whisper::rng::Mt19937;

pub const RATE: usize = 16_000;
pub const N_FFT: usize = 512;
pub const WIN: usize = 400;
pub const HOP: usize = 160;
const BINS: usize = N_FFT / 2 + 1;
const PREEMPHASIS: f32 = 0.97;
const DITHER: f32 = 1e-5;
/// `EPSILON` and `LOG_ZERO_GUARD_VALUE` of the reference.
const EPSILON: f64 = 1e-5;
const LOG_GUARD: f64 = 1.0 / 16_777_216.0; // 2^-24
/// `max_audio_clip_s`, `overlap_chunk_second` (how far back a quiet point is looked for) and `min_energy_window_samples`.
const MAX_CLIP: usize = 35 * RATE;
const SEARCH: usize = 5 * RATE;
const ENERGY_WINDOW: usize = 1600;

/// The sample ranges a clip is transcribed in: whole up to 30 s; above that, pieces of at most 35 s that end at the quietest
/// 0.1 s of their last 5 s (`_split_audio_chunks_energy`).
pub fn split(x: &[f32]) -> Vec<(usize, usize)> {
    split_with(x, MAX_CLIP, SEARCH, ENERGY_WINDOW)
}

pub(super) fn split_with(x: &[f32], clip: usize, search: usize, window: usize) -> Vec<(usize, usize)> {
    let total = x.len();
    // the reference skips the split up to `clip - search` and the split itself keeps up to `clip` whole: the same rule
    if total <= clip {
        return vec![(0, total)];
    }
    let mut out = Vec::new();
    let mut at = 0;
    while at < total {
        if at + clip >= total {
            out.push((at, total));
            break;
        }
        let (lo, hi) = (at + clip.saturating_sub(search), at + clip);
        let cut = quietest(x, lo, hi, window).clamp(at + 1, total);
        out.push((at, cut));
        at = cut;
    }
    out
}

/// `_find_split_point_energy`: the start of the quietest window (the first one among equals).
fn quietest(x: &[f32], lo: usize, hi: usize, window: usize) -> usize {
    let len = hi - lo;
    if len <= window {
        return (lo + hi) / 2;
    }
    let (mut best, mut at) = (f64::INFINITY, lo);
    for i in (0..len - window).step_by(window) {
        let e: f64 = x[lo + i..lo + i + window].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let e = if plant(11) { -e } else { e };
        if e < best {
            best = e;
            at = lo + i;
        }
    }
    at
}

/// `torch.randn(n)` on the CPU after `manual_seed(n)`, for `n >= 16` (PyTorch v2.5.1, `normal_fill` of
/// `aten/src/ATen/native/cpu/DistributionTemplates.h` and `uniform_real` of `TransformationHelper.h`): 24-bit uniform values,
/// Box-Muller in groups of 16 (8 radii, 8 angles), and the last 16 values drawn again when `n` is not a multiple of 16.
/// Its vectorised logarithm and sine are approximations, so the last bits can differ.
pub(super) fn seeded_noise(n: usize) -> Vec<f32> {
    if n < 16 {
        return vec![0.0; n]; // another algorithm there; a clip is never this short
    }
    let mut rng = Mt19937::new(n as u32);
    let mut uniform = || (rng.next_u32() & 0x00ff_ffff) as f32 / 16_777_216.0;
    let mut data: Vec<f32> = (0..n).map(|_| uniform()).collect();
    for block in data.chunks_exact_mut(16) {
        box_muller(block);
    }
    if n % 16 != 0 {
        let tail = &mut data[n - 16..];
        tail.iter_mut().for_each(|v| *v = uniform());
        box_muller(tail);
    }
    data
}

fn box_muller(b: &mut [f32]) {
    for j in 0..8 {
        let radius = (-2.0 * (1.0 - b[j]).ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * b[j + 8];
        b[j] = radius * theta.cos();
        b[j + 8] = radius * theta.sin();
    }
}

/// `mel_filter_bank(norm="slaney", mel_scale="slaney")` over 0 to 8000 Hz: for each band, the first bin and its weights.
fn filters(n_mel: usize) -> Vec<(usize, Vec<f32>)> {
    let log_step = 6.4f64.ln() / 27.0;
    let to_mel = |f: f64| if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + (f / 1000.0).ln() / log_step };
    let to_hz = |m: f64| if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * log_step).exp() };
    let top = to_mel(RATE as f64 / 2.0);
    let edge: Vec<f64> = (0..n_mel + 2).map(|i| to_hz(top * i as f64 / (n_mel + 1) as f64)).collect();
    (0..n_mel)
        .map(|m| {
            let (a, b, c) = (edge[m], edge[m + 1], edge[m + 2]);
            let w: Vec<f32> = (0..BINS)
                .map(|k| {
                    let f = k as f64 * RATE as f64 / N_FFT as f64;
                    (((f - a) / (b - a)).min((c - f) / (c - b)).max(0.0) * 2.0 / (c - a)) as f32
                })
                .collect();
            let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
            let end = w.iter().rposition(|v| *v > 0.0).map_or(first, |e| e + 1);
            (first, w[first..end].to_vec())
        })
        .collect()
}

/// A complex radix-2 transform of `N_FFT` points, in place.
struct Fft {
    cos: Vec<f64>,
    sin: Vec<f64>,
}

impl Fft {
    fn new() -> Fft {
        let angle = |k: usize| 2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64;
        Fft { cos: (0..N_FFT / 2).map(|k| angle(k).cos()).collect(), sin: (0..N_FFT / 2).map(|k| angle(k).sin()).collect() }
    }

    fn run(&self, re: &mut [f64], im: &mut [f64]) {
        let bits = N_FFT.trailing_zeros();
        for i in 0..N_FFT {
            let j = ((i as u32).reverse_bits() >> (32 - bits)) as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= N_FFT {
            let (half, step) = (len / 2, N_FFT / len);
            for s in (0..N_FFT).step_by(len) {
                for k in 0..half {
                    let (c, sn) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (s + k, s + k + half);
                    let (tr, ti) = (re[b] * c + im[b] * sn, im[b] * c - re[b] * sn);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// The filters, the window and the transform, built once per loaded model.
pub struct FrontEnd {
    pub n_mel: usize,
    window: Vec<f64>,
    filters: Vec<(usize, Vec<f32>)>,
    fft: Fft,
}

impl FrontEnd {
    pub fn new(n_mel: usize) -> FrontEnd {
        // `torch.hann_window(400, periodic=False)`
        let den = if plant(1) { WIN } else { WIN - 1 } as f64;
        let window = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / den).cos()).collect();
        FrontEnd { n_mel, window, filters: filters(n_mel), fft: Fft::new() }
    }

    /// The normalised log-mel of one piece, `frames x n_mel`, and the number of frames (10 ms each). The reference computes one
    /// frame more and masks it: it reaches the encoder as zeros, exactly as the padding of the convolutions does.
    pub fn features(&self, samples: &[f32]) -> (Vec<f32>, usize) {
        let frames = samples.len() / HOP;
        if frames < 2 {
            return (Vec::new(), 0); // no standard deviation: too short to be speech
        }
        let mut x = samples.to_vec();
        if !plant(18) {
            for (v, n) in x.iter_mut().zip(seeded_noise(samples.len())) {
                *v += DITHER * n;
            }
        }
        for i in (1..x.len()).rev() {
            x[i] -= PREEMPHASIS * x[i - 1];
        }
        let n_mel = self.n_mel;
        let mut out = vec![0f32; frames * n_mel];
        out.par_chunks_mut(n_mel).enumerate().for_each_init(
            || (vec![0f64; N_FFT], vec![0f64; N_FFT]),
            |(re, im), (t, row)| {
                re.fill(0.0);
                im.fill(0.0);
                // centred frames over a signal padded with zeros; the 400-point window sits in the middle of the 512 points
                let pad = (N_FFT - WIN) / 2;
                for (i, w) in self.window.iter().enumerate() {
                    let at = (t * HOP + pad + i).checked_sub(N_FFT / 2);
                    if let Some(v) = at.and_then(|a| x.get(a)) {
                        re[pad + i] = f64::from(*v) * w;
                    }
                }
                self.fft.run(re, im);
                for (o, (first, w)) in row.iter_mut().zip(&self.filters) {
                    let e: f64 = w.iter().enumerate().map(|(k, w)| f64::from(*w) * (re[first + k] * re[first + k] + im[first + k] * im[first + k])).sum();
                    *o = (e + LOG_GUARD).ln() as f32;
                }
            },
        );
        for m in 0..n_mel {
            let mean = (0..frames).map(|t| f64::from(out[t * n_mel + m])).sum::<f64>() / frames as f64;
            let den = if plant(2) { frames } else { frames - 1 } as f64;
            let var = (0..frames).map(|t| (f64::from(out[t * n_mel + m]) - mean).powi(2)).sum::<f64>() / den;
            let scale = 1.0 / (var.sqrt() + EPSILON);
            for t in 0..frames {
                let v = &mut out[t * n_mel + m];
                *v = ((f64::from(*v) - mean) * scale) as f32;
            }
        }
        (out, frames)
    }
}
