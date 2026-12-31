//! The front end of TinyASR: the log-mel filterbank of Kaldi with the settings the Zipformer recipes use (the library's
//! `src/fbank.rs` computes the same numbers): 16 kHz, a window of 25 ms every 10 ms, the mean of the window removed, pre-emphasis 0.97,
//! the Povey window, the power spectrum of 512 points, 80 triangular filters on the mel scale between 20 and 7600 Hz, the natural
//! logarithm with a floor of `f32::EPSILON`. No dither, no normalisation. Frame `i` is centred on sample `160 i + 80` and what falls
//! before the start or after the end of the clip is the clip mirrored (`snip_edges = false`).

use rayon::prelude::*;

use super::plant;

pub(super) const BINS: usize = 80;
pub(super) const RATE: usize = 16_000;
const LEN: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
const LOW_HZ: f64 = 20.0;
const HIGH_HZ: f64 = 7600.0;

/// One filter: the first spectrum bin it reads and its weights from there on.
struct Filter {
    first: usize,
    w: Vec<f32>,
}

pub(super) struct Fbank {
    window: Vec<f32>,
    filters: Vec<Filter>,
    /// cos and sin of -2 pi k / 512, k below 256
    turn: Vec<(f32, f32)>,
}

fn mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Frames of a finished clip of `n` samples.
pub(super) fn frames_of(n: usize) -> usize {
    (n + SHIFT / 2) / SHIFT
}

impl Fbank {
    pub fn new() -> Fbank {
        let power = if plant(7) { 1.0 } else { 0.85 };
        let window = (0..LEN).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (LEN - 1) as f64).cos()).powf(power) as f32).collect();
        let (lo, hi) = (mel(LOW_HZ), mel(if plant(9) { 8000.0 } else { HIGH_HZ }));
        let step = (hi - lo) / (BINS + 1) as f64;
        let filters = (0..BINS)
            .map(|b| {
                let (left, centre, right) = (lo + b as f64 * step, lo + (b + 1) as f64 * step, lo + (b + 2) as f64 * step);
                let mut f = Filter { first: 0, w: Vec::new() };
                for k in 0..FFT / 2 {
                    let m = mel(k as f64 * RATE as f64 / FFT as f64);
                    if m > left && m < right {
                        if f.w.is_empty() {
                            f.first = k;
                        }
                        f.w.push(if m <= centre { (m - left) / (centre - left) } else { (right - m) / (right - centre) } as f32);
                    }
                }
                f
            })
            .collect();
        let turn = (0..FFT / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / FFT as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Fbank { window, filters, turn }
    }

    /// Frame `i` of the clip `x` into `out` (`BINS` values).
    pub fn frame(&self, x: &[f32], i: usize, out: &mut [f32]) {
        let n = x.len() as isize;
        let start = (i * SHIFT + SHIFT / 2) as isize - (LEN / 2) as isize;
        let mut w = [0f32; LEN];
        for (j, v) in w.iter_mut().enumerate() {
            let mut s = start + j as isize;
            if plant(8) {
                *v = if s < 0 || s >= n { 0.0 } else { x[s as usize] };
                continue;
            }
            while s < 0 || s >= n {
                s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
            }
            *v = x[s as usize];
        }
        let mean = w.iter().sum::<f32>() / LEN as f32;
        w.iter_mut().for_each(|v| *v -= mean);
        if !plant(6) {
            for j in (1..LEN).rev() {
                w[j] -= 0.97 * w[j - 1];
            }
            w[0] -= 0.97 * w[0];
        }
        let mut re = [0f32; FFT];
        let mut im = [0f32; FFT];
        for j in 0..LEN {
            re[j] = w[j] * self.window[j];
        }
        self.fft(&mut re, &mut im);
        let mut power = [0f32; FFT / 2];
        for k in 0..FFT / 2 {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for (o, f) in out.iter_mut().zip(&self.filters) {
            let e: f32 = f.w.iter().zip(&power[f.first..]).map(|(a, b)| a * b).sum();
            *o = e.max(f32::EPSILON).ln();
        }
    }

    /// The features of a whole clip: `frames_of(x.len())` rows of `BINS`.
    pub fn features(&self, x: &[f32]) -> Vec<f32> {
        let t = frames_of(x.len());
        let mut out = vec![0f32; t * BINS];
        if x.is_empty() {
            return out;
        }
        out.par_chunks_mut(BINS * 32).enumerate().for_each(|(blk, rows)| {
            for (j, row) in rows.chunks_exact_mut(BINS).enumerate() {
                self.frame(x, blk * 32 + j, row);
            }
        });
        out
    }

    /// The discrete Fourier transform of 512 complex points, in place (radix 2, decimation in time).
    fn fft(&self, re: &mut [f32; FFT], im: &mut [f32; FFT]) {
        let mut j = 0usize;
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
            let step = FFT / len;
            for s in (0..FFT).step_by(len) {
                for k in 0..len / 2 {
                    let (c, d) = self.turn[k * step];
                    let (a, b) = (s + k, s + k + len / 2);
                    let (xr, xi) = (re[b] * c - im[b] * d, re[b] * d + im[b] * c);
                    re[b] = re[a] - xr;
                    im[b] = im[a] - xi;
                    re[a] += xr;
                    im[a] += xi;
                }
            }
            len <<= 1;
        }
    }
}
