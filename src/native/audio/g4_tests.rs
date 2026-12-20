//! Tests of the Gemma 4 audio path (A20-G4AUD, `g4.rs`): the counts at their limits, the mel front end against a literal construction of
//! the Hugging Face feature extractor, the subsampling convolutions against a direct f64 convolution, the local attention against a
//! LITERAL implementation of the blocked form of the reference (chunks, unfold, Transformer-XL relative shift, mask function), the
//! convolution module, a whole synthetic encoder (tiny random weights in a real GGUF file, read back by the loader) against an f64
//! implementation of the reference architecture, malformed files, and `#[ignore]` tests with the real files. Planted defects are
//! `BURITI_PLANT_A20_G4AUD=<n>` (list in `g4.rs`); every one must make some test of this file or of `gemma4_tests/audio_wire.rs` fail.

use std::collections::HashMap;

use super::g4::*;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};

struct Rng(u64);
impl Rng {
    /// uniform in [-1, 1)
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn max_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
}

// ------------------------------------------------------------------------------------------------ counts

#[test]
fn counts_follow_the_reference_formulas_at_the_limits() {
    // hand-computed from `(N + 160 - 321) / 160 + 1` (16,000 samples give 99 frames, as the feature extractor's own example says)
    for (n, frames) in [(0usize, 0usize), (160, 0), (161, 1), (320, 1), (321, 2), (480, 2), (16_000, 99), (480_000, 2999)] {
        assert_eq!(n_mel_frames(n), frames, "{n} samples");
    }
    // two convolutions of kernel 3, stride 2, padding 1 are ceil(ceil(t / 2) / 2)
    for (t, tokens) in [(0usize, 0usize), (1, 1), (2, 1), (3, 1), (4, 1), (5, 2), (7, 2), (99, 25), (2999, 750)] {
        assert_eq!(tokens_of_frames(t), tokens, "{t} frames");
    }
    for t in 1..3000usize {
        assert_eq!(tokens_of_frames(t), t.div_ceil(2).div_ceil(2), "{t}");
    }
    assert_eq!(n_tokens(480_000), MAX_TOKENS_PER_CLIP);
    assert_eq!(n_tokens(16_000), 25);
}

#[test]
fn clips_are_cut_in_30_second_parts_and_a_tail_without_a_frame_is_dropped() {
    assert!(chunks(0).is_empty() && chunks(160).is_empty());
    assert_eq!(chunks(161), vec![(0, 161)]);
    assert_eq!(chunks(480_000), vec![(0, 480_000)]);
    assert_eq!(chunks(480_001), vec![(0, 480_000)], "one sample after 30 s is no frame: no token, no part");
    assert_eq!(chunks(480_161), vec![(0, 480_000), (480_000, 161)]);
    assert_eq!(chunks(2 * 480_000 + 500), vec![(0, 480_000), (480_000, 480_000), (960_000, 500)]);
    assert_eq!(n_tokens(480_161), 751);
    assert_eq!(n_tokens(2 * 480_000), 1500);
}

// ------------------------------------------------------------------------------------------------ mel

/// The filters as `transformers.audio_utils.mel_filter_bank` builds them (`norm=None`, `mel_scale="htk"`): slopes between the filter
/// edges and the FFT frequencies, `max(0, min(down, up))`.
fn ref_filters(n_mel: usize) -> Vec<Vec<f64>> {
    let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel2hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let fft_freqs: Vec<f64> = (0..257).map(|k| 8000.0 * k as f64 / 256.0).collect();
    let (lo, hi) = (hz2mel(0.0), hz2mel(8000.0));
    let filter_freqs: Vec<f64> = (0..n_mel + 2).map(|i| mel2hz(lo + (hi - lo) * i as f64 / (n_mel + 1) as f64)).collect();
    let diff: Vec<f64> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();
    (0..n_mel)
        .map(|m| {
            (0..257)
                .map(|k| {
                    let slope = |i: usize| filter_freqs[i] - fft_freqs[k];
                    let down = -slope(m) / diff[m];
                    let up = slope(m + 2) / diff[m + 1];
                    down.min(up).max(0.0)
                })
                .collect()
        })
        .collect()
}

#[test]
fn mel_filters_equal_the_htk_construction_of_the_feature_extractor() {
    let ours = mel_filters(128);
    let theirs = ref_filters(128);
    assert_eq!(ours.len(), 128 * 257);
    let mut worst = 0f64;
    for m in 0..128 {
        for k in 0..257 {
            worst = worst.max((ours[m * 257 + k] - theirs[m][k]).abs());
        }
    }
    assert!(worst < 1e-9, "{worst}");
    // shape facts: no weight above 1, the highest filter reaches 8000 Hz, the lowest ones are narrower than a bin (some stay empty)
    assert!(ours.iter().all(|&w| (0.0..=1.0 + 1e-12).contains(&w)));
    assert!(ours[127 * 257 + 256] > 0.0 || ours[127 * 257 + 255] > 0.0);
    assert!((0..128).any(|m| ours[m * 257..(m + 1) * 257].iter().all(|&w| w == 0.0)), "the narrow filters below one FFT bin stay empty");
}

/// The feature extractor written out: 160 zeros in front, unfold frames of 321 and keep 320, periodic Hann, a 512-point rfft by explicit
/// angles, magnitude, the filters, `ln(mel + 0.001)`.
fn ref_log_mel(samples: &[f32], n_mel: usize) -> Vec<Vec<f64>> {
    let filters = ref_filters(n_mel);
    let mut padded = vec![0f32; 160];
    padded.extend_from_slice(samples);
    let frames = (padded.len() - 321) / 160 + 1;
    (0..frames)
        .map(|t| {
            let x: Vec<f64> = (0..320).map(|j| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / 320.0).cos()) * padded[t * 160 + j] as f64).collect();
            let mag: Vec<f64> = (0..257)
                .map(|k| {
                    let (mut re, mut im) = (0f64, 0f64);
                    for (j, v) in x.iter().enumerate() {
                        let a = -2.0 * std::f64::consts::PI * (k * j) as f64 / 512.0;
                        re += v * a.cos();
                        im += v * a.sin();
                    }
                    (re * re + im * im).sqrt()
                })
                .collect();
            (0..n_mel).map(|m| ((0..257).map(|k| mag[k] * filters[m][k]).sum::<f64>() + 0.001).ln()).collect()
        })
        .collect()
}

fn tones(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            (0.4 * (2.0 * std::f64::consts::PI * 440.0 * t).sin() + 0.2 * (2.0 * std::f64::consts::PI * (300.0 + 1500.0 * t) * t).sin()) as f32 + 0.02 * r.next()
        })
        .collect()
}

#[test]
fn log_mel_equals_a_literal_feature_extractor() {
    for (n, seed) in [(4000usize, 5u64), (1000, 6), (161, 7)] {
        let x = tones(n, seed);
        let (ours, t) = log_mel(&x, 128).unwrap();
        let theirs = ref_log_mel(&x, 128);
        assert_eq!(t, theirs.len(), "frame count for {n} samples");
        assert_eq!(t, n_mel_frames(n));
        let flat: Vec<f64> = theirs.iter().flatten().copied().collect();
        let d = max_diff(&ours, &flat);
        assert!(d < 2e-4, "{n} samples: largest difference {d}");
    }
}

#[test]
fn log_mel_of_silence_and_an_impulse_are_hand_computable() {
    // silence: every value is ln(0.001) (the floor is an offset), 19 frames for 3200 samples
    let (z, t) = log_mel(&vec![0f32; 3200], 128).unwrap();
    assert_eq!(t, 19);
    let floor = (0.001f64).ln() as f32;
    assert!(z.iter().all(|&v| (v - floor).abs() < 1e-6));
    // an impulse of 0.5 at sample 0 sits at position 160 of frame 0, where the periodic Hann window is exactly 1: every bin of the magnitude
    // is 0.5, so a band is ln(0.5 * (sum of its filter) + 0.001); in frame 1 it sits at position 0 (window 0): silence
    let mut x = vec![0f32; 3200];
    x[0] = 0.5;
    let (m, _) = log_mel(&x, 128).unwrap();
    let f = ref_filters(128);
    for band in 0..128 {
        let want = (0.5 * f[band].iter().sum::<f64>() + 0.001).ln();
        assert!((m[band] as f64 - want).abs() < 1e-5, "band {band}: {} against {want}", m[band]);
        assert!((m[128 + band] - floor).abs() < 1e-6, "frame 1, band {band}");
    }
    assert!(log_mel(&vec![0f32; 160], 128).is_err(), "less than one frame");
    assert!(log_mel(&[f32::NAN; 400], 128).is_err());
}

#[test]
fn the_mel_floor_is_an_offset_and_the_clamp_of_llama_is_a_different_number() {
    assert_eq!(floor_mel(0.0, false), 0.001);
    assert_eq!(floor_mel(0.0, true), 0.001);
    assert_eq!(floor_mel(0.001, false), 0.002);
    assert_eq!(floor_mel(0.001, true), 0.001);
    assert_eq!(floor_mel(2.0, true), 2.0);
}

// ------------------------------------------------------------------------------------------------ subsampling

fn ref_subsample(sw: &SubWeights, mel: &[f32], t: usize, n_mel: usize) -> (Vec<f64>, usize) {
    // direct convolution as PyTorch defines it: input [c][time][freq], zero padding 1 on both axes, kernel [out][in][kt][kf], stride 2
    let mut cur: Vec<f64> = mel.iter().map(|&v| v as f64).collect(); // c = 1, laid out [time][freq]
    let (mut c_in, mut t_in, mut f_in) = (1usize, t, n_mel);
    fn at(c: usize, ti: usize, fi: usize, tt: usize, ff: usize, buf: &[f64]) -> f64 {
        buf[(c * tt + ti) * ff + fi]
    }
    for (w, nw, c_out) in [(&sw.w0, &sw.n0, sw.ch0), (&sw.w1, &sw.n1, sw.ch1)] {
        let (t_out, f_out) = ((t_in + 2 - 3) / 2 + 1, (f_in + 2 - 3) / 2 + 1);
        let mut out = vec![0f64; c_out * t_out * f_out];
        for co in 0..c_out {
            for to in 0..t_out {
                for fo in 0..f_out {
                    let mut s = 0f64;
                    for ci in 0..c_in {
                        for kt in 0..3 {
                            for kf in 0..3 {
                                let (ti, fi) = ((to * 2 + kt) as isize - 1, (fo * 2 + kf) as isize - 1);
                                if ti >= 0 && (ti as usize) < t_in && fi >= 0 && (fi as usize) < f_in {
                                    s += w[((co * c_in + ci) * 3 + kt) * 3 + kf] as f64 * at(ci, ti as usize, fi as usize, t_in, f_in, &cur);
                                }
                            }
                        }
                    }
                    out[(co * t_out + to) * f_out + fo] = s;
                }
            }
        }
        // LayerNorm over the channels of every (time, freq) cell (weight only), then ReLU
        for to in 0..t_out {
            for fo in 0..f_out {
                let vals: Vec<f64> = (0..c_out).map(|c| out[(c * t_out + to) * f_out + fo]).collect();
                let mean = vals.iter().sum::<f64>() / c_out as f64;
                let var = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / c_out as f64;
                for c in 0..c_out {
                    let v = (vals[c] - mean) / (var + sw.eps as f64).sqrt() * nw[c] as f64;
                    out[(c * t_out + to) * f_out + fo] = v.max(0.0);
                }
            }
        }
        cur = out;
        (c_in, t_in, f_in) = (c_out, t_out, f_out);
    }
    // flatten as the reference does: [time][freq * channel] with the channel fastest
    let mut rows = vec![0f64; t_in * f_in * c_in];
    for ti in 0..t_in {
        for fi in 0..f_in {
            for c in 0..c_in {
                rows[ti * f_in * c_in + fi * c_in + c] = cur[(c * t_in + ti) * f_in + fi];
            }
        }
    }
    (rows, t_in)
}

#[test]
fn subsampling_equals_a_direct_f64_convolution() {
    let mut r = Rng(11);
    let (ch0, ch1, n_mel) = (4usize, 3usize, 16usize);
    let sw = SubWeights {
        w0: r.vec(ch0 * 9, 0.6),
        n0: r.vec(ch0, 0.3).iter().map(|v| 1.0 + v).collect(),
        w1: r.vec(ch1 * ch0 * 9, 0.4),
        n1: r.vec(ch1, 0.3).iter().map(|v| 1.0 + v).collect(),
        ch0,
        ch1,
        eps: 1e-6,
    };
    for t in [21usize, 8, 1, 2] {
        let mel = r.vec(t * n_mel, 3.0);
        let (ours, t2, f2) = subsample(&sw, &mel, t, n_mel);
        let (want, t2_ref) = ref_subsample(&sw, &mel, t, n_mel);
        assert_eq!((t2, f2), (t2_ref, 4), "t = {t}");
        assert_eq!(t2, tokens_of_frames(t));
        assert_eq!(ours.len(), want.len());
        let d = max_diff(&ours, &want);
        assert!(d < 1e-4, "t = {t}: largest difference {d}");
    }
}

// ------------------------------------------------------------------------------------------------ attention and convolution module

fn dotf(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The blocked attention of the reference, step by step: chunks of 12 queries, keys unfolded over 24 positions (padding 12 before and 11
/// after), the relative term shifted as in Transformer-XL (pad each row to 25, flatten, cut to 24 per row), the mask function of the
/// bidirectional sliding window (`0 <= dist < left - 1`, as `sliding_window_mask_function((left - 1, right))` of transformers), soft cap, softmax. `q` and `k` are already scaled; `rel[r]` is the projection of the sinusoid of position `12 - r`.
fn ref_blocked_attention(q: &[f64], k: &[f64], v: &[f64], rel: &[f64], t: usize, heads: usize, d: usize, cap: f64) -> Vec<f64> {
    let (c, left, right) = (12usize, 13usize, 0usize);
    let kk = c + (left - 1) + right; // 24
    let p = kk / 2 + 1; // 13
    let dim = heads * d;
    let mut out = vec![0f64; t * dim];
    for h in 0..heads {
        let hs = |m: &[f64], i: usize| m[i * dim + h * d..i * dim + (h + 1) * d].to_vec();
        for ub in 0..t.div_ceil(c) {
            let mut bd = vec![0f64; c * (kk + 1)];
            for i in 0..c {
                let ti = ub * c + i;
                if ti < t {
                    for r in 0..p {
                        bd[i * (kk + 1) + r] = dotf(&hs(q, ti), &hs(rel, r));
                    }
                }
            }
            for i in 0..c {
                let ti = ub * c + i;
                if ti >= t {
                    continue;
                }
                let mut logits = vec![f64::NEG_INFINITY; kk];
                for (j, lg) in logits.iter_mut().enumerate() {
                    let sp = (ub * c + j) as isize - (left as isize - 1);
                    if sp < 0 || sp >= t as isize {
                        continue;
                    }
                    let s = sp as usize;
                    let dist = ti as isize - s as isize;
                    if dist < 0 || dist >= (left as isize - 1) {
                        continue;
                    }
                    let x = dotf(&hs(q, ti), &hs(k, s)) + bd[i * kk + j]; // flat index of the shifted matrix
                    *lg = cap * (x / cap).tanh();
                }
                let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let ws: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
                let sum: f64 = ws.iter().sum();
                for (j, w) in ws.iter().enumerate() {
                    let sp = (ub * c + j) as isize - (left as isize - 1);
                    if *w > 0.0 && sp >= 0 && (sp as usize) < t {
                        for e in 0..d {
                            out[ti * dim + h * d + e] += w / sum * v[sp as usize * dim + h * d + e];
                        }
                    }
                }
            }
        }
    }
    out
}

#[test]
fn local_attention_equals_the_blocked_reference() {
    let (heads, d) = (2usize, 4usize);
    let dim = heads * d;
    for (t, seed) in [(1usize, 1u64), (5, 2), (12, 3), (13, 4), (25, 5), (30, 6), (37, 7)] {
        let mut r = Rng(seed * 101);
        // big values: the logits reach tens, so the soft cap (50) bends them and a missing cap shows
        let q = r.vec(t * dim, 3.0);
        let k = r.vec(t * dim, 3.0);
        let v = r.vec(t * dim, 1.0);
        let rel = r.vec(REL_ROWS * dim, 3.0);
        let mut ours = vec![0f32; t * dim];
        local_attention(&q, &k, &v, &rel, t, heads, d, WINDOW, SOFTCAP, &mut ours);
        let up = |x: &[f32]| x.iter().map(|&a| a as f64).collect::<Vec<f64>>();
        let want = ref_blocked_attention(&up(&q), &up(&k), &up(&v), &up(&rel), t, heads, d, SOFTCAP as f64);
        let dmax = max_diff(&ours, &want);
        assert!(dmax < 5e-5, "t = {t}: largest difference {dmax}");
    }
    // a query never sees a key further than 11 steps back: changing it changes nothing
    let t = 20;
    let mut r = Rng(77);
    let (q, mut k, mut v, rel) = (r.vec(t * dim, 1.0), r.vec(t * dim, 1.0), r.vec(t * dim, 1.0), r.vec(REL_ROWS * dim, 1.0));
    let mut a = vec![0f32; t * dim];
    local_attention(&q, &k, &v, &rel, t, heads, d, WINDOW, SOFTCAP, &mut a);
    k[..dim].iter_mut().for_each(|x| *x += 5.0);
    v[..dim].iter_mut().for_each(|x| *x -= 5.0);
    let mut b = vec![0f32; t * dim];
    local_attention(&q, &k, &v, &rel, t, heads, d, WINDOW, SOFTCAP, &mut b);
    assert!(a[11 * dim..12 * dim] != b[11 * dim..12 * dim], "position 11 sees key 0");
    assert!(a[12 * dim..] == b[12 * dim..], "position 12 and later do not");
}

/// The window written from the formulae alone (no blocked form), in f64: query `t` sees `s` with `t - s < 12`, the logit is
/// `50 tanh((q.k + q.rel(t - s)) / 50)`, where `rel(dist)` is row `12 - dist` of the table (llama.cpp `kq_mask`: `(gq - gk) < max_past`).
#[test]
fn a_query_sees_exactly_twelve_keys_with_the_row_of_their_distance() {
    assert_eq!((WINDOW, REL_ROWS), (12, 13));
    let (heads, d, t) = (2usize, 4usize, 40usize);
    let dim = heads * d;
    let mut r = Rng(2718);
    let (q, k, v, rel) = (r.vec(t * dim, 2.0), r.vec(t * dim, 2.0), r.vec(t * dim, 1.0), r.vec(REL_ROWS * dim, 2.0));
    let mut ours = vec![0f32; t * dim];
    local_attention(&q, &k, &v, &rel, t, heads, d, WINDOW, SOFTCAP, &mut ours);
    let mut want = vec![0f64; t * dim];
    for ti in 0..t {
        for h in 0..heads {
            let at = |m: &[f32], i: usize, e: usize| m[i * dim + h * d + e] as f64;
            let seen: Vec<usize> = (0..=ti).filter(|&s| ti - s < 12).collect();
            let logits: Vec<f64> = seen
                .iter()
                .map(|&s| {
                    let x: f64 = (0..d).map(|e| at(&q, ti, e) * (at(&k, s, e) + at(&rel, 12 - (ti - s), e))).sum();
                    50.0 * (x / 50.0).tanh()
                })
                .collect();
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = logits.iter().map(|l| (l - mx).exp()).sum();
            for (&s, l) in seen.iter().zip(&logits) {
                for e in 0..d {
                    want[ti * dim + h * d + e] += (l - mx).exp() / sum * at(&v, s, e);
                }
            }
        }
    }
    let dmax = max_diff(&ours, &want);
    assert!(dmax < 5e-5, "largest difference {dmax}");
}

#[test]
fn relative_positions_are_the_sinusoid_of_the_distance() {
    let dim = 16;
    let rel = rel_positions(dim);
    assert_eq!(rel.len(), REL_ROWS * dim);
    // the last row is the position 0: sin = 0, cos = 1
    assert!(rel[12 * dim..12 * dim + 8].iter().all(|&v| v == 0.0) && rel[12 * dim + 8..13 * dim].iter().all(|&v| v == 1.0));
    // row r holds position 12 - r; the timescale of component i is 10000^(-i / 7)
    for r in 0..13 {
        let pos = (12 - r) as f64;
        for i in 0..8 {
            let a = pos * 10000f64.powf(-(i as f64) / 7.0);
            assert!((rel[r * dim + i] as f64 - a.sin()).abs() < 1e-5, "sin r={r} i={i}");
            assert!((rel[r * dim + 8 + i] as f64 - a.cos()).abs() < 1e-5, "cos r={r} i={i}");
        }
    }
}

#[test]
fn glu_and_the_causal_depthwise_convolution_match_a_reference() {
    let (t, c, kernel) = (9usize, 3usize, 5usize);
    let mut r = Rng(31);
    let x = r.vec(t * 2 * c, 2.0);
    let dw = r.vec(c * kernel, 1.0);
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    // GLU, then the convolution as PyTorch does it: pad (kernel - 1) zeros on the left and cross-correlate with groups = channels
    let glu: Vec<Vec<f64>> = (0..t).map(|ti| (0..c).map(|ch| x[ti * 2 * c + ch] as f64 * sig(x[ti * 2 * c + c + ch] as f64)).collect()).collect();
    let mut want = vec![0f64; t * c];
    for ch in 0..c {
        let mut padded = vec![0f64; kernel - 1];
        padded.extend(glu.iter().map(|g| g[ch]));
        for ti in 0..t {
            want[ti * c + ch] = (0..kernel).map(|j| dw[ch * kernel + j] as f64 * padded[ti + j]).sum();
        }
    }
    let ours = glu_depthwise(&x, t, c, &dw, kernel);
    assert!(max_diff(&ours, &want) < 1e-5);
    // causal: the output at t does not depend on later inputs
    let mut x2 = x.clone();
    for v in x2[5 * 2 * c..].iter_mut() {
        *v += 3.0;
    }
    let other = glu_depthwise(&x2, t, c, &dw, kernel);
    assert!(ours[..5 * c] == other[..5 * c], "the first five outputs cannot see the later inputs");
}

// ------------------------------------------------------------------------------------------------ a whole synthetic encoder

#[derive(Clone)]
struct Dims {
    n_embd: usize,
    heads: usize,
    n_ff: usize,
    layers: usize,
    n_mel: usize,
    ch0: usize,
    ch1: usize,
    kernel: usize,
    out_dim: usize,
    proj: usize,
}

fn small() -> Dims {
    Dims { n_embd: 16, heads: 2, n_ff: 24, layers: 2, n_mel: 16, ch0: 4, ch1: 2, kernel: 3, out_dim: 12, proj: 10 }
}

#[derive(Default, Clone)]
struct Opt {
    skip: Option<&'static str>,
    projector: Option<&'static str>,
    partial_clip: bool,
    bad_conv_shape: bool,
    no_audio_flag: bool,
}

/// The tensors by name (values in file order, shapes in GGUF order), what the reference reads.
struct Synth {
    d: Dims,
    t: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Synth {
    fn get(&self, name: &str) -> &[f32] {
        &self.t.get(name).unwrap_or_else(|| panic!("no tensor {name}")).1
    }
    fn clip(&self, base: &str) -> Option<[f32; 4]> {
        let g = |s: &str| self.t.get(&format!("{base}.{s}")).map(|(_, v)| v[0]);
        Some([g("input_min")?, g("input_max")?, g("output_min")?, g("output_max")?])
    }
}

fn build(d: &Dims, seed: u64, opt: &Opt) -> (Gguf, Synth) {
    let mut r = Rng(seed);
    let mut b = GgufBuilder::with_capacity(0);
    let mut t: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
    b.set("general.architecture", Value::S("clip".into()));
    b.set("clip.has_audio_encoder", Value::B(!opt.no_audio_flag));
    b.set("clip.audio.projector_type", Value::S(opt.projector.unwrap_or("gemma4a").into()));
    for (k, v) in [
        ("clip.audio.embedding_length", d.n_embd),
        ("clip.audio.feed_forward_length", d.n_ff),
        ("clip.audio.block_count", d.layers),
        ("clip.audio.attention.head_count", d.heads),
        ("clip.audio.projection_dim", d.proj),
        ("clip.audio.num_mel_bins", d.n_mel),
    ] {
        b.set(k, Value::U(v as u64));
    }
    b.set("clip.audio.attention.layer_norm_epsilon", Value::F(1e-6));
    let mut add = |name: &str, dims: &[usize], vals: Vec<f32>| {
        assert_eq!(dims.iter().product::<usize>(), vals.len(), "{name}");
        if opt.skip == Some(name) {
            return;
        }
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).unwrap();
        t.insert(name.to_string(), (dims.to_vec(), vals));
    };
    let n = d.n_embd;
    let hd = n / d.heads;
    let f2 = ((d.n_mel - 1) / 2 + 1 - 1) / 2 + 1;
    let norm = |r: &mut Rng, len: usize| r.vec(len, 0.3).iter().map(|v| 1.0 + v).collect::<Vec<f32>>();
    add("a.conv1d.0.weight", &[3, 3, 1, d.ch0], r.vec(d.ch0 * 9, 0.6));
    add("a.conv1d.0.norm.weight", &[d.ch0], norm(&mut r, d.ch0));
    let ch0_in = if opt.bad_conv_shape { d.ch0 + 1 } else { d.ch0 };
    add("a.conv1d.1.weight", &[3, 3, ch0_in, d.ch1], r.vec(d.ch1 * ch0_in * 9, 0.4));
    add("a.conv1d.1.norm.weight", &[d.ch1], norm(&mut r, d.ch1));
    let mut mat = |name: &str, rows: usize, cols: usize, r: &mut Rng| add(&format!("{name}.weight"), &[cols, rows], r.vec(rows * cols, 1.5 / (cols as f32).sqrt()));
    mat("a.input_projection", n, d.ch1 * f2, &mut r);
    mat("a.pre_encode.out", d.out_dim, n, &mut r);
    mat("mm.a.input_projection", d.proj, d.out_dim, &mut r);
    add("a.pre_encode.out.bias", &[d.out_dim], r.vec(d.out_dim, 0.5));
    for il in 0..d.layers {
        let p = |s: &str| format!("a.blk.{il}.{s}");
        let mut clipped = |name: &str, rows: usize, cols: usize, r: &mut Rng, add: &mut dyn FnMut(&str, &[usize], Vec<f32>)| {
            add(&format!("{}.weight", p(name)), &[cols, rows], r.vec(rows * cols, 1.5 / (cols as f32).sqrt()));
            // narrow ranges: the clamps bind on a good share of the values
            for (s, v) in [("input_min", -1.4f32), ("input_max", 1.2), ("output_min", -1.1), ("output_max", 1.3)] {
                if opt.partial_clip && il == 0 && name == "attn_q" && s == "output_max" {
                    continue;
                }
                add(&format!("{}.{s}", p(name)), &[1], vec![v]);
            }
        };
        for (name, rows, cols) in [("ffn_up", d.n_ff, n), ("ffn_down", n, d.n_ff), ("ffn_up_1", d.n_ff, n), ("ffn_down_1", n, d.n_ff), ("attn_q", n, n), ("attn_k", n, n), ("attn_v", n, n), ("attn_out", n, n), ("conv_pw1", 2 * n, n), ("conv_pw2", n, n)] {
            clipped(name, rows, cols, &mut r, &mut add);
        }
        add(&p("attn_k_rel.weight"), &[n, n], r.vec(n * n, 1.5 / (n as f32).sqrt()));
        for name in ["ffn_norm", "ffn_post_norm", "ffn_norm_1", "ffn_post_norm_1", "attn_pre_norm", "attn_post_norm", "norm_conv", "conv_norm", "ln2"] {
            add(&p(&format!("{name}.weight")), &[n], norm(&mut r, n));
        }
        add(&p("per_dim_scale.weight"), &[hd], r.vec(hd, 0.8).iter().map(|v| 1.0 + v).collect());
        add(&p("conv_dw.weight"), &[d.kernel, n], r.vec(n * d.kernel, 0.8));
    }
    (b.finish(), Synth { d: d.clone(), t })
}

fn mm(x: &[f64], n: usize, w: &[f32], rows: usize, cols: usize, bias: Option<&[f32]>, clip: Option<[f32; 4]>) -> Vec<f64> {
    let mut out = vec![0f64; n * rows];
    for i in 0..n {
        let xin: Vec<f64> = x[i * cols..(i + 1) * cols].iter().map(|&v| if let Some(c) = clip { v.max(c[0] as f64).min(c[1] as f64) } else { v }).collect();
        for o in 0..rows {
            let mut s: f64 = (0..cols).map(|j| w[o * cols + j] as f64 * xin[j]).sum();
            if let Some(b) = bias {
                s += b[o] as f64;
            }
            if let Some(c) = clip {
                s = s.max(c[2] as f64).min(c[3] as f64);
            }
            out[i * rows + o] = s;
        }
    }
    out
}

fn rms(x: &[f64], d: usize, w: Option<&[f32]>) -> Vec<f64> {
    let mut out = vec![0f64; x.len()];
    for (xr, or) in x.chunks(d).zip(out.chunks_mut(d)) {
        let ms = xr.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + 1e-6).sqrt();
        for i in 0..d {
            or[i] = xr[i] * inv * w.map_or(1.0, |w| w[i] as f64);
        }
    }
    out
}

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

/// The whole encoder of the reference architecture in f64, reading the same tensors.
fn ref_encode(s: &Synth, mel: &[f32], t: usize) -> Vec<f64> {
    let d = &s.d;
    let (n, hd) = (d.n_embd, d.n_embd / d.heads);
    let sw = SubWeights { w0: s.get("a.conv1d.0.weight").to_vec(), n0: s.get("a.conv1d.0.norm.weight").to_vec(), w1: s.get("a.conv1d.1.weight").to_vec(), n1: s.get("a.conv1d.1.norm.weight").to_vec(), ch0: d.ch0, ch1: d.ch1, eps: 1e-6 };
    let (rows, t2) = ref_subsample(&sw, mel, t, d.n_mel);
    let f2 = ((d.n_mel - 1) / 2 + 1 - 1) / 2 + 1;
    let mut x = mm(&rows, t2, s.get("a.input_projection.weight"), n, d.ch1 * f2, None, None);
    // sinusoids of the positions 12 .. 0 (rows 0 .. 12), `[sin] ++ [cos]`
    let nt = n / 2;
    let mut pos = vec![0f32; 13 * n];
    for r in 0..13 {
        for i in 0..nt {
            let a = (12 - r) as f64 * (-(i as f64) * (10000f64).ln() / (nt as f64 - 1.0)).exp();
            pos[r * n + i] = a.sin() as f32;
            pos[r * n + nt + i] = a.cos() as f32;
        }
    }
    let posf: Vec<f64> = pos.iter().map(|&v| v as f64).collect();
    for il in 0..d.layers {
        let g = |name: &str| s.get(&format!("a.blk.{il}.{name}"));
        let lin = |x: &[f64], nrows: usize, name: &str, rows: usize, cols: usize| mm(x, nrows, g(&format!("{name}.weight")), rows, cols, None, s.clip(&format!("a.blk.{il}.{name}")));
        let ffn = |x: &mut Vec<f64>, sfx: &str| {
            let xn = rms(x, n, Some(g(&format!("ffn_norm{sfx}.weight"))));
            let up: Vec<f64> = lin(&xn, t2, &format!("ffn_up{sfx}"), d.n_ff, n).iter().map(|&v| silu(v)).collect();
            let dn = lin(&up, t2, &format!("ffn_down{sfx}"), n, d.n_ff);
            let post = rms(&dn, n, Some(g(&format!("ffn_post_norm{sfx}.weight"))));
            x.iter_mut().zip(&post).for_each(|(a, b)| *a += 0.5 * b);
        };
        ffn(&mut x, "");
        // attention
        let xn = rms(&x, n, Some(g("attn_pre_norm.weight")));
        let mut q = lin(&xn, t2, "attn_q", n, n);
        let mut k = lin(&xn, t2, "attn_k", n, n);
        let v = lin(&xn, t2, "attn_v", n, n);
        let ln2 = std::f64::consts::LN_2;
        let (qs, ks) = (1.0 / (hd as f64).sqrt() / ln2, (1.0 + std::f64::consts::E).ln() / ln2);
        let pds = g("per_dim_scale.weight");
        for row in 0..t2 {
            for i in 0..n {
                q[row * n + i] *= qs * pds[i % hd] as f64;
                k[row * n + i] *= ks;
            }
        }
        let rel = mm(&posf, 13, g("attn_k_rel.weight"), n, n, None, None);
        let att = ref_blocked_attention(&q, &k, &v, &rel, t2, d.heads, hd, 50.0);
        let o = lin(&att, t2, "attn_out", n, n);
        let post = rms(&o, n, Some(g("attn_post_norm.weight")));
        x.iter_mut().zip(&post).for_each(|(a, b)| *a += b);
        // convolution module
        let xn = rms(&x, n, Some(g("conv_norm.weight")));
        let h = lin(&xn, t2, "conv_pw1", 2 * n, n);
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let dw = g("conv_dw.weight");
        let mut y = vec![0f64; t2 * n];
        for ch in 0..n {
            let mut padded = vec![0f64; d.kernel - 1];
            padded.extend((0..t2).map(|ti| h[ti * 2 * n + ch] * sig(h[ti * 2 * n + n + ch])));
            for ti in 0..t2 {
                y[ti * n + ch] = (0..d.kernel).map(|j| dw[ch * d.kernel + j] as f64 * padded[ti + j]).sum();
            }
        }
        let y: Vec<f64> = rms(&y, n, Some(g("norm_conv.weight"))).iter().map(|&v| silu(v)).collect();
        let z = lin(&y, t2, "conv_pw2", n, n);
        x.iter_mut().zip(&z).for_each(|(a, b)| *a += b);
        ffn(&mut x, "_1");
        x = rms(&x, n, Some(g("ln2.weight")));
    }
    let y = mm(&x, t2, s.get("a.pre_encode.out.weight"), d.out_dim, n, Some(s.get("a.pre_encode.out.bias")), None);
    let y = rms(&y, d.out_dim, None);
    mm(&y, t2, s.get("mm.a.input_projection.weight"), d.proj, d.out_dim, None, None)
}

#[test]
fn the_loader_reads_the_synthetic_file_and_the_encoder_equals_the_f64_reference() {
    let d = small();
    let (g, s) = build(&d, 4242, &Opt::default());
    let m = G4Mmproj::from_gguf(g).unwrap();
    assert_eq!((m.hp.n_embd, m.hp.head_dim, m.hp.kernel, m.hp.out_dim, m.hp.proj_dim, m.hp.ch0, m.hp.ch1), (16, 8, 3, 12, 10, 4, 2));
    let mut r = Rng(99);
    for t in [29usize, 13, 3] {
        let mel = r.vec(t * d.n_mel, 3.0);
        let ours = encode_chunk(&m, &mel, t, None).unwrap();
        let want = ref_encode(&s, &mel, t);
        assert_eq!(ours.len(), tokens_of_frames(t) * d.proj);
        let peak = want.iter().fold(0f64, |a, v| a.max(v.abs()));
        let dmax = max_diff(&ours, &want);
        assert!(peak > 0.1, "the reference output is degenerate ({peak})");
        assert!(dmax < 1e-3 * peak.max(1.0), "t = {t}: largest difference {dmax} against a peak of {peak}");
    }
}

#[test]
fn the_encoder_gives_one_row_per_counted_token_for_real_lengths() {
    let d = small();
    let (g, _) = build(&d, 5, &Opt::default());
    let m = G4Mmproj::from_gguf(g).unwrap();
    for n in [161usize, 1000, 3200, 16_000] {
        let x = tones(n, 3);
        let out = encode(&m, &x, None).unwrap();
        assert_eq!(out.len(), n_tokens(n) * d.proj, "{n} samples");
        let (_, t) = log_mel(&x, d.n_mel).unwrap();
        assert_eq!(tokens_of_frames(t) * d.proj, out.len());
    }
    assert!(encode(&m, &tones(100, 3), None).is_err(), "too short");
    assert!(encode(&m, &tones(3200, 3), Some(&|| true)).is_err(), "cancelled");
}

/// The window of the whole encoder is exactly 12 keys (`BURITI_PLANT_A20_G4AUD=9` makes it 11, `BURITI_PLANT_A27_G4A=1` 13). The files of the other tests are too short for the
/// window to bind (at most 8 tokens). One layer: mel frame 0 reaches only token 0 after the subsampling, the attention carries it 11 tokens on and
/// the depthwise convolution (3 taps) two more: token 13 must change and token 14 must not, bit for bit.
#[test]
fn a_change_of_the_first_frame_reaches_exactly_fourteen_tokens() {
    let d = Dims { layers: 1, ..small() };
    let (g, _) = build(&d, 4242, &Opt::default());
    let m = G4Mmproj::from_gguf(g).unwrap();
    let t = 80usize; // 20 tokens
    let mut r = Rng(99);
    let mel = r.vec(t * d.n_mel, 3.0);
    let mut other = mel.clone();
    other[..d.n_mel].iter_mut().for_each(|v| *v = 3.0 - *v);
    let (a, b) = (encode_chunk(&m, &mel, t, None).unwrap(), encode_chunk(&m, &other, t, None).unwrap());
    assert_eq!((a.len(), b.len()), (20 * d.proj, 20 * d.proj));
    let differs = |k: usize| a[k * d.proj..(k + 1) * d.proj] != b[k * d.proj..(k + 1) * d.proj];
    assert!(differs(0) && differs(11), "the change must travel through the window");
    assert!(differs(13), "11 tokens of attention and 2 of convolution");
    for k in 14..20 {
        assert!(!differs(k), "token {k} cannot see the first frame");
    }
}

#[test]
fn the_long_clip_equals_the_f64_reference_where_the_window_binds() {
    let d = small();
    let (g, s) = build(&d, 4242, &Opt::default());
    let m = G4Mmproj::from_gguf(g).unwrap();
    let mut r = Rng(123);
    let t = 101usize; // 26 tokens: twice the window
    let mel = r.vec(t * d.n_mel, 3.0);
    let ours = encode_chunk(&m, &mel, t, None).unwrap();
    let want = ref_encode(&s, &mel, t);
    let peak = want.iter().fold(0f64, |a, v| a.max(v.abs()));
    let dmax = max_diff(&ours, &want);
    assert!(dmax < 1e-3 * peak.max(1.0), "largest difference {dmax} against a peak of {peak}");
}

#[test]
fn clipping_changes_the_result_when_the_ranges_are_narrow() {
    // teeth for the reference test itself: the clamps of the synthetic file bind, so an encoder that ignored them could not pass it
    let d = small();
    let (g, s) = build(&d, 4242, &Opt::default());
    let mut r = Rng(99);
    let mel = r.vec(29 * d.n_mel, 3.0);
    let with = ref_encode(&s, &mel, 29);
    let mut s2 = Synth { d: d.clone(), t: s.t.clone() };
    s2.t.retain(|k, _| !k.ends_with("input_min") && !k.ends_with("input_max") && !k.ends_with("output_min") && !k.ends_with("output_max"));
    let without = ref_encode(&s2, &mel, 29);
    let diff = with.iter().zip(&without).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
    assert!(diff > 1e-2, "the clamps of the synthetic file do not bind ({diff})");
    drop(g);
}

#[test]
fn malformed_files_are_errors_never_panics() {
    let d = small();
    let bad: Vec<(&str, Opt)> = vec![
        ("missing weight", Opt { skip: Some("a.blk.1.attn_v.weight"), ..Default::default() }),
        ("missing conv norm", Opt { skip: Some("a.conv1d.1.norm.weight"), ..Default::default() }),
        ("missing out projection", Opt { skip: Some("mm.a.input_projection.weight"), ..Default::default() }),
        ("missing per-dim scale", Opt { skip: Some("a.blk.0.per_dim_scale.weight"), ..Default::default() }),
        ("other projector", Opt { projector: Some("voxtral"), ..Default::default() }),
        ("no audio flag", Opt { no_audio_flag: true, ..Default::default() }),
        ("half of the clamp scalars", Opt { partial_clip: true, ..Default::default() }),
        ("conv shape", Opt { bad_conv_shape: true, ..Default::default() }),
    ];
    for (what, opt) in bad {
        let (g, _) = build(&d, 8, &opt);
        assert!(G4Mmproj::from_gguf(g).is_err(), "{what} must be refused");
    }
    assert!(G4Mmproj::from_gguf(build(&d, 8, &Opt::default()).0).is_ok());
}

// ------------------------------------------------------------------------------------------------ prompt text and capacities

#[test]
fn the_transcription_prompt_is_the_one_of_the_model_card() {
    let p = asr_prompt(Some("pt"));
    assert!(p.starts_with("Transcribe the following speech segment in Portuguese into Portuguese text.\n"));
    assert!(p.contains("Only output the transcription, with no newlines.") && p.contains("write 1.7 and not one point seven"));
    assert!(asr_prompt(None).starts_with("Transcribe the following speech segment.\n"));
    assert_eq!(language_name("xx"), "xx");
}

// ------------------------------------------------------------------------------------------------ reference embeddings (A27-G4B)

// llama.cpp b12606 writes the final vectors of its tower (after the multimodal projector) when `MTMD_DEBUG_EMBEDDINGS` holds a path
// (`mtmd-subcontext.cpp`): `[i32 n_tokens][i32 n_embd][f32 x n_tokens*n_embd]`, little-endian, the last encode wins. These helpers compare
// that file with our vectors. `BURITI_PLANT_A27_G4B`: 1 header fields swapped, 2 cosine without the reference norm, 3 first bad row off by one.

fn plant_cmp() -> u32 {
    std::env::var("BURITI_PLANT_A27_G4B").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

struct RefDump {
    n_tokens: usize,
    n_embd: usize,
    data: Vec<f32>,
}

fn parse_dump(b: &[u8]) -> Result<RefDump, String> {
    if b.len() < 8 {
        return Err("dump too short".into());
    }
    let word = |i: usize| i32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (mut n_tokens, mut n_embd) = (word(0), word(4));
    if plant_cmp() == 1 {
        std::mem::swap(&mut n_tokens, &mut n_embd);
    }
    if n_tokens <= 0 || n_embd <= 0 {
        return Err("bad dump header".into());
    }
    let (n_tokens, n_embd) = (n_tokens as usize, n_embd as usize);
    if n_tokens.checked_mul(n_embd).and_then(|n| n.checked_mul(4)) != Some(b.len() - 8) {
        return Err(format!("dump size does not match its header ({n_tokens} x {n_embd})"));
    }
    let data = b[8..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(RefDump { n_tokens, n_embd, data })
}

/// The same figures llama.cpp logs: mean, standard deviation, min, max, sum.
fn stats(x: &[f32]) -> (f64, f64, f32, f32, f64) {
    let n = x.len() as f64;
    let sum: f64 = x.iter().map(|&v| v as f64).sum();
    let sq: f64 = x.iter().map(|&v| v as f64 * v as f64).sum();
    let mean = sum / n;
    let min = x.iter().copied().fold(f32::INFINITY, f32::min);
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (mean, (sq / n - mean * mean).max(0.0).sqrt(), min, max, sum)
}

/// Per row: (cosine, L2 of the difference over L2 of the reference).
fn compare_rows(ours: &[f32], reference: &[f32], d: usize) -> Vec<(f64, f64)> {
    ours.chunks_exact(d)
        .zip(reference.chunks_exact(d))
        .map(|(a, b)| {
            let (mut ab, mut aa, mut bb, mut dd) = (0f64, 0f64, 0f64, 0f64);
            for (&x, &y) in a.iter().zip(b) {
                let (x, y) = (x as f64, y as f64);
                ab += x * y;
                aa += x * x;
                bb += y * y;
                dd += (x - y) * (x - y);
            }
            let nb = if plant_cmp() == 2 { 1.0 } else { bb.sqrt() };
            (ab / (aa.sqrt() * nb).max(1e-30), (dd / bb.max(1e-30)).sqrt())
        })
        .collect()
}

fn first_bad_row(rows: &[(f64, f64)], min_cos: f64) -> Option<usize> {
    rows.iter().position(|r| r.0 < min_cos).map(|i| if plant_cmp() == 3 { i + 1 } else { i })
}

fn print_stats(tag: &str, x: &[f32], d: usize) {
    let (mean, std, min, max, sum) = stats(x);
    println!("{tag} Stats: mean={mean:.6}, std={std:.6}, min={min:.6}, max={max:.6}, sum={sum:.6}");
    let fmt = |v: &[f32]| v.iter().map(|f| format!("{f:.6}")).collect::<Vec<_>>().join(" ");
    println!("{tag} Token 0 (first 16 values): {}", fmt(&x[..16.min(d)]));
    println!("{tag} Token 0 (last 16 values):  {}", fmt(&x[d.saturating_sub(16)..d]));
}

/// Prints our statistics and, with `BURITI_TEST_AUDIO_REF=<dump of llama.cpp>`, compares row by row. Returns the reference vectors when
/// `BURITI_TEST_AUDIO_SWAP=1` asks to feed them to the text model (splits "the tower differs" from "the text side differs").
fn against_reference(emb: &[f32], d: usize) -> Option<Vec<f32>> {
    println!("MEL_CLAMP {}", std::env::var("BURITI_G4_MEL_CLAMP").unwrap_or_else(|_| "off".into()));
    print_stats("OWN", emb, d);
    let path = std::env::var("BURITI_TEST_AUDIO_REF").ok()?;
    let r = parse_dump(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(r.n_embd, d, "the dump has another width");
    assert_eq!(r.n_tokens * d, emb.len(), "the dump has {} rows (750 would be the warm-up of llama-server)", r.n_tokens);
    print_stats("REF", &r.data, d);
    let rows = compare_rows(emb, &r.data, d);
    let n = rows.len();
    for i in [0, 1, 2, 3, 11, 12, 13, 24, 48, n / 2, n - 2, n - 1] {
        if let Some(&(c, l)) = rows.get(i) {
            println!("CMP row {i}: cos {c:.6} rel_l2 {l:.6}");
        }
    }
    let mean_cos = rows.iter().map(|r| r.0).sum::<f64>() / n as f64;
    let mean_l2 = rows.iter().map(|r| r.1).sum::<f64>() / n as f64;
    let worst = (0..n).min_by(|&a, &b| rows[a].0.total_cmp(&rows[b].0)).unwrap();
    println!("CMP rows {n} mean_cos {mean_cos:.6} mean_rel_l2 {mean_l2:.6} worst row {worst} cos {:.6}", rows[worst].0);
    println!("CMP first row with cos < 0.999: {:?}; < 0.99: {:?}", first_bad_row(&rows, 0.999), first_bad_row(&rows, 0.99));
    std::env::var("BURITI_TEST_AUDIO_SWAP").is_ok_and(|v| v == "1").then_some(r.data)
}

#[test]
fn reference_dump_comparison() {
    let mut file = Vec::new();
    file.extend(2i32.to_le_bytes());
    file.extend(3i32.to_le_bytes());
    for v in [3.0f32, 0.0, 4.0, 1.0, 0.0, 0.0] {
        file.extend(v.to_le_bytes());
    }
    let r = parse_dump(&file).unwrap();
    assert_eq!((r.n_tokens, r.n_embd, r.data.len()), (2, 3, 6));
    assert!(parse_dump(&file[..file.len() - 4]).is_err());
    assert!(parse_dump(&file[..6]).is_err());
    // row 0 identical, row 1 orthogonal to the reference
    let rows = compare_rows(&[3.0, 0.0, 4.0, 0.0, 2.0, 0.0], &r.data, 3);
    assert!((rows[0].0 - 1.0).abs() < 1e-9 && rows[0].1 < 1e-9, "{rows:?}");
    assert!(rows[1].0.abs() < 1e-9 && (rows[1].1 - 5f64.sqrt()).abs() < 1e-9, "{rows:?}");
    assert_eq!(first_bad_row(&rows, 0.999), Some(1));
    assert_eq!(first_bad_row(&rows[..1], 0.999), None);
    let (mean, std, min, max, sum) = stats(&[1.0, 3.0]);
    assert_eq!((mean, std, min, max, sum), (2.0, 1.0, 1.0, 3.0, 4.0));
}

// ------------------------------------------------------------------------------------------------ real files (ignored)

fn read_wav16(path: &str) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap();
    assert!(raw.len() > 44 && &raw[..4] == b"RIFF" && &raw[8..12] == b"WAVE", "not a WAV file");
    // find the data chunk; the format must be 16 kHz mono 16-bit PCM
    let mut p = 12;
    let (mut fmt_ok, mut data) = (false, None);
    while p + 8 <= raw.len() {
        let id = &raw[p..p + 4];
        let len = u32::from_le_bytes(raw[p + 4..p + 8].try_into().unwrap()) as usize;
        if id == b"fmt " {
            let ch = u16::from_le_bytes([raw[p + 10], raw[p + 11]]);
            let rate = u32::from_le_bytes(raw[p + 12..p + 16].try_into().unwrap());
            let bits = u16::from_le_bytes([raw[p + 22], raw[p + 23]]);
            fmt_ok = ch == 1 && rate == 16_000 && bits == 16;
        } else if id == b"data" {
            data = Some(&raw[p + 8..(p + 8 + len).min(raw.len())]);
            break;
        }
        p += 8 + len + (len & 1);
    }
    assert!(fmt_ok, "the WAV must be 16 kHz mono 16-bit");
    data.expect("no data chunk").chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect()
}

/// The real tower: header, shapes and a run on a WAV.
/// `BURITI_TEST_G4_MMPROJ=...\mmproj-gemma-4-E2B-it-Q8_0.gguf BURITI_TEST_WAV=...\clip.wav cargo test real_gemma4_audio_tower -- --ignored --nocapture`
#[test]
#[ignore]
fn real_gemma4_audio_tower() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let m = G4Mmproj::open(std::path::Path::new(&var("BURITI_TEST_G4_MMPROJ"))).unwrap();
    println!("{m:?}");
    assert_eq!((m.hp.n_embd, m.hp.n_ff, m.hp.n_head, m.hp.n_mel, m.hp.ch0, m.hp.ch1, m.hp.kernel), (1024, 4096, 8, 128, 128, 32, 5));
    // fewer layers only for the stage comparison with a patched mmproj
    assert!(m.hp.n_layer == 12 || std::env::var_os("BURITI_TEST_AUDIO_REF").is_some(), "layers: {}", m.hp.n_layer);
    let x = read_wav16(&var("BURITI_TEST_WAV"));
    let t0 = std::time::Instant::now();
    let emb = encode(&m, &x, None).unwrap();
    let tokens = emb.len() / m.hp.proj_dim;
    let rms_v = (emb.iter().map(|v| (v * v) as f64).sum::<f64>() / emb.len() as f64).sqrt();
    println!("SAMPLES {} TOKENS {tokens} (expected {}) VALUES {} RMS {rms_v:.4} TIME {:.1} s", x.len(), n_tokens(x.len()), emb.len(), t0.elapsed().as_secs_f32());
    assert_eq!(tokens, n_tokens(x.len()));
    assert!(rms_v.is_finite() && rms_v > 0.0);
    against_reference(&emb, m.hp.proj_dim);
}

/// End to end with the real files: the prompt, the tower, the engine's prefill with the vectors, a greedy reply. Our side of the comparison
/// with llama.cpp. `BURITI_TEST_LM` (the Gemma 4 GGUF), `BURITI_TEST_G4_MMPROJ`, `BURITI_TEST_WAV`, optional `BURITI_TEST_Q` (a question; default the
/// card's transcription prompt), `BURITI_TEST_MAX` (new tokens, default 120).
/// `cargo test real_gemma4_audio_end_to_end -- --ignored --nocapture`
#[test]
#[ignore]
fn real_gemma4_audio_end_to_end() {
    use super::prompt::AudioClip;
    use crate::{engine::ChatMsg, native::model::Model};
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let samples = read_wav16(&var("BURITI_TEST_WAV"));
    let mm = G4Mmproj::open(std::path::Path::new(&var("BURITI_TEST_G4_MMPROJ"))).unwrap();
    let lm = Model::load(std::path::Path::new(&var("BURITI_TEST_LM"))).unwrap();
    assert_eq!(mm.hp.proj_dim, lm.cfg.n_embd);
    let question = std::env::var("BURITI_TEST_Q").unwrap_or_else(|_| asr_prompt(Some("en")));
    let msgs = [ChatMsg { role: "user".into(), content: question }];
    let (ids, ap) = build_chat_prompt(&lm.tok, &msgs, &[AudioClip { msg: 0, samples: samples.clone().into() }]).unwrap();
    println!("SAMPLES {} NTOK {} NAUDIO {}", samples.len(), ids.len(), ap.slots.len());
    println!("MARKS {:?}", lm.tok.gemma4_audio_marks());
    let t0 = std::time::Instant::now();
    let emb = ap.embeddings(&mm, None).unwrap();
    println!("TIME encoder {:.1} s", t0.elapsed().as_secs_f32());
    let emb = match against_reference(&emb, mm.hp.proj_dim) {
        Some(r) => {
            println!("SWAP the reference vectors go to the text model");
            r
        }
        None => emb,
    };
    let max_new: usize = std::env::var("BURITI_TEST_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    let d = mm.hp.proj_dim;
    let mut s = lm.new_session((ids.len() + max_new + 8).max(512));
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        let ev: Vec<(usize, &[f32])> = ap.slots.iter().enumerate().filter(|(_, &p)| p >= i && p < end).map(|(k, &p)| (p - i, &emb[k * d..(k + 1) * d])).collect();
        lm.forward_batch_embd(&mut s, &ids[i..end], &ev, i, end == ids.len());
        i = end;
    }
    // the prompt ids and the first token's distribution, for the comparison with llama-server
    println!("IDS {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    let max = s.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let logsum = max as f64 + s.logits.iter().map(|&v| ((v - max) as f64).exp()).sum::<f64>().ln();
    let mut order: Vec<usize> = (0..s.logits.len()).collect();
    order.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
    for &id in &order[..20] {
        println!("TOP {id} {}", s.logits[id] as f64 - logsum);
    }
    let (mut bytes, mut pos, mut generated) = (Vec::new(), ids.len(), Vec::new());
    for _ in 0..max_new {
        let best = (0..s.logits.len()).max_by(|&a, &b| s.logits[a].total_cmp(&s.logits[b])).unwrap() as u32;
        if lm.tok.eos.contains(&best) {
            break;
        }
        generated.push(best);
        bytes.extend(lm.tok.token_bytes(best));
        lm.forward(&mut s, best, pos, true);
        pos += 1;
    }
    println!("GEN {}", generated.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    println!("REPLY {}", String::from_utf8_lossy(&bytes));
    if let Ok(words) = std::env::var("BURITI_TEST_EXPECT") {
        let low = String::from_utf8_lossy(&bytes).to_lowercase();
        for w in words.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            assert!(low.contains(&w.to_lowercase()), "the reply does not contain '{w}'");
        }
    }
}
