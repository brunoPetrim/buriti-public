//! Tests of the audio path (D100): the mel spectrogram and the encoder against naive references written independently
//! in f64 on synthetic weights, planted defects that must fail, malformed files, prompt layout, and `#[ignore]` tests
//! with the real Voxtral files.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

use super::{
    encoder::{self, Bug, EncodeOpts, Pooling},
    mel::{self, MelBug, CHUNK_FRAMES},
    mmproj::AudioMmproj,
    prompt::{self, AudioClip},
};
use crate::{
    engine::ChatMsg,
    native::{f16::f32_to_f16, gguf::Gguf, model::Model, quant::f16_to_f32, tokenizer::Tokenizer},
};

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

// ------------------------------------------------------------------------------------------------ mel

fn signal(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            let tone = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin() + 0.2 * (2.0 * std::f64::consts::PI * (200.0 + 900.0 * t) * t).sin();
            amp * (tone as f32 + 0.1 * r.next())
        })
        .collect()
}

/// librosa-style Slaney filters (ramps and `min(lower, upper)`), written independently of `mel_filters`.
fn ref_filters(n_mel: usize) -> Vec<Vec<f64>> {
    let f_sp = 200.0 / 3.0;
    let brk_mel = 1000.0 / f_sp;
    let step = (6.4f64).ln() / 27.0;
    let hz2mel = |f: f64| if f >= 1000.0 { brk_mel + (f / 1000.0).ln() / step } else { f / f_sp };
    let mel2hz = |m: f64| if m >= brk_mel { 1000.0 * (step * (m - brk_mel)).exp() } else { f_sp * m };
    let top = hz2mel(8000.0);
    let f: Vec<f64> = (0..n_mel + 2).map(|i| mel2hz(top * i as f64 / (n_mel + 1) as f64)).collect();
    (0..n_mel)
        .map(|m| {
            (0..201)
                .map(|k| {
                    let hz = k as f64 * 40.0;
                    let lower = (hz - f[m]) / (f[m + 1] - f[m]);
                    let upper = (f[m + 2] - hz) / (f[m + 2] - f[m + 1]);
                    lower.min(upper).max(0.0) * 2.0 / (f[m + 2] - f[m])
                })
                .collect()
        })
        .collect()
}

/// Every frame of the clip, computed naively in f64, then scaled; returned frame by frame (`[frame][band]`).
fn ref_mel(x: &[f32], n_mel: usize) -> Vec<Vec<f64>> {
    let mut y = x.to_vec();
    if y.len() < 201 {
        y.resize(201, 0.0);
    }
    let at = |i: usize| -> f64 {
        if i < 200 {
            y[200 - i] as f64
        } else {
            y.get(i - 200).map_or(0.0, |&v| v as f64)
        }
    };
    let total = y.len() + 30 * 16000 + 400;
    let n_len = (total - 400) / 160 + 1;
    let filters = ref_filters(n_mel);
    let angle: Vec<(f64, f64)> = (0..400).map(|q| (2.0 * std::f64::consts::PI * q as f64 / 400.0).sin_cos()).collect();
    use rayon::prelude::*;
    let mut mel: Vec<Vec<f64>> = (0..n_len)
        .into_par_iter()
        .map(|t| {
            let frame: Vec<f64> = (0..400).map(|j| at(t * 160 + j) * (0.5 - 0.5 * angle[j].1)).collect();
            let silent = frame.iter().all(|&v| v == 0.0);
            let power: Vec<f64> = (0..201)
                .map(|k| {
                    if silent {
                        return 0.0;
                    }
                    let (mut re, mut im) = (0.0, 0.0);
                    for (j, v) in frame.iter().enumerate() {
                        let (s, c) = angle[j * k % 400];
                        re += v * c;
                        im -= v * s;
                    }
                    re * re + im * im
                })
                .collect();
            filters.iter().map(|f| f.iter().zip(&power).map(|(a, b)| a * b).sum::<f64>().max(1e-10).log10()).collect()
        })
        .collect();
    let max = mel.iter().flatten().fold(f64::MIN, |a, &b| a.max(b));
    mel.iter_mut().flatten().for_each(|v| *v = (v.max(max - 8.0) + 4.0) / 4.0);
    mel
}

fn mel_diff(x: &[f32], reference: &[Vec<f64>], bug: MelBug) -> f64 {
    let m = mel::log_mel(x, 128, bug).unwrap();
    assert_eq!(m.chunks.len(), mel::n_chunks(x.len()));
    let mut worst = 0f64;
    for (c, chunk) in m.chunks.iter().enumerate() {
        assert_eq!(chunk.len(), 128 * CHUNK_FRAMES);
        for t in 0..CHUNK_FRAMES {
            for band in 0..128 {
                let r = reference[c * CHUNK_FRAMES + t][band];
                worst = worst.max((chunk[band * CHUNK_FRAMES + t] as f64 - r).abs());
            }
        }
    }
    worst
}

#[test]
fn mel_matches_independent_reference() {
    // the filters first
    let (ours, theirs) = (mel::mel_filters(128, MelBug::None), ref_filters(128));
    for m in 0..128 {
        for k in 0..201 {
            assert!((ours[m * 201 + k] as f64 - theirs[m][k]).abs() < 1e-7, "filter {m} bin {k}");
        }
    }
    for (n, seed) in [(24_123usize, 1u64), (100, 2), (1, 3), (480_000, 4)] {
        let x = signal(n, seed, 0.6);
        let r = ref_mel(&x, 128);
        let d = mel_diff(&x, &r, MelBug::None);
        println!("n = {n}: max difference {d:.2e}");
        assert!(d < 2e-4, "n = {n}: {d}");
    }
    // pure silence: the floor value
    let m = mel::log_mel(&[0.0; 16000], 128, MelBug::None).unwrap();
    assert!(m.chunks[0].iter().all(|&v| (v + 1.5).abs() < 1e-6));
}

#[test]
fn mel_planted_defects_fail() {
    // starts abruptly (so the mirrored samples matter); the first frames are loud
    let x = signal(16_000, 7, 0.6);
    let r = ref_mel(&x, 128);
    for bug in [MelBug::HtkScale, MelBug::NoAreaNorm, MelBug::SymmetricWindow, MelBug::NoReflectPad] {
        let d = mel_diff(&x, &r, bug);
        println!("{bug:?}: {d:.3}");
        assert!(d > 5e-3, "{bug:?} not detected: {d}");
    }
    // two chunks with very different loudness: the floor is global
    let mut x = signal(480_000, 8, 0.9);
    x.extend(signal(8_000, 9, 0.002));
    let r = ref_mel(&x, 128);
    let good = mel_diff(&x, &r, MelBug::None);
    let bad = mel_diff(&x, &r, MelBug::PerChunkMax);
    println!("two chunks: {good:.2e}, per-chunk maximum {bad:.3}");
    assert!(good < 2e-4, "{good}");
    assert!(bad > 5e-2, "{bad}");
}

#[test]
fn mel_refuses_bad_input() {
    assert!(mel::log_mel(&[], 128, MelBug::None).is_err());
    assert!(mel::log_mel(&[0.0, f32::NAN], 128, MelBug::None).is_err());
    assert!(mel::log_mel(&[f32::INFINITY; 500], 128, MelBug::None).is_err());
    assert!(mel::log_mel(&[1e30; 500], 128, MelBug::None).is_err());
    assert!(mel::log_mel(&[0.0; 500], 0, MelBug::None).is_err());
    assert!(mel::log_mel(&[0.0; 500], 100_000, MelBug::None).is_err());
}

#[test]
fn chunk_and_token_counts() {
    for (n, c) in [(0, 0), (1, 1), (16_000, 1), (479_999, 1), (480_000, 1), (480_001, 2), (960_000, 2), (960_001, 3)] {
        assert_eq!(mel::n_chunks(n), c, "{n} samples");
    }
    // llama.cpp's n_output_tokens for 3000 frames: ALIGN(3000, 4) / 4 / 2 / 2
    assert_eq!(3000usize.div_ceil(4) * 4 / 4 / 2 / 2, 187);
    // ... and what its graph yields with the real sizes (750 pooled frames × 1280, stride 5120): GGML_PAD, not ceil
    assert_eq!(encoder::stacked_rows(750 * 1280, 5120, Pooling::LlamaCpp), 187);
    assert_eq!(750usize.div_ceil(4), 188);
    assert_eq!(encoder::stacked_rows(1500 * 1280, 5120, Pooling::HuggingFace), 375);
}

/// Compares the filters with Whisper's published ones (openai/whisper `mel_filters.npz`, entry `mel_128.npy`,
/// computed by librosa): `BURITI_TEST_MEL_NPY=mel_128.npy cargo test mel_filters_against_npy -- --ignored --nocapture`
#[test]
#[ignore]
fn mel_filters_against_npy() {
    let raw = std::fs::read(std::env::var("BURITI_TEST_MEL_NPY").expect("set BURITI_TEST_MEL_NPY")).unwrap();
    assert_eq!(&raw[..6], b"\x93NUMPY");
    let head = 10 + u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let h = String::from_utf8_lossy(&raw[10..head]);
    assert!(h.contains("'<f4'") && h.contains("(128, 201)") && h.contains("False"), "{h}");
    let theirs: Vec<f32> = raw[head..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    let ours = mel::mel_filters(128, MelBug::None);
    assert_eq!(theirs.len(), ours.len());
    let max = theirs.iter().zip(&ours).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
    let peak = theirs.iter().fold(0f32, |a, &x| a.max(x));
    println!("largest filter difference {max:.3e} (largest weight {peak:.3e})");
    assert!(max < 1e-6, "{max}");
}

// ------------------------------------------------------------------------------------------------ synthetic mmproj

#[derive(Clone, Copy, PartialEq)]
enum Wt {
    F32,
    F16,
    Q8,
}

#[derive(Clone)]
enum Kv {
    U32(u32),
    F32(f32),
    B(bool),
    S(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
}

#[derive(Clone)]
struct Tensor {
    name: String,
    dims: Vec<usize>,
    ty: u32,
    data: Vec<u8>,
    /// the values as the engine will read them (after the storage format's rounding)
    values: Vec<f32>,
}

fn tensor(name: &str, dims: &[usize], v: Vec<f32>, w: Wt) -> Tensor {
    assert_eq!(dims.iter().product::<usize>(), v.len(), "{name}");
    let (ty, data, values) = match w {
        Wt::F32 => (0, v.iter().flat_map(|x| x.to_le_bytes()).collect(), v),
        Wt::F16 => (1, v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect(), v.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect()),
        Wt::Q8 => {
            let (mut data, mut values) = (Vec::new(), Vec::new());
            for blk in v.chunks(32) {
                let d = blk.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0;
                let stored = f16_to_f32(f32_to_f16(d));
                data.extend(f32_to_f16(d).to_le_bytes());
                for x in blk {
                    let q = if d == 0.0 { 0.0 } else { (x / d).round() };
                    data.push(q as i8 as u8);
                    values.push(q * stored);
                }
            }
            (8, data, values)
        }
    };
    Tensor { name: name.into(), dims: dims.to_vec(), ty, data, values }
}

fn put_str(o: &mut Vec<u8>, s: &str) {
    o.extend((s.len() as u64).to_le_bytes());
    o.extend(s.as_bytes());
}

fn gguf_bytes(kvs: &[(String, Kv)], tensors: &[Tensor]) -> Vec<u8> {
    let mut o = b"GGUF".to_vec();
    o.extend(3u32.to_le_bytes());
    o.extend((tensors.len() as u64).to_le_bytes());
    o.extend((kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        put_str(&mut o, k);
        match v {
            Kv::U32(x) => {
                o.extend(4u32.to_le_bytes());
                o.extend(x.to_le_bytes());
            }
            Kv::F32(x) => {
                o.extend(6u32.to_le_bytes());
                o.extend(x.to_le_bytes());
            }
            Kv::B(x) => {
                o.extend(7u32.to_le_bytes());
                o.push(*x as u8);
            }
            Kv::S(x) => {
                o.extend(8u32.to_le_bytes());
                put_str(&mut o, x);
            }
            Kv::Strs(x) => {
                o.extend(9u32.to_le_bytes());
                o.extend(8u32.to_le_bytes());
                o.extend((x.len() as u64).to_le_bytes());
                x.iter().for_each(|s| put_str(&mut o, s));
            }
            Kv::I32s(x) => {
                o.extend(9u32.to_le_bytes());
                o.extend(5u32.to_le_bytes());
                o.extend((x.len() as u64).to_le_bytes());
                x.iter().for_each(|v| o.extend(v.to_le_bytes()));
            }
        }
    }
    let mut off = 0usize;
    for t in tensors {
        put_str(&mut o, &t.name);
        o.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|&d| o.extend((d as u64).to_le_bytes()));
        o.extend(t.ty.to_le_bytes());
        o.extend((off as u64).to_le_bytes());
        off += t.data.len().div_ceil(32) * 32;
    }
    o.resize(o.len().div_ceil(32) * 32, 0);
    for t in tensors {
        o.extend(&t.data);
        o.resize(o.len().div_ceil(32) * 32, 0);
    }
    o
}

fn tmp(tag: &str, bytes: &[u8]) -> PathBuf {
    static N: AtomicU32 = AtomicU32::new(0);
    let p = std::env::temp_dir().join(format!("buriti-d100-{}-{}-{tag}.gguf", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&p, bytes).unwrap();
    p
}

#[derive(Clone, Copy)]
struct Spec {
    n_mel: usize,
    n_embd: usize,
    n_ff: usize,
    n_layer: usize,
    n_head: usize,
    proj: usize,
    stack: usize,
    matrices: Wt,
    conv: Wt,
}

/// stride 40 × 4 is not a power of two, like the real 1280 × 4
const SMALL: Spec = Spec { n_mel: 8, n_embd: 40, n_ff: 48, n_layer: 2, n_head: 4, proj: 24, stack: 4, matrices: Wt::F32, conv: Wt::F32 };
const SMALL_Q8: Spec = Spec { n_mel: 8, n_embd: 32, n_ff: 64, n_layer: 2, n_head: 4, proj: 32, stack: 4, matrices: Wt::Q8, conv: Wt::F16 };
const POSITIONS: usize = 1500;
const EPS: f32 = 1e-5;

fn synthetic(s: Spec) -> (Vec<(String, Kv)>, Vec<Tensor>) {
    let kvs: Vec<(String, Kv)> = [
        ("general.architecture", Kv::S("clip".into())),
        ("clip.has_audio_encoder", Kv::B(true)),
        ("clip.projector_type", Kv::S("voxtral".into())),
        ("clip.audio.num_mel_bins", Kv::U32(s.n_mel as u32)),
        ("clip.audio.embedding_length", Kv::U32(s.n_embd as u32)),
        ("clip.audio.feed_forward_length", Kv::U32(s.n_ff as u32)),
        ("clip.audio.block_count", Kv::U32(s.n_layer as u32)),
        ("clip.audio.attention.head_count", Kv::U32(s.n_head as u32)),
        ("clip.audio.projection_dim", Kv::U32(s.proj as u32)),
        ("clip.audio.attention.layer_norm_epsilon", Kv::F32(EPS)),
        ("clip.audio.projector.stack_factor", Kv::U32(s.stack as u32)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let mut r = Rng(11);
    let (n, ff, d) = (s.n_embd, s.n_ff, s.proj);
    let mut t = Vec::new();
    t.push(tensor("a.conv1d.1.weight", &[3, s.n_mel, n], r.vec(3 * s.n_mel * n, 0.4), s.conv));
    t.push(tensor("a.conv1d.1.bias", &[1, n], r.vec(n, 0.3), Wt::F32));
    t.push(tensor("a.conv1d.2.weight", &[3, n, n], r.vec(3 * n * n, 0.2), s.conv));
    t.push(tensor("a.conv1d.2.bias", &[1, n], r.vec(n, 0.3), Wt::F32));
    t.push(tensor("a.position_embd.weight", &[n, POSITIONS], r.vec(n * POSITIONS, 0.5), Wt::F32));
    for il in 0..s.n_layer {
        let name = |x: &str| format!("a.blk.{il}.{x}");
        for ln in ["ln1", "ln2"] {
            t.push(tensor(&name(&format!("{ln}.weight")), &[n], r.vec(n, 0.3).iter().map(|v| v + 1.0).collect(), Wt::F32));
            t.push(tensor(&name(&format!("{ln}.bias")), &[n], r.vec(n, 0.3), Wt::F32));
        }
        for (m, rows, cols, bias) in [("attn_q", n, n, true), ("attn_k", n, n, false), ("attn_v", n, n, true), ("attn_out", n, n, true), ("ffn_up", ff, n, true), ("ffn_down", n, ff, true)] {
            t.push(tensor(&name(&format!("{m}.weight")), &[cols, rows], r.vec(rows * cols, 0.4), s.matrices));
            if bias {
                t.push(tensor(&name(&format!("{m}.bias")), &[rows], r.vec(rows, 0.2), Wt::F32));
            }
        }
    }
    t.push(tensor("a.post_ln.weight", &[n], r.vec(n, 0.3).iter().map(|v| v + 1.0).collect(), Wt::F32));
    t.push(tensor("a.post_ln.bias", &[n], r.vec(n, 0.3), Wt::F32));
    t.push(tensor("mm.a.mlp.1.weight", &[n * s.stack, d], r.vec(n * s.stack * d, 0.2), s.matrices));
    t.push(tensor("mm.a.mlp.2.weight", &[d, d], r.vec(d * d, 0.4), s.matrices));
    (kvs, t)
}

fn open_bytes(tag: &str, bytes: &[u8]) -> Result<AudioMmproj, String> {
    let p = tmp(tag, bytes);
    let r = Gguf::open(&p).and_then(AudioMmproj::from_gguf);
    // the mapping keeps the file open on Windows: leftovers are removed when possible
    let _ = std::fs::remove_file(&p);
    r
}

// ------------------------------------------------------------------------------------------------ naive reference

fn erf_ref(x: f64) -> f64 {
    let a = x.abs();
    let v = if a < 2.5 {
        // Maclaurin series
        let (mut term, mut sum) = (a, a);
        for k in 1..80 {
            term *= -a * a / k as f64;
            sum += term / (2 * k + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        // continued fraction of erfc
        let mut f = a;
        for k in (1..=80).rev() {
            f = a + (k as f64 / 2.0) / f;
        }
        1.0 - (-a * a).exp() / (f * std::f64::consts::PI.sqrt())
    };
    v.copysign(x)
}

fn gelu_ref(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_ref(x / 2f64.sqrt()))
}

#[test]
fn gelu_erf_accuracy() {
    let mut worst = 0f64;
    for i in -40_000..=40_000 {
        let x = i as f32 * 3e-4;
        worst = worst.max((encoder::gelu_erf(x) as f64 - gelu_ref(x as f64)).abs() / (x.abs() as f64).max(1.0));
    }
    assert!(worst < 1e-6, "{worst}");
    assert_eq!(encoder::gelu_erf(0.0), 0.0);
    assert_eq!(encoder::gelu_erf(50.0), 50.0);
    assert_eq!(encoder::gelu_erf(-50.0), 0.0);
}

type M = Vec<Vec<f64>>; // [row][column]

struct Ref<'a>(&'a [Tensor]);
impl Ref<'_> {
    fn v(&self, name: &str) -> Vec<f64> {
        self.0.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).values.iter().map(|&x| x as f64).collect()
    }
    /// `x · Wᵀ + b` row by row
    fn lin(&self, name: &str, x: &M) -> M {
        let w = self.v(&format!("{name}.weight"));
        let b = self.0.iter().any(|t| t.name == format!("{name}.bias")).then(|| self.v(&format!("{name}.bias")));
        let cols = x[0].len();
        let rows = w.len() / cols;
        x.iter()
            .map(|xr| (0..rows).map(|o| (0..cols).map(|i| w[o * cols + i] * xr[i]).sum::<f64>() + b.as_ref().map_or(0.0, |b| b[o])).collect())
            .collect()
    }
    fn norm(&self, name: &str, x: &M) -> M {
        let (w, b) = (self.v(&format!("{name}.weight")), self.v(&format!("{name}.bias")));
        x.iter()
            .map(|r| {
                let n = r.len() as f64;
                let mean = r.iter().sum::<f64>() / n;
                let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
                r.iter().enumerate().map(|(i, v)| (v - mean) / (var + EPS as f64).sqrt() * w[i] + b[i]).collect()
            })
            .collect()
    }
    /// `x[channel][time]`, result `[time][out channel]`
    fn conv(&self, name: &str, x: &M, stride: usize) -> M {
        let w = self.v(&format!("{name}.weight"));
        let b = self.v(&format!("{name}.bias"));
        let (ch, len, out) = (x.len(), x[0].len(), b.len());
        (0..(len - 1) / stride + 1)
            .map(|t| {
                (0..out)
                    .map(|o| {
                        let mut s = b[o];
                        for c in 0..ch {
                            for j in 0..3usize {
                                let p = (t * stride + j) as isize - 1;
                                if p >= 0 && (p as usize) < len {
                                    s += w[(o * ch + c) * 3 + j] * x[c][p as usize];
                                }
                            }
                        }
                        s
                    })
                    .collect()
            })
            .collect()
    }
}

fn add(a: &mut M, b: &M) {
    a.iter_mut().zip(b).for_each(|(x, y)| x.iter_mut().zip(y).for_each(|(v, w)| *v += w));
}
fn map(a: &M, f: impl Fn(f64) -> f64) -> M {
    a.iter().map(|r| r.iter().map(|&v| f(v)).collect()).collect()
}
fn transpose(a: &M) -> M {
    (0..a[0].len()).map(|c| a.iter().map(|r| r[c]).collect()).collect()
}

/// The whole encoder and projector, naively. `mel` is `n_mel × frames` planar.
fn ref_encode(s: Spec, t: &[Tensor], mel: &[f32], frames: usize, pooling: Pooling) -> Vec<f64> {
    use rayon::prelude::*;
    let r = Ref(t);
    let (n, head) = (s.n_embd, s.n_embd / s.n_head);
    let input: M = (0..s.n_mel).map(|c| (0..frames).map(|f| mel[c * frames + f] as f64).collect()).collect();
    let h = map(&r.conv("a.conv1d.1", &input, 1), gelu_ref);
    let mut x = map(&r.conv("a.conv1d.2", &transpose(&h), 2), gelu_ref);
    let pos = r.v("a.position_embd.weight");
    for (p, row) in x.iter_mut().enumerate() {
        row.iter_mut().enumerate().for_each(|(i, v)| *v += pos[p * n + i]);
    }
    for il in 0..s.n_layer {
        let name = |x: &str| format!("a.blk.{il}.{x}");
        let normed = r.norm(&name("ln1"), &x);
        let (q, k, v) = (r.lin(&name("attn_q"), &normed), r.lin(&name("attn_k"), &normed), r.lin(&name("attn_v"), &normed));
        let att: M = (0..x.len())
            .into_par_iter()
            .map(|i| {
                let mut out = vec![0f64; n];
                for h in 0..s.n_head {
                    let range = h * head..(h + 1) * head;
                    let sc: Vec<f64> = k.iter().map(|kr| q[i][range.clone()].iter().zip(&kr[range.clone()]).map(|(a, b)| a * b).sum::<f64>() / (head as f64).sqrt()).collect();
                    let max = sc.iter().fold(f64::MIN, |a, &b| a.max(b));
                    let exp: Vec<f64> = sc.iter().map(|v| (v - max).exp()).collect();
                    let sum: f64 = exp.iter().sum();
                    for (p, vr) in exp.iter().zip(&v) {
                        for c in range.clone() {
                            out[c] += p / sum * vr[c];
                        }
                    }
                }
                out
            })
            .collect();
        add(&mut x, &r.lin(&name("attn_out"), &att));
        let normed = r.norm(&name("ln2"), &x);
        let up = map(&r.lin(&name("ffn_up"), &normed), gelu_ref);
        add(&mut x, &r.lin(&name("ffn_down"), &up));
    }
    if pooling == Pooling::LlamaCpp {
        x = (0..x.len() / 2).map(|t| (0..n).map(|c| (x[2 * t][c] + x[2 * t + 1][c]) / 2.0).collect()).collect();
    }
    let x = r.norm("a.post_ln", &x);
    // llama.cpp's own formula for the number of tokens (`n_output_tokens`), independent of the engine's bit arithmetic
    let rows = match pooling {
        Pooling::LlamaCpp => frames.div_ceil(s.stack) * s.stack / s.stack / 2 / 2,
        Pooling::HuggingFace => x.len().div_ceil(s.stack),
    };
    let flat: Vec<f64> = x.into_iter().flatten().collect();
    let stride = n * s.stack;
    let stacked: M = (0..rows).map(|row| (0..stride).map(|i| flat.get(row * stride + i).copied().unwrap_or(0.0)).collect()).collect();
    let mid = map(&r.lin("mm.a.mlp.1", &stacked), gelu_ref);
    r.lin("mm.a.mlp.2", &mid).into_iter().flatten().collect()
}

/// Largest difference relative to the size of the reference; infinite if the sizes differ.
fn rel_diff(ours: &[f32], reference: &[f64]) -> f64 {
    if ours.len() != reference.len() {
        return f64::INFINITY;
    }
    let size = reference.iter().fold(0f64, |a, &b| a.max(b.abs())).max(1e-9);
    ours.iter().zip(reference).fold(0f64, |a, (&x, &y)| a.max((x as f64 - y).abs())) / size
}

fn check_encoder(spec: Spec, frames: usize, pooling: Pooling, bugs: &[Bug]) {
    let (kvs, tensors) = synthetic(spec);
    let m = open_bytes("enc", &gguf_bytes(&kvs, &tensors)).unwrap();
    let mel = Rng(5).vec(spec.n_mel * frames, 1.0);
    let reference = ref_encode(spec, &tensors, &mel, frames, pooling);
    let run = |bug: Bug| encoder::encode_chunk(&m, &mel, frames, EncodeOpts { pooling, bug, cancel: None }).unwrap();
    let good = rel_diff(&run(Bug::None), &reference);
    println!("frames {frames}, {pooling:?}: {} tokens, relative difference {good:.2e}", reference.len() / spec.proj);
    assert!(good < 5e-6, "{good}");
    for &bug in bugs {
        let d = rel_diff(&run(bug), &reference);
        println!("  {bug:?}: {d:.2e}");
        assert!(d > 5e-5, "{bug:?} not detected: {d}");
    }
}

#[test]
fn encoder_matches_float_reference_and_planted_defects_fail() {
    let all = [Bug::WrongAttnScale, Bug::NoPositionEmbedding, Bug::TanhGelu, Bug::ConvAxesSwapped, Bug::MaxPool, Bug::NoNormBias];
    check_encoder(SMALL, 96, Pooling::LlamaCpp, &all);
    check_encoder(SMALL, 96, Pooling::HuggingFace, &[]);
    check_encoder(SMALL_Q8, 64, Pooling::LlamaCpp, &[]);
}

/// A full 3000-frame chunk with a stride that is not a power of two: 187 rows, not the 188 that `ceil` would give.
#[test]
fn encoder_full_chunk_has_llama_rows() {
    let one = Spec { n_layer: 1, ..SMALL };
    check_encoder(one, CHUNK_FRAMES, Pooling::LlamaCpp, &[Bug::CeilRows]);
    let (kvs, tensors) = synthetic(one);
    let m = open_bytes("rows", &gguf_bytes(&kvs, &tensors)).unwrap();
    assert_eq!(encoder::tokens_per_chunk(&m, Pooling::LlamaCpp), 187);
    assert_eq!(encoder::tokens_per_chunk(&m, Pooling::HuggingFace), 375);
}

#[test]
fn encoder_cancel_and_bad_shapes() {
    let (kvs, tensors) = synthetic(SMALL);
    let m = open_bytes("cancel", &gguf_bytes(&kvs, &tensors)).unwrap();
    let mel = vec![0.1; SMALL.n_mel * 64];
    let yes = || true;
    let r = encoder::encode_chunk(&m, &mel, 64, EncodeOpts { cancel: Some(&yes), ..Default::default() });
    assert_eq!(r.unwrap_err(), encoder::CANCELLED);
    assert!(encoder::encode_chunk(&m, &mel, 65, EncodeOpts::default()).is_err());
    assert!(encoder::encode_chunk(&m, &mel[..SMALL.n_mel * 2], 2, EncodeOpts::default()).is_err());
    assert!(encoder::encode_chunk(&m, &vec![0.0; SMALL.n_mel * 4000], 4000, EncodeOpts::default()).is_err());
    assert!(super::refuse_gpu(false).is_ok());
    assert!(super::refuse_gpu(true).unwrap_err().contains("CPU"));
}

#[test]
fn malformed_mmproj_is_refused_without_panicking() {
    let (kvs, tensors) = synthetic(SMALL);
    let good = gguf_bytes(&kvs, &tensors);
    assert!(open_bytes("good", &good).is_ok());
    let bad = |what: &str, kvs: &[(String, Kv)], tensors: &[Tensor]| {
        let r = open_bytes("bad", &gguf_bytes(kvs, tensors));
        assert!(r.is_err(), "{what} accepted");
    };
    // every tensor is required, with its exact shape
    for i in 0..tensors.len() {
        let mut t = tensors.clone();
        t.remove(i);
        bad(&format!("without {}", tensors[i].name), &kvs, &t);
        let mut t = tensors.clone();
        t[i].dims = vec![t[i].dims.iter().product::<usize>() + 1];
        bad(&format!("wrong shape of {}", tensors[i].name), &kvs, &t);
        let mut t = tensors.clone();
        t[i].ty = 99;
        bad(&format!("unknown type of {}", tensors[i].name), &kvs, &t);
    }
    for i in 0..kvs.len() {
        let mut k = kvs.clone();
        k.remove(i);
        bad(&format!("without {}", kvs[i].0), &k, &tensors);
    }
    for (key, v) in [
        ("general.architecture", Kv::S("llama".into())),
        ("clip.has_audio_encoder", Kv::B(false)),
        ("clip.projector_type", Kv::S("ultravox".into())),
        ("clip.audio.attention.head_count", Kv::U32(0)),
        ("clip.audio.attention.head_count", Kv::U32(7)),
        ("clip.audio.embedding_length", Kv::U32(u32::MAX)),
        ("clip.audio.block_count", Kv::U32(100_000)),
        ("clip.audio.block_count", Kv::U32(3)),
        ("clip.audio.num_mel_bins", Kv::U32(0)),
        ("clip.audio.projector.stack_factor", Kv::U32(0)),
        ("clip.audio.attention.layer_norm_epsilon", Kv::F32(f32::NAN)),
        ("clip.audio.attention.layer_norm_epsilon", Kv::F32(-1.0)),
    ] {
        let mut k = kvs.clone();
        k.iter_mut().find(|x| x.0 == key).unwrap().1 = v;
        bad(key, &k, &tensors);
    }
    let mut t = tensors.clone();
    t.push(tensor("a.blk.0.attn_k.bias", &[SMALL.n_embd], vec![0.0; SMALL.n_embd], Wt::F32));
    bad("bias on K", &kvs, &t);
    let mut t = tensors.clone();
    t.iter_mut().find(|t| t.name == "a.position_embd.weight").unwrap().dims = vec![SMALL.n_embd, 100];
    bad("too few positions", &kvs, &t);
    // truncated files at several points
    for cut in [0, 3, 10, 60, good.len() / 3, good.len() / 2, good.len() - 64] {
        assert!(open_bytes("cut", &good[..cut]).is_err(), "truncated at {cut} accepted");
    }
}

// ------------------------------------------------------------------------------------------------ prompts

/// Byte-level vocabulary with the tekken pre-tokenizer, like Voxtral's (the byte table is GPT-2's).
fn tekken_tokenizer(template: &str, tags: &[&str], audio_marks: bool) -> Result<Tokenizer, String> {
    let mut tokens: Vec<String> = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"].map(String::from).to_vec();
    if audio_marks {
        tokens.extend(["[AUDIO]", "[BEGIN_AUDIO]", "[TRANSCRIBE]"].map(String::from));
    }
    let n_special = tokens.len();
    let mut next = 256u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let code = if printable {
            b
        } else {
            next += 1;
            next - 1
        };
        tokens.push(char::from_u32(code).unwrap().to_string());
    }
    let types: Vec<i32> = (0..tokens.len()).map(|i| if i < n_special { 3 } else { 1 }).collect();
    let kvs: Vec<(String, Kv)> = [
        ("general.architecture", Kv::S("llama".into())),
        ("general.tags", Kv::Strs(tags.iter().map(|s| s.to_string()).collect())),
        ("tokenizer.ggml.model", Kv::S("gpt2".into())),
        ("tokenizer.ggml.pre", Kv::S("tekken".into())),
        ("tokenizer.ggml.tokens", Kv::Strs(tokens)),
        ("tokenizer.ggml.merges", Kv::Strs(Vec::new())),
        ("tokenizer.ggml.token_type", Kv::I32s(types)),
        ("tokenizer.ggml.bos_token_id", Kv::U32(1)),
        ("tokenizer.ggml.eos_token_id", Kv::U32(2)),
        ("tokenizer.ggml.add_bos_token", Kv::B(true)),
        ("tokenizer.chat_template", Kv::S(template.into())),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let p = tmp("tok", &gguf_bytes(&kvs, &[]));
    let r = Gguf::open(&p).and_then(|g| Tokenizer::from_gguf(&g));
    let _ = std::fs::remove_file(&p);
    r
}

const VOXTRAL_TEMPLATE: &str = "{%- set default_system_message = 'You are Devstral' %}[SYSTEM_PROMPT][INST]";

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

fn clip(msg: usize, n: usize, v: f32) -> AudioClip {
    AudioClip { msg, samples: Arc::from(vec![v; n]) }
}

#[test]
fn voxtral_template_is_accepted_only_with_audio() {
    let tags = ["audio-text-to-text"];
    assert!(tekken_tokenizer(VOXTRAL_TEMPLATE, &tags, true).is_ok());
    assert!(tekken_tokenizer(VOXTRAL_TEMPLATE, &tags, false).is_err(), "default system prompt without audio marks");
    assert!(tekken_tokenizer(VOXTRAL_TEMPLATE, &["text-generation"], true).is_err(), "default system prompt of a text model");
    assert!(tekken_tokenizer("[INST][SYSTEM_PROMPT]", &[], false).unwrap().audio_marks().is_none());
}

#[test]
fn audio_prompt_layout() {
    let tok = tekken_tokenizer(VOXTRAL_TEMPLATE, &["audio-text-to-text"], true).unwrap();
    let marks = tok.audio_marks().unwrap();
    let (bos, eos, inst, inst_end, sys, sys_end) = (1u32, 2u32, 3u32, 4u32, 5u32, 6u32);
    let (kvs, tensors) = synthetic(SMALL);
    let m = open_bytes("prompt", &gguf_bytes(&kvs, &tensors)).unwrap();
    let text = |s: &str| tok.encode_plain(s);
    let per = prompt::n_audio_tokens(&m, 16_000, Pooling::LlamaCpp);
    assert_eq!(per, 187);
    let audio = |n: usize| -> Vec<u32> { std::iter::once(marks.begin).chain(std::iter::repeat_n(marks.audio, n)).collect() };

    // audio before the text, no system prompt added; a typed marker disappears
    let (ids, ap) = prompt::build_chat_prompt(&tok, &m, &[msg("user", "Say <__media__>it.")], &[clip(0, 16_000, 0.1)], Pooling::LlamaCpp).unwrap();
    let want = [vec![bos, inst], audio(per), text("Say it."), vec![inst_end]].concat();
    assert_eq!(ids, want);
    assert_eq!(ap.slots, (3..3 + per).collect::<Vec<_>>());
    assert_ne!(ap.key, 0);

    // system prompt and two turns, each with its own clip (the second one spans two chunks); clips given out of order
    let msgs = [msg("system", "Be brief."), msg("user", "One?"), msg("assistant", "Yes."), msg("user", "")];
    let (ids2, ap2) = prompt::build_chat_prompt(&tok, &m, &msgs, &[clip(3, 480_001, 0.2), clip(1, 16_000, 0.1)], Pooling::LlamaCpp).unwrap();
    let want = [vec![bos, sys], text("Be brief."), vec![sys_end, inst], audio(per), text("One?"), vec![inst_end], text("Yes."), vec![eos, inst], audio(2 * per), vec![inst_end]].concat();
    assert_eq!(ids2, want);
    assert_eq!(ap2.slots.len(), 3 * per);
    assert!(ap2.slots.iter().all(|&p| ids2[p] == marks.audio));

    // transcription
    let (ids3, ap3) = prompt::build_transcription_prompt(&tok, &m, Arc::from(vec![0.0; 100]), Some("pt"), Pooling::LlamaCpp).unwrap();
    assert_eq!(ids3, [vec![bos, inst], audio(per), vec![inst_end], text("lang:pt"), vec![marks.transcribe.unwrap()]].concat());
    assert_eq!(ap3.slots.len(), per);

    // the key depends on the samples, the message and the pooling
    let key = |c: &[AudioClip], p| prompt::audio_key(c, p);
    let base = key(&[clip(0, 100, 0.1)], Pooling::LlamaCpp);
    assert_eq!(base, key(&[clip(0, 100, 0.1)], Pooling::LlamaCpp));
    for other in [key(&[clip(0, 100, 0.2)], Pooling::LlamaCpp), key(&[clip(1, 100, 0.1)], Pooling::LlamaCpp), key(&[clip(0, 101, 0.1)], Pooling::LlamaCpp), key(&[clip(0, 100, 0.1)], Pooling::HuggingFace)] {
        assert_ne!(base, other);
    }

    // refusals
    let one = [msg("user", "x"), msg("assistant", "y")];
    let refused = |c: &[AudioClip]| prompt::build_chat_prompt(&tok, &m, &one, c, Pooling::LlamaCpp).is_err();
    assert!(refused(&[]));
    assert!(refused(&[clip(1, 100, 0.0)]), "assistant message");
    assert!(refused(&[clip(2, 100, 0.0)]), "missing message");
    assert!(refused(&[clip(0, 0, 0.0)]), "empty audio");
    assert!(refused(&[clip(0, prompt::MAX_AUDIO_SAMPLES + 1, 0.0)]), "too long");
    assert!(prompt::build_transcription_prompt(&tok, &m, Arc::from(vec![0.0; 100]), Some("pt-BR"), Pooling::LlamaCpp).is_err());
    let text_only = tekken_tokenizer("[INST][SYSTEM_PROMPT]", &[], false).unwrap();
    assert!(prompt::build_chat_prompt(&text_only, &m, &one, &[clip(0, 100, 0.0)], Pooling::LlamaCpp).is_err());

    // embeddings through the entry point: one vector per slot
    let emb = ap.embeddings(&m, None).unwrap();
    assert_eq!(emb.len(), ap.slots.len() * SMALL.proj);
}

// ------------------------------------------------------------------------------------------------ real files

/// 16-bit PCM mono 16 kHz WAV → f32 (value / 32768, as llama.cpp's decoder does). Test only: the server has its own.
fn read_wav(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect("read the WAV file");
    assert!(b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a WAV file");
    let mut at = 12;
    let mut format = None;
    while at + 8 <= b.len() {
        let n = u32::from_le_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        let body = &b[at + 8..(at + 8).saturating_add(n).min(b.len())];
        match &b[at..at + 4] {
            b"fmt " => {
                let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
                let rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                format = Some((u16_at(0), u16_at(2), rate, u16_at(14)));
            }
            b"data" => {
                let (tag, ch, rate, bits) = format.expect("fmt before data");
                assert!(matches!(tag, 1 | 0xFFFE) && ch == 1 && rate == 16_000 && bits == 16, "need 16 kHz mono 16-bit PCM, got {format:?}");
                return body.chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect();
            }
            _ => {}
        }
        at += 8 + n + (n & 1);
    }
    panic!("no data chunk");
}

/// Header and shapes of the real audio mmproj: `BURITI_TEST_AUDIO_MMPROJ=... cargo test real_audio_mmproj -- --ignored --nocapture`
#[test]
#[ignore]
fn real_audio_mmproj() {
    let p = std::env::var("BURITI_TEST_AUDIO_MMPROJ").expect("set BURITI_TEST_AUDIO_MMPROJ");
    let m = AudioMmproj::open(std::path::Path::new(&p)).unwrap();
    println!("{m:?}");
    assert_eq!(encoder::tokens_per_chunk(&m, Pooling::LlamaCpp), 187);
    assert_eq!(encoder::tokens_per_chunk(&m, Pooling::HuggingFace), 375);
}

fn env_pooling() -> Pooling {
    match std::env::var("BURITI_TEST_POOLING").as_deref() {
        Ok("hf") => Pooling::HuggingFace,
        Ok("llama") | Err(_) => Pooling::LlamaCpp,
        Ok(x) => panic!("BURITI_TEST_POOLING = {x}"),
    }
}

/// End to end with the real files, and our side of the comparison with llama.cpp (`tools/compare-audio.ps1`).
/// `BURITI_TEST_LM`, `BURITI_TEST_AUDIO_MMPROJ`, `BURITI_TEST_WAV` (16 kHz mono 16-bit), optional `BURITI_TEST_Q`,
/// `BURITI_TEST_MODE` (`chat`, default, or `transcribe`), `BURITI_TEST_LANG`, `BURITI_TEST_POOLING` (`llama`/`hf`),
/// `BURITI_TEST_MAX` (new tokens, default 80) and `BURITI_TEST_EXPECT` (comma-separated words the reply must contain).
/// `cargo test real_audio_end_to_end -- --ignored --nocapture`
#[test]
#[ignore]
fn real_audio_end_to_end() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let pooling = env_pooling();
    let samples = read_wav(&var("BURITI_TEST_WAV"));
    let mm = AudioMmproj::open(std::path::Path::new(&var("BURITI_TEST_AUDIO_MMPROJ"))).unwrap();
    let lm = Model::load(std::path::Path::new(&var("BURITI_TEST_LM"))).unwrap();
    assert_eq!(mm.hp.proj_dim, lm.cfg.n_embd);
    let question = std::env::var("BURITI_TEST_Q").unwrap_or_else(|_| "What is said in this audio? Write the exact words.".into());
    let mode = std::env::var("BURITI_TEST_MODE").unwrap_or_else(|_| "chat".into());
    let lang = std::env::var("BURITI_TEST_LANG").ok().filter(|l| !l.is_empty());
    let (ids, ap) = match mode.as_str() {
        "chat" => prompt::build_chat_prompt(&lm.tok, &mm, &[msg("user", &question)], &[AudioClip { msg: 0, samples: samples.clone().into() }], pooling),
        "transcribe" => prompt::build_transcription_prompt(&lm.tok, &mm, samples.clone().into(), lang.as_deref(), pooling),
        x => panic!("BURITI_TEST_MODE = {x}"),
    }
    .unwrap();
    let marks = lm.tok.audio_marks().unwrap();
    let join = |v: &[u32]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    println!("SAMPLES {} ({:.2} s)", samples.len(), samples.len() as f32 / 16000.0);
    println!("MODE {mode} POOLING {pooling:?}");
    println!("NTOK {}", ids.len());
    println!("NAUDIO {}", ap.slots.len());
    println!("MARKS begin={} audio={}", marks.begin, marks.audio);
    println!("IDS {}", join(&ids.iter().copied().filter(|&t| t != marks.audio).collect::<Vec<_>>()));

    let t0 = std::time::Instant::now();
    let emb = ap.embeddings(&mm, None).unwrap();
    println!("TIME encoder {:.1} s", t0.elapsed().as_secs_f32());
    let d = mm.hp.proj_dim;
    let rms = (emb.iter().map(|v| (v * v) as f64).sum::<f64>() / emb.len() as f64).sqrt();
    println!("EMB values {} rms {rms:.4}", emb.len());

    let max_new: usize = std::env::var("BURITI_TEST_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(80);
    let mut s = lm.new_session((ids.len() + max_new + 8).max(512));
    let t1 = std::time::Instant::now();
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        let ev: Vec<(usize, &[f32])> = ap.slots.iter().enumerate().filter(|(_, &p)| p >= i && p < end).map(|(k, &p)| (p - i, &emb[k * d..(k + 1) * d])).collect();
        lm.forward_batch_embd(&mut s, &ids[i..end], &ev, i, end == ids.len());
        i = end;
    }
    println!("TIME prefill {:.1} s", t1.elapsed().as_secs_f32());

    let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    let mut order: Vec<usize> = (0..s.logits.len()).collect();
    order.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
    for &t in order.iter().take(20) {
        println!("TOP {t} {:.5}", s.logits[t] - lse);
    }

    // greedy reply
    let t2 = std::time::Instant::now();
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
    let reply = String::from_utf8_lossy(&bytes).into_owned();
    println!("TIME generation {:.1} s for {} tokens", t2.elapsed().as_secs_f32(), generated.len());
    println!("GEN {}", join(&generated));
    println!("REPLY {reply}");
    if let Ok(words) = std::env::var("BURITI_TEST_EXPECT") {
        let low = reply.to_lowercase();
        for w in words.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            assert!(low.contains(&w.to_lowercase()), "the reply does not contain '{w}': {reply}");
        }
    }
}
