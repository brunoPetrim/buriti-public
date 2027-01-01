//! Gemma 4 audio input (E2B and E4B; A20-G4AUD): the Conformer audio tower of the `mmproj` file (`clip.audio.projector_type = "gemma4a"`),
//! its log-mel front end, the prompt with the audio block and the chat entry point. CPU only, f32 (the weights stay in the mmap).
//! **Never run against a real file or compared with llama.cpp**: written from the Hugging Face `transformers` Gemma 4 code, the model
//! card, the llama.cpp `gemma4a.cpp` graph (read as text) and the header of the real `mmproj` files (tensor names, shapes, clip scalars).
//! The exact architecture is in the decision draft.
//!
//! Pipeline of one clip of at most 30 s (16 kHz mono f32 in -1..1):
//! 1. **log-mel**: periodic Hann window of 320 samples, hop 160, 160 zeros before the signal (and none after), frames of 320 samples
//!    zero-padded to a 512-point DFT, MAGNITUDE (not power), 128 HTK triangular filters from 0 to 8000 Hz without normalisation,
//!    `ln(mel + 0.001)`; `(N + 160 - 321) / 160 + 1` frames. No per-clip normalisation.
//! 2. **subsampling**: two 3x3 convolutions of stride 2 and padding 1 (channels 128 then 32), each followed by a LayerNorm over the
//!    channels (weight only, eps 1e-6) and ReLU; the result `[time/4][32 freq * 32 ch]` (channel fastest) goes through `a.input_projection`.
//! 3. **12 Conformer blocks** of width 1024 (`ffn(1/2) -> local attention -> conv module -> ffn(1/2) -> RMS norm`), every projection
//!    possibly clipped (input and output clamp scalars stored next to the weight).
//! 4. `a.pre_encode.out` (1024 -> 1536, bias), RMS norm without weight, `mm.a.input_projection` (-> the text model width).
//!    One vector per 40 ms: `ceil(ceil(frames / 2) / 2)` tokens, 750 at most per 30 s.
//!
//! The local attention of the reference is blocked (chunks of 12 queries, 24 keys per block, a Transformer-XL relative shift); the mask
//! makes it exactly a sliding window: query `t` sees the 12 keys `t-11 ..= t` (llama.cpp `(gq - gk) < max_past`, `max_past` 12;
//! transformers `0 <= dist < attention_context_left - 1`) and the relative term uses the sinusoid of the distance `t - s`, taken from a
//! table of 13 rows (distances 12 to 0, of which 12 is never read). This file implements the window directly; the tests check it against a
//! literal implementation of the blocked form.

use std::{borrow::Cow, path::Path, sync::Arc};

use rayon::prelude::*;
use sha2::{Digest, Sha256};

use super::{
    mmproj::Mat,
    prompt::{AudioClip, MAX_AUDIO_SAMPLES},
};
use crate::{
    engine::ChatMsg,
    media_order::{place, Usual},
    native::{
        gguf::{Dtype, Gguf, Value},
        quant::dequant_row,
        tokenizer::{Tokenizer, IMAGE_MARKER},
        vision::gemm,
    },
};

pub const SAMPLE_RATE: usize = 16_000;
/// samples of one clip of the model (the card: audio is at most 30 s)
pub const CHUNK_SAMPLES: usize = 30 * SAMPLE_RATE;
pub const FRAME: usize = 320;
pub const HOP: usize = 160;
pub const N_FFT: usize = 512;
pub const N_BINS: usize = N_FFT / 2 + 1;
/// `mel_floor` of the feature extractor: ADDED to the mel energy before the natural log (Hugging Face, the reference of the model).
/// llama.cpp b12606 instead takes `ln(max(mel, 0.001))` (`mel_floor_add` is false for this projector); `BURITI_G4_MEL_CLAMP=1` does the same, only to
/// compare with it (diagnostic, environment only, never from the web).
pub const MEL_FLOOR: f64 = 0.001;

/// The energy that goes into the logarithm.
pub fn floor_mel(e: f64, clamp: bool) -> f64 {
    if clamp {
        e.max(MEL_FLOOR)
    } else {
        e + MEL_FLOOR
    }
}
const PAD_LEFT: usize = FRAME / 2;
/// most audio tokens of one 30 s clip (`audio_seq_length`)
pub const MAX_TOKENS_PER_CLIP: usize = 750;
/// keys a query sees: itself and the 11 before it (`attention_context_left - 1` = 12 keys in all, right context 0). Until A27 this was 13,
/// which made the transcription of a real E2B clip wrong (llama.cpp b12606 and transformers both cut at distance < 12).
pub const WINDOW: usize = 12;
/// rows of the relative position table (distances `REL_ROWS - 1` down to 0): one more than the window, as both references build it
pub const REL_ROWS: usize = 13;
/// `attention_logit_cap`
pub const SOFTCAP: f32 = 50.0;
const RESIDUAL_WEIGHT: f32 = 0.5;

/// Planted defects (`BURITI_PLANT_A20_G4AUD=n`, only in the test build; `0` = none). Every number is caught by a test of `g4_tests.rs` or by
/// the tests of `gemma4_tests/audio_wire.rs`: 1 symmetric Hann window, 2 mel floor as a `max`, 3 power instead of magnitude, 4 area-normalised
/// filters, 5 kernel axes swapped, 6 no ReLU, 7 no subsampling norm, 8 flatten with the frequency fastest, 9 window of 12 keys, 10 no softcap,
/// 11 reversed relative positions, 12 query scale without the `1/ln 2`, 13 no key scale, 14 no per-dim scale, 15 centred depthwise
/// convolution, 16 GLU halves swapped, 17 residual weight 1, 18 no clipping, 19 no final RMS norm, 20 token count with a floor, 21 reversed
/// depthwise taps, 22 no `ln2` at the end of a block, 23 audio before the text, 24 and 25 in `gemma4.rs`, 26 sinusoid with sin/cos interleaved.
/// (Defect 9 is now a window of 11 keys; the window of 13 is defect 1 of `BURITI_PLANT_A27_G4A`.)
#[cfg(test)]
pub fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A20_G4AUD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
pub fn plant() -> u32 {
    0
}

/// Planted defects of the window fix (`BURITI_PLANT_A27_G4A=n`, test build only): 1 one key too many (the defect found on a real clip),
/// 2 the relative row computed from the window size instead of the table size (every distance off by one), 3 the two convolution norms exchanged back (also found on the real file).
#[cfg(test)]
fn plant_window() -> u32 {
    std::env::var("BURITI_PLANT_A27_G4A").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
fn plant_window() -> u32 {
    0
}

// ------------------------------------------------------------------------------------------------ counts

/// Mel frames of `n` samples: `(n + 160 - 321) / 160 + 1` (0 when the clip is shorter than one frame).
pub fn n_mel_frames(n: usize) -> usize {
    if n + PAD_LEFT < FRAME + 1 {
        0
    } else {
        (n + PAD_LEFT - (FRAME + 1)) / HOP + 1
    }
}

/// Encoder output rows for `t` mel frames: two convolutions of kernel 3, stride 2, padding 1 (`(t - 1) / 2 + 1` each, a ceiling).
pub fn tokens_of_frames(t: usize) -> usize {
    if t == 0 {
        return 0;
    }
    if plant() == 20 {
        return t / 2 / 2; // defect 20: floor
    }
    let a = (t - 1) / 2 + 1;
    (a - 1) / 2 + 1
}

/// The pieces of a clip that are encoded one by one: `(start, length)` of every 30 s part. A last part too short for one frame gives no
/// token and is dropped (the reference counts 0 tokens for it).
pub fn chunks(n: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut s = 0;
    while s < n {
        let len = (n - s).min(CHUNK_SAMPLES);
        if tokens_of_frames(n_mel_frames(len)) > 0 {
            v.push((s, len));
        }
        s += len;
    }
    v
}

/// Audio tokens of a clip of `n` samples (without the begin and end marks).
pub fn n_tokens(n: usize) -> usize {
    chunks(n).iter().map(|&(_, l)| tokens_of_frames(n_mel_frames(l))).sum()
}

// ------------------------------------------------------------------------------------------------ log-mel

/// `n_mel x N_BINS` triangular filters, HTK mel scale, 0 to 8000 Hz, no normalisation (the feature extractor: `norm=None, mel_scale="htk"`).
pub fn mel_filters(n_mel: usize) -> Vec<f64> {
    let p = plant();
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let hi = hz_to_mel(SAMPLE_RATE as f64 / 2.0);
    let pts: Vec<f64> = (0..n_mel + 2).map(|i| mel_to_hz(hi * i as f64 / (n_mel + 1) as f64)).collect();
    let mut out = vec![0f64; n_mel * N_BINS];
    for m in 0..n_mel {
        let (l, c, r) = (pts[m], pts[m + 1], pts[m + 2]);
        for k in 0..N_BINS {
            let f = k as f64 * SAMPLE_RATE as f64 / N_FFT as f64;
            let w = ((f - l) / (c - l)).min((r - f) / (r - c)).max(0.0);
            out[m * N_BINS + k] = if p == 4 { w * 2.0 / (r - l) } else { w }; // defect 4: Slaney area normalisation
        }
    }
    out
}

/// Log-mel of one clip (at most 30 s): `frames x n_mel`, frame-major, and the number of frames.
pub fn log_mel(samples: &[f32], n_mel: usize) -> Result<(Vec<f32>, usize), String> {
    if n_mel == 0 || n_mel > 256 {
        return Err(format!("invalid number of mel bands: {n_mel}"));
    }
    // far beyond any real audio; also keeps the squared values and their sums finite
    if samples.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
        return Err("the audio has invalid sample values".into());
    }
    let t = n_mel_frames(samples.len());
    if t == 0 {
        return Err("the audio is too short".into());
    }
    let p = plant();
    let denom = (if p == 1 { FRAME - 1 } else { FRAME }) as f64; // defect 1: symmetric window
    let window: Vec<f32> = (0..FRAME).map(|j| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / denom).cos()) as f32).collect();
    let theta = |q: usize| 2.0 * std::f64::consts::PI * q as f64 / N_FFT as f64;
    let cos: Vec<f64> = (0..N_FFT).map(|q| theta(q).cos()).collect();
    let sin: Vec<f64> = (0..N_FFT).map(|q| theta(q).sin()).collect();
    let filters = mel_filters(n_mel);
    // defect 2: a floor instead of an offset (the same thing the diagnostic switch asks for)
    let clamp = p == 2 || std::env::var_os("BURITI_G4_MEL_CLAMP").is_some_and(|v| v != "0");
    // each filter is non-zero only in a short range of bins
    let span: Vec<(usize, usize)> = (0..n_mel)
        .map(|m| {
            let row = &filters[m * N_BINS..(m + 1) * N_BINS];
            let a = row.iter().position(|&w| w != 0.0).unwrap_or(0);
            let b = row.iter().rposition(|&w| w != 0.0).map_or(a, |q| q + 1);
            (a, b)
        })
        .collect();
    let mut out = vec![0f32; t * n_mel];
    out.par_chunks_mut(n_mel).enumerate().for_each(|(ti, o)| {
        let mut wx = [0f64; FRAME];
        for (j, w) in wx.iter_mut().enumerate() {
            let idx = ti * HOP + j; // position in the signal after the 160 leading zeros
            let v = if idx >= PAD_LEFT && idx - PAD_LEFT < samples.len() { samples[idx - PAD_LEFT] } else { 0.0 };
            *w = (window[j] * v) as f64;
        }
        let mut mag = [0f64; N_BINS];
        for (k, mg) in mag.iter_mut().enumerate() {
            let (mut re, mut im, mut q) = (0f64, 0f64, 0usize);
            for &v in &wx {
                re += v * cos[q];
                im += v * sin[q];
                q += k;
                if q >= N_FFT {
                    q -= N_FFT;
                }
            }
            let power = re * re + im * im;
            *mg = if p == 3 { power } else { power.sqrt() }; // defect 3: power spectrum
        }
        for (m, ov) in o.iter_mut().enumerate() {
            let (a, b) = span[m];
            let e: f64 = (a..b).map(|k| mag[k] * filters[m * N_BINS + k]).sum();
            *ov = floor_mel(e, clamp).ln() as f32;
        }
    });
    Ok((out, t))
}

// ------------------------------------------------------------------------------------------------ the file

/// A weight matrix with the optional clamp scalars the file stores next to it: `[input_min, input_max, output_min, output_max]`.
pub struct Lin {
    pub w: Mat,
    pub clip: Option<[f32; 4]>,
}

struct Ffn {
    norm: Vec<f32>,
    up: Lin,
    down: Lin,
    post: Vec<f32>,
}

struct Layer {
    ffn1: Ffn,
    ffn2: Ffn,
    attn_pre: Vec<f32>,
    attn_post: Vec<f32>,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    k_rel: Mat,
    /// `softplus(per_dim_scale)` already applied by the converter (llama.cpp `convert_hf_to_gguf`), `head_dim` values
    pds: Vec<f32>,
    /// optional per-dimension key scale (a file may carry it; the E2B and E4B files do not)
    pdks: Option<Vec<f32>>,
    conv_pre: Vec<f32>,
    pw1: Lin,
    /// depthwise kernel, `channel * kernel + tap`
    dw: Vec<f32>,
    conv_norm: Vec<f32>,
    pw2: Lin,
    ln2: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Hp {
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_mel: usize,
    /// width of the text model (`clip.audio.projection_dim`)
    pub proj_dim: usize,
    /// width after `a.pre_encode.out` (`output_proj_dims`, 1536)
    pub out_dim: usize,
    pub ch0: usize,
    pub ch1: usize,
    pub kernel: usize,
    pub eps: f32,
}

/// Weights of the two subsampling convolutions (`[out][in][kt][kf]`, as the file stores them) and their channel norms.
pub struct SubWeights {
    pub w0: Vec<f32>,
    pub n0: Vec<f32>,
    pub w1: Vec<f32>,
    pub n1: Vec<f32>,
    pub ch0: usize,
    pub ch1: usize,
    pub eps: f32,
}

pub struct G4Mmproj {
    pub gguf: Gguf,
    pub hp: Hp,
    sub: SubWeights,
    in_proj: Mat,
    layers: Vec<Layer>,
    out_w: Mat,
    out_b: Vec<f32>,
    emb_w: Mat,
}

impl std::fmt::Debug for G4Mmproj {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "G4Mmproj({:?}, {} layers)", self.hp, self.layers.len())
    }
}

fn get_u(g: &Gguf, key: &str) -> Result<usize, String> {
    let v = g.meta.get(key).and_then(Value::as_u64).ok_or_else(|| format!("missing metadata in the audio mmproj: {key}"))?;
    usize::try_from(v).map_err(|_| format!("huge value in {key}"))
}

fn mat(g: &Gguf, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the audio mmproj: {name}"))?;
    if info.dims != [cols, rows] {
        return Err(format!("unexpected shape of {name}: {:?} (expected {:?})", info.dims, [cols, rows]));
    }
    let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("unsupported tensor type in {name} (ggml {})", info.ggml_type))?;
    let (be, bb) = dtype.block();
    if cols % be != 0 {
        return Err(format!("{name}: {cols} columns is not a multiple of the block of {be}"));
    }
    let bytes = rows.checked_mul(cols / be * bb).ok_or("huge tensor")?;
    match info.offset.checked_add(bytes) {
        Some(end) if end <= g.mmap.len() => {}
        _ => return Err(format!("tensor {name} outside the file (truncated?)")),
    }
    Ok(Mat { off: info.offset, dtype, rows, cols })
}

/// A small F32/F16/BF16 tensor as f32, with its element count checked.
fn vec_f32(g: &Gguf, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor in the audio mmproj: {name}"))?;
    let total = info.dims.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
    if total != Some(len) {
        return Err(format!("unexpected size of {name}: {:?} (expected {len} values)", info.dims));
    }
    let dtype = Gguf::dtype_of(info).ok_or_else(|| format!("unsupported tensor type in {name}"))?;
    if !matches!(dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
        return Err(format!("{name} must be F32, F16 or BF16"));
    }
    let bytes = len.checked_mul(dtype.block().1).ok_or("huge tensor")?;
    match info.offset.checked_add(bytes) {
        Some(end) if end <= g.mmap.len() => {}
        _ => return Err(format!("tensor {name} outside the file (truncated?)")),
    }
    let mut out = vec![0f32; len];
    dequant_row(dtype, &g.mmap[info.offset..info.offset + bytes], &mut out);
    Ok(out)
}

/// The four clamp scalars of `base` (`<base>.input_min` ...), all present or none.
fn clip_of(g: &Gguf, base: &str) -> Result<Option<[f32; 4]>, String> {
    let names = ["input_min", "input_max", "output_min", "output_max"];
    let have: Vec<bool> = names.iter().map(|s| g.tensors.contains_key(&format!("{base}.{s}"))).collect();
    if have.iter().all(|b| !b) {
        return Ok(None);
    }
    if !have.iter().all(|b| *b) {
        return Err(format!("incomplete clipping scalars for {base}"));
    }
    let mut c = [0f32; 4];
    for (i, s) in names.iter().enumerate() {
        c[i] = vec_f32(g, &format!("{base}.{s}"), 1)?[0];
    }
    if !c.iter().all(|v| v.is_finite()) || c[0] > c[1] || c[2] > c[3] {
        return Err(format!("invalid clipping scalars for {base}"));
    }
    Ok(Some(c))
}

impl G4Mmproj {
    pub fn open(path: &Path) -> Result<G4Mmproj, String> {
        G4Mmproj::from_gguf(Gguf::open_weights(path)?)
    }

    /// Bytes of a matrix (range already checked in `from_gguf`).
    pub fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    pub fn from_gguf(g: Gguf) -> Result<G4Mmproj, String> {
        if g.meta.get("general.architecture").and_then(Value::as_str) != Some("clip") {
            return Err("not an mmproj file (general.architecture is not 'clip')".into());
        }
        if g.meta.get("clip.has_audio_encoder").and_then(Value::as_bool) != Some(true) {
            return Err("the mmproj has no audio encoder".into());
        }
        let projector = g.meta.get("clip.audio.projector_type").and_then(Value::as_str);
        if projector != Some("gemma4a") {
            return Err(format!("audio projector '{}' is not supported by this reader (only 'gemma4a')", projector.unwrap_or("?")));
        }
        let eps = g.f64("clip.audio.attention.layer_norm_epsilon").ok_or("missing metadata in the audio mmproj: clip.audio.attention.layer_norm_epsilon")? as f32;
        let (n_embd, n_ff, n_layer, n_head, proj_dim, n_mel) = (
            get_u(&g, "clip.audio.embedding_length")?,
            get_u(&g, "clip.audio.feed_forward_length")?,
            get_u(&g, "clip.audio.block_count")?,
            get_u(&g, "clip.audio.attention.head_count")?,
            get_u(&g, "clip.audio.projection_dim")?,
            get_u(&g, "clip.audio.num_mel_bins")?,
        );
        let ok = (1..=4096).contains(&n_embd)
            && (1..=32768).contains(&n_ff)
            && (1..=128).contains(&n_layer)
            && (1..=128).contains(&n_head)
            && n_embd % n_head == 0
            && (1..=32768).contains(&proj_dim)
            && (4..=256).contains(&n_mel)
            && eps > 0.0
            && eps < 1.0;
        if !ok {
            return Err("invalid or out-of-range audio encoder hyperparameters".into());
        }
        let head_dim = n_embd / n_head;

        // subsampling: channels and the width of the flattened frame come from the shapes
        let c0 = g.tensors.get("a.conv1d.0.weight").ok_or("missing tensor in the audio mmproj: a.conv1d.0.weight")?;
        if c0.dims.len() != 4 || c0.dims[..3] != [3, 3, 1] || !(1..=1024).contains(&c0.dims[3]) {
            return Err(format!("unexpected shape of a.conv1d.0.weight: {:?}", c0.dims));
        }
        let ch0 = c0.dims[3];
        let c1 = g.tensors.get("a.conv1d.1.weight").ok_or("missing tensor in the audio mmproj: a.conv1d.1.weight")?;
        if c1.dims.len() != 4 || c1.dims[..3] != [3, 3, ch0] || !(1..=1024).contains(&c1.dims[3]) {
            return Err(format!("unexpected shape of a.conv1d.1.weight: {:?}", c1.dims));
        }
        let ch1 = c1.dims[3];
        let sub = SubWeights {
            w0: vec_f32(&g, "a.conv1d.0.weight", ch0 * 9)?,
            n0: vec_f32(&g, "a.conv1d.0.norm.weight", ch0)?,
            w1: vec_f32(&g, "a.conv1d.1.weight", ch1 * ch0 * 9)?,
            n1: vec_f32(&g, "a.conv1d.1.norm.weight", ch1)?,
            ch0,
            ch1,
            eps,
        };
        let f1 = (n_mel - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        let in_proj = mat(&g, "a.input_projection.weight", n_embd, ch1 * f2)?;

        let o = g.tensors.get("a.pre_encode.out.weight").ok_or("missing tensor in the audio mmproj: a.pre_encode.out.weight")?;
        if o.dims.len() != 2 || o.dims[0] != n_embd || !(1..=32768).contains(&o.dims[1]) {
            return Err(format!("unexpected shape of a.pre_encode.out.weight: {:?}", o.dims));
        }
        let out_dim = o.dims[1];
        let out_w = mat(&g, "a.pre_encode.out.weight", out_dim, n_embd)?;
        let out_b = vec_f32(&g, "a.pre_encode.out.bias", out_dim)?;
        let emb_w = mat(&g, "mm.a.input_projection.weight", proj_dim, out_dim)?;

        let dw0 = g.tensors.get("a.blk.0.conv_dw.weight").ok_or("missing tensor in the audio mmproj: a.blk.0.conv_dw.weight")?;
        if dw0.dims.len() != 2 || dw0.dims[1] != n_embd || !(1..=64).contains(&dw0.dims[0]) {
            return Err(format!("unexpected shape of a.blk.0.conv_dw.weight: {:?}", dw0.dims));
        }
        let kernel = dw0.dims[0];

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let t = |s: &str| format!("a.blk.{il}.{s}");
            let lin = |name: &str, rows: usize, cols: usize| -> Result<Lin, String> { Ok(Lin { w: mat(&g, &t(&format!("{name}.weight")), rows, cols)?, clip: clip_of(&g, &t(name))? }) };
            let norm = |name: &str| vec_f32(&g, &t(&format!("{name}.weight")), n_embd);
            let ffn = |sfx: &str| -> Result<Ffn, String> {
                Ok(Ffn { norm: norm(&format!("ffn_norm{sfx}"))?, up: lin(&format!("ffn_up{sfx}"), n_ff, n_embd)?, down: lin(&format!("ffn_down{sfx}"), n_embd, n_ff)?, post: norm(&format!("ffn_post_norm{sfx}"))? })
            };
            let pdks = if g.tensors.contains_key(&t("per_dim_k_scale.weight")) { Some(vec_f32(&g, &t("per_dim_k_scale.weight"), head_dim)?) } else { None };
            layers.push(Layer {
                ffn1: ffn("")?,
                ffn2: ffn("_1")?,
                attn_pre: norm("attn_pre_norm")?,
                attn_post: norm("attn_post_norm")?,
                q: lin("attn_q", n_embd, n_embd)?,
                k: lin("attn_k", n_embd, n_embd)?,
                v: lin("attn_v", n_embd, n_embd)?,
                o: lin("attn_out", n_embd, n_embd)?,
                k_rel: mat(&g, &t("attn_k_rel.weight"), n_embd, n_embd)?,
                pds: vec_f32(&g, &t("per_dim_scale.weight"), head_dim)?,
                pdks,
                // The names in the file read the other way round: llama.cpp b12606 uses `conv_norm` BEFORE the first convolution
                // linear and `norm_conv` AFTER the depthwise filter. Proven on the real E2B projector (1.1 % against 9.4 % per layer).
                conv_pre: norm(if { let pw = plant_window(); pw == 3 } { "norm_conv" } else { "conv_norm" })?,
                pw1: lin("conv_pw1", 2 * n_embd, n_embd)?,
                dw: vec_f32(&g, &t("conv_dw.weight"), kernel * n_embd)?,
                conv_norm: norm(if { let pw = plant_window(); pw == 3 } { "conv_norm" } else { "norm_conv" })?,
                pw2: lin("conv_pw2", n_embd, n_embd)?,
                ln2: norm("ln2")?,
            });
        }
        let hp = Hp { n_embd, n_ff, n_layer, n_head, head_dim, n_mel, proj_dim, out_dim, ch0, ch1, kernel, eps };
        Ok(G4Mmproj { gguf: g, hp, sub, in_proj, layers, out_w, out_b, emb_w })
    }
}

// ------------------------------------------------------------------------------------------------ operations

/// Dot product with eight independent accumulators (the same order whatever the length of the slices' alignment).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// RMS norm of every row of `d` values: `x / sqrt(mean(x^2) + eps) * w` (the weight is used as stored; `None` = no weight).
pub fn rms_rows(x: &[f32], d: usize, w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    x.par_chunks(d).zip(out.par_chunks_mut(d)).for_each(|(xr, or)| {
        let ss = xr.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / d as f64;
        let inv = (1.0 / (ss + eps as f64).sqrt()) as f32;
        match w {
            Some(w) => or.iter_mut().zip(xr).zip(w).for_each(|((o, &v), &wv)| *o = v * inv * wv),
            None => or.iter_mut().zip(xr).for_each(|(o, &v)| *o = v * inv),
        }
    });
}

fn silu_in_place(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|v| *v = *v / (1.0 + (-*v).exp())));
}

impl Lin {
    /// `x` (`n` rows of `w.cols`) through the matrix, with the input clamp before and the output clamp after (when the file has them).
    fn apply(&self, m: &G4Mmproj, x: &[f32], n: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let clip = self.clip.filter(|_| plant() != 18); // defect 18: no clipping
        let xin: Cow<[f32]> = match clip {
            Some(c) => Cow::Owned(x.iter().map(|&v| v.max(c[0]).min(c[1])).collect()),
            None => Cow::Borrowed(x),
        };
        let mut out = vec![0f32; n * self.w.rows];
        gemm::linear_bytes(m.bytes(&self.w), self.w.dtype, self.w.rows, self.w.cols, &xin, n, bias, &mut out);
        if let Some(c) = clip {
            out.iter_mut().for_each(|v| *v = v.max(c[2]).min(c[3]));
        }
        out
    }
}

fn layer_norm_channels(row: &mut [f32], w: &[f32], eps: f32) {
    let n = row.len() as f64;
    let mean = row.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = row.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps as f64).sqrt();
    for (v, &wv) in row.iter_mut().zip(w) {
        *v = ((*v as f64 - mean) * inv) as f32 * wv;
    }
}

/// The two strided convolutions with their channel norms and ReLU. `mel`: `t x n_mel` (frame-major). Returns `(rows, t', f')` where a row
/// has `f' * ch1` values with the channel fastest (the order of the reference's `reshape`), and `t' = ceil(ceil(t / 2) / 2)`.
pub fn subsample(sw: &SubWeights, mel: &[f32], t: usize, n_mel: usize) -> (Vec<f32>, usize, usize) {
    let p = plant();
    let (mut cur, mut tc, mut fc, mut cc) = (mel.to_vec(), t, n_mel, 1usize);
    for (w, nw, co) in [(&sw.w0, &sw.n0, sw.ch0), (&sw.w1, &sw.n1, sw.ch1)] {
        let (to, fo) = ((tc - 1) / 2 + 1, (fc - 1) / 2 + 1);
        let mut out = vec![0f32; to * fo * co];
        out.par_chunks_mut(fo * co).enumerate().for_each(|(ti, orow)| {
            let mut col = vec![0f32; cc * 9];
            for f_out in 0..fo {
                for ci in 0..cc {
                    for kt in 0..3 {
                        for kf in 0..3 {
                            let (tin, fin) = ((2 * ti + kt) as isize - 1, (2 * f_out + kf) as isize - 1);
                            let v = if tin >= 0 && (tin as usize) < tc && fin >= 0 && (fin as usize) < fc { cur[((tin as usize) * fc + fin as usize) * cc + ci] } else { 0.0 };
                            let at = if p == 5 { ci * 9 + kf * 3 + kt } else { ci * 9 + kt * 3 + kf }; // defect 5: axes swapped
                            col[at] = v;
                        }
                    }
                }
                let cell = &mut orow[f_out * co..(f_out + 1) * co];
                for (o, cell_v) in cell.iter_mut().enumerate() {
                    *cell_v = dot(&col, &w[o * cc * 9..(o + 1) * cc * 9]);
                }
                if p != 7 {
                    layer_norm_channels(cell, nw, sw.eps); // defect 7: no norm
                }
                if p != 6 {
                    cell.iter_mut().for_each(|v| *v = v.max(0.0)); // defect 6: no ReLU
                }
            }
        });
        cur = out;
        tc = to;
        fc = fo;
        cc = co;
    }
    if p == 8 {
        // defect 8: the frequency fastest instead of the channel
        let mut sw8 = vec![0f32; cur.len()];
        for ti in 0..tc {
            for f in 0..fc {
                for c in 0..cc {
                    sw8[ti * fc * cc + c * fc + f] = cur[ti * fc * cc + f * cc + c];
                }
            }
        }
        cur = sw8;
    }
    (cur, tc, fc)
}

/// Relative position vectors of the local attention: `REL_ROWS` rows of `dim` values, row `r` is the sinusoid of the position `REL_ROWS - 1 - r`
/// (`[sin(pos * inv_i)] ++ [cos(pos * inv_i)]`, `inv_i = exp(-i * ln(10000) / (dim / 2 - 1))`).
pub fn rel_positions(dim: usize) -> Vec<f32> {
    let nt = dim / 2;
    let log_inc = (10000f64).ln() / (nt.saturating_sub(1)).max(1) as f64;
    let mut out = vec![0f32; REL_ROWS * dim];
    for r in 0..REL_ROWS {
        let pos = (REL_ROWS - 1 - r) as f64;
        for i in 0..nt {
            let a = pos * (-(i as f64) * log_inc).exp();
            if plant() == 26 {
                out[r * dim + 2 * i] = a.sin() as f32; // defect 26: interleaved
                out[r * dim + 2 * i + 1] = a.cos() as f32;
            } else {
                out[r * dim + i] = a.sin() as f32;
                out[r * dim + nt + i] = a.cos() as f32;
            }
        }
    }
    out
}

/// Sliding-window attention with the relative term. `q`, `k`, `v`: `t x (heads * d)` (the scales already applied); `rel`: `REL_ROWS x (heads * d)`
/// (the relative position vectors after `attn_k_rel`). Query `ti` sees the keys `ti-window+1 ..= ti`; the key at distance `dist = ti - s`
/// uses `rel` row `REL_ROWS - 1 - dist`; logits `cap * tanh((q.k + q.rel) / cap)`, softmax over the window, weighted sum of `v`.
#[allow(clippy::too_many_arguments)]
pub fn local_attention(q: &[f32], k: &[f32], v: &[f32], rel: &[f32], t: usize, heads: usize, d: usize, window: usize, cap: f32, out: &mut [f32]) {
    let dim = heads * d;
    assert!(q.len() == t * dim && k.len() == t * dim && v.len() == t * dim && out.len() == t * dim && rel.len() == REL_ROWS * dim && window <= WINDOW);
    let p = plant();
    let pw = plant_window();
    let window = if pw == 1 { window + 1 } else { window }; // A27 defect 1: one key too many
    let top = if pw == 2 { WINDOW - 1 } else { REL_ROWS - 1 }; // A27 defect 2: row of the wrong distance
    out.par_chunks_mut(dim).enumerate().for_each(|(ti, o)| {
        let lo = (ti + 1).saturating_sub(window);
        let nk = ti + 1 - lo;
        let mut sc = [0f32; REL_ROWS];
        for h in 0..heads {
            let qh = &q[ti * dim + h * d..ti * dim + (h + 1) * d];
            for j in 0..nk {
                let s = lo + j;
                let dist = ti - s;
                let r = if p == 11 { dist } else { top.saturating_sub(dist) }; // defect 11: reversed
                let ac = dot(qh, &k[s * dim + h * d..s * dim + (h + 1) * d]);
                let bd = dot(qh, &rel[r * dim + h * d..r * dim + (h + 1) * d]);
                let x = ac + bd;
                sc[j] = if p == 10 { x } else { cap * (x / cap).tanh() }; // defect 10: no softcap
            }
            let mx = sc[..nk].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in sc[..nk].iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let oh = &mut o[h * d..(h + 1) * d];
            oh.fill(0.0);
            for j in 0..nk {
                let pj = sc[j] / sum;
                let vh = &v[(lo + j) * dim + h * d..(lo + j) * dim + (h + 1) * d];
                for i in 0..d {
                    oh[i] += pj * vh[i];
                }
            }
        }
    });
}

/// The convolution module between its two linears: `glu_in` is `t x 2c` (the output of `conv_pw1`); GLU (`first half * sigmoid(second half)`),
/// then a causal depthwise convolution with `dw[channel * kernel + tap]`: `y[t] = sum_j dw[j] * g[t + j - (kernel - 1)]` (zeros before 0).
pub fn glu_depthwise(glu_in: &[f32], t: usize, c: usize, dw: &[f32], kernel: usize) -> Vec<f32> {
    assert!(glu_in.len() == t * 2 * c && dw.len() == c * kernel);
    let p = plant();
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut g = vec![0f32; t * c];
    for ti in 0..t {
        for ch in 0..c {
            let (a, b) = (glu_in[ti * 2 * c + ch], glu_in[ti * 2 * c + c + ch]);
            g[ti * c + ch] = if p == 16 { b * sig(a) } else { a * sig(b) }; // defect 16: halves swapped
        }
    }
    // the taps by row, so that one tap is applied to all the channels at once (the same sums in the same order)
    let mut taps = vec![0f32; kernel * c];
    for j in 0..kernel {
        for ch in 0..c {
            taps[j * c + ch] = dw[ch * kernel + j];
        }
    }
    let mut y = vec![0f32; t * c];
    y.par_chunks_mut(c).enumerate().for_each(|(ti, row)| {
        for j in 0..kernel {
            let idx = if p == 15 { ti as isize + j as isize - (kernel / 2) as isize } else { ti as isize + j as isize - (kernel as isize - 1) }; // defect 15: centred
            if idx >= 0 && (idx as usize) < t {
                let tap = if p == 21 { kernel - 1 - j } else { j }; // defect 21: reversed taps
                let (w, x) = (&taps[tap * c..(tap + 1) * c], &g[idx as usize * c..(idx as usize + 1) * c]);
                row.iter_mut().zip(w).zip(x).for_each(|((s, a), b)| *s += a * b);
            }
        }
    });
    y
}

fn ffn_half(m: &G4Mmproj, f: &Ffn, x: &mut [f32], t: usize) {
    let (n, eps) = (m.hp.n_embd, m.hp.eps);
    let mut xn = vec![0f32; t * n];
    rms_rows(x, n, Some(f.norm.as_slice()), eps, &mut xn);
    let mut up = f.up.apply(m, &xn, t, None);
    silu_in_place(&mut up);
    let dn = f.down.apply(m, &up, t, None);
    rms_rows(&dn, n, Some(f.post.as_slice()), eps, &mut xn);
    let rw = if plant() == 17 { 1.0 } else { RESIDUAL_WEIGHT }; // defect 17: full residual
    x.iter_mut().zip(&xn).for_each(|(a, b)| *a += rw * b);
}

fn layer_forward(m: &G4Mmproj, l: &Layer, x: &mut [f32], t: usize, rel_pos: &[f32]) {
    let p = plant();
    let (n, eps, heads, d) = (m.hp.n_embd, m.hp.eps, m.hp.n_head, m.hp.head_dim);
    ffn_half(m, &l.ffn1, x, t);

    // local self-attention
    let mut xn = vec![0f32; t * n];
    rms_rows(x, n, Some(l.attn_pre.as_slice()), eps, &mut xn);
    let mut q = l.q.apply(m, &xn, t, None);
    let mut k = l.k.apply(m, &xn, t, None);
    let v = l.v.apply(m, &xn, t, None);
    let ln2 = std::f32::consts::LN_2;
    let qs = if p == 12 { 1.0 / (d as f32).sqrt() } else { 1.0 / (d as f32).sqrt() / ln2 }; // defect 12: no 1/ln 2
    let ks = if p == 13 { 1.0 } else { (1.0 + std::f32::consts::E).ln() / ln2 }; // defect 13: no key scale
    for row in q.chunks_mut(n) {
        for (i, qv) in row.iter_mut().enumerate() {
            let pd = if p == 14 { 1.0 } else { l.pds[i % d] }; // defect 14: no per-dim scale
            *qv *= qs * pd;
        }
    }
    for row in k.chunks_mut(n) {
        for (i, kv) in row.iter_mut().enumerate() {
            *kv *= ks * l.pdks.as_ref().map_or(1.0, |s| s[i % d]);
        }
    }
    let mut rel = vec![0f32; REL_ROWS * n];
    gemm::linear_bytes(m.bytes(&l.k_rel), l.k_rel.dtype, l.k_rel.rows, l.k_rel.cols, rel_pos, REL_ROWS, None, &mut rel);
    let mut att = vec![0f32; t * n];
    let window = if p == 9 { WINDOW - 1 } else { WINDOW }; // defect 9: one key too few
    local_attention(&q, &k, &v, &rel, t, heads, d, window, SOFTCAP, &mut att);
    let o = l.o.apply(m, &att, t, None);
    rms_rows(&o, n, Some(l.attn_post.as_slice()), eps, &mut xn);
    x.iter_mut().zip(&xn).for_each(|(a, b)| *a += *b);

    // convolution module
    rms_rows(x, n, Some(l.conv_pre.as_slice()), eps, &mut xn);
    let h = l.pw1.apply(m, &xn, t, None);
    let mut y = glu_depthwise(&h, t, n, &l.dw, m.hp.kernel);
    rms_rows(&y, n, Some(l.conv_norm.as_slice()), eps, &mut xn);
    y.copy_from_slice(&xn);
    silu_in_place(&mut y);
    let z = l.pw2.apply(m, &y, t, None);
    x.iter_mut().zip(&z).for_each(|(a, b)| *a += *b);

    ffn_half(m, &l.ffn2, x, t);
    if p != 22 {
        rms_rows(x, n, Some(l.ln2.as_slice()), eps, &mut xn); // defect 22: the block output is not normalised
        x.copy_from_slice(&xn);
    }
}

pub const CANCELLED: &str = "audio encoding cancelled";

/// Encodes the log-mel of one clip (`t x n_mel`) into `tokens x proj_dim` vectors for the text model.
pub fn encode_chunk(m: &G4Mmproj, mel: &[f32], t: usize, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
    let hp = &m.hp;
    if t == 0 || t > n_mel_frames(CHUNK_SAMPLES) || mel.len() != t * hp.n_mel {
        return Err(format!("mel chunk with {} values; expected {} bands x 1 to {} frames", mel.len(), hp.n_mel, n_mel_frames(CHUNK_SAMPLES)));
    }
    let cancelled = || cancel.is_some_and(|c| c());
    let (rows, t2, _) = subsample(&m.sub, mel, t, hp.n_mel);
    let mut x = vec![0f32; t2 * hp.n_embd];
    gemm::linear_bytes(m.bytes(&m.in_proj), m.in_proj.dtype, m.in_proj.rows, m.in_proj.cols, &rows, t2, None, &mut x);
    drop(rows);
    let rel_pos = rel_positions(hp.n_embd);
    for l in &m.layers {
        if cancelled() {
            return Err(CANCELLED.into());
        }
        layer_forward(m, l, &mut x, t2, &rel_pos);
    }
    if cancelled() {
        return Err(CANCELLED.into());
    }
    let mut y = vec![0f32; t2 * hp.out_dim];
    gemm::linear_bytes(m.bytes(&m.out_w), m.out_w.dtype, m.out_w.rows, m.out_w.cols, &x, t2, Some(m.out_b.as_slice()), &mut y);
    if plant() != 19 {
        let mut yn = vec![0f32; y.len()];
        rms_rows(&y, hp.out_dim, None, hp.eps, &mut yn); // defect 19: no norm before the projection
        y = yn;
    }
    let mut emb = vec![0f32; t2 * hp.proj_dim];
    gemm::linear_bytes(m.bytes(&m.emb_w), m.emb_w.dtype, m.emb_w.rows, m.emb_w.cols, &y, t2, None, &mut emb);
    if emb.iter().any(|v| !v.is_finite()) {
        return Err("the audio encoder produced non-finite values".into());
    }
    Ok(emb)
}

/// **Entry point**: 16 kHz mono samples (f32, -1 to 1) of any length up to the request limit, cut into 30 s parts that are encoded one by one
/// (as llama.cpp splits them; the reference model itself only takes 30 s) -> `n_tokens(samples.len()) x proj_dim`.
pub fn encode(m: &G4Mmproj, samples: &[f32], cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
    let t0 = std::time::Instant::now();
    let parts = chunks(samples.len());
    if parts.is_empty() {
        return Err("the audio is too short".into());
    }
    let mut out = Vec::with_capacity(n_tokens(samples.len()) * m.hp.proj_dim);
    for (s, len) in parts {
        let (mel, t) = log_mel(&samples[s..s + len], m.hp.n_mel)?;
        out.extend(encode_chunk(m, &mel, t, cancel)?);
    }
    if std::env::var_os("BURITI_DIAG").is_some() {
        eprintln!("[native] diag gemma4 audio: {} token(s) in {:.2}s", out.len() / m.hp.proj_dim, t0.elapsed().as_secs_f32());
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------------------ prompt

/// The audio of a prompt: the positions that receive vectors, a content key for the KV cache and the clips.
pub struct G4AudioPrompt {
    pub slots: Vec<usize>,
    /// identifies the audio content; 0 is never a valid key
    pub key: u64,
    clips: Vec<AudioClip>,
}

fn audio_key(clips: &[AudioClip]) -> u64 {
    let mut h = Sha256::new();
    h.update(b"g4a");
    for c in clips {
        h.update((c.msg as u64).to_le_bytes());
        h.update((c.samples.len() as u64).to_le_bytes());
        for s in c.samples.iter() {
            h.update(s.to_le_bytes());
        }
    }
    let d = h.finalize();
    u64::from_le_bytes(d[..8].try_into().unwrap()) | 1
}

/// Can these clips be placed in this conversation? (also used by `native::gemma4_mix`)
pub fn check_clips(msgs: &[ChatMsg], clips: &[AudioClip]) -> Result<(), String> {
    if clips.is_empty() {
        return Err("no audio to process".into());
    }
    if clips.iter().any(|c| c.samples.is_empty()) {
        return Err("the audio is empty".into());
    }
    if clips.iter().any(|c| n_tokens(c.samples.len()) == 0) {
        return Err("the audio is too short".into());
    }
    let total = clips.iter().fold(0usize, |a, c| a.saturating_add(c.samples.len()));
    if total > MAX_AUDIO_SAMPLES {
        return Err("the audio is longer than 30 minutes".into());
    }
    if clips.iter().any(|c| msgs.get(c.msg).is_none_or(|m| m.role != "user")) {
        return Err("the audio does not point to a user message".into());
    }
    Ok(())
}

/// Chat prompt with audio. The model card asks for the audio AFTER the text of its message, so the marker is appended to the text, unless
/// `media_order` marked another place (`/v1`: where it was written). In the prompt every clip becomes `<|audio>` + one `<|audio|>` per token + `<audio|>`; the engine replaces the vectors of the middle ids.
pub fn build_chat_prompt(tok: &Tokenizer, msgs: &[ChatMsg], clips: &[AudioClip]) -> Result<(Vec<u32>, G4AudioPrompt), String> {
    let [begin, audio, end] = tok.gemma4_audio_marks().ok_or("this text model has no audio format (only Gemma 4)")?;
    check_clips(msgs, clips)?;
    let mut order = clips.to_vec();
    order.sort_by_key(|c| c.msg); // the k-th marker of the prompt is the k-th clip in message order
    let early = plant() == 23; // defect 23: the audio before the text
    let clean: Vec<ChatMsg> = msgs
        .iter()
        .enumerate()
        .map(|(i, msg)| {
            let n = order.iter().filter(|c| c.msg == i).count();
            ChatMsg { role: msg.role.clone(), content: place(&msg.content, n, IMAGE_MARKER, if early { Usual::Before } else { Usual::After }) }
        })
        .collect();
    let expand = |k: usize| -> Vec<u32> {
        let Some(c) = order.get(k) else { return Vec::new() };
        let mut ids = vec![begin];
        ids.extend(std::iter::repeat_n(audio, n_tokens(c.samples.len())));
        ids.push(end);
        ids
    };
    let ids = tok.chat_prompt_images(&clean, Some(&expand));
    let want: usize = order.iter().map(|c| n_tokens(c.samples.len())).sum();
    let slots: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == audio).map(|(i, _)| i).collect();
    if slots.len() != want {
        return Err(format!("the prompt has {} audio positions, expected {want}", slots.len()));
    }
    let key = audio_key(&order);
    Ok((ids, G4AudioPrompt { slots, key, clips: order }))
}

impl G4AudioPrompt {
    /// Embeddings of all audio positions (`slots.len() x proj_dim`), in the order of the positions. Runs the tower (seconds per 30 s on a
    /// small CPU), so call it only when an audio position has to be computed.
    pub fn embeddings(&self, m: &G4Mmproj, cancel: Option<&(dyn Fn() -> bool + Sync)>) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(self.slots.len() * m.hp.proj_dim);
        for c in &self.clips {
            out.extend(encode(m, &c.samples, cancel)?);
        }
        if out.len() != self.slots.len() * m.hp.proj_dim {
            return Err("the audio encoder returned an unexpected number of vectors".into());
        }
        Ok(out)
    }
}

/// English name of a two-letter language code for the transcription prompt of the model card (the code itself when unknown).
pub fn language_name(code: &str) -> &str {
    match code {
        "en" => "English",
        "pt" => "Portuguese",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "it" => "Italian",
        "nl" => "Dutch",
        "ja" => "Japanese",
        "ko" => "Korean",
        "zh" => "Chinese",
        "ru" => "Russian",
        "hi" => "Hindi",
        "ar" => "Arabic",
        "tr" => "Turkish",
        "pl" => "Polish",
        "uk" => "Ukrainian",
        "sv" => "Swedish",
        "id" => "Indonesian",
        "vi" => "Vietnamese",
        "th" => "Thai",
        other => other,
    }
}

/// The speech recognition prompt of the model card (`language`: two-letter code; `None` asks for the transcription without naming one).
pub fn asr_prompt(language: Option<&str>) -> String {
    let rules = "Only output the transcription, with no newlines.\nWhen transcribing numbers, write the digits, i.e. write 1.7 and not one point seven, and write 3 instead of three.";
    match language {
        Some(l) => {
            let name = language_name(l);
            format!("Transcribe the following speech segment in {name} into {name} text.\n\n{rules}")
        }
        None => format!("Transcribe the following speech segment.\n\n{rules}"),
    }
}

/// What the interface may offer for this tower: 30 s per clip, at most 750 tokens each (an upper bound: shorter clips take fewer).
pub fn caps(_m: &G4Mmproj) -> crate::audio::AudioCaps {
    crate::audio::AudioCaps { chunk_seconds: 30, tokens_per_chunk: MAX_TOKENS_PER_CLIP as u32, languages: Vec::new() }
}

/// The audio tower in `<model name without .gguf>.mmproj.gguf` (the file that also holds the vision tower), when the text model is a Gemma 4
/// with audio marks and the width matches. Any problem leaves the model as text only, with a note on the console.
pub fn load(model_path: &Path, tok: &Tokenizer, n_embd: usize) -> Option<G4Mmproj> {
    tok.gemma4_audio_marks()?;
    let stem = model_path.file_stem()?.to_string_lossy().into_owned();
    let p = model_path.with_file_name(format!("{stem}.mmproj.gguf"));
    if !p.is_file() {
        return None;
    }
    match G4Mmproj::open(&p) {
        Ok(m) if m.hp.proj_dim == n_embd => Some(m),
        Ok(_) => {
            eprintln!("[native] audio mmproj ignored: its projection does not match the model ({})", p.display());
            None
        }
        Err(e) => {
            eprintln!("[native] audio mmproj ignored ({}): {e}", p.display());
            None
        }
    }
}

/// Chat with attached audio on a Gemma 4 (like `generate_audio` of Voxtral). `asr = Some(language)`: a transcription request, the card's prompt.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate(
    model: &crate::native::model::Model,
    am: &G4Mmproj,
    gpu: Option<&crate::native::Gpu>,
    sess: &mut crate::native::model::Session,
    req: &crate::engine::ChatRequest,
    asr: Option<&Option<String>>,
    tx: &tokio::sync::mpsc::Sender<axum::body::Bytes>,
    constraint: Option<crate::grammar::Constraint>,
) {
    use crate::native::{run, sse_error, Kind, Media, Sampling, Stops};
    let ctx = sess.ctx();
    let max_new = (req.max_tokens.unwrap_or(1024) as usize).clamp(1, ctx / 2);
    let sampling = Sampling { temperature: req.temperature.unwrap_or(0.7).clamp(0.0, 2.0), top_k: 20, top_p: 0.8, min_p: 0.0, repeat_penalty: 1.05, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
        .with(&req.sampling);
    let clips: Vec<AudioClip> = req.audios.iter().map(|a| AudioClip { msg: a.msg, samples: a.samples.as_slice().into() }).collect();
    let built = match (asr, clips.first()) {
        (Some(language), Some(c)) => {
            let msgs = vec![ChatMsg { role: "user".into(), content: asr_prompt(language.as_deref()) }];
            build_chat_prompt(&model.tok, &msgs, &[AudioClip { msg: 0, samples: Arc::clone(&c.samples) }])
        }
        _ => build_chat_prompt(&model.tok, &req.messages, &clips),
    };
    match built {
        Ok((prompt, ap)) if prompt.len() + max_new < ctx => {
            run(model, sess, prompt, max_new, sampling, &Stops { texts: &req.stop, ids: &[], suffix: None }, Kind::Chat, tx, Some(Media::G4Audio(&ap, am)), gpu, constraint);
        }
        Ok((prompt, _)) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_ctx_short", &[], "The message is too large for the configured context.", Some("length"), Some((prompt.len(), 0))));
        }
        Err(e) => {
            let _ = tx.blocking_send(sse_error(Kind::Chat, "err_audio_invalid", &[], &format!("invalid audio: {e}"), Some("stop"), Some((0, 0))));
        }
    }
}
