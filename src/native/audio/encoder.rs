//! Voxtral audio encoder (Whisper encoder) and projector in f32, in the order of llama.cpp b12606
//! (`tools/mtmd/models/whisper-enc.cpp` + `mtmd_graph::build_vit`; read as text). (D100)
//!
//! One 30 s chunk: log-mel `n_mel × 3000` → convolution (k=3, pad 1) + GELU(erf) → convolution (k=3, stride 2, pad 1) +
//! GELU(erf) → learned positions (1500) → transformer layers (LayerNorm, bidirectional attention scaled by 1/√d_head,
//! LayerNorm, GELU(erf) MLP) → average pool of 2 frames → final LayerNorm → `stack` frames joined → linear, GELU(erf),
//! linear. Output: one vector of the text model's size per audio token.
//!
//! The kernels are the f32 ones of the vision tower (`native/vision/ops.rs`): deterministic whatever the thread count.

use rayon::prelude::*;

use super::{
    mel::{self, MelBug, CHUNK_FRAMES},
    mmproj::{AudioMmproj, Linear},
};
use crate::native::vision::{gemm, ops};

/// How the encoder frames become audio tokens. The two references disagree (D100).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pooling {
    /// llama.cpp b12606: average pool of 2 frames, then groups of `stack` with ggml's `GGML_PAD` row count
    /// (187 tokens per 30 s chunk; the last two pooled frames are dropped)
    #[default]
    LlamaCpp,
    /// Hugging Face `transformers`: no pooling (375 tokens per 30 s chunk)
    HuggingFace,
}

/// Defects the tests plant on purpose (`Bug::None` in production).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bug {
    #[default]
    None,
    /// attention scaled by 1/d instead of 1/√d
    WrongAttnScale,
    NoPositionEmbedding,
    /// tanh GELU instead of the erf one
    TanhGelu,
    /// convolution columns read as (kernel position, channel)
    ConvAxesSwapped,
    /// max pool instead of average pool
    MaxPool,
    /// `ceil` for the stacked rows instead of ggml's bit arithmetic
    CeilRows,
    /// LayerNorm without its bias
    NoNormBias,
}

#[derive(Clone, Copy, Default)]
pub struct EncodeOpts<'a> {
    pub pooling: Pooling,
    pub bug: Bug,
    /// checked between layers: encoding a chunk takes many seconds on a CPU
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
}

pub const CANCELLED: &str = "audio encoding cancelled";

/// Rows of the projector input for `values` encoder outputs in groups of `stride`.
pub fn stacked_rows(values: usize, stride: usize, pooling: Pooling) -> usize {
    match pooling {
        // GGML_PAD(x, n) = (x + n - 1) & ~(n - 1): only a real round-up when n is a power of two, and the real stride
        // (1280 × 4) is not one. The graph then keeps `padded / stride` rows.
        Pooling::LlamaCpp => ((values + stride - 1) & !(stride - 1)) / stride,
        Pooling::HuggingFace => values.div_ceil(stride),
    }
}

/// Audio tokens that one 30 s chunk produces.
pub fn tokens_per_chunk(m: &AudioMmproj, pooling: Pooling) -> usize {
    let positions = CHUNK_FRAMES.div_ceil(2);
    let frames = match pooling {
        Pooling::LlamaCpp => positions / 2,
        Pooling::HuggingFace => positions,
    };
    stacked_rows(frames * m.hp.n_embd, m.hp.n_embd * m.hp.stack, pooling)
}

/// `0.5·x·(1 + erf(x/√2))`, with `erfc` from Abramowitz & Stegun 7.1.26 (error below 1.5e-7).
#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    let a = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let erfc = poly * (-a * a).exp(); // erfc(|x|/√2)
    if x >= 0.0 {
        x * (1.0 - 0.5 * erfc)
    } else {
        0.5 * x * erfc
    }
}

fn gelu(x: &mut [f32], bug: Bug) {
    if bug == Bug::TanhGelu {
        return ops::gelu(x, ops::GeluMode::Exact);
    }
    x.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
}

fn linear(m: &AudioMmproj, l: &Linear, x: &[f32], n: usize, out: &mut [f32]) {
    gemm::linear_bytes(m.bytes(&l.w), l.w.dtype, l.w.rows, l.w.cols, x, n, l.b.as_deref(), out);
}

/// 1D convolution with kernel 3 and padding 1. `x` is planar (`channels × len`); the result is `out_len × out_channels`
/// (time-major, what the transformer wants).
fn conv(m: &AudioMmproj, l: &Linear, x: &[f32], channels: usize, len: usize, stride: usize, bug: Bug) -> (Vec<f32>, usize) {
    let out_len = (len - 1) / stride + 1; // (len + 2 - 3) / stride + 1
    let k = channels * 3;
    let mut cols = vec![0f32; out_len * k];
    cols.par_chunks_mut(k).enumerate().for_each(|(t, col)| {
        for c in 0..channels {
            for j in 0..3 {
                let pos = (t * stride + j).wrapping_sub(1);
                let v = if pos < len { x[c * len + pos] } else { 0.0 };
                let at = if bug == Bug::ConvAxesSwapped { j * channels + c } else { c * 3 + j };
                col[at] = v;
            }
        }
    });
    let mut out = vec![0f32; out_len * l.w.rows];
    linear(m, l, &cols, out_len, &mut out);
    (out, out_len)
}

/// Encodes one mel chunk (`n_mel × n_frames`, planar) into `tokens × proj_dim`.
pub fn encode_chunk(m: &AudioMmproj, mel: &[f32], n_frames: usize, opts: EncodeOpts) -> Result<Vec<f32>, String> {
    let hp = &m.hp;
    let (n, d) = (hp.n_embd, hp.proj_dim);
    if n_frames < 4 || n_frames > CHUNK_FRAMES || mel.len() != hp.n_mel * n_frames {
        return Err(format!("mel chunk with {} values; expected {} bands × up to {CHUNK_FRAMES} frames", mel.len(), hp.n_mel));
    }
    let cancelled = || opts.cancel.is_some_and(|c| c());
    let bias_off = vec![0f32; n];
    let norm = |x: &[f32], nm: &super::mmproj::Norm, out: &mut [f32]| {
        let b = if opts.bug == Bug::NoNormBias { &bias_off } else { &nm.b };
        ops::layer_norm(x, n, &nm.w, b, hp.eps, out);
    };

    // convolution stem
    let (mut h, len1) = conv(m, &m.conv1, mel, hp.n_mel, n_frames, 1, opts.bug);
    gelu(&mut h, opts.bug);
    // the second convolution takes planar input
    let mut planar = vec![0f32; n * len1];
    planar.par_chunks_mut(len1).enumerate().for_each(|(c, row)| {
        for (t, v) in row.iter_mut().enumerate() {
            *v = h[t * n + c];
        }
    });
    let (mut x, np) = conv(m, &m.conv2, &planar, n, len1, 2, opts.bug);
    drop((h, planar));
    gelu(&mut x, opts.bug);

    if opts.bug != Bug::NoPositionEmbedding {
        for (a, b) in x.iter_mut().zip(&m.pos[..np * n]) {
            *a += *b;
        }
    }

    let head = n / hp.n_head;
    let scale = if opts.bug == Bug::WrongAttnScale { 1.0 / head as f32 } else { 1.0 / (head as f32).sqrt() };
    let mut normed = vec![0f32; np * n];
    let mut q = vec![0f32; np * n];
    let mut k = vec![0f32; np * n];
    let mut v = vec![0f32; np * n];
    let mut att = vec![0f32; np * n];
    let mut out = vec![0f32; np * n];
    let mut up = vec![0f32; np * hp.n_ff];
    for l in &m.layers {
        if cancelled() {
            return Err(CANCELLED.into());
        }
        norm(&x, &l.ln1, &mut normed);
        linear(m, &l.q, &normed, np, &mut q);
        linear(m, &l.k, &normed, np, &mut k);
        linear(m, &l.v, &normed, np, &mut v);
        gemm::attention(&q, &k, &v, np, hp.n_head, head, scale, &mut att);
        linear(m, &l.o, &att, np, &mut out);
        x.iter_mut().zip(&out).for_each(|(a, b)| *a += *b);
        norm(&x, &l.ln2, &mut normed);
        linear(m, &l.up, &normed, np, &mut up);
        gelu(&mut up, opts.bug);
        linear(m, &l.down, &up, np, &mut out);
        x.iter_mut().zip(&out).for_each(|(a, b)| *a += *b);
    }
    if cancelled() {
        return Err(CANCELLED.into());
    }

    // average pool of two frames (llama.cpp), then the final norm
    let (mut y, frames) = match opts.pooling {
        Pooling::LlamaCpp => {
            let half = np / 2;
            let mut p = vec![0f32; half * n];
            for t in 0..half {
                for c in 0..n {
                    let (a, b) = (x[2 * t * n + c], x[(2 * t + 1) * n + c]);
                    p[t * n + c] = if opts.bug == Bug::MaxPool { a.max(b) } else { (a + b) * 0.5 };
                }
            }
            (p, half)
        }
        Pooling::HuggingFace => (x, np),
    };
    if frames == 0 {
        return Err("mel chunk too short".into());
    }
    let mut normed = vec![0f32; frames * n];
    norm(&y, &m.post_ln, &mut normed);

    // join `stack` consecutive frames into one projector input
    let stride = n * hp.stack;
    let rows = stacked_rows(frames * n, stride, if opts.bug == Bug::CeilRows { Pooling::HuggingFace } else { opts.pooling });
    if rows == 0 {
        return Err("mel chunk too short".into());
    }
    y = normed;
    y.resize(rows * stride, 0.0); // drops the frames ggml drops, or completes the last group with zeros
    let mut mid = vec![0f32; rows * d];
    linear(m, &m.mm1, &y, rows, &mut mid);
    gelu(&mut mid, opts.bug);
    let mut emb = vec![0f32; rows * d];
    linear(m, &m.mm2, &mid, rows, &mut emb);
    if emb.iter().any(|v| !v.is_finite()) {
        return Err("the audio encoder produced non-finite values".into());
    }
    Ok(emb)
}

/// **Entry point**: 16 kHz mono samples (f32, -1 to 1) → `audio tokens × proj_dim` embeddings, chunk by chunk.
pub fn encode(m: &AudioMmproj, samples: &[f32], opts: EncodeOpts) -> Result<Vec<f32>, String> {
    let t0 = std::time::Instant::now();
    let mel = mel::log_mel(samples, m.hp.n_mel, MelBug::None)?;
    let t_mel = t0.elapsed().as_secs_f32();
    let mut out = Vec::with_capacity(mel.chunks.len() * tokens_per_chunk(m, opts.pooling) * m.hp.proj_dim);
    for chunk in &mel.chunks {
        out.extend(encode_chunk(m, chunk, CHUNK_FRAMES, opts)?);
    }
    if std::env::var_os("BURITI_DIAG").is_some() {
        eprintln!("[native] diag audio: {} chunk(s), mel {t_mel:.2}s, encoder {:.2}s", mel.chunks.len(), t0.elapsed().as_secs_f32() - t_mel);
    }
    Ok(out)
}
