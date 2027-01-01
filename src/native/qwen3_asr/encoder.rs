//! The audio encoder of Qwen3-ASR and its projector (`clip.audio.projector_type = "qwen3a"`), from the `mmproj` GGUF.
//!
//! References, both read as text and rewritten here: `mtmd_graph_qwen3a` of llama.cpp b13683 (`tools/mtmd/models/qwen3a.cpp`,
//! `build_vit` of `mtmd-graph.cpp`, tensor names of `mtmd-model.cpp`; MIT) and `Qwen3ASRAudioEncoder` of
//! `qwen_asr/core/transformers_backend/modeling_qwen3_asr.py` (QwenLM/Qwen3-ASR, Apache 2.0, commit
//! 7c6daf77a2421100f5fb066495372c00129d39ff).
//!
//! The spectrogram goes in chunks of 1 s (100 frames, the last one completed with zeros) through three 3x3 convolutions of
//! stride 2 over (band, time), each followed by GELU; the 16 bands of the 480 channels become one vector per time step (13 per
//! chunk), a linear layer, the first 13 rows of the position table (they start again in every chunk). The steps that only saw
//! the completion are dropped. Then a pre-norm transformer in windows of 8 s, a final norm and two linear layers with GELU.
//!
//! The windows: the reference passes them only to flash attention 2; its other attention code gets no mask and attends over the
//! whole clip. llama.cpp and the configuration (`n_window_infer`) use the windows, and so does this file.

use std::path::Path;

use rayon::prelude::*;

use super::{mel::Mel, plant};
use crate::native::{
    audio::{
        encoder::gelu_erf,
        mmproj::{get_u, mat, mat_raw, vec_f32, Layer, Linear, Mat, Norm},
    },
    gguf::{Gguf, Value},
    vision::{gemm, ops},
};

/// Frames of one chunk of the convolutions (`2 * n_window` of `config.json`) and the vectors it becomes.
pub const CHUNK: usize = 100;
pub const CHUNK_TOKENS: usize = 13;
/// Frames that attend to each other (`n_window_infer`).
pub const WINDOW: usize = 800;

#[derive(Debug, Clone)]
pub struct Hparams {
    pub n_mel: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_head: usize,
    /// width of the vectors handed to the text model
    pub out: usize,
    pub eps: f32,
    /// channels of the convolutions
    pub channels: usize,
}

pub struct Projector {
    gguf: Gguf,
    pub hp: Hparams,
    /// each convolution as a matrix `channels x (inputs * 9)`, columns in the order (input channel, band, time)
    conv: [Linear; 3],
    conv_out: Linear,
    /// `CHUNK_TOKENS` rows or more
    pos: Vec<f32>,
    layers: Vec<Layer>,
    post_ln: Norm,
    mm1: Linear,
    mm2: Linear,
}

/// Size after a convolution of kernel 3, stride 2 and padding 1.
fn halved(n: usize) -> usize {
    n.div_ceil(2)
}

/// Vectors that `frames` frames become (`qwen3a_tokens_for_frames`, `_get_feat_extract_output_lengths`).
pub fn tokens_for(frames: usize) -> usize {
    frames / CHUNK * CHUNK_TOKENS + halved(halved(halved(frames % CHUNK)))
}

fn hparams(g: &Gguf) -> Result<Hparams, String> {
    let text = |k: &str| g.meta.get(k).and_then(Value::as_str);
    if text("general.architecture") != Some("clip") || g.meta.get("clip.has_audio_encoder").and_then(Value::as_bool) != Some(true) {
        return Err("not an audio projector file".into());
    }
    let kind = text("clip.audio.projector_type").or_else(|| text("clip.projector_type")).unwrap_or("?");
    if kind != "qwen3a" {
        return Err(format!("audio projector '{kind}' is not the one of Qwen3-ASR ('qwen3a')"));
    }
    let channels = g.tensors.get("a.conv2d.1.weight").and_then(|t| t.dims.get(3).copied()).ok_or("missing or invalid tensor in the audio mmproj: a.conv2d.1.weight")?;
    let hp = Hparams {
        n_mel: get_u(g, "clip.audio.num_mel_bins")?,
        n_embd: get_u(g, "clip.audio.embedding_length")?,
        n_ff: get_u(g, "clip.audio.feed_forward_length")?,
        n_layer: get_u(g, "clip.audio.block_count")?,
        n_head: get_u(g, "clip.audio.attention.head_count")?,
        out: get_u(g, "clip.audio.projection_dim")?,
        eps: g.f64("clip.audio.attention.layer_norm_epsilon").ok_or("missing metadata in the audio mmproj: clip.audio.attention.layer_norm_epsilon")? as f32,
        channels,
    };
    let ok = (1..=256).contains(&hp.n_mel)
        && (1..=4096).contains(&hp.n_embd)
        && (1..=32768).contains(&hp.n_ff)
        && (1..=128).contains(&hp.n_layer)
        && (1..=128).contains(&hp.n_head)
        && hp.n_embd % hp.n_head == 0
        && (1..=32768).contains(&hp.out)
        && (1..=4096).contains(&hp.channels)
        && hp.eps > 0.0
        && hp.eps < 1.0;
    if !ok {
        return Err("invalid or out-of-range audio encoder hyperparameters".into());
    }
    Ok(hp)
}

impl Projector {
    pub fn open(path: &Path) -> Result<Projector, String> {
        Projector::from_gguf(Gguf::open_weights(path)?)
    }

    pub fn from_gguf(g: Gguf) -> Result<Projector, String> {
        let hp = hparams(&g)?;
        let (n, c) = (hp.n_embd, hp.channels);
        let bias = |name: &str, len: usize| vec_f32(&g, &format!("{name}.bias"), len).map(Some);
        let lin = |name: &str, rows: usize, cols: usize| -> Result<Linear, String> { Ok(Linear { w: mat(&g, &format!("{name}.weight"), rows, cols)?, b: bias(name, rows)? }) };
        let norm = |name: &str| -> Result<Norm, String> { Ok(Norm { w: vec_f32(&g, &format!("{name}.weight"), n)?, b: vec_f32(&g, &format!("{name}.bias"), n)? }) };
        let conv = |i: usize, inputs: usize| -> Result<Linear, String> {
            let name = format!("a.conv2d.{i}");
            Ok(Linear { w: mat_raw(&g, &format!("{name}.weight"), &[3, 3, inputs, c], c, inputs * 9)?, b: bias(&name, c)? })
        };
        let conv = [conv(1, 1)?, conv(2, c)?, conv(3, c)?];
        let bands = halved(halved(halved(hp.n_mel)));
        let conv_out = Linear { w: mat(&g, "a.conv_out.weight", n, c * bands)?, b: None };
        let rows = g.tensors.get("a.position_embd.weight").and_then(|t| t.dims.get(1).copied()).filter(|r| (CHUNK_TOKENS..=1 << 16).contains(r)).ok_or("missing or invalid tensor in the audio mmproj: a.position_embd.weight")?;
        let pos = vec_f32(&g, "a.position_embd.weight", n * rows)?;
        let layers = (0..hp.n_layer)
            .map(|i| {
                let t = |s: &str| format!("a.blk.{i}.{s}");
                Ok(Layer {
                    ln1: norm(&t("ln1"))?,
                    q: lin(&t("attn_q"), n, n)?,
                    k: lin(&t("attn_k"), n, n)?,
                    v: lin(&t("attn_v"), n, n)?,
                    o: lin(&t("attn_out"), n, n)?,
                    ln2: norm(&t("ln2"))?,
                    up: lin(&t("ffn_up"), hp.n_ff, n)?,
                    down: lin(&t("ffn_down"), n, hp.n_ff)?,
                })
            })
            .collect::<Result<Vec<Layer>, String>>()?;
        let (post_ln, mm1, mm2) = (norm("a.post_ln")?, lin("mm.a.mlp.1", n, n)?, lin("mm.a.mlp.2", hp.out, n)?);
        Ok(Projector { gguf: g, hp, conv, conv_out, pos, layers, post_ln, mm1, mm2 })
    }

    /// Bytes of a matrix (its range was checked when it was read).
    fn bytes(&self, m: &Mat) -> &[u8] {
        let (be, bb) = m.dtype.block();
        &self.gguf.mmap[m.off..m.off + m.rows * (m.cols / be * bb)]
    }

    /// `W x + b` on the `n` rows of `x`.
    fn linear(&self, l: &Linear, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n * l.w.rows];
        gemm::linear_bytes(self.bytes(&l.w), l.w.dtype, l.w.rows, l.w.cols, x, n, l.b.as_deref(), &mut out);
        out
    }

    fn norm(&self, nm: &Norm, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; x.len()];
        ops::layer_norm(x, self.hp.n_embd, &nm.w, &nm.b, self.hp.eps, &mut out);
        out
    }

    /// The vectors of one chunk of `len` frames that starts at frame `from`.
    fn stem(&self, mel: &Mel, from: usize, len: usize) -> Vec<f32> {
        let (mut h, mut w, mut c) = (self.hp.n_mel, CHUNK, 1);
        // `x[(band * w + time) * c + channel]`
        let mut x = vec![0f32; h * w];
        for (m, row) in x.chunks_exact_mut(w).enumerate() {
            row[..len].copy_from_slice(&mel.data[m * mel.n + from..m * mel.n + from + len]);
        }
        for conv in &self.conv {
            let (oh, ow) = (halved(h), halved(w));
            let mut cols = vec![0f32; oh * ow * c * 9];
            cols.par_chunks_mut(c * 9).enumerate().for_each(|(p, col)| {
                let (y, z) = (p / ow * 2, p % ow * 2);
                for k in 0..9 {
                    // one row and one column of zeros around the input
                    let (yy, zz) = (y + k / 3, z + k % 3);
                    if (1..=h).contains(&yy) && (1..=w).contains(&zz) {
                        let src = &x[((yy - 1) * w + zz - 1) * c..][..c];
                        let slot = if plant(4) { k % 3 * 3 + k / 3 } else { k };
                        for (i, v) in src.iter().enumerate() {
                            col[i * 9 + slot] = *v;
                        }
                    }
                }
            });
            x = self.linear(conv, &cols, oh * ow);
            gelu(&mut x);
            (h, w, c) = (oh, ow, conv.w.rows);
        }
        // one row per time step: all bands of channel 0, then of channel 1...
        let mut rows = vec![0f32; w * c * h];
        for (t, row) in rows.chunks_exact_mut(c * h).enumerate() {
            for band in 0..h {
                for i in 0..c {
                    let slot = if plant(5) { band * c + i } else { i * h + band };
                    row[slot] = x[(band * w + t) * c + i];
                }
            }
        }
        let mut out = self.linear(&self.conv_out, &rows, w);
        let first = if plant(6) { from / CHUNK * CHUNK_TOKENS * self.hp.n_embd % (self.pos.len() - out.len() + 1) } else { 0 };
        out.iter_mut().zip(&self.pos[first..]).for_each(|(a, b)| *a += b);
        let kept = if plant(7) { w } else { tokens_for(len) };
        out.truncate(kept * self.hp.n_embd);
        out
    }

    /// The transformer over the vectors of one window.
    fn blocks(&self, mut x: Vec<f32>, cancel: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let hp = &self.hp;
        let n = x.len() / hp.n_embd;
        let head = hp.n_embd / hp.n_head;
        let scale = 1.0 / (head as f32).sqrt();
        let mut att = vec![0f32; x.len()];
        for l in &self.layers {
            if cancel() {
                return Err(super::cancelled());
            }
            let y = self.norm(&l.ln1, &x);
            let (q, k, v) = (self.linear(&l.q, &y, n), self.linear(&l.k, &y, n), self.linear(&l.v, &y, n));
            gemm::attention(&q, &k, &v, n, hp.n_head, head, scale, &mut att);
            x.iter_mut().zip(self.linear(&l.o, &att, n)).for_each(|(a, b)| *a += b);
            let mut y = self.linear(&l.up, &self.norm(&l.ln2, &x), n);
            gelu(&mut y);
            x.iter_mut().zip(self.linear(&l.down, &y, n)).for_each(|(a, b)| *a += b);
        }
        Ok(x)
    }

    /// The vectors of a clip, `tokens_for(mel.n)` rows of `hp.out` values.
    pub fn encode(&self, mel: &Mel, cancel: &dyn Fn() -> bool) -> Result<Vec<f32>, String> {
        let window = if plant(8) { mel.n.max(1) } else { WINDOW };
        let mut out = Vec::with_capacity(tokens_for(mel.n) * self.hp.out);
        for from in (0..mel.n).step_by(window) {
            let end = (from + window).min(mel.n);
            let mut x = Vec::new();
            for at in (from..end).step_by(CHUNK) {
                if cancel() {
                    return Err(super::cancelled());
                }
                x.extend(self.stem(mel, at, CHUNK.min(end - at)));
            }
            let mut x = self.blocks(x, cancel)?;
            if !plant(10) {
                x = self.norm(&self.post_ln, &x);
            }
            let n = x.len() / self.hp.n_embd;
            let mut y = self.linear(&self.mm1, &x, n);
            gelu(&mut y);
            out.extend(self.linear(&self.mm2, &y, n));
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("the audio encoder produced non-finite values".into());
        }
        Ok(out)
    }
}

fn gelu(x: &mut [f32]) {
    if plant(9) {
        return ops::gelu(x, ops::GeluMode::Exact); // the tanh form
    }
    x.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|v| *v = gelu_erf(*v)));
}
