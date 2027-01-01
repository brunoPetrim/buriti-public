//! The umT5-XXL **text encoder** of Wan 2.2 in the own engine (item 68 of the 0.8.7 plan, agent w1).
//!
//! Structure (Wan2.2 `wan/modules/t5.py`, `umt5_xxl`; llama.cpp `t5encoder`; HF `UMT5EncoderModel`): 24 blocks, d_model 4096, 64 heads of
//! 64, gated-GELU (tanh) feed forward `down(gelu(gate x) * up x)` without biases, T5 RMS norm (eps 1e-6, no mean, no bias), pre-norm
//! residual blocks, NO `1/sqrt(d)` scaling of the attention scores, and **a relative position bias in EVERY layer** (umT5; T5 v1.1
//! shares the one of layer 0): 32 buckets x 64 heads per layer, bidirectional (16 buckets per sign, exact below 8, log spaced up to a
//! distance of 128). The output is the final-norm hidden state of every token. Wan zero-pads it to 512 tokens.
//!
//! Tensor names are the llama.cpp ones (`enc.blk.N.attn_norm`, `attn_q/k/v/o`, `attn_rel_b`, `ffn_norm`, `ffn_gate/up/down`,
//! `enc.output_norm`, `token_embd`), architecture `t5encoder`: this is what the community GGUF of city96 declares (model card: "t5encoder").
//! NOT verified against the real file (never downloaded in this round): the names come from llama.cpp `llama-arch.cpp`; if the file differs
//! the loader fails with "missing tensor: <name>" and nothing else breaks.
//!
//! Not implemented, on purpose: the `ftfy` text repair of `basic_clean` (only the HTML unescape and the whitespace collapse), and the
//! `.pth` checkpoint of the Wan repos (a pickle: executing it is code execution; the GGUF is the only source).

#![allow(dead_code)] // wired by the video pipeline (agent w4)

use rayon::prelude::*;

use super::super::{load_tensor, load_vec, matmat_mm, rmsnorm, Tensor};
use super::unigram::Unigram;
use crate::native::{
    gguf::{Gguf, Value},
    quant::{dequant_row, dot_f32},
    vmath::gelu_mul,
};

/// Wan pads (and truncates) the prompt to this many tokens.
pub const TEXT_LEN: usize = 512;
/// Largest distance with its own bucket (T5 `max_distance`; llama.cpp hard-codes the same).
const MAX_DIST: f32 = 128.0;
/// Default number of relative buckets of umT5.
const DEFAULT_BUCKETS: usize = 32;

// ------------------------------------------------------------------ planted defects (tests only)

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// `BURITI_PLANT_A23_UMT5=<n>` (or the test-side atomic) turns defect `n` on. Always false in the program.
#[cfg(test)]
fn planted(id: u32) -> bool {
    use std::sync::atomic::Ordering;
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A23_UMT5").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

// ------------------------------------------------------------------ the model

#[derive(Clone, Debug)]
pub struct Umt5Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_buckets: usize,
    pub eps: f32,
}

struct Layer {
    attn_norm: Vec<f32>,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    /// `[bucket][head]` (bucket-major, the 64 heads of one bucket are contiguous)
    rel_b: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

pub struct Umt5 {
    pub cfg: Umt5Config,
    g: Gguf,
    tok: Unigram,
    embd: Tensor,
    out_norm: Vec<f32>,
    layers: Vec<Layer>,
}

fn meta_u64(g: &Gguf, k: &str) -> Option<u64> {
    g.meta.get(k).and_then(Value::as_u64)
}

/// True when the GGUF is an encoder-only T5 family file this module runs.
pub fn supports(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(Value::as_str) == Some("t5encoder")
        && g.meta.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("t5")
}

impl Umt5 {
    pub fn load(path: &std::path::Path, repack: bool) -> Result<Umt5, String> {
        Umt5::from_gguf(Gguf::open_weights(path)?, repack)
    }

    pub fn from_gguf(g: Gguf, repack: bool) -> Result<Umt5, String> {
        if !supports(&g) {
            return Err("not a t5encoder GGUF with a SentencePiece (t5) tokenizer".to_string());
        }
        let u = |k: &str| meta_u64(&g, &format!("t5encoder.{k}")).ok_or_else(|| format!("missing metadata: t5encoder.{k}"));
        let n_layer = u("block_count")? as usize;
        let n_embd = u("embedding_length")? as usize;
        let n_ff = u("feed_forward_length")? as usize;
        let n_head = u("attention.head_count")? as usize;
        let head_dim = meta_u64(&g, "t5encoder.attention.key_length").map(|v| v as usize).unwrap_or(if n_head > 0 { n_embd / n_head } else { 0 });
        let n_buckets = meta_u64(&g, "t5encoder.attention.relative_buckets_count").map(|v| v as usize).unwrap_or(DEFAULT_BUCKETS);
        let eps = g.f64("t5encoder.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        if n_layer == 0 || n_embd == 0 || n_ff == 0 || n_head == 0 || head_dim == 0 || n_buckets < 4 || n_buckets % 2 != 0 {
            return Err("inconsistent hyperparameters in the model".to_string());
        }
        let tok = Unigram::from_gguf(&g)?;
        let embd = load_tensor(&g, "token_embd.weight")?;
        if embd.cols != n_embd || embd.rows < tok.vocab_size() {
            return Err(format!("token_embd.weight has {} x {}; the model needs {} x {n_embd}", embd.rows, embd.cols, tok.vocab_size()));
        }
        let vecn = |name: &str, n: usize| -> Result<Vec<f32>, String> {
            let v = load_vec(&g, name)?;
            if v.len() != n {
                return Err(format!("{name} has {} values; expected {n}", v.len()));
            }
            Ok(v)
        };
        let mat = |name: &str, rows: usize, cols: usize| -> Result<Tensor, String> {
            let t = load_tensor(&g, name)?;
            if t.rows != rows || t.cols != cols {
                return Err(format!("{name} is {} x {}; expected {rows} x {cols}", t.rows, t.cols));
            }
            Ok(t)
        };
        let inner = n_head * head_dim;
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |s: &str| format!("enc.blk.{i}.{s}");
            // llama.cpp stores attn_rel_b as {n_head, n_buckets} (ne0 = n_head): bucket-major. A file with the two swapped is transposed.
            let rb_name = p("attn_rel_b.weight");
            let dims = g.tensors.get(&rb_name).ok_or_else(|| format!("missing tensor: {rb_name}"))?.dims.clone();
            let raw = vecn(&rb_name, n_buckets * n_head)?;
            let rel_b = if dims.len() == 2 && dims[0] == n_buckets && dims[1] == n_head && n_buckets != n_head {
                let mut t = vec![0f32; raw.len()];
                for h in 0..n_head {
                    for b in 0..n_buckets {
                        t[b * n_head + h] = raw[h * n_buckets + b];
                    }
                }
                t
            } else {
                raw
            };
            layers.push(Layer {
                attn_norm: vecn(&p("attn_norm.weight"), n_embd)?,
                wq: mat(&p("attn_q.weight"), inner, n_embd)?,
                wk: mat(&p("attn_k.weight"), inner, n_embd)?,
                wv: mat(&p("attn_v.weight"), inner, n_embd)?,
                wo: mat(&p("attn_o.weight"), n_embd, inner)?,
                rel_b,
                ffn_norm: vecn(&p("ffn_norm.weight"), n_embd)?,
                gate: mat(&p("ffn_gate.weight"), n_ff, n_embd)?,
                up: mat(&p("ffn_up.weight"), n_ff, n_embd)?,
                down: mat(&p("ffn_down.weight"), n_embd, n_ff)?,
            });
        }
        let out_norm = vecn("enc.output_norm.weight", n_embd)?;
        let mut m = Umt5 { cfg: Umt5Config { n_layer, n_embd, n_ff, n_head, head_dim, n_buckets, eps }, g, tok, embd, out_norm, layers };
        if repack {
            let g = &m.g;
            for l in &mut m.layers {
                for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.gate, &mut l.up, &mut l.down] {
                    t.repack_release(g);
                }
            }
        }
        Ok(m)
    }

    // ------------------------------------------------------------------ text

    /// The token ids of a prompt as Wan feeds them: cleaned (`whitespace` mode), SentencePiece unigram, truncated so that the
    /// closing `</s>` still fits in `TEXT_LEN` (HF truncation reserves room for the special token). No BOS (umT5 has none).
    pub fn tokenize(&self, prompt: &str) -> Vec<u32> {
        let clean = clean_prompt(prompt);
        let mut ids = self.tok.encode(&clean);
        let eos = self.tok.eos;
        let room = if eos.is_some() { TEXT_LEN - 1 } else { TEXT_LEN };
        if planted(8) {
            ids.truncate(TEXT_LEN); // planted: the cut ignores the closing token
        } else {
            ids.truncate(room);
        }
        if !planted(7) {
            ids.extend(eos);
        }
        ids
    }

    /// **The API for the video pipeline.** `prompt` -> (`hidden`, `len`): `hidden` is `TEXT_LEN x n_embd` f32 (row-major, 512 x 4096
    /// for the real model), the final-norm hidden states of the `len` real tokens, the remaining rows exactly zero (what Wan feeds to
    /// its `text_embedding`). Run it inside the rayon pool of the engine. Free the model afterwards (6 GB in Q8_0, 3.7 GB in Q4_K_M).
    pub fn encode(&self, prompt: &str) -> Result<(Vec<f32>, usize), String> {
        let ids = self.tokenize(prompt);
        self.encode_ids(&ids, TEXT_LEN)
    }

    /// Same for ids already made; `text_len` is the padded length (512 for Wan; tests use a small one).
    pub fn encode_ids(&self, ids: &[u32], text_len: usize) -> Result<(Vec<f32>, usize), String> {
        let d = self.cfg.n_embd;
        if ids.is_empty() || ids.len() > text_len {
            return Err(format!("{} tokens do not fit the padded length {text_len}", ids.len()));
        }
        let h = self.forward(ids, ids.len(), 64)?;
        let mut out = vec![0f32; text_len * d];
        out[..ids.len() * d].copy_from_slice(&h);
        Ok((out, ids.len()))
    }

    // ------------------------------------------------------------------ forward

    fn mm(&self, t: &Tensor, xs: &[f32], n: usize, chunk: usize, out: &mut [f32]) {
        let (rows, cols) = (t.rows, t.cols);
        let mmap = &self.g.mmap[..];
        let chunk = chunk.max(1);
        let mut c0 = 0;
        while c0 < n {
            let c1 = n.min(c0 + chunk);
            matmat_mm(mmap, t, &xs[c0 * cols..c1 * cols], c1 - c0, rows, &mut out[c0 * rows..c1 * rows]);
            c0 = c1;
        }
    }

    /// The final hidden states of `ids` (`ids.len() x n_embd`). Only the first `valid` tokens are real: the others are padding that
    /// no real token may attend to (the mask), and their output rows are zero. `valid == ids.len()` is the normal call.
    pub fn forward(&self, ids: &[u32], valid: usize, chunk: usize) -> Result<Vec<f32>, String> {
        let n = ids.len();
        if n == 0 || valid == 0 || valid > n {
            return Err("text without tokens".to_string());
        }
        if let Some(&bad) = ids.iter().find(|&&i| i as usize >= self.embd.rows) {
            return Err(format!("token id {bad} is outside the vocabulary"));
        }
        let c = &self.cfg;
        let (d, nh, hd) = (c.n_embd, c.n_head, c.head_dim);
        let inner = nh * hd;
        let mmap = &self.g.mmap[..];
        let mut x = vec![0f32; n * d];
        for (i, &id) in ids.iter().enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(mmap, id as usize), &mut x[i * d..(i + 1) * d]);
        }
        // bucket of every relative offset (key - query) in -(n-1)..=(n-1), shared by all heads
        let buckets: Vec<usize> = (0..2 * n - 1).map(|o| rel_bucket(o as i64 - (n as i64 - 1), c.n_buckets)).collect();
        let mut xn = vec![0f32; n * d];
        let (mut q, mut k, mut v, mut ctx) = (vec![0f32; n * inner], vec![0f32; n * inner], vec![0f32; n * inner], vec![0f32; n * inner]);
        let mut o = vec![0f32; n * d];
        let (mut g, mut u) = (vec![0f32; n * c.n_ff], vec![0f32; n * c.n_ff]);
        for l in self.layers.iter() {
            // umT5: every layer owns its bias (planted 2: the bias of layer 0 is used everywhere, as T5 v1.1 does)
            let rel_b = if planted(2) { &self.layers[0].rel_b } else { &l.rel_b };
            rms_rows(&mut xn, &x, &l.attn_norm, c.eps, d);
            self.mm(&l.wq, &xn, n, chunk, &mut q);
            self.mm(&l.wk, &xn, n, chunk, &mut k);
            self.mm(&l.wv, &xn, n, chunk, &mut v);
            attention(&q, &k, &v, n, valid, nh, hd, rel_b, &buckets, &mut ctx);
            self.mm(&l.wo, &ctx, n, chunk, &mut o);
            x.par_chunks_mut(d).zip(o.par_chunks(d)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(p, r)| *p += r));
            rms_rows(&mut xn, &x, &l.ffn_norm, c.eps, d);
            self.mm(&l.gate, &xn, n, chunk, &mut g);
            self.mm(&l.up, &xn, n, chunk, &mut u);
            gelu_mul(&mut g, &u);
            self.mm(&l.down, &g, n, chunk, &mut o);
            x.par_chunks_mut(d).zip(o.par_chunks(d)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(p, r)| *p += r));
        }
        let mut out = vec![0f32; n * d];
        rms_rows(&mut out, &x, &self.out_norm, c.eps, d);
        if !planted(4) {
            out[valid * d..].iter_mut().for_each(|v| *v = 0.0); // padding rows are exactly zero
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("the model produced non-finite values (numeric overflow).".to_string());
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ pieces

fn rms_rows(out: &mut [f32], x: &[f32], w: &[f32], eps: f32, d: usize) {
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| rmsnorm(o, r, w, eps));
}

/// T5 bidirectional relative bucket of `rel = key_pos - query_pos` (Wan `T5RelativeEmbedding._relative_position_bucket`, f32 like
/// torch): half of the buckets for keys after the query, the other half for the rest; exact below `max_exact`, then log spaced.
pub(crate) fn rel_bucket(rel: i64, n_buckets: usize) -> usize {
    let rel = if planted(6) { -rel } else { rel }; // planted: the direction is flipped
    let half = (n_buckets / 2) as i64;
    let base = if rel > 0 { half } else { 0 };
    let dist = rel.abs();
    let max_exact = half / 2;
    let b = if dist < max_exact {
        dist
    } else {
        let ratio = (dist as f32 / max_exact as f32).ln() / (MAX_DIST / max_exact as f32).ln() * (half - max_exact) as f32;
        let mut large = max_exact + ratio as i64;
        if planted(1) {
            large += 1; // planted: the log buckets are off by one
        }
        large.min(half - 1)
    };
    (base + b) as usize
}

/// Bidirectional attention with the per-layer relative bias and WITHOUT scaling. Keys `j >= valid` are masked out (padding); query
/// rows `i >= valid` are left zero. `rel_b` is `[bucket][head]`; `buckets[o]` is the bucket of the offset `o - (n - 1)`.
pub(crate) fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, valid: usize, n_head: usize, hd: usize, rel_b: &[f32], buckets: &[usize], out: &mut [f32]) {
    let inner = n_head * hd;
    let scale = if planted(5) { 1.0 / (hd as f32).sqrt() } else { 1.0 }; // planted: T5 does not scale
    let kmax = if planted(3) { n } else { valid }; // planted: the mask is ignored
    out.par_chunks_mut(inner).enumerate().for_each(|(i, orow)| {
        orow.iter_mut().for_each(|x| *x = 0.0);
        if i >= valid {
            return;
        }
        // planted 9 (measurement switch of the real-file dump, a75): a ONE-WAY mask, the query sees the keys up to itself only. Not a T5
        // encoder: it is what llama-server b13683 returns from `/embedding` for a `t5encoder` file (its row 0 of a whole prompt equals our
        // encoder on the first token alone, cosine 0.996 to 0.999), so this is the only way to compare the attention with it.
        let kmax = if planted(9) { kmax.min(i + 1) } else { kmax };
        let mut sc = vec![0f32; kmax];
        for h in 0..n_head {
            let qi = &q[i * inner + h * hd..i * inner + (h + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            for j in 0..kmax {
                let b = buckets[j + n - 1 - i];
                let s = dot_f32(qi, &k[j * inner + h * hd..j * inner + (h + 1) * hd]) * scale + rel_b[b * n_head + h];
                sc[j] = s;
                max = max.max(s);
            }
            let mut sum = 0f64;
            for s in sc.iter_mut() {
                *s = (*s - max).exp();
                sum += f64::from(*s);
            }
            let inv = (1.0 / sum) as f32;
            let o = &mut orow[h * hd..(h + 1) * hd];
            for j in 0..kmax {
                let p = sc[j] * inv;
                let vj = &v[j * inner + h * hd..j * inner + (h + 1) * hd];
                for (a, b) in o.iter_mut().zip(vj) {
                    *a += p * b;
                }
            }
        }
    });
}

// ------------------------------------------------------------------ prompt cleaning

/// Wan `whitespace_clean(basic_clean(text))` minus `ftfy`: HTML-unescape twice, trim, collapse every whitespace run to one space.
pub(crate) fn clean_prompt(text: &str) -> String {
    let t = html_unescape(&html_unescape(text));
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Python `html.unescape` for the entities that occur in prompts: `&amp; &lt; &gt; &quot; &apos; &nbsp; &#N; &#xH;` (the full
/// HTML5 table of 2231 names is NOT implemented). A malformed or unknown entity stays as written.
pub(crate) fn html_unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(p) = rest.find('&') {
        out.push_str(&rest[..p]);
        let tail = &rest[p..];
        let end = tail.char_indices().take(12).find(|&(_, c)| c == ';').map(|(i, _)| i);
        let rep = end.and_then(|e| {
            let name = &tail[1..e];
            let ch = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                _ => {
                    let num = name.strip_prefix('#')?;
                    let code = match num.strip_prefix(['x', 'X']) {
                        Some(h) => u32::from_str_radix(h, 16).ok()?,
                        None => num.parse::<u32>().ok()?,
                    };
                    char::from_u32(code)
                }
            };
            ch.map(|c| (c, e))
        });
        match rep {
            Some((c, e)) => {
                out.push(c);
                rest = &tail[e + 1..];
            }
            None => {
                out.push('&');
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}
