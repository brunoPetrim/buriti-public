//! Encoder-only models in the own engine: **bidirectional** attention over the whole text, then a pooled vector (embeddings) or a
//! score (cross-encoder reranker). Three catalog models:
//!
//! - `bert` (architecture of the GGUF of **bge-m3**, XLM-RoBERTa: 24 layers, 1024 wide, post-LayerNorm, learned absolute positions,
//!   GELU MLP) with CLS pooling;
//! - the same architecture with a classification head (`cls.weight`, `cls.output.weight`: **bge-reranker-v2-m3**): the score is
//!   the raw logit of the CLS state through `tanh(W x + b)` and a one-output projection (llama.cpp `LLAMA_POOLING_TYPE_RANK`);
//! - `gemma-embedding` (**EmbeddingGemma 300M**): a Gemma 3 style encoder (RMSNorm with post-norms, Q/K norms, RoPE, GeGLU, a sliding
//!   window that is SYMMETRIC here) with mean pooling and two dense layers on the pooled vector.
//!
//! What the numbers follow is llama.cpp b12606 (`src/models/bert.cpp`, `gemma-embedding.cpp`, `llama-graph.cpp` `build_pooling` and
//! `build_dense_out`, `llama-hparams.h` `is_masked_swa`), which is the validation target. This file is a child of `model` so that it
//! can use its weight matrices (`Tensor`) and the quantized kernels (`matmat_mm`) without copying them.
//!
//! Unlike a decoder there is no KV cache and no incremental mode: a text is processed whole (`forward`). The multiplications run
//! over all tokens at once (`chunk` = how many tokens per call: it must not change a single bit of the result, and a test checks it).

use rayon::prelude::*;

use super::{load_tensor, load_vec, matmat_mm, rope, Tensor};
use crate::{
    embeddings::{Pooler, Pooling},
    native::{
        gguf::{Gguf, Value},
        quant::{dequant_row, dot_f32},
        tokenizer::Tokenizer,
        vmath::gelu_mul,
    },
};

pub(crate) mod unigram;
pub(crate) mod unicode_tables;
pub(crate) mod wordpiece;
pub(crate) mod umt5;
// EmbeddingGemma 2 (`gemma-embedding2`, a76, experimental): a Gemma 4 style encoder; own file, its tests are declared there
pub(crate) mod gemma2;
#[cfg(test)]
mod umt5_tests;
#[cfg(test)]
mod tests;

/// Planted defects for the tests with teeth (only exist in test builds; the tests that use them run one at a time).
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
#[inline(always)]
fn planted(id: u32) -> bool {
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_id: u32) -> bool {
    false
}

/// Round a24 planted defect (`BURITI_PLANT_A24_PAIR=1`, tests only): the second segment gets the type row 0.
#[cfg(test)]
fn planted_pair_types() -> bool {
    std::env::var("BURITI_PLANT_A24_PAIR").is_ok_and(|v| v == "1")
}
#[cfg(not(test))]
#[inline(always)]
fn planted_pair_types() -> bool {
    false
}

use unigram::Unigram;
use wordpiece::WordPiece;

/// Number of tokens per multiplication call (any value gives the same bits).
pub const DEFAULT_CHUNK: usize = 64;
/// EmbeddingGemma: layers `il % 6 < 5` use the sliding window, the 6th is global (`set_swa_pattern(6)`, dense_first = false).
const GEMMA_SWA_PATTERN: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Bert,
    Gemma,
}

/// What the model produces from the final states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Pooled(Pooling),
    /// the cross-encoder head: one number per text
    Rank,
}

pub struct EncConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    /// Gemma: width of the window of the local layers (`sliding_window`; it covers `|i - j| <= n_swa / 2`); 0 = none
    pub n_swa: usize,
}

enum Tok {
    Ugm(Unigram),
    /// BERT WordPiece (`tokenizer.ggml.model = bert`: bge-small, MiniLM, mxbai)
    Wpm(WordPiece),
    Spm { tok: Box<Tokenizer>, bos: Option<u32>, eos: Option<u32> },
}

struct BertLayer {
    wq: Tensor,
    bq: Vec<f32>,
    wk: Tensor,
    bk: Vec<f32>,
    wv: Tensor,
    bv: Vec<f32>,
    wo: Tensor,
    bo: Vec<f32>,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    up: Tensor,
    up_b: Vec<f32>,
    down: Tensor,
    down_b: Vec<f32>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

struct GemmaLayer {
    attn_norm: Vec<f32>,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wo: Tensor,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    post_ffn_norm: Vec<f32>,
    /// sliding window and the local RoPE base
    local: bool,
}

enum Layers {
    Bert(Vec<BertLayer>),
    Gemma(Vec<GemmaLayer>),
    /// EmbeddingGemma 2 (`gemma2.rs`): per-layer head geometry, a per-layer input branch and a projected output
    Gemma2(Box<gemma2::G2>),
}

/// The cross-encoder head: `out = cls_out · tanh(cls · h + cls_b) + cls_out_b`.
struct RankHead {
    cls: Tensor,
    cls_b: Vec<f32>,
    out_w: Vec<f32>,
    out_b: Vec<f32>,
}

pub struct Encoder {
    pub kind: Kind,
    pub cfg: EncConfig,
    pub output: Output,
    g: Gguf,
    tok: Tok,
    embd: Tensor,
    /// BERT: position table, the single token-type row and the embedding LayerNorm
    pos: Option<Tensor>,
    type_row: Vec<f32>,
    /// BERT cross-encoders: row 1 of `token_types.weight` (empty when the file has one row only)
    type_row1: Vec<f32>,
    /// WordPiece pairs: the tokens after the first [SEP] get token-type row 1 (as HF BERT does; llama.cpp adds row 0 to every token).
    /// Public so a comparison with llama.cpp can switch it off.
    pub pair_types: bool,
    embd_norm_w: Vec<f32>,
    embd_norm_b: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Layers,
    /// EmbeddingGemma: the two dense layers applied to the pooled vector
    dense: Option<(Tensor, Tensor)>,
    rank: Option<RankHead>,
    inv_freq: Vec<f32>,
    inv_freq_local: Vec<f32>,
    /// file name (for messages)
    pub source_name: String,
}

fn meta_u64(g: &Gguf, k: &str) -> Option<u64> {
    g.meta.get(k).and_then(Value::as_u64)
}

fn bad(msg: impl Into<String>) -> String {
    msg.into()
}

/// True when the own engine may serve this file as an encoder: it is a catalog model the own engine is tried for (verified, or
/// experimental since D240), or the diagnostic switch `BURITI_ENCODER=1` is set (never settable from the web).
pub fn enabled_for(file_name: &str) -> bool {
    if std::env::var("BURITI_ENCODER").is_ok_and(|v| v == "1") {
        return true;
    }
    crate::catalog::CATALOG.iter().any(|e| e.file == file_name && crate::catalog::own_engine_tries(e))
}

/// Header-only check: is this GGUF an encoder this module can run? Returns the architecture on success.
pub fn supports(g: &Gguf) -> Result<&'static str, String> {
    let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
    let tok = g.meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
    match arch {
        "bert" if tok == "t5" || tok == "bert" => Ok("bert"),
        "bert" => Err(format!("the BERT file uses the tokenizer `{tok}`; only the SentencePiece unigram (XLM-RoBERTa) and the WordPiece (BERT) ones are implemented")),
        "gemma-embedding" => Ok("gemma-embedding"),
        gemma2::ARCH => Ok(gemma2::ARCH),
        other => Err(format!("`{other}` is not an encoder architecture of the own engine")),
    }
}

impl Encoder {
    pub fn load(path: &std::path::Path, repack: bool) -> Result<Encoder, String> {
        let g = Gguf::open_weights(path)?;
        let mut e = Encoder::from_gguf(g, repack)?;
        e.source_name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        Ok(e)
    }

    pub fn from_gguf(g: Gguf, repack: bool) -> Result<Encoder, String> {
        let arch = supports(&g)?;
        if arch == gemma2::ARCH {
            return gemma2::load(g, repack);
        }
        let key = |k: &str| format!("{arch}.{k}");
        let u = |k: &str| meta_u64(&g, &key(k)).ok_or_else(|| format!("missing metadata: {}", key(k)));
        let n_layer = u("block_count")? as usize;
        let n_embd = u("embedding_length")? as usize;
        let n_ff = u("feed_forward_length")? as usize;
        let n_head = u("attention.head_count")? as usize;
        let n_ctx = meta_u64(&g, &key("context_length")).unwrap_or(512) as usize;
        if n_layer == 0 || n_embd == 0 || n_head == 0 || n_ff == 0 {
            return Err(bad("inconsistent hyperparameters in the model"));
        }
        let kind = if arch == "bert" { Kind::Bert } else { Kind::Gemma };
        let (n_kv, head_dim, eps) = match kind {
            Kind::Bert => {
                if n_embd % n_head != 0 {
                    return Err(bad("inconsistent hyperparameters in the model (n_embd not divisible by n_head)"));
                }
                if g.meta.get(&key("attention.causal")).and_then(Value::as_bool).unwrap_or(false) {
                    return Err(bad("a causal BERT is not an encoder this module runs"));
                }
                (n_head, n_embd / n_head, g.f64(&key("attention.layer_norm_epsilon")).unwrap_or(1e-12) as f32)
            }
            Kind::Gemma => {
                let n_kv = u("attention.head_count_kv")? as usize;
                let hd = u("attention.key_length")? as usize;
                if n_kv == 0 || n_head % n_kv != 0 || hd == 0 || hd % 2 != 0 {
                    return Err(bad("inconsistent hyperparameters in the model"));
                }
                if meta_u64(&g, &key("attention.value_length")).is_some_and(|v| v as usize != hd) {
                    return Err(bad("value_length differs from key_length: not supported"));
                }
                (n_kv, hd, g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32)
            }
        };
        let n_swa = if kind == Kind::Gemma { u("attention.sliding_window")? as usize } else { 0 };

        // tokenizer
        let tok = match kind {
            Kind::Bert if g.meta.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("bert") => Tok::Wpm(WordPiece::from_gguf(&g)?),
            Kind::Bert => Tok::Ugm(Unigram::from_gguf(&g)?),
            Kind::Gemma => {
                let t = Tokenizer::from_gguf(&g)?;
                let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool).unwrap_or(true);
                let add_eos = g.meta.get("tokenizer.ggml.add_eos_token").and_then(Value::as_bool).unwrap_or(false);
                let bos = if add_bos { t.bos() } else { None };
                let eos = if add_eos { meta_u64(&g, "tokenizer.ggml.eos_token_id").map(|x| x as u32) } else { None };
                Tok::Spm { tok: Box::new(t), bos, eos }
            }
        };
        let n_vocab = match &tok {
            Tok::Ugm(u) => u.vocab_size(),
            Tok::Wpm(w) => w.vocab_size(),
            Tok::Spm { tok, .. } => tok.vocab_size(),
        };

        let embd = load_tensor(&g, "token_embd.weight")?;
        if embd.cols != n_embd || embd.rows < n_vocab {
            return Err(format!("token_embd.weight has {} x {}; the model needs {n_vocab} x {n_embd}", embd.rows, embd.cols));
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

        let mut pos = None;
        let mut type_row1: Vec<f32> = Vec::new();
        let (mut type_row, mut embd_norm_w, mut embd_norm_b) = (Vec::new(), Vec::new(), Vec::new());
        let mut n_ctx_train = n_ctx;
        let mut rank = None;
        let mut dense = None;
        let mut out_norm = Vec::new();
        let mut layers;
        match kind {
            Kind::Bert => {
                let p = load_tensor(&g, "position_embd.weight")?;
                if p.cols != n_embd {
                    return Err(bad("position_embd.weight has the wrong width"));
                }
                n_ctx_train = n_ctx.min(p.rows);
                pos = Some(p);
                if g.tensors.contains_key("token_types.weight") {
                    // llama.cpp adds row 0 to every token (all tokens are "sentence A")
                    let t = load_tensor(&g, "token_types.weight")?;
                    if t.cols != n_embd || t.rows == 0 {
                        return Err(bad("token_types.weight has the wrong width"));
                    }
                    let all = load_vec(&g, "token_types.weight")?;
                    type_row = all[..n_embd].to_vec();
                    if t.rows >= 2 && all.len() >= 2 * n_embd {
                        type_row1 = all[n_embd..2 * n_embd].to_vec();
                    }
                }
                embd_norm_w = vecn("token_embd_norm.weight", n_embd)?;
                embd_norm_b = vecn("token_embd_norm.bias", n_embd)?;
                let mut ls = Vec::with_capacity(n_layer);
                for i in 0..n_layer {
                    let p = |s: &str| format!("blk.{i}.{s}");
                    ls.push(BertLayer {
                        wq: mat(&p("attn_q.weight"), n_embd, n_embd)?,
                        bq: vecn(&p("attn_q.bias"), n_embd)?,
                        wk: mat(&p("attn_k.weight"), n_embd, n_embd)?,
                        bk: vecn(&p("attn_k.bias"), n_embd)?,
                        wv: mat(&p("attn_v.weight"), n_embd, n_embd)?,
                        bv: vecn(&p("attn_v.bias"), n_embd)?,
                        wo: mat(&p("attn_output.weight"), n_embd, n_embd)?,
                        bo: vecn(&p("attn_output.bias"), n_embd)?,
                        attn_norm_w: vecn(&p("attn_output_norm.weight"), n_embd)?,
                        attn_norm_b: vecn(&p("attn_output_norm.bias"), n_embd)?,
                        up: mat(&p("ffn_up.weight"), n_ff, n_embd)?,
                        up_b: vecn(&p("ffn_up.bias"), n_ff)?,
                        down: mat(&p("ffn_down.weight"), n_embd, n_ff)?,
                        down_b: vecn(&p("ffn_down.bias"), n_embd)?,
                        out_norm_w: vecn(&p("layer_output_norm.weight"), n_embd)?,
                        out_norm_b: vecn(&p("layer_output_norm.bias"), n_embd)?,
                    });
                }
                layers = Layers::Bert(ls);
                if g.tensors.contains_key("cls.output.weight") {
                    let out_w = load_vec(&g, "cls.output.weight")?;
                    let out_b = if g.tensors.contains_key("cls.output.bias") { load_vec(&g, "cls.output.bias")? } else { Vec::new() };
                    if out_w.len() != n_embd || (!out_b.is_empty() && out_b.len() != 1) {
                        return Err(bad("the classifier head must have exactly one output"));
                    }
                    rank = Some(RankHead {
                        cls: mat("cls.weight", n_embd, n_embd)?,
                        cls_b: if g.tensors.contains_key("cls.bias") { vecn("cls.bias", n_embd)? } else { Vec::new() },
                        out_w,
                        out_b,
                    });
                }
            }
            Kind::Gemma => {
                out_norm = vecn("output_norm.weight", n_embd)?;
                let (qd, kd) = (n_head * head_dim, n_kv * head_dim);
                let mut ls = Vec::with_capacity(n_layer);
                for i in 0..n_layer {
                    let p = |s: &str| format!("blk.{i}.{s}");
                    ls.push(GemmaLayer {
                        attn_norm: vecn(&p("attn_norm.weight"), n_embd)?,
                        wq: mat(&p("attn_q.weight"), qd, n_embd)?,
                        wk: mat(&p("attn_k.weight"), kd, n_embd)?,
                        wv: mat(&p("attn_v.weight"), kd, n_embd)?,
                        q_norm: vecn(&p("attn_q_norm.weight"), head_dim)?,
                        k_norm: vecn(&p("attn_k_norm.weight"), head_dim)?,
                        wo: mat(&p("attn_output.weight"), n_embd, qd)?,
                        post_attn_norm: vecn(&p("post_attention_norm.weight"), n_embd)?,
                        ffn_norm: vecn(&p("ffn_norm.weight"), n_embd)?,
                        gate: mat(&p("ffn_gate.weight"), n_ff, n_embd)?,
                        up: mat(&p("ffn_up.weight"), n_ff, n_embd)?,
                        down: mat(&p("ffn_down.weight"), n_embd, n_ff)?,
                        post_ffn_norm: vecn(&p("post_ffw_norm.weight"), n_embd)?,
                        local: n_swa > 0 && i % GEMMA_SWA_PATTERN < GEMMA_SWA_PATTERN - 1,
                    });
                }
                layers = Layers::Gemma(ls);
                if g.tensors.contains_key("dense_2.weight") || g.tensors.contains_key("dense_3.weight") {
                    let d2 = load_tensor(&g, "dense_2.weight")?;
                    let d3 = load_tensor(&g, "dense_3.weight")?;
                    if d2.cols != n_embd || d3.cols != d2.rows || d3.rows != n_embd {
                        return Err(bad("the dense layers of the model do not chain (768 -> 3072 -> 768 expected)"));
                    }
                    dense = Some((d2, d3));
                }
            }
        }

        let output = match (kind, meta_u64(&g, &key("pooling_type"))) {
            (_, Some(4)) | (Kind::Bert, None) if rank.is_some() => Output::Rank,
            (_, Some(4)) => return Err(bad("the file declares ranking pooling but has no classifier head")),
            (_, Some(1)) | (Kind::Gemma, None) => Output::Pooled(Pooling::Mean),
            (_, Some(2)) | (Kind::Bert, None) => Output::Pooled(Pooling::Cls),
            (_, Some(n)) => return Err(format!("pooling type {n} is not supported by the encoder path")),
        };

        let mut e = Encoder {
            kind,
            cfg: EncConfig { n_layer, n_embd, n_ff, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, n_swa },
            output,
            tok,
            embd,
            pos,
            type_row,
            type_row1,
            pair_types: true,
            embd_norm_w,
            embd_norm_b,
            out_norm,
            layers,
            dense,
            rank,
            inv_freq: Vec::new(),
            inv_freq_local: Vec::new(),
            source_name: String::new(),
            g,
        };
        if kind == Kind::Gemma {
            let theta = e.g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
            let theta_swa = e.g.f64(&key("rope.freq_base_swa")).unwrap_or(10000.0) as f32;
            let half = head_dim / 2;
            let table = |t: f32| -> Vec<f32> { (0..half).map(|i| t.powf(-(2.0 * i as f32) / head_dim as f32)).collect() };
            e.inv_freq = table(theta);
            e.inv_freq_local = table(theta_swa);
        }
        if repack {
            e.repack_weights();
        }
        Ok(e)
    }

    /// Reorders the Q8_0/Q4_K... weight matrices of the layers for the faster kernels (as the decoder loader does). The results
    /// change in the last bits against the original layout, but never between batch sizes. Embedding tables stay as they are.
    fn repack_weights(&mut self) {
        let g = &self.g;
        match &mut self.layers {
            Layers::Bert(ls) => {
                for l in ls {
                    for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.up, &mut l.down] {
                        t.repack_release(g);
                    }
                }
            }
            Layers::Gemma(ls) => {
                for l in ls {
                    for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.gate, &mut l.up, &mut l.down] {
                        t.repack_release(g);
                    }
                }
            }
            Layers::Gemma2(_) => {} // repacked by its own loader (`gemma2::load`)
        }
    }

    pub fn meta(&self) -> &std::collections::HashMap<String, Value> {
        &self.g.meta
    }

    // ------------------------------------------------------------------ tokens

    /// The ids of a text as llama.cpp tokenizes it for embeddings (`add_special = true`): the flags of the file decide BOS/EOS.
    /// Special-token text inside `text` is NOT parsed (a text of a user never becomes a control token).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match &self.tok {
            Tok::Ugm(u) => u.encode_with_specials(text),
            Tok::Wpm(w) => w.encode_with_specials(text),
            Tok::Spm { tok, bos, eos } => {
                let mut ids: Vec<u32> = bos.iter().copied().collect();
                ids.extend(tok.encode_plain(text));
                ids.extend(eos.iter().copied());
                ids
            }
        }
    }

    /// The ids of a (query, document) pair of the cross-encoder, laid out as the llama.cpp server does.
    pub fn encode_pair(&self, query: &str, doc: &str) -> Result<Vec<u32>, String> {
        match &self.tok {
            Tok::Ugm(u) => Ok(u.encode_pair(query, doc)),
            // `[CLS] A [SEP] B [SEP]`, cut to the length the model was trained for (HF `longest_first`)
            Tok::Wpm(w) => w.encode_pair(query, doc, self.cfg.n_ctx_train, wordpiece::Truncation::LongestFirst),
            Tok::Spm { .. } => Err(bad("this model is not a cross-encoder")),
        }
    }

    // ------------------------------------------------------------------ the forward pass

    /// `out = W · xs` for `n` vectors, `chunk` tokens per call of the kernels.
    fn mm(&self, t: &Tensor, xs: &[f32], n: usize, chunk: usize, out: &mut [f32]) {
        let (rows, cols) = (t.rows, t.cols);
        let mmap = &self.g.mmap[..];
        let chunk = chunk.max(1);
        let mut c0 = 0;
        while c0 < n {
            let c1 = n.min(c0 + chunk);
            matmat_mm(mmap, t, &xs[c0 * cols..c1 * cols], c1 - c0, rows, &mut out[c0 * rows..c1 * rows]);
            if planted(10) && c0 > 0 {
                out[c0 * rows] += 1e-3; // planted: the second chunk is off
            }
            c0 = c1;
        }
    }

    fn check_ids(&self, ids: &[u32]) -> Result<(), String> {
        if ids.is_empty() {
            return Err(bad("text without tokens"));
        }
        if ids.len() > self.cfg.n_ctx_train {
            return Err(format!("{} tokens is more than the {} the model was trained for", ids.len(), self.cfg.n_ctx_train));
        }
        if let Some(&bad_id) = ids.iter().find(|&&i| i as usize >= self.embd.rows) {
            return Err(format!("token id {bad_id} is outside the vocabulary"));
        }
        Ok(())
    }

    /// The final states of every token (n x n_embd). Run inside the rayon pool of the engine.
    pub fn forward(&self, ids: &[u32], chunk: usize) -> Result<Vec<f32>, String> {
        self.check_ids(ids)?;
        let x = match &self.layers {
            Layers::Bert(ls) => self.forward_bert(ls, ids, chunk),
            Layers::Gemma(ls) => self.forward_gemma(ls, ids, chunk),
            Layers::Gemma2(m) => gemma2::forward(self, m, ids, chunk),
        };
        if x.iter().any(|v| !v.is_finite()) {
            return Err(bad("the model produced non-finite values (numeric overflow)."));
        }
        Ok(x)
    }

    fn forward_bert(&self, ls: &[BertLayer], ids: &[u32], chunk: usize) -> Vec<f32> {
        let (n, d) = (ids.len(), self.cfg.n_embd);
        let (nh, hd, eps) = (self.cfg.n_head, self.cfg.head_dim, self.cfg.eps);
        let mmap = &self.g.mmap[..];
        let pos = self.pos.as_ref().expect("bert has positions");
        // token types: everything is segment A (row 0) except, for a WordPiece pair, the tokens after the first [SEP] (row 1)
        let seg1_from = match &self.tok {
            Tok::Wpm(w) if self.pair_types && !self.type_row1.is_empty() => w.second_segment_start(ids),
            _ => n,
        };
        let mut x = vec![0f32; n * d];
        let mut tmp = vec![0f32; d];
        for (i, &id) in ids.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            dequant_row(self.embd.dtype, self.embd.row(mmap, id as usize), row);
            dequant_row(pos.dtype, pos.row(mmap, i), &mut tmp);
            for j in 0..d {
                row[j] += tmp[j];
            }
            if !self.type_row.is_empty() {
                let ty = if i >= seg1_from && !planted_pair_types() { &self.type_row1 } else { &self.type_row };
                for j in 0..d {
                    row[j] += ty[j];
                }
            }
        }
        let mut y = vec![0f32; n * d];
        layernorm_rows(&mut y, &x, &self.embd_norm_w, &self.embd_norm_b, eps, d);
        std::mem::swap(&mut x, &mut y);

        let (mut q, mut k, mut v, mut ctx, mut o) = (vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d], vec![0f32; n * d]);
        let scale = 1.0 / (hd as f32).sqrt();
        for l in ls {
            self.mm(&l.wq, &x, n, chunk, &mut q);
            self.mm(&l.wk, &x, n, chunk, &mut k);
            self.mm(&l.wv, &x, n, chunk, &mut v);
            add_bias(&mut q, &l.bq, d);
            add_bias(&mut k, &l.bk, d);
            add_bias(&mut v, &l.bv, d);
            attention(&q, &k, &v, n, nh, nh, hd, scale, None, &mut ctx);
            self.mm(&l.wo, &ctx, n, chunk, &mut o);
            add_bias(&mut o, &l.bo, d);
            // post-LayerNorm: LN(attention + input)
            if !planted(4) {
                o.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(p, r)| *p += r));
            }
            layernorm_rows(&mut x, &o, &l.attn_norm_w, &l.attn_norm_b, eps, d);
            let mut h = vec![0f32; n * self.cfg.n_ff];
            self.mm(&l.up, &x, n, chunk, &mut h);
            add_bias(&mut h, &l.up_b, self.cfg.n_ff);
            gelu(&mut h);
            self.mm(&l.down, &h, n, chunk, &mut o);
            add_bias(&mut o, &l.down_b, d);
            o.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(a, b)| a.iter_mut().zip(b).for_each(|(p, r)| *p += r));
            layernorm_rows(&mut x, &o, &l.out_norm_w, &l.out_norm_b, eps, d);
        }
        x
    }

    fn forward_gemma(&self, ls: &[GemmaLayer], ids: &[u32], chunk: usize) -> Vec<f32> {
        let (n, d) = (ids.len(), self.cfg.n_embd);
        let (nh, nkv, hd, eps) = (self.cfg.n_head, self.cfg.n_kv, self.cfg.head_dim, self.cfg.eps);
        let (qd, kd) = (nh * hd, nkv * hd);
        let mmap = &self.g.mmap[..];
        let mut x = vec![0f32; n * d];
        let embed_scale = (d as f32).sqrt();
        for (i, &id) in ids.iter().enumerate() {
            let row = &mut x[i * d..(i + 1) * d];
            dequant_row(self.embd.dtype, self.embd.row(mmap, id as usize), row);
            row.iter_mut().for_each(|v| *v *= embed_scale);
        }
        let mut xn = vec![0f32; n * d];
        let (mut q, mut k, mut v, mut ctx) = (vec![0f32; n * qd], vec![0f32; n * kd], vec![0f32; n * kd], vec![0f32; n * qd]);
        let mut o = vec![0f32; n * d];
        let (mut g, mut u) = (vec![0f32; n * self.cfg.n_ff], vec![0f32; n * self.cfg.n_ff]);
        let scale = 1.0 / (hd as f32).sqrt();
        for l in ls {
            rmsnorm_rows(&mut xn, &x, &l.attn_norm, eps, d);
            self.mm(&l.wq, &xn, n, chunk, &mut q);
            self.mm(&l.wk, &xn, n, chunk, &mut k);
            self.mm(&l.wv, &xn, n, chunk, &mut v);
            let inv = if l.local { &self.inv_freq_local } else { &self.inv_freq };
            // per-head RMSNorm of Q and K, then RoPE (NeoX pairs), as gemma-embedding.cpp does
            q.par_chunks_mut(qd).enumerate().for_each(|(i, row)| {
                for h in row.chunks_mut(hd) {
                    rms_inplace(h, &l.q_norm, eps);
                    rope(h, i, inv, false, 1.0);
                }
            });
            k.par_chunks_mut(kd).enumerate().for_each(|(i, row)| {
                for h in row.chunks_mut(hd) {
                    rms_inplace(h, &l.k_norm, eps);
                    if !planted(6) {
                        rope(h, i, inv, false, 1.0);
                    }
                }
            });
            let half = if l.local { Some(self.cfg.n_swa / 2) } else { None };
            attention(&q, &k, &v, n, nh, nkv, hd, scale, half, &mut ctx);
            self.mm(&l.wo, &ctx, n, chunk, &mut o);
            // post-attention norm, then the residual
            o.par_chunks_mut(d).zip(x.par_chunks_mut(d)).for_each(|(orow, xrow)| {
                rms_inplace(orow, &l.post_attn_norm, eps);
                xrow.iter_mut().zip(orow.iter()).for_each(|(a, b)| *a += b);
            });
            rmsnorm_rows(&mut xn, &x, &l.ffn_norm, eps, d);
            self.mm(&l.gate, &xn, n, chunk, &mut g);
            self.mm(&l.up, &xn, n, chunk, &mut u);
            gelu_mul(&mut g, &u);
            self.mm(&l.down, &g, n, chunk, &mut o);
            o.par_chunks_mut(d).zip(x.par_chunks_mut(d)).for_each(|(orow, xrow)| {
                rms_inplace(orow, &l.post_ffn_norm, eps);
                xrow.iter_mut().zip(orow.iter()).for_each(|(a, b)| *a += b);
            });
        }
        let mut out = vec![0f32; n * d];
        rmsnorm_rows(&mut out, &x, &self.out_norm, eps, d);
        out
    }

    // ------------------------------------------------------------------ outputs

    /// The pooled embedding of `ids` (not normalised: the caller does, as the llama.cpp server does).
    pub fn embed_ids(&self, ids: &[u32], chunk: usize) -> Result<Vec<f32>, String> {
        let Output::Pooled(kind) = self.output else {
            return Err(bad("this model is a reranker, not an embeddings model"));
        };
        let h = self.forward(ids, chunk)?;
        let d = self.out_dim(); // the model width, or the projected width of EmbeddingGemma 2
        let mut p = Pooler::new(kind, d);
        p.push(&h);
        let mut v = p.finish().ok_or_else(|| bad("text without tokens"))?;
        if let Some((d2, d3)) = &self.dense {
            // `build_dense_out`: dense_2 then dense_3, no bias, no activation in between
            let mut a = vec![0f32; d2.rows];
            self.mm(d2, &v, 1, 1, &mut a);
            if !planted(9) {
                let mut b = vec![0f32; d3.rows];
                self.mm(d3, &a, 1, 1, &mut b);
                v = b;
            }
        }
        if v.iter().any(|x| !x.is_finite()) {
            return Err(bad("the model produced non-finite values (numeric overflow)."));
        }
        Ok(v)
    }

    /// The relevance logit of a pair already turned into ids (`encode_pair`): CLS state, `tanh(cls · h + b)`, then the projection.
    pub fn rank_ids(&self, ids: &[u32], chunk: usize) -> Result<f32, String> {
        let Some(head) = &self.rank else {
            return Err(bad("this model has no classifier head"));
        };
        let h = self.forward(ids, chunk)?;
        let d = self.cfg.n_embd;
        let mut a = vec![0f32; d];
        self.mm(&head.cls, &h[..d], 1, 1, &mut a);
        if !head.cls_b.is_empty() {
            a.iter_mut().zip(&head.cls_b).for_each(|(x, b)| *x += b);
        }
        if !planted(8) {
            a.iter_mut().for_each(|x| *x = x.tanh());
        }
        let s = dot_f32(&head.out_w, &a) + head.out_b.first().copied().unwrap_or(0.0);
        if !s.is_finite() {
            return Err(bad("the model produced non-finite values (numeric overflow)."));
        }
        Ok(s)
    }

    pub fn is_reranker(&self) -> bool {
        self.output == Output::Rank
    }
}

// ---------------------------------------------------------------------- numeric pieces (plain f32 code, tested against f64)

/// `ggml_norm` + mul + add: mean and variance in f64, `1/sqrt(var + eps)`, then `(x - mean) * inv * w + b`.
pub(crate) fn layernorm_row(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len();
    let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64) as f32;
    let var = (x.iter().map(|&v| { let t = f64::from(v - mean); t * t }).sum::<f64>() / n as f64) as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn layernorm_rows(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], eps: f32, d: usize) {
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| layernorm_row(o, r, w, b, eps));
}

/// RMSNorm as `ggml_rms_norm` + mul (the Gemma weights already carry the +1 of the original model).
fn rmsnorm_rows(out: &mut [f32], x: &[f32], w: &[f32], eps: f32, d: usize) {
    out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| super::rmsnorm(o, r, w, eps));
}

fn rms_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    let ss = dot_f32(v, v) / v.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for (x, wv) in v.iter_mut().zip(w) {
        *x = *x * inv * wv;
    }
}

fn add_bias(x: &mut [f32], b: &[f32], width: usize) {
    x.par_chunks_mut(width).for_each(|row| row.iter_mut().zip(b).for_each(|(a, c)| *a += c));
}

/// The tanh-form GELU of ggml (`gelu_mul` with a vector of ones).
fn gelu(h: &mut [f32]) {
    if planted(3) {
        h.iter_mut().for_each(|v| *v = v.max(0.0)); // planted: ReLU instead of GELU
        return;
    }
    h.par_chunks_mut(4096).for_each(|c| {
        let ones = vec![1f32; c.len()];
        gelu_mul(c, &ones);
    });
}

/// Bidirectional attention. `q`: n x (n_head*hd); `k`, `v`: n x (n_kv*hd); `half`: a symmetric window (`|i - j| <= half`), or all.
/// Scores are `dot(q, k) * scale` in f32, softmax with the max subtracted, the sum in f64.
pub(crate) fn attention(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, n_kv: usize, hd: usize, scale: f32, half: Option<usize>, out: &mut [f32]) {
    let (qs, ks) = (n_head * hd, n_kv * hd);
    let scale = if planted(1) { 1.0 } else { scale }; // planted: the 1/sqrt(head_dim) scale is forgotten
    let half = half.map(|w| if planted(5) { w + 1 } else { w }); // planted: the window is one position too wide
    let group = n_head / n_kv;
    out.par_chunks_mut(qs).enumerate().for_each(|(i, orow)| {
        let (lo, hi) = match half {
            Some(w) => (i.saturating_sub(w), (i + w).min(n - 1)),
            None => (0, n - 1),
        };
        let mut sc = vec![0f32; hi - lo + 1];
        for h in 0..n_head {
            let kvh = h / group;
            let qi = &q[i * qs + h * hd..i * qs + (h + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            for j in lo..=hi {
                let s = dot_f32(qi, &k[j * ks + kvh * hd..j * ks + (kvh + 1) * hd]) * scale;
                sc[j - lo] = s;
                max = max.max(s);
            }
            let mut sum = 0f64;
            for s in sc.iter_mut() {
                *s = (*s - max).exp();
                sum += f64::from(*s);
            }
            let inv = (1.0 / sum) as f32;
            let o = &mut orow[h * hd..(h + 1) * hd];
            o.iter_mut().for_each(|x| *x = 0.0);
            for j in lo..=hi {
                let p = sc[j - lo] * inv;
                let vj = &v[j * ks + kvh * hd..j * ks + (kvh + 1) * hd];
                for (a, b) in o.iter_mut().zip(vj) {
                    *a += p * b;
                }
            }
        }
    });
}
