//! EmbeddingGemma 2 (`gemma-embedding2`, round a76, EXPERIMENTAL): the text half of Google's second embedding model, a Gemma 4 style
//! ENCODER. It is not the Gemma 3 style encoder of EmbeddingGemma 300M that `mod.rs` has (`forward_gemma`); what differs:
//!
//! - two layer kinds from `attention.sliding_window_pattern` (a bool array, true = sliding; 5 of every 6 in the real file). A sliding layer
//!   has heads of `attention.key_length_swa` (256) and the RoPE base `rope.freq_base_swa`; a full layer has heads of `attention.key_length`
//!   (512) and `rope.freq_base`. `attention.head_count_kv` is an ARRAY (2 on the sliding layers, 1 on the full ones), 4 query heads on both;
//! - the window of a sliding layer is SYMMETRIC (`|i - j| <= sliding_window / 2`) and nothing is causal: a token sees later tokens;
//! - Q and K: learned RMS norm per head, then RoPE (NeoX pairs over the whole head); V: RMS norm per head WITHOUT a weight; no attention
//!   scale (1.0: the Q norm makes `1 / sqrt(head)` unnecessary);
//! - a per-layer input branch after the feed-forward block: `x += post_norm(proj(gelu(inp_gate x) * ple[l]))`, where `ple[l]` is slice `l`
//!   of ONE projection of the (scaled) input embeddings, `per_layer_model_proj`, times `1 / sqrt(n_embd)` and RMS-normed with
//!   `per_layer_proj_norm`. Unlike the Gemma 4 E models there is no second token table;
//! - a learned scalar per layer (`layer_output_scale`) multiplies the state at the end of the layer;
//! - the final states are normed and projected from `embedding_length` (512) to `embedding_length_out` (768) per token; the mean of those
//!   rows is the vector (llama.cpp pools after the projection; the caller normalises, as the llama.cpp server does).
//!
//! Written from llama.cpp b13683, `src/models/gemma-embedding2.cpp` (whole file), `llama-hparams.h` `is_masked_swa`
//! (`LLAMA_SWA_TYPE_SYMMETRIC`), `llama-model.cpp` `load_swa_pattern` and `get_rope_params`, `llama-vocab.cpp` (tokenizer model `gemma4`:
//! the BOS is always added). NOT compiled and NOT run by its author; only the real file against `llama-server --embedding` decides.
//!
//! Picture and sound (the `mmproj` file, towers `gemma4v` and `gemma4a`) are NOT here: text only.
//!
//! Memory: the slices of `per_layer_model_proj` are multiplied one layer at a time (a view of `n_embd_per_layer` rows of the tensor), so a
//! token never holds `n_layer` slices at once.

use rayon::prelude::*;

use super::super::{load_tensor, load_vec, rope, Tensor};
use super::{meta_u64, rms_inplace, rmsnorm_rows, EncConfig, Encoder, Kind, Layers, Output, Tok};
use crate::{
    embeddings::Pooling,
    native::{
        gguf::{Gguf, Value},
        quant::{dequant_row, dot_f32},
        tokenizer::Tokenizer,
        vmath::gelu_mul,
    },
};

#[cfg(test)]
#[path = "gemma2_tests.rs"]
mod tests;

/// `general.architecture` of the file.
pub(crate) const ARCH: &str = "gemma-embedding2";

/// The longest input the own engine takes: the card of `google/embeddinggemma-2` says "8K token context window" (8,192), while the GGUF
/// header carries `context_length = 262144` (the size of the vocabulary's position range, not what the model was trained for).
pub(crate) const CARD_CONTEXT: usize = 8192;

/// `load_swa_pattern(ml, 6)`: when the file has no bool array, layers `il % 6 < 5` slide and every 6th is full.
const DEFAULT_PATTERN: usize = 6;

/// Planted defects of round a76 (`BURITI_PLANT_A76_EMBG2=<n>`, tests only, read ONCE per process; run the tests of
/// `encoder::gemma2::tests::a76_embg2_` from the built test executable with the variable set: each id must make at least one fail).
///  1 causal mask (no token sees a later one)         2 one-sided window in the sliding layers
///  3 the V norm is skipped                            4 the per-layer branch is skipped
///  5 the layer output scale is skipped                6 a sliding layer gets the RoPE base of the full ones
///  7 the final norm is skipped                        8 the per-layer input is taken from the current state, not from the input embeddings
///  9 the per-layer slice of the NEXT layer is used   10 K is not rotated
/// 11 the `sqrt(n_embd)` scale of the embeddings is forgotten
/// 12 the EOS is not appended although the file asks for it
#[cfg(test)]
fn g2_plant() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A76_EMBG2").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
fn g2_plant() -> u32 {
    0
}

pub(super) struct G2Layer {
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
    /// the per-layer branch: `inp_gate` (n_embd -> n_per_layer), `proj` (n_per_layer -> n_embd) and the norm after it
    inp_gate: Tensor,
    proj: Tensor,
    post_norm: Vec<f32>,
    /// rows `[l * n_per_layer, (l + 1) * n_per_layer)` of `per_layer_model_proj.weight`: a VIEW into the file (never repacked)
    ple_rows: Tensor,
    out_scale: f32,
    /// sliding window, the head size and the RoPE base of the sliding kind
    local: bool,
    n_head: usize,
    n_kv: usize,
    hd: usize,
}

/// What `Layers::Gemma2` holds.
pub(super) struct G2 {
    layers: Vec<G2Layer>,
    /// `per_layer_proj_norm.weight` (n_per_layer values, the same for every layer)
    ple_norm: Vec<f32>,
    /// `output.weight`: n_embd -> n_out, applied to every final state
    out_proj: Tensor,
    pub(super) n_out: usize,
    n_per_layer: usize,
    inv_freq_full: Vec<f32>,
    inv_freq_swa: Vec<f32>,
    /// widest Q (heads x head size) and widest K/V row over the layers: the sizes of the attention buffers
    qd_max: usize,
    kd_max: usize,
    /// f32 values the working buffers of one pass take per input token (see `forward`)
    pub(super) act: usize,
}

impl Encoder {
    /// Width of the vectors `embed_ids` returns: the model width, except for EmbeddingGemma 2, whose states are projected (512 -> 768).
    pub fn out_dim(&self) -> usize {
        match &self.layers {
            Layers::Gemma2(m) => m.n_out,
            _ => self.cfg.n_embd,
        }
    }

    /// f32 values of working memory one input token takes in a forward pass (the old estimate of the callers for the other encoders).
    pub fn act_f32_per_token(&self) -> usize {
        match &self.layers {
            Layers::Gemma2(m) => m.act,
            _ => 8 * self.cfg.n_embd + self.cfg.n_ff,
        }
    }
}

fn bad(what: &str) -> String {
    format!("inconsistent hyperparameters in the model ({what})")
}

/// The values of an array key (`attention.head_count_kv`) or one scalar repeated `n` times.
fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    let v = g.meta.get(key).ok_or_else(|| format!("missing metadata: {key}"))?;
    if let Some(x) = v.as_u64() {
        return Ok(vec![x as usize; n]);
    }
    let a: Vec<Option<u64>> = v.map_arr(|x| x.as_u64()).ok_or_else(|| bad(key))?;
    if a.len() < n || a.iter().take(n).any(|x| x.is_none()) {
        return Err(format!("inconsistent hyperparameters in the model ({key} has {} values for {n} layers)", a.len()));
    }
    Ok(a.iter().take(n).map(|x| x.unwrap_or(0) as usize).collect())
}

/// Which layers slide: the bool array of the file (true = sliding), else a pattern number (`il % p < p - 1`; 0 = every layer), else 6.
fn sliding_layers(g: &Gguf, key: &str, n: usize) -> Result<Vec<bool>, String> {
    let by_pattern = |p: usize| -> Vec<bool> { (0..n).map(|il| p == 0 || il % p < p - 1).collect() };
    let Some(v) = g.meta.get(key) else {
        return Ok(by_pattern(DEFAULT_PATTERN));
    };
    if let Some(p) = v.as_u64() {
        return Ok(by_pattern(p as usize));
    }
    // a converter may write the flags as bools, as 0/1 or as the words "true"/"false"
    let flags: Vec<Option<bool>> = v
        .map_arr(|x| x.as_bool().or_else(|| x.as_u64().map(|u| u != 0)).or_else(|| match x.as_str() {
            Some("true") => Some(true),
            Some("false") => Some(false),
            _ => None,
        }))
        .ok_or_else(|| bad(key))?;
    if flags.len() < n || flags.iter().take(n).any(|f| f.is_none()) {
        return Err(bad(key));
    }
    Ok(flags.iter().take(n).map(|f| f.unwrap_or(false)).collect())
}

fn rope_table(theta: f32, hd: usize) -> Vec<f32> {
    (0..hd / 2).map(|i| theta.powf(-(2.0 * i as f32) / hd as f32)).collect()
}

/// `ggml_rms_norm` without a weight: `x / sqrt(mean(x^2) + eps)`, in place (the V heads).
fn rms_unweighted(v: &mut [f32], eps: f32) {
    let ss = dot_f32(v, v) / v.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Builds the encoder from a `gemma-embedding2` file. `repack`: reorder the layer matrices for the faster kernels (as the other loaders).
pub(super) fn load(g: Gguf, repack: bool) -> Result<Encoder, String> {
    let key = |k: &str| format!("{ARCH}.{k}");
    let opt = |k: &str| meta_u64(&g, &key(k)).map(|x| x as usize);
    let need = |k: &str| opt(k).ok_or_else(|| format!("missing metadata: {}", key(k)));
    let n_layer = need("block_count")?;
    let n_embd = need("embedding_length")?;
    let n_ff = need("feed_forward_length")?;
    let n_per_layer = need("embedding_length_per_layer_input")?;
    let n_swa = need("attention.sliding_window")?;
    let hd_full = need("attention.key_length")?;
    let hd_swa = opt("attention.key_length_swa").unwrap_or(hd_full);
    let n_out = opt("embedding_length_out").filter(|&x| x > 0).unwrap_or(n_embd);
    if n_layer == 0 || n_layer > 512 || n_embd == 0 || n_ff == 0 || n_per_layer == 0 || n_swa == 0 {
        return Err(bad("block_count / embedding_length / feed_forward_length / embedding_length_per_layer_input / sliding_window"));
    }
    for hd in [hd_full, hd_swa] {
        if hd == 0 || hd % 2 != 0 {
            return Err(format!("{ARCH}: head dimension {hd} is not supported"));
        }
    }
    // llama.cpp refuses a file whose V heads are not as wide as its K heads, for both kinds
    for (k, want) in [("attention.value_length", hd_full), ("attention.value_length_swa", hd_swa)] {
        if opt(k).is_some_and(|v| v != want) {
            return Err(format!("{}: differs from the key length {want}: not supported", key(k)));
        }
    }
    // the whole head is rotated (`rope.dimension_count` = the head size in the real file); a partial rotation is not written here
    for (k, want) in [("rope.dimension_count", hd_full), ("rope.dimension_count_swa", hd_swa)] {
        if opt(k).is_some_and(|v| v != want) {
            return Err(format!("{}: differs from the head dimension {want}: not supported", key(k)));
        }
    }
    if g.tensors.contains_key("rope_freqs.weight") {
        return Err(format!("{ARCH}: the file has `rope_freqs.weight` (per-frequency RoPE factors), which this loader does not apply"));
    }
    if g.meta.get(&key("attention.causal")).and_then(Value::as_bool).unwrap_or(false) {
        return Err(format!("{ARCH}: a causal file is not an encoder this module runs"));
    }
    match opt("pooling_type") {
        None | Some(1) => {}
        Some(p) => return Err(format!("pooling type {p} is not supported by the encoder path")),
    }
    let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
    let kvs = per_layer(&g, &key("attention.head_count_kv"), n_layer)?;
    let local = sliding_layers(&g, &key("attention.sliding_window_pattern"), n_layer)?;
    for il in 0..n_layer {
        if heads[il] == 0 || kvs[il] == 0 || heads[il] % kvs[il] != 0 {
            return Err(bad("attention.head_count / attention.head_count_kv"));
        }
    }
    let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
    let theta_full = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
    let theta_swa = g.f64(&key("rope.freq_base_swa")).unwrap_or(10000.0) as f32;
    let n_ctx_train = opt("context_length").unwrap_or(CARD_CONTEXT).min(CARD_CONTEXT);

    // tokenizer: the Gemma 4 BPE (`tokenizer.ggml.model = gemma4`). llama.cpp b13683 adds the BOS for this tokenizer whatever the file
    // says ("override ... to 'true' for Gemma4"), and the EOS only when `add_eos_token` is true.
    let tok = Tokenizer::from_gguf(&g)?;
    let n_vocab = tok.vocab_size();
    let tok_model = g.meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
    let flag = |k: &str| g.meta.get(k).and_then(Value::as_bool);
    let add_bos = tok_model == "gemma4" || flag("tokenizer.ggml.add_bos_token").unwrap_or(true);
    let add_eos = flag("tokenizer.ggml.add_eos_token").unwrap_or(false) && g2_plant() != 12;
    let bos = if add_bos { meta_u64(&g, "tokenizer.ggml.bos_token_id").map(|x| x as u32).or_else(|| tok.bos()) } else { None };
    let eos = if add_eos { meta_u64(&g, "tokenizer.ggml.eos_token_id").map(|x| x as u32) } else { None };
    if add_bos && bos.is_none() {
        return Err("GGUF without a BOS token".to_string());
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

    let embd = load_tensor(&g, "token_embd.weight")?;
    if embd.cols != n_embd || embd.rows < n_vocab {
        return Err(format!("token_embd.weight has {} x {}; the model needs {n_vocab} x {n_embd}", embd.rows, embd.cols));
    }
    let out_norm = vecn("output_norm.weight", n_embd)?;
    let out_proj = mat("output.weight", n_out, n_embd)?;
    let ple_all = mat("per_layer_model_proj.weight", n_per_layer * n_layer, n_embd)?;
    let ple_norm = vecn("per_layer_proj_norm.weight", n_per_layer)?;

    let mut layers = Vec::with_capacity(n_layer);
    let (mut qd_max, mut kd_max) = (0usize, 0usize);
    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        let hd = if local[il] { hd_swa } else { hd_full };
        let (nh, nkv) = (heads[il], kvs[il]);
        let (qd, kd) = (nh * hd, nkv * hd);
        qd_max = qd_max.max(qd);
        kd_max = kd_max.max(kd);
        let scale = vecn(&p("layer_output_scale.weight"), 1)?;
        layers.push(G2Layer {
            attn_norm: vecn(&p("attn_norm.weight"), n_embd)?,
            wq: mat(&p("attn_q.weight"), qd, n_embd)?,
            wk: mat(&p("attn_k.weight"), kd, n_embd)?,
            wv: mat(&p("attn_v.weight"), kd, n_embd)?,
            q_norm: vecn(&p("attn_q_norm.weight"), hd)?,
            k_norm: vecn(&p("attn_k_norm.weight"), hd)?,
            wo: mat(&p("attn_output.weight"), n_embd, qd)?,
            post_attn_norm: vecn(&p("post_attention_norm.weight"), n_embd)?,
            ffn_norm: vecn(&p("ffn_norm.weight"), n_embd)?,
            gate: mat(&p("ffn_gate.weight"), n_ff, n_embd)?,
            up: mat(&p("ffn_up.weight"), n_ff, n_embd)?,
            down: mat(&p("ffn_down.weight"), n_embd, n_ff)?,
            post_ffn_norm: vecn(&p("post_ffw_norm.weight"), n_embd)?,
            inp_gate: mat(&p("inp_gate.weight"), n_per_layer, n_embd)?,
            proj: mat(&p("proj.weight"), n_embd, n_per_layer)?,
            post_norm: vecn(&p("post_norm.weight"), n_embd)?,
            // slice `il` of the projection of the input embeddings: the same bytes, `n_per_layer` rows further on for each layer
            ple_rows: Tensor { dtype: ple_all.dtype, rows: n_per_layer, cols: ple_all.cols, off: ple_all.off + il * n_per_layer * ple_all.row_bytes, row_bytes: ple_all.row_bytes, rep: None },
            out_scale: scale[0],
            local: local[il],
            n_head: nh,
            n_kv: nkv,
            hd,
        });
    }

    // x, xn, o and the kept input embeddings (4 x n_embd), q and ctx (2 x the widest Q), k and v (2 x the widest K), gate and up
    // (2 x n_ff), the per-layer slice and its gate (2 x n_per_layer) and the projected output row (n_out)
    let act = 4 * n_embd + 2 * qd_max + 2 * kd_max + 2 * n_ff + 2 * n_per_layer + n_out;
    let m = G2 {
        layers,
        ple_norm,
        out_proj,
        n_out,
        n_per_layer,
        inv_freq_full: rope_table(theta_full, hd_full),
        inv_freq_swa: rope_table(theta_swa, hd_swa),
        qd_max,
        kd_max,
        act,
    };
    let mut e = Encoder {
        // the Gemma family of encoders; the layer list says which of the two it is
        kind: Kind::Gemma,
        // `n_head`, `n_kv` and `head_dim` are the ones of the FULL layers' kind where they differ per layer (first layer for the heads)
        cfg: EncConfig { n_layer, n_embd, n_ff, n_head: heads[0], n_kv: kvs.iter().copied().max().unwrap_or(1), head_dim: hd_full, eps, n_ctx_train, n_vocab, n_swa },
        output: Output::Pooled(Pooling::Mean),
        tok: Tok::Spm { tok: Box::new(tok), bos, eos },
        embd,
        pos: None,
        type_row: Vec::new(),
        type_row1: Vec::new(),
        pair_types: true,
        embd_norm_w: Vec::new(),
        embd_norm_b: Vec::new(),
        out_norm,
        layers: Layers::Gemma2(Box::new(m)),
        dense: None,
        rank: None,
        inv_freq: Vec::new(),
        inv_freq_local: Vec::new(),
        source_name: String::new(),
        g,
    };
    if repack {
        let g = &e.g;
        if let Layers::Gemma2(m) = &mut e.layers {
            for l in &mut m.layers {
                for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.gate, &mut l.up, &mut l.down, &mut l.inp_gate, &mut l.proj] {
                    t.repack_release(g);
                }
            }
        }
    }
    Ok(e)
}

/// Bidirectional attention with NO scale on the scores (`f_attention_scale = 1.0`). `q`: n x (n_head * hd); `k`, `v`: n x (n_kv * hd);
/// `half`: the symmetric window of a sliding layer (`|i - j| <= half`), or every token. Scores in f32, softmax with the max subtracted,
/// the sum in f64 (the same arithmetic as `super::attention`).
#[allow(clippy::too_many_arguments)]
fn attention2(q: &[f32], k: &[f32], v: &[f32], n: usize, n_head: usize, n_kv: usize, hd: usize, half: Option<usize>, out: &mut [f32]) {
    let (qs, ks) = (n_head * hd, n_kv * hd);
    let group = n_head / n_kv;
    let plant = g2_plant();
    out.par_chunks_mut(qs).enumerate().for_each(|(i, orow)| {
        let (lo, mut hi) = match half {
            Some(w) => (i.saturating_sub(w), (i + w).min(n - 1)),
            None => (0, n - 1),
        };
        if plant == 1 || (plant == 2 && half.is_some()) {
            hi = i; // planted: a decoder's mask (1), or a window that only looks back (2)
        }
        let mut sc = vec![0f32; hi - lo + 1];
        for h in 0..n_head {
            let kvh = h / group;
            let qi = &q[i * qs + h * hd..i * qs + (h + 1) * hd];
            let mut max = f32::NEG_INFINITY;
            for j in lo..=hi {
                let s = dot_f32(qi, &k[j * ks + kvh * hd..j * ks + (kvh + 1) * hd]);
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

/// The projected final state of every token (`n x n_out`). `chunk` = tokens per multiplication call (any value gives the same bits).
/// Called by `Encoder::forward`, which has already checked the ids.
pub(super) fn forward(e: &Encoder, m: &G2, ids: &[u32], chunk: usize) -> Vec<f32> {
    let (n, d) = (ids.len(), e.cfg.n_embd);
    let (eps, ff, np) = (e.cfg.eps, e.cfg.n_ff, m.n_per_layer);
    let plant = g2_plant();
    let mmap = &e.g.mmap[..];
    let mut x = vec![0f32; n * d];
    let embed_scale = if plant == 11 { 1.0 } else { (d as f32).sqrt() };
    for (i, &id) in ids.iter().enumerate() {
        let row = &mut x[i * d..(i + 1) * d];
        dequant_row(e.embd.dtype, e.embd.row(mmap, id as usize), row);
        row.iter_mut().for_each(|v| *v *= embed_scale);
    }
    // the per-layer inputs come from the INPUT embeddings (`build_inp_per_layer(inpL)` runs before the first layer)
    let x0 = x.clone();
    let mut xn = vec![0f32; n * d];
    let mut o = vec![0f32; n * d];
    let (mut q, mut ctx) = (vec![0f32; n * m.qd_max], vec![0f32; n * m.qd_max]);
    let (mut k, mut v) = (vec![0f32; n * m.kd_max], vec![0f32; n * m.kd_max]);
    let (mut gt, mut up) = (vec![0f32; n * ff], vec![0f32; n * ff]);
    let (mut ple, mut pg) = (vec![0f32; n * np], vec![0f32; n * np]);
    let ple_scale = 1.0 / (d as f32).sqrt();
    let n_layer = m.layers.len();
    for (li, l) in m.layers.iter().enumerate() {
        let hd = l.hd;
        let (qd, kd) = (l.n_head * hd, l.n_kv * hd);
        let (q, ctx) = (&mut q[..n * qd], &mut ctx[..n * qd]);
        let (k, v) = (&mut k[..n * kd], &mut v[..n * kd]);

        // ---- attention
        rmsnorm_rows(&mut xn, &x, &l.attn_norm, eps, d);
        e.mm(&l.wq, &xn, n, chunk, q);
        e.mm(&l.wk, &xn, n, chunk, k);
        e.mm(&l.wv, &xn, n, chunk, v);
        let inv = if l.local && plant != 6 { &m.inv_freq_swa } else { &m.inv_freq_full };
        // planted 6 on a sliding layer: the table of the full layers has another length, so only its first half-head of entries is used
        let inv = &inv[..hd / 2];
        q.par_chunks_mut(qd).enumerate().for_each(|(i, row)| {
            for h in row.chunks_mut(hd) {
                rms_inplace(h, &l.q_norm, eps);
                rope(h, i, inv, false, 1.0);
            }
        });
        k.par_chunks_mut(kd).enumerate().for_each(|(i, row)| {
            for h in row.chunks_mut(hd) {
                rms_inplace(h, &l.k_norm, eps);
                if plant != 10 {
                    rope(h, i, inv, false, 1.0);
                }
            }
        });
        if plant != 3 {
            v.par_chunks_mut(kd).for_each(|row| {
                for h in row.chunks_mut(hd) {
                    rms_unweighted(h, eps);
                }
            });
        }
        let half = if l.local { Some(e.cfg.n_swa / 2) } else { None };
        attention2(q, k, v, n, l.n_head, l.n_kv, hd, half, ctx);
        e.mm(&l.wo, ctx, n, chunk, &mut o);
        // post-attention norm, then the residual
        o.par_chunks_mut(d).zip(x.par_chunks_mut(d)).for_each(|(orow, xrow)| {
            rms_inplace(orow, &l.post_attn_norm, eps);
            xrow.iter_mut().zip(orow.iter()).for_each(|(a, b)| *a += b);
        });

        // ---- feed-forward: gelu(gate x) * (up x), down, post norm, residual
        rmsnorm_rows(&mut xn, &x, &l.ffn_norm, eps, d);
        e.mm(&l.gate, &xn, n, chunk, &mut gt);
        e.mm(&l.up, &xn, n, chunk, &mut up);
        gelu_mul(&mut gt, &up);
        e.mm(&l.down, &gt, n, chunk, &mut o);
        o.par_chunks_mut(d).zip(x.par_chunks_mut(d)).for_each(|(orow, xrow)| {
            rms_inplace(orow, &l.post_ffn_norm, eps);
            xrow.iter_mut().zip(orow.iter()).for_each(|(a, b)| *a += b);
        });

        // ---- per-layer branch: x += post_norm(proj(gelu(inp_gate x) * ple[l]))
        if plant != 4 {
            let rows = if plant == 9 { &m.layers[(li + 1) % n_layer].ple_rows } else { &l.ple_rows };
            // ple[l] = rms_norm(slice l of per_layer_model_proj(input embeddings) / sqrt(n_embd)) * per_layer_proj_norm
            e.mm(rows, if plant == 8 { &x } else { &x0 }, n, chunk, &mut ple);
            ple.par_chunks_mut(np).for_each(|row| {
                row.iter_mut().for_each(|t| *t *= ple_scale);
                rms_inplace(row, &m.ple_norm, eps);
            });
            e.mm(&l.inp_gate, &x, n, chunk, &mut pg);
            gelu_mul(&mut pg, &ple);
            e.mm(&l.proj, &pg, n, chunk, &mut o);
            o.par_chunks_mut(d).zip(x.par_chunks_mut(d)).for_each(|(orow, xrow)| {
                rms_inplace(orow, &l.post_norm, eps);
                xrow.iter_mut().zip(orow.iter()).for_each(|(a, b)| *a += b);
            });
        }

        // ---- the learned scalar of the layer
        if plant != 5 {
            let s = l.out_scale;
            x.iter_mut().for_each(|t| *t *= s);
        }
    }
    // final norm, then the projection of EVERY state (llama.cpp pools the projected rows)
    if plant == 7 {
        xn.copy_from_slice(&x);
    } else {
        rmsnorm_rows(&mut xn, &x, &e.out_norm, eps, d);
    }
    let mut out = vec![0f32; n * m.n_out];
    e.mm(&m.out_proj, &xn, n, chunk, &mut out);
    out
}
