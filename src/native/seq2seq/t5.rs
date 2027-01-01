//! T5 encoder-decoder (Raffel et al. 2020) with the T5 v1.1 details MADLAD-400 uses: gated GELU (tanh) feed forward without biases, T5
//! RMS norm (no mean, no bias), pre-norm residual blocks, NO `1/sqrt(d)` scaling of the attention scores, the relative position bias of
//! layer 0 shared by every layer (one table for the encoder, one for the decoder self attention, none for the cross attention), and a
//! separate output matrix (`tie_word_embeddings = false`, so the decoder states are NOT scaled by `d_model^-0.5`).
//!
//! Sources followed: Hugging Face transformers v4.57.1 `modeling_t5.py` (`T5LayerNorm.forward`, `T5DenseGatedActDense.forward`,
//! `T5Attention._relative_position_bucket`, `T5Attention.compute_bias`, `T5Attention.forward`, `T5Block.forward`, `T5Stack.forward`,
//! `T5ForConditionalGeneration.forward`) and, for the tensor names, llama.cpp b13683 (`src/models/t5.cpp`, `src/llama-arch.cpp`:
//! `enc.blk.N.*`, `dec.blk.N.*`, `dec.blk.N.cross_attn_*`, `enc.output_norm`, `dec.output_norm`, `output`).
//!
//! The decoder runs one or many positions with the same code (`decode`), so a cached step gives bit for bit what an uncached pass gives.

use rayon::prelude::*;

use super::super::{load_tensor, load_vec, matmat_mm, rmsnorm, Tensor};
use super::{plant, tok::MtTok};
use crate::native::{
    gguf::{Gguf, Value},
    quant::{dequant_row, dot_f32},
    vmath::gelu_mul,
};

/// Largest distance with its own bucket (`relative_attention_max_distance`; the GGUF does not carry it, llama.cpp hard-codes the same).
const MAX_DIST: f32 = 128.0;
const DEFAULT_BUCKETS: usize = 32;
/// Rows multiplied at once.
const CHUNK: usize = 32;
/// Limits of a file this module accepts: far above any published T5, low enough that no size computation overflows.
const MAX_LAYERS: usize = 256;
const MAX_DIM: usize = 1 << 17;

#[derive(Clone, Debug)]
pub struct T5Config {
    pub n_enc: usize,
    pub n_dec: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub head_dim: usize,
    pub n_buckets: usize,
    pub eps: f32,
    /// the token the decoder starts with
    pub start: u32,
}

struct Attn {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
}

struct Ff {
    norm: Vec<f32>,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

struct EncLayer {
    norm: Vec<f32>,
    attn: Attn,
    ff: Ff,
}

struct DecLayer {
    norm: Vec<f32>,
    attn: Attn,
    cross_norm: Vec<f32>,
    cross: Attn,
    ff: Ff,
}

pub struct T5 {
    pub cfg: T5Config,
    pub tok: MtTok,
    g: Gguf,
    embd: Tensor,
    output: Tensor,
    enc: Vec<EncLayer>,
    dec: Vec<DecLayer>,
    enc_norm: Vec<f32>,
    dec_norm: Vec<f32>,
    /// `[bucket][head]` of layer 0, shared by all the layers of the stack
    enc_rel: Vec<f32>,
    dec_rel: Vec<f32>,
}

/// Keys and values of the source text, one pair per decoder layer: computed once per sentence.
pub struct Cross {
    pub(super) n: usize,
    pub(super) kv: Vec<(Vec<f32>, Vec<f32>)>,
}

/// Keys and values of the tokens already decoded.
#[derive(Clone)]
pub struct SelfCache {
    pub(super) n: usize,
    pub(super) kv: Vec<(Vec<f32>, Vec<f32>)>,
}

impl SelfCache {
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.n
    }
}

/// The relative position bias: the table `[bucket][head]` and the bucket of a (query, key) pair.
#[derive(Clone, Copy)]
pub(super) struct Bias<'a> {
    table: &'a [f32],
    of: &'a (dyn Fn(usize, usize) -> usize + Sync),
}

/// True when the GGUF is an encoder-decoder T5 with a SentencePiece unigram tokenizer.
pub fn supports(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(Value::as_str) == Some("t5") && g.meta.get("tokenizer.ggml.model").and_then(Value::as_str) == Some("t5")
}

impl T5 {
    pub fn load(path: &std::path::Path) -> Result<T5, String> {
        T5::from_gguf(Gguf::open_weights(path)?, true)
    }

    pub fn from_gguf(g: Gguf, repack: bool) -> Result<T5, String> {
        if !supports(&g) {
            return Err("not a T5 translation model (architecture t5 with a t5 tokenizer)".to_string());
        }
        let get = |k: &str| g.meta.get(&format!("t5.{k}")).and_then(Value::as_u64).map(|v| usize::try_from(v).unwrap_or(usize::MAX));
        let need = |k: &str| get(k).ok_or_else(|| format!("missing metadata: t5.{k}"));
        let n_enc = need("block_count")?;
        // llama.cpp: without the key the decoder has as many layers as the encoder
        let n_dec = get("decoder_block_count").unwrap_or(n_enc);
        let n_embd = need("embedding_length")?;
        let n_ff = need("feed_forward_length")?;
        let n_head = need("attention.head_count")?;
        let head_dim = get("attention.key_length").unwrap_or(if n_head > 0 { n_embd / n_head } else { 0 });
        let n_buckets = get("attention.relative_buckets_count").unwrap_or(DEFAULT_BUCKETS);
        let eps = g.f64("t5.attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32;
        let dim_ok = |v: usize| v > 0 && v <= MAX_DIM;
        let layers_ok = |v: usize| v > 0 && v <= MAX_LAYERS;
        if !layers_ok(n_enc) || !layers_ok(n_dec) || !dim_ok(n_embd) || !dim_ok(n_ff) || !dim_ok(n_head) || !dim_ok(head_dim) || !dim_ok(n_head * head_dim) || !(4..=4096).contains(&n_buckets) || n_buckets % 4 != 0 || !eps.is_finite() || eps <= 0.0 {
            return Err("inconsistent hyperparameters in the model".to_string());
        }
        // the bias of a table with this many exact buckets has no logarithmic part left: nothing published looks like that
        if (n_buckets / 2) as f32 >= MAX_DIST {
            return Err(format!("{n_buckets} relative position buckets are not supported"));
        }
        let tok = MtTok::from_gguf(&g)?;
        let vocab = tok.vocab_size();
        let start = g.meta.get("t5.decoder_start_token_id").and_then(Value::as_u64).unwrap_or(0);
        if start >= vocab as u64 {
            return Err("the start token of the decoder is outside the vocabulary".to_string());
        }
        let vecn = |name: &str| -> Result<Vec<f32>, String> {
            let v = load_vec(&g, name)?;
            if v.len() != n_embd {
                return Err(format!("{name} has {} values; expected {n_embd}", v.len()));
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
        if embd.cols != n_embd || embd.rows < vocab {
            return Err(format!("token_embd.weight has {} x {}; the model needs {vocab} x {n_embd}", embd.rows, embd.cols));
        }
        // a tied output needs the d_model^-0.5 scale of `T5ForConditionalGeneration.forward`: no such file was read, so it is refused
        if !g.tensors.contains_key("output.weight") {
            return Err("this T5 file has no output matrix (tied embeddings), which is not supported yet".to_string());
        }
        let output = load_tensor(&g, "output.weight")?;
        if output.cols != n_embd || output.rows < vocab || output.rows > embd.rows {
            return Err(format!("output.weight has {} x {}; the model needs {vocab} x {n_embd}", output.rows, output.cols));
        }
        let inner = n_head * head_dim;
        let attn = |p: &str| -> Result<Attn, String> {
            Ok(Attn {
                q: mat(&format!("{p}_q.weight"), inner, n_embd)?,
                k: mat(&format!("{p}_k.weight"), inner, n_embd)?,
                v: mat(&format!("{p}_v.weight"), inner, n_embd)?,
                o: mat(&format!("{p}_o.weight"), n_embd, inner)?,
            })
        };
        let ff = |p: &str| -> Result<Ff, String> {
            if !g.tensors.contains_key(&format!("{p}.ffn_gate.weight")) {
                return Err("this T5 file has a feed forward without gate (T5 v1.0), which is not supported yet".to_string());
            }
            Ok(Ff {
                norm: vecn(&format!("{p}.ffn_norm.weight"))?,
                gate: mat(&format!("{p}.ffn_gate.weight"), n_ff, n_embd)?,
                up: mat(&format!("{p}.ffn_up.weight"), n_ff, n_embd)?,
                down: mat(&format!("{p}.ffn_down.weight"), n_embd, n_ff)?,
            })
        };
        let rel = |stack: &str| -> Result<Vec<f32>, String> {
            // stored as {n_head, n_buckets} (ne0 = n_head): the heads of one bucket are contiguous
            let name = format!("{stack}.blk.0.attn_rel_b.weight");
            let t = load_tensor(&g, &name)?;
            if t.cols != n_head || t.rows != n_buckets {
                return Err(format!("{name} is {} x {}; expected {n_buckets} x {n_head}", t.rows, t.cols));
            }
            load_vec(&g, &name)
        };
        // only layer 0 may carry a table (umT5 has one per layer and would run wrong here)
        if g.tensors.contains_key("enc.blk.1.attn_rel_b.weight") || g.tensors.contains_key("dec.blk.1.attn_rel_b.weight") {
            return Err("this T5 file has one position bias per layer (umT5), which is not supported here".to_string());
        }
        let mut enc = Vec::with_capacity(n_enc);
        for i in 0..n_enc {
            let p = format!("enc.blk.{i}");
            enc.push(EncLayer { norm: vecn(&format!("{p}.attn_norm.weight"))?, attn: attn(&format!("{p}.attn"))?, ff: ff(&p)? });
        }
        let mut dec = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            let p = format!("dec.blk.{i}");
            dec.push(DecLayer {
                norm: vecn(&format!("{p}.attn_norm.weight"))?,
                attn: attn(&format!("{p}.attn"))?,
                cross_norm: vecn(&format!("{p}.cross_attn_norm.weight"))?,
                cross: attn(&format!("{p}.cross_attn"))?,
                ff: ff(&p)?,
            });
        }
        let (enc_rel, dec_rel) = (rel("enc")?, rel("dec")?);
        let (enc_norm, dec_norm) = (vecn("enc.output_norm.weight")?, vecn("dec.output_norm.weight")?);
        if repack {
            let one = |t: &mut Tensor| {
                t.repack_release(&g);
            };
            let all = |a: &mut Attn, f: &mut Ff| [&mut a.q, &mut a.k, &mut a.v, &mut a.o, &mut f.gate, &mut f.up, &mut f.down].into_iter().for_each(one);
            for l in &mut enc {
                all(&mut l.attn, &mut l.ff);
            }
            for l in &mut dec {
                all(&mut l.attn, &mut l.ff);
                [&mut l.cross.q, &mut l.cross.k, &mut l.cross.v, &mut l.cross.o].into_iter().for_each(one);
            }
        }
        let cfg = T5Config { n_enc, n_dec, n_embd, n_ff, n_head, head_dim, n_buckets, eps, start: start as u32 };
        Ok(T5 { cfg, tok, g, embd, output, enc, dec, enc_norm, dec_norm, enc_rel, dec_rel })
    }

    // ------------------------------------------------------------------ forward

    fn mm(&self, t: &Tensor, xs: &[f32], n: usize) -> Vec<f32> {
        let (rows, cols) = (t.rows, t.cols);
        let mut out = vec![0f32; n * rows];
        let mut a = 0;
        while a < n {
            let b = n.min(a + CHUNK);
            matmat_mm(&self.g.mmap[..], t, &xs[a * cols..b * cols], b - a, rows, &mut out[a * rows..b * rows]);
            a = b;
        }
        out
    }

    fn norm(&self, x: &[f32], w: &[f32]) -> Vec<f32> {
        let d = self.cfg.n_embd;
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| rmsnorm(o, r, w, self.cfg.eps));
        out
    }

    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        if let Some(bad) = ids.iter().find(|&&i| i as usize >= self.embd.rows) {
            return Err(format!("token id {bad} is outside the vocabulary"));
        }
        let mut x = vec![0f32; ids.len() * d];
        for (row, &id) in x.chunks_exact_mut(d).zip(ids) {
            dequant_row(self.embd.dtype, self.embd.row(&self.g.mmap[..], id as usize), row);
        }
        Ok(x)
    }

    /// `T5LayerFF.forward`: `x + down(gelu(gate(n)) * up(n))`, `n = norm(x)`.
    fn feed_forward(&self, f: &Ff, x: &mut [f32], n: usize) {
        let h = self.norm(x, &f.norm);
        let mut g = self.mm(&f.gate, &h, n);
        gelu_mul(&mut g, &self.mm(&f.up, &h, n));
        add(x, &self.mm(&f.down, &g, n));
    }

    /// The encoder states of `ids` (`ids.len() x n_embd`, after the final norm).
    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let n = ids.len();
        if n == 0 {
            return Err("text without tokens".to_string());
        }
        let mut x = self.embed(ids)?;
        // bucket of the offset key - query, from -(n-1) to n-1
        let table: Vec<usize> = (0..2 * n - 1).map(|o| bucket(o as i64 - (n as i64 - 1), self.cfg.n_buckets, true)).collect();
        for l in &self.enc {
            let h = self.norm(&x, &l.norm);
            let (q, k, v) = (self.mm(&l.attn.q, &h, n), self.mm(&l.attn.k, &h, n), self.mm(&l.attn.v, &h, n));
            let c = self.attention(&q, &k, &v, n, &|_: usize| n, Some(Bias { table: &self.enc_rel, of: &|i: usize, j: usize| table[j + n - 1 - i] }));
            add(&mut x, &self.mm(&l.attn.o, &c, n));
            self.feed_forward(&l.ff, &mut x, n);
        }
        let out = if plant(4) { x } else { self.norm(&x, &self.enc_norm) }; // planted 4: the final norm of the encoder is skipped
        finite(&out)?;
        Ok(out)
    }

    /// Keys and values of the cross attention, made from the encoder states.
    pub fn cross(&self, hidden: &[f32]) -> Cross {
        let n = hidden.len() / self.cfg.n_embd;
        let kv = self.dec.iter().map(|l| (self.mm(&l.cross.k, hidden, n), self.mm(&l.cross.v, hidden, n))).collect();
        Cross { n, kv }
    }

    pub fn new_cache(&self) -> SelfCache {
        SelfCache { n: 0, kv: vec![(Vec::new(), Vec::new()); self.dec.len()] }
    }

    /// Runs the decoder over `ids`, which follow the tokens already in `cache`, and returns the logits after the last one. One token at a
    /// time or all at once give the same bits.
    pub fn decode(&self, cross: &Cross, cache: &mut SelfCache, ids: &[u32]) -> Result<Vec<f32>, String> {
        let n = ids.len();
        if n == 0 {
            return Err("text without tokens".to_string());
        }
        let c = &self.cfg;
        let d = c.n_embd;
        let mut x = self.embed(ids)?;
        // planted 1: a cached step forgets how many tokens came before it
        let (past, seen) = (cache.n, if plant(1) { 0 } else { cache.n });
        let total = past + n;
        let bidirectional = plant(2); // planted 2: the decoder uses the buckets of the encoder
        // distance (query - key) -> bucket; the decoder only looks back
        let table: Vec<usize> = (0..total).map(|back| bucket(-(back as i64), c.n_buckets, bidirectional)).collect();
        let whole = plant(3); // planted 3: the causal mask is ignored
        let rel = if plant(14) { &self.enc_rel } else { &self.dec_rel }; // planted 14: the table of the encoder
        for (il, l) in self.dec.iter().enumerate() {
            let h = self.norm(&x, &l.norm);
            let q = self.mm(&l.attn.q, &h, n);
            let (keys, vals) = &mut cache.kv[il];
            keys.extend_from_slice(&self.mm(&l.attn.k, &h, n));
            vals.extend_from_slice(&self.mm(&l.attn.v, &h, n));
            let ctx = self.attention(&q, keys, vals, n, &|i: usize| if whole { total } else { past + i + 1 }, Some(Bias { table: rel, of: &|i: usize, j: usize| table[(seen + i).abs_diff(j).min(total - 1)] }));
            add(&mut x, &self.mm(&l.attn.o, &ctx, n));

            let h = self.norm(&x, if plant(5) { &l.norm } else { &l.cross_norm }); // planted 5: the wrong norm before the cross attention
            let q = self.mm(&l.cross.q, &h, n);
            let (k, v) = &cross.kv[il];
            let ctx = self.attention(&q, k, v, n, &|_: usize| cross.n, None);
            add(&mut x, &self.mm(&l.cross.o, &ctx, n));

            self.feed_forward(&l.ff, &mut x, n);
        }
        cache.n = total;
        let last = self.norm(&x[(n - 1) * d..], &self.dec_norm);
        let mut logits = self.mm(&self.output, &last, 1);
        logits.truncate(self.tok.vocab_size()); // rows past the vocabulary are padding of the matrix
        finite(&logits)?;
        Ok(logits)
    }

    /// `T5Attention.forward`: softmax of `q . k + bias`, without scaling. Query `i` sees the keys `0..limit(i)`.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], nq: usize, limit: &(dyn Fn(usize) -> usize + Sync), bias: Option<Bias>) -> Vec<f32> {
        let (nh, hd) = (self.cfg.n_head, self.cfg.head_dim);
        let scale = if plant(6) { 1.0 / (hd as f32).sqrt() } else { 1.0 }; // planted 6: T5 does not scale
        attend(q, k, v, nq, (nh, hd), scale, limit, bias)
    }
}

/// Softmax of `q . k * scale + bias` over the keys `0..limit(i)` of query `i`, times `v`; `heads` = (number, size). Shared with Marian.
#[allow(clippy::too_many_arguments)]
pub(super) fn attend(q: &[f32], k: &[f32], v: &[f32], nq: usize, heads: (usize, usize), scale: f32, limit: &(dyn Fn(usize) -> usize + Sync), bias: Option<Bias>) -> Vec<f32> {
    let (nh, hd) = heads;
    let inner = nh * hd;
    let mut out = vec![0f32; nq * inner];
    // one task per (query, head): a cached step has one query and still uses every thread
    out.par_chunks_mut(hd).enumerate().for_each(|(t, o)| {
        let (i, h) = (t / nh, t % nh);
        let qi = &q[t * hd..(t + 1) * hd];
        let keys = limit(i);
        let mut sc = vec![0f32; keys];
        let mut max = f32::NEG_INFINITY;
        for (j, s) in sc.iter_mut().enumerate() {
            let at = j * inner + h * hd;
            *s = dot_f32(qi, &k[at..at + hd]) * scale + bias.map_or(0.0, |b| b.table[(b.of)(i, j) * nh + h]);
            max = max.max(*s);
        }
        let mut sum = 0f64;
        for s in sc.iter_mut() {
            *s = (*s - max).exp();
            sum += f64::from(*s);
        }
        let inv = (1.0 / sum) as f32;
        for (j, s) in sc.iter().enumerate() {
            let (p, at) = (s * inv, j * inner + h * hd);
            for (a, b) in o.iter_mut().zip(&v[at..at + hd]) {
                *a += p * b;
            }
        }
    });
    out
}

pub(super) fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

pub(super) fn finite(v: &[f32]) -> Result<(), String> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err("the model produced non-finite values (numeric overflow).".to_string())
    }
}

/// `T5Attention._relative_position_bucket` for `rel = key - query` (f32 like torch). Bidirectional: half of the buckets for keys after the
/// query. Otherwise every key after the query falls in bucket 0 and all the buckets serve the past. Exact below half of the buckets of
/// a side, then log spaced up to `MAX_DIST`.
pub(crate) fn bucket(rel: i64, n_buckets: usize, bidirectional: bool) -> usize {
    let (base, side, dist) = if bidirectional {
        let half = (n_buckets / 2) as i64;
        (if rel > 0 { half } else { 0 }, half, rel.abs())
    } else {
        (0, n_buckets as i64, -rel.min(0))
    };
    let exact = side / 2;
    let b = if dist < exact {
        dist
    } else {
        let ratio = (dist as f32 / exact as f32).ln() / (MAX_DIST / exact as f32).ln() * (side - exact) as f32;
        (exact + ratio as i64).min(side - 1)
    };
    (base + b) as usize
}
