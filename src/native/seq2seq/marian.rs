//! Marian encoder-decoder (the Opus-MT models of the University of Helsinki): POST-norm residual blocks with an ordinary LayerNorm
//! (weight and bias, eps 1e-5), a plain feed forward (`relu` or `swish`), biases in every projection, attention scaled by
//! `head_dim^-0.5`, sinusoidal positions with the sines in the first half and the cosines in the second one, embeddings times
//! `sqrt(d_model)`, one table shared by the encoder, the decoder and the output, and a bias on the logits. No norm after the last
//! layer of a stack.
//!
//! Source followed: Hugging Face transformers v4.57.1 `modeling_marian.py` (`MarianSinusoidalPositionalEmbedding._init_weight` and
//! `.forward`, `MarianAttention.forward`, `eager_attention_forward`, `MarianEncoderLayer.forward`, `MarianDecoderLayer.forward`,
//! `MarianEncoder.forward`, `MarianDecoder.forward`, `MarianMTModel.forward`), read on 2026-12-28.
//!
//! The file is one GGUF of our own (architecture `marian`), written by `marian_convert.rs` from the official safetensors. The decoder runs
//! one or many positions with the same code, so a cached step gives bit for bit what an uncached pass gives.

use rayon::prelude::*;

use super::super::{encoder::layernorm_row, load_tensor, load_vec, matmat_mm, Tensor};
use super::{
    marian_tok::MarianTok,
    opus_plant,
    run::Seq2Seq,
    t5::{add, attend, finite, Cross, SelfCache},
    tok::Detok,
};
use crate::native::{
    gguf::{Gguf, Value},
    quant::dequant_row,
};

/// `nn.LayerNorm` without an argument.
const EPS: f32 = 1e-5;
/// Rows multiplied at once.
const CHUNK: usize = 32;
/// Far above any published Marian, low enough that no size computation overflows.
const MAX_LAYERS: usize = 64;
const MAX_DIM: usize = 1 << 15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    Relu,
    /// `x * sigmoid(x)`, also called SiLU
    Swish,
}

impl Act {
    pub fn parse(s: &str) -> Option<Act> {
        match s {
            "relu" => Some(Act::Relu),
            "swish" | "silu" => Some(Act::Swish),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MarianConfig {
    pub n_embd: usize,
    pub enc_heads: usize,
    pub dec_heads: usize,
    pub act: Act,
    /// `sqrt(d_model)` or 1
    pub scale: f32,
    pub max_positions: usize,
    pub start: u32,
}

struct Lin {
    w: Tensor,
    b: Vec<f32>,
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Attn {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    /// applied AFTER the residual sum
    norm: Norm,
}

struct Ff {
    up: Lin,
    down: Lin,
    norm: Norm,
}

struct EncLayer {
    attn: Attn,
    ff: Ff,
}

struct DecLayer {
    attn: Attn,
    cross: Attn,
    ff: Ff,
}

pub struct Marian {
    pub cfg: MarianConfig,
    pub tok: MarianTok,
    g: Gguf,
    embd: Tensor,
    /// `final_logits_bias`
    out_bias: Vec<f32>,
    enc: Vec<EncLayer>,
    dec: Vec<DecLayer>,
    /// `[position][n_embd]`
    pos: Vec<f32>,
}

/// True when the GGUF was written by `marian_convert`.
pub fn supports(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(Value::as_str) == Some("marian")
}

/// `_init_weight`: `sin(pos / 10000^(2i/d))` in the first half of the row, `cos` of the same in the second (computed in f64 like numpy).
pub(crate) fn positions(n: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut out = vec![0f32; n * d];
    for (p, row) in out.chunks_exact_mut(d).enumerate() {
        for i in 0..half {
            let a = p as f64 / 10000f64.powf(2.0 * i as f64 / d as f64);
            // planted 5: sine and cosine side by side, as in the original paper
            let (s, c) = if opus_plant(5) { (2 * i, 2 * i + 1) } else { (i, half + i) };
            row[s] = a.sin() as f32;
            row[c] = a.cos() as f32;
        }
    }
    out
}

impl Marian {
    pub fn load(path: &std::path::Path) -> Result<Marian, String> {
        Marian::from_gguf(Gguf::open_weights(path)?, true)
    }

    pub fn from_gguf(g: Gguf, repack: bool) -> Result<Marian, String> {
        if !supports(&g) {
            return Err("not a Marian translation model".to_string());
        }
        let need = |k: &str| g.meta.get(&format!("marian.{k}")).and_then(Value::as_u64).map(|v| usize::try_from(v).unwrap_or(usize::MAX)).ok_or_else(|| format!("missing metadata: marian.{k}"));
        let (n_enc, n_dec, n_embd) = (need("block_count")?, need("decoder_block_count")?, need("embedding_length")?);
        let (enc_ff, dec_ff) = (need("feed_forward_length")?, need("decoder_feed_forward_length")?);
        let (enc_heads, dec_heads) = (need("attention.head_count")?, need("decoder_attention.head_count")?);
        let (max_positions, start) = (need("context_length")?, need("decoder_start_token_id")?);
        let dim_ok = |v: usize| v > 0 && v <= MAX_DIM;
        let heads_ok = |h: usize| h > 0 && n_embd % h == 0;
        if ![n_enc, n_dec].iter().all(|v| (1..=MAX_LAYERS).contains(v)) || !dim_ok(n_embd) || n_embd % 2 != 0 || !dim_ok(enc_ff) || !dim_ok(dec_ff) || !heads_ok(enc_heads) || !heads_ok(dec_heads) || !(8..=8192).contains(&max_positions) {
            return Err("inconsistent hyperparameters in the model".to_string());
        }
        let act = g.meta.get("marian.activation").and_then(Value::as_str).and_then(Act::parse).ok_or("unknown activation in the model")?;
        let tok = MarianTok::from_gguf(&g)?;
        let vocab = tok.vocab_size();
        if start >= vocab {
            return Err("the start token of the decoder is outside the vocabulary".to_string());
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
        let lin = |p: &str, rows: usize, cols: usize| -> Result<Lin, String> { Ok(Lin { w: mat(&format!("{p}.weight"), rows, cols)?, b: vecn(&format!("{p}.bias"), rows)? }) };
        let norm = |p: &str| -> Result<Norm, String> { Ok(Norm { w: vecn(&format!("{p}.weight"), n_embd)?, b: vecn(&format!("{p}.bias"), n_embd)? }) };
        let attn = |p: &str| -> Result<Attn, String> {
            let l = |k: &str| lin(&format!("{p}_{k}"), n_embd, n_embd);
            Ok(Attn { q: l("q")?, k: l("k")?, v: l("v")?, o: l("o")?, norm: norm(&format!("{p}_norm"))? })
        };
        let ff = |p: &str, n: usize| -> Result<Ff, String> { Ok(Ff { up: lin(&format!("{p}.ffn_up"), n, n_embd)?, down: lin(&format!("{p}.ffn_down"), n_embd, n)?, norm: norm(&format!("{p}.ffn_norm"))? }) };
        let embd = mat("token_embd.weight", vocab, n_embd)?;
        let out_bias = vecn("output.bias", vocab)?;
        let mut enc = Vec::with_capacity(n_enc);
        for i in 0..n_enc {
            let p = format!("enc.blk.{i}");
            enc.push(EncLayer { attn: attn(&format!("{p}.attn"))?, ff: ff(&p, enc_ff)? });
        }
        let mut dec = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            let p = format!("dec.blk.{i}");
            dec.push(DecLayer { attn: attn(&format!("{p}.attn"))?, cross: attn(&format!("{p}.cross_attn"))?, ff: ff(&p, dec_ff)? });
        }
        if repack {
            // the layer matrices only: the table is read row by row as well
            let one = |l: &mut Lin| {
                l.w.repack_release(&g);
            };
            let att = |a: &mut Attn| [&mut a.q, &mut a.k, &mut a.v, &mut a.o].into_iter().for_each(one);
            for l in &mut enc {
                att(&mut l.attn);
                [&mut l.ff.up, &mut l.ff.down].into_iter().for_each(one);
            }
            for l in &mut dec {
                att(&mut l.attn);
                att(&mut l.cross);
                [&mut l.ff.up, &mut l.ff.down].into_iter().for_each(one);
            }
        }
        let scaled = need("scale_embedding")? == 1;
        let scale = if scaled { (n_embd as f64).sqrt() as f32 } else { 1.0 };
        let cfg = MarianConfig { n_embd, enc_heads, dec_heads, act, scale, max_positions, start: start as u32 };
        Ok(Marian { cfg, tok, g, embd, out_bias, enc, dec, pos: positions(max_positions, n_embd) })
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

    fn lin(&self, l: &Lin, xs: &[f32], n: usize) -> Vec<f32> {
        let mut out = self.mm(&l.w, xs, n);
        out.chunks_exact_mut(l.b.len()).for_each(|r| add(r, &l.b));
        out
    }

    /// `x = LayerNorm(x + y)`: the norm comes after the sum.
    fn add_norm(&self, x: &mut Vec<f32>, y: &[f32], w: &Norm) {
        let d = self.cfg.n_embd;
        if opus_plant(6) {
            // planted 6: the norm is applied to the branch only (pre-norm style)
            let mut z = vec![0f32; y.len()];
            z.chunks_exact_mut(d).zip(y.chunks_exact(d)).for_each(|(o, r)| layernorm_row(o, r, &w.w, &w.b, EPS));
            add(x, &z);
            return;
        }
        add(x, y);
        let mut out = vec![0f32; x.len()];
        out.par_chunks_mut(d).zip(x.par_chunks(d)).for_each(|(o, r)| layernorm_row(o, r, &w.w, &w.b, EPS));
        *x = out;
    }

    /// `embed_tokens(ids) * embed_scale + embed_positions`, the first id at position `first`.
    fn embed(&self, ids: &[u32], first: usize) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        if let Some(bad) = ids.iter().find(|&&i| i as usize >= self.embd.rows) {
            return Err(format!("token id {bad} is outside the vocabulary"));
        }
        if first + ids.len() > self.cfg.max_positions {
            return Err(format!("the text has more tokens than the {} the model takes", self.cfg.max_positions));
        }
        let scale = if opus_plant(7) { 1.0 } else { self.cfg.scale }; // planted 7: the embeddings are not scaled
        let mut x = vec![0f32; ids.len() * d];
        for (i, (row, &id)) in x.chunks_exact_mut(d).zip(ids).enumerate() {
            dequant_row(self.embd.dtype, self.embd.row(&self.g.mmap[..], id as usize), row);
            let p = &self.pos[(first + i) * d..(first + i + 1) * d];
            row.iter_mut().zip(p).for_each(|(v, p)| *v = *v * scale + p);
        }
        Ok(x)
    }

    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], nq: usize, heads: usize, limit: &(dyn Fn(usize) -> usize + Sync)) -> Vec<f32> {
        let hd = self.cfg.n_embd / heads;
        let scale = if opus_plant(8) { 1.0 } else { 1.0 / (hd as f32).sqrt() }; // planted 8: the scores are not scaled (T5)
        attend(q, k, v, nq, (heads, hd), scale, limit, None)
    }

    fn feed_forward(&self, f: &Ff, x: &mut Vec<f32>, n: usize) {
        let mut h = self.lin(&f.up, x, n);
        let act = match self.cfg.act {
            Act::Relu if opus_plant(9) => Act::Swish, // planted 9: the wrong activation
            a => a,
        };
        match act {
            Act::Relu => h.iter_mut().for_each(|v| *v = v.max(0.0)),
            Act::Swish => h.iter_mut().for_each(|v| *v /= 1.0 + (-*v).exp()),
        }
        let y = self.lin(&f.down, &h, n);
        self.add_norm(x, &y, &f.norm);
    }

    /// The encoder states of `ids` (`ids.len() x n_embd`).
    pub fn encode(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let n = ids.len();
        if n == 0 {
            return Err("text without tokens".to_string());
        }
        let mut x = self.embed(ids, 0)?;
        for l in &self.enc {
            let a = &l.attn;
            let (q, k, v) = (self.lin(&a.q, &x, n), self.lin(&a.k, &x, n), self.lin(&a.v, &x, n));
            let c = self.attention(&q, &k, &v, n, self.cfg.enc_heads, &|_: usize| n);
            let y = self.lin(&a.o, &c, n);
            self.add_norm(&mut x, &y, &a.norm);
            self.feed_forward(&l.ff, &mut x, n);
        }
        finite(&x)?;
        Ok(x)
    }

    /// Keys and values of the cross attention, made from the encoder states.
    pub fn cross(&self, hidden: &[f32]) -> Cross {
        let n = hidden.len() / self.cfg.n_embd;
        let kv = self.dec.iter().map(|l| (self.lin(&l.cross.k, hidden, n), self.lin(&l.cross.v, hidden, n))).collect();
        Cross { n, kv }
    }

    pub fn new_cache(&self) -> SelfCache {
        SelfCache { n: 0, kv: vec![(Vec::new(), Vec::new()); self.dec.len()] }
    }

    /// Runs the decoder over `ids`, which follow the tokens already in `cache`, and returns the logits after the last one.
    pub fn decode(&self, cross: &Cross, cache: &mut SelfCache, ids: &[u32]) -> Result<Vec<f32>, String> {
        let n = ids.len();
        if n == 0 {
            return Err("text without tokens".to_string());
        }
        let d = self.cfg.n_embd;
        let heads = self.cfg.dec_heads;
        let past = cache.n;
        let mut x = self.embed(ids, if opus_plant(10) { 0 } else { past })?; // planted 10: every cached step stands at position 0
        let total = past + n;
        let whole = opus_plant(11); // planted 11: the causal mask is ignored
        for (il, l) in self.dec.iter().enumerate() {
            let a = &l.attn;
            let q = self.lin(&a.q, &x, n);
            let (keys, vals) = &mut cache.kv[il];
            keys.extend_from_slice(&self.lin(&a.k, &x, n));
            vals.extend_from_slice(&self.lin(&a.v, &x, n));
            let c = self.attention(&q, keys, vals, n, heads, &|i: usize| if whole { total } else { past + i + 1 });
            let y = self.lin(&a.o, &c, n);
            self.add_norm(&mut x, &y, &a.norm);

            let a = &l.cross;
            let q = self.lin(&a.q, &x, n);
            let (k, v) = &cross.kv[il];
            let c = self.attention(&q, k, v, n, heads, &|_: usize| cross.n);
            let y = self.lin(&a.o, &c, n);
            self.add_norm(&mut x, &y, &a.norm);

            self.feed_forward(&l.ff, &mut x, n);
        }
        cache.n = total;
        let mut logits = self.mm(&self.embd, &x[(n - 1) * d..], 1);
        if !opus_plant(12) {
            add(&mut logits, &self.out_bias); // planted 12: the bias of the logits is forgotten
        }
        finite(&logits)?;
        Ok(logits)
    }
}

impl Seq2Seq for Marian {
    fn target(&self, code: &str) -> Option<Option<u32>> {
        self.tok.target(code)
    }
    fn count(&self, text: &str) -> usize {
        self.tok.encode(text).len()
    }
    fn source(&self, tag: Option<u32>, text: &str) -> Vec<u32> {
        self.tok.source_ids(tag, text)
    }
    fn detok(&self) -> Detok<'_> {
        self.tok.detok()
    }
    fn encoder(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.encode(ids)
    }
    fn cross_of(&self, hidden: &[f32]) -> Cross {
        self.cross(hidden)
    }
    fn empty_cache(&self) -> SelfCache {
        self.new_cache()
    }
    fn step(&self, cross: &Cross, cache: &mut SelfCache, ids: &[u32]) -> Result<Vec<f32>, String> {
        self.decode(cross, cache, ids)
    }
    fn start(&self) -> u32 {
        self.cfg.start
    }
    fn end(&self) -> u32 {
        self.tok.eos
    }
    fn never(&self) -> Option<u32> {
        if opus_plant(13) {
            return None; // planted 13: the padding token may be chosen
        }
        Some(self.tok.pad)
    }
    fn stops_by_current_length(&self) -> bool {
        true
    }
    fn longest(&self) -> usize {
        self.cfg.max_positions
    }
}
