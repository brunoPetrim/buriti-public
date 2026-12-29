//! The decoder of Cohere Transcribe 2: pre-norm layers with causal grouped-query self-attention, attention over the encoder's
//! output and a SwiGLU, the output tied to the embedding. Rewritten from `modeling_cohere_asr_v2.py` of Hugging Face
//! transformers (Apache 2.0; commit dd59f2d81565e947553c77d5ab2b17a4bfaf2068).
//!
//! Tokens go through one at a time, the prompt included (six tokens): there is a single path, so a cached step is the same
//! computation whatever came before it.

use rayon::prelude::*;

use super::{
    encoder::{inv_freq, norm_and_rotate, Ffn},
    plant,
    weights::{Mat, Store},
    DecoderConfig,
};
use crate::native::{
    model,
    vision::ops::{attend_query, Heads},
    vmath,
};

struct Attn {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct Layer {
    norm: Vec<f32>,
    own: Attn,
    cross_norm: Vec<f32>,
    cross: Attn,
    ff_norm: Vec<f32>,
    ff: Ffn,
}

pub struct Decoder {
    cfg: DecoderConfig,
    embed: Mat,
    bridge: Mat,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    inv_freq: Vec<f32>,
}

/// One transcription: the keys and values of the audio (fixed) and of the text so far.
pub struct Session<'a> {
    dec: &'a Decoder,
    n_enc: usize,
    /// per layer, head by head: `heads x n_enc x head_dim`
    cross: Vec<(Vec<f32>, Vec<f32>)>,
    /// per layer, position by position: `pos x kv_heads x head_dim`
    own: Vec<(Vec<f32>, Vec<f32>)>,
    pos: usize,
}

impl Attn {
    fn load(s: &Store, b: &str, d: usize, q: usize, kv: usize, hd: usize) -> Result<Attn, String> {
        Ok(Attn {
            q: s.mat(&format!("{b}.q_proj"), q, d, false, true)?,
            k: s.mat(&format!("{b}.k_proj"), kv, d, false, true)?,
            v: s.mat(&format!("{b}.v_proj"), kv, d, false, true)?,
            o: s.mat(&format!("{b}.o_proj"), d, q, false, true)?,
            q_norm: s.vec(&format!("{b}.q_norm.weight"), hd)?,
            k_norm: s.vec(&format!("{b}.k_norm.weight"), hd)?,
        })
    }
}

fn one(m: &Mat, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; m.rows];
    m.one(x, &mut out);
    out
}

fn normed(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    model::rmsnorm(&mut out, x, w, eps);
    out
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
}

/// `n x (heads * hd)` as `heads x n x hd`, so that an attention head reads one run of memory.
fn by_head(x: &[f32], heads: usize, hd: usize) -> Vec<f32> {
    let n = x.len() / (heads * hd);
    let mut out = vec![0f32; x.len()];
    if n > 0 {
        out.par_chunks_mut(n * hd).enumerate().for_each(|(h, o)| {
            for (t, o) in o.chunks_mut(hd).enumerate() {
                o.copy_from_slice(&x[(t * heads + h) * hd..(t * heads + h + 1) * hd]);
            }
        });
    }
    out
}

impl Decoder {
    pub fn load(s: &Store, cfg: &DecoderConfig, encoder_dim: usize) -> Result<Decoder, String> {
        let (d, hd) = (cfg.hidden, cfg.head_dim);
        let p = "transf_decoder._decoder";
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let b = format!("{p}.layers.{l}");
            layers.push(Layer {
                norm: s.vec(&format!("{b}.self_norm.weight"), d)?,
                own: Attn::load(s, &format!("{b}.self_attention"), d, cfg.heads * hd, cfg.kv_heads * hd, hd)?,
                cross_norm: s.vec(&format!("{b}.cross_norm.weight"), d)?,
                cross: Attn::load(s, &format!("{b}.cross_attention"), d, cfg.heads * hd, cfg.heads * hd, hd)?,
                ff_norm: s.vec(&format!("{b}.ffn_norm.weight"), d)?,
                ff: Ffn::load(s, &format!("{b}.ffn"), d, cfg.ff, false)?,
            });
        }
        Ok(Decoder {
            embed: s.mat(&format!("{p}.embedding.token_embedding"), cfg.vocab, d, false, true)?,
            bridge: s.mat(&format!("{p}.encoder_bridge"), d, encoder_dim, false, false)?,
            layers,
            norm: s.vec(&format!("{p}.final_norm.weight"), d)?,
            inv_freq: inv_freq(hd, cfg.theta),
            cfg: cfg.clone(),
        })
    }

    /// Prepares the keys and values of `n_enc` encoder states.
    pub fn session(&self, states: &[f32], n_enc: usize) -> Session<'_> {
        let audio = self.bridge.wide(states, n_enc);
        let (heads, hd) = (self.cfg.heads, self.cfg.head_dim);
        let cross = self
            .layers
            .iter()
            .map(|l| {
                let mut k = l.cross.k.wide(&audio, n_enc);
                if !plant(9) {
                    k.par_chunks_mut(hd).for_each(|v| norm_and_rotate(v, &l.cross.k_norm, self.cfg.eps, None));
                }
                (by_head(&k, heads, hd), by_head(&l.cross.v.wide(&audio, n_enc), heads, hd))
            })
            .collect();
        Session { dec: self, n_enc, cross, own: vec![(Vec::new(), Vec::new()); self.layers.len()], pos: 0 }
    }
}

impl Session<'_> {
    /// Tokens seen so far.
    pub fn len(&self) -> usize {
        self.pos
    }

    /// Runs `tokens` and gives the scores of what follows the last one.
    pub fn step(&mut self, tokens: &[u32]) -> Vec<f32> {
        let mut h = Vec::new();
        for &t in tokens {
            h = self.token(t);
        }
        if h.is_empty() {
            return Vec::new();
        }
        let d = self.dec;
        one(&d.embed, &normed(&h, &d.norm, d.cfg.eps))
    }

    fn token(&mut self, id: u32) -> Vec<f32> {
        let d = self.dec;
        let DecoderConfig { heads, kv_heads, head_dim: hd, eps, .. } = d.cfg;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut x = vec![0f32; d.cfg.hidden];
        d.embed.row(id as usize, &mut x);
        for (i, l) in d.layers.iter().enumerate() {
            let h = normed(&x, &l.norm, eps);
            let (mut q, mut k, v) = (one(&l.own.q, &h), one(&l.own.k, &h), one(&l.own.v, &h));
            q.chunks_mut(hd).for_each(|v| norm_and_rotate(v, &l.own.q_norm, eps, Some((self.pos, &d.inv_freq))));
            k.chunks_mut(hd).for_each(|v| norm_and_rotate(v, &l.own.k_norm, eps, Some((self.pos, &d.inv_freq))));
            let (ks, vs) = &mut self.own[i];
            ks.extend_from_slice(&k);
            vs.extend_from_slice(&v);
            // each key head serves `heads / kv_heads` query heads in a row (`repeat_kv`)
            let per = heads / kv_heads;
            let mut a = vec![0f32; heads * hd];
            for (g, out) in a.chunks_mut(per * hd).enumerate() {
                let from = if plant(8) { 0 } else { g * hd };
                attend_query(&q[g * per * hd..(g + 1) * per * hd], &ks[from..], &vs[from..], self.pos + 1, per, scale, Heads { head: 0, step: kv_heads * hd }, out);
            }
            add(&mut x, &one(&l.own.o, &a));

            let h = normed(&x, &l.cross_norm, eps);
            let mut q = one(&l.cross.q, &h);
            q.chunks_mut(hd).for_each(|v| norm_and_rotate(v, &l.cross.q_norm, eps, None));
            let (ks, vs) = &self.cross[i];
            attend_query(&q, ks, vs, self.n_enc, heads, scale, Heads { head: self.n_enc * hd, step: hd }, &mut a);
            add(&mut x, &one(&l.cross.o, &a));

            let h = normed(&x, &l.ff_norm, eps);
            let (mut g, u) = (one(&l.ff.gate, &h), one(&l.ff.up, &h));
            vmath::silu_mul(&mut g, &u);
            add(&mut x, &one(&l.ff.down, &g));
        }
        self.pos += 1;
        x
    }
}
