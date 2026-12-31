//! The decoder and the joiner of TinyASR's transducer, and the two searches over the frames of the encoder: greedy, and the
//! `modified_beam_search` of icefall (at most one token a frame, hypotheses with the same text merged).
//!
//! Written from the library's `src/model.rs` (dkaraush/tinyasr, Apache 2.0, commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84):
//! `decoder_y`, `greedy`, `beam_rnnt`. The decoder has no state: it reads the last `context` tokens only, so a hypothesis is its
//! tokens and nothing else. Plain transducer only: a pack with a duration head (TDT) or an LSTM in the decoder is refused.

use std::collections::{BTreeSet, HashMap};

use rayon::prelude::*;

use crate::native::quant::dot_f32;

use super::{cancelled, encoder::Linear, plant, tzf::Tzf};

/// Most tokens written on one frame (40 ms) by the greedy search: the library's default.
pub(super) const MAX_SYMBOLS: usize = 3;
/// The library's default width of the beam search.
pub(super) const DEFAULT_BEAM: usize = 4;

/// A recognised token: its id in the vocabulary, the frame of the encoder (40 ms each) it was written on, and its log-probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Token {
    pub id: u32,
    pub frame: u32,
    pub logp: f32,
}

/// The decoder: an embedding of the last `context` tokens, a convolution over them in groups of 4 channels, and a ReLU.
pub(super) struct Decoder {
    /// `vocab x dim`
    emb: Vec<f32>,
    /// `dim x 4 x context`, as PyTorch stores the grouped Conv1d
    conv: Vec<f32>,
    pub dim: usize,
    pub vocab: usize,
    pub context: usize,
}

impl Decoder {
    pub fn load(f: &mut Tzf) -> Result<Decoder, String> {
        let context = f.setting("context", 1, 16)?;
        if f.cfg.get("dec_conv2_k").is_some_and(|&k| k > 1) {
            return Err("this pack has a second convolution in its decoder (dec_conv2_k), which this version does not run".to_string());
        }
        if f.has_prefix("decoder.lstm") {
            return Err("this pack has an LSTM in its decoder, which this version does not run".to_string());
        }
        if f.has("lang_dec.weight") {
            return Err("this pack has a language vector in its decoder (lang_dec), which this version does not run".to_string());
        }
        let t = f.take("decoder.embedding.weight")?;
        if t.dims.len() != 2 || t.dims[1] % 4 != 0 {
            return Err(format!("the embedding of the decoder has the shape {:?}", t.dims));
        }
        let (vocab, dim) = (t.dims[0], t.dims[1]);
        Ok(Decoder { emb: t.data, conv: f.vec("decoder.conv.weight", dim * 4 * context)?, dim, vocab, context })
    }

    /// The output for the history `ctx` (its last `context` ids are read; every id is below `vocab`).
    pub fn output(&self, ctx: &[u32]) -> Vec<f32> {
        let (d, c) = (self.dim, self.context);
        let last = &ctx[ctx.len() - c..];
        let reversed = plant(20);
        let mut y = vec![0f32; d];
        for (o, y) in y.iter_mut().enumerate() {
            let group = o / 4;
            let mut a = 0f32;
            for i in 0..4 {
                for k in 0..c {
                    let tok = last[if reversed { c - 1 - k } else { k }] as usize;
                    a += self.conv[(o * 4 + i) * c + k] * self.emb[tok * d + group * 4 + i];
                }
            }
            *y = a.max(0.0);
        }
        y
    }
}

/// The joiner: `output(tanh(enc(frame) + dec(decoder output)))`, with the outputs each language may write.
pub(super) struct Joiner {
    enc: Linear,
    dec: Linear,
    /// `vocab x dim`
    w: Vec<f32>,
    b: Vec<f32>,
    dim: usize,
    /// for each language, the ids it may write; the blank (0) is always the first
    pub ids: Vec<Vec<u32>>,
}

/// The ids language `k` of `n` may write: the shared block and the first language's block (unless the file says the first block
/// is the first language's alone), then its own block. A piece with a letter that another language owns is left out.
pub(super) fn block_ids(k: usize, n: usize, shared: usize, size: usize, first_all: bool, own: &[String], pieces: &[String]) -> Vec<u32> {
    if plant(22) {
        return (0..(shared + n * size) as u32).collect();
    }
    let first = if first_all || k == 0 { shared + size } else { shared };
    let mut ids: Vec<u32> = (0..first as u32).collect();
    if k != 0 {
        ids.extend((shared + k * size) as u32..(shared + (k + 1) * size) as u32);
    }
    let mine: BTreeSet<char> = own.get(k).map(|s| s.chars().collect()).unwrap_or_default();
    let theirs: BTreeSet<char> = own.iter().flat_map(|s| s.chars()).filter(|c| !mine.contains(c)).collect();
    if !theirs.is_empty() {
        ids.retain(|&i| !pieces.get(i as usize).is_some_and(|p| p.chars().any(|c| theirs.contains(&c))));
    }
    ids
}

impl Joiner {
    pub fn load(f: &mut Tzf, enc_dim: usize, dec: &Decoder, n: usize, own: &[String], pieces: &[String]) -> Result<Joiner, String> {
        if f.has_prefix("joiner.duration_linear") {
            return Err("this pack predicts durations (TDT), which this version does not run".to_string());
        }
        let shared = f.setting("shared", 0, 1 << 16)?;
        let size = f.setting("lang_size", 0, 1 << 16)?;
        let enc = Linear::load(f, "joiner.encoder_proj", true, None, enc_dim)?;
        let dim = enc.n;
        let decp = Linear::load(f, "joiner.decoder_proj", true, Some(dim), dec.dim)?;
        let (vocab, w) = f.rows("joiner.output_linear.weight", None, dim)?;
        let b = f.vec("joiner.output_linear.bias", vocab)?;
        if shared + size == 0 || shared + n * size > vocab || vocab > dec.vocab || shared + n * size > pieces.len() {
            return Err(format!("the vocabulary of the model file does not fit its settings ({shared} shared ids, {n} blocks of {size}, {vocab} outputs, {} embeddings, {} pieces)", dec.vocab, pieces.len()));
        }
        let first_all = f.cfg.get("first_block_all").is_none_or(|&v| v != 0);
        let ids: Vec<Vec<u32>> = (0..n).map(|k| block_ids(k, n, shared, size, first_all, own, pieces)).collect();
        if ids.iter().any(|i| i.first() != Some(&0)) {
            return Err("the blank is not the first output of every language".to_string());
        }
        Ok(Joiner { enc, dec: decp, w, b, dim, ids })
    }
}

/// What a search asks: the logits of the outputs it may write, at a frame, after a history.
pub(super) trait Scorer {
    /// One value for each of `ids()`; `ctx` holds the last `context()` ids of the history.
    fn logits(&mut self, frame: usize, ctx: &[u32]) -> Vec<f32>;
    fn ids(&self) -> &[u32];
    fn context(&self) -> usize;
}

/// The model as a `Scorer` for one piece of audio and one language.
pub(super) struct ModelScorer<'a> {
    dec: &'a Decoder,
    joiner: &'a Joiner,
    /// the encoder output through `joiner.enc`: `frames x dim`
    ep: Vec<f32>,
    lang: usize,
    /// the decoder output through `joiner.dec`, by history (it depends on nothing else)
    seen: HashMap<Vec<u32>, Vec<f32>>,
}

impl<'a> ModelScorer<'a> {
    pub fn new(dec: &'a Decoder, joiner: &'a Joiner, enc: &[f32], frames: usize, lang: usize) -> Self {
        ModelScorer { dec, joiner, ep: joiner.enc.apply(enc, frames), lang, seen: HashMap::new() }
    }
}

impl Scorer for ModelScorer<'_> {
    fn logits(&mut self, frame: usize, ctx: &[u32]) -> Vec<f32> {
        let (dec, j) = (self.dec, self.joiner);
        let dp = self.seen.entry(ctx.to_vec()).or_insert_with(|| j.dec.apply(&dec.output(ctx), 1));
        let jd = j.dim;
        let h: Vec<f32> = self.ep[frame * jd..(frame + 1) * jd].iter().zip(dp.iter()).map(|(e, o)| (e + o).tanh()).collect();
        let ids = &j.ids[self.lang];
        let mut out = vec![0f32; ids.len()];
        out.par_chunks_mut(64).zip(ids.par_chunks(64)).for_each(|(o, ids)| {
            for (o, &id) in o.iter_mut().zip(ids) {
                let id = id as usize;
                *o = dot_f32(&j.w[id * jd..(id + 1) * jd], &h) + j.b[id];
            }
        });
        out
    }

    fn ids(&self) -> &[u32] {
        &self.joiner.ids[self.lang]
    }

    fn context(&self) -> usize {
        self.dec.context
    }
}

/// The first largest value and its place.
fn best_of(v: &[f32]) -> (usize, f32) {
    let mut best = (0, f32::MIN);
    for (i, &x) in v.iter().enumerate() {
        if x > best.1 {
            best = (i, x);
        }
    }
    best
}

/// log(sum(e^v)), with `m` the largest value of `v`.
fn log_sum_exp(v: &[f32], m: f32) -> f32 {
    m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln()
}

/// Greedy search: on every frame the most likely output is written until it is the blank, at most `max_symbols` times.
pub(super) fn greedy(sc: &mut dyn Scorer, frames: usize, max_symbols: usize, cancel: &dyn Fn() -> bool) -> Result<Vec<Token>, String> {
    let c = sc.context();
    let mut ctx = vec![0u32; c];
    let mut toks = Vec::new();
    let limit = if plant(21) { 1 } else { max_symbols };
    for i in 0..frames {
        if i % 16 == 0 && cancel() {
            return Err(cancelled());
        }
        for _ in 0..limit {
            let logit = sc.logits(i, &ctx[ctx.len() - c..]);
            let (best, m) = best_of(&logit);
            let id = sc.ids()[best];
            if id == 0 {
                break;
            }
            toks.push(Token { id, frame: i as u32, logp: m - log_sum_exp(&logit, m) });
            ctx.push(id);
        }
    }
    Ok(toks)
}

#[derive(Clone)]
struct Hyp {
    ctx: Vec<u32>,
    logp: f32,
    toks: Vec<Token>,
}

/// Beam search: on every frame each hypothesis is continued by every output (the blank keeps its text); the `beam` best
/// continuations stay, those with the same tokens become one (their probabilities added). The most likely one at the end wins.
pub(super) fn beam(sc: &mut dyn Scorer, frames: usize, beam: usize, cancel: &dyn Fn() -> bool) -> Result<Vec<Token>, String> {
    let c = sc.context();
    let beam = beam.max(1);
    let (unranked, unmerged) = (plant(24), plant(23));
    let mut hyps = vec![Hyp { ctx: vec![0; c], logp: 0.0, toks: Vec::new() }];
    for i in 0..frames {
        if i % 16 == 0 && cancel() {
            return Err(cancelled());
        }
        // (score, hypothesis, output, log-probability of the output), the best first; equal scores stay in the order found
        let mut cand: Vec<(f32, usize, usize, f32)> = Vec::with_capacity(beam + 1);
        for (hi, hy) in hyps.iter().enumerate() {
            let logit = sc.logits(i, &hy.ctx[hy.ctx.len() - c..]);
            let lse = log_sum_exp(&logit, best_of(&logit).1);
            for (k, &v) in logit.iter().enumerate() {
                let score = hy.logp + v - lse;
                if unranked {
                    if cand.len() < beam {
                        cand.push((score, hi, k, v - lse));
                    }
                    continue;
                }
                if cand.len() < beam || score.total_cmp(&cand[cand.len() - 1].0).is_gt() {
                    let pos = cand.iter().position(|c| score.total_cmp(&c.0).is_gt()).unwrap_or(cand.len());
                    cand.insert(pos, (score, hi, k, v - lse));
                    if cand.len() > beam {
                        cand.pop();
                    }
                }
            }
        }
        let mut next: Vec<Hyp> = Vec::with_capacity(cand.len());
        for &(score, hi, k, lp) in &cand {
            let id = sc.ids()[k];
            let mut hy = hyps[hi].clone();
            hy.logp = score;
            if id != 0 {
                hy.toks.push(Token { id, frame: i as u32, logp: lp });
                hy.ctx.push(id);
            }
            let same = next.iter_mut().find(|o| !unmerged && o.toks.len() == hy.toks.len() && o.toks.iter().zip(&hy.toks).all(|(a, b)| a.id == b.id));
            match same {
                Some(o) => {
                    let (a, b) = (o.logp.max(hy.logp), o.logp.min(hy.logp));
                    o.logp = a + (1.0 + (b - a).exp()).ln();
                }
                None => next.push(hy),
            }
        }
        hyps = next;
    }
    Ok(hyps.iter().max_by(|a, b| a.logp.total_cmp(&b.logp)).map(|h| h.toks.clone()).unwrap_or_default())
}
