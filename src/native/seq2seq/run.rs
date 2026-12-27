//! The translation loop: one sentence at a time, greedy by default, an optional small beam, stop and progress.

use super::{
    langs, plant,
    t5::{Cross, SelfCache, T5},
    text::{plan, Part},
};

/// Largest piece of source text given to the model at once (tokens). The model was trained on sentences; its `n_positions` is 512.
pub const MAX_SOURCE: usize = 160;
/// Hard limit of the tokens of one translated piece.
const MAX_OUT: usize = 480;
pub const MAX_BEAMS: usize = 4;

/// How many tokens the translation of `n` source tokens may take: some languages need about twice the tokens of others.
pub fn out_limit(n: usize) -> usize {
    (3 * n + 32).min(MAX_OUT)
}

pub enum Ev<'a> {
    /// a piece of the result
    Text(&'a str),
    /// sentences done, sentences in all
    Progress(usize, usize),
}

#[derive(Debug, Default, PartialEq)]
pub struct Outcome {
    pub source_tokens: usize,
    pub out_tokens: usize,
    /// a sentence was cut (length limit or the model repeating itself): the translation may be incomplete
    pub cut: bool,
    /// the reader went away
    pub stopped: bool,
}

/// The result of one sentence.
#[derive(Debug, PartialEq)]
pub struct Sentence {
    /// without start and end tokens
    pub ids: Vec<u32>,
    pub cut: bool,
    pub stopped: bool,
}

/// First index of the largest value.
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// The last tokens are one short pattern again and again: at least 4 times and at least 24 tokens. Greedy decoding cannot leave such a loop.
pub fn is_loop(ids: &[u32]) -> bool {
    (1..=8).any(|p| {
        let need = (4 * p).max(24);
        ids.len() >= need && (ids.len() - need + p..ids.len()).all(|i| ids[i] == ids[i - p])
    })
}

/// The natural logarithm of the softmax, in f64.
fn log_softmax(v: &[f32]) -> Vec<f64> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = v.iter().map(|x| f64::from(x - max).exp()).sum();
    v.iter().map(|x| f64::from(x - max) - sum.ln()).collect()
}

impl T5 {
    fn start_token(&self) -> u32 {
        if plant(7) {
            self.tok.eos // planted 7: the decoder starts with the wrong token
        } else {
            self.cfg.start
        }
    }

    /// Greedy decoding with the cache. `on_token` sees every token and returns false to stop.
    pub fn greedy(&self, cross: &Cross, limit: usize, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Sentence, String> {
        let mut cache = self.new_cache();
        let (mut ids, mut next) = (Vec::new(), self.start_token());
        while ids.len() < limit {
            next = argmax(&self.decode(cross, &mut cache, &[next])?);
            if next == self.tok.eos {
                return Ok(Sentence { ids, cut: false, stopped: false });
            }
            ids.push(next);
            if !on_token(next) && !plant(13) {
                return Ok(Sentence { ids, cut: false, stopped: true }); // planted 13: a cancelled translation goes on
            }
            if is_loop(&ids) {
                break;
            }
        }
        Ok(Sentence { ids, cut: true, stopped: false })
    }

    /// Beam search as `GenerationMixin._beam_search` of transformers (v4.57.1) does it with `length_penalty = 1.0` (the
    /// sum of the log-probabilities divided by the number of generated tokens, the end token included; `_update_finished_beams`) and
    /// `early_stopping = "never"` (`_check_early_stop_heuristic`: goes on while an open beam of the longest length could still win).
    pub fn beam(&self, cross: &Cross, limit: usize, beams: usize, go_on: &mut dyn FnMut() -> bool) -> Result<Sentence, String> {
        struct Open {
            ids: Vec<u32>,
            sum: f64,
            cache: SelfCache,
            /// token still to be read by the decoder
            next: u32,
        }
        let beams = beams.max(1);
        let mut open = vec![Open { ids: vec![], sum: 0.0, cache: self.new_cache(), next: self.start_token() }];
        let mut done: Vec<(f64, Vec<u32>)> = Vec::new();
        let score = |sum: f64, len: usize| if plant(11) { sum } else { sum / len as f64 }; // planted 11: short translations win
        for step in 1..=limit {
            if !go_on() {
                let ids = open.into_iter().next().map(|o| o.ids).unwrap_or_default();
                return Ok(Sentence { ids, cut: false, stopped: true });
            }
            // (score, beam, token): the best 2 * beams, enough to keep `beams` open ones even when every beam also ends
            let mut cand: Vec<(f64, usize, u32)> = Vec::new();
            for (b, o) in open.iter_mut().enumerate() {
                let lp = log_softmax(&self.decode(cross, &mut o.cache, &[o.next])?);
                let mut top: Vec<(f64, usize, u32)> = lp.iter().enumerate().map(|(t, l)| (o.sum + l, b, t as u32)).collect();
                top.sort_unstable_by(order);
                top.truncate(2 * beams);
                cand.extend(top);
            }
            cand.sort_unstable_by(order);
            cand.truncate(2 * beams);
            let mut new: Vec<Open> = Vec::new();
            for (rank, &(sum, b, t)) in cand.iter().enumerate() {
                if t == self.tok.eos {
                    // like transformers, an end counts only among the first `beams` candidates
                    if rank < beams {
                        done.push((score(sum, step), open[b].ids.clone()));
                    }
                } else if new.len() < beams {
                    let mut ids = open[b].ids.clone();
                    ids.push(t);
                    new.push(Open { ids, sum, cache: open[b].cache.clone(), next: t });
                }
            }
            open = new;
            done.sort_by(|a, b| b.0.total_cmp(&a.0));
            done.truncate(beams);
            let Some(best) = open.first() else { break };
            // the best an open beam can reach: no more loss, divided by the longest length
            if done.len() == beams && done[beams - 1].0 >= score(best.sum, limit) {
                break;
            }
        }
        match done.into_iter().next() {
            Some((_, ids)) => Ok(Sentence { ids, cut: false, stopped: false }),
            None => Ok(Sentence { ids: open.into_iter().next().map(|o| o.ids).unwrap_or_default(), cut: true, stopped: false }),
        }
    }

    /// Translates `text` into the language `code` of the window. `emit` gets the pieces in order and returns false when nobody listens
    /// any more; it is also asked (with `Text("")`) between tokens that give no text yet.
    pub fn translate(&self, code: &str, text: &str, beams: usize, emit: &mut dyn FnMut(Ev) -> bool) -> Result<Outcome, String> {
        let tag = langs::tag_of(code).and_then(|t| self.tok.tag(t)).ok_or_else(|| {
            crate::errcode::coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'."))
        })?;
        let sep = if langs::joins_without_space(code) { "" } else { " " };
        let parts = plan(text, &|s| self.tok.encode(s).len(), MAX_SOURCE, sep);
        let total = parts.iter().filter(|p| matches!(p, Part::Translate(_))).count();
        let mut r = Outcome::default();
        let mut done = 0;
        if !emit(Ev::Progress(0, total)) {
            r.stopped = true;
            return Ok(r);
        }
        for p in &parts {
            let s = match p {
                Part::Copy(c) => {
                    if !emit(Ev::Text(c)) {
                        r.stopped = true;
                        return Ok(r);
                    }
                    continue;
                }
                Part::Translate(s) => s,
            };
            let ids = self.tok.source_ids(tag, s);
            r.source_tokens += ids.len();
            let limit = out_limit(ids.len());
            let cross = self.cross(&self.encode(&ids)?);
            let sent = if beams > 1 {
                let sent = self.beam(&cross, limit, beams, &mut || emit(Ev::Text("")))?;
                r.stopped |= !emit(Ev::Text(&self.tok.decode(&sent.ids)));
                sent
            } else {
                let mut detok = self.tok.detok();
                let sent = self.greedy(&cross, limit, &mut |t| emit(Ev::Text(&detok.push(t))))?;
                r.stopped |= !emit(Ev::Text(&detok.finish()));
                sent
            };
            r.out_tokens += sent.ids.len();
            r.cut |= sent.cut;
            r.stopped |= sent.stopped;
            done += 1;
            if r.stopped || !emit(Ev::Progress(done, total)) {
                r.stopped = true;
                return Ok(r);
            }
        }
        Ok(r)
    }
}

/// Best score first; a tie keeps the lower beam and the lower token.
fn order(a: &(f64, usize, u32), b: &(f64, usize, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
}
