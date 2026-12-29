//! The translation loop: one sentence at a time, greedy by default, an optional small beam, stop and progress.

use super::{
    langs, opus_plant, plant,
    t5::{Cross, SelfCache, T5},
    text::{plan, Part},
    tok::Detok,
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

/// First index of the largest value; `never` is a token that is not a candidate.
fn argmax(v: &[f32], never: Option<u32>) -> u32 {
    let mut best: Option<usize> = None;
    for (i, x) in v.iter().enumerate() {
        if never != Some(i as u32) && best.is_none_or(|b| *x > v[b]) {
            best = Some(i);
        }
    }
    best.unwrap_or(0) as u32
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
    let ln = sum.ln();
    v.iter().map(|x| f64::from(x - max) - ln).collect()
}

/// What the translation loop asks of an encoder-decoder model. The loop itself (greedy, beam, sentence by sentence) is the same for all.
pub trait Seq2Seq: Send + Sync {
    /// The language token for a language code of the window. Outer `None`: the model does not write that language; inner `None`: the
    /// model has one target language and takes no token.
    fn target(&self, code: &str) -> Option<Option<u32>>;
    /// Tokens of a piece of text alone.
    fn count(&self, text: &str) -> usize;
    /// What the encoder reads.
    fn source(&self, tag: Option<u32>, text: &str) -> Vec<u32>;
    fn detok(&self) -> Detok<'_>;
    fn encoder(&self, ids: &[u32]) -> Result<Vec<f32>, String>;
    fn cross_of(&self, hidden: &[f32]) -> Cross;
    fn empty_cache(&self) -> SelfCache;
    /// The logits after the last of `ids`, which follow the tokens in `cache`.
    fn step(&self, cross: &Cross, cache: &mut SelfCache, ids: &[u32]) -> Result<Vec<f32>, String>;
    /// The token the decoder starts with.
    fn start(&self) -> u32;
    /// The end token.
    fn end(&self) -> u32;
    /// A token that must never be chosen (`bad_words_ids` of the Marian models: the padding token).
    fn never(&self) -> Option<u32> {
        None
    }
    /// How the beam search ends: `early_stopping = False` (the default of transformers) instead of `"never"`.
    fn stops_by_current_length(&self) -> bool {
        false
    }
    /// Positions the decoder has.
    fn longest(&self) -> usize {
        MAX_OUT
    }

    /// Greedy decoding with the cache. `on_token` sees every token and returns false to stop.
    fn greedy(&self, cross: &Cross, limit: usize, on_token: &mut dyn FnMut(u32) -> bool) -> Result<Sentence, String> {
        let mut cache = self.empty_cache();
        let (mut ids, mut next) = (Vec::new(), self.start());
        while ids.len() < limit {
            next = argmax(&self.step(cross, &mut cache, &[next])?, self.never());
            if next == self.end() {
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
    /// `early_stopping = "never"` (`_check_early_stop_heuristic`: goes on while an open beam of the longest length could still win) or, for
    /// a model whose `generation_config.json` does not say it, `early_stopping = False` (the length so far instead of the longest one).
    /// `never()` leaves AFTER the softmax, like `NoBadWordsLogitsProcessor`, so its probability is not shared among the others.
    fn beam(&self, cross: &Cross, limit: usize, beams: usize, go_on: &mut dyn FnMut() -> bool) -> Result<Sentence, String> {
        struct Open {
            ids: Vec<u32>,
            sum: f64,
            cache: SelfCache,
            /// token still to be read by the decoder
            next: u32,
        }
        let beams = beams.max(1);
        let mut open = vec![Open { ids: vec![], sum: 0.0, cache: self.empty_cache(), next: self.start() }];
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
                let lp = log_softmax(&self.step(cross, &mut o.cache, &[o.next])?);
                let mut top: Vec<(f64, usize, u32)> = lp.iter().enumerate().map(|(t, l)| (o.sum + l, b, t as u32)).filter(|c| self.never() != Some(c.2)).collect();
                // `order` is total, so the best ones are the same without sorting the whole vocabulary
                if top.len() > 2 * beams {
                    top.select_nth_unstable_by(2 * beams - 1, order);
                    top.truncate(2 * beams);
                }
                cand.extend(top);
            }
            cand.sort_unstable_by(order);
            cand.truncate(2 * beams);
            let mut new: Vec<Open> = Vec::new();
            for (rank, &(sum, b, t)) in cand.iter().enumerate() {
                if t == self.end() {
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
            // the best an open beam can reach: no more loss, divided by the longest length (or, with `early_stopping = False`, by this one)
            let reach = if self.stops_by_current_length() && !opus_plant(4) { step } else { limit }; // planted 4: the rule of T5
            if done.len() == beams && done[beams - 1].0 >= score(best.sum, reach) {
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
    fn translate(&self, code: &str, text: &str, beams: usize, emit: &mut dyn FnMut(Ev) -> bool) -> Result<Outcome, String> {
        let tag = self.target(code).ok_or_else(|| {
            crate::errcode::coded("err_tr_lang_model", &[code], format!("This translation model does not have the language '{code}'."))
        })?;
        let sep = if langs::joins_without_space(code) { "" } else { " " };
        let parts = plan(text, &|s| self.count(s), MAX_SOURCE, sep);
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
            let ids = self.source(tag, s);
            r.source_tokens += ids.len();
            let limit = out_limit(ids.len()).min(self.longest());
            let cross = self.cross_of(&self.encoder(&ids)?);
            let sent = if beams > 1 {
                let sent = self.beam(&cross, limit, beams, &mut || emit(Ev::Text("")))?;
                let mut detok = self.detok();
                let mut text: String = sent.ids.iter().map(|&i| detok.push(i)).collect();
                text.push_str(&detok.finish());
                r.stopped |= !emit(Ev::Text(&text));
                sent
            } else {
                let mut detok = self.detok();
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

impl Seq2Seq for T5 {
    fn target(&self, code: &str) -> Option<Option<u32>> {
        langs::tag_of(code).and_then(|t| self.tok.tag(t)).map(Some)
    }
    fn count(&self, text: &str) -> usize {
        self.tok.encode(text).len()
    }
    fn source(&self, tag: Option<u32>, text: &str) -> Vec<u32> {
        // every language of this family has a tag (`target`)
        self.tok.source_ids(tag.unwrap_or(self.cfg.start), text)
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
        if plant(7) {
            self.tok.eos // planted 7: the decoder starts with the wrong token
        } else {
            self.cfg.start
        }
    }
    fn end(&self) -> u32 {
        self.tok.eos
    }
}

/// Best score first; a tie keeps the lower beam and the lower token.
fn order(a: &(f64, usize, u32), b: &(f64, usize, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
}
