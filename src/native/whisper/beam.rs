//! Several decoders over one window, as `whisper_full_with_state` of whisper.cpp runs them: beam search (ROADMAP item 106)
//! and the sampling of the temperature fallback (`best_of`).
//!
//! whisper.cpp does NOT take the k best tokens of a beam: each decoder DRAWS k tokens from its probabilities (with the
//! generators of `rng.rs`), the candidates of all decoders are sorted by their sum of log-probabilities, equal sequences
//! are skipped from the second token on and the decoders that have not finished take the best ones. A finished decoder
//! keeps its sequence and is not refilled. At the end the decoders that did not fail are ranked by the mean
//! log-probability of their result (no length penalty) and the entropy rule.

use super::{
    decode::{prob_of, process_logits, tail_entropy, LogitSource, LoopCfg, LoopOut, ENTROPY_THOLD, ENTROPY_WINDOW},
    rng::{Discrete, Mt19937, MAX_DECODERS},
    tokens::{plant26, plant28},
};

/// Largest beam width accepted.
pub const MAX_BEAM: usize = MAX_DECODERS;

#[derive(Clone)]
struct State {
    /// generated tokens, the end of text included
    tokens: Vec<u32>,
    plogs: Vec<f32>,
    sum: f64,
    has_ts: bool,
    seek_delta: usize,
    result_len: usize,
    failed: bool,
    completed: bool,
}

struct Slot {
    /// `None`: the root source itself (a single sampling decoder needs no copy)
    src: Option<Box<dyn LogitSource>>,
    logits: Vec<f32>,
    state: State,
}

struct Cand {
    slot: usize,
    id: u32,
    plog: f32,
    sum: f64,
}

fn fork_of(src: &dyn LogitSource) -> Result<Box<dyn LogitSource>, String> {
    src.fork().ok_or_else(|| "this decoder cannot run several sequences".to_string())
}

/// Runs `n` decoders from the same prompt. `beam` is `Some(k)` for beam search (k draws per decoder and the shared
/// ranking), `None` for independent sampling. `rngs[j]` belongs to decoder `j`.
pub(crate) fn run_decoders(
    root: &mut dyn LogitSource,
    prompt: &[u32],
    cfg: &LoopCfg,
    n: usize,
    beam: Option<usize>,
    rngs: &mut [Mt19937],
    cancel: &dyn Fn() -> bool,
) -> Result<LoopOut, String> {
    let sp = cfg.rules.sp;
    let (n, k) = if plant26(8) { (1, beam.map(|_| 1)) } else { (n.clamp(1, MAX_BEAM), beam.map(|k| k.clamp(1, MAX_BEAM))) };
    let logits = root.feed(prompt);
    if logits.len() != sp.n_vocab {
        return Err("the decoder returned no logits".to_string());
    }
    let no_speech = prob_of(&logits, sp.nosp as usize);
    let start = State { tokens: Vec::new(), plogs: Vec::new(), sum: 0.0, has_ts: false, seek_delta: 3000, result_len: 0, failed: false, completed: false };
    let mut slots = Vec::with_capacity(n);
    for _ in 0..n {
        let src = if n == 1 && k.is_none() { None } else { Some(fork_of(&*root)?) };
        slots.push(Slot { src, logits: logits.clone(), state: start.clone() });
    }
    for i in 0..cfg.max_steps {
        if cancel() {
            return Err("cancelled".to_string());
        }
        let live: Vec<usize> = (0..n).filter(|&j| !slots[j].state.completed && !slots[j].state.failed).collect();
        let mut cands: Vec<Cand> = Vec::new();
        for &j in &live {
            let s = &slots[j].state;
            let floor = if s.has_ts { s.seek_delta / 2 } else { 0 };
            let mut l = slots[j].logits.clone();
            let lp = process_logits(&cfg.rules, &mut l, &s.tokens, floor);
            let probs: Vec<f32> = l.iter().zip(&lp).map(|(x, p)| if x.is_finite() { p.exp() } else { 0.0 }).collect();
            let dist = Discrete::new(&probs);
            let likeliest = (0..probs.len()).fold(0, |b, t| if probs[t] > probs[b] { t } else { b });
            for _ in 0..k.unwrap_or(1) {
                let drawn = if plant28(5) { likeliest } else { dist.draw(&mut rngs[j]) };
                let id = if probs[drawn] > 0.0 { drawn } else { sp.eot as usize };
                cands.push(Cand { slot: j, id: id as u32, plog: lp[id], sum: s.sum + f64::from(lp[id]) });
            }
        }
        // (decoder, candidate) pairs of this step
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        if k.is_some() {
            cands.sort_by(|a, b| b.sum.total_cmp(&a.sum).then(a.slot.cmp(&b.slot)));
            let same = |a: &Cand, b: &Cand| a.id == b.id && slots[a.slot].state.tokens == slots[b.slot].state.tokens;
            let mut c = 0;
            for &j in &live {
                if c >= cands.len() {
                    c = 0;
                }
                let cur = c;
                c += 1;
                while c < cands.len() && same(&cands[c], &cands[cur]) && i > 0 && !plant28(4) {
                    c += 1;
                }
                chosen.push((j, cur));
            }
        } else {
            chosen = live.iter().enumerate().map(|(c, &j)| (j, c)).collect();
        }
        // copies of the parents are taken before any of them is replaced
        let mut grown = Vec::with_capacity(chosen.len());
        for &(j, c) in &chosen {
            let cand = &cands[c];
            let mut state = slots[cand.slot].state.clone();
            state.tokens.push(cand.id);
            state.plogs.push(cand.plog);
            state.sum = cand.sum;
            let src = match &slots[cand.slot].src {
                Some(s) if k.is_some() => Some(Some(fork_of(&**s)?)),
                _ => None,
            };
            grown.push((j, state, src));
        }
        for (j, state, src) in grown {
            slots[j].state = state;
            if let Some(src) = src {
                slots[j].src = src;
            }
        }
        for &j in &live {
            let s = &mut slots[j].state;
            let id = *s.tokens.last().ok_or_else(|| "no token".to_string())?;
            if id > sp.beg {
                let delta = 2 * (id - sp.beg) as usize;
                if s.has_ts && delta < s.seek_delta && s.result_len < i {
                    s.failed = true; // a timestamp went backwards
                    continue;
                }
                s.seek_delta = delta;
                s.has_ts = true;
                s.result_len = i + 1;
            }
            if id == sp.eot || (s.has_ts && s.seek_delta + 10 >= cfg.window_frames) {
                if s.result_len == 0 && cfg.rules.timestamps {
                    if s.seek_delta + 10 >= cfg.window_frames {
                        s.result_len = i + 1;
                    } else {
                        s.failed = true;
                        continue;
                    }
                }
                if !cfg.rules.timestamps {
                    s.result_len = i + 1;
                    s.seek_delta = 3000;
                }
                s.completed = true;
                continue;
            }
            if i + 1 == cfg.max_steps && (s.result_len == 0 || s.seek_delta < 1500) {
                s.failed = true;
            }
        }
        if slots.iter().all(|s| s.state.completed || s.state.failed) || i + 1 == cfg.max_steps {
            break;
        }
        for slot in slots.iter_mut() {
            if slot.state.completed || slot.state.failed {
                continue;
            }
            let last = [*slot.state.tokens.last().ok_or_else(|| "no token".to_string())?];
            slot.logits = match slot.src.as_mut() {
                Some(s) => s.feed(&last),
                None => root.feed(&last),
            };
            if slot.logits.len() != sp.n_vocab {
                return Err("the decoder ran out of context".to_string());
            }
        }
    }
    let mut best = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (j, slot) in slots.iter_mut().enumerate() {
        let s = &mut slot.state;
        if s.failed || s.result_len == 0 {
            continue;
        }
        let used = &s.tokens[..s.result_len.min(s.tokens.len())];
        if used.len() > ENTROPY_WINDOW && tail_entropy(used) < ENTROPY_THOLD {
            s.failed = true;
            continue;
        }
        let sum: f64 = s.plogs[..used.len()].iter().map(|&p| f64::from(p)).sum();
        let score = if plant26(9) { sum } else { sum / used.len() as f64 };
        if score > best_score {
            best_score = score;
            best = j;
        }
    }
    let s = slots.swap_remove(best).state;
    // a result that failed while decoding was never scored; one that failed the entropy rule was
    let entropy_failed = s.result_len > ENTROPY_WINDOW && tail_entropy(&s.tokens[..s.result_len.min(s.tokens.len())]) < ENTROPY_THOLD;
    let unscored = s.failed && !(entropy_failed && s.completed);
    let result_sum = s.plogs[..s.result_len.min(s.plogs.len())].iter().map(|&p| f64::from(p)).sum();
    let n_sampled = s.tokens.len();
    let mut tokens = s.tokens;
    if tokens.last() == Some(&sp.eot) {
        tokens.pop();
    }
    Ok(LoopOut { tokens, sum_logprob: s.sum, n_sampled, no_speech, has_ts: s.has_ts, seek_delta: s.seek_delta, failed: s.failed, completed: s.completed, result_len: s.result_len, result_sum, unscored })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::whisper::{
        decode::{run_loop, Rules},
        rng::Samplers,
        tokens::Specials,
    };

    /// Logits that depend only on the last token fed: `table` maps a token (0 = the prompt) to (token, probability).
    #[derive(Clone)]
    struct Tree {
        table: Vec<(u32, Vec<(u32, f32)>)>,
        last: u32,
        eot: u32,
    }

    impl LogitSource for Tree {
        fn feed(&mut self, toks: &[u32]) -> Vec<f32> {
            if toks.len() == 1 {
                self.last = toks[0];
            }
            let mut v = vec![-40.0f32; 51865];
            match self.table.iter().find(|r| r.0 == self.last) {
                Some((_, next)) => next.iter().for_each(|&(t, p)| v[t as usize] = p.ln()),
                None => v[self.eot as usize] = 0.0,
            }
            v
        }
        fn restart(&mut self) {
            self.last = 0;
        }
        fn fork(&self) -> Option<Box<dyn LogitSource>> {
            Some(Box::new(self.clone()))
        }
    }

    fn cfg(sp: &Specials) -> LoopCfg<'_> {
        LoopCfg { rules: Rules { sp, space_id: Some(220), timestamps: false, temperature: 0.0 }, max_steps: 20, window_frames: 3000 }
    }

    /// (greedy, beam of five)
    fn both(table: Vec<(u32, Vec<(u32, f32)>)>) -> (Vec<u32>, Vec<u32>) {
        let sp = Specials::new(51865).unwrap();
        let cfg = cfg(&sp);
        let tree = Tree { table, last: 0, eot: sp.eot };
        let greedy = run_loop(&mut tree.clone(), &[sp.sot, sp.transcribe], &cfg, &|| false).unwrap();
        let rngs = Samplers::default();
        let beam = run_decoders(&mut tree.clone(), &[sp.sot, sp.transcribe], &cfg, 5, Some(5), &mut rngs.lock(), &|| false).unwrap();
        assert!(beam.completed && !beam.failed);
        assert_eq!(beam.result_len, beam.tokens.len() + 1, "the end of text is part of the result");
        (greedy.tokens, beam.tokens)
    }

    // the first step is the same for all decoders (whisper.cpp does not skip equal sequences there), so trees branch later
    #[test]
    fn a_beam_finds_the_likelier_sequence_that_greedy_misses() {
        let (g, b) = both(vec![(0, vec![(999, 1.0)]), (999, vec![(1000, 0.4), (1001, 0.6)]), (1001, vec![(1002, 0.5), (1003, 0.5)]), (1000, vec![(1004, 1.0)])]);
        assert_eq!(g, vec![999, 1001, 1002]);
        assert_eq!(b, vec![999, 1000, 1004]);
    }

    #[test]
    fn finished_sequences_are_ranked_by_their_mean() {
        // [999 1000] has the larger SUM, [999 1001 1002 1003] the larger mean
        let (_, b) = both(vec![(0, vec![(999, 1.0)]), (999, vec![(1000, 0.4), (1001, 0.6)]), (1001, vec![(1002, 0.6), (1005, 0.4)]), (1002, vec![(1003, 1.0)]), (1005, vec![(1006, 1.0)])]);
        assert_eq!(b, vec![999, 1001, 1002, 1003]);
    }

    #[test]
    fn the_generators_keep_their_state_between_runs() {
        let sp = Specials::new(51865).unwrap();
        let cfg = cfg(&sp);
        let table = (0..12).map(|i| (if i == 0 { 0 } else { 1000 + 2 * i }, vec![(1002 + 2 * i, 0.5), (1003 + 2 * i, 0.5)])).collect();
        // both branches lead to the same next state: odd tokens are folded onto the even one
        struct Fold(Tree);
        impl LogitSource for Fold {
            fn feed(&mut self, t: &[u32]) -> Vec<f32> {
                if t.len() == 1 {
                    self.0.feed(&[t[0] & !1])
                } else {
                    self.0.feed(t)
                }
            }
            fn restart(&mut self) {}
        }
        let tree = Tree { table, last: 0, eot: sp.eot };
        let rngs = Samplers::default();
        let run = || run_decoders(&mut Fold(tree.clone()), &[sp.sot, sp.transcribe], &cfg, 1, None, &mut rngs.lock(), &|| false).unwrap().tokens;
        let (a, b) = (run(), run());
        assert_eq!(a.len(), 12);
        assert_ne!(a, b, "the second run goes on where the first stopped");
    }
}
