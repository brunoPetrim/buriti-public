//! Prompt-lookup speculative decoding (no second model).
//!
//! When the last two or three generated tokens also occur earlier in the sequence (the prompt or the text generated so far),
//! the tokens that followed them there are a cheap guess for what comes next (code fixes, rewrites, quotes and lists repeat
//! their input). `run()` verifies such a draft with ONE batched forward pass of `[next, draft...]` instead of one pass per token.
//!
//! WHY THE OUTPUT IS IDENTICAL (and not just "almost the same"):
//! * the engine guarantees batch == token by token, bit for bit (CLAUDE.md principle 1), so row `r` of the batch gives exactly
//!   the logits the sequential path would have computed after the same tokens;
//! * the loop in `run()` still samples ONE token per row, in order, with the same sampler, the same penalty window (it reads
//!   `sess.tokens`, which only ever holds committed tokens), the same grammar mask, logprobs tracker, stop rules and the same
//!   random generator draws. The draft is only a PREDICTION of the sampled token: when the sampled token equals the draft the
//!   forward pass is skipped (its KV is already written by the batch), otherwise the sampled token is used exactly as before and
//!   the rest of the draft is dropped. A wrong guess therefore costs time, never a different token. That holds for greedy and for
//!   sampled decoding alike (same seed, same stream).
//! * rollback is cheap because `sess.tokens` is the only record of which KV positions are valid: positions past it are
//!   rewritten by the next forward pass before anything reads them (attention reads positions `0..=pos` only).
//!
//! Not used (falls back to the plain loop): GPU, image/audio input, StarCoder2, Qwen3.5/Qwen3-Next (recurrent state that cannot
//! be restored after a rejected draft) and gpt-oss (own batch pass); see `Model::spec_supported`.
//!
//! A second source of drafts, a small DRAFT MODEL of the same vocabulary (`draft.rs`), uses everything above unchanged: only the
//! way `run()` obtains the draft differs (and the `Governor` of that source has its own limits, `MODEL_*`).

use std::sync::atomic::{AtomicBool, Ordering};

/// Process-wide switch, set from the `speculative` setting when the engine starts (`auto` = on, `off` = off).
static ENABLED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// Tests choose per thread (parallel tests must not see each other's choice): `Some(true/false)` overrides the global.
    static TEST_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Test with teeth: accept this many draft tokens too many (the planted bug the identity test must catch).
    static PLANT_EXTRA_ACCEPT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}

pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    ENABLED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn test_force(v: Option<bool>) {
    TEST_OVERRIDE.with(|c| c.set(v));
}

#[cfg(test)]
pub(crate) fn test_plant_extra_accept(n: usize) {
    PLANT_EXTRA_ACCEPT.with(|c| c.set(n));
}

/// Does the setting value mean "on"? (`auto` and anything unknown = on; `off` = off.)
pub(crate) fn setting_is_on(v: &str) -> bool {
    !v.trim().eq_ignore_ascii_case("off")
}

/// Longest draft verified in one pass.
pub(crate) const MAX_DRAFT: usize = 8;
/// Shortest n-gram (in tokens) that triggers a lookup when the previous draft was not useful; after a useful one the copy is
/// "in progress" and `MIN_NGRAM_RUN` is enough.
pub(crate) const MIN_NGRAM: usize = 3;
pub(crate) const MIN_NGRAM_RUN: usize = 2;
const MAX_NGRAM: usize = 3;

/// The tokens that followed the most recent earlier occurrence of the last `n` tokens of `seq` (`n` from `MAX_NGRAM` down to
/// `min_n`), at most `max` of them. Empty when there is no earlier occurrence or nothing follows it.
pub(crate) fn lookup(seq: &[u32], min_n: usize, max: usize) -> Vec<u32> {
    let len = seq.len();
    if max == 0 {
        return Vec::new();
    }
    for n in (min_n..=MAX_NGRAM).rev() {
        if len < n + 1 {
            continue;
        }
        let key = &seq[len - n..];
        // the most recent earlier occurrence wins (it is the closest copy of what is being written); the occurrence must end
        // before the key itself, so something follows it
        let mut start = len - n; // exclusive upper bound for the occurrence start
        while start > 0 {
            start -= 1;
            if seq[start] == key[0] && seq[start..start + n] == *key {
                let from = start + n;
                let take = (len - from).min(max);
                if take > 0 {
                    return seq[from..from + take].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Decides when a lookup is worth its batch pass. A rejected draft costs a few wasted batch rows, so after drafts that
/// accepted nothing the next lookups are skipped for a while (exponential back-off), and a useful draft re-arms it.
#[derive(Default)]
pub(crate) struct Governor {
    /// consecutive drafts that accepted nothing
    fails: u32,
    /// steps left before the next lookup is tried
    cool: u32,
    /// the last draft was (at least partly) right: the text is being copied right now
    in_run: bool,
    /// totals for the log line
    pub(crate) drafts: usize,
    pub(crate) proposed: usize,
    pub(crate) accepted: usize,
    /// this governor watches a DRAFT MODEL (`draft.rs`), not the prompt lookup: other limits, see `MODEL_*`
    by_model: bool,
    /// judge the draft model by the clock too (see `timed`)
    timed: bool,
    /// time of the plain one-token passes of this request, and how many
    plain: (f64, u32),
    /// time spent drafting and verifying, the tokens those passes delivered, and how many passes (the first one not counted)
    draft_time: (f64, usize, u32),
    first_pass_seen: bool,
    /// the clock stopped the drafting of this request
    pub(crate) too_slow: bool,
}

/// Plain passes timed before the first draft of a request (they cost nothing extra: they are the normal decoding).
pub(crate) const PLAIN_SAMPLES: u32 = 3;
/// Draft passes timed before the clock may stop the drafting.
pub(crate) const TIMED_PASSES: u32 = 6;
/// How much slower than plain decoding drafting must be before it stops (noise margin).
const SLOWER: f64 = 1.1;

/// Is the draft model judged by the clock? Always, outside tests; tests choose per thread, so counts stay deterministic.
pub(crate) fn clock_on() -> bool {
    #[cfg(test)]
    {
        CLOCK.with(|c| c.get()).is_some()
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A30_CLOCK=<n>` (1 = the clock never stops, 2 = the first pass counts).
fn clock_plant(n: u8) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A30_CLOCK").ok().and_then(|v| v.parse::<u8>().ok()) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

#[cfg(test)]
thread_local! {
    /// `Some((plain_secs, draft_pass_secs))`: the clock is on and reads these values instead of the measured ones.
    static CLOCK: std::cell::Cell<Option<(f64, f64)>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn test_clock(v: Option<(f64, f64)>) {
    CLOCK.with(|c| c.set(v));
}

/// Draft MODEL limits (UNTUNED GUESSES, nothing was measured; tune them with `BURITI_DIAG` runs on real pairs before trusting them).
/// A draft model pays its own forward passes even when the guess is wrong, and its proposals are never empty, so it is stopped
/// for the rest of a request below ~33% of the proposed tokens taken (the lookup stops below 20%: its miss only costs batch rows).
/// Lengths: short until a draft was right, then longer (every proposed token costs one draft forward pass).
pub(crate) const MODEL_START_DRAFT: usize = 3;
pub(crate) const MODEL_RUN_DRAFT: usize = 6;
const MODEL_GIVE_UP_DIV: usize = 3;

impl Governor {
    /// The governor of the draft model source (the lookup uses `Governor::default()`).
    pub(crate) fn for_draft_model() -> Governor {
        Governor { by_model: true, ..Default::default() }
    }

    /// The same governor, also judging by the clock: drafting stops for the rest of the request when the time spent proposing and
    /// verifying is more than plain decoding would have taken for the tokens delivered. Acceptance alone cannot tell this: a draft
    /// model pays its own passes, so a good acceptance can still be a loss on a given machine. Only the speed changes: what is
    /// drafted never changes the output.
    pub(crate) fn timed(mut self, on: bool) -> Governor {
        self.timed = on;
        self
    }

    /// A plain one-token pass took `secs`.
    pub(crate) fn plain_pass(&mut self, secs: f64) {
        #[cfg(test)]
        let secs = CLOCK.with(|c| c.get()).map_or(secs, |v| v.0);
        if self.timed {
            self.plain = (self.plain.0 + secs, self.plain.1 + 1);
        }
    }

    /// A draft pass (proposal and verification) took `secs` and delivered `tokens` (the sampled token plus the accepted ones;
    /// 0 when nothing was proposed). The first pass of a request is not counted: the draft model reads the whole prompt in it.
    pub(crate) fn draft_pass(&mut self, secs: f64, tokens: usize) {
        #[cfg(test)]
        let secs = CLOCK.with(|c| c.get()).map_or(secs, |v| v.1);
        if !self.timed {
            return;
        }
        if !self.first_pass_seen && !clock_plant(2) {
            self.first_pass_seen = true;
            return;
        }
        let (t, n, k) = self.draft_time;
        self.draft_time = (t + secs, n + tokens, k + 1);
        let (spent, delivered, passes) = self.draft_time;
        if passes >= TIMED_PASSES && self.plain.1 > 0 && !clock_plant(1) &&spent > SLOWER * delivered as f64 * self.plain.0 / f64::from(self.plain.1) {
            self.too_slow = true;
            self.cool = u32::MAX;
        }
    }

    /// Still timing plain passes before the first draft.
    pub(crate) fn calibrating(&self) -> bool {
        self.timed && self.plain.1 < PLAIN_SAMPLES
    }

    /// Called once per token that would need a forward pass; true = look for a draft now.
    pub(crate) fn want_draft(&mut self) -> bool {
        if self.too_slow || self.calibrating() {
            return false;
        }
        if self.cool > 0 {
            self.cool -= 1;
            return false;
        }
        true
    }

    pub(crate) fn min_ngram(&self) -> usize {
        if self.in_run {
            MIN_NGRAM_RUN
        } else {
            MIN_NGRAM
        }
    }

    /// How long the draft may be: short while the guesses are unproven, longer once a copy is in progress.
    pub(crate) fn max_draft(&self) -> usize {
        if self.by_model {
            return if self.in_run { MODEL_RUN_DRAFT } else { MODEL_START_DRAFT };
        }
        if self.in_run {
            MAX_DRAFT
        } else {
            4
        }
    }

    /// A draft of `proposed` tokens ended with `accepted` of them taken (rejected or cut short by the end of the request).
    pub(crate) fn outcome(&mut self, proposed: usize, accepted: usize) {
        self.drafts += 1;
        self.proposed += proposed;
        self.accepted += accepted;
        if accepted == 0 {
            self.fails += 1;
            self.in_run = false;
            self.cool = (1u32 << self.fails.min(5)) - 1; // 1, 3, 7, 15, 31 steps without a lookup
        } else {
            self.fails = 0;
            self.cool = 0;
            self.in_run = true;
        }
        // conservative rule: a request whose guesses mostly fail (under 20% of the proposed tokens taken after at least 4
        // drafts) stops drafting; a wasted batch row costs more than the rare hit saves
        let div = if self.by_model { MODEL_GIVE_UP_DIV } else { 5 };
        if self.drafts >= 4 && self.accepted * div < self.proposed {
            self.cool = u32::MAX;
        }
    }
}

/// What the last `run()` of this thread did (tests and the benchmark read it).
#[cfg(test)]
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Stats {
    pub drafts: usize,
    pub proposed: usize,
    pub accepted: usize,
    pub gen_secs: f32,
    pub generated: usize,
}

#[cfg(test)]
thread_local! {
    static LAST: std::cell::Cell<Stats> = std::cell::Cell::new(Stats::default());
}

#[cfg(test)]
pub(crate) fn record(g: &Governor, gen_secs: f32, generated: usize) {
    LAST.with(|c| c.set(Stats { drafts: g.drafts, proposed: g.proposed, accepted: g.accepted, gen_secs, generated }));
}

#[cfg(test)]
pub(crate) fn last_stats() -> Stats {
    LAST.with(|c| c.get())
}

#[cfg(test)]
thread_local! {
    static LAST_DRAFT: std::cell::Cell<Stats> = std::cell::Cell::new(Stats::default());
}

/// What the draft model source did in the last `run()` of this thread (the lookup source is in `last_stats`).
#[cfg(test)]
pub(crate) fn record_draft(g: &Governor) {
    LAST_DRAFT.with(|c| c.set(Stats { drafts: g.drafts, proposed: g.proposed, accepted: g.accepted, gen_secs: 0.0, generated: 0 }));
}

#[cfg(test)]
pub(crate) fn last_draft_stats() -> Stats {
    LAST_DRAFT.with(|c| c.get())
}

/// A draft being verified: the batch `[t0, draft...]` already has its KV written; `rows` holds the normalized hidden state of
/// every batch position. `a` = how many draft tokens were accepted so far (the logits in the session belong to row `a`).
pub(crate) struct Pending {
    pub(crate) draft: Vec<u32>,
    pub(crate) rows: Vec<f32>,
    pub(crate) a: usize,
    /// the draft came from the draft model (its outcome goes to that governor), not from the prompt lookup
    pub(crate) by_model: bool,
    /// what proposing and verifying it took (for the clock of the draft model's governor)
    pub(crate) secs: f64,
}

impl Pending {
    /// May the token just sampled (from the logits of row `a`) be taken as the next draft token?
    pub(crate) fn matches(&self, sampled: u32) -> bool {
        #[cfg(test)]
        {
            // planted bug: also "accept" the first `extra` wrong tokens
            let extra = PLANT_EXTRA_ACCEPT.with(|c| c.get());
            if extra > 0 && self.a < self.draft.len() && sampled != self.draft[self.a] {
                return true;
            }
        }
        self.a < self.draft.len() && self.draft[self.a] == sampled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_finds_the_most_recent_copy() {
        // ... 1 2 3 [9 9 9] ... 1 2 3 [7 7] ... 1 2 3 -> the later copy wins
        let seq = [5, 1, 2, 3, 9, 9, 9, 4, 1, 2, 3, 7, 7, 8, 1, 2, 3];
        assert_eq!(lookup(&seq, 3, 8), vec![7, 7, 8, 1, 2, 3]);
        assert_eq!(lookup(&seq, 3, 2), vec![7, 7]);
    }

    #[test]
    fn lookup_needs_the_minimum_ngram_and_something_after_it() {
        assert!(lookup(&[1, 2, 3, 4, 5], 3, 8).is_empty(), "no repeat");
        assert!(lookup(&[1, 2, 3], 3, 8).is_empty(), "too short");
        // a 2-token match is accepted only when min_n is 2
        let seq = [9, 1, 2, 6, 6, 3, 1, 2];
        assert!(lookup(&seq, 3, 8).is_empty());
        assert_eq!(lookup(&seq, 2, 8), vec![6, 6, 3, 1, 2]);
        // the occurrence that ends right at the key (overlap) leaves nothing after it
        assert_eq!(lookup(&[4, 4, 4], 2, 8), vec![4]);
        assert!(lookup(&seq, 2, 0).is_empty());
    }

    #[test]
    fn governor_backs_off_and_rearms() {
        let mut g = Governor::default();
        assert!(g.want_draft());
        g.outcome(4, 0);
        assert!(!g.want_draft(), "one step of silence after the first failure");
        assert!(g.want_draft());
        g.outcome(4, 0);
        assert_eq!((0..3).filter(|_| g.want_draft()).count(), 0, "three steps after the second");
        assert!(g.want_draft());
        g.outcome(4, 3);
        assert!(g.want_draft() && g.min_ngram() == MIN_NGRAM_RUN && g.max_draft() == MAX_DRAFT);
        assert_eq!((g.drafts, g.proposed, g.accepted), (3, 12, 3));
    }

    #[test]
    fn governor_gives_up_on_a_request_whose_guesses_fail() {
        let mut g = Governor::default();
        for _ in 0..4 {
            g.outcome(8, 1); // 12% taken
        }
        assert!(!g.want_draft() && !g.want_draft(), "stopped for the rest of the request");
        let mut ok = Governor::default();
        for _ in 0..4 {
            ok.outcome(8, 4);
        }
        assert!(ok.want_draft());
    }

    #[test]
    fn model_governor_has_its_own_lengths_and_a_stricter_give_up_rule() {
        let mut g = Governor::for_draft_model();
        assert_eq!(g.max_draft(), MODEL_START_DRAFT, "short until a draft was right");
        g.outcome(3, 2);
        assert_eq!(g.max_draft(), MODEL_RUN_DRAFT);
        g.outcome(6, 0);
        assert_eq!(g.max_draft(), MODEL_START_DRAFT, "a miss goes back to short drafts");
        // 25% taken after 4 drafts: the lookup governor keeps going (>= 20%), the model governor stops (< 33%)
        let (mut m, mut l) = (Governor::for_draft_model(), Governor::default());
        for _ in 0..4 {
            m.outcome(8, 2);
            l.outcome(8, 2);
        }
        assert!(l.cool != u32::MAX, "the lookup governor is only backing off, not gone for the request");
        assert!(m.cool == u32::MAX && !m.want_draft(), "the model governor gave up for the rest of the request");
        // 50% taken: the model governor keeps going
        let mut ok = Governor::for_draft_model();
        for _ in 0..4 {
            ok.outcome(6, 3);
        }
        assert!(ok.want_draft());
        assert_eq!(Governor::default().max_draft(), 4, "the lookup governor is untouched");
    }

    #[test]
    fn the_clock_stops_a_draft_model_that_costs_more_than_it_saves() {
        let run = |draft_secs: f64, on: bool| {
            let mut g = Governor::for_draft_model().timed(on);
            for _ in 0..PLAIN_SAMPLES {
                assert_eq!(g.want_draft(), !on, "timed: plain passes are timed first");
                g.plain_pass(1.0);
            }
            // the first pass is huge (the draft model reads the prompt): not counted
            g.draft_pass(1000.0, 4);
            let mut passes = 0;
            while passes < 20 && g.want_draft() {
                g.outcome(3, 3); // every guess right: acceptance alone would never stop it
                g.draft_pass(draft_secs, 4);
                passes += 1;
            }
            (passes, g.too_slow)
        };
        assert_eq!(run(2.0, true), (20, false), "4 tokens in the time of 2 plain ones pays");
        assert_eq!(run(4.2, true), (20, false), "within the noise margin");
        assert_eq!(run(6.0, true), (TIMED_PASSES, true), "slower than plain: stops after the judged passes");
        assert_eq!(run(6.0, false), (20, false), "without the clock nothing changes");
        // a later good outcome does not start it again
        let mut g = Governor::for_draft_model().timed(true);
        (0..PLAIN_SAMPLES).for_each(|_| g.plain_pass(1.0));
        (0..=TIMED_PASSES).for_each(|_| g.draft_pass(9.0, 1));
        g.outcome(3, 3);
        assert!(!g.want_draft(), "stopped for the rest of the request");
    }

    #[test]
    fn setting_values() {
        assert!(setting_is_on("auto") && setting_is_on("") && setting_is_on("Whatever"));
        assert!(!setting_is_on("off") && !setting_is_on(" OFF "));
    }
}
