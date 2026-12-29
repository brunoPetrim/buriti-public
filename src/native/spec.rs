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
//!   rewritten by the next forward pass before anything reads them (attention reads positions `0..=pos` only). A recurrent state
//!   (Qwen3.5 family, Liquid LFM) is put back with `Model::spec_rewind` (`qwen35_mtp.rs`, A68), bit for bit.
//!
//! Not used (falls back to the plain loop): GPU, image/audio input, StarCoder2 (D200) and the other families with a state of their
//! own; see `Model::spec_supported`.
//!
//! Two more sources of drafts use everything above unchanged, only the way `run()` obtains the draft differs: a small DRAFT MODEL of the
//! same vocabulary (`draft.rs`; its `Governor` has its own limits, `MODEL_*`), and the multi-token-prediction block some files carry
//! (`qwen35_mtp.rs`, `deepseek2/mtp.rs`; limits in `Head`). Order: draft model, lookup, block of the file.
//!
//! A fourth source, first in the order when the answer has a grammar: the text the grammar forces (`forced_draft.rs`, ROADMAP 133).
//!
//! THE CLOCK (A68): the lookup and the block are judged by `Budget`: the time drafting cost beyond plain decoding is a debt that plain passes pay back
//! at 3% of their own time, and nothing drafts while it is above two plain passes. A request can therefore lose about 3% plus a few passes
//! (for each of the two sources) whatever the acceptance. The draft model keeps its own rule (`Governor::draft_pass`).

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
    /// time debt of the lookup or of the MTP block (`None` = not judged by the clock, and always for a draft model)
    budget: Option<Budget>,
    /// this governor watches the MTP block of the file
    head: Option<Head>,
    /// this governor watches the text a grammar forces: right almost always, so long drafts from the start
    forced: bool,
}

/// What drafting has cost beyond plain decoding, in seconds (see the header of the file).
#[derive(Default, Debug)]
struct Budget {
    /// time of one plain pass (moving average) and how many were seen (up to 16)
    plain: f64,
    seen: u32,
    debt: f64,
    /// draft passes made before any plain pass was timed: seconds, tokens, passes
    early: (f64, usize, u32),
    /// the budget kept a draft back at least once
    hit: bool,
}

/// Share of the plain decoding time that wrong guesses may cost.
const MAY_LOSE: f64 = 0.03;
/// Debt (in plain passes) above which nothing drafts, and the credit good drafts can build up.
const DEBT_PASSES: f64 = 2.0;
const CREDIT_PASSES: f64 = 4.0;
/// Draft passes allowed before the first plain pass of a request was timed.
const EARLY_PASSES: u32 = 2;

impl Budget {
    fn add(&mut self, secs: f64) {
        self.debt = (self.debt + secs).max(-CREDIT_PASSES * self.plain);
    }

    fn plain_pass(&mut self, secs: f64) {
        self.seen = (self.seen + 1).min(16);
        self.plain += (secs - self.plain) / f64::from(self.seen);
        let (t, n, _) = std::mem::take(&mut self.early);
        self.add(t - n as f64 * self.plain - MAY_LOSE * secs);
    }

    fn draft_pass(&mut self, secs: f64, tokens: usize) {
        if self.seen == 0 {
            self.early = (self.early.0 + secs, self.early.1 + tokens, self.early.2 + 1);
        } else {
            self.add(secs - tokens as f64 * self.plain);
        }
    }

    fn blocked(&mut self) -> bool {
        let b = if self.seen == 0 { self.early.2 >= EARLY_PASSES } else { self.debt > DEBT_PASSES * self.plain };
        let b = b && !super::model::qwen35::mtp::plant(9);
        self.hit |= b && self.seen > 0;
        b
    }
}

/// Acceptance of the MTP block at every depth of its chain: how deep the next draft goes.
#[derive(Default, Debug)]
struct Head {
    tried: [u32; MAX_HEAD_DRAFT],
    right: [u32; MAX_HEAD_DRAFT],
    /// the first pass reads the end of the prompt through the block: not judged
    warm: bool,
}

/// Longest chain of the MTP block.
pub(crate) const MAX_HEAD_DRAFT: usize = 4;
/// A step of the chain is taken when the chance that it is reached and right is at least this (UNTUNED, no real file was measured).
const HEAD_WORTH: f32 = 0.38;

impl Head {
    fn depth(&self) -> usize {
        let (mut p, mut rate) = (1.0f32, 0.5f32);
        for d in 0..MAX_HEAD_DRAFT {
            // a depth with few samples is taken to be as good as the one before it
            rate = (self.right[d] as f32 + 2.0 * rate) / (self.tried[d] + 2) as f32;
            p *= rate;
            // the first step is always tried here: the budget and the back-off decide whether to draft at all
            if d > 0 && p < HEAD_WORTH {
                return d;
            }
        }
        MAX_HEAD_DRAFT
    }

    fn saw(&mut self, proposed: usize, accepted: usize) {
        // depth `d` was tried when everything before it was right
        for d in 0..proposed.min(accepted + 1).min(MAX_HEAD_DRAFT) {
            self.tried[d] += 1;
            self.right[d] += u32::from(d < accepted);
        }
        if self.tried[0] >= 32 {
            // old counts fade: the text changes
            self.tried.iter_mut().chain(self.right.iter_mut()).for_each(|c| *c /= 2);
        }
    }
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
        CLOCK.with(|c| c.get()).is_some() || REAL_CLOCK.with(|c| c.get())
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
thread_local! {
    /// the benchmark judges by the real clock, as the program does
    static REAL_CLOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn test_real_clock(on: bool) {
    REAL_CLOCK.with(|c| c.set(on));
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
/// Longest draft of forced text: with the sampled token a batch of 32, the default of the prefill.
pub(crate) const FORCED_DRAFT: usize = 31;

impl Governor {
    /// The governor of the draft model source (the lookup uses `Governor::default()`).
    pub(crate) fn for_draft_model() -> Governor {
        Governor { by_model: true, ..Default::default() }
    }

    /// The governor of the MTP block of the file.
    pub(crate) fn for_head() -> Governor {
        Governor { head: Some(Head::default()), ..Default::default() }
    }

    /// The governor of the text a grammar forces.
    pub(crate) fn for_forced() -> Governor {
        Governor { forced: true, ..Default::default() }
    }

    /// The lookup or the block, judged by the time budget (`Budget`).
    pub(crate) fn budgeted(mut self, on: bool) -> Governor {
        self.budget = on.then(Budget::default);
        self
    }

    /// Why this source stopped or was held back: `"clock"`, `"misses"` or nothing.
    fn stopped(&self) -> &'static str {
        if self.too_slow || self.budget.as_ref().is_some_and(|b| b.hit) {
            "clock"
        } else if self.cool == u32::MAX {
            "misses"
        } else {
            ""
        }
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
        if let Some(b) = self.budget.as_mut() {
            b.plain_pass(secs);
        }
    }

    /// A draft pass (proposal and verification) took `secs` and delivered `tokens` (the sampled token plus the accepted ones;
    /// 0 when nothing was proposed). The first pass of a request is not counted: the draft model reads the whole prompt in it.
    pub(crate) fn draft_pass(&mut self, secs: f64, tokens: usize) {
        #[cfg(test)]
        let secs = CLOCK.with(|c| c.get()).map_or(secs, |v| v.1);
        if let Some(b) = self.budget.as_mut() {
            match self.head.as_mut() {
                Some(h) if !h.warm => h.warm = true,
                _ => b.draft_pass(secs, tokens),
            }
        }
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
        if self.too_slow || self.calibrating() || self.budget.as_mut().is_some_and(Budget::blocked) {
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
        if let Some(h) = &self.head {
            return h.depth();
        }
        if self.forced {
            return if self.in_run || self.drafts == 0 { FORCED_DRAFT } else { MAX_DRAFT };
        }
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
        if let Some(h) = self.head.as_mut() {
            // the block proposes at every step, so a miss is normal: only a row of them makes it pause, and it always comes back
            h.saw(proposed, accepted);
            self.fails = if accepted == 0 { self.fails + 1 } else { 0 };
            self.cool = if self.fails >= 3 { (1u32 << (self.fails - 2).min(5)) - 1 } else { 0 };
            return;
        }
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

/// What the last finished request of the own engine did with speculative decoding (`last_report`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Report {
    /// batches verified, tokens proposed in them, tokens taken
    pub drafts: usize,
    pub proposed: usize,
    pub accepted: usize,
    /// tokens of the answer and the seconds they took
    pub generated: usize,
    pub gen_secs: f32,
    /// who proposed: `"none"`, `"grammar"` (the text it forces), `"lookup"`, `"model"` (draft model), `"mtp"` (block of the file, or the Gemma 4 assistant) or `"mixed"`
    pub source: &'static str,
    /// `"clock"` (drafting was slower than plain decoding), `"misses"` (too few proposals were right) or `""`
    pub stopped: &'static str,
    /// speculative decoding was possible for this request (model, setting, processor, text only)
    pub supported: bool,
}

#[allow(dead_code)]
impl Report {
    /// Share of the proposed tokens that were taken (0 to 1).
    pub(crate) fn acceptance(&self) -> f32 {
        self.accepted as f32 / self.proposed.max(1) as f32
    }
}

static REPORT: std::sync::Mutex<Option<Report>> = std::sync::Mutex::new(None);

/// The counters of the last finished request of the own engine in this process, whichever thread ran it; `None` before the first one.
#[allow(dead_code)]
pub(crate) fn last_report() -> Option<Report> {
    *REPORT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The report of one request from its three governors.
pub(crate) fn report(lookup: &Governor, head: &Governor, model: &Governor, assistant: bool, supported: bool, gen_secs: f32, generated: usize) -> Report {
    let of = [(lookup, "lookup"), (head, "mtp"), (model, if assistant { "mtp" } else { "model" })];
    let used: Vec<_> = of.iter().filter(|(g, _)| g.drafts > 0 && !(super::model::qwen35::mtp::plant(10) && std::ptr::eq(*g, head))).collect();
    let sum = |f: fn(&Governor) -> usize| -> usize { used.iter().map(|(g, _)| f(g)).sum() };
    Report {
        drafts: sum(|g| g.drafts),
        proposed: sum(|g| g.proposed),
        accepted: sum(|g| g.accepted),
        generated,
        gen_secs,
        source: match used.as_slice() {
            [] => "none",
            [one] => one.1,
            _ => "mixed",
        },
        stopped: used.iter().map(|(g, _)| g.stopped()).find(|s| !s.is_empty()).unwrap_or(""),
        supported,
    }
}

/// The report with what the text forced by the grammar added.
pub(crate) fn with_forced(mut r: Report, f: &Governor) -> Report {
    if f.drafts > 0 {
        r.source = if r.drafts == 0 { "grammar" } else { "mixed" };
        r.drafts += f.drafts;
        r.proposed += f.proposed;
        r.accepted += f.accepted;
        if r.stopped.is_empty() {
            r.stopped = f.stopped();
        }
    }
    r
}

pub(crate) fn publish(r: Report) {
    *REPORT.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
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

/// The lookup and the block of the file together (the draft model has `record_draft`).
#[cfg(test)]
pub(crate) fn record(g: &Governor, h: &Governor, gen_secs: f32, generated: usize) {
    LAST.with(|c| c.set(Stats { drafts: g.drafts + h.drafts, proposed: g.proposed + h.proposed, accepted: g.accepted + h.accepted, gen_secs, generated }));
}

#[cfg(test)]
thread_local! {
    static SCRIPT: std::cell::RefCell<Option<(Vec<u32>, u32, usize)>> = const { std::cell::RefCell::new(None) };
}

/// Tests: a drafter that knows the plain answer `truth` (prompt included) and is right (`mode` 0), wrong (1) or half right (2) at every step.
#[cfg(test)]
pub(crate) fn test_script(s: Option<(Vec<u32>, u32)>) {
    SCRIPT.with(|c| *c.borrow_mut() = s.map(|(t, m)| (t, m, 0)));
}

#[cfg(test)]
pub(crate) fn test_script_on() -> bool {
    SCRIPT.with(|c| c.borrow().is_some())
}

/// The scripted proposal after `seq` (at most `max` tokens, lengths 1 to 5 in turn), or `None` when no script is set.
#[cfg(test)]
pub(crate) fn scripted(seq: &[u32], max: usize) -> Option<Vec<u32>> {
    SCRIPT.with(|c| {
        let mut c = c.borrow_mut();
        let (truth, mode, call) = c.as_mut()?;
        *call += 1;
        let to = (seq.len() + max.min(1 + *call % 5)).min(truth.len());
        let mut d = truth.get(seq.len()..to).unwrap_or_default().to_vec();
        let bad = match *mode {
            0 => d.len(),
            1 => 0,
            _ => d.len() / 2,
        };
        if let Some(t) = d.get_mut(bad) {
            *t = if *t == 7 { 8 } else { 7 };
        }
        Some(d)
    })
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
    /// who proposed it (its outcome goes to that governor)
    pub(crate) src: Src,
    /// what proposing and verifying it took so far, the logits of the accepted rows included (for the clock)
    pub(crate) secs: f64,
    /// position of the first token of the batch
    pub(crate) start: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Src {
    /// the draft model or the Gemma 4 assistant
    Model,
    /// the text so far
    Lookup,
    /// the MTP block of the file
    Head,
    /// the text the grammar forces
    Forced,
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

    /// The time budget (A68): whatever the acceptance, a request loses about 3% plus a few passes; drafting that pays is never held back.
    #[test]
    fn a68_the_budget_bounds_what_drafting_can_lose() {
        // `cost` of a draft pass in plain passes, `took` accepted tokens; returns (time used, tokens delivered, drafts)
        let run = |mut g: Governor, cost: f64, took: usize| {
            let (mut time, mut tokens, mut drafts) = (0.0, 0usize, 0usize);
            while tokens < 1000 {
                if g.want_draft() {
                    g.outcome(4, took);
                    g.draft_pass(cost, 1 + took);
                    time += cost;
                    tokens += 1 + took;
                    drafts += 1;
                } else {
                    g.plain_pass(1.0);
                    time += 1.0;
                    tokens += 1;
                }
            }
            (time, tokens as f64, drafts)
        };
        for make in [Governor::default as fn() -> Governor, Governor::for_head] {
            for (cost, took) in [(1.5, 0), (2.5, 1), (4.0, 1), (9.0, 2), (30.0, 4)] {
                let (time, tokens, drafts) = run(make().budgeted(true), cost, took);
                assert!(drafts > 0);
                // 3% of the plain time, the threshold, and the passes that may run before the debt is known (one unjudged)
                let bound = tokens * (1.0 + MAY_LOSE) + DEBT_PASSES + 3.0 * cost;
                assert!(time <= bound, "a draft pass of {cost} plain passes for {took} tokens: {time} for {tokens} tokens (bound {bound})");
            }
            let (time, tokens, drafts) = run(make().budgeted(true), 1.6, 3);
            assert!(time < 0.5 * tokens && drafts > 200, "good drafts are never held back: {time} for {tokens}, {drafts} drafts");
            // without the clock the same losing drafts go on
            assert!(run(make(), 4.0, 1).0 > 1500.0);
        }
        let mut g = Governor::default().budgeted(true);
        g.plain_pass(1.0);
        g.draft_pass(9.0, 1);
        assert!(!g.want_draft() && g.stopped() == "clock");
    }

    #[test]
    fn a68_the_chain_of_the_block_follows_its_acceptance() {
        let mut g = Governor::for_head();
        assert_eq!(g.max_draft(), 1, "short until something was right");
        for _ in 0..12 {
            let n = g.max_draft();
            g.outcome(n, n);
        }
        assert_eq!(g.max_draft(), MAX_HEAD_DRAFT, "always right: the whole chain");
        for _ in 0..20 {
            let n = g.max_draft();
            g.outcome(n, 0);
        }
        assert_eq!(g.max_draft(), 1);
        // two misses in a row do not pause it, a longer row does, and it always comes back
        let mut g = Governor::for_head();
        g.outcome(1, 0);
        g.outcome(1, 0);
        assert!(g.want_draft());
        (0..40).for_each(|_| g.outcome(1, 0));
        assert!(!g.want_draft());
        assert!((0..40).any(|_| g.want_draft()), "a pause ends");
    }

    #[test]
    fn setting_values() {
        assert!(setting_is_on("auto") && setting_is_on("") && setting_is_on("Whatever"));
        assert!(!setting_is_on("off") && !setting_is_on(" OFF "));
    }
}
