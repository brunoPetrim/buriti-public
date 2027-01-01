//! The fastest way to read a prompt on a Mac, chosen by measuring when a chat model loads (round a72, macOS on Apple Silicon only).
//!
//! Why: the "Help us" report of a real Apple M1 Pro (version 0.9.8, Qwen3 0.6B Q4_K_M, the same tokens in every row) showed Apple's Accelerate
//! library (`blas.rs`, until now only with `BURITI_ACCELERATE=1`) reading a prompt of 464 tokens 2.52 times faster in one pass of 512 tokens,
//! 2.06 times in passes of 256 and 1.51 times in passes of 128, while the virtual M1 of the CI showed no gain at all (+5.9%, -21.6% at 128, -5.1%
//! at 512). No fixed default is right for every Mac, so the loaded model is timed on the machine itself.
//!
//! What one pass through the library costs (read from `blas.rs`, and it fits the three numbers of that report): a FIXED part, turning the
//! weights into floats, which does not depend on the number of tokens, plus a part per token. With 464 tokens the report gives 0.638 s in one
//! pass, 0.782 s in two and 1.063 s in four: a fixed part of 0.144 s and 1.065 ms per token predict 1.07 s for the third number. The engine's own
//! kernels took 3.0 ms per token (the line `read 32 tokens in 96 ms` of the same report). Hence:
//!   * a larger pass is better (fewer fixed parts), and a pass of few tokens is WORSE than the own kernels (32 tokens: 163 ms against 96 ms in the
//!     load lines of that report), so the choice carries a number of tokens FROM which a pass goes through the library;
//!   * two timed passes of the library (32 tokens and a long one) give both parts, and with them the time of any pass size. Until a75 the
//!     long one had 128 tokens; it has 256 now (see below why), so only the pass of 512 tokens is still a prediction.
//!
//! The trial (`measure`, since a75), inside the engine's own thread pool, in sessions of its own (nothing of a conversation is touched).
//! WHY IT CHANGED: the report of a real Apple M5 with 0.9.11 (Gemma 3 270M Q8_0, a real prompt of 464 tokens) showed the older trial
//! wrong and unsteady. Its line was "own kernels 32 tokens in 20 ms; Accelerate 32 in 38, 128 in 98 ms; ... Accelerate 0.9x, 1.3x needed",
//! while the row with the library forced read the real prompt 2.90 times faster; and other processes of the same program said 1.2x, 1.5x
//! and 2.3x (the pass of 128 tokens took 98 ms in one process and 67 ms in another). Two causes, both by reading:
//!   * The LEVER. A prompt of 512 tokens was predicted from passes of 32 and 128: one pass of 512 is `5 x large - 4 x small`, so 32% less
//!     in the large pass (98 to 67 ms) is 46% less in the prediction (338 to 183 ms) and the verdict goes from 0.9x to 1.7x.
//!   * The POSITION. The own kernels were timed on the first 32 positions only (1600 tokens a second); the real prompt ran at 673. The
//!     products cost the same at every position, the attention costs more with every position before it, and in that process the NEON
//!     attention had been switched off by a false alarm of its check, so the attention was the scalar one: a trial of 32 positions cannot
//!     see that. (For the same reason the 2.90 is NOT the gain of the library: the forced rows kept the NEON attention. See below.)
//! What is timed now, in rounds:
//!   * every round: the library on 32 tokens and 8 single tokens of an answer; the own kernels on 32 tokens and 8 single tokens;
//!   * the first and the third round, between those two: ONE session in which the library reads `long` tokens (256, or 128 when the
//!     context is too short for a pass of 256) and then the own kernels read 32 more, at positions `long` to `long + 31`. The long pass is
//!     the pass the choice is about, timed and not extrapolated, and the 32 late tokens are the own kernels where a prompt of 512 tokens
//!     has its middle.
//! The second round runs in the other order (the own kernels first). So the two ways alternate, and nothing runs only to warm up: the time
//! of each PASS is the BEST (shortest) of its measurements (`best`, pure), because whatever disturbs a pass (pages not in memory yet, the
//! first call of the library, another program) only ever adds time; the first round is the warm-up of the others. The time of a token of
//! the answer stays the median of the three rounds (`median`), each round giving the fastest of its last 4 tokens.
//! The price, by arithmetic from the lines of the reports, NOT measured: on the M1 Pro (Qwen3 0.6B) the old trial was 3 x (0.178 + 0.08 +
//! 0.280 + 0.111 + 0.08) = 2.2 s; the new one is 3 x (0.178 + 0.08 + 0.111 + 0.08) + 2 x (0.416 + about 0.13) = about 2.4 to 2.5 s, so
//! about 0.3 s more. On the M5 (Gemma 3 270M) about 0.73 s before and about 0.8 to 0.9 s now. A model seven times larger takes about seven
//! times longer, once: the result is kept. The cap: when the FIRST measurement of the own kernels took more than half a second for its 32
//! tokens, nothing is repeated (one round, and the log line says "x1"). A first library pass above 3 s ends the trial as before.
//!
//! The rule (`decide`, pure). From the two passes of the own kernels comes what one more position adds to a token (`growth`; never under
//! zero), which is the attention, the same code for both ways; the library's two passes, less that part, give its fixed part and its part
//! per token (`fit`). With them the time of a prompt of 512 tokens is predicted for both ways, the attention included in both. With a long
//! pass of 256 tokens the own kernels come out as `own + 15 x late` and the library in passes of 256 as `2 x long` plus the attention of
//! the second half: no measurement is multiplied by more than its share of the prompt. The library is chosen only when
//!   1. every time is a positive finite number;
//!   2. a pass size fits the context (128, 256 or 512 tokens, at most half of the context);
//!   3. the predicted time of that prompt is at least 1.20 times shorter than with the own kernels; among the sizes the largest predicted
//!      gain wins, the smaller pass on a tie. Why 1.20 and no longer 1.30: the 1.30 covered a noise of 19 to 20% between processes that the
//!      lever above made larger (1.45 times); now a wrong long pass moves the verdict by its own error in passes of 256 and by about 1.2
//!      times it for one pass of 512 (a context too short for a pass of 256 keeps the old lever: there the long pass has 128 tokens). A margin stays because the
//!      library costs memory and gives other bits than the own kernels, so a gain inside the noise is not worth it. It is a choice, not a
//!      measurement: the next report of a real Mac says whether it holds;
//!   4. a single token of the answer right after a library pass is not more than 10% slower than after a pass of the own kernels. By reading,
//!      the library cannot be in the path of a single token (`blas::use_for_way` refuses fewer than 32 activations and the choice never goes
//!      under 64), yet the report of the M1 Pro shows the answer slower after it (0.69x, 0.80x, 0.95x; and 10.8 against 9.4 ms per token in
//!      its load lines), so the state of the machine after a library pass is measured instead of assumed. The first 4 of the 8 tokens are
//!      not counted.
//! `from` is the number of tokens at which a library pass equals the own kernels, plus 25%, rounded up to 32, never under 64.
//!
//! About the answer of that M5 report, 2.12 times faster in the rows with the library forced: by reading, `BURITI_ACCELERATE=1` cannot
//! change a single token (see 4). What differed between those rows and the default was the NEON attention: the default process had
//! switched it off (the check measured 2.11e-5 against a tolerance of 2e-5), the forced rows had not (a guess why: the first calls the check
//! looks at carried other values there, a little under the tolerance). So that 2.12, and an unknown share of the 2.90 of the prompt, belong
//! to the attention, as far as reading can tell; nobody measured it. Nothing in this file is built on them.
//!
//! The choice belongs to the loaded model (`Gguf::mac_read`, read by `Model::matmat`): it is fixed for the load, written once to the log with
//! the times, and kept in `<data>/mac-read/<hash>.json` (numbers only). The hash covers the program version, the chip, the version of macOS,
//! the model file (name, size, date), the number of threads and the pass sizes that fit, so any of them changing means a new trial.
//!
//! Switches (environment only, never the web): `BURITI_ACCELERATE` set (1 = on, 0 = off) decides as before and no trial runs;
//! `BURITI_NO_MAC_TRIAL=1` skips the trial and keeps the own kernels; `BURITI_PREFILL_BATCH` set skips it too (the person fixed the pass);
//! `BURITI_MAC_TRIAL=1` measures again even when a result is kept. Not tried in this version: a model file under 64 MiB, a model on the GPU or divided with it, the
//! architectures with a forward pass of their own (Qwen3.5, Gemma 4, gpt-oss, DeepSeek, Liquid and the others of that list), layers streamed
//! from the disk. When rearranged weights would have to come back from the file for the library, the free memory must hold them and a margin.
//!
//! THE TRIAL OF a75 HAS NOT RUN ON A MAC (the one before it ran on three: the reports above). The rule, the kept choice and the switches are
//! pure and tested on every system; the times are a Mac's to give.
//! Plants: `BURITI_PLANT_A72_MACAUTO=1..19` (filters `a72_macauto_` and `a75_macauto_`).

#![cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Model;

/// Tokens per pass the library may get.
pub(crate) const SIZES: [usize; 3] = [128, 256, 512];
/// The short timed pass.
const SMALL: usize = 32;
/// The long library pass: `LONG` tokens when a pass of that size fits the context, else `LONG_LOW`.
const LONG: usize = 256;
const LONG_LOW: usize = 128;
/// Single tokens after a pass; the first half is not counted.
const DECODES: usize = 8;
/// The prompt whose predicted time decides.
const REF_PROMPT: usize = 512;
/// The library has to read that prompt this many times faster (1.30 until a75: see the head of the file).
const MARGIN: f64 = 1.20;
/// A token of the answer may be this much slower after a library pass.
const DECODE_SLACK: f64 = 1.10;
/// A pass of fewer tokens never goes through the library, whatever the times say.
const FROM_MIN: usize = 64;
/// Rounds of the trial. The short passes and the single tokens are timed in every round, the long library pass and the late pass of the own
/// kernels in the rounds that start with the library (the first and the third).
const REPEATS: usize = 3;
/// When the first measurement of the own kernels (`SMALL` tokens) took more seconds than this, nothing is repeated.
/// Half a second (lead, 2026-12-30): the three measurements are for the small models whose single timing wandered between loads (35 to 243 ms
/// on the Macs seen); a model that needs more than this for the first pass is measured once, as before, so that the load of a large model does
/// not wait tens of seconds for a trial.
const REPEAT_CAP: f64 = 0.5;
/// A first pass longer than this ends the trial.
const GIVE_UP: Duration = Duration::from_secs(3);
/// A model file under this size is not tried.
const SMALL_FILE: u64 = 64 << 20;
/// How the log line of a model that reads its prompts through the library starts (the "Help us" battery looks for it).
pub(crate) const LIBRARY_MARK: &str = "prompt on this Mac: Accelerate";

/// What a loaded model does with the passes of a prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// Nothing was chosen for this model: the process decides (`BURITI_ACCELERATE`), as before this round.
    Process,
    /// The engine's own kernels.
    Own,
    /// `pass` tokens per pass; a pass of at least `from` tokens goes through Apple's library.
    Library { pass: usize, from: usize },
}

/// The choice of one loaded model (a field of its `Gguf`): one number, read once per product.
#[derive(Default)]
pub(crate) struct Slot(AtomicU32);

impl Slot {
    pub(crate) fn set(&self, w: Way) {
        let v = match w {
            Way::Process => 0,
            Way::Own => 1,
            Way::Library { pass, from } => ((pass.clamp(1, 0xffff) as u32) << 16) | from.clamp(1, 0xffff) as u32,
        };
        self.0.store(v, Ordering::Relaxed);
    }

    pub(crate) fn get(&self) -> Way {
        match self.0.load(Ordering::Relaxed) {
            0 => Way::Process,
            1 => Way::Own,
            v => Way::Library { pass: (v >> 16) as usize, from: (v & 0xffff) as usize },
        }
    }

    /// For a product of `n` activations: `None` = the process decides, `Some(true)` = through the library.
    #[inline]
    pub(crate) fn library_for(&self, n: usize) -> Option<bool> {
        match self.get() {
            Way::Process => None,
            Way::Own => Some(false),
            Way::Library { from, .. } => Some(n >= from || plant(8)),
        }
    }

    /// What the keys of the caches on disk add: the values of a prompt read through the library are not those of the own kernels.
    pub(crate) fn tag(&self) -> String {
        match self.get() {
            Way::Library { pass, from } => format!("/lib={pass}.{from}"),
            _ => String::new(),
        }
    }
}

impl Model {
    /// The choice of this loaded model.
    pub(crate) fn mac_read(&self) -> &Slot {
        &self.gguf.mac_read
    }

    /// The bytes of the model file (or of the model built in memory from a folder).
    fn mac_file_bytes(&self) -> u64 {
        self.gguf.mmap.len() as u64
    }

    /// The file bytes of the layer matrices that were rearranged at the load (the library reads the stored rows, so these pages come back
    /// from the file). `None` = no trial for this model: a forward pass of its own, or layers streamed from the disk.
    fn mac_repacked_bytes(&self) -> Option<u64> {
        let own_path = self.sc2.is_some()
            || self.q35.is_some()
            || self.q4x.is_some()
            || self.lag.is_some()
            || self.g4.is_some()
            || self.oss.is_some()
            || self.ds2.is_some()
            || self.glm.is_some()
            || self.bl3.is_some()
            || self.ink.is_some()
            || self.ds41.is_some()
            || self.nh.is_some()
            || self.nc.is_some();
        if own_path || self.layers.is_empty() || self.gguf.lstream.get().is_some() || self.gguf.moe_stream.get().is_some() {
            return None;
        }
        let mut n = 0u64;
        for l in &self.layers {
            let experts = l.moe.iter().flat_map(|m| m.experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]));
            for t in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter().chain(l.muse.iter().map(|m| &m.gate)).filter(|t| t.rows > 0).chain(experts) {
                if t.rep.is_some() {
                    n += (t.rows * t.row_bytes) as u64;
                }
            }
        }
        Some(n)
    }
}

/// The tokens per pass of the prompts of this model when the trial chose the library; `None` = the default of the process.
pub(crate) fn pass_of(model: &Model) -> Option<usize> {
    match model.mac_read().get() {
        Way::Library { pass, .. } => Some(pass),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ the rule (pure)

/// Seconds: the best of the measurements of each pass, the median of those of a token. A value that is not a positive finite number means
/// that the trial failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Times {
    /// one pass of `SMALL` tokens with the engine's own kernels, at the start of a context
    pub own: f64,
    /// the same pass at positions `long` to `long + SMALL - 1`, right after the long library pass in the same session
    pub own_late: f64,
    /// one pass of `SMALL` and one of `long` tokens through the library, each at the start of a context
    pub lib_small: f64,
    pub lib_large: f64,
    /// one token of an answer right after the short own pass, and right after the short library pass
    pub decode_own: f64,
    pub decode_lib: f64,
    /// the tokens of the long library pass (`LONG` or `LONG_LOW`)
    pub long: usize,
    /// complete rounds: `REPEATS`, 1 when the model was too slow to repeat, 0 when the trial gave up
    pub rounds: u32,
}

impl Times {
    fn list(&self) -> [f64; 6] {
        [self.own, self.own_late, self.lib_small, self.lib_large, self.decode_own, self.decode_lib]
    }
}

/// The tokens of the long library pass for these pass sizes: the pass of `LONG` tokens when the context has room for it.
pub(crate) fn long_of(sizes: &[usize]) -> usize {
    if sizes.contains(&LONG) || plant(19) {
        LONG
    } else {
        LONG_LOW
    }
}

/// Why the own kernels stay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// a time is missing, zero, negative or not finite
    Failed,
    /// no pass size fits the context
    NoSize,
    /// the library does not win by the margin
    Margin,
    /// a token of the answer was slower after a library pass
    Decode,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Verdict {
    /// `Way::Own` or `Way::Library`
    pub way: Way,
    pub why: Option<Why>,
    /// how many times faster the library is predicted to read the reference prompt with its best pass size (0 when nothing was predicted)
    pub gain: f64,
}

fn usable(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// The median of the measurements of one time: the middle one in order (the mean of the two middle ones of an even count). Never NaN:
/// no measurement at all, or one that is not a finite number, gives infinity, which `decide` reads as a trial that failed.
pub(crate) fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    if plant(13) {
        return xs[0];
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    if plant(14) {
        return v[v.len() - 1];
    }
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        v[m - 1] / 2.0 + v[m] / 2.0 // halved first: the sum of two large numbers is not allowed to overflow
    }
}

/// The time of a pass from its measurements: the shortest. A disturbance (pages that are not in memory yet, the first call of the library,
/// another program) only ever adds time, so one clean measurement among them is enough, in any place. Never NaN: no measurement at all, or
/// one that is not a finite number, gives infinity, which `decide` reads as a trial that failed.
pub(crate) fn best(xs: &[f64]) -> f64 {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    if plant(18) {
        return xs[0];
    }
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

/// Is the trial repeated after its first measurements? Not when the own kernels took more than `REPEAT_CAP` seconds for their first pass:
/// two more measurements of everything would hold the load of a slow model for too long.
pub(crate) fn repeats_after(first_own: f64) -> bool {
    plant(15) || (first_own.is_finite() && first_own <= REPEAT_CAP)
}

/// The measurements of a trial, seconds, in the order in which they were taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Samples {
    pub own: Vec<f64>,
    pub own_late: Vec<f64>,
    pub lib_small: Vec<f64>,
    pub lib_large: Vec<f64>,
    pub decode_own: Vec<f64>,
    pub decode_lib: Vec<f64>,
}

impl Samples {
    /// The times of the trial: the best of each list of passes, the median of each list of tokens; `complete` = the complete rounds,
    /// `long` = the tokens of the long library pass.
    pub(crate) fn times(&self, complete: u32, long: usize) -> Times {
        Times { own: best(&self.own), own_late: best(&self.own_late), lib_small: best(&self.lib_small), lib_large: best(&self.lib_large), decode_own: median(&self.decode_own), decode_lib: median(&self.decode_lib), long, rounds: complete }
    }
}

/// The positions before all the tokens of a pass of `n` tokens at the start of a context, added up: 0 + 1 + ... + (n - 1).
fn before(n: usize) -> f64 {
    n as f64 * n.saturating_sub(1) as f64 / 2.0
}

/// Seconds that ONE more position before a token adds to it (the attention), from the two passes of the own kernels: the late one has
/// `long` more positions before each of its `SMALL` tokens. Never under zero: a late pass that was not slower shows no growth.
fn growth(t: &Times) -> f64 {
    if plant(16) {
        return 0.0;
    }
    ((t.own_late - t.own) / (SMALL * t.long.max(1)) as f64).max(0.0)
}

/// The growth a library pass is charged with. The attention is the same code for both ways, so it is the growth of the own kernels; but
/// never more than nine tenths of what a library pass took in all (then the late pass of the own kernels was slower for another reason,
/// and that reason stays with the own kernels).
fn library_growth(t: &Times, grow: f64) -> f64 {
    if plant(17) {
        return 0.0;
    }
    grow.min(0.9 * t.lib_small / before(SMALL)).min(0.9 * t.lib_large / before(t.long).max(1.0)).max(0.0)
}

/// `(fixed seconds of a library pass, seconds per token)` from the two timed passes, less their attention (`grow` a position). Times that
/// show no fixed part (the long pass was not slower than the short one by more than its tokens explain) are read as all per token, which
/// predicts a slower library.
fn fit(t: &Times, grow: f64) -> (f64, f64) {
    let (small, large) = (t.lib_small - grow * before(SMALL), t.lib_large - grow * before(t.long));
    let per = (large - small) / t.long.saturating_sub(SMALL).max(1) as f64;
    if per <= 0.0 || plant(12) {
        return (0.0, large / t.long.max(1) as f64);
    }
    ((large - per * t.long as f64).max(0.0), per)
}

/// Predicted seconds of the reference prompt in passes of `pass` tokens through the library, its attention included.
fn library_seconds(fixed: f64, per: f64, grow: f64, pass: usize) -> f64 {
    REF_PROMPT.div_ceil(pass.max(1)) as f64 * fixed + REF_PROMPT as f64 * per + grow * before(REF_PROMPT)
}

/// The pass sizes that fit a context: a pass takes at most half of it.
pub(crate) fn sizes_for(ctx: usize) -> Vec<usize> {
    SIZES.iter().copied().filter(|&p| p * 2 <= ctx || plant(5)).collect()
}

/// The tokens from which a pass goes through the library: where the two ways cost the same, plus a quarter, in steps of 32.
fn from_tokens(cross: f64, pass: usize) -> usize {
    let top = pass.max(FROM_MIN);
    if !cross.is_finite() {
        return top;
    }
    let n = (cross * 1.25).ceil().clamp(0.0, 65535.0) as usize;
    (n.div_ceil(32) * 32).clamp(FROM_MIN, top)
}

/// The choice for these times and these pass sizes (ascending). See the head of the file for the four conditions.
pub(crate) fn decide(t: &Times, sizes: &[usize]) -> Verdict {
    let own = |why: Why, gain: f64| Verdict { way: Way::Own, why: Some(why), gain };
    if !t.list().iter().all(|&x| usable(x)) && !plant(3) {
        return own(Why::Failed, 0.0);
    }
    if t.long <= SMALL {
        return own(Why::Failed, 0.0);
    }
    if sizes.is_empty() {
        return own(Why::NoSize, 0.0);
    }
    // the own kernels: a token at position p takes `own_per + grow * p`; the short pass covers the positions 0 to SMALL - 1
    let grow = growth(t);
    let own_per = t.own / SMALL as f64 - grow * (SMALL - 1) as f64 / 2.0;
    let own_seconds = REF_PROMPT as f64 * own_per + grow * before(REF_PROMPT);
    // the library: the same attention, and its own fixed part and part per token
    let lib_grow = library_growth(t, grow);
    let (fixed, per) = fit(t, lib_grow);
    let mut best = (sizes[0], 0.0f64);
    for &p in sizes {
        let g = own_seconds / library_seconds(fixed, per, lib_grow, p);
        // a tie keeps the smaller pass: less memory, and a request that is cancelled stops sooner
        if g > best.1 * (1.0 + 1e-9) || (plant(4) && g >= best.1) {
            best = (p, g);
        }
    }
    let (pass, gain) = best;
    if !(gain >= MARGIN) && !plant(1) {
        return own(Why::Margin, gain);
    }
    if t.decode_lib > t.decode_own * DECODE_SLACK && !plant(2) {
        return own(Why::Decode, gain);
    }
    let cross = if own_per > per { fixed / (own_per - per) } else { f64::INFINITY };
    Verdict { way: Way::Library { pass, from: from_tokens(cross, pass) }, why: None, gain }
}

/// Why no trial runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// `BURITI_ACCELERATE` is set: it decides, on or off
    Accelerate,
    /// `BURITI_NO_MAC_TRIAL=1`
    NoTrial,
    /// `BURITI_PREFILL_BATCH` is set: the person fixed the pass
    PassFixed,
    /// `BURITI_FORCE_GENERIC`
    Generic,
    /// the library failed its self-test
    Unavailable,
    /// a file of a few megabytes: there is nothing to gain, and the synthetic models of the tests stay on one path
    Small,
}

/// The switches, in the order in which they win. The values are those of the environment (`None` = not set).
pub(crate) fn skip_of(accelerate: Option<&str>, no_trial: Option<&str>, pass: Option<&str>, generic: bool) -> Option<Skip> {
    let set = |v: Option<&str>| v.is_some_and(|s| !s.trim().is_empty());
    if set(accelerate) && !plant(7) {
        return Some(Skip::Accelerate);
    }
    if no_trial.is_some_and(|s| !s.trim().is_empty() && s.trim() != "0") && !plant(10) {
        return Some(Skip::NoTrial);
    }
    if set(pass) {
        return Some(Skip::PassFixed);
    }
    generic.then_some(Skip::Generic)
}

/// May the library be tried when `repacked` bytes of rearranged weights would come back from the file? The same margin as the other
/// memory rules of the engine (`repack_iq::margin_bytes`: an eighth of the memory, at least 1 GiB). Nothing rearranged: always.
pub(crate) fn memory_allows(free: u64, total: u64, repacked: u64) -> bool {
    repacked == 0 || free >= repacked.saturating_add((total / 8).max(1 << 30))
}

// ------------------------------------------------------------------------------------------------ the kept choice

/// What the file of an earlier load says.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Saved {
    /// `Way::Own` or `Way::Library`
    pub way: Way,
    /// the six times of `Times::list`, in milliseconds (0 = not measured)
    pub ms: [f64; 6],
    /// the rounds of the trial (`Times::rounds`; 0 = not said)
    pub n: u32,
    /// the tokens of the long library pass (`Times::long`)
    pub long: usize,
}

/// The name of the file: everything that makes an old result worthless is in it.
fn key(identity: &str, machine: &str, threads: usize, sizes: &[usize]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut part = |p: &str| {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p.as_bytes());
    };
    part("buriti-mac-read-2"); // 2 = the trial of a75 (six times and the long pass); a file of the older trial is never read
    part(env!("CARGO_PKG_VERSION"));
    part(if plant(6) { "" } else { machine });
    part(identity);
    part(&threads.to_string());
    part(&sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(","));
    h.finalize()[..12].iter().map(|b| format!("{b:02x}")).collect()
}

fn read_saved(file: &Path, sizes: &[usize]) -> Option<Saved> {
    if plant(11) || std::fs::metadata(file).ok()?.len() > 64 * 1024 {
        return None;
    }
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
    let list = v["ms"].as_array()?;
    if list.len() != 6 {
        return None;
    }
    let long = usize::try_from(v["long"].as_u64()?).ok().filter(|&l| l == LONG || l == LONG_LOW)?;
    let mut ms = [0f64; 6];
    for (o, x) in ms.iter_mut().zip(list) {
        *o = x.as_f64().filter(|x| x.is_finite() && *x >= 0.0)?;
    }
    let way = match v["way"].as_u64()? {
        0 => Way::Own,
        1 => {
            let pass = usize::try_from(v["pass"].as_u64()?).ok()?;
            let from = usize::try_from(v["from"].as_u64()?).ok()?;
            if !sizes.contains(&pass) || from < FROM_MIN || from > pass {
                return None;
            }
            Way::Library { pass, from }
        }
        _ => return None,
    };
    let n = v["n"].as_u64().filter(|&n| n <= REPEATS as u64).unwrap_or(0) as u32;
    Some(Saved { way, ms, n, long })
}

fn write_saved(file: &Path, s: &Saved) -> Result<(), String> {
    let (way, pass, from) = match s.way {
        Way::Library { pass, from } => (1u32, pass, from),
        _ => (0u32, 0, 0),
    };
    let v = serde_json::json!({ "from": from, "long": s.long, "ms": s.ms.to_vec(), "n": s.n, "pass": pass, "way": way });
    let dir = file.parent().ok_or("no folder")?;
    crate::fsafe::ensure_private_dir(dir).and_then(|_| crate::fsafe::write_atomic_private(file, v.to_string().as_bytes())).map_err(|e| e.to_string())
}

// ------------------------------------------------------------------------------------------------ the log line

fn ms_word(ms: f64) -> String {
    if !usable(ms) {
        "?".to_string()
    } else if ms >= 10.0 {
        format!("{ms:.0}")
    } else {
        format!("{ms:.1}")
    }
}

fn way_words(w: Way) -> String {
    match w {
        Way::Library { pass, from } => format!("Accelerate, {pass} tokens per pass from {from}"),
        _ => "the engine's own kernels".to_string(),
    }
}

/// The six times of `Times::list`, in that order: the own kernels on `SMALL` tokens at the start and after `long` positions, the library
/// on `SMALL` and on `long` tokens, a token of the answer after the own kernels and after the library.
fn times_words(ms: &[f64; 6], long: usize) -> String {
    format!("own kernels {SMALL} tokens in {} ms, {} after {long}; Accelerate {SMALL} in {}, {long} in {} ms; answer {} and {} ms", ms_word(ms[0]), ms_word(ms[1]), ms_word(ms[2]), ms_word(ms[3]), ms_word(ms[4]), ms_word(ms[5]))
}

/// The rounds behind the times of the line (`Times::rounds`): " x3", " x1" for a slow model, nothing for a trial that gave up.
fn count_words(n: u32) -> String {
    match n {
        0 => String::new(),
        n => format!(" x{n}"),
    }
}

/// One line for the log and for the "Help us" report, at most 200 characters with ordinary times (the report cuts a line there). It starts
/// with `LIBRARY_MARK` when the library was chosen and always holds the words "kernels" and "Accelerate", which the battery filters by.
/// `n` = the rounds of the trial, `long` = the tokens of its long library pass. The shape, for whoever reads it by program:
/// `prompt on this Mac: <way> (<trial|earlier trial>[ x<rounds>]: own kernels 32 tokens in <ms> ms, <ms> after <long>; Accelerate 32 in
/// <ms>, <long> in <ms> ms; answer <ms> and <ms> ms[; <verdict>])`.
fn line_of(way: Way, ms: &[f64; 6], long: usize, verdict: Option<&Verdict>, n: u32) -> String {
    let end = match verdict {
        None => String::new(),
        Some(v) => match v.why {
            None => format!("; {:.1}x expected", v.gain),
            Some(Why::Failed) => "; the trial failed or took too long".to_string(),
            Some(Why::NoSize) => "; the context is too short for it".to_string(),
            Some(Why::Margin) => format!("; {:.1}x, {MARGIN:.1}x needed", v.gain),
            Some(Why::Decode) => "; slower answer after it".to_string(),
        },
    };
    let what = if verdict.is_some() { "trial" } else { "earlier trial" };
    format!("prompt on this Mac: {} ({what}{}: {}{end})", way_words(way), count_words(n), times_words(ms, long))
}

fn skip_line(s: Skip) -> String {
    let why = match s {
        Skip::Accelerate => "BURITI_ACCELERATE is set and decides",
        Skip::NoTrial => "BURITI_NO_MAC_TRIAL is set",
        Skip::PassFixed => "BURITI_PREFILL_BATCH is set",
        Skip::Generic => "BURITI_FORCE_GENERIC is set",
        Skip::Unavailable => "the library failed its self-test",
        Skip::Small => "the model is too small to gain from it",
    };
    format!("prompt on this Mac: the default kernels, no trial of Accelerate ({why})")
}

// ------------------------------------------------------------------------------------------------ at the load

/// What the load gives.
pub(crate) struct Ask<'a> {
    pub model: &'a Model,
    pub pool: &'a rayon::ThreadPool,
    /// the threads of `pool`
    pub threads: usize,
    /// the context of the sessions
    pub ctx: usize,
    /// the whole model computes on the processor
    pub on_cpu: bool,
    /// name, size and date of the model file (`convstate::model_identity`); `None` = nothing is kept
    pub identity: Option<&'a str>,
    /// `<data>/mac-read`
    pub dir: PathBuf,
}

/// What does not come from the model: the switches, the machine, the memory.
pub(crate) struct Env<'a> {
    pub skip: Option<Skip>,
    /// `BURITI_MAC_TRIAL=1`: measure even when a result is kept
    pub again: bool,
    /// chip and version of the system
    pub machine: &'a str,
    /// free and total memory, bytes
    pub ram: (u64, u64),
}

/// Where the choice of a load came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    Skipped(Skip),
    /// not a model this version tries (on the GPU, a forward pass of its own, streamed layers)
    NotTried,
    /// the memory rule refused
    Memory,
    Saved,
    Measured,
}

/// Chooses the way of `a.model`, sets it in the model and returns where it came from and the line for the log. Portable: `measure` gives
/// the times (the real trial on a Mac, fixed numbers in the tests).
pub(crate) fn settle_with(a: &Ask, env: &Env, measure: &dyn Fn() -> Times) -> (Source, Way, String) {
    let slot = a.model.mac_read();
    slot.set(Way::Process);
    if let Some(s) = env.skip {
        return (Source::Skipped(s), Way::Process, skip_line(s));
    }
    let Some(repacked) = a.model.mac_repacked_bytes().filter(|_| a.on_cpu) else {
        return (Source::NotTried, Way::Process, "prompt on this Mac: the default kernels, no trial of Accelerate for this kind of model or for the GPU".to_string());
    };
    if !memory_allows(env.ram.0, env.ram.1, repacked) {
        let mb = |b: u64| b >> 20;
        return (Source::Memory, Way::Process, format!("prompt on this Mac: the default kernels, no trial of Accelerate ({} MB of rearranged weights would come back from the file, {} MB are free)", mb(repacked), mb(env.ram.0)));
    }
    let sizes = sizes_for(a.ctx);
    let file = a.identity.map(|id| a.dir.join(format!("{}.json", key(id, env.machine, a.threads, &sizes))));
    if !env.again {
        if let Some(s) = file.as_deref().and_then(|f| read_saved(f, &sizes)) {
            slot.set(s.way);
            return (Source::Saved, s.way, line_of(s.way, &s.ms, s.long, None, s.n));
        }
    }
    let t = measure();
    let v = decide(&t, &sizes);
    slot.set(v.way);
    let mut ms = t.list();
    for x in ms.iter_mut() {
        *x = if usable(*x) { *x * 1e3 } else { 0.0 };
    }
    if let Some(f) = &file {
        if let Err(e) = write_saved(f, &Saved { way: v.way, ms, n: t.rounds, long: t.long }) {
            eprintln!("[native] prompt on this Mac: the result of the trial was not kept: {e}");
        }
    }
    (Source::Measured, v.way, line_of(v.way, &ms, t.long, Some(&v), t.rounds))
}

/// One pass of `n` tokens in a session of its own, then, when asked, single tokens of an answer: the seconds of the pass and of the fastest
/// of the last half of those tokens.
fn one(model: &Model, toks: &[u32], n: usize, decode: bool) -> (f64, f64) {
    // a context that is a multiple of 64, as the trial of the threads uses (`threadtune::measure`): the block caches count in whole blocks
    let mut s = model.new_session((n + DECODES).div_ceil(64) * 64);
    let t0 = Instant::now();
    model.forward_batch(&mut s, &toks[..n], 0, true);
    let pass = t0.elapsed().as_secs_f64();
    let mut best = f64::INFINITY;
    if decode {
        for i in 0..DECODES {
            let t0 = Instant::now();
            model.forward(&mut s, toks[n + i], n + i, true);
            if i >= DECODES / 2 {
                best = best.min(t0.elapsed().as_secs_f64());
            }
        }
    }
    (pass, best)
}

/// One session: the library reads `long` tokens at the start of the context, then the own kernels read `SMALL` more right after them. The
/// seconds of the two passes. The second pass is the own kernels at the positions where a long prompt has its middle: its attention looks
/// back over `long` real positions (computed by the pass before it, not made up: the check of the NEON attention may be watching).
fn long_pair(model: &Model, slot: &Slot, toks: &[u32], long: usize) -> (f64, f64) {
    let mut s = model.new_session((long + SMALL).div_ceil(64) * 64);
    slot.set(Way::Library { pass: long, from: SMALL });
    let t0 = Instant::now();
    model.forward_batch(&mut s, &toks[..long], 0, true);
    let library = t0.elapsed().as_secs_f64();
    slot.set(Way::Own);
    let t0 = Instant::now();
    model.forward_batch(&mut s, &toks[long..long + SMALL], long, true);
    (library, t0.elapsed().as_secs_f64())
}

/// The trial: see the head of the file. `long` = the tokens of the long library pass (`long_of`). The way of the model is put back when it
/// ends, also by a panic.
pub(crate) fn measure(model: &Model, pool: &rayon::ThreadPool, long: usize) -> Times {
    let long = if long > SMALL { long } else { LONG_LOW };
    struct Back<'a>(&'a Slot, Way);
    impl Drop for Back<'_> {
        fn drop(&mut self) {
            if !plant(9) {
                self.0.set(self.1);
            }
        }
    }
    let slot = model.mac_read();
    let _back = Back(slot, slot.get());
    let vocab = model.cfg.n_vocab.max(1) as u32;
    let toks: Vec<u32> = (0..(long + SMALL + DECODES) as u32).map(|i| (i * 37 + 11) % vocab).collect();
    let mut s = Samples::default();
    let mut complete = 0u32;
    pool.install(|| {
        let start = Instant::now();
        for rep in 0..REPEATS {
            // the library first in the first and third rounds (in the first, whatever is not in memory yet counts against it, and the best
            // of the measurements leaves that one out), the own kernels first in the second
            let library_first = rep % 2 == 0;
            let order = if library_first { [true, false] } else { [false, true] };
            for library in order {
                slot.set(if library { Way::Library { pass: long, from: SMALL } } else { Way::Own });
                let (pass, decode) = one(model, &toks, SMALL, true);
                if library {
                    s.lib_small.push(pass);
                    s.decode_lib.push(decode);
                    if rep == 0 && start.elapsed() > GIVE_UP {
                        return; // a model this slow would wait most of a minute for the rest: the own kernels stay
                    }
                    if library_first {
                        // the long library pass and, in the same session, the late pass of the own kernels
                        let (library, late) = long_pair(model, slot, &toks, long);
                        s.lib_large.push(library);
                        s.own_late.push(late);
                    }
                } else {
                    s.own.push(pass);
                    s.decode_own.push(decode);
                }
            }
            complete += 1;
            // a slow model is measured once, as before the medians: see `REPEAT_CAP`
            if rep == 0 && !repeats_after(s.own.first().copied().unwrap_or(f64::INFINITY)) {
                break;
            }
        }
    });
    s.times(complete, long)
}

/// The line of the last load of this process, for the "Help us" report; `None` where no model was loaded or the system is not macOS on ARM64.
pub(crate) fn report_line() -> Option<String> {
    last().lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn last() -> &'static Mutex<Option<String>> {
    static V: OnceLock<Mutex<Option<String>>> = OnceLock::new();
    V.get_or_init(|| Mutex::new(None))
}

/// Chip and version of the system, as the "Help us" report names them (`helpme/steps/machine.rs`).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn machine() -> String {
    let mut sys = sysinfo::System::new();
    sys.refresh_cpu_all();
    let chip = sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default();
    format!("{chip}|{}", sysinfo::System::long_os_version().unwrap_or_default())
}

/// At the load of a chat model, after the number of threads is settled: chooses how this model reads its prompts, says it once in the log.
/// Does nothing outside macOS on ARM64.
pub(crate) fn settle(a: Ask) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        // a test build never tries: the tests of the engine compare numbers, and a choice made by the clock would change them
        if cfg!(test) {
            return;
        }
        let var = |k: &str| std::env::var(k).ok();
        let (acc, no, pass, again) = (var("BURITI_ACCELERATE"), var("BURITI_NO_MAC_TRIAL"), var("BURITI_PREFILL_BATCH"), var("BURITI_MAC_TRIAL"));
        let mut skip = skip_of(acc.as_deref(), no.as_deref(), pass.as_deref(), super::super::force_generic());
        if skip.is_none() && a.model.mac_file_bytes() < SMALL_FILE {
            skip = Some(Skip::Small);
        }
        if skip.is_none() && !super::blas::available() {
            skip = Some(Skip::Unavailable);
        }
        let machine = machine();
        let env = Env { skip, again: again.is_some_and(|v| v.trim() == "1"), machine: &machine, ram: super::super::repack_iq::ram_now() };
        let (model, pool) = (a.model, a.pool);
        let long = long_of(&sizes_for(a.ctx));
        let (_, _, line) = settle_with(&a, &env, &|| measure(model, pool, long));
        eprintln!("[native] {line}");
        *last().lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ = a;
    }
}

/// Planted defects (tests only, `BURITI_PLANT_A72_MACAUTO=<n>`, read once per process): 1 the margin is not asked for, 2 the time of the answer
/// is not looked at, 3 a time that is not a number is accepted, 4 a tie takes the larger pass, 5 a pass larger than half of the context is
/// offered, 6 the result of another machine is used, 7 `BURITI_ACCELERATE` does not stop the trial, 8 a pass of fewer tokens than `from` goes
/// through the library, 9 the way of the model is not put back after the trial, 10 `BURITI_NO_MAC_TRIAL` is ignored, 11 a kept result is
/// never read, 12 the fixed part of a library pass is left out of the prediction, 13 the first of the measurements of a time is taken in
/// place of their median, 14 the largest is taken, 15 a slow model is measured three times too. Round a75: 16 what a position adds to a token
/// (the late pass of the own kernels) is not looked at, 17 that growth is charged to the own kernels only, 18 the first measurement of a
/// pass is taken in place of the best, 19 the long library pass has 256 tokens even where only a pass of 128 fits.
#[cfg(test)]
fn plant(n: u32) -> bool {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A72_MACAUTO").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
#[path = "macauto_tests.rs"]
mod tests;
