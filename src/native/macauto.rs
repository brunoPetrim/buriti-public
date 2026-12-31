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
//!   * two timed passes of the library (32 and 128 tokens) give both parts, and with them the time of any pass size. The passes of 256 and 512
//!     tokens are NOT timed: they would take 0.43 s and 0.70 s each on that Mac and model, per round. This is a prediction, said in the log.
//!
//! The trial (`measure`), inside the engine's own thread pool, in sessions of its own (nothing of a conversation is touched): the library on
//! 32 tokens, 8 single tokens of an answer, the library on 128 tokens; the own kernels on 32 tokens, 8 single tokens. That is ONE measurement
//! of each of the five times; it is taken THREE times, one after the other (the second in the other order, the third in the first order
//! again), and each time of the trial is the MEDIAN of its three measurements (`median`, pure). Why three: one short measurement varied too
//! much between loads of the same small model (the own kernels read the 32 tokens in 35 to 243 ms on the virtual Mac of the CI and on a real
//! M5), and so did the choice. Nothing is run only to warm up: the first measurement of the library is the cold one (whatever is not in
//! memory yet counts against it), and the median leaves one odd measurement out, cold or disturbed.
//! The price: on that M1 Pro and model one measurement of each is 0.178 + 0.08 + 0.280 + 0.111 + 0.08 = 0.73 s (arithmetic from the report's
//! numbers, not measured), so the trial is about 2.2 s instead of the about 1.5 s of the two rounds it had before. A model seven times larger
//! takes about seven times longer (about 15 s), once: the result is kept. The cap: when the FIRST measurement of the own kernels took more
//! than half a second for its 32 tokens, nothing is repeated (one measurement of each, as before this change) and the log line says so; the worst
//! trial that still repeats is therefore about 6 times that model, about 13 s by the same arithmetic. A first library pass above 3 s ends
//! the trial as before.
//!
//! The rule (`decide`, pure): the library is chosen only when
//!   1. every time is a positive finite number;
//!   2. a pass size fits the context (128, 256 or 512 tokens, at most half of the context);
//!   3. the predicted time of a prompt of 512 tokens is at least 1.30 times shorter than with the own kernels (the noise of that Mac was 19 to
//!      20% between processes; the gain there was 1.5 to 2.5 times); among the sizes the largest predicted gain wins, the smaller pass on a tie;
//!   4. a single token of the answer right after a library pass is not more than 10% slower than after a pass of the own kernels. By reading,
//!      the library cannot be in the path of a single token (`blas::use_for_way` refuses fewer than 32 activations and the choice never goes
//!      under 64), yet the report shows the answer slower after it (0.69x, 0.80x, 0.95x; and 10.8 against 9.4 ms per token in its load lines),
//!      so the state of the machine after a library pass is measured instead of assumed. The first 4 of the 8 tokens are not counted.
//! `from` is the number of tokens at which a library pass equals the own kernels, plus 25%, rounded up to 32, never under 64.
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
//! NOTHING HERE HAS RUN ON A MAC. The rule, the kept choice and the switches are pure and tested on every system; the times are a Mac's to give.
//! Plants: `BURITI_PLANT_A72_MACAUTO=1..15` (filter `a72_macauto_`).

#![cfg_attr(not(all(target_os = "macos", target_arch = "aarch64")), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Model;

/// Tokens per pass the library may get.
pub(crate) const SIZES: [usize; 3] = [128, 256, 512];
/// The two timed passes.
const SMALL: usize = 32;
const LARGE: usize = 128;
/// Single tokens after a pass; the first half is not counted.
const DECODES: usize = 8;
/// The prompt whose predicted time decides.
const REF_PROMPT: usize = 512;
/// The library has to read that prompt this many times faster.
const MARGIN: f64 = 1.30;
/// A token of the answer may be this much slower after a library pass.
const DECODE_SLACK: f64 = 1.10;
/// A pass of fewer tokens never goes through the library, whatever the times say.
const FROM_MIN: usize = 64;
/// Measurements of each time; the time of the trial is their median.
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

/// Seconds, each the median of its measurements. A value that is not a positive finite number means that the trial failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Times {
    /// one pass of `SMALL` tokens with the engine's own kernels
    pub own: f64,
    /// one pass of `SMALL` and one of `LARGE` tokens through the library
    pub lib_small: f64,
    pub lib_large: f64,
    /// one token of an answer right after the own pass, and right after the small library pass
    pub decode_own: f64,
    pub decode_lib: f64,
    /// complete measurements of each time: `REPEATS`, 1 when the model was too slow to repeat, 0 when the trial gave up
    pub rounds: u32,
}

impl Times {
    fn list(&self) -> [f64; 5] {
        [self.own, self.lib_small, self.lib_large, self.decode_own, self.decode_lib]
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

/// Is the trial repeated after its first measurements? Not when the own kernels took more than `REPEAT_CAP` seconds for their first pass:
/// two more measurements of everything would hold the load of a slow model for too long.
pub(crate) fn repeats_after(first_own: f64) -> bool {
    plant(15) || (first_own.is_finite() && first_own <= REPEAT_CAP)
}

/// The measurements of a trial, seconds, in the order in which they were taken.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Samples {
    pub own: Vec<f64>,
    pub lib_small: Vec<f64>,
    pub lib_large: Vec<f64>,
    pub decode_own: Vec<f64>,
    pub decode_lib: Vec<f64>,
}

impl Samples {
    /// The times of the trial: the median of each list; `complete` = how many times everything was measured.
    pub(crate) fn times(&self, complete: u32) -> Times {
        Times { own: median(&self.own), lib_small: median(&self.lib_small), lib_large: median(&self.lib_large), decode_own: median(&self.decode_own), decode_lib: median(&self.decode_lib), rounds: complete }
    }
}

/// `(fixed seconds of a library pass, seconds per token)` from the two timed passes. Times that show no fixed part (the larger pass was not
/// slower than the smaller one by more than its tokens explain) are read as all per token, which predicts a slower library.
fn fit(t: &Times) -> (f64, f64) {
    let per = (t.lib_large - t.lib_small) / (LARGE - SMALL) as f64;
    if per <= 0.0 || plant(12) {
        return (0.0, t.lib_large / LARGE as f64);
    }
    ((t.lib_large - per * LARGE as f64).max(0.0), per)
}

/// Predicted seconds of the reference prompt in passes of `pass` tokens through the library.
fn library_seconds(fixed: f64, per: f64, pass: usize) -> f64 {
    REF_PROMPT.div_ceil(pass.max(1)) as f64 * fixed + REF_PROMPT as f64 * per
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
    if sizes.is_empty() {
        return own(Why::NoSize, 0.0);
    }
    let (fixed, per) = fit(t);
    let own_per = t.own / SMALL as f64;
    let own_seconds = REF_PROMPT as f64 * own_per;
    let mut best = (sizes[0], 0.0f64);
    for &p in sizes {
        let g = own_seconds / library_seconds(fixed, per, p);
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
    /// the five times of `Times::list`, in milliseconds (0 = not measured)
    pub ms: [f64; 5],
    /// how many measurements each time is the median of (`Times::rounds`; 0 = not said)
    pub n: u32,
}

/// The name of the file: everything that makes an old result worthless is in it.
fn key(identity: &str, machine: &str, threads: usize, sizes: &[usize]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    let mut part = |p: &str| {
        h.update((p.len() as u64).to_le_bytes());
        h.update(p.as_bytes());
    };
    part("buriti-mac-read-1");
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
    if list.len() != 5 {
        return None;
    }
    let mut ms = [0f64; 5];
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
    Some(Saved { way, ms, n })
}

fn write_saved(file: &Path, s: &Saved) -> Result<(), String> {
    let (way, pass, from) = match s.way {
        Way::Library { pass, from } => (1u32, pass, from),
        _ => (0u32, 0, 0),
    };
    let v = serde_json::json!({ "from": from, "ms": s.ms.to_vec(), "n": s.n, "pass": pass, "way": way });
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

fn times_words(ms: &[f64; 5]) -> String {
    format!("own kernels {SMALL} tokens in {} ms; Accelerate {SMALL} in {}, {LARGE} in {} ms; answer {} and {} ms a token", ms_word(ms[0]), ms_word(ms[1]), ms_word(ms[2]), ms_word(ms[3]), ms_word(ms[4]))
}

/// How many measurements each time of the line stands for (`Times::rounds`): nothing to say about a trial that gave up.
fn count_words(n: u32) -> String {
    match n {
        0 => String::new(),
        1 => ", one slow measurement".to_string(),
        n => format!(", medians of {n}"),
    }
}

/// One line for the log and for the "Help us" report, at most 200 characters with ordinary times. It starts with `LIBRARY_MARK` when the
/// library was chosen and always holds the words "kernels" and "Accelerate", which the battery filters by. `n` = the measurements behind
/// each time.
fn line_of(way: Way, ms: &[f64; 5], verdict: Option<&Verdict>, n: u32) -> String {
    let end = match verdict {
        None => String::new(),
        Some(v) => match v.why {
            None => format!("; {:.1}x expected", v.gain),
            Some(Why::Failed) => "; the trial failed or took too long".to_string(),
            Some(Why::NoSize) => "; the context is too short for it".to_string(),
            Some(Why::Margin) => format!("; Accelerate {:.1}x, {MARGIN:.1}x needed", v.gain),
            Some(Why::Decode) => "; the answer got slower after it".to_string(),
        },
    };
    let what = if verdict.is_some() { "trial" } else { "earlier trial" };
    format!("prompt on this Mac: {} ({what}{}: {}{end})", way_words(way), count_words(n), times_words(ms))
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
            return (Source::Saved, s.way, line_of(s.way, &s.ms, None, s.n));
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
        if let Err(e) = write_saved(f, &Saved { way: v.way, ms, n: t.rounds }) {
            eprintln!("[native] prompt on this Mac: the result of the trial was not kept: {e}");
        }
    }
    (Source::Measured, v.way, line_of(v.way, &ms, Some(&v), t.rounds))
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

/// The trial: see the head of the file. The way of the model is put back when it ends, also by a panic.
pub(crate) fn measure(model: &Model, pool: &rayon::ThreadPool) -> Times {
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
    let toks: Vec<u32> = (0..(LARGE + DECODES) as u32).map(|i| (i * 37 + 11) % vocab).collect();
    let mut s = Samples::default();
    let mut complete = 0u32;
    pool.install(|| {
        let start = Instant::now();
        for rep in 0..REPEATS {
            // the library first in the first and third measurements (in the first, whatever is not in memory yet counts against it), the
            // own kernels first in the second
            let order = if rep % 2 == 0 { [true, false] } else { [false, true] };
            for library in order {
                slot.set(if library { Way::Library { pass: LARGE, from: SMALL } } else { Way::Own });
                let (pass, decode) = one(model, &toks, SMALL, true);
                if library {
                    s.lib_small.push(pass);
                    s.decode_lib.push(decode);
                    if rep == 0 && start.elapsed() > GIVE_UP {
                        return; // a model this slow would wait most of a minute for the rest: the own kernels stay
                    }
                    s.lib_large.push(one(model, &toks, LARGE, false).0);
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
    s.times(complete)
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
        let (_, _, line) = settle_with(&a, &env, &|| measure(model, pool));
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
/// place of their median, 14 the largest is taken, 15 a slow model is measured three times too.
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
