//! Pin and stream (ROADMAP-PERFORMANCE P12, round a56): run a dense model whose weights do not fit in the free RAM with a PREDICTABLE amount of
//! memory, by treating the memory-mapped file layer by layer.
//!
//! What it does (OFF by default; `stream_layers` setting or `BURITI_STREAM_LAYERS`, values `0` = off, `N` = keep the first N layers pinned, `auto`):
//!  * a pure planner (`plan_with`, `plan_fixed`, `decide`) splits the layers into a PINNED prefix (kept as they are, the first layers, so a pass
//!    starts computing while the reads of the first streamed layer are already running) and the STREAMED rest;
//!  * a scheduler (`Sched`) is told, at the start of every layer `li` of every forward pass (`Model::ls_begin`, called from the three layer loops),
//!    which layers belong to the window (`li` and the next `lookahead` streamed layers, wrapping to the first streamed layers of the next pass), gives
//!    the pages of the layers that left the window back to the OS and asks the OS to read the layers that entered it. So while layer N is computed,
//!    layer N+1 is being read, and layer N-1 has been released;
//!  * the OS calls are behind the `Os` trait: the real one reuses the code of the MoE streaming (`moe_stream::os_prefetch`: `PrefetchVirtualMemory` on
//!    Windows, `madvise(MADV_WILLNEED)` on Linux, Android and macOS) and of the repack (`repack::release_pages_os`: `VirtualUnlock` trims the working
//!    set on Windows, `madvise(MADV_DONTNEED)` elsewhere); other systems do nothing. Tests use a fake that records the calls.
//!
//! REPACK. Repacking copies a weight into the process's own memory, which is exactly what streaming must not do. In streaming mode the STREAMED
//! layers are NOT repacked (`model.rs` skips them): they are read straight from the mapping with the plain kernels, the ones `BURITI_NO_REPACK=1` uses.
//! The PINNED layers are repacked as usual (they live in the process's memory; the file pages are released by the load as always) and their size
//! after the repack is the size of the file bytes (for the IQ formats it can be larger; the plan does not count that).
//!
//! RESULTS. The hints change no byte of the output: the same weights are read by the same kernels. The streamed layers use the plain kernels, so the
//! output equals a run with `BURITI_NO_REPACK=1`; with repack on and everything streamed it is bit-identical to a no-repack run (tests); a run that mixes
//! repacked pinned layers and plain streamed ones is bit-identical to itself with the hints off, but on x86 can differ from the all-repacked run by the
//! float summation order, exactly as the lazy repack of the MoE experts does (`moe_stream.rs`).
//!
//! WHAT IT DOES NOT DO (the log line and the status route say it too): it does not lock memory (`mlock`/`VirtualLock` are not used: they fail under
//! the quotas of ordinary accounts), so under real pressure the OS may still evict a pinned page; it does not manage the embedding table and the output
//! head (read by the OS as before; the output head is read for every token); it does not speed up a model that fits in memory; it does not apply to MoE
//! layers (the experts have their own switches), to models held in memory (Hugging Face / MLX folders), to the GPU path, nor to the loaders of the other
//! architectures (Gemma 4, Qwen3.5, DeepSeek...), which do not call it; with several requests running at once on one model the window follows
//! whichever request called last (hints only, never a wrong result). NOTHING here has been measured on a model larger than RAM: no speed claim.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{json, Value};

use super::{Gguf, Layer, Model, Tensor};

const MB: u64 = 1 << 20;
/// Streamed layers read ahead of the one being computed.
pub(crate) const DEFAULT_LOOKAHEAD: usize = 1;
pub(crate) const MAX_LOOKAHEAD: usize = 4;

/// Planted bugs (`BURITI_PLANT_A56_STREAM=<n>`, test builds only; read once per process):
/// 1 a pinned layer is released; 2 the window starts one streamed layer late (the layer in use is not prefetched); 3 the layer in use is released right
/// after it was prefetched; 4 the planner forgets the window (exceeds the budget); 5 to 19 belong to `batchjob`; 20 the scheduler never releases;
/// 21 `auto_budget` keeps no reserve; 22 the repack skip of the loader is inverted (streamed layers are repacked, pinned ones are not).
#[cfg(test)]
pub(crate) fn plant() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A56_STREAM").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant() -> u32 {
    0
}

// ------------------------------------------------------------------------------------------------ the switch

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// keep the first N layers pinned, stream the rest
    Pinned(usize),
    /// the number of pinned layers comes from the free RAM (`auto_budget`); no streaming when the layers fit
    Auto,
}

/// The setting / environment text as a mode; `None` = not understood (treated as off).
pub(crate) fn parse_setting(s: &str) -> Option<Mode> {
    let t = s.trim().to_ascii_lowercase();
    match t.as_str() {
        "" | "0" | "off" | "no" | "false" => Some(Mode::Off),
        "auto" => Some(Mode::Auto),
        d if d.len() <= 4 && d.bytes().all(|b| b.is_ascii_digit()) => d.parse::<usize>().ok().map(|n| if n == 0 { Mode::Off } else { Mode::Pinned(n) }),
        _ => None,
    }
}

/// The text kept in the settings file: `"0"`, `"auto"` or a number; anything not understood becomes `"0"` (never an error).
pub(crate) fn clean_setting(s: &str) -> String {
    match parse_setting(s) {
        Some(Mode::Auto) => "auto".to_string(),
        Some(Mode::Pinned(n)) => n.to_string(),
        _ => "0".to_string(),
    }
}

static SETTING: Mutex<String> = Mutex::new(String::new());

/// The `stream_layers` setting of the engine that is starting (called by `native::start`); it is read when a model loads.
pub(crate) fn set_setting(s: &str) {
    *SETTING.lock().unwrap_or_else(|e| e.into_inner()) = s.to_string();
}

#[cfg_attr(test, allow(dead_code))]
fn env_setting() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| std::env::var("BURITI_STREAM_LAYERS").ok().filter(|v| !v.trim().is_empty())).as_deref()
}

/// The mode in force and where it came from: the environment variable wins over the setting (diagnostics, like every `BURITI_*` switch).
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn effective_mode() -> (Mode, &'static str) {
    if let Some(e) = env_setting() {
        return (parse_setting(e).unwrap_or(Mode::Off), "BURITI_STREAM_LAYERS");
    }
    let s = SETTING.lock().unwrap_or_else(|e| e.into_inner()).clone();
    (parse_setting(&s).unwrap_or(Mode::Off), "setting stream_layers")
}

#[cfg_attr(test, allow(dead_code))]
fn env_lookahead() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_STREAM_LOOKAHEAD").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(DEFAULT_LOOKAHEAD, |n| n.min(MAX_LOOKAHEAD)))
}

#[cfg_attr(test, allow(dead_code))]
fn free_ram() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    crate::memavail::available_bytes(&sys)
}

/// Memory the layers may use in `auto` mode, from the free RAM: what is left after a reserve for the KV cache, the activations, the embedding table and
/// output head (not managed here), the system and the other programs: at least 1.5 GiB, and a fifth of the free memory.
pub(crate) fn auto_budget(free: u64) -> u64 {
    // planted 21: no reserve
    let reserve = if plant() == 21 { 0 } else { (1536 * MB).max(free / 5) };
    free.saturating_sub(reserve)
}

// ------------------------------------------------------------------------------------------------ the planner (pure)

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// layer indexes, ascending; always a prefix `0..k`
    pub pinned: Vec<usize>,
    /// layer indexes, ascending
    pub streamed: Vec<usize>,
    /// streamed layers read ahead of the one in use
    pub lookahead: usize,
    pub pinned_bytes: u64,
    pub streamed_bytes: u64,
    /// the most memory the streamed window can hold: `(lookahead + 1)` of the largest streamed layers
    pub window_bytes: u64,
    /// false = even with nothing pinned the window is larger than the budget (the plan is still the least memory possible)
    pub fits: bool,
}

fn window_of(layer_bytes: &[u64], from: usize, lookahead: usize) -> u64 {
    let rest = &layer_bytes[from.min(layer_bytes.len())..];
    let max = rest.iter().copied().max().unwrap_or(0);
    max * (lookahead as u64 + 1).min(rest.len() as u64)
}

fn make_plan(layer_bytes: &[u64], k: usize, lookahead: usize, fits: bool) -> Plan {
    let k = k.min(layer_bytes.len());
    let streamed_count = layer_bytes.len() - k;
    let lookahead = if streamed_count == 0 { 0 } else { lookahead };
    Plan {
        pinned: (0..k).collect(),
        streamed: (k..layer_bytes.len()).collect(),
        lookahead,
        pinned_bytes: layer_bytes[..k].iter().sum(),
        streamed_bytes: layer_bytes[k..].iter().sum(),
        window_bytes: if streamed_count == 0 { 0 } else { window_of(layer_bytes, k, lookahead) },
        fits,
    }
}

/// The plan for a byte budget: the longest pinned prefix such that the pinned bytes plus the window of the streamed rest fit. All layers pinned when
/// everything fits.
pub(crate) fn plan_with(layer_bytes: &[u64], budget: u64, lookahead: usize) -> Plan {
    let n = layer_bytes.len();
    let lookahead = lookahead.min(MAX_LOOKAHEAD);
    let total: u64 = layer_bytes.iter().sum();
    if total <= budget {
        return make_plan(layer_bytes, n, lookahead, true);
    }
    let mut prefix = vec![0u64; n + 1];
    for i in 0..n {
        prefix[i + 1] = prefix[i] + layer_bytes[i];
    }
    for k in (0..n).rev() {
        // planted 4: the window of the streamed layers is forgotten
        let window = if plant() == 4 { 0 } else { window_of(layer_bytes, k, lookahead) };
        if prefix[k] + window <= budget {
            return make_plan(layer_bytes, k, lookahead, true);
        }
    }
    make_plan(layer_bytes, 0, lookahead, false)
}

/// The plan for "keep the first `pinned` layers" (setting `N`).
pub(crate) fn plan_fixed(layer_bytes: &[u64], pinned: usize, lookahead: usize) -> Plan {
    make_plan(layer_bytes, pinned, lookahead.min(MAX_LOOKAHEAD), true)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Off(&'static str),
    On { plan: Plan, budget: Option<u64> },
}

/// Streaming on or off for this model, and the plan. Pure: every input is a parameter.
pub(crate) fn decide(mode: Mode, layer_bytes: &[u64], free: u64, mapped: bool, has_moe: bool, lookahead: usize) -> Decision {
    if mode == Mode::Off {
        return Decision::Off("the setting is off");
    }
    if !mapped {
        return Decision::Off("the model is held in memory (a model folder), not mapped from a file");
    }
    if has_moe {
        return Decision::Off("mixture-of-experts layers have their own switches (BURITI_MOE_*)");
    }
    let total: u64 = layer_bytes.iter().sum();
    if layer_bytes.is_empty() || total == 0 {
        return Decision::Off("there are no layer weights to stream");
    }
    match mode {
        Mode::Off => Decision::Off("the setting is off"),
        Mode::Pinned(n) => {
            if n >= layer_bytes.len() {
                Decision::Off("every layer would be pinned: nothing to stream")
            } else {
                Decision::On { plan: plan_fixed(layer_bytes, n, lookahead), budget: None }
            }
        }
        Mode::Auto => {
            let b = auto_budget(free);
            if total <= b {
                Decision::Off("the layers fit in the free memory: nothing to stream")
            } else {
                Decision::On { plan: plan_with(layer_bytes, b, lookahead), budget: Some(b) }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the estimate (pure)

/// Seconds of one pass over the layers: the larger of the compute time and the time to read the streamed bytes (`disk_mb_s` in MB of 10^6 bytes
/// per second). `None` for a speed that is not a positive number. An ESTIMATE from two inputs, not a measurement.
pub(crate) fn pass_seconds(streamed_bytes: u64, disk_mb_s: f64, compute_s: f64) -> Option<f64> {
    if !(disk_mb_s.is_finite() && disk_mb_s > 0.0) || !compute_s.is_finite() || compute_s < 0.0 {
        return None;
    }
    Some(compute_s.max(streamed_bytes as f64 / (disk_mb_s * 1e6)))
}

/// Seconds per token when one pass serves `tokens_per_pass` tokens (1 for chat decoding; a whole batch for the batch job, P13).
#[allow(dead_code)]
pub(crate) fn seconds_per_token(streamed_bytes: u64, disk_mb_s: f64, compute_per_token_s: f64, tokens_per_pass: usize) -> Option<f64> {
    let n = tokens_per_pass.max(1) as f64;
    pass_seconds(streamed_bytes, disk_mb_s, compute_per_token_s * n).map(|p| p / n)
}

// ------------------------------------------------------------------------------------------------ the OS layer

/// What the scheduler asks of the operating system. `layer` is the index of the layer the ranges belong to (the real one ignores it).
pub(crate) trait Os: Send + Sync {
    /// Starts reading the ranges `(offset, length)`; false = the OS refused the hint.
    fn prefetch(&self, layer: usize, ranges: &[(usize, usize)]) -> bool;
    /// Gives the pages of the ranges back (they can be read again from the file).
    fn release(&self, layer: usize, ranges: &[(usize, usize)]);
}

struct RealOs<'a> {
    mm: &'a [u8],
}

impl Os for RealOs<'_> {
    fn prefetch(&self, _layer: usize, ranges: &[(usize, usize)]) -> bool {
        super::moe_stream::os_prefetch(self.mm, ranges)
    }
    fn release(&self, _layer: usize, ranges: &[(usize, usize)]) {
        for &(off, n) in ranges {
            crate::native::repack::release_pages_os(self.mm, off, n, false);
        }
    }
}

// ------------------------------------------------------------------------------------------------ the scheduler

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counters {
    pub begins: u64,
    pub prefetch_calls: u64,
    pub prefetch_bytes: u64,
    pub release_calls: u64,
    pub release_bytes: u64,
    pub failed: u64,
    /// most streamed layers resident at the same time
    pub peak_resident: usize,
}

pub(crate) struct Sched {
    lookahead: usize,
    /// streamed layer indexes, ascending
    streamed: Vec<usize>,
    is_streamed: Vec<bool>,
    /// per layer: the byte ranges of its weights that are read from the file
    ranges: Vec<Vec<(usize, usize)>>,
    /// streamed layers that were prefetched and not released
    resident: BTreeSet<usize>,
    pub counters: Counters,
}

fn sum_len(r: &[(usize, usize)]) -> u64 {
    r.iter().map(|x| x.1 as u64).sum()
}

impl Sched {
    pub(crate) fn new(plan: &Plan, ranges: Vec<Vec<(usize, usize)>>) -> Sched {
        let mut is_streamed = vec![false; ranges.len()];
        for &i in &plan.streamed {
            if i < is_streamed.len() {
                is_streamed[i] = true;
            }
        }
        Sched { lookahead: plan.lookahead, streamed: plan.streamed.iter().copied().filter(|&i| i < ranges.len()).collect(), is_streamed, ranges, resident: BTreeSet::new(), counters: Counters::default() }
    }

    /// Called when layer `li` is about to be computed. The window is `li` (if streamed) and the next `lookahead` streamed layers, wrapping to the
    /// first streamed layers of the next pass. Layers that left the window are released first (so the resident count never exceeds the window), then
    /// the layers that entered it are prefetched, the one in use first.
    pub(crate) fn begin_layer(&mut self, li: usize, os: &dyn Os) {
        self.counters.begins += 1;
        let n = self.streamed.len();
        if n == 0 || li >= self.is_streamed.len() {
            return;
        }
        let mut from = self.streamed.partition_point(|&x| x < li) % n;
        // planted 2: the window starts one streamed layer late
        if plant() == 2 {
            from = (from + 1) % n;
        }
        let take = (self.lookahead + 1).min(n);
        let win: Vec<usize> = (0..take).map(|j| self.streamed[(from + j) % n]).collect();
        // planted 1: the previous layer is released even when it is pinned
        if plant() == 1 && li > 0 && !self.is_streamed[li - 1] {
            os.release(li - 1, &self.ranges[li - 1]);
        }
        let stale: Vec<usize> = self.resident.iter().copied().filter(|r| !win.contains(r)).collect();
        for r in stale {
            // planted 20: nothing is ever released
            if plant() == 20 {
                break;
            }
            os.release(r, &self.ranges[r]);
            self.resident.remove(&r);
            self.counters.release_calls += 1;
            self.counters.release_bytes += sum_len(&self.ranges[r]);
        }
        for &w in &win {
            if self.resident.contains(&w) {
                continue;
            }
            if !os.prefetch(w, &self.ranges[w]) {
                self.counters.failed += 1;
            }
            self.resident.insert(w);
            self.counters.prefetch_calls += 1;
            self.counters.prefetch_bytes += sum_len(&self.ranges[w]);
        }
        // planted 3: the layer that is about to be computed is released
        if plant() == 3 && self.is_streamed[li] {
            os.release(li, &self.ranges[li]);
            self.resident.remove(&li);
        }
        self.counters.peak_resident = self.counters.peak_resident.max(self.resident.len());
    }

    #[cfg(test)]
    pub(crate) fn resident(&self) -> Vec<usize> {
        self.resident.iter().copied().collect()
    }
}

// ------------------------------------------------------------------------------------------------ the state of one loaded model

#[allow(dead_code)]
/// Lives in the `Gguf` (created by `prepare` at load, dropped with the file it describes).
pub(crate) struct State {
    pub plan: Plan,
    pub budget: Option<u64>,
    pub source: &'static str,
    sched: Mutex<Sched>,
    /// tests: a fake OS; `None` = the real one over the mapping
    os: Option<Arc<dyn Os>>,
    pub warm_calls: AtomicU64,
}

impl State {
    pub(crate) fn new(plan: Plan, budget: Option<u64>, source: &'static str, ranges: Vec<Vec<(usize, usize)>>, os: Option<Arc<dyn Os>>) -> State {
        let sched = Mutex::new(Sched::new(&plan, ranges));
        State { plan, budget, source, sched, os, warm_calls: AtomicU64::new(0) }
    }

    pub(crate) fn begin(&self, li: usize, mm: &[u8]) {
        let before;
        let after;
        {
            let mut s = self.sched.lock().unwrap_or_else(|e| e.into_inner());
            before = s.counters;
            match &self.os {
                Some(o) => s.begin_layer(li, &**o),
                None => s.begin_layer(li, &RealOs { mm }),
            }
            after = s.counters;
        }
        G_PREFETCH.fetch_add(after.prefetch_calls - before.prefetch_calls, Relaxed);
        G_RELEASE.fetch_add(after.release_calls - before.release_calls, Relaxed);
        G_FAILED.fetch_add(after.failed - before.failed, Relaxed);
    }

    /// One hint for the pinned layers that are read from the file (not repacked), at load: `(layer, ranges)`.
    fn warm(&self, pinned: Vec<(usize, Vec<(usize, usize)>)>, mm: &[u8]) {
        for (layer, ranges) in pinned {
            if ranges.is_empty() {
                continue;
            }
            self.warm_calls.fetch_add(1, Relaxed);
            let ok = match &self.os {
                Some(o) => o.prefetch(layer, &ranges),
                None => RealOs { mm }.prefetch(layer, &ranges),
            };
            if !ok {
                G_FAILED.fetch_add(1, Relaxed);
            }
        }
    }

    pub(crate) fn counters(&self) -> Counters {
        self.sched.lock().unwrap_or_else(|e| e.into_inner()).counters
    }
}

static G_PREFETCH: AtomicU64 = AtomicU64::new(0);
static G_RELEASE: AtomicU64 = AtomicU64::new(0);
static G_FAILED: AtomicU64 = AtomicU64::new(0);

// ------------------------------------------------------------------------------------------------ what the log and the route say

pub(crate) const NOT_LIST: &str = "It only hints the OS to read ahead and to give pages back: it does not lock memory, does not apply to the embedding table and the output head, does not speed up a model that fits in memory, and has not been measured on a model larger than the RAM.";

fn mb(b: u64) -> f64 {
    b as f64 / 1e6
}

pub(crate) fn describe(plan: &Plan, budget: Option<u64>, source: &str, n_layers: usize) -> String {
    let b = budget.map_or("the number of layers the setting asks for".to_string(), |b| format!("a budget of {:.0} MB from the free memory", mb(b)));
    format!(
        "[native] layer streaming: ON ({source}): {} of {n_layers} layers pinned ({:.0} MB), {} streamed from the file ({:.0} MB), read ahead {}, {b}{}. The streamed layers are NOT repacked: they run on the plain kernels. {NOT_LIST}",
        plan.pinned.len(),
        mb(plan.pinned_bytes),
        plan.streamed.len(),
        mb(plan.streamed_bytes),
        plan.lookahead,
        if plan.fits { "" } else { " (the budget is smaller than the window of streamed layers: this is the least memory possible)" }
    )
}

static LIVE: Mutex<Option<Value>> = Mutex::new(None);

fn set_live(v: Value) {
    *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
}

/// The answer of `GET /api/jobs/batch/stream`: which mode runs and how many layers are pinned and streamed, plus the counters of the hints. The
/// `floor` values are ARITHMETIC (streamed bytes divided by a reference disk speed: the least time one pass needs), not a measurement.
pub(crate) fn live_json() -> Value {
    let mut v = LIVE.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_else(|| json!({ "mode": "off", "active": false, "reason": "the setting is off", "not": NOT_LIST }));
    v["prefetch_calls"] = json!(G_PREFETCH.load(Relaxed));
    v["release_calls"] = json!(G_RELEASE.load(Relaxed));
    v["hints_refused"] = json!(G_FAILED.load(Relaxed));
    v
}

fn mode_name(m: Mode) -> &'static str {
    match m {
        Mode::Off => "off",
        Mode::Pinned(_) => "pinned",
        Mode::Auto => "auto",
    }
}

fn live_on(plan: &Plan, budget: Option<u64>, source: &str, mode: Mode, n_layers: usize) -> Value {
    let floor = |mb_s: f64| pass_seconds(plan.streamed_bytes, mb_s, 0.0).map(|s| (s * 100.0).round() / 100.0);
    json!({
        "mode": mode_name(mode), "active": true, "source": source, "layers": n_layers,
        "pinned": plan.pinned.len(), "streamed": plan.streamed.len(),
        "pinned_mb": (mb(plan.pinned_bytes)).round(), "streamed_mb": (mb(plan.streamed_bytes)).round(), "window_mb": (mb(plan.window_bytes)).round(),
        "streamed_bytes": plan.streamed_bytes, "lookahead": plan.lookahead, "budget_mb": budget.map(|b| mb(b).round()), "budget_fits": plan.fits,
        "repack_streamed": false,
        "floor_seconds_per_pass": { "hdd_100_mb_s": floor(100.0), "sata_500_mb_s": floor(500.0), "nvme_3000_mb_s": floor(3000.0) },
        "floor_note": "arithmetic: streamed bytes divided by the disk speed; the time of one pass is at least this, whatever the processor does",
        "not": NOT_LIST,
    })
}

fn live_off(mode: Mode, source: &str, why: &str) -> Value {
    json!({ "mode": mode_name(mode), "active": false, "source": source, "reason": why, "not": NOT_LIST })
}

// ------------------------------------------------------------------------------------------------ the model side

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestCfg {
    pub mode: Mode,
    pub free: u64,
    pub lookahead: usize,
    pub os: Option<Arc<dyn Os>>,
}

#[cfg(test)]
thread_local! {
    /// tests only: the configuration `prepare` uses on this thread instead of the setting and the environment (none = streaming off)
    pub(crate) static TEST_CFG: std::cell::RefCell<Option<TestCfg>> = const { std::cell::RefCell::new(None) };
}

struct Cfg {
    mode: Mode,
    source: &'static str,
    free: u64,
    lookahead: usize,
    os: Option<Arc<dyn Os>>,
}

#[cfg(test)]
fn current_cfg() -> Cfg {
    TEST_CFG.with(|t| match &*t.borrow() {
        Some(c) => Cfg { mode: c.mode, source: "test", free: c.free, lookahead: c.lookahead, os: c.os.clone() },
        None => Cfg { mode: Mode::Off, source: "test", free: 0, lookahead: DEFAULT_LOOKAHEAD, os: None },
    })
}

#[cfg(not(test))]
fn current_cfg() -> Cfg {
    let (mode, source) = effective_mode();
    Cfg { mode, source, free: if mode == Mode::Auto { free_ram() } else { 0 }, lookahead: env_lookahead(), os: None }
}

/// The weights of a layer that are read from the file: `(offset, length)` of each tensor; `only_plain` leaves out the repacked ones.
fn layer_ranges(l: &Layer, only_plain: bool) -> Vec<(usize, usize)> {
    let mut ts: Vec<&Tensor> = vec![&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down];
    if let Some(m) = &l.muse {
        ts.push(&m.gate);
    }
    ts.into_iter().filter(|t| t.rows > 0 && (!only_plain || t.rep.is_none())).map(|t| (t.off, t.rows * t.row_bytes)).filter(|r| r.1 > 0).collect()
}

/// Called by the loader of the generic dense model (`model.rs`) BEFORE the weights are repacked: decides and, when streaming is on, installs the state in
/// the `Gguf`. Returns, per layer, whether the layer is streamed (the loader then leaves it unrepacked); `None` = streaming is off.
pub(super) fn prepare(layers: &[Layer], g: &Gguf, _repack: bool) -> Option<Vec<bool>> {
    let cfg = current_cfg();
    let lb: Vec<u64> = layers.iter().map(|l| layer_ranges(l, false).iter().map(|r| r.1 as u64).sum()).collect();
    let has_moe = layers.iter().any(|l| l.moe.is_some());
    match decide(cfg.mode, &lb, cfg.free, g.mmap.is_map(), has_moe, cfg.lookahead) {
        Decision::Off(why) => {
            if cfg.mode != Mode::Off {
                eprintln!("[native] layer streaming: OFF ({}): {why}.", cfg.source);
            }
            set_live(live_off(cfg.mode, cfg.source, why));
            None
        }
        Decision::On { plan, budget } => {
            eprintln!("{}", describe(&plan, budget, cfg.source, layers.len()));
            set_live(live_on(&plan, budget, cfg.source, cfg.mode, layers.len()));
            let mut flags: Vec<bool> = (0..layers.len()).map(|i| plan.streamed.binary_search(&i).is_ok()).collect();
            let ranges: Vec<Vec<(usize, usize)>> = layers.iter().map(|l| layer_ranges(l, false)).collect();
            if g.lstream.set(State::new(plan, budget, cfg.source, ranges, cfg.os)).is_err() {
                return None;
            }
            // planted 22: the loader repacks the streamed layers and leaves the pinned ones plain
            if plant() == 22 {
                flags.iter_mut().for_each(|f| *f = !*f);
            }
            Some(flags)
        }
    }
}

/// After the repack of the pinned layers: one read-ahead hint for the pinned weights that stay in the file (not repacked).
pub(super) fn warm_pinned(layers: &[Layer], g: &Gguf) {
    let Some(st) = g.lstream.get() else { return };
    let pinned: Vec<(usize, Vec<(usize, usize)>)> = st.plan.pinned.iter().filter(|&&i| i < layers.len()).map(|&i| (i, layer_ranges(&layers[i], true))).collect();
    st.warm(pinned, &g.mmap[..]);
}

impl Model {
    /// The hook of the layer loops (`forward`, `forward_batch_core`, `forward_multi`): one atomic-free `OnceLock` read when streaming is off.
    #[inline]
    pub(super) fn ls_begin(&self, li: usize) {
        if let Some(st) = self.gguf.lstream.get() {
            st.begin(li, &self.gguf.mmap[..]);
        }
    }

    /// The streaming state of this model (tests and the status route).
    #[allow(dead_code)]
    pub(crate) fn stream_state(&self) -> Option<&State> {
        self.gguf.lstream.get()
    }
}

#[cfg(test)]
#[path = "layer_stream_tests.rs"]
mod tests;
