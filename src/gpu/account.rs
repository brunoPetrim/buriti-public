//! GPU accounting (ROADMAP item 125, step 1): what runs on the GPU, what stays on the CPU, and what the transfers cost.
//!
//! OFF unless `BURITI_GPU_ACCOUNT` is set (read once per process). When off, every hook is a `OnceLock` read and a branch: no
//! allocation, no `Instant::now()`, no lock. Levels:
//! - `1`: host-level events. Each coarse piece of work of a token or a prefill batch (inputs, building the steps, the GPU pass, the
//!   readback, scaling the logits, sampling) is timed on the host with the bytes uploaded and downloaded, the submissions, the
//!   fences waited on and the time blocked on the device inside it. The decode fast path puts the whole token in ONE submission, so
//!   these events have no per-layer detail.
//! - `2`: level 1 plus ONE profiled decode token and ONE profiled prefill batch (the second call of each after `reset`): every step is
//!   run alone in its own pass and its GPU time comes from timestamp queries, attributed to the decoder layer and the op kind. These
//!   extra passes are kept apart (`profiled` rows) and never enter the submission, fence or transfer totals.
//!
//! `BURITI_GPU_ACCOUNT_OUT=<path>` makes `finish` also write the JSON read by `tools/gpu-account-report.js`.
//! Planted defects (tests only): `BURITI_PLANT_A34_GPU1=<n>`.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A34_GPU1").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    Decode = 0,
    Prefill = 1,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Decode => "decode",
            Phase::Prefill => "prefill",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Place {
    Gpu,
    Cpu,
}

impl Place {
    pub fn name(self) -> &'static str {
        match self {
            Place::Gpu => "gpu",
            Place::Cpu => "cpu",
        }
    }
}

/// The op kinds of the report, from the step-group names the decode and prefill builders use for their diagnostic profile.
pub fn canon_op(name: &str) -> &'static str {
    match name {
        "gather" => "embedding lookup",
        "norm" | "rmsnorm" => "norm",
        "qkv" | "gemm q/k/v" => "qkv matmul",
        "rope+kv" | "bias+rope+kv" => "rope + kv write",
        "attention" => "attention",
        "wo" | "gemm o" => "o-proj",
        "add+norm" | "add+rmsnorm" | "add" => "residual + norm",
        "gate+up" | "gemm gate/up" | "down" | "gemm down" | "moe ffn" => "mlp matmuls",
        "act" | "swiglu" => "activation",
        "final norm" => "final norm",
        "lm_head" => "lm_head",
        _ => "other",
    }
}

/// One accounted piece of work, or the sum of several with the same key.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub phase: Phase,
    /// decoder layer, `None` for work outside the layers (and for every host-level event)
    pub layer: Option<u32>,
    pub op: &'static str,
    pub place: Place,
    /// a diagnostic pass (each step alone with timestamps): only `gpu_ns` and `wall_ns` mean something
    pub profiled: bool,
    pub count: u64,
    pub wall_ns: u64,
    pub gpu_ns: u64,
    pub up_bytes: u64,
    pub down_bytes: u64,
    pub submits: u64,
    pub fences: u64,
    /// host time blocked on the device inside this work
    pub wait_ns: u64,
    /// host time inside `upload_bytes` (the queue write)
    pub upload_ns: u64,
}

impl Row {
    pub fn new(phase: Phase, layer: Option<u32>, op: &'static str, place: Place) -> Row {
        Row { phase, layer, op, place, profiled: false, count: 1, wall_ns: 0, gpu_ns: 0, up_bytes: 0, down_bytes: 0, submits: 0, fences: 0, wait_ns: 0, upload_ns: 0 }
    }

    fn same_key(&self, o: &Row) -> bool {
        self.phase == o.phase && self.layer == o.layer && self.op == o.op && (self.place == o.place || plant(5)) && self.profiled == o.profiled
    }

    fn merge(&mut self, o: &Row) {
        self.count += o.count;
        self.wall_ns += o.wall_ns;
        self.gpu_ns += o.gpu_ns;
        if !plant(1) {
            self.up_bytes += o.up_bytes;
        }
        self.down_bytes += o.down_bytes;
        self.submits += o.submits;
        self.fences += o.fences;
        self.wait_ns += o.wait_ns;
        self.upload_ns += o.upload_ns;
    }

    fn to_json(&self) -> Value {
        let (up, down) = if plant(4) { (self.down_bytes, self.up_bytes) } else { (self.up_bytes, self.down_bytes) };
        json!({
            "layer": self.layer, "op": self.op, "place": self.place.name(), "profiled": self.profiled, "count": self.count,
            "wall_ns": self.wall_ns, "gpu_ns": self.gpu_ns, "up_bytes": up, "down_bytes": down,
            "submits": self.submits, "fences": self.fences, "wait_ns": self.wait_ns, "upload_ns": self.upload_ns,
        })
    }
}

/// Totals of one phase over the NON-profiled rows (plus the profiled GPU time kept apart).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Totals {
    pub tokens: u64,
    pub profiled_tokens: u64,
    pub wall_ns: u64,
    pub gpu_place_wall_ns: u64,
    pub cpu_place_wall_ns: u64,
    pub up_bytes: u64,
    pub down_bytes: u64,
    pub submits: u64,
    pub fences: u64,
    pub wait_ns: u64,
    pub upload_ns: u64,
    pub profiled_gpu_ns: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Account {
    pub rows: Vec<Row>,
    pub tokens: [u64; 2],
    pub profiled_tokens: [u64; 2],
    pub no_timestamps: bool,
}

impl Account {
    pub const fn new() -> Account {
        Account { rows: Vec::new(), tokens: [0; 2], profiled_tokens: [0; 2], no_timestamps: false }
    }

    pub fn add(&mut self, row: Row) {
        match self.rows.iter_mut().find(|r| r.same_key(&row)) {
            Some(r) => r.merge(&row),
            None => self.rows.push(row),
        }
    }

    /// The rows of `phase` with the layer dropped (summed over layers), in first-seen order.
    pub fn aggregate(&self, phase: Phase, profiled: bool) -> Vec<Row> {
        let mut out: Vec<Row> = Vec::new();
        for r in self.rows.iter().filter(|r| r.phase == phase && r.profiled == profiled) {
            let mut k = r.clone();
            k.layer = None;
            match out.iter_mut().find(|o| o.same_key(&k)) {
                Some(o) => o.merge(&k),
                None => out.push(k),
            }
        }
        out
    }

    pub fn totals(&self, phase: Phase) -> Totals {
        let mut t = Totals { tokens: self.tokens[phase as usize], profiled_tokens: self.profiled_tokens[phase as usize], ..Totals::default() };
        for r in self.rows.iter().filter(|r| r.phase == phase) {
            if r.profiled {
                t.profiled_gpu_ns += r.gpu_ns;
                if plant(8) {
                    t.submits += r.submits;
                }
                continue;
            }
            t.wall_ns += r.wall_ns;
            match r.place {
                Place::Gpu => t.gpu_place_wall_ns += r.wall_ns,
                Place::Cpu => t.cpu_place_wall_ns += r.wall_ns,
            }
            t.up_bytes += r.up_bytes;
            t.down_bytes += r.down_bytes;
            t.submits += r.submits;
            t.fences += if plant(2) { r.submits } else { r.fences };
            t.wait_ns += r.wait_ns;
            t.upload_ns += r.upload_ns;
        }
        t
    }

    /// The text table printed at the end of a run.
    pub fn table(&self, meta: &Value) -> String {
        let mut s = String::new();
        s.push_str("GPU accounting (BURITI_GPU_ACCOUNT)\n");
        if let Some(o) = meta.as_object() {
            for (k, v) in o {
                let shown = v.as_str().map(|x| x.to_string()).unwrap_or_else(|| v.to_string());
                s.push_str(&format!("  {k}: {shown}\n"));
            }
        }
        if self.no_timestamps {
            s.push_str("  note: this adapter has no timestamp queries; profiled GPU times are host wall times of each step run alone\n");
        }
        for phase in [Phase::Decode, Phase::Prefill] {
            let t = self.totals(phase);
            if t.tokens == 0 && !self.rows.iter().any(|r| r.phase == phase) {
                continue;
            }
            let n = t.tokens.max(1) as f64;
            s.push_str(&format!("\n== {}: {} tokens, {:.2} ms accounted ({:.3} ms per token) ==\n", phase.name(), t.tokens, t.wall_ns as f64 / 1e6, t.wall_ns as f64 / 1e6 / n));
            s.push_str(&format!("{:<34} {:<4} {:>6} {:>10} {:>10} {:>10} {:>10} {:>6} {:>6} {:>9}\n", "op (host level)", "at", "calls", "wall ms", "ms/token", "up KB", "down KB", "subm", "fence", "wait ms"));
            for r in self.aggregate(phase, false) {
                if r.place == Place::Cpu && plant(3) {
                    continue;
                }
                s.push_str(&format!(
                    "{:<34} {:<4} {:>6} {:>10.3} {:>10.4} {:>10.1} {:>10.1} {:>6} {:>6} {:>9.3}\n",
                    r.op,
                    r.place.name(),
                    r.count,
                    r.wall_ns as f64 / 1e6,
                    r.wall_ns as f64 / 1e6 / n,
                    r.up_bytes as f64 / 1024.0,
                    r.down_bytes as f64 / 1024.0,
                    r.submits,
                    r.fences,
                    r.wait_ns as f64 / 1e6
                ));
            }
            s.push_str(&format!(
                "{:<34} {:<4} {:>6} {:>10.3} {:>10.4} {:>10.1} {:>10.1} {:>6} {:>6} {:>9.3}\n",
                "TOTAL",
                "",
                "",
                t.wall_ns as f64 / 1e6,
                t.wall_ns as f64 / 1e6 / n,
                t.up_bytes as f64 / 1024.0,
                t.down_bytes as f64 / 1024.0,
                t.submits,
                t.fences,
                t.wait_ns as f64 / 1e6
            ));
            let prof = self.aggregate(phase, true);
            if !prof.is_empty() {
                let pn = t.profiled_tokens.max(1) as f64;
                s.push_str(&format!("-- GPU time per op kind, one profiled pass over {} tokens, every step alone ({} layers x kinds summed) --\n", t.profiled_tokens, self.layer_count(phase)));
                s.push_str(&format!("{:<34} {:>8} {:>10} {:>12} {:>8}\n", "op (profiled)", "steps", "gpu ms", "gpu ms/token", "share"));
                let total: f64 = prof.iter().map(|r| r.gpu_ns as f64).sum::<f64>().max(1.0);
                for r in &prof {
                    s.push_str(&format!("{:<34} {:>8} {:>10.3} {:>12.4} {:>7.1}%\n", r.op, r.count, r.gpu_ns as f64 / 1e6, r.gpu_ns as f64 / 1e6 / pn, r.gpu_ns as f64 / total * 100.0));
                }
            }
        }
        s
    }

    fn layer_count(&self, phase: Phase) -> usize {
        let mut seen: Vec<u32> = Vec::new();
        for r in self.rows.iter().filter(|r| r.phase == phase && r.profiled) {
            if let Some(l) = r.layer {
                if !seen.contains(&l) {
                    seen.push(l);
                }
            }
        }
        seen.len()
    }

    /// The JSON read by `tools/gpu-account-report.js` (version 1).
    pub fn to_json(&self, meta: &Value) -> Value {
        let phase = |p: Phase| {
            json!({
                "tokens": self.tokens[p as usize],
                "profiled_tokens": self.profiled_tokens[p as usize],
                "rows": self.rows.iter().filter(|r| r.phase == p).map(|r| r.to_json()).collect::<Vec<_>>(),
            })
        };
        json!({ "version": 1, "meta": meta, "no_timestamps": self.no_timestamps, "phases": { "decode": phase(Phase::Decode), "prefill": phase(Phase::Prefill) } })
    }
}

// ------------------------------------------------------------------------------------------------ the global switch and counters

/// `BURITI_GPU_ACCOUNT`: unset, empty or `0` = off, `2` = level 2, anything else = level 1.
pub fn parse_level(v: Option<&str>) -> u8 {
    match v.map(|s| s.trim()) {
        None | Some("") | Some("0") => 0,
        Some("2") => {
            if plant(7) {
                1
            } else {
                2
            }
        }
        Some(_) => 1,
    }
}

static LEVEL: OnceLock<u8> = OnceLock::new();

pub fn level() -> u8 {
    *LEVEL.get_or_init(|| parse_level(std::env::var("BURITI_GPU_ACCOUNT").ok().as_deref()))
}

#[inline]
pub fn enabled() -> bool {
    level() > 0
}

static UP_B: AtomicU64 = AtomicU64::new(0);
static DOWN_B: AtomicU64 = AtomicU64::new(0);
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static FENCES: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static UPLOAD_NS: AtomicU64 = AtomicU64::new(0);
static CALLS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static GLOBAL: Mutex<Account> = Mutex::new(Account::new());
static NO_TS: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Counters {
    pub up: u64,
    pub down: u64,
    pub submits: u64,
    pub fences: u64,
    pub wait_ns: u64,
    pub upload_ns: u64,
}

fn counters() -> Counters {
    Counters { up: UP_B.load(Relaxed), down: DOWN_B.load(Relaxed), submits: SUBMITS.load(Relaxed), fences: FENCES.load(Relaxed), wait_ns: WAIT_NS.load(Relaxed), upload_ns: UPLOAD_NS.load(Relaxed) }
}

/// What happened between two snapshots of the counters.
pub fn delta(a: &Counters, b: &Counters) -> Counters {
    Counters {
        up: b.up.saturating_sub(a.up),
        down: b.down.saturating_sub(a.down),
        submits: b.submits.saturating_sub(a.submits),
        fences: b.fences.saturating_sub(a.fences),
        wait_ns: if plant(6) { 0 } else { b.wait_ns.saturating_sub(a.wait_ns) },
        upload_ns: b.upload_ns.saturating_sub(a.upload_ns),
    }
}

/// A row for work that took `wall_ns` on the host while the counters moved by `d`.
pub fn row_from(phase: Phase, layer: Option<u32>, op: &'static str, place: Place, wall_ns: u64, d: &Counters) -> Row {
    let mut r = Row::new(phase, layer, op, place);
    r.wall_ns = wall_ns;
    r.up_bytes = d.up;
    r.down_bytes = d.down;
    r.submits = d.submits;
    r.fences = d.fences;
    r.wait_ns = d.wait_ns;
    r.upload_ns = d.upload_ns;
    r
}

/// `Some(now)` when accounting is on, `None` (no clock read) when off.
#[inline]
pub fn start() -> Option<Instant> {
    if enabled() {
        Some(Instant::now())
    } else {
        None
    }
}

/// A queue write of `bytes` that began at `t` (from `start()`).
#[inline]
pub fn note_upload(bytes: u64, t: Option<Instant>) {
    if let Some(t) = t {
        UP_B.fetch_add(bytes, Relaxed);
        UPLOAD_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

#[inline]
pub fn note_download(bytes: u64) {
    if enabled() {
        DOWN_B.fetch_add(bytes, Relaxed);
    }
}

#[inline]
pub fn note_submit() {
    if enabled() {
        SUBMITS.fetch_add(1, Relaxed);
    }
}

/// One fence waited on, from `t` (from `start()`) until now.
#[inline]
pub fn note_wait(t: Option<Instant>) {
    if let Some(t) = t {
        FENCES.fetch_add(1, Relaxed);
        WAIT_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A timed piece of host-level work: `begin` at the start, `end` when done. Not nestable (the counters are global, a nested scope would be
/// counted twice).
pub struct Scope(Option<(Instant, Counters)>);

impl Scope {
    #[inline]
    pub fn begin() -> Scope {
        if enabled() {
            Scope(Some((Instant::now(), counters())))
        } else {
            Scope(None)
        }
    }

    #[inline]
    pub fn end(self, phase: Phase, layer: Option<u32>, op: &'static str, place: Place) {
        if let Some((t0, c0)) = self.0 {
            let wall = t0.elapsed().as_nanos() as u64;
            let d = delta(&c0, &counters());
            record(row_from(phase, layer, op, place, wall, &d));
        }
    }
}

pub fn record(row: Row) {
    if !enabled() {
        return;
    }
    if let Ok(mut g) = GLOBAL.lock() {
        g.add(row);
    }
}

pub fn count_tokens(phase: Phase, n: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut g) = GLOBAL.lock() {
        g.tokens[phase as usize] += n;
    }
}

/// Times a CPU-side operation of the run (for example sampling). Zero overhead when off.
pub fn cpu_op<R>(phase: Phase, op: &'static str, f: impl FnOnce() -> R) -> R {
    let sc = Scope::begin();
    let r = f();
    sc.end(phase, None, op, Place::Cpu);
    r
}

/// Level 2 only: true ONCE per phase, on the second call after `reset` (the first call is a warm-up that builds the prepared steps).
pub fn wants_profile(phase: Phase) -> bool {
    level() >= 2 && CALLS[phase as usize].fetch_add(1, Relaxed) == 1
}

/// A profiled step: it ran alone in its own pass and took `wall_ns` on the host; `gpu_ns` from the timestamp queries (or the wall time
/// when the adapter has none).
pub fn record_profiled(phase: Phase, layer: Option<u32>, name: &str, gpu_ns: u64, wall_ns: u64, has_timestamps: bool) {
    if !enabled() {
        return;
    }
    if !has_timestamps {
        NO_TS.store(true, Relaxed);
    }
    let mut r = Row::new(phase, layer, canon_op(name), Place::Gpu);
    r.profiled = true;
    r.gpu_ns = gpu_ns;
    r.wall_ns = wall_ns;
    r.submits = 1;
    r.fences = 1;
    record(r);
}

pub fn count_profiled_tokens(phase: Phase, n: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut g) = GLOBAL.lock() {
        g.profiled_tokens[phase as usize] += n;
    }
}

/// Forgets everything recorded so far (the driver calls it after the warm-up).
pub fn reset() {
    if let Ok(mut g) = GLOBAL.lock() {
        *g = Account::new();
    }
    for c in [&UP_B, &DOWN_B, &SUBMITS, &FENCES, &WAIT_NS, &UPLOAD_NS] {
        c.store(0, Relaxed);
    }
    CALLS[0].store(0, Relaxed);
    CALLS[1].store(0, Relaxed);
    NO_TS.store(false, Relaxed);
}

pub fn snapshot() -> Account {
    let mut a = GLOBAL.lock().map(|g| g.clone()).unwrap_or_default();
    a.no_timestamps = NO_TS.load(Relaxed);
    a
}

/// Prints the table and, with `BURITI_GPU_ACCOUNT_OUT=<path>`, writes the JSON. Returns the account.
pub fn finish(meta: Value) -> Account {
    let a = snapshot();
    println!("{}", a.table(&meta));
    if let Ok(p) = std::env::var("BURITI_GPU_ACCOUNT_OUT") {
        if !p.is_empty() {
            match std::fs::write(&p, serde_json::to_string_pretty(&a.to_json(&meta)).unwrap_or_default()) {
                Ok(()) => println!("accounting JSON written to {p}"),
                Err(e) => println!("could not write the accounting JSON to {p}: {e}"),
            }
        }
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(phase: Phase, layer: Option<u32>, op: &'static str, place: Place, wall: u64, up: u64, down: u64, subm: u64, fen: u64, wait: u64) -> Row {
        let mut r = Row::new(phase, layer, op, place);
        r.wall_ns = wall;
        r.up_bytes = up;
        r.down_bytes = down;
        r.submits = subm;
        r.fences = fen;
        r.wait_ns = wait;
        r
    }

    /// 3 decode tokens: inputs (cpu, uploads), one GPU pass with a fence, scale and sampling on the CPU; plus a profiled pass.
    fn fake() -> Account {
        let mut a = Account::new();
        for _ in 0..3 {
            a.add(ev(Phase::Decode, None, "inputs", Place::Cpu, 100, 40, 0, 0, 0, 0));
            a.add(ev(Phase::Decode, None, "gpu pass + readback", Place::Gpu, 1000, 0, 600, 1, 2, 900));
            a.add(ev(Phase::Decode, None, "scale logits", Place::Cpu, 30, 0, 0, 0, 0, 0));
            a.add(ev(Phase::Decode, None, "sampling", Place::Cpu, 20, 0, 0, 0, 0, 0));
        }
        a.tokens[0] = 3;
        let mut p = Row::new(Phase::Decode, Some(0), "attention", Place::Gpu);
        p.profiled = true;
        p.gpu_ns = 500;
        p.wall_ns = 700;
        p.submits = 1;
        p.fences = 1;
        a.add(p.clone());
        p.layer = Some(1);
        a.add(p);
        a.profiled_tokens[0] = 1;
        a
    }

    #[test]
    fn rows_with_the_same_key_merge_and_totals_add_up() {
        let a = fake();
        assert_eq!(a.rows.iter().filter(|r| !r.profiled).count(), 4, "four host-level ops, merged over the three tokens");
        let t = a.totals(Phase::Decode);
        assert_eq!(t.tokens, 3);
        assert_eq!(t.wall_ns, 3 * (100 + 1000 + 30 + 20));
        assert_eq!(t.gpu_place_wall_ns, 3000);
        assert_eq!(t.cpu_place_wall_ns, 3 * 150);
        assert_eq!(t.gpu_place_wall_ns + t.cpu_place_wall_ns, t.wall_ns);
        assert_eq!((t.up_bytes, t.down_bytes), (120, 1800));
        assert_eq!((t.submits, t.fences, t.wait_ns), (3, 6, 2700));
    }

    #[test]
    fn profiled_rows_stay_out_of_the_submission_and_transfer_totals() {
        let a = fake();
        let t = a.totals(Phase::Decode);
        assert_eq!(t.profiled_gpu_ns, 1000);
        assert_eq!(t.submits, 3, "the two profiled passes are not counted as submissions");
        assert_eq!(t.wall_ns, 3 * 1150);
    }

    #[test]
    fn cpu_and_gpu_rows_of_the_same_op_stay_apart() {
        let mut a = Account::new();
        a.add(ev(Phase::Prefill, None, "x", Place::Cpu, 5, 0, 0, 0, 0, 0));
        a.add(ev(Phase::Prefill, None, "x", Place::Gpu, 7, 0, 0, 0, 0, 0));
        assert_eq!(a.rows.len(), 2);
        let t = a.totals(Phase::Prefill);
        assert_eq!((t.cpu_place_wall_ns, t.gpu_place_wall_ns), (5, 7));
    }

    #[test]
    fn aggregate_sums_over_layers() {
        let a = fake();
        let p = a.aggregate(Phase::Decode, true);
        assert_eq!(p.len(), 1);
        assert_eq!((p[0].count, p[0].gpu_ns, p[0].layer), (2, 1000, None));
    }

    #[test]
    fn the_table_prints_every_op_and_the_total() {
        let a = fake();
        let s = a.table(&json!({"model": "fake.gguf"}));
        for want in ["model: fake.gguf", "== decode: 3 tokens", "inputs", "gpu pass + readback", "scale logits", "sampling", "TOTAL", "attention", "(2 layers x kinds summed)"] {
            assert!(s.contains(want), "the table lacks {want:?}:\n{s}");
        }
        assert!(!s.contains("== prefill"), "an unused phase is not printed");
        let line = s.lines().find(|l| l.starts_with("gpu pass + readback")).unwrap();
        assert!(line.contains(" gpu "), "{line}");
        let line = s.lines().find(|l| l.starts_with("sampling")).unwrap();
        assert!(line.contains(" cpu "), "{line}");
    }

    #[test]
    fn the_json_keeps_up_and_down_apart_and_marks_profiled_rows() {
        let a = fake();
        let j = a.to_json(&json!({"weight_bytes": 1000}));
        assert_eq!(j["version"], 1);
        assert_eq!(j["meta"]["weight_bytes"], 1000);
        let rows = j["phases"]["decode"]["rows"].as_array().unwrap();
        let inputs = rows.iter().find(|r| r["op"] == "inputs").unwrap();
        assert_eq!((inputs["up_bytes"].as_u64(), inputs["down_bytes"].as_u64()), (Some(120), Some(0)));
        assert_eq!(inputs["place"], "cpu");
        let pass = rows.iter().find(|r| r["op"] == "gpu pass + readback").unwrap();
        assert_eq!((pass["up_bytes"].as_u64(), pass["down_bytes"].as_u64()), (Some(0), Some(1800)));
        assert_eq!(rows.iter().filter(|r| r["profiled"] == true).count(), 2);
        assert_eq!(j["phases"]["decode"]["tokens"], 3);
        assert_eq!(j["phases"]["prefill"]["rows"].as_array().unwrap().len(), 0);
        // it parses back as text
        let text = serde_json::to_string(&j).unwrap();
        assert!(serde_json::from_str::<Value>(&text).is_ok());
    }

    #[test]
    fn counter_deltas_keep_every_field() {
        let a = Counters { up: 10, down: 20, submits: 1, fences: 1, wait_ns: 100, upload_ns: 5 };
        let b = Counters { up: 50, down: 120, submits: 4, fences: 3, wait_ns: 900, upload_ns: 25 };
        assert_eq!(delta(&a, &b), Counters { up: 40, down: 100, submits: 3, fences: 2, wait_ns: 800, upload_ns: 20 });
        assert_eq!(delta(&b, &a), Counters::default(), "a counter that went backwards (after a reset) gives zero, never a wrap");
        let r = row_from(Phase::Prefill, None, "x", Place::Gpu, 77, &delta(&a, &b));
        assert_eq!((r.wall_ns, r.up_bytes, r.down_bytes, r.submits, r.fences, r.wait_ns, r.upload_ns), (77, 40, 100, 3, 2, 800, 20));
    }

    #[test]
    fn the_level_comes_from_the_variable() {
        assert_eq!(parse_level(None), 0);
        assert_eq!(parse_level(Some("")), 0);
        assert_eq!(parse_level(Some("0")), 0);
        assert_eq!(parse_level(Some("1")), 1);
        assert_eq!(parse_level(Some("2")), 2);
        assert_eq!(parse_level(Some("yes")), 1);
    }

    #[test]
    fn step_group_names_map_to_the_report_kinds() {
        let pairs = [
            ("gather", "embedding lookup"),
            ("norm", "norm"),
            ("rmsnorm", "norm"),
            ("qkv", "qkv matmul"),
            ("gemm q/k/v", "qkv matmul"),
            ("rope+kv", "rope + kv write"),
            ("attention", "attention"),
            ("wo", "o-proj"),
            ("gemm o", "o-proj"),
            ("gate+up", "mlp matmuls"),
            ("down", "mlp matmuls"),
            ("moe ffn", "mlp matmuls"),
            ("act", "activation"),
            ("swiglu", "activation"),
            ("final norm", "final norm"),
            ("lm_head", "lm_head"),
        ];
        for (a, b) in pairs {
            assert_eq!(canon_op(a), b, "{a}");
        }
        assert_eq!(canon_op("surprise"), "other");
    }

    #[test]
    fn with_accounting_off_nothing_is_read_or_recorded() {
        // the test process does not set BURITI_GPU_ACCOUNT
        if std::env::var("BURITI_GPU_ACCOUNT").is_ok() {
            return;
        }
        assert!(!enabled());
        assert!(start().is_none());
        let sc = Scope::begin();
        assert!(sc.0.is_none());
        let v = cpu_op(Phase::Decode, "x", || 7);
        assert_eq!(v, 7);
        note_upload(10, None);
        note_download(10);
        note_submit();
        count_tokens(Phase::Decode, 1);
        assert!(snapshot().rows.is_empty());
        assert_eq!(counters(), Counters::default());
        assert!(!wants_profile(Phase::Decode));
    }
}
