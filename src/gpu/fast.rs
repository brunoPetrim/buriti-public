//! Fast GPU kernels chosen at run time (round a68).
//!
//! The plain kernels (`matvec`, `gemm`) are correct on every adapter and were tuned on ONE old card. This module holds alternatives that may
//! be faster on another GPU, proves each one on small data when a model is opened (same tolerance as the tests, `pack::TOL`), times the correct
//! ones on the model's own matrices for a few milliseconds, and keeps the fastest. The plain kernel stays unless something is at least
//! `MIN_GAIN` faster. Any error on the way means "keep the plain kernel": the choice can cost speed, never a wrong answer.
//!
//! - prefill (`gemm`): `nz` (plain text, no clear of the shared memory), `pk` (four quants packed in one shared u32), `split` (quants as
//!   vec4<f32>), `f16` (quants as vec4<f16>, exact; accumulators f32; needs SHADER_F16) and `<name>_wide` (128 rows per workgroup of 512 threads).
//!   `coop` uses the 8 x 8 matrix instructions (Metal, M1 family and later).
//!   `f16x` also rounds the ACTIVATIONS to f16: outside our tolerance, so it exists only in the bench, to show what that would buy.
//! - generation (matrix by vector): `nz`, `u8` (`unpack4xU8`), `sg` and `sg_u8` (the final sums with `subgroupAdd` and one barrier), `f16`
//!   for F16 weights, and for short rows `lanes`, `lanes_nz`, `lanes_u8`.
//! - fused dispatch: Q/K/V in one dispatch and gate/up in one, so the barrier between them disappears.
//!
//! Switches (environment only): `BURITI_NO_GPU_FAST=1` turns all of it off, `BURITI_NO_GPU_F16`, `_SUBGROUP`, `_U8`, `_SUBMIT_SPLIT` (the `split` tile), `_WIDE`, `_COOP` and `_FUSED`
//! one kind each; `BURITI_GPU_FORCE_GEMM=<variant>` and `BURITI_GPU_FORCE_MV=<variant>` skip the timing (a wrong variant is still refused).
//! `buriti --gpu-fast [--json] [--adapter <sel>]` measures every variant in a child process.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::Duration;

#[cfg(feature = "gpu")]
mod gpu_side;
#[cfg(feature = "gpu")]
pub use gpu_side::{find, tune_gemm, tune_matvec, FusedSet};
#[cfg(test)]
mod tests;

pub const GPU_FAST_ARG: &str = "--gpu-fast";
pub const GPU_FAST_CHILD_ARG: &str = "--gpu-fast-child";

/// A variant replaces the plain kernel only when it is at least this much faster (the timing is short, so it is noisy).
pub const MIN_GAIN: f64 = 0.03;

/// Planted defects for the tests (`BURITI_PLANT_A68_GPUFAST=<n>`): 1 any gain is enough, 2 a variant that did not run counts as the fastest,
/// 3 the second matrix of a fused dispatch starts at group 0, 4 the switches are ignored, 5 a wide tile ignores the limits of the adapter,
/// 6 the fast tile keeps the clear of the shared memory, 7 a variant that did not run is printed as a speed of 0,
/// 8 the offset of the signed quants is not removed, 9 the matrix kernel reads the first eight columns of the activations twice.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A68_GPUFAST").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------ what was tried and chosen

/// One candidate of one decision.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Cand {
    pub name: String,
    /// Milliseconds of one pass over the sample; `None` when it was not timed (`note` says why).
    pub ms: Option<f64>,
    pub note: String,
}

impl Cand {
    pub fn new(name: &str) -> Cand {
        Cand { name: name.into(), ms: None, note: String::new() }
    }
    pub fn refused(name: &str, why: String) -> Cand {
        Cand { name: name.into(), ms: None, note: why }
    }
}

/// One decision ("matvec Q4_K, long rows"): candidate 0 is the kernel used without this module.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Entry {
    pub what: String,
    pub cands: Vec<Cand>,
    pub choice: String,
}

/// Which candidate wins: the fastest one that ran, if it beats candidate 0 by `MIN_GAIN`; otherwise 0. Without a time for candidate 0 there is
/// nothing to compare with, so it stays.
pub(crate) fn pick(cands: &[Cand]) -> usize {
    let time = |c: &Cand| match c.ms {
        None if plant(2) => Some(0.0),
        t => t.filter(|v| v.is_finite() && *v > 0.0),
    };
    let Some(base) = cands.first().and_then(time) else { return 0 };
    let limit = if plant(1) { base } else { base * (1.0 - MIN_GAIN) };
    let mut best = (0, limit);
    for (i, c) in cands.iter().enumerate().skip(1) {
        if let Some(t) = time(c) {
            if t < best.1 {
                best = (i, t);
            }
        }
    }
    best.0
}

/// `<name>=1` in the environment. Never settable from the web page.
pub(crate) fn switched_off(name: &str) -> bool {
    !plant(4) && std::env::var(name).map(|v| v == "1").unwrap_or(false)
}

#[derive(Default)]
struct State {
    adapter: String,
    features: String,
    note: String,
    entries: Vec<Entry>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut Option<State>) -> R) -> R {
    f(&mut STATE.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(crate) fn begin_report(adapter: String, features: String) {
    with_state(|s| *s = Some(State { adapter, features, ..Default::default() }));
}

pub(crate) fn note_report(note: &str) {
    with_state(|s| {
        if let Some(s) = s {
            s.note = note.into();
        }
    });
}

pub(crate) fn add_entry(e: &Entry) {
    with_state(|s| {
        if let Some(s) = s {
            s.entries.push(e.clone());
        }
    });
}

fn cand_text(c: &Cand) -> String {
    match c.ms {
        Some(ms) => format!("{} {ms:.3} ms", c.name),
        None if c.note.is_empty() => format!("{} not timed", c.name),
        None => format!("{} ({})", c.name, c.note),
    }
}

/// What this process chose when it opened its last GPU model: adapter, features, then one line per decision with every candidate, its time
/// and the choice. Empty when no GPU model was opened. ASCII, several lines.
pub fn report() -> String {
    with_state(|s| {
        let Some(s) = s else { return String::new() };
        let mut out = format!("GPU kernels on {} ({})", s.adapter, s.features);
        if !s.note.is_empty() {
            out.push_str(&format!(": {}", s.note));
        }
        for e in &s.entries {
            out.push_str(&format!("\n{}: chose {}; {}", e.what, e.choice, e.cands.iter().map(cand_text).collect::<Vec<_>>().join(", ")));
        }
        ascii(&out)
    })
}

/// The single log line: only the choices.
pub(crate) fn log_line() -> Option<String> {
    with_state(|s| {
        let s = s.as_ref()?;
        let list = s.entries.iter().map(|e| format!("{} = {}", e.what, e.choice)).collect::<Vec<_>>().join("; ");
        let tail = if s.note.is_empty() { list } else { s.note.clone() };
        Some(ascii(&format!("[native] GPU kernels: {} ({}): {}", s.adapter, s.features, if tail.is_empty() { "plain".into() } else { tail })))
    })
}

/// Adapter and driver names come from outside: keep the report printable everywhere.
fn ascii(s: &str) -> String {
    s.chars().map(|c| if c == '\n' || (' '..='~').contains(&c) { c } else { '?' }).collect()
}

// ------------------------------------------------------------------ the bench (child process)

/// One measurement of the bench.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FastPoint {
    /// `prefill`, `matvec` or `fused`
    pub kind: String,
    pub format: String,
    pub rows: u64,
    pub cols: u64,
    pub variant: String,
    /// 0.0 when the variant did not run (`note` says why)
    pub value: f64,
    /// `GFLOPS` (prefill) or `GB/s` (matvec, fused)
    pub unit: String,
    /// Largest error against the exact reference, relative to sum |w x| (0.0 when it was not checked)
    pub err: f64,
    /// It ran and its error is inside the tolerance of the engine
    pub ok: bool,
    pub note: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FastBench {
    pub adapter: String,
    pub backend: String,
    pub features: String,
    pub points: Vec<FastPoint>,
    /// One line per format and kind: the fastest variant inside the tolerance against the plain kernel
    pub choices: Vec<String>,
    pub error: Option<String>,
}

impl FastBench {
    /// Ready-made report lines (ASCII).
    pub fn lines(&self) -> Vec<String> {
        let mut out = vec![format!("adapter: {} ({}; {})", self.adapter, self.backend, self.features)];
        for p in &self.points {
            let head = format!("{:<8} {:<5} {}x{} {:<12}", p.kind, p.format, p.rows, p.cols, p.variant);
            let ran = p.value > 0.0 || plant(7);
            let mut l = if ran { format!("{head} {:>9.2} {}  error {:.1e}", p.value, p.unit, p.err) } else { format!("{head} not run") };
            if !p.note.is_empty() {
                l.push_str(&format!(" ({})", p.note));
            }
            out.push(l);
        }
        out.extend(self.choices.iter().map(|c| format!("fastest: {c}")));
        if let Some(e) = &self.error {
            out.push(format!("error: {e}"));
        }
        out.iter().map(|l| ascii(l)).collect()
    }
}

/// The `choices` of a bench: per kind, format and shape, the best variant inside the tolerance against the first point of the group.
pub(crate) fn best_of(points: &[FastPoint]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < points.len() {
        let a = &points[i];
        let n = points[i..].iter().take_while(|p| (&p.kind, &p.format, p.rows, p.cols) == (&a.kind, &a.format, a.rows, a.cols)).count();
        let group = &points[i..i + n];
        i += n;
        if !(group[0].value > 0.0) {
            continue;
        }
        let mut best = &group[0];
        for p in group {
            if p.ok && p.value > best.value {
                best = p;
            }
        }
        out.push(format!("{} {} {}x{}: {} {:.2} {} ({:.2}x of {})", a.kind, a.format, a.rows, a.cols, best.variant, best.value, best.unit, best.value / group[0].value, group[0].variant));
    }
    out
}

#[cfg(not(feature = "gpu"))]
fn bench_here(_selector: &str) -> FastBench {
    FastBench { error: Some("this build was compiled without the `gpu` feature".into()), ..Default::default() }
}
#[cfg(feature = "gpu")]
use gpu_side::bench_here;

/// `--gpu-fast-child <selector>`: measures one adapter in this throw-away process and prints a `FastBench` as JSON.
pub fn child_main() -> i32 {
    let selector = std::env::args().nth(2).unwrap_or_else(|| "best".into());
    let r = std::panic::catch_unwind(|| bench_here(&selector)).unwrap_or_else(|_| FastBench { error: Some("the GPU library panicked".into()), ..Default::default() });
    println!("{}", serde_json::to_string(&r).unwrap_or_else(|_| "{}".into()));
    0
}

/// `buriti --gpu-fast [--json] [--adapter <sel>]`: the parent; exit code always 0.
pub fn cli_main() -> i32 {
    let json = std::env::args_os().any(|a| a == "--json");
    let selector = super::bench::arg_value("--adapter").unwrap_or_else(|| "best".into());
    let r = super::bench::run_self(&[GPU_FAST_CHILD_ARG.into(), selector], Duration::from_secs(240))
        .and_then(|b| serde_json::from_slice::<FastBench>(&b).map_err(|e| format!("unreadable output of the child process: {e}")))
        .unwrap_or_else(|e| FastBench { error: Some(e), ..Default::default() });
    if json {
        println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
    } else {
        for l in r.lines() {
            println!("{l}");
        }
    }
    0
}

/// The bench in a child process with a time limit (the measurement stops itself after about 90 s; give it 120 s or more). A driver that crashes
/// or hangs costs only the child.
pub async fn bench_isolated(selector: &str, limit: Duration) -> Result<FastBench, String> {
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the executable: {e}"))?;
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args([GPU_FAST_CHILD_ARG, selector]).stdin(std::process::Stdio::null()).kill_on_drop(true);
    crate::hardening::scrub_secrets_tokio(&mut cmd);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    match tokio::time::timeout(limit, cmd.output()).await {
        Err(_) => Err("the GPU kernel measurement timed out".into()),
        Ok(Err(e)) => Err(format!("could not start the GPU kernel measurement: {e}")),
        Ok(Ok(out)) => serde_json::from_slice::<FastBench>(&out.stdout).map_err(|_| format!("the GPU kernel measurement ended abnormally (exit code {:?}): the driver may have crashed", out.status.code())),
    }
}
