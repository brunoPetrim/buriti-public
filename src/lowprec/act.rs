//! The low-precision panel beyond the weights (round a74, the follow-up of DS-7): what rounding the ACTIVATIONS to FP8 changes in
//! the answer of the model, measured by running the model on one short sentence. `POST /api/lowprec/activations`.
//!
//! **What is rounded, and where.** The engine multiplies weights in two places only (`Model::matvec` and `matmat_mm`), and both
//! start with the hook of `imatrix/collect.rs`, which may hand back a changed copy of the input vectors (it was made for the
//! importance matrix; its planted bug 4 is the proof that the engine really multiplies the copy). Here a ROUNDER is installed on
//! that hook: the input of EVERY matrix product of the model (the layers and the output matrix) is rounded to FP8 before the engine
//! goes on. No kernel is touched and no new hook exists; with nothing installed the engine pays its one relaxed load, as before.
//!
//! **The rounding.** A vector is cut into groups of [`GROUP`] values; each group gets one scale that puts its largest absolute
//! value on the largest finite number of the layout (448 for E4M3, 57344 for E5M2), every value goes through `fp8::round_trip`
//! (nearest value, ties to even, saturating) and comes back as the nearest f32. A group of zeros stays as it is; a group with a
//! value that is not finite is left untouched and counted. The group of 128 with one scale is OUR choice: it is the idea of a scale
//! per small tile that the DeepSeek-V3 report describes for activations (written from memory, not checked against the paper), and
//! it is of the same kind as the per-block scale of the engine's own 8-bit integer activations.
//!
//! **What is measured.** The logits after the LAST token of [`PROMPT`], three times in the same process and on the same loaded
//! model: plain, with E4M3 and with E5M2 (and plain once more: the same run twice must give the same bits, and the difference is
//! reported so that a non-zero noise floor would be seen). For each layout: the largest and the mean absolute difference of the
//! logits, the mean absolute difference of the log-probabilities of the ten most likely tokens of the plain run, and whether the
//! first choice changed.
//!
//! **What this is NOT.** It is an emulation on a processor that has no FP8 arithmetic: it is much SLOWER than the plain run and
//! says nothing about speed. The weights stay as the file stores them (the weights-only number of the panel is a different
//! measurement and the two are not added). After the rounding the engine does what it always does with an input: for a quantized
//! file it turns it into 8-bit integers per block, so the number is "FP8 rounding in front of the engine as it runs", not an FP8
//! engine; the diagnostic variable `BURITI_FLOAT_ACT=1` of the child (passed on when the program itself was started with
//! `BURITI_LOWPREC_FLOAT=1`) takes that integer step away. Attention scores, normalisation and the cache of the conversation are
//! not rounded. One sentence of a few tokens is one sample, not a quality test. Only the models whose forward pass is the plain
//! layer loop are measured (`Model::imatrix_support`; the others, DeepSeek-V2 among them, have their own forward code and are
//! refused with the reason `arch` instead of a number that covers part of the model).
//!
//! **Where it runs.** In a CHILD PROCESS (`buriti --lowprec-act-child`), tied to the program with `child_guard`, with a time
//! limit, killed when the request goes away: the hook is one per process and must never be on in the process that answers the chat,
//! and a defect of the model code must not take the program down. The child loads the file without repacking (`BURITI_NO_REPACK=1`:
//! less memory, and the plain and the rounded run use the same kernels anyway).
//!
//! Planted bugs (test builds only, read once per process): `BURITI_PLANT_A74_FP8ACT=n`.
//!  1 one scale for the whole vector instead of one per group; 2 the scale puts the largest value on 1 instead of on the largest
//!  finite number; 3 E5M2 is rounded with the E4M3 code; 4 a group of zeros is divided by zero; 5 the mean difference is the
//!  largest one; 6 a changed first choice is never seen; 7 a run in which no product was rounded is reported as "no change";
//!  8 the rounder is left installed after the measurement; 9 the rounded run is compared with itself.
//!
//! Nothing here ever ran (round a74: written and checked by reading).

use std::{
    io::{BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::fp8::{self, Layout, LAYOUTS};
use super::measure::unavailable;
use crate::imatrix::collect;
use crate::lora_child::{emit, read_bounded_line, read_job, watch_control, LineRead, MAX_LINE};
use crate::native::model::Model;

/// The hidden argument that makes the executable the child of this measurement.
pub const CHILD_ARG: &str = "--lowprec-act-child";
/// Values that share one scale.
pub const GROUP: usize = 128;
/// The sentence the model reads (the one of `dump_logits`).
pub const PROMPT: &str = "The capital of France is";
/// The child is killed after this long (loading the file from a slow disk included).
pub const LIMIT: Duration = Duration::from_secs(600);

/// True when the planted defect `n` is on (read once per process). Outside the tests it is always false.
#[cfg(test)]
#[inline]
pub(crate) fn act_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A74_FP8ACT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn act_plant(_n: u32) -> bool {
    false
}

// ---------------------------------------------------------------------------------------------------------------------
// The rounding of one vector
// ---------------------------------------------------------------------------------------------------------------------

/// Rounds `x` in place to the layout `l`, one scale per `group` values (see the top of this file). Returns the number of groups
/// left untouched because they held a value that is not finite.
pub fn round_vector(l: Layout, x: &mut [f32], group: usize) -> u64 {
    // planted (1): one scale for the whole vector
    let group = if act_plant(1) { x.len().max(1) } else { group.max(1) };
    let top = l.max_finite() as f64;
    // planted (3): E5M2 written with the E4M3 code
    let code = if act_plant(3) { Layout::E4M3 } else { l };
    let mut skipped = 0u64;
    for g in x.chunks_mut(group) {
        if !g.iter().all(|v| v.is_finite()) {
            skipped += 1;
            continue;
        }
        let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
        // planted (4): the group of zeros is not skipped
        if amax == 0.0 && !act_plant(4) {
            continue;
        }
        // planted (2): the largest value becomes 1
        let s = if act_plant(2) { 1.0 / amax as f64 } else { top / amax as f64 };
        for v in g.iter_mut() {
            *v = fp8::round_trip(code, *v, s) as f32;
        }
    }
    skipped
}

// ---------------------------------------------------------------------------------------------------------------------
// The comparison of two runs
// ---------------------------------------------------------------------------------------------------------------------

/// How far the logits of a run are from the logits of the plain run.
#[derive(Clone, Debug, PartialEq)]
pub struct Diff {
    /// the largest absolute difference of a logit
    pub max_abs: f64,
    /// the mean absolute difference over the vocabulary
    pub mean_abs: f64,
    /// the mean absolute difference of the log-probability of the ten most likely tokens of the plain run
    pub top10: f64,
    /// the most likely token of the plain run and of the other run
    pub top1_plain: usize,
    pub top1: usize,
}

/// The index of the largest value (the first one on a tie).
pub fn argmax(l: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, v) in l.iter().enumerate() {
        if *v > l[best] {
            best = i;
        }
    }
    best
}

fn logsumexp(l: &[f32]) -> f64 {
    let max = l.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v as f64));
    max + l.iter().map(|v| (*v as f64 - max).exp()).sum::<f64>().ln()
}

/// `None` when the two runs cannot be compared: no logits, different lengths, or a value that is not finite.
pub fn compare(plain: &[f32], other: &[f32]) -> Option<Diff> {
    if plain.is_empty() || plain.len() != other.len() || !plain.iter().chain(other.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let (mut max, mut sum) = (0f64, 0f64);
    for (a, b) in plain.iter().zip(other) {
        let d = (*a as f64 - *b as f64).abs();
        if d > max {
            max = d;
        }
        sum += d;
    }
    // planted (5): the mean is the largest difference
    let mean = if act_plant(5) { max } else { sum / plain.len() as f64 };
    let (lp, lo) = (logsumexp(plain), logsumexp(other));
    let mut idx: Vec<usize> = (0..plain.len()).collect();
    idx.sort_by(|&a, &b| plain[b].total_cmp(&plain[a]).then(a.cmp(&b)));
    idx.truncate(10);
    let top10 = idx.iter().map(|&i| ((plain[i] as f64 - lp) - (other[i] as f64 - lo)).abs()).sum::<f64>() / idx.len() as f64;
    let top1_plain = argmax(plain);
    // planted (6): the first choice of the other run is never looked at
    let top1 = if act_plant(6) { top1_plain } else { argmax(other) };
    Some(Diff { max_abs: max, mean_abs: mean, top10, top1_plain, top1 })
}

// ---------------------------------------------------------------------------------------------------------------------
// The measurement on a loaded model
// ---------------------------------------------------------------------------------------------------------------------

/// One layout of the report.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub layout: Layout,
    pub diff: Diff,
    /// matrix products that were given a rounded input, and the input vectors rounded
    pub products: u64,
    pub vectors: u64,
    /// groups left untouched because they held a value that is not finite
    pub skipped_groups: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    /// tokens of the sentence (the beginning-of-text mark included when the model has one)
    pub tokens: usize,
    pub vocab: usize,
    pub group: usize,
    /// the largest difference between two plain runs (0 when the engine repeats itself, as it must)
    pub repeat_max: f64,
    /// E4M3 then E5M2
    pub rows: Vec<Row>,
    /// after the rounding the engine made its usual 8-bit integer activations (false: the child ran with `BURITI_FLOAT_ACT`)
    pub int8: bool,
    pub ms: u64,
}

/// The logits after the last token of `ids`, from an empty cache.
pub fn last_logits(m: &Model, ids: &[u32]) -> Vec<f32> {
    let mut s = m.new_session((ids.len() + 16).max(64));
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
        i = end;
    }
    s.logits.clone()
}

/// The measurement on the model `m`. The error is the reason the page shows: `arch`, `busy`, `cancelled`, `nothing` or `failed`.
pub fn measure(m: &Model, ids: &[u32], cancel: &AtomicBool) -> Result<Report, &'static str> {
    let (mm, _) = m.imatrix_source();
    measure_bound(m, mm, ids, cancel)
}

/// `measure` with the rounder bound to the mapped file `mm` (the tests bind it to ANOTHER file to see a run in which nothing was
/// rounded refused).
pub fn measure_bound(m: &Model, mm: &[u8], ids: &[u32], cancel: &AtomicBool) -> Result<Report, &'static str> {
    if ids.is_empty() {
        return Err("failed");
    }
    if m.imatrix_support().is_err() {
        return Err("arch");
    }
    let t0 = Instant::now();
    let plain = last_logits(m, ids);
    let again = last_logits(m, ids);
    let repeat = compare(&plain, &again).ok_or("failed")?;
    let mut rows = Vec::new();
    for l in LAYOUTS {
        if cancel.load(Ordering::SeqCst) {
            return Err("cancelled");
        }
        let skipped = Arc::new(AtomicU64::new(0));
        let sk = skipped.clone();
        let guard = collect::install_rounder(
            mm,
            Box::new(move |x: &mut [f32]| {
                sk.fetch_add(round_vector(l, x, GROUP), Ordering::Relaxed);
            }),
        )
        .map_err(|_| "busy")?;
        let got = last_logits(m, ids);
        let (products, vectors) = guard.counts();
        if act_plant(8) {
            std::mem::forget(guard); // planted: the rounder stays installed
        } else {
            drop(guard);
        }
        // a run in which the hook matched nothing would report "no change" for a model that was never rounded
        if products == 0 && !act_plant(7) {
            return Err("nothing");
        }
        // planted (9): the rounded run is compared with itself
        let base: &[f32] = if act_plant(9) { &got } else { &plain };
        let diff = compare(base, &got).ok_or("failed")?;
        rows.push(Row { layout: l, diff, products, vectors, skipped_groups: skipped.load(Ordering::Relaxed) });
    }
    Ok(Report {
        tokens: ids.len(),
        vocab: plain.len(),
        group: GROUP,
        repeat_max: repeat.max_abs,
        rows,
        int8: std::env::var_os("BURITI_FLOAT_ACT").is_none(),
        ms: t0.elapsed().as_millis() as u64,
    })
}

/// The answer of the route for a finished measurement. The field names are the contract with `web/lowprec.js`.
pub fn to_json(model: &str, r: &Report) -> Value {
    let rows: Vec<Value> = r
        .rows
        .iter()
        .map(|w| {
            json!({
                "layout": w.layout.name(), "max_abs": w.diff.max_abs, "mean_abs": w.diff.mean_abs, "top10": w.diff.top10,
                "top1_same": w.diff.top1 == w.diff.top1_plain, "products": w.products, "vectors": w.vectors, "skipped_groups": w.skipped_groups,
            })
        })
        .collect();
    json!({
        "available": true, "model": model, "prompt": PROMPT, "tokens": r.tokens, "vocab": r.vocab, "group": r.group,
        "repeat_max": r.repeat_max, "int8": r.int8, "ms": r.ms, "rows": rows,
    })
}

/// Is `v` an answer of `to_json` that the page can show (the parent checks what the child sent before it passes it on)?
pub fn well_formed(v: &Value) -> bool {
    let num = |x: &Value| x.as_f64().is_some_and(|f| f.is_finite() && f >= 0.0);
    let rows_ok = v["rows"].as_array().is_some_and(|rows| {
        rows.len() == LAYOUTS.len()
            && rows.iter().zip(LAYOUTS).all(|(r, l)| {
                r["layout"].as_str() == Some(l.name()) && num(&r["max_abs"]) && num(&r["mean_abs"]) && num(&r["top10"]) && r["top1_same"].is_boolean() && r["products"].as_u64().is_some_and(|p| p > 0)
            })
    });
    v["available"] == Value::Bool(true) && rows_ok && num(&v["repeat_max"]) && v["tokens"].as_u64().is_some_and(|t| t > 0) && v["int8"].is_boolean()
}

/// Loads the file and measures it (blocking; the work of the child, and of the ignored test with a real file).
pub fn run_file(path: &Path, cancel: &AtomicBool) -> Value {
    let m = match Model::load(path) {
        Ok(m) => m,
        Err(e) => return unavailable(if crate::fallback::unsupported_reason(&e).is_some() { "arch" } else { "failed" }),
    };
    let ids = m.tok.raw_prompt(PROMPT);
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match measure(&m, &ids, cancel) {
        Ok(r) => to_json(&name, &r),
        Err(reason) => unavailable(reason),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The child process
// ---------------------------------------------------------------------------------------------------------------------

/// The one line the child prints at its end.
pub fn encode_end(report: &Value) -> String {
    json!({ "v": 1, "t": "end", "report": report }).to_string()
}

/// The report of an `end` line; `None` for any other line.
pub fn decode_end(line: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(line.trim()).ok()?;
    if v.get("v").and_then(Value::as_u64) != Some(1) || v.get("t").and_then(Value::as_str) != Some("end") {
        return None;
    }
    v.get("report").filter(|r| r.is_object()).cloned()
}

/// The body of the child (`buriti --lowprec-act-child`): returns the exit code. The job comes on the standard input
/// (`{"model_path": ..., "threads": n}`, read with `lora_child::read_job`); the line `cancel`, or the end of the input, stops it.
pub fn child_main() -> i32 {
    crate::pdf::no_fault_box();
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(_) => {
            emit(&encode_end(&unavailable("failed")));
            return 3;
        }
    };
    let Some(path) = job.get("model_path").and_then(Value::as_str).map(PathBuf::from) else {
        emit(&encode_end(&unavailable("failed")));
        return 3;
    };
    let cancel = Arc::new(AtomicBool::new(false));
    watch_control(cancel.clone());
    // this process does nothing else: the global pool is the pool of the work
    let threads = job.get("threads").and_then(Value::as_u64).unwrap_or(0) as usize;
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(threads).build_global();
    }
    emit(&encode_end(&run_file(&path, &cancel)));
    0
}

/// How the child is started (the tests start something else).
pub struct ChildCmd {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub limit: Duration,
}

impl ChildCmd {
    /// This executable with the hidden argument. No repacking in the child (see the top of this file); float activations only
    /// when the program itself was started with `BURITI_LOWPREC_FLOAT=1` (a diagnostic, never set by the page).
    pub fn production() -> ChildCmd {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("buriti"));
        let mut env = vec![("BURITI_NO_REPACK".to_string(), "1".to_string())];
        if std::env::var_os("BURITI_LOWPREC_FLOAT").is_some_and(|v| v == "1") {
            env.push(("BURITI_FLOAT_ACT".to_string(), "1".to_string()));
        }
        ChildCmd { exe, args: vec![CHILD_ARG.to_string()], env, limit: LIMIT }
    }
}

/// Kills and waits for the child on ANY way out (no zombie, no orphan).
struct Reaper(Option<std::process::Child>);

impl Drop for Reaper {
    fn drop(&mut self) {
        if let Some(c) = self.0.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// Runs the measurement of `model` in a child process and returns the answer of the route: the report of the child when it is
/// well formed, else `{"available": false, "reason": ...}` with `cancelled`, `timeout` or `failed` (the child could not be started,
/// crashed, or sent something else). Blocking. A cancel or the time limit kills the child at once: it has nothing to save.
pub fn run_in_child(cmd: &ChildCmd, model: &Path, threads: usize, cancel: &AtomicBool) -> Value {
    let body = json!({ "model_path": model.to_string_lossy(), "threads": threads }).to_string();
    let mut input = format!("{}\n", body.len()).into_bytes();
    input.extend_from_slice(body.as_bytes());

    let mut c = Command::new(&cmd.exe);
    c.args(&cmd.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    crate::hardening::scrub_secrets_std(&mut c);
    for (k, v) in &cmd.env {
        c.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    crate::child_guard::before_spawn_std(&mut c);
    let Ok(mut child) = c.spawn() else { return unavailable("failed") };
    crate::child_guard::after_spawn_std(&child);
    let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
    let _reaper = Reaper(Some(child));
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else { return unavailable("failed") };
    crate::devpanel::log("[lowprec] child process started");
    // the job is written from its own thread (a child that never reads must not block the watch below); the pipe is kept open until
    // the end, because the child takes the end of its input for a cancel
    let (in_tx, in_rx) = mpsc::channel();
    let _ = std::thread::Builder::new().name("lowprec-child-writer".into()).spawn(move || {
        let mut stdin = stdin;
        let _ = stdin.write_all(&input);
        let _ = stdin.flush();
        let _ = in_tx.send(stdin);
    });
    // `Some(report)` = the end line, `None` = the child closed its output
    let (tx, rx) = mpsc::channel::<Option<Value>>();
    let _ = std::thread::Builder::new().name("lowprec-child-reader".into()).spawn(move || {
        let mut r = BufReader::new(stdout);
        let mut buf = Vec::new();
        loop {
            match read_bounded_line(&mut r, &mut buf, MAX_LINE) {
                Ok(LineRead::Line) => {
                    if let Some(rep) = decode_end(&String::from_utf8_lossy(&buf)) {
                        let _ = tx.send(Some(rep));
                        return;
                    }
                }
                Ok(LineRead::Oversize) => {}
                Ok(LineRead::Eof) | Err(_) => {
                    let _ = tx.send(None);
                    return;
                }
            }
        }
    });
    let t0 = Instant::now();
    let mut held_stdin: Option<std::process::ChildStdin> = None;
    let out = loop {
        if held_stdin.is_none() {
            held_stdin = in_rx.try_recv().ok();
        }
        if cancel.load(Ordering::SeqCst) {
            break unavailable("cancelled");
        }
        if t0.elapsed() > cmd.limit {
            break unavailable("timeout");
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Some(rep)) => {
                // the child may say why it measured nothing; anything else must be a whole report
                let refused = rep["available"] == Value::Bool(false) && rep["reason"].as_str().is_some_and(|r| matches!(r, "arch" | "busy" | "cancelled" | "nothing" | "failed"));
                break if refused || well_formed(&rep) { rep } else { unavailable("failed") };
            }
            Ok(None) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                crate::devpanel::log("[lowprec] the child process ended without an end line");
                break unavailable("failed");
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
    };
    drop(held_stdin);
    out // the reaper kills (when it still runs) and waits
}
