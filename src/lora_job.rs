//! The LoRA training job (A24-LORAP1): the state machine around the trainer of `native/lora_train.rs`, the store of adapters and
//! checkpoints, the datasets waiting between "preview" and "start", and the arithmetic of the estimate.
//!
//! One job at a time per server (`is_busy` is what Create image, Create video, the comparisons and the chat swap ask). The trainer runs
//! on a thread of its own with a cancel flag, a progress callback and a checkpoint every few steps; a PAUSE writes a checkpoint and ends
//! the thread (the memory goes back at once), a RESUME starts a new thread from that checkpoint, which is also what resuming after the
//! app was closed does. A STOP writes the checkpoint too (nothing is lost; the checkpoint can be resumed or deleted). The trainer itself
//! is behind the trait [`Trainer`], so the state machine is tested with a fake one that needs no model.
//!
//! Folders (under the data folder): `lora-work/<job id>/` holds `job.json`, `data.json` (the conversations, needed to resume: the
//! person's data stays on the person's computer) and `train.ckpt`; `adapters/<id>/` holds `adapter.gguf` and `meta.json` (the settings
//! and the hash of the base model, NOT the training data). A finished job deletes its work folder.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::Instant,
};

use serde_json::{json, Value};

pub use crate::native::lora_p0::lora_p1::lora_train::product::{Inspect, Kept, Params, RunEnd, RunSpec, Update};
use crate::{
    lora_data::{self, Example, Warning},
    native::lora_p0::lora_p1::lora_train::product as engine,
};

/// A planted bug of this module and of the routes (`BURITI_PLANT_A24_LORAP1=<n>`, test builds only).
pub fn plant(n: u32) -> bool {
    lora_data::plant(n)
}

// ---------------------------------------------------------------------------------------------------------------------
// The trainer behind a trait
// ---------------------------------------------------------------------------------------------------------------------

pub trait Trainer: Send + Sync {
    /// `Ok(arch)` or `Err(why_key)`.
    fn supports(&self, model: &Path) -> Result<String, &'static str>;
    fn inspect(&self, model: &Path, data: &[Example], p: &Params, sample: usize) -> Result<Inspect, String>;
    fn run(&self, spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String>;
    fn export_peft(&self, adapter: &Path, base: &Path) -> Result<Vec<u8>, String>;
    fn compare(&self, base: &Path, adapter: &Path, prompt: &str, cancel: &AtomicBool) -> Result<(String, String), String>;
    /// Writes a base and its adapters as one new file (`quantize::join`); `on(done, total)` counts bytes.
    fn join(&self, spec: &crate::quantize::join::Spec, cancel: &AtomicBool, on: &mut dyn FnMut(u64, u64)) -> Result<crate::quantize::join::Report, String> {
        crate::quantize::join::run(spec, cancel, on)
    }
}

/// The real trainer: dense qwen2, qwen3 and llama GGUF files, on the CPU.
pub struct RealTrainer;

/// Words generated per answer of the comparison.
pub const COMPARE_MAX_NEW: usize = 80;

impl Trainer for RealTrainer {
    fn supports(&self, model: &Path) -> Result<String, &'static str> {
        engine::supports(model)
    }
    fn inspect(&self, model: &Path, data: &[Example], p: &Params, sample: usize) -> Result<Inspect, String> {
        engine::inspect(model, data, p, sample)
    }
    fn run(&self, spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        engine::run(spec, cancel, on)
    }
    fn export_peft(&self, adapter: &Path, base: &Path) -> Result<Vec<u8>, String> {
        engine::export_peft_zip(adapter, base)
    }
    fn compare(&self, base: &Path, adapter: &Path, prompt: &str, cancel: &AtomicBool) -> Result<(String, String), String> {
        engine::compare(base, adapter, prompt, COMPARE_MAX_NEW, cancel)
    }
}

#[cfg(test)]
pub(crate) static OVERRIDES: Mutex<Vec<(u16, Arc<dyn Trainer>)>> = Mutex::new(Vec::new());

/// The trainer a server on `port` uses (tests give their own).
pub fn trainer_for(port: u16) -> Arc<dyn Trainer> {
    #[cfg(test)]
    if let Some((_, t)) = OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return t.clone();
    }
    let _ = port;
    default_trainer()
}

/// The real training runs in a CHILD process (A25-LORACHILD): a bug of the trainer ends the child, not the app. Test builds keep it in-process
/// (the test executable cannot be the child) unless a test gives its own trainer.
#[cfg(not(test))]
fn default_trainer() -> Arc<dyn Trainer> {
    Arc::new(crate::lora_child::ChildTrainer::production())
}

#[cfg(test)]
fn default_trainer() -> Arc<dyn Trainer> {
    Arc::new(RealTrainer)
}

// ---------------------------------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------------------------------

/// An error of the routes: the status, an `err_*` code, the arguments of its text and the English text.
#[derive(Clone, Debug, PartialEq)]
pub struct JobErr {
    pub status: u16,
    pub code: &'static str,
    pub args: Vec<String>,
    pub en: String,
}

pub fn jerr(status: u16, code: &'static str, args: Vec<String>, en: impl Into<String>) -> JobErr {
    JobErr { status, code, args, en: en.into() }
}

impl From<lora_data::DataError> for JobErr {
    fn from(e: lora_data::DataError) -> JobErr {
        jerr(400, e.code, e.args, e.en)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Ids and folders
// ---------------------------------------------------------------------------------------------------------------------

/// An id made by `HistoryStore::new_id` (16 lowercase hex): the only kind of id that becomes part of a path.
pub fn valid_id(s: &str) -> bool {
    s.len() == 16 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub fn new_id() -> String {
    crate::history::HistoryStore::new_id()
}

pub fn adapters_dir(home: &Path) -> PathBuf {
    home.join("adapters")
}

pub fn work_dir(home: &Path) -> PathBuf {
    home.join("lora-work")
}

/// Whole or not at all, and for this person only (`data.json` holds the conversations of the training).
fn write_json(path: &Path, v: &Value) -> Result<(), String> {
    let bytes = serde_json::to_vec(v).map_err(|e| e.to_string())?;
    crate::fsafe::write_atomic_with(path, &bytes, true).map_err(|e| format!("could not write {}: {e}", path.display()))
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

// ---------------------------------------------------------------------------------------------------------------------
// Settings: the three modes and the advanced box
// ---------------------------------------------------------------------------------------------------------------------

/// The advanced settings of the screen; every field is optional (the mode fills the rest).
#[derive(Clone, Debug, Default)]
pub struct Advanced {
    pub rank: Option<usize>,
    pub alpha: Option<f32>,
    pub lr: Option<f32>,
    pub epochs: Option<usize>,
    pub ctx: Option<usize>,
    pub seed: Option<u64>,
    /// stop after this many epochs without a lower validation loss (0 = never); [`engine::EARLY_STOP`] when not given
    pub early_stop: Option<usize>,
    /// the experimental GPU path of the trainer (the checkbox of the screen; default off): the training child gets `BURITI_LORA_GPU=1`
    pub gpu: bool,
}

/// The last request of the screen for the GPU path (set by `lora_train_api::params_of` on every start or estimate; read when the child is started).
pub static GPU_REQUESTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Advanced {
    pub fn from_json(v: &Value) -> Advanced {
        let u = |k: &str| v.get(k).and_then(Value::as_u64);
        let f = |k: &str| v.get(k).and_then(Value::as_f64);
        Advanced { rank: u("rank").map(|x| x as usize), alpha: f("alpha").map(|x| x as f32), lr: f("lr").map(|x| x as f32), epochs: u("epochs").map(|x| x as usize), ctx: u("ctx").map(|x| x as usize), seed: u("seed"), early_stop: u("early_stop").map(|x| x as usize), gpu: v.get("gpu").and_then(Value::as_bool).unwrap_or(false) }
    }
}

pub const MODES: [&str; 3] = ["fast", "balanced", "quality"];

/// The settings of a mode: fast = a small adapter, one pass, short context; balanced = the default; quality = a larger adapter, three
/// passes, a longer context (a longer run).
pub fn params_for(mode: &str, adv: &Advanced) -> Result<Params, JobErr> {
    let (rank, epochs, ctx) = match mode {
        "fast" => (4usize, 1usize, 256usize),
        "balanced" => (8, 2, 512),
        "quality" => (16, 3, 1024),
        other => return Err(jerr(400, "err_lora_mode", vec![other.to_string()], format!("Unknown mode: {other}. Use fast, balanced or quality."))),
    };
    let rank = adv.rank.unwrap_or(rank);
    let p = Params { rank, alpha: adv.alpha.unwrap_or(2.0 * rank as f32), lr: adv.lr.unwrap_or(2e-4), epochs: adv.epochs.unwrap_or(epochs), ctx: adv.ctx.unwrap_or(ctx), batch: 4, seed: adv.seed.unwrap_or(1), early_stop: adv.early_stop.unwrap_or(engine::EARLY_STOP) };
    let bad = |what: &str, range: &str| jerr(400, "err_lora_param", vec![what.to_string(), range.to_string()], format!("{what} must be {range}."));
    if !(1..=64).contains(&p.rank) {
        return Err(bad("rank", "from 1 to 64"));
    }
    if !(p.alpha.is_finite() && p.alpha > 0.0 && p.alpha <= 512.0) {
        return Err(bad("alpha", "above 0 and at most 512"));
    }
    if !(p.lr.is_finite() && p.lr >= 1e-6 && p.lr <= 1e-2) {
        return Err(bad("lr", "from 0.000001 to 0.01"));
    }
    if !(1..=20).contains(&p.epochs) {
        return Err(bad("epochs", "from 1 to 20"));
    }
    if !(64..=4096).contains(&p.ctx) {
        return Err(bad("ctx", "from 64 to 4096"));
    }
    if p.early_stop > engine::EARLY_STOP_MAX {
        return Err(bad("early_stop", "from 0 to 20"));
    }
    Ok(p)
}

pub fn params_json(p: &Params) -> Value {
    json!({ "rank": p.rank, "alpha": p.alpha, "lr": p.lr, "epochs": p.epochs, "ctx": p.ctx, "batch": p.batch, "seed": p.seed, "early_stop": p.early_stop })
}

pub(crate) fn params_from_json(v: &Value) -> Option<Params> {
    Some(Params {
        rank: v.get("rank")?.as_u64()? as usize,
        alpha: v.get("alpha")?.as_f64()? as f32,
        lr: v.get("lr")?.as_f64()? as f32,
        epochs: v.get("epochs")?.as_u64()? as usize,
        ctx: v.get("ctx")?.as_u64()? as usize,
        batch: v.get("batch")?.as_u64()? as usize,
        seed: v.get("seed")?.as_u64()?,
        early_stop: v.get("early_stop")?.as_u64()? as usize,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The estimate (arithmetic, never a measurement of the run it describes)
// ---------------------------------------------------------------------------------------------------------------------

/// Milliseconds per position and per million parameters of work, from the only real run (D339): 115 ms per position on the development
/// laptop (4 threads) for Qwen 2.5 0.5B (358 M layer parameters, 136 M head parameters) at a 21% counted fraction.
pub const MS_PER_MPARAM: f64 = 115.0 / (357.8 + 0.21 * 136.1);
/// Threads of the machine of that measurement.
pub const CALIB_THREADS: f64 = 4.0;
/// Recomputing each layer in the backward costs about a third more time.
pub const CKPT_FACTOR: f64 = 1.33;
/// Up to two hours is "ok", up to a day is "slow", beyond is "hopeless" (the screen words it).
pub const OK_SECS: f64 = 2.0 * 3600.0;
pub const SLOW_SECS: f64 = 24.0 * 3600.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Estimate {
    pub seconds: u64,
    pub mem_mb: u64,
    pub free_mb: u64,
    pub level: &'static str,
    pub text_key: &'static str,
    pub vars: Value,
    pub ctx_proposal: Option<usize>,
    pub ckpt_layers: bool,
    pub counted_pct: u32,
}

fn fmt_dur(secs: f64) -> String {
    let m = (secs / 60.0).round() as u64;
    if m < 90 {
        format!("{} min", m.max(1))
    } else if secs < 48.0 * 3600.0 {
        format!("{:.1} h", secs / 3600.0)
    } else {
        format!("{:.1} days", secs / 86400.0)
    }
}

/// The seconds of a run: `positions` tokens per epoch through the layers, the head on the counted fraction of them, `epochs` times,
/// plus a forward-only pass over the validation tokens at the end of each epoch (about a third of a step).
pub fn run_seconds(ins: &Inspect, p: &Params, valid_share: f64, ckpt_layers: bool) -> f64 {
    let f = if ins.tokens > 0 { ins.counted as f64 / ins.tokens as f64 } else { 0.0 };
    let work_m = (ins.layer_params as f64 + f * ins.head_params as f64) / 1e6;
    let ms_pos = MS_PER_MPARAM * work_m * (CALIB_THREADS / (ins.threads.max(1) as f64)).clamp(0.25, 4.0);
    let train_pos = ins.tokens as f64 * (1.0 - valid_share);
    let valid_pos = ins.tokens as f64 * valid_share;
    let per_epoch = train_pos * ms_pos + valid_pos * ms_pos / 3.0;
    let s = per_epoch * p.epochs as f64 / 1000.0;
    if ckpt_layers {
        s * CKPT_FACTOR
    } else {
        s
    }
}

/// The verdict for a model and a data set on this computer. `free_mb`/`total_mb`: RAM now.
pub fn estimate(ins: &Inspect, p: &Params, valid_share: f64, total_mb: u64, free_mb: Option<u64>) -> Estimate {
    let m = crate::fit::Machine { ram_total_mb: total_mb, ram_available_mb: free_mb, gpu: None, reserved_mb: 0 };
    let usable = crate::fit::usable_ram_mb(&m);
    let peak = |t: usize| ins.mem.iter().find(|(c, _, _)| *c == t).map(|&(_, no, ck)| (no * 1024.0, ck * 1024.0));
    let (no_mb, ck_mb) = peak(p.ctx).unwrap_or((f64::MAX, f64::MAX));
    let fits_plain = plant(26) || no_mb <= usable;
    let fits_ckpt = ck_mb <= usable;
    let counted_pct = if ins.tokens > 0 { (100.0 * ins.counted as f64 / ins.tokens as f64).round() as u32 } else { 0 };
    let free_show = free_mb.unwrap_or(0);
    let ctx_proposal = if fits_plain || fits_ckpt { None } else { ins.mem.iter().find(|(c, _, ck)| *c < p.ctx && ck * 1024.0 <= usable).map(|(c, _, _)| *c) };
    let ckpt_layers = !fits_plain && fits_ckpt;
    let mem_mb = (if ckpt_layers { ck_mb } else { no_mb }).min(1e12).round() as u64;
    let secs = run_seconds(ins, p, if ins.examples >= 20 { lora_data::valid_count(ins.examples) as f64 / ins.examples as f64 } else { valid_share }, ckpt_layers);
    let base = Estimate { seconds: secs.round() as u64, mem_mb, free_mb: free_show, level: "ok", text_key: "lora_verdict_ok", vars: json!({}), ctx_proposal, ckpt_layers, counted_pct };
    if ins.counted == 0 {
        return Estimate { level: "no", text_key: "lora_verdict_noanswers", ..base };
    }
    if !fits_plain && !fits_ckpt {
        let need = crate::fit::fmt_mb(ck_mb.min(1e12));
        let free = crate::fit::fmt_mb(usable);
        return Estimate { level: "no", text_key: "lora_verdict_nofit", vars: json!({ "need": need, "free": free }), ..base };
    }
    let t = fmt_dur(secs);
    if secs <= OK_SECS {
        Estimate { level: "ok", text_key: "lora_verdict_ok", vars: json!({ "time": t }), ..base }
    } else if secs <= SLOW_SECS {
        Estimate { level: "slow", text_key: "lora_verdict_slow", vars: json!({ "time": t }), ..base }
    } else {
        Estimate { level: "hopeless", text_key: "lora_verdict_hopeless", vars: json!({ "time": t }), ..base }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Datasets between the preview and the start
// ---------------------------------------------------------------------------------------------------------------------

pub struct Dataset {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub examples: Vec<Example>,
    pub warnings: Vec<Warning>,
    pub chars: usize,
}

const DATA_KEEP: usize = 4;

type DataMap = Vec<(u16, Arc<Dataset>)>;

fn datasets() -> &'static Mutex<DataMap> {
    static D: OnceLock<Mutex<DataMap>> = OnceLock::new();
    D.get_or_init(|| Mutex::new(Vec::new()))
}

/// Keeps a dataset in memory for this server; the oldest of this server's datasets go when more than `DATA_KEEP` are held.
pub fn store_dataset(port: u16, d: Dataset) -> Arc<Dataset> {
    let a = Arc::new(d);
    let mut g = datasets().lock().unwrap_or_else(|e| e.into_inner());
    g.push((port, a.clone()));
    while g.iter().filter(|(p, _)| *p == port).count() > DATA_KEEP {
        if let Some(i) = g.iter().position(|(p, _)| *p == port) {
            g.remove(i);
        }
    }
    a
}

pub fn find_dataset(port: u16, id: &str) -> Option<Arc<Dataset>> {
    datasets().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(p, d)| *p == port && d.id == id).map(|(_, d)| d.clone())
}

/// The split of a dataset into training and validation lists (deterministic for the seed).
pub fn split(d: &Dataset, seed: u64) -> (Vec<Example>, Vec<Example>) {
    let (t, v) = lora_data::split_indices(d.examples.len(), seed);
    (lora_data::pick(&d.examples, &t), lora_data::pick(&d.examples, &v))
}

// ---------------------------------------------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct CurvePoint {
    pub step: u64,
    pub train: f64,
    pub valid: Option<f64>,
}

const CURVE_MAX: usize = 400;

struct Inner {
    state: &'static str,
    phase: &'static str,
    name: String,
    model: String,
    model_path: PathBuf,
    params: Params,
    ckpt_layers: bool,
    mem_mb: u64,
    train: Arc<Vec<Example>>,
    valid: Arc<Vec<Example>>,
    step: u64,
    steps: u64,
    epoch: u64,
    epochs: u64,
    loss_train: Option<f64>,
    loss_valid: Option<f64>,
    /// the epoch with the lowest validation loss so far (0 = none) and that loss: the one that is exported at the end
    best_epoch: u64,
    best_loss: Option<f64>,
    /// what the finished run exported
    kept: Option<Kept>,
    curve: Vec<CurvePoint>,
    tokens_per_s: f64,
    eta_s: Option<u64>,
    error: Option<String>,
    adapter_id: Option<String>,
    base_sha: Option<String>,
    created: u64,
    ckpt_step: u64,
}

pub struct Job {
    pub id: String,
    pub port: u16,
    pub adapter_id: String,
    pub home: PathBuf,
    /// set by pause and stop: the trainer sees it between examples
    pub cancel: AtomicBool,
    /// 0 nothing, 1 pause, 2 stop
    want: AtomicU8,
    inner: Mutex<Inner>,
    started: Instant,
}

/// Everything a new job needs.
pub struct Launch {
    pub name: String,
    pub model: String,
    pub model_path: PathBuf,
    pub params: Params,
    pub ckpt_layers: bool,
    pub mem_mb: u64,
    pub train: Vec<Example>,
    pub valid: Vec<Example>,
    pub base_sha: Option<String>,
}

fn jobs() -> &'static Mutex<HashMap<u16, Arc<Job>>> {
    static J: OnceLock<Mutex<HashMap<u16, Arc<Job>>>> = OnceLock::new();
    J.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn current(port: u16) -> Option<Arc<Job>> {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).get(&port).cloned()
}

/// Is a training running on this server (a paused one holds no memory and does not count)? What the other jobs, the comparisons and the
/// chat swap ask before they start.
pub fn is_busy(port: u16) -> bool {
    !plant(37) && (current(port).is_some_and(|j| j.is_active()) || comparing(port) > 0)
}

fn compare_counts() -> &'static Mutex<HashMap<u16, usize>> {
    static C: OnceLock<Mutex<HashMap<u16, usize>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn comparing(port: u16) -> usize {
    compare_counts().lock().unwrap_or_else(|e| e.into_inner()).get(&port).copied().unwrap_or(0)
}

/// Held while the side-by-side answer of an adapter is computed: the server counts as busy (like a training).
pub struct CompareGuard(u16);

impl Drop for CompareGuard {
    fn drop(&mut self) {
        let mut g = compare_counts().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = g.get_mut(&self.0) {
            *n = n.saturating_sub(1);
        }
    }
}

/// Starts a comparison (one at a time, and not while a training runs).
pub fn begin_compare(port: u16) -> Result<CompareGuard, JobErr> {
    // read before taking the lock of the counts: `register` takes the lock of the jobs first, then the counts
    let training = current(port).is_some_and(|j| j.is_active());
    let mut g = compare_counts().lock().unwrap_or_else(|e| e.into_inner());
    if !plant(23) && (g.get(&port).copied().unwrap_or(0) > 0 || training) {
        return Err(err_busy());
    }
    *g.entry(port).or_insert(0) += 1;
    Ok(CompareGuard(port))
}

impl Job {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn is_active(&self) -> bool {
        self.lock().state == "running"
    }

    pub fn state(&self) -> &'static str {
        self.lock().state
    }

    pub fn work_path(&self) -> PathBuf {
        work_dir(&self.home).join(&self.id)
    }

    fn adapter_path(&self) -> PathBuf {
        adapters_dir(&self.home).join(&self.adapter_id)
    }

    fn write_state_file(&self) {
        let g = self.lock();
        let v = json!({
            "id": self.id, "adapter_id": self.adapter_id, "name": g.name, "model": g.model, "params": params_json(&g.params),
            "ckpt_layers": g.ckpt_layers, "mem_mb": g.mem_mb, "created": g.created, "step": g.step, "steps": g.steps,
            "state": g.state, "train": g.train.len(), "valid": g.valid.len(), "base_sha256": g.base_sha,
        });
        drop(g);
        let _ = write_json(&self.work_path().join("job.json"), &v);
    }

    /// Applies a report of the trainer.
    fn apply(&self, u: &Update) {
        let mut g = self.lock();
        // "pausing" and "stopping" are told to the screen at once and stay until the thread ends
        if !matches!(g.phase, "pausing" | "stopping") {
            g.phase = u.phase;
        }
        if u.steps > 0 {
            g.steps = u.steps;
        }
        g.step = u.step;
        if u.epoch > 0 {
            g.epoch = u.epoch;
        }
        if u.epochs > 0 {
            g.epochs = u.epochs;
        }
        g.tokens_per_s = u.tokens_per_s;
        g.eta_s = u.eta_s;
        if u.checkpoint {
            g.ckpt_step = u.step;
        }
        if let Some(l) = u.loss_valid {
            g.loss_valid = Some(l);
        }
        if u.best_epoch > 0 {
            g.best_epoch = u.best_epoch;
            g.best_loss = u.best_loss;
        }
        if u.valid_fresh && u.loss_train.is_none() {
            // the validation a pause had left undone: it belongs to the last step already on the curve
            if let Some(last) = g.curve.last_mut().filter(|p| p.step == u.step) {
                last.valid = u.loss_valid;
            }
        }
        if let Some(l) = u.loss_train {
            g.loss_train = Some(l);
            let valid = if u.valid_fresh { u.loss_valid } else { None };
            if g.curve.last().is_some_and(|p| p.step == u.step) {
                if let Some(last) = g.curve.last_mut() {
                    last.train = l;
                    if valid.is_some() {
                        last.valid = valid;
                    }
                }
            } else {
                g.curve.push(CurvePoint { step: u.step, train: l, valid });
            }
            if g.curve.len() > CURVE_MAX {
                // thin the curve: every other point goes, except the points that carry a validation loss and the last one
                let n = g.curve.len();
                let mut i = 0usize;
                g.curve.retain(|p| {
                    i += 1;
                    i == n || i % 2 == 1 || p.valid.is_some()
                });
            }
        }
        let ckpt = u.checkpoint;
        drop(g);
        if ckpt {
            self.write_state_file();
        }
    }

    fn finish(&self, state: &'static str, error: Option<String>) {
        // nothing to resume from (stopped before the first checkpoint): do not leave the folder with the person's data behind. Before the new state is
        // visible: whoever sees "failed" or "cancelled" finds the folder gone (a test of the full suite caught the other order, 2026-12-27)
        let gone = matches!(state, "cancelled" | "failed") && !self.work_path().join("train.ckpt").is_file();
        if gone {
            let _ = std::fs::remove_dir_all(self.work_path());
        }
        {
            let mut g = self.lock();
            g.state = state;
            g.phase = "";
            g.error = error;
            g.eta_s = None;
            g.tokens_per_s = 0.0;
            if state == "done" {
                g.adapter_id = Some(self.adapter_id.clone());
            }
        }
        if state == "done" || gone {
            return;
        }
        self.write_state_file();
    }

    pub fn status_json(&self) -> Value {
        let g = self.lock();
        let curve: Vec<Value> = g.curve.iter().map(|p| match p.valid {
            Some(v) => json!({ "step": p.step, "train": p.train, "valid": v }),
            None => json!({ "step": p.step, "train": p.train }),
        }).collect();
        let mut v = json!({
            "state": g.state, "phase": g.phase, "job": self.id, "name": g.name, "model": g.model,
            "step": g.step, "steps": g.steps, "epoch": g.epoch, "epochs": g.epochs,
            "loss_train": g.loss_train, "curve": curve, "tokens_per_s": (g.tokens_per_s * 10.0).round() / 10.0,
            "eta_s": g.eta_s, "mem_mb": g.mem_mb, "ckpt_layers": g.ckpt_layers, "examples": g.train.len() + g.valid.len(),
            "checkpoint_step": g.ckpt_step, "elapsed_s": self.started.elapsed().as_secs(),
        });
        if let Some(l) = g.loss_valid {
            v["loss_valid"] = json!(l);
        }
        if g.best_epoch > 0 && !lora_data::a70_plant(7) {
            v["best_epoch"] = json!(g.best_epoch);
            v["best_loss"] = json!(g.best_loss);
        }
        if let Some(k) = g.kept.as_ref().filter(|_| !lora_data::a70_plant(7)) {
            // 0 = the last state (no validation examples to choose by)
            v["kept_epoch"] = json!(k.epoch);
            v["epochs_run"] = json!(k.epochs_run);
            v["stopped_early"] = json!(k.stopped_early);
        }
        if let Some(e) = &g.error {
            v["error"] = json!(e);
        }
        if let Some(a) = &g.adapter_id {
            v["adapter_id"] = json!(a);
        }
        v
    }
}

pub fn idle_status(home: &Path) -> Value {
    json!({ "state": "idle", "checkpoints": list_checkpoints(home).len(), "curve": [] })
}

// ---------------------------------------------------------------------------------------------------------------------
// Starting, pausing, resuming, stopping
// ---------------------------------------------------------------------------------------------------------------------

fn spawn_thread(job: Arc<Job>, trainer: Arc<dyn Trainer>) {
    let j = job.clone();
    let spawned = std::thread::Builder::new().name("lora-train".into()).spawn(move || run_thread(j, trainer));
    if let Err(e) = spawned {
        job.finish("failed", Some(crate::errcode::coded_owned("err_lora_failed", vec![e.to_string()], format!("Training failed: {e}"))));
    }
}

/// Starts a new job. Refuses when a training is running here.
pub fn launch(port: u16, home: &Path, trainer: Arc<dyn Trainer>, l: Launch) -> Result<Arc<Job>, JobErr> {
    let id = new_id();
    let adapter_id = new_id();
    let wd = work_dir(home).join(&id);
    std::fs::create_dir_all(&wd).map_err(|e| jerr(500, "err_lora_io", vec![e.to_string()], format!("Could not prepare the training folder: {e}")))?;
    let data = json!({ "train": l.train, "valid": l.valid });
    write_json(&wd.join("data.json"), &data).map_err(|e| jerr(500, "err_lora_io", vec![e.clone()], e))?;
    let job = new_job(port, home, id, adapter_id, l);
    if let Err(e) = register(port, job.clone()) {
        let _ = std::fs::remove_dir_all(&wd); // a refused start leaves nothing of the person's data behind
        return Err(e);
    }
    job.write_state_file();
    spawn_thread(job.clone(), trainer);
    Ok(job)
}

fn new_job(port: u16, home: &Path, id: String, adapter_id: String, l: Launch) -> Arc<Job> {
    let epochs = l.params.epochs as u64;
    let inner = Inner {
        state: "running",
        phase: "loading",
        name: l.name,
        model: l.model,
        model_path: l.model_path,
        params: l.params,
        ckpt_layers: l.ckpt_layers,
        mem_mb: l.mem_mb,
        train: Arc::new(l.train),
        valid: Arc::new(l.valid),
        step: 0,
        steps: 0,
        epoch: 1,
        epochs,
        loss_train: None,
        loss_valid: None,
        best_epoch: 0,
        best_loss: None,
        kept: None,
        curve: Vec::new(),
        tokens_per_s: 0.0,
        eta_s: None,
        error: None,
        adapter_id: None,
        base_sha: l.base_sha,
        created: crate::history::now(),
        ckpt_step: 0,
    };
    Arc::new(Job { id, port, adapter_id, home: home.to_path_buf(), cancel: AtomicBool::new(false), want: AtomicU8::new(0), inner: Mutex::new(inner), started: Instant::now() })
}

fn register(port: u16, job: Arc<Job>) -> Result<(), JobErr> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if !plant(23) && (m.get(&port).is_some_and(|j| j.is_active()) || comparing(port) > 0) {
        return Err(err_busy());
    }
    m.insert(port, job);
    Ok(())
}

pub fn err_busy() -> JobErr {
    jerr(409, "err_lora_busy", vec![], "A training is already running. Pause or stop it first.")
}

/// Continues a paused job of this server (same job, a new thread from the checkpoint).
pub fn resume_paused(port: u16, trainer: Arc<dyn Trainer>) -> Result<Arc<Job>, JobErr> {
    let job = current(port).filter(|j| j.state() == "paused").ok_or_else(|| jerr(409, "err_lora_nothing_to_resume", vec![], "There is no paused training to resume."))?;
    {
        let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
        if m.values().any(|j| j.is_active()) && !plant(23) {
            return Err(err_busy());
        }
        job.want.store(0, Ordering::SeqCst);
        job.cancel.store(false, Ordering::SeqCst);
        {
            let mut g = job.lock();
            g.state = "running";
            g.phase = "loading";
            g.error = None;
        }
        m.insert(port, job.clone());
    }
    spawn_thread(job.clone(), trainer);
    Ok(job)
}

/// Resumes from a checkpoint folder (after the app was closed, or a stopped or failed run). `model_path` is where the model named in
/// `job.json` is now; the caller resolves it.
pub fn resume_checkpoint(port: u16, home: &Path, checkpoint_id: &str, resolve_model: &dyn Fn(&str) -> Option<PathBuf>, trainer: Arc<dyn Trainer>) -> Result<Arc<Job>, JobErr> {
    if !valid_id(checkpoint_id) {
        return Err(jerr(404, "err_lora_checkpoint", vec![], "That checkpoint does not exist."));
    }
    let wd = work_dir(home).join(checkpoint_id);
    let meta = read_json(&wd.join("job.json")).ok_or_else(|| jerr(404, "err_lora_checkpoint", vec![], "That checkpoint does not exist."))?;
    let data = read_json(&wd.join("data.json")).ok_or_else(|| jerr(404, "err_lora_checkpoint", vec![], "The data of that checkpoint is missing; it cannot be resumed."))?;
    let params = meta.get("params").and_then(params_from_json).ok_or_else(|| jerr(400, "err_lora_checkpoint", vec![], "The settings of that checkpoint are unreadable."))?;
    let model = meta["model"].as_str().unwrap_or("").to_string();
    let model_path = resolve_model(&model).ok_or_else(|| jerr(404, "err_lora_model_gone", vec![model.clone()], format!("The model {model} of that checkpoint is not installed any more.")))?;
    let train: Vec<Example> = serde_json::from_value(data["train"].clone()).map_err(|_| jerr(400, "err_lora_checkpoint", vec![], "The data of that checkpoint is unreadable."))?;
    let valid: Vec<Example> = serde_json::from_value(data["valid"].clone()).unwrap_or_default();
    if let Some(cur) = current(port) {
        if cur.id == checkpoint_id && cur.state() == "paused" {
            return resume_paused(port, trainer);
        }
    }
    let l = Launch {
        name: meta["name"].as_str().unwrap_or("adapter").to_string(),
        model,
        model_path,
        params,
        ckpt_layers: meta["ckpt_layers"].as_bool().unwrap_or(false),
        mem_mb: meta["mem_mb"].as_u64().unwrap_or(0),
        train,
        valid,
        base_sha: meta["base_sha256"].as_str().map(str::to_string),
    };
    let adapter_id = meta["adapter_id"].as_str().filter(|a| valid_id(a)).map(str::to_string).unwrap_or_else(new_id);
    let job = new_job(port, home, checkpoint_id.to_string(), adapter_id, l);
    if let Some(created) = meta["created"].as_u64() {
        job.lock().created = created;
    }
    if let Some(step) = meta["step"].as_u64() {
        let mut g = job.lock();
        g.step = step;
        g.ckpt_step = step;
        g.steps = meta["steps"].as_u64().unwrap_or(0);
    }
    register(port, job.clone())?;
    spawn_thread(job.clone(), trainer);
    Ok(job)
}

/// Asks the running job to pause (a checkpoint is written, the thread ends, the state becomes `paused`).
pub fn pause(port: u16) -> Result<(), JobErr> {
    let job = current(port).filter(|j| j.is_active()).ok_or_else(|| jerr(409, "err_lora_not_running", vec![], "No training is running."))?;
    job.want.store(if plant(22) { 2 } else { 1 }, Ordering::SeqCst);
    job.cancel.store(true, Ordering::SeqCst);
    job.lock().phase = "pausing";
    Ok(())
}

/// Asks the running job to stop (a checkpoint is written, the state becomes `cancelled`). A paused job becomes cancelled at once.
pub fn stop(port: u16) -> Result<(), JobErr> {
    let job = current(port).filter(|j| matches!(j.state(), "running" | "paused")).ok_or_else(|| jerr(409, "err_lora_not_running", vec![], "No training is running."))?;
    if job.state() == "paused" {
        job.finish("cancelled", None);
        return Ok(());
    }
    job.want.store(2, Ordering::SeqCst);
    if !plant(21) {
        job.cancel.store(true, Ordering::SeqCst);
    }
    job.lock().phase = "stopping";
    Ok(())
}

// ---------------------------------------------------------------------------------------------------------------------
// The thread
// ---------------------------------------------------------------------------------------------------------------------

type ShaCache = HashMap<(PathBuf, u64, u64), String>;

fn sha_cache() -> &'static Mutex<ShaCache> {
    static C: OnceLock<Mutex<ShaCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// SHA-256 of a file in 4 MB pieces, looking at `cancel` between them (`None` = cancelled or unreadable). Remembered by path, size and
/// modification time.
pub fn sha256_file(path: &Path, cancel: &AtomicBool) -> Option<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let md = std::fs::metadata(path).ok()?;
    let mtime = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    let key = (path.to_path_buf(), md.len(), mtime);
    if let Some(h) = sha_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Some(h.clone());
    }
    let mut f = std::fs::File::open(path).ok()?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    sha_cache().lock().unwrap_or_else(|e| e.into_inner()).insert(key, hex.clone());
    Some(hex)
}

fn coded_fail(e: &str) -> String {
    // an error that is already coded (the trainer's own `err_*`) passes through; any other text is wrapped
    if crate::errcode::code_of(e).is_some() {
        e.to_string()
    } else {
        crate::errcode::coded("err_lora_failed", &[e], format!("Training failed: {e}"))
    }
}

fn run_thread(job: Arc<Job>, trainer: Arc<dyn Trainer>) {
    let _work = crate::health::begin("training", ""); // the mark of the flight recorder; the base model is a file of the person: no name
    let (name, model_path, params, ckpt_layers, train, valid, have_sha) = {
        let g = job.lock();
        (g.name.clone(), g.model_path.clone(), g.params.clone(), g.ckpt_layers, g.train.clone(), g.valid.clone(), g.base_sha.clone())
    };
    crate::devpanel::log(format!("[lora] training started: {} examples, rank {}, {} epochs (the data is never logged)", train.len() + valid.len(), params.rank, params.epochs));
    let _ = &name;
    // the hash of the base model goes into the adapter's metadata; it is read once per file
    if have_sha.is_none() {
        job.lock().phase = "hashing";
        match sha256_file(&model_path, &job.cancel) {
            Some(h) => job.lock().base_sha = Some(h),
            None if job.cancel.load(Ordering::SeqCst) => {
                end_interrupted(&job, 0);
                return;
            }
            None => {
                job.finish("failed", Some(coded_fail("the model file could not be read")));
                return;
            }
        }
    }
    let spec = RunSpec {
        model_path,
        train: (*train).clone(),
        valid: (*valid).clone(),
        params,
        ckpt_path: job.work_path().join("train.ckpt"),
        ckpt_every: 10,
        ckpt_layers,
        out_dir: job.adapter_path(),
    };
    if plant(24) {
        let _ = std::fs::remove_file(&spec.ckpt_path); // planted: a resume starts from nothing
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trainer.run(&spec, &job.cancel, &mut |u: &Update| job.apply(u))));
    match r {
        Err(_) => job.finish("failed", Some(coded_fail("the trainer stopped unexpectedly"))),
        Ok(Err(e)) => {
            crate::devpanel::log("[lora] training failed");
            if plant(35) {
                return; // planted: the state stays "running"
            }
            job.finish("failed", Some(coded_fail(&e)));
        }
        Ok(Ok(RunEnd::Interrupted { step })) => end_interrupted(&job, step),
        Ok(Ok(RunEnd::Done { steps, loss_train, loss_valid, examples, kept })) => {
            let sha = job.lock().base_sha.clone();
            let meta = {
                let g = job.lock();
                json!({
                    "id": job.adapter_id, "name": g.name, "base_sha256": if plant(27) { Value::Null } else { json!(sha) },
                    "base_name": g.model, "created": crate::history::now(), "settings": params_json(&g.params),
                    "examples": examples, "steps": steps, "loss_train": loss_train, "loss_valid": loss_valid,
                    // `loss_valid` is the one of the epoch in the file; 0 = the last state (no validation examples to choose by)
                    "kept_epoch": kept.epoch, "epochs_run": kept.epochs_run, "loss_valid_last": kept.loss_last, "stopped_early": kept.stopped_early,
                    "trained_with": "buriti-lora-p1",
                })
            };
            job.lock().kept = Some(kept);
            let dir = job.adapter_path();
            match write_json(&dir.join("meta.json"), &meta) {
                Ok(()) => {
                    if !plant(34) {
                        let _ = std::fs::remove_dir_all(job.work_path());
                    }
                    job.finish("done", None);
                    crate::devpanel::log("[lora] training done");
                }
                Err(e) => job.finish("failed", Some(coded_fail(&e))),
            }
        }
    }
}

fn end_interrupted(job: &Job, _step: u64) {
    match job.want.load(Ordering::SeqCst) {
        1 => job.finish("paused", None),
        _ => job.finish("cancelled", None),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The store: adapters and checkpoints
// ---------------------------------------------------------------------------------------------------------------------

/// The adapters of the store, newest first.
pub fn list_adapters(home: &Path) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let Ok(rd) = std::fs::read_dir(adapters_dir(home)) else { return out };
    for e in rd.filter_map(|e| e.ok()) {
        let id = e.file_name().to_string_lossy().to_string();
        if !valid_id(&id) {
            continue;
        }
        let dir = e.path();
        let Some(mut meta) = read_json(&dir.join("meta.json")) else { continue };
        let Ok(md) = std::fs::metadata(dir.join("adapter.gguf")) else { continue };
        meta["id"] = json!(id);
        meta["size_bytes"] = json!(md.len());
        out.push(meta);
    }
    out.sort_by(|a, b| b["created"].as_u64().cmp(&a["created"].as_u64()));
    out
}

pub fn adapter_file(home: &Path, id: &str) -> Option<PathBuf> {
    if !valid_id(id) {
        return None;
    }
    let p = adapters_dir(home).join(id).join("adapter.gguf");
    (p.is_file() && adapters_dir(home).join(id).join("meta.json").is_file()).then_some(p)
}

pub fn adapter_meta(home: &Path, id: &str) -> Option<Value> {
    if !valid_id(id) {
        return None;
    }
    read_json(&adapters_dir(home).join(id).join("meta.json"))
}

pub fn delete_adapter(home: &Path, id: &str) -> Result<(), JobErr> {
    if adapter_file(home, id).is_none() {
        return Err(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist."));
    }
    if plant(29) {
        return Ok(());
    }
    std::fs::remove_dir_all(adapters_dir(home).join(id)).map_err(|e| jerr(500, "err_lora_io", vec![e.to_string()], format!("Could not delete the adapter: {e}")))
}

/// The work folders that hold a checkpoint, newest first: `[{checkpoint_id, name, model, step, steps, created, size_bytes, state}]`.
pub fn list_checkpoints(home: &Path) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let Ok(rd) = std::fs::read_dir(work_dir(home)) else { return out };
    for e in rd.filter_map(|e| e.ok()) {
        let id = e.file_name().to_string_lossy().to_string();
        if !valid_id(&id) {
            continue;
        }
        let dir = e.path();
        let Some(meta) = read_json(&dir.join("job.json")) else { continue };
        let Ok(ck) = std::fs::metadata(dir.join("train.ckpt")) else { continue };
        out.push(json!({
            "checkpoint_id": id, "name": meta["name"], "model": meta["model"], "step": meta["step"], "steps": meta["steps"],
            "created": meta["created"], "size_bytes": ck.len(), "state": meta["state"], "settings": meta["params"],
        }));
    }
    out.sort_by(|a, b| b["created"].as_u64().cmp(&a["created"].as_u64()));
    out
}

pub fn delete_checkpoint(port: u16, home: &Path, id: &str) -> Result<(), JobErr> {
    if !valid_id(id) || !work_dir(home).join(id).join("job.json").is_file() {
        return Err(jerr(404, "err_lora_checkpoint", vec![], "That checkpoint does not exist."));
    }
    if current(port).is_some_and(|j| j.id == id && j.is_active()) {
        return Err(err_busy());
    }
    std::fs::remove_dir_all(work_dir(home).join(id)).map_err(|e| jerr(500, "err_lora_io", vec![e.to_string()], format!("Could not delete the checkpoint: {e}")))?;
    if current(port).is_some_and(|j| j.id == id) {
        jobs().lock().unwrap_or_else(|e| e.into_inner()).remove(&port);
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn forget(port: u16) {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).remove(&port);
}

#[cfg(test)]
#[path = "lora_job_tests.rs"]
pub(crate) mod tests;
