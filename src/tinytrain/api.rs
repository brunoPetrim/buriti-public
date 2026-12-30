//! The job and the routes of "Train a tiny model from zero" (ROADMAP-DEEPSEEK DS-8e, round a72). Every route is LOOPBACK OWNER ONLY
//! (`lan::ROUTE_CLASSES` row `/api/tinytrain`, and each handler asks `owner` again).
//!
//! - `POST /api/tinytrain/start`  `{file, size, steps?, seed?, name?}` -> `{run: View}`. `file` is the PATH of a plain text file of this
//!   computer (chosen with the app's own file browser; nothing is uploaded or copied), `size` is `tiny` or `small`. Refused with a coded
//!   error: not the owner (403), a bad file or bad numbers (400), another job (409).
//! - `GET  /api/tinytrain/status` -> `{run: View | null, sizes, cores, limits, free_mb, models}`
//! - `POST /api/tinytrain/pause` | `resume` | `stop` -> `{run: View | null}`
//! - `GET  /api/tinytrain/models` -> `{models: [...]}` (the finished ones, newest first)
//! - `POST /api/tinytrain/reveal` `{id}` -> shows the model file in the file manager (the page names an id, never a path)
//!
//! The work runs in the CHILD PROCESS of `child.rs` (which ties the child to this program with `child_guard`, before and after the
//! spawn); here only the job state lives. ONE training at a time: a start or a resume is refused while a LoRA training, a GRPO run or any
//! other heavy job of this server runs (`lora_job::is_busy`, `lora_train_api::other_busy`), and those refuse while this one runs
//! (`is_running_on` is part of `other_busy`).
//!
//! **Pause, resume, stop.** The driver has one way to be interrupted: a cancel, which makes it write a checkpoint and end. So a PAUSE
//! ends the child and keeps the folder of the run (`<home>/tinytrain/work/<id>`); a paused run holds no memory and does not count as
//! busy. A RESUME starts a new child on the same folder (`resume` when a checkpoint is there), which continues with the same bits. A
//! STOP ends the child and removes the folder of the run and the (still empty) folder of the model. The driver does not look at a
//! cancel while it learns the vocabulary or writes the token file: a pause or a stop asked then is obeyed when that phase ends (the
//! child is killed after its grace time if the phase takes longer). A run that stopped by itself for low memory is a paused run.
//! A paused run is kept only in memory: after a restart of the program it cannot be continued from the page (the next start cleans
//! the folder).
//!
//! **The result** is `<home>/tinytrain/models/<id>/tinytrain-<size>.gguf` with a `meta.json` beside it, in a NEW folder. It is NOT
//! put among the chat models: the file has no chat template, and the chat would send it a layout it never saw.
//!
//! Nothing here ever ran: no compile, no test, no child process, no browser (round a72, written and checked by reading).

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    child::ChildRunner,
    model::Layout,
    run::{checkpoint_path, estimate_memory, estimate_seconds, Plan, RunEnd, Spec, Update},
};
use crate::{errcode::coded, server::Shared};

type ApiErr = (StatusCode, String);

/// The sizes the screen offers, smallest first.
pub(crate) const SIZES: [&str; 2] = ["tiny", "small"];
/// The most steps a run of the screen may ask for.
pub(crate) const MAX_STEPS: u64 = 1_000_000;
/// The most points of the loss curve kept for the screen; past it every other point is dropped and the stride doubles.
pub(crate) const MAX_POINTS: usize = 600;
/// The sample texts kept for the screen (the newest ones).
pub(crate) const MAX_SAMPLES: usize = 6;
/// Memory kept free for the rest of the computer (the driver stops with a checkpoint under it).
pub(crate) const MIN_FREE_MB: u64 = 1024;
/// File names that are never plain text (the document browser of the app also lists these).
const BINARY_EXT: [&str; 12] = [".pdf", ".docx", ".xlsx", ".gguf", ".safetensors", ".bin", ".zip", ".png", ".jpg", ".jpeg", ".wav", ".exe"];

const INTENT_NONE: u8 = 0;
const INTENT_PAUSE: u8 = 1;
const INTENT_STOP: u8 = 2;

/// Test-only planted defects of the job and the routes (DS-8e), `BURITI_PLANT_A72_TS=<n>` (read once per process); never true outside
/// the tests. Every one makes at least one test of `api_tests` fail:
/// 1 a device of the network may use the routes; 2 two runs can start at the same time; 3 another training or heavy job is not looked
/// at; 4 a pause throws the run away like a stop; 5 the loss curve keeps the points after the checkpoint when a run is resumed; 6 a
/// stop leaves the folders of the run behind; 7 the number of steps is not checked; 8 a pause or a stop is never passed on to the
/// child; 9 "Show in folder" takes any id as a folder name; 10 the loss curve grows without a limit; 11 a file that is not plain text
/// is accepted; 12 the other trainings are not told that this one runs.
pub(crate) fn ts_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static ON: OnceLock<u32> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("BURITI_PLANT_A72_TS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/tinytrain/start", post(start))
        .route("/tinytrain/status", get(status))
        .route("/tinytrain/pause", post(pause))
        .route("/tinytrain/resume", post(resume))
        .route("/tinytrain/stop", post(stop))
        .route("/tinytrain/models", get(models))
        .route("/tinytrain/reveal", post(reveal))
}

fn err(status: StatusCode, e: String) -> ApiErr {
    (status, e)
}

fn bad(e: String) -> ApiErr {
    err(StatusCode::BAD_REQUEST, e)
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn busy() -> ApiErr {
    err(StatusCode::CONFLICT, coded("err_tt_busy", &[], "A training from zero is already going on. Wait for it to finish, pause it or stop it."))
}

fn busy_other() -> ApiErr {
    err(
        StatusCode::CONFLICT,
        coded("err_tt_busy_other", &[], "The computer is busy with another job (a chat answer, a picture, a video, a comparison, a recipe, a conversion, a quantization or another training). Wait until it ends, then try again."),
    )
}

/// Training is for the computer that runs Buriti, not for a paired device of the network.
fn owner(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !ts_plant(1) {
        return Err(err(StatusCode::FORBIDDEN, coded("err_tt_owner", &[], "Training a model from zero can only be started on the computer that runs Buriti.")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the folders

pub(crate) fn models_dir(home: &Path) -> PathBuf {
    home.join("tinytrain").join("models")
}

pub(crate) fn work_root(home: &Path) -> PathBuf {
    home.join("tinytrain").join("work")
}

/// The name of the model file of a size.
pub(crate) fn model_file_name(size: &str) -> String {
    format!("tinytrain-{size}.gguf")
}

/// Creates a NEW folder `<base>/<id>` with an id from `next_id` (a taken id is skipped, never reused).
pub(crate) fn claim_dir(base: &Path, next_id: &mut dyn FnMut() -> String) -> Result<(String, PathBuf), String> {
    let folder_err = |e: &dyn std::fmt::Display| coded("err_tt_folder", &[&e.to_string()], format!("Could not create the folder for the model: {e}"));
    std::fs::create_dir_all(base).map_err(|e| folder_err(&e))?;
    for _ in 0..32 {
        let id = next_id();
        if !crate::lora_job::valid_id(&id) {
            continue;
        }
        let dir = base.join(&id);
        match std::fs::create_dir(&dir) {
            Ok(()) => return Ok((id, dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(folder_err(&e)),
        }
    }
    Err(folder_err(&"too many folders with the same name"))
}

// ------------------------------------------------------------------------------------------------ the runner

/// What runs the driver: the child process in the program, a fake in the tests.
pub(crate) trait Runner: Send + Sync {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String>;
}

impl Runner for ChildRunner {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        ChildRunner::run(self, spec, cancel, on)
    }
}

/// Tests: the runner of a server (by its port).
#[cfg(test)]
pub(crate) static OVERRIDES: Mutex<Vec<(u16, Arc<dyn Runner>)>> = Mutex::new(Vec::new());

/// The runner a server on `port` uses (tests give their own; the LAST one given counts: the system can hand the port of a finished
/// test to the next one).
pub(crate) fn runner_for(port: u16) -> Arc<dyn Runner> {
    #[cfg(test)]
    if let Some((_, r)) = OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return r.clone();
    }
    let _ = port;
    Arc::new(ChildRunner::production())
}

// ------------------------------------------------------------------------------------------------ the job

/// One sample of text written by the model during the run.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub(crate) struct SampleView {
    pub step: u64,
    /// the most likely token at every place
    pub greedy: String,
    /// drawn with a fixed seed
    pub sampled: String,
}

/// What the screen shows of a run. The field names are the contract with `web/tinytrain.js` (its node test uses the same names).
#[derive(Serialize, Clone, Debug)]
pub(crate) struct View {
    pub run: u64,
    /// `starting`, `preparing`, `training`, `exporting` (these four: a child is at work), `paused`, `stopped`, `done` or `failed`
    pub status: &'static str,
    /// the last phase the child told: `vocabulary`, `tokenizing`, `training`, `exporting`; empty before its first line
    pub phase: &'static str,
    /// bytes of text done and in all, for the two phases that read the text (0 of 0 otherwise)
    pub phase_done: u64,
    pub phase_total: u64,
    /// a pause or a stop was asked for and the child has not ended yet: `pause` or `stop`
    pub wanted: Option<&'static str>,
    /// why a paused run waits: `user`, `memory` or `time`
    pub paused_for: Option<&'static str>,
    pub size: String,
    /// the text file as a person reads its path
    pub file: String,
    pub name: String,
    pub seed: u64,
    pub step: u64,
    pub steps: u64,
    /// the loss of the last step
    pub loss: Option<f64>,
    /// the last loss on the part of the text kept out of the training
    pub heldout: Option<f64>,
    pub tokens_per_s: Option<f64>,
    /// seconds left at the pace MEASURED in this session (not the estimate shown before the start)
    pub eta_s: Option<u64>,
    /// `[step, loss]`, oldest first, every `stride`-th step
    pub curve: Vec<(u64, f64)>,
    /// `[step, held-out loss]` at the steps where it was computed
    pub heldout_curve: Vec<(u64, f64)>,
    pub stride: u64,
    /// the newest samples, oldest first
    pub samples: Vec<SampleView>,
    /// a paused or failed run has a checkpoint (or at least its folder) to continue from
    pub can_resume: bool,
    pub error: Option<String>,
    /// set when the run is done: the id of the finished model (`/api/tinytrain/reveal`)
    pub model_id: Option<String>,
    pub params: Option<u64>,
    pub bytes: Option<u64>,
    pub vocab: Option<u64>,
}

/// A child is at work for a run in this state.
pub(crate) fn is_active(status: &str) -> bool {
    matches!(status, "starting" | "preparing" | "training" | "exporting")
}

/// Adds the loss of `step` to the curve. A resumed run goes back to its checkpoint: the points from `step` on are computed again, so
/// they are dropped first. The curve keeps every `stride`-th step; when it is full every other point is dropped and the stride doubles.
pub(crate) fn push_point(curve: &mut Vec<(u64, f64)>, stride: &mut u64, step: u64, loss: f64) {
    if !ts_plant(5) {
        while curve.last().is_some_and(|p| p.0 >= step) {
            curve.pop();
        }
    }
    if !loss.is_finite() || step % (*stride).max(1) != 0 {
        return;
    }
    curve.push((step, loss));
    if curve.len() >= MAX_POINTS && !ts_plant(10) {
        *stride = (*stride).max(1) * 2;
        let s = *stride;
        curve.retain(|p| p.0 % s == 0);
    }
}

pub(crate) struct Job {
    id: String,
    home: PathBuf,
    model_dir: PathBuf,
    /// the job of the child; `resume` is decided for each session
    spec: Spec,
    eval_every: u64,
    text_name: String,
    view: Mutex<View>,
    cancel: AtomicBool,
    intent: AtomicU8,
}

static RUN_SEQ: AtomicU64 = AtomicU64::new(1);
/// The job of each server (a server of the tests has its own port): the last one started; running, paused or finished.
static ACTIVE: Mutex<Vec<(u16, Arc<Job>)>> = Mutex::new(Vec::new());

/// Tests: a new server on a port that an earlier test used starts without the job of that test.
#[cfg(test)]
pub(crate) fn forget_port(port: u16) {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).retain(|(p, _)| *p != port);
}

fn job_of(port: u16) -> Option<Arc<Job>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(p, _)| *p == port).map(|(_, j)| j.clone())
}

/// A training from zero is going on in the server on `port` (a paused one holds no memory and does not count). The other jobs refuse
/// to start meanwhile: this is part of `lora_train_api::other_busy`.
pub fn is_running_on(port: u16) -> bool {
    !ts_plant(12) && job_of(port).is_some_and(|j| is_active(j.status()))
}

/// Puts `job` in the slot of `port` unless the job there is at work. A paused or failed job that was there can no longer be resumed
/// (it is marked stopped) and is returned, so that its folders can be removed. `Err(())` = the slot is taken.
fn claim_slot(port: u16, job: &Arc<Job>) -> Result<Option<Arc<Job>>, ()> {
    let mut g = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let old = g.iter().find(|(p, _)| *p == port).map(|(_, j)| j.clone());
    if let Some(o) = &old {
        let mut v = o.view.lock().unwrap_or_else(|e| e.into_inner());
        if is_active(v.status) && !ts_plant(2) {
            return Err(());
        }
        if v.status == "paused" || v.status == "failed" {
            v.status = "stopped";
            v.can_resume = false;
        }
    }
    g.retain(|(p, _)| *p != port);
    g.push((port, job.clone()));
    Ok(old)
}

impl Job {
    fn edit<R>(&self, f: impl FnOnce(&mut View) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn status(&self) -> &'static str {
        self.edit(|v| v.status)
    }

    fn work(&self) -> &Path {
        &self.spec.work
    }

    /// One line of the child.
    fn apply(&self, u: &Update) {
        self.edit(|v| match u {
            Update::Phase { phase, done, total } => {
                v.phase = *phase;
                v.phase_done = *done;
                v.phase_total = *total;
                v.status = match *phase {
                    "training" => "training",
                    "exporting" => "exporting",
                    _ => "preparing",
                };
            }
            Update::Step(s) => {
                v.status = "training";
                v.phase = "training";
                v.phase_done = 0;
                v.phase_total = 0;
                v.step = s.step;
                v.steps = s.total.max(s.step);
                v.loss = s.loss.is_finite().then_some(s.loss);
                v.tokens_per_s = (s.tokens_per_s.is_finite() && s.tokens_per_s > 0.0).then_some(s.tokens_per_s);
                v.eta_s = (s.eta_s.is_finite() && s.eta_s >= 0.0 && s.step < s.total).then(|| s.eta_s.round() as u64);
                push_point(&mut v.curve, &mut v.stride, s.step, s.loss);
                // the points of a resumed run after its checkpoint are computed again
                while v.heldout_curve.last().is_some_and(|p| p.0 >= s.step) {
                    v.heldout_curve.pop();
                }
                if let Some(h) = s.heldout.filter(|h| h.is_finite()) {
                    v.heldout = Some(h);
                    // the driver repeats its last held-out loss on every step: a point only where it was computed
                    if (s.step % self.eval_every.max(1) == 0 || s.step == s.total) && v.heldout_curve.len() < MAX_POINTS {
                        v.heldout_curve.push((s.step, h));
                    }
                }
            }
            Update::Sample { step, greedy, sampled } => {
                v.samples.retain(|s| s.step < *step);
                v.samples.push(SampleView { step: *step, greedy: greedy.clone(), sampled: sampled.clone() });
                while v.samples.len() > MAX_SAMPLES {
                    v.samples.remove(0);
                }
            }
        });
    }

    /// Removes what an unfinished run leaves: its work folder and the folder of the model. Planted (6): nothing is removed.
    fn discard(&self) {
        if ts_plant(6) {
            return;
        }
        let _ = std::fs::remove_dir_all(self.work());
        let _ = std::fs::remove_dir_all(&self.model_dir);
    }

    fn settle_stopped(&self) {
        self.discard();
        self.edit(|v| {
            v.status = "stopped";
            v.paused_for = None;
            v.can_resume = false;
            v.eta_s = None;
            v.tokens_per_s = None;
        });
    }

    fn settle_paused(&self, step: Option<u64>, why: &'static str) {
        self.edit(|v| {
            v.status = "paused";
            v.paused_for = Some(why);
            v.can_resume = true;
            if let Some(s) = step {
                v.step = s;
            }
            v.eta_s = None;
            v.tokens_per_s = None;
        });
    }

    /// A run that failed keeps its folder when a checkpoint is there (the person may try to continue); otherwise nothing is left.
    fn settle_failed(&self, e: String) {
        let keep = checkpoint_path(self.work()).is_file();
        if !keep {
            self.discard();
        }
        self.edit(|v| {
            v.status = "failed";
            v.error = Some(e);
            v.paused_for = None;
            v.can_resume = keep;
            v.eta_s = None;
            v.tokens_per_s = None;
        });
    }
}

fn view_json(j: &Job) -> Value {
    let mut v = j.view.lock().unwrap_or_else(|e| e.into_inner()).clone();
    v.wanted = if is_active(v.status) {
        match j.intent.load(Ordering::SeqCst) {
            INTENT_PAUSE => Some("pause"),
            INTENT_STOP => Some("stop"),
            _ => None,
        }
    } else {
        None
    };
    serde_json::to_value(&v).unwrap_or(Value::Null)
}

fn failed_text(e: &str) -> String {
    if crate::errcode::code_of(e).is_some() {
        e.to_string()
    } else {
        coded("err_tt_failed", &[e], format!("The training failed: {e}"))
    }
}

/// One session of a job on its own thread: runs the child to its end, then settles the folders and the state. The state is set last.
fn run_job(job: &Job, runner: &dyn Runner, resume: bool) {
    let _work = crate::health::begin("training", ""); // the mark of the flight recorder, without a name
    let mut spec = job.spec.clone();
    spec.resume = resume;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(&spec, &job.cancel, &mut |u: &Update| job.apply(u))));
    let intent = job.intent.load(Ordering::SeqCst);
    match r {
        Ok(Ok(RunEnd::Done(d))) if d.out.is_file() => {
            let file = d.out.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
            let (name, size, seed) = job.edit(|v| (v.name.clone(), v.size.clone(), v.seed));
            let num = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
            let meta = json!({
                "id": job.id, "name": name, "size": size, "file": file, "steps": d.steps, "loss": num(d.loss), "heldout": d.heldout.map(num),
                "params": d.params, "bytes": d.bytes, "vocab": d.vocab, "seed": seed, "text": job.text_name, "created": crate::history::now(),
                "trained_with": "buriti-tinytrain",
            });
            let wrote = serde_json::to_vec(&meta).map_err(|e| e.to_string()).and_then(|b| std::fs::write(job.model_dir.join("meta.json"), b).map_err(|e| e.to_string()));
            match wrote {
                Ok(()) => {
                    let _ = std::fs::remove_dir_all(job.work());
                    job.edit(|v| {
                        v.status = "done";
                        v.step = d.steps;
                        v.steps = v.steps.max(d.steps);
                        if d.loss.is_finite() {
                            v.loss = Some(d.loss);
                        }
                        v.heldout = d.heldout.filter(|h| h.is_finite()).or(v.heldout);
                        v.model_id = Some(job.id.clone());
                        v.params = Some(d.params as u64);
                        v.bytes = Some(d.bytes);
                        v.vocab = Some(d.vocab as u64);
                        v.paused_for = None;
                        v.can_resume = false;
                        v.eta_s = None;
                        v.tokens_per_s = None;
                    });
                }
                Err(e) => {
                    let _ = std::fs::remove_dir_all(job.work());
                    job.settle_failed(coded("err_tt_folder", &[&e], format!("Could not create the folder for the model: {e}")));
                }
            }
        }
        Ok(Ok(RunEnd::Done(_))) => {
            let _ = std::fs::remove_dir_all(job.work());
            job.settle_failed(failed_text("the model file was not written"));
        }
        Ok(Ok(RunEnd::Interrupted { step, reason })) => {
            // planted (4): a pause throws the run away
            if intent == INTENT_STOP || (intent == INTENT_PAUSE && ts_plant(4)) {
                job.settle_stopped();
            } else {
                job.settle_paused(
                    Some(step),
                    match reason {
                        "low memory" => "memory",
                        "time limit" => "time",
                        _ => "user",
                    },
                );
            }
        }
        // a stop that the child did not finish in time (it was killed) is a stop, not a failure
        Ok(Err(_)) if intent == INTENT_STOP => job.settle_stopped(),
        // a pause that the child did not finish in time: the folder of the run is kept; the next session continues the last checkpoint,
        // or starts again when the child was still preparing the text
        Ok(Err(_)) if intent == INTENT_PAUSE && job.work().is_dir() => job.settle_paused(None, "user"),
        Ok(Err(e)) => job.settle_failed(failed_text(&e)),
        Err(_) => job.settle_failed(failed_text("the training stopped unexpectedly")),
    }
}

/// Starts a session of `job` on its own thread. False = the thread could not be started.
fn launch(job: &Arc<Job>, runner: Arc<dyn Runner>, resume: bool) -> bool {
    let j = job.clone();
    std::thread::Builder::new().name("tinytrain-job".into()).spawn(move || run_job(&j, &*runner, resume)).is_ok()
}

// ------------------------------------------------------------------------------------------------ what the screen starts with

/// The sizes with the numbers the screen shows before a start: parameters, the default steps and the ESTIMATE of the time of one
/// step and of the memory on this computer (the arithmetic of `run.rs`, never a measurement). Computed once.
pub(crate) fn sizes_json() -> Value {
    static S: OnceLock<Value> = OnceLock::new();
    S.get_or_init(|| {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        let rows: Vec<Value> = SIZES
            .iter()
            .filter_map(|n| Plan::by_name(n))
            .map(|p| {
                json!({
                    "id": p.name, "params": Layout::new(&p.model).n_params, "vocab": p.vocab_size, "seq": p.seq(), "batch": p.batch,
                    "layers": p.model.n_layer, "hidden": p.model.n_embd, "experts": p.model.n_expert,
                    "steps": p.steps, "seconds_per_step": estimate_seconds(&p, 1, cores), "memory_bytes": estimate_memory(&p.model, p.grad_slots),
                    "sample_every": p.sample_every, "min_bytes": min_text_bytes(&p),
                })
            })
            .collect();
        json!({ "sizes": rows, "cores": cores })
    })
    .clone()
}

/// A text shorter than this can never give one batch of this size (a token is at least one byte).
pub(crate) fn min_text_bytes(p: &Plan) -> u64 {
    (p.batch * p.seq() + 1) as u64
}

/// Free memory in MB; `None` = unknown.
fn free_mb() -> Option<u64> {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let b = crate::memavail::available_bytes(&sys);
    (b > 0).then_some(b >> 20)
}

/// Is there memory for a run that needs `need_mb`, with `keep_mb` left for the rest of the computer? Unknown free memory = yes (the
/// child looks again).
pub(crate) fn memory_ok(need_mb: u64, free: Option<u64>, keep_mb: u64) -> bool {
    free.map_or(true, |f| need_mb + keep_mb <= f)
}

// ------------------------------------------------------------------------------------------------ the request

#[derive(Deserialize, Default, Clone, Debug)]
pub(crate) struct StartBody {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub size: String,
    #[serde(default)]
    pub steps: Option<u64>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub name: String,
}

/// The size and the number of steps of a request (0 steps = the default of the size).
pub(crate) fn plan_of(b: &StartBody) -> Result<(Plan, u64), String> {
    let size = b.size.trim();
    let plan = SIZES.iter().find(|s| **s == size).and_then(|s| Plan::by_name(s)).ok_or_else(|| coded("err_tt_size", &[], "Choose the size: tiny or small."))?;
    let steps = b.steps.unwrap_or(plan.steps);
    if !(1..=MAX_STEPS).contains(&steps) && !ts_plant(7) {
        return Err(coded("err_tt_steps", &[&MAX_STEPS.to_string()], format!("The number of steps must be between 1 and {MAX_STEPS}.")));
    }
    Ok((plan, steps))
}

/// The text file of a request: a local absolute path of a file that is there, is plain text by its name and its first bytes, and
/// is long enough for one batch of this size. Reads the disk: call it from a blocking thread.
pub(crate) fn check_text(file: &str, plan: &Plan) -> Result<PathBuf, String> {
    let file = file.trim();
    if file.is_empty() {
        return Err(coded("err_tt_no_file", &[], "Choose the text file the model will learn from."));
    }
    let p = Path::new(file);
    crate::fsafe::local_abs_path(p)?; // before any file-system call on a path that came from the web
    if !p.is_absolute() || file.contains('\0') || !p.is_file() {
        return Err(coded("err_tt_file", &[&crate::recipes::display_path(p)], format!("The text file was not found: {}", crate::recipes::display_path(p))));
    }
    let len = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Err(coded("err_tt_empty", &[], "The text file is empty."));
    }
    let lower = file.to_ascii_lowercase();
    let mut head = vec![0u8; 4096];
    let n = {
        use std::io::Read;
        std::fs::File::open(p).and_then(|mut f| f.read(&mut head)).unwrap_or(0)
    };
    if (BINARY_EXT.iter().any(|e| lower.ends_with(e)) || head[..n.min(head.len())].contains(&0)) && !ts_plant(11) {
        return Err(coded("err_tt_not_text", &[], "This file is not plain text. Choose a plain text file (for example a .txt file saved as UTF-8); a PDF or a Word document has to be saved as plain text first."));
    }
    let need = min_text_bytes(plan);
    if len < need {
        return Err(coded("err_tt_short", &[&len.to_string(), &need.to_string()], format!("The text is too short for this size: it has {len} bytes and the training needs more than {need}.")));
    }
    Ok(p.to_path_buf())
}

/// Another job uses the computer (the LoRA trainer, a GRPO run, a picture, a video, a comparison, a recipe, a data job, a conversion...).
/// Planted (3): ignored.
fn foreign_busy(st: &Shared) -> bool {
    !ts_plant(3) && others_busy(st)
}

#[cfg(not(test))]
fn others_busy(st: &Shared) -> bool {
    crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) || crate::distill::api::any_running() || st.downloads.imatrix_blocked()
}

/// In the tests only the jobs of THIS server count (the other sources are process-wide state of other tests running at the same
/// time), plus the ports that `TEST_FOREIGN` says have another training.
#[cfg(test)]
fn others_busy(st: &Shared) -> bool {
    TEST_FOREIGN.lock().unwrap_or_else(|e| e.into_inner()).contains(&st.port) || crate::lora_job::is_busy(st.port) || crate::grpo::api::is_running_on(st.port)
}

/// Tests: ports that pretend another training is going on.
#[cfg(test)]
pub(crate) static TEST_FOREIGN: Mutex<Vec<u16>> = Mutex::new(Vec::new());

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let (plan, steps) = plan_of(&b).map_err(bad)?;
    let (file, plan2) = (b.file.clone(), plan.clone());
    let text = tokio::task::spawn_blocking(move || check_text(&file, &plan2)).await.map_err(err500)?.map_err(bad)?;
    // one run at a time, and none while another job uses the computer
    if is_running_on(st.port) && !ts_plant(2) {
        return Err(busy());
    }
    if foreign_busy(&st) {
        return Err(busy_other());
    }
    let need_mb = estimate_memory(&plan.model, plan.grad_slots) >> 20;
    let free = free_mb();
    if !memory_ok(need_mb, free, MIN_FREE_MB) {
        let free = free.unwrap_or(0);
        return Err(bad(coded("err_tt_memory", &[&need_mb.to_string(), &free.to_string()], format!("This size needs about {need_mb} MB of memory and {free} MB are free. Close other programs or choose the smaller size."))));
    }
    let home = st.paths.home.clone();
    let (id, model_dir) = claim_dir(&models_dir(&home), &mut crate::lora_job::new_id).map_err(err500)?;
    let work = work_root(&home).join(&id);
    let out = model_dir.join(model_file_name(&plan.name));
    let name: String = if b.name.trim().is_empty() { format!("{} {}", plan.name, crate::recipes::local_stamp()) } else { b.name.trim().chars().take(80).collect() };
    let seed = b.seed.unwrap_or(1);
    let mut spec = Spec::new(&text, &work, &out, plan.clone());
    spec.steps = steps;
    spec.seed = seed;
    spec.min_free_mb = MIN_FREE_MB;
    spec.threads = st.settings.read().await.threads as usize;
    let job = Arc::new(Job {
        id: id.clone(),
        home: home.clone(),
        model_dir: model_dir.clone(),
        spec,
        eval_every: plan.eval_every,
        text_name: text.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
        view: Mutex::new(View {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "starting",
            phase: "",
            phase_done: 0,
            phase_total: 0,
            wanted: None,
            paused_for: None,
            size: plan.name.clone(),
            file: crate::recipes::display_path(&text),
            name,
            seed,
            step: 0,
            steps,
            loss: None,
            heldout: None,
            tokens_per_s: None,
            eta_s: None,
            curve: Vec::new(),
            heldout_curve: Vec::new(),
            stride: 1,
            samples: Vec::new(),
            can_resume: false,
            error: None,
            model_id: None,
            params: None,
            bytes: None,
            vocab: None,
        }),
        cancel: AtomicBool::new(false),
        intent: AtomicU8::new(INTENT_NONE),
    });
    let old = match claim_slot(st.port, &job) {
        Ok(old) => old,
        Err(()) => {
            let _ = std::fs::remove_dir(&model_dir);
            return Err(busy());
        }
    };
    // what earlier runs left: the folder of a paused or failed run that this start replaces, and the folders of runs that were paused
    // when the program was closed (nothing else is at work here: the slot is ours)
    if let Some(o) = old {
        if !ts_plant(2) {
            let _ = std::fs::remove_dir(&o.model_dir); // only when it is empty: a finished model is never touched
        }
    }
    if !ts_plant(2) {
        let _ = std::fs::remove_dir_all(work_root(&job.home));
    }
    let first = json!({ "run": view_json(&job) });
    if !launch(&job, runner_for(st.port), false) {
        job.settle_failed(failed_text("could not start the training thread"));
        return Err(err500("could not start the training thread"));
    }
    Ok(Json(first))
}

async fn status(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let run = job_of(st.port).map(|j| view_json(&j)).unwrap_or(Value::Null);
    let sizes = sizes_json();
    let home = st.paths.home.clone();
    let list = tokio::task::spawn_blocking(move || list_models(&home)).await.map_err(err500)?;
    Ok(Json(json!({
        "run": run, "sizes": sizes["sizes"], "cores": sizes["cores"], "limits": { "steps": [1, MAX_STEPS] }, "free_mb": free_mb(), "keep_free_mb": MIN_FREE_MB, "models": list,
    })))
}

async fn pause(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let Some(j) = job_of(st.port) else { return Ok(Json(json!({ "run": null }))) };
    // a stop that was already asked for is not turned into a pause
    if is_active(j.status()) && j.intent.compare_exchange(INTENT_NONE, INTENT_PAUSE, Ordering::SeqCst, Ordering::SeqCst).is_ok() && !ts_plant(8) {
        j.cancel.store(true, Ordering::SeqCst);
    }
    Ok(Json(json!({ "run": view_json(&j) })))
}

async fn stop(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let Some(j) = job_of(st.port) else { return Ok(Json(json!({ "run": null }))) };
    // decided under the lock of the state: either a child is at work (it is asked to end) or the run waits (its folders go now)
    let waiting = j.edit(|v| {
        if is_active(v.status) {
            j.intent.store(INTENT_STOP, Ordering::SeqCst);
            if !ts_plant(8) {
                j.cancel.store(true, Ordering::SeqCst);
            }
            false
        } else if v.status == "paused" || (v.status == "failed" && v.can_resume) {
            v.status = "stopped";
            v.paused_for = None;
            v.can_resume = false;
            true
        } else {
            false
        }
    });
    if waiting {
        let j2 = j.clone();
        tokio::task::spawn_blocking(move || j2.discard()).await.map_err(err500)?;
    }
    Ok(Json(json!({ "run": view_json(&j) })))
}

async fn resume(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let nothing = || bad(coded("err_tt_nothing", &[], "There is no paused training to continue."));
    let Some(j) = job_of(st.port) else { return Err(nothing()) };
    if is_active(j.status()) {
        // already at work (a pause that was asked for cannot be taken back: the child was told to end)
        return Ok(Json(json!({ "run": view_json(&j) })));
    }
    if foreign_busy(&st) {
        return Err(busy_other());
    }
    let has_checkpoint = checkpoint_path(j.work()).is_file();
    // taken under the lock of the state, so two requests cannot start two children
    let taken = j.edit(|v| {
        if v.status == "paused" || (v.status == "failed" && v.can_resume) {
            v.status = "starting";
            v.phase = "";
            v.paused_for = None;
            v.error = None;
            true
        } else {
            false
        }
    });
    if !taken {
        return Err(nothing());
    }
    j.intent.store(INTENT_NONE, Ordering::SeqCst);
    j.cancel.store(false, Ordering::SeqCst);
    if !launch(&j, runner_for(st.port), has_checkpoint) {
        j.settle_failed(failed_text("could not start the training thread"));
        return Err(err500("could not start the training thread"));
    }
    Ok(Json(json!({ "run": view_json(&j) })))
}

// ------------------------------------------------------------------------------------------------ the finished models

/// The model file of a finished model, by its id: the folder must be one of ours (the id is 16 hex digits, never a path) and the file
/// named by its `meta.json` must be a plain `.gguf` name inside it. Planted (9): the id is not checked.
pub(crate) fn model_file(home: &Path, id: &str) -> Option<(PathBuf, Value)> {
    if !crate::lora_job::valid_id(id) && !ts_plant(9) {
        return None;
    }
    let dir = models_dir(home).join(id);
    let meta: Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).ok()?).ok()?;
    let name = meta.get("file").and_then(Value::as_str)?;
    if name.is_empty() || name.contains(['/', '\\', '\0', '"']) || name.contains("..") || !name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    let file = dir.join(name);
    file.is_file().then_some((file, meta))
}

/// The finished models, newest first (at most 200): what their `meta.json` says, without any path.
pub(crate) fn list_models(home: &Path) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let Ok(rd) = std::fs::read_dir(models_dir(home)) else { return out };
    for e in rd.filter_map(|e| e.ok()) {
        let id = e.file_name().to_string_lossy().to_string();
        if !crate::lora_job::valid_id(&id) {
            continue;
        }
        let Some((_, meta)) = model_file(home, &id) else { continue };
        let pick = |k: &str| meta.get(k).cloned().unwrap_or(Value::Null);
        out.push(json!({
            "id": id, "name": pick("name"), "size": pick("size"), "steps": pick("steps"), "loss": pick("loss"), "heldout": pick("heldout"),
            "params": pick("params"), "bytes": pick("bytes"), "vocab": pick("vocab"), "text": pick("text"), "created": pick("created"), "file": pick("file"),
        }));
    }
    out.sort_by_key(|v| std::cmp::Reverse(v["created"].as_u64().unwrap_or(0)));
    out.truncate(200);
    out
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let home = st.paths.home.clone();
    let list = tokio::task::spawn_blocking(move || list_models(&home)).await.map_err(err500)?;
    Ok(Json(json!({ "models": list })))
}

#[derive(Deserialize, Default)]
struct IdBody {
    #[serde(default)]
    id: String,
}

async fn reveal(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let gone = || err(StatusCode::NOT_FOUND, coded("err_tt_model_gone", &[], "This model was not found. It may have been deleted."));
    let home = st.paths.home.clone();
    let id = b.id.trim().to_string();
    let found = tokio::task::spawn_blocking(move || model_file(&home, &id)).await.map_err(err500)?;
    let Some((file, _)) = found else { return Err(gone()) };
    let path = file.to_string_lossy().to_string();
    let shown = crate::recipes::reveal_target(Some(path.as_str())).map_err(|_| gone())?;
    crate::recipes::reveal(&shown).map_err(|e| err500(coded("err_tt_reveal", &[&e], format!("Could not open the folder: {e}"))))?;
    Ok(Json(json!({ "ok": true })))
}

#[cfg(test)]
#[path = "api_tests.rs"]
mod api_tests;
