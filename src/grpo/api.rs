//! The job and the routes of GRPO (A56-GRPO, DS-4). Every route is LOOPBACK OWNER ONLY (`lan::ROUTE_CLASSES` row `/api/grpo`, and each handler
//! asks `owner` again).
//!
//! - `POST /api/grpo/start`   `{model, file, name?, group_size?, steps?, tasks_per_step?, lr?, temperature?, max_new?, rank?, seed?,
//!   exact_weight?, format_weight?, length_penalty?}` -> `{run: View}`. `file` is a task file (TSV: prompt, a tab, the expected answer; the same
//!   reader as the teaching flow). Refused with a coded error: not the owner (403), bad numbers or a bad file (400), another job (409).
//! - `GET  /api/grpo/status`  -> `{run: View | null, defaults, limits, reward_lines}`
//! - `POST /api/grpo/pause` | `resume` | `cancel` -> `{run: View | null}`
//!
//! The work runs in a CHILD PROCESS (`child.rs`); here only the job state lives. ONE GRPO run at a time (the slot is taken under a lock), and
//! none while another training or heavy job runs. The adapter is written under the person's adapters folder (the one of the LoRA trainer,
//! `adapters/<id>/adapter.gguf` + `meta.json`) in a NEW folder, never over an existing one; a run that is cancelled or fails leaves nothing.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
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
    child::{self, Control, Runner},
    plant56,
    reward::{RewardRule, RewardSpec, Task},
    spec::*,
    update::GrpoConfig,
    RunConfig,
};
use crate::{errcode::coded, server::Shared};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/grpo/start", post(start))
        .route("/grpo/status", get(status))
        .route("/grpo/pause", post(pause))
        .route("/grpo/resume", post(resume))
        .route("/grpo/cancel", post(cancel))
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
    err(StatusCode::CONFLICT, coded("err_grpo_busy", &[], "A GRPO run is already going on. Wait for it to finish or cancel it."))
}

fn busy_other() -> ApiErr {
    err(
        StatusCode::CONFLICT,
        coded("err_grpo_busy_other", &[], "The computer is busy with another job (a chat answer, a picture, a video, a comparison, a recipe, a conversion, a quantization or another training). Wait until it ends, then try again."),
    )
}

/// Training is for the computer that runs Buriti, not for a paired device of the network.
fn owner(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) {
        return Err(err(StatusCode::FORBIDDEN, coded("err_grpo_owner", &[], "Training with rewards can only be started on the computer that runs Buriti.")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the job

/// One row of the table the screen shows: the numbers of one finished step.
#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Row {
    pub step: u64,
    pub mean_reward: f64,
    pub loss: Option<f64>,
    pub mean_kl: Option<f64>,
    pub clip_fraction: Option<f64>,
    pub zero_std_groups: Option<f64>,
}

#[derive(Serialize, Clone, Debug)]
pub struct View {
    pub run: u64,
    /// `loading`, `running`, `paused`, `saving`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    /// why it waits: `user` or `memory`
    pub paused_for: Option<&'static str>,
    /// a pause was asked for and the step in progress is still being finished
    pub pause_requested: bool,
    pub model: String,
    pub file: String,
    pub tasks: usize,
    pub step: u64,
    pub steps: u64,
    pub rows: Vec<Row>,
    pub first_mean: Option<f64>,
    pub last_mean: Option<f64>,
    pub adapter_id: Option<String>,
    pub adapter_name: String,
    pub error: Option<String>,
    pub secs: f64,
    pub eta_s: Option<u64>,
    pub reward_lines: Vec<String>,
    /// the best answer of the last finished step and its score
    pub best: Option<(f64, String)>,
    /// three steps or more, and in every one all the answers of a group had the same score: nothing was learned
    pub no_signal: bool,
}

/// A run whose groups never had two different scores: the update is zero, whatever the number of steps.
pub fn no_signal(rows: &[Row]) -> bool {
    let need = if super::plant56(20) { 1 } else { 3 };
    rows.len() >= need && rows.iter().all(|r| r.zero_std_groups.is_some_and(|z| z >= 1.0))
}

pub struct Job {
    port: u16,
    view: Mutex<View>,
    ctl: Arc<Control>,
    running: AtomicBool,
}

static RUN_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// The job of each server (a server of the tests has its own port): the last one started, running or finished.
static ACTIVE: Mutex<Vec<(u16, Arc<Job>)>> = Mutex::new(Vec::new());

/// Tests: a new server on a port that an earlier test used starts without the job of that test.
#[cfg(test)]
pub(crate) fn forget_port(port: u16) {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).retain(|(p, _)| *p != port);
}

fn job_of(port: u16) -> Option<Arc<Job>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(p, _)| *p == port).map(|(_, j)| j.clone())
}

/// A GRPO run is going on in the server on `port` (the other jobs refuse to start meanwhile: `lora_train_api::other_busy`).
pub fn is_running_on(port: u16) -> bool {
    job_of(port).is_some_and(|j| j.running.load(Ordering::SeqCst))
}

/// Puts `job` in the slot of `port` unless a job there is still running. False = the slot is taken. Planted (A56-GRPO 6): never taken.
fn claim_slot(port: u16, job: &Arc<Job>) -> bool {
    let mut g = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let taken = g.iter().any(|(p, j)| *p == port && j.running.load(Ordering::SeqCst));
    if taken && !plant56(6) {
        return false;
    }
    g.retain(|(p, _)| *p != port);
    g.push((port, job.clone()));
    true
}

impl Job {
    fn edit<R>(&self, f: impl FnOnce(&mut View) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// One progress report of the child.
    fn apply(&self, u: &Update) {
        self.edit(|v| {
            v.status = match u.phase {
                "loading" => "loading",
                "paused" => "paused",
                "saving" => "saving",
                _ => "running",
            };
            v.paused_for = if u.phase == "paused" { u.paused_for } else { None };
            v.steps = u.steps.max(v.steps);
            if u.phase == "running" || u.phase == "saving" {
                v.step = u.step;
            }
            v.secs = u.secs;
            if let Some(m) = u.mean_reward {
                if v.rows.last().map(|r| r.step) != Some(u.step) && v.rows.len() < MAX_STEPS {
                    v.rows.push(Row { step: u.step, mean_reward: m, loss: u.loss, mean_kl: u.mean_kl, clip_fraction: u.clip_fraction, zero_std_groups: u.zero_std_groups });
                }
                if v.first_mean.is_none() {
                    v.first_mean = Some(m);
                }
                v.last_mean = Some(m);
                v.best = u.best.clone();
                v.no_signal = no_signal(&v.rows);
            }
            v.eta_s = (u.step > 0 && v.steps > u.step && u.secs > 0.0).then(|| (u.secs / u.step as f64 * (v.steps - u.step) as f64).round() as u64);
        });
    }
}

fn view_json(j: &Job) -> Value {
    let mut v = j.view.lock().unwrap_or_else(|e| e.into_inner()).clone();
    v.pause_requested = j.ctl.pause.load(Ordering::SeqCst) && matches!(v.status, "running" | "loading");
    serde_json::to_value(&v).unwrap_or(Value::Null)
}

/// What the screen starts with: the safe defaults and the limits (one source: the constants of `spec.rs`).
pub fn defaults_json() -> Value {
    json!({
        "group_size": DEFAULT_GROUP, "steps": DEFAULT_STEPS, "tasks_per_step": DEFAULT_TASKS_PER_STEP, "max_new": DEFAULT_NEW_TOKENS,
        "lr": DEFAULT_LR, "temperature": DEFAULT_TEMP, "rank": DEFAULT_RANK, "exact_weight": 1.0, "format_weight": 0.5, "length_penalty": true,
    })
}

pub fn limits_json() -> Value {
    json!({
        "group_size": [2, MAX_GROUP], "steps": [1, MAX_STEPS], "tasks_per_step": [1, MAX_TASKS_PER_STEP], "max_new": [MIN_NEW_TOKENS, MAX_NEW_TOKENS],
        "lr": [MIN_LR, MAX_LR], "temperature": [MIN_TEMP, MAX_TEMP], "rank": [1, MAX_RANK], "tasks": MAX_TASKS, "min_free_mb": MIN_FREE_MB,
    })
}

// ------------------------------------------------------------------------------------------------ the request

#[derive(Deserialize, Default, Clone, Debug)]
pub struct StartBody {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub group_size: Option<usize>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub tasks_per_step: Option<usize>,
    #[serde(default)]
    pub lr: Option<f64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub max_new: Option<usize>,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub exact_weight: Option<f64>,
    #[serde(default)]
    pub format_weight: Option<f64>,
    #[serde(default)]
    pub length_penalty: Option<bool>,
}

/// The reward of a request: exact answer, format and (optionally) a mild length penalty. `max_new` fixes where the penalty starts (half of the
/// answer budget).
pub fn reward_of(exact: f64, format: f64, length_penalty: bool, max_new: usize) -> RewardSpec {
    let mut rules = vec![RewardRule::ExactAnswer { weight: exact }, RewardRule::Format { weight: format }];
    if length_penalty {
        rules.push(RewardRule::LengthPenalty { free_tokens: (max_new / 2).max(8), per_token: 0.002, max_penalty: 0.5 });
    }
    RewardSpec { rules }
}

/// The numbers of a request, with the safe defaults for what is missing. The whole `Spec` except the paths (the route fills them in).
pub fn spec_of(b: &StartBody, tasks: Vec<Task>) -> Result<Spec, String> {
    let max_new = b.max_new.unwrap_or(DEFAULT_NEW_TOKENS);
    let (exact, format) = (b.exact_weight.unwrap_or(1.0), b.format_weight.unwrap_or(0.5));
    if !(exact.is_finite() && exact > 0.0 && exact <= 10.0) || !(format.is_finite() && (0.0..=10.0).contains(&format)) {
        return Err("the reward weights must be numbers between 0 and 10, and the weight of the right answer above 0".to_string());
    }
    let spec = Spec {
        model_path: PathBuf::new(),
        tasks,
        reward: reward_of(exact, format, b.length_penalty.unwrap_or(true), max_new),
        cfg: RunConfig {
            group_size: b.group_size.unwrap_or(DEFAULT_GROUP),
            temperature: b.temperature.unwrap_or(DEFAULT_TEMP),
            tasks_per_step: b.tasks_per_step.unwrap_or(DEFAULT_TASKS_PER_STEP),
            steps: b.steps.unwrap_or(DEFAULT_STEPS),
            lr: b.lr.unwrap_or(DEFAULT_LR),
            grpo: GrpoConfig::default(),
        },
        max_new,
        rank: b.rank.unwrap_or(DEFAULT_RANK),
        alpha: (b.rank.unwrap_or(DEFAULT_RANK) * 2) as f32,
        seed: b.seed.unwrap_or(1),
        out_dir: PathBuf::new(),
        work_dir: PathBuf::new(),
        ckpt_layers: true,
        threads: 0,
        min_free_mb: MIN_FREE_MB,
    };
    check_limits(&spec)?;
    Ok(spec)
}

/// What is added to a question that does not ask for the form the reward looks for. Without it a model that was never told about the tags scores
/// zero in every answer and learns nothing. The wording was chosen by trying: Qwen 2.5 0.5B wrote the tags in 9 of 12 answers with it, and in 0 to 6 of
/// 12 with five others (the ones that asked for a sentence of thought first were the worst).
pub const FORM: &str = "Finish with the answer inside tags, for example: <answer>5</answer>";

/// The question the model gets: as it was written when it already speaks of the answer tag, else with `FORM` after it.
pub fn asked(prompt: &str) -> String {
    if prompt.contains(super::reward::ANSWER_OPEN) || super::plant56(21) {
        return prompt.to_string();
    }
    format!("{}\n{FORM}", prompt.trim_end())
}

/// The tasks of a task file: the lines that have an expected answer (the reward needs one). The count of the lines without one is returned too.
pub fn tasks_of(t: &crate::distill::filter::Tasks) -> (Vec<Task>, usize) {
    let mut out = Vec::new();
    let mut without = 0usize;
    for (i, p) in t.prompts.iter().enumerate() {
        match t.expected.get(i).and_then(|e| e.as_deref()).map(str::trim).filter(|e| !e.is_empty()) {
            Some(e) => out.push(Task { id: format!("t{}", out.len()), prompt: asked(p), expected: e.to_string() }),
            None => without += 1,
        }
    }
    (out, without)
}

/// Creates a NEW folder `<base>/<id>` with an id from `next_id` (a taken id is skipped, never reused). Planted (A56-GRPO 5): an existing folder
/// is reused (`create_dir_all`), so the adapter that is already there would be overwritten.
pub fn claim_dir(base: &Path, next_id: &mut dyn FnMut() -> String) -> Result<(String, PathBuf), String> {
    let folder_err = |e: &dyn std::fmt::Display| coded("err_grpo_folder", &[&e.to_string()], format!("Could not create the folder for the adapter: {e}"));
    std::fs::create_dir_all(base).map_err(|e| folder_err(&e))?;
    for _ in 0..32 {
        let id = next_id();
        if !crate::lora_job::valid_id(&id) {
            continue;
        }
        let dir = base.join(&id);
        let made = if plant56(5) { std::fs::create_dir_all(&dir) } else { std::fs::create_dir(&dir) };
        match made {
            Ok(()) => return Ok((id, dir)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(folder_err(&e)),
        }
    }
    Err(folder_err(&"too many folders with the same name"))
}

/// Another job uses the computer (the LoRA trainer, a picture, a video, a comparison, a recipe, a data job, a conversion...). Planted
/// (A56-GRPO 8): ignored.
fn foreign_busy(st: &Shared) -> bool {
    !plant56(8) && others_busy(st)
}

#[cfg(not(test))]
fn others_busy(st: &Shared) -> bool {
    crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) || crate::distill::api::any_running() || st.downloads.imatrix_blocked()
}

/// In the tests only the job of THIS server counts (the other sources are process-wide state of other tests running at the same time), plus
/// the ports that `TEST_FOREIGN` says have another training.
#[cfg(test)]
fn others_busy(st: &Shared) -> bool {
    TEST_FOREIGN.lock().unwrap_or_else(|e| e.into_inner()).contains(&st.port) || crate::lora_job::is_busy(st.port)
}

/// Tests: ports that pretend another training is going on.
#[cfg(test)]
pub(crate) static TEST_FOREIGN: Mutex<Vec<u16>> = Mutex::new(Vec::new());

async fn unload_chat(st: &Shared) {
    crate::resident::unload_all(st).await;
    let e = crate::server::active(st).await;
    e.apply_keep_alive(Some(crate::idle::KeepAlive::For(Duration::ZERO))).await;
}

fn model_file(st: &Shared, name: &str) -> Result<PathBuf, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err(coded("err_grpo_no_model", &[], "Choose the model that will be trained."));
    }
    let listed = crate::v1_swap::installed_ids(&st.paths);
    if !name.to_ascii_lowercase().ends_with(".gguf") || !listed.iter().any(|m| m == name) {
        return Err(coded("err_grpo_model", &[name], format!("The model {name} is not installed.")));
    }
    Ok(st.paths.models.join(name))
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let model = model_file(&st, &b.model).map_err(bad)?;
    let runner = child::runner_for(st.port);
    if let Err(why) = runner.supports(&model) {
        return Err(bad(coded("err_lora_arch", &[why], format!("This model cannot be trained here ({why})."))));
    }
    if b.file.trim().is_empty() {
        return Err(bad(coded("err_grpo_no_file", &[], "Choose the task file (one task per line: the question, a tab, the expected answer).")));
    }
    let tasks_read = crate::distill::teach_api::read_tasks(&st, &b.file, MAX_TASKS, b.seed).await.map_err(|(_, e)| bad(e))?;
    let (tasks, without) = tasks_of(&tasks_read);
    if tasks.is_empty() {
        return Err(bad(coded("err_grpo_no_tasks", &[], "The task file has no usable line. Each line needs a question, a tab and the expected answer.")));
    }
    let mut spec = spec_of(&b, tasks).map_err(|e| bad(coded("err_grpo_params", &[&e], format!("These settings are not accepted: {e}."))))?;
    spec.model_path = model.clone();
    spec.threads = st.settings.read().await.threads as usize;
    // one run at a time, and none while another job uses the computer
    if is_running_on(st.port) && !plant56(6) {
        return Err(busy());
    }
    if foreign_busy(&st) {
        return Err(busy_other());
    }
    let stamp = crate::recipes::local_stamp();
    let name: String = if b.name.trim().is_empty() { format!("GRPO {stamp}") } else { b.name.trim().chars().take(80).collect() };
    let (adapter_id, adapter_dir) = claim_dir(&crate::lora_job::adapters_dir(&st.paths.home), &mut crate::lora_job::new_id).map_err(err500)?;
    let work_dir = st.paths.home.join("grpo-work").join(&adapter_id);
    spec.out_dir = adapter_dir.clone();
    spec.work_dir = work_dir.clone();
    let model_name = b.model.trim().to_string();
    let job = Arc::new(Job {
        port: st.port,
        view: Mutex::new(View {
            run: RUN_SEQ.fetch_add(1, Ordering::SeqCst),
            status: "loading",
            paused_for: None,
            pause_requested: false,
            model: model_name.clone(),
            file: crate::recipes::display_path(Path::new(b.file.trim())),
            tasks: spec.tasks.len(),
            step: 0,
            steps: spec.cfg.steps as u64,
            rows: Vec::new(),
            first_mean: None,
            last_mean: None,
            adapter_id: None,
            adapter_name: name.clone(),
            error: None,
            secs: 0.0,
            eta_s: None,
            reward_lines: spec.reward.describe(),
            best: None,
            no_signal: false,
        }),
        ctl: Arc::new(Control::default()),
        running: AtomicBool::new(true),
    });
    if !claim_slot(st.port, &job) {
        let _ = std::fs::remove_dir(&adapter_dir);
        return Err(busy());
    }
    unload_chat(&st).await;
    let first = json!({ "run": view_json(&job), "skipped_without_answer": without });
    let home = st.paths.home.clone();
    let (j2, spec2) = (job.clone(), spec);
    let spawned = std::thread::Builder::new().name("grpo-job".into()).spawn(move || {
        run_job(&j2, &*runner, &spec2, &home, &adapter_id, &name, &model_name);
    });
    if spawned.is_err() {
        job.running.store(false, Ordering::SeqCst);
        job.edit(|v| v.status = "failed");
        let _ = std::fs::remove_dir(&adapter_dir);
        return Err(err500("could not start the training thread"));
    }
    Ok(Json(first))
}

/// The whole job on its own thread: runs the child, then settles the adapter folder and the state. The slot is freed last.
fn run_job(job: &Job, runner: &dyn Runner, spec: &Spec, home: &Path, adapter_id: &str, name: &str, model_name: &str) {
    let _work = crate::health::begin("training", ""); // the mark of the flight recorder, without a name
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runner.run(spec, &job.ctl, &mut |u: &Update| job.apply(u))));
    let cancelled = job.ctl.cancel.load(Ordering::SeqCst);
    let _ = std::fs::remove_dir_all(&spec.work_dir);
    match r {
        Ok(Ok(RunEnd::Done { steps, first_mean, last_mean })) if spec.out_dir.join("adapter.gguf").is_file() => {
            let sha = crate::lora_job::sha256_file(&spec.model_path, &AtomicBool::new(false));
            let meta = json!({
                "id": adapter_id, "name": name, "base_sha256": sha, "base_name": model_name, "created": crate::history::now(),
                "settings": { "rank": spec.rank, "alpha": spec.alpha, "epochs": Value::Null, "steps": steps },
                "examples": spec.tasks.len(), "steps": steps, "loss_train": Value::Null, "loss_valid": Value::Null,
                "trained_with": "buriti-grpo",
                "grpo": { "group_size": spec.cfg.group_size, "temperature": spec.cfg.temperature, "lr": spec.cfg.lr, "tasks_per_step": spec.cfg.tasks_per_step, "max_new": spec.max_new, "first_mean_reward": first_mean, "last_mean_reward": last_mean },
            });
            let wrote = serde_json::to_vec(&meta).map_err(|e| e.to_string()).and_then(|b| std::fs::write(spec.out_dir.join("meta.json"), b).map_err(|e| e.to_string()));
            match wrote {
                Ok(()) => job.edit(|v| {
                    v.status = "done";
                    v.adapter_id = Some(adapter_id.to_string());
                    v.step = steps;
                    v.first_mean = first_mean.or(v.first_mean);
                    v.last_mean = last_mean.or(v.last_mean);
                    v.paused_for = None;
                    v.eta_s = None;
                }),
                Err(e) => fail_job(job, spec, coded("err_grpo_folder", &[&e], format!("Could not write the adapter files: {e}"))),
            }
        }
        Ok(Ok(RunEnd::Done { .. })) => fail_job(job, spec, coded("err_grpo_exists", &[], "The adapter file was not written. Start again.")),
        Ok(Ok(RunEnd::Interrupted { .. })) => {
            let _ = std::fs::remove_dir(&spec.out_dir);
            job.edit(|v| {
                v.status = "cancelled";
                v.paused_for = None;
                v.eta_s = None;
            });
        }
        // a cancel that the child did not finish in time (it was killed) is a cancel, not a failure
        Ok(Err(_)) if cancelled => {
            let _ = std::fs::remove_dir_all(&spec.out_dir);
            job.edit(|v| {
                v.status = "cancelled";
                v.paused_for = None;
                v.eta_s = None;
            });
        }
        Ok(Err(e)) => fail_job(job, spec, if crate::errcode::code_of(&e).is_some() { e } else { coded("err_grpo_failed", &[&e], format!("The training failed: {e}")) }),
        Err(_) => fail_job(job, spec, coded("err_grpo_failed", &["the training stopped unexpectedly"], "The training failed: the training stopped unexpectedly")),
    }
    job.running.store(false, Ordering::SeqCst);
}

fn fail_job(job: &Job, spec: &Spec, e: String) {
    // a failed run leaves no adapter folder behind (only an empty one is removed by `remove_dir`; a folder with files is removed whole: it is ours)
    let _ = std::fs::remove_dir_all(&spec.out_dir);
    job.edit(|v| {
        v.status = "failed";
        v.error = Some(e);
        v.paused_for = None;
        v.eta_s = None;
    });
}

async fn status(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let run = job_of(st.port).map(|j| view_json(&j)).unwrap_or(Value::Null);
    let lines = RewardSpec::arithmetic_default().describe();
    Ok(Json(json!({ "run": run, "defaults": defaults_json(), "limits": limits_json(), "reward_lines": lines, "form": FORM })))
}

async fn pause(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    match job_of(st.port) {
        Some(j) => {
            if j.running.load(Ordering::SeqCst) {
                j.ctl.pause.store(true, Ordering::SeqCst);
            }
            Ok(Json(json!({ "run": view_json(&j) })))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

async fn resume(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    match job_of(st.port) {
        Some(j) => {
            if j.running.load(Ordering::SeqCst) {
                j.ctl.pause.store(false, Ordering::SeqCst);
            }
            Ok(Json(json!({ "run": view_json(&j) })))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

async fn cancel(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    match job_of(st.port) {
        Some(j) => {
            if j.running.load(Ordering::SeqCst) {
                // planted (A56-GRPO 7): the cancel is never passed on
                if !plant56(7) {
                    j.ctl.cancel.store(true, Ordering::SeqCst);
                }
                j.ctl.pause.store(false, Ordering::SeqCst);
            }
            Ok(Json(json!({ "run": view_json(&j) })))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}
