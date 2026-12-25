//! HTTP routes of "make training data from a model" and the real backend. All routes sit behind the session token and the loopback `Host`
//! check like the rest of `/api`, and they are LOOPBACK OWNER ONLY like `/api/compare*`: they live under `/api/compare/distill`, a prefix the
//! network gate (`lan::classify`, `/api/compare`) already lists as owner only, and each handler also refuses a request that came through the gate
//! (`compare::api::owner_only`). A job like this loads models of this computer and runs for hours, so it is not something a network device may start.
//!
//! - `GET  /api/compare/distill/models`   the installed chat models (with the licence the catalog gives), the loaded one, the limits, the last speed
//! - `POST /api/compare/distill/preview`  `{source, file?, chat_ids?, max_prompts?, max_tokens?}` -> how many prompts, a sample, the time ceiling
//! - `POST /api/compare/distill/start`    `{model, source, file?, chat_ids?, out_dir, name?, max_prompts?, max_tokens?, temperature?, licence_ack}`; ONE at a time
//! - `GET  /api/compare/distill/job`      the state of the last job (`{"run": null}` if none), polled by the screen
//! - `POST /api/compare/distill/pause`    pause after the answer in progress; `/resume` goes on; `/cancel` stops (the file keeps what was written)

use std::{
    path::PathBuf,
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
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    estimate_seconds, last_speed, open_output, parse_prompts, prompts_from_chats, read_prompt_file, validate, Params, Prompts, Runner, View, DEFAULT_MAX_TOKENS, DEFAULT_PROMPTS, MAX_CHATS,
    MAX_FILE_BYTES, MAX_PROMPTS, MAX_PROMPT_CHARS, MAX_TOKENS_LIMIT, MIN_FREE_MB, PROMPT_EXTENSIONS,
};
use crate::{
    compare::{
        api::{owner_only, RealBackend},
        Backend, ANSWER_TIMEOUT, LOAD_TIMEOUT,
    },
    errcode::coded,
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/compare/distill/models", get(models))
        .route("/compare/distill/preview", post(preview))
        .route("/compare/distill/start", post(start))
        .route("/compare/distill/job", get(job))
        .route("/compare/distill/pause", post(pause))
        .route("/compare/distill/resume", post(resume))
        .route("/compare/distill/cancel", post(cancel))
        .merge(super::teach_api::routes())
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_distill_busy" | "err_distill_busy_other" | "err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_distill_write") => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::BAD_REQUEST,
    }
}

fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

// ------------------------------------------------------------------------------------------------ the job in progress

struct Active {
    view: Arc<Mutex<View>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    running: AtomicBool,
}

static ACTIVE: Mutex<Option<Arc<Active>>> = Mutex::new(None);

fn active_run() -> Option<Arc<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

struct RunGuard(Arc<Active>);

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.0.running.store(false, Ordering::SeqCst);
    }
}

fn view_json(a: &Active) -> Value {
    let v = a.view.lock().unwrap_or_else(|e| e.into_inner());
    let mut j = serde_json::to_value(&*v).unwrap_or(Value::Null);
    // the person asked for a pause and the answer in progress is not finished yet
    j["pause_requested"] = json!(a.pause.load(Ordering::SeqCst));
    json!({ "run": j })
}

/// Busy while the state says so (a paused job holds the chosen model too, and the put-back at the end moves models).
fn is_busy(a: &Active) -> bool {
    a.running.load(Ordering::SeqCst) && matches!(a.view.lock().unwrap_or_else(|e| e.into_inner()).status, "running" | "paused" | "restoring")
}

/// A job of this module is going on: the comparison, the recipes, the pictures and the LoRA training refuse to start meanwhile (the
/// comparison's `any_running` includes this one, and those jobs already ask it).
pub fn any_running() -> bool {
    active_run().is_some_and(|a| is_busy(&a)) || super::teach_api::heldout_running()
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_distill_busy", &[], "A training-data job is already running. Wait for it to finish or cancel it."))
}

fn busy_other() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_distill_busy_other", &[], "The computer is busy with another job (a chat answer, a picture, a video, a comparison, a recipe or a training). Wait until it ends, then try again."))
}

// ------------------------------------------------------------------------------------------------ helpers

/// Folders the program owns: a result is never written there and a prompt file is never read from there.
fn deny_list(st: &Shared) -> Vec<PathBuf> {
    vec![st.paths.home.canonicalize().unwrap_or_else(|_| st.paths.home.clone())]
}

/// The installed chat models plus the loaded one (which may have been chosen by path).
fn offered(st: &Shared, loaded: Option<&str>) -> Vec<String> {
    let mut v = crate::v1_swap::installed_ids(&st.paths);
    if let Some(l) = loaded {
        if !v.iter().any(|x| x == l) {
            v.push(l.to_string());
            v.sort();
        }
    }
    v
}

/// One model for the screen: its name and, when the catalog has the file, the id and the licence string the licence notices work from.
fn model_json(name: &str) -> Value {
    match crate::catalog::CATALOG.iter().find(|e| e.file.eq_ignore_ascii_case(name)) {
        Some(e) => json!({ "name": name, "id": e.id, "title": e.name, "license": e.license }),
        None => json!({ "name": name, "id": "", "title": name, "license": "" }),
    }
}

fn limits() -> Value {
    json!({
        "max_prompts": MAX_PROMPTS, "default_prompts": DEFAULT_PROMPTS, "max_prompt_chars": MAX_PROMPT_CHARS,
        "default_max_tokens": DEFAULT_MAX_TOKENS, "max_tokens": MAX_TOKENS_LIMIT, "min_free_mb": MIN_FREE_MB,
        "max_file_mb": MAX_FILE_BYTES >> 20, "extensions": PROMPT_EXTENSIONS,
    })
}

async fn loaded_name(st: &Shared) -> Option<String> {
    RealBackend { st: st.clone(), thinking: false }.loaded().await
}

/// The prompts of the chosen source, with the limits applied.
async fn gather(st: &Shared, headers: &HeaderMap, source: &str, file: &str, chat_ids: &[String], max_prompts: Option<usize>, seed: Option<u64>) -> Result<Prompts, ApiErr> {
    let max = max_prompts.unwrap_or(DEFAULT_PROMPTS).clamp(1, MAX_PROMPTS);
    match source.trim() {
        // a task file: prompt, a tab, the expected answer (A55-TEACH); the expected answers are read again by `start`
        "tasks" => {
            let t = super::teach_api::read_tasks(st, file, max, seed).await?;
            Ok(Prompts { list: t.prompts, skipped_long: t.skipped_long, skipped_dupes: t.skipped_dupes, capped: t.capped })
        }
        "file" => {
            if file.trim().is_empty() {
                return Err(fail(coded("err_distill_no_file", &[], "Choose the file with the prompts.")));
            }
            let path = PathBuf::from(file.trim());
            let deny = deny_list(st);
            let text = tokio::task::spawn_blocking(move || read_prompt_file(&path, &deny)).await.map_err(err500)?.map_err(fail)?;
            Ok(parse_prompts(&text, max))
        }
        "chats" => {
            let store = crate::lan::history_store(st, headers);
            let ids: Vec<String> = chat_ids.to_vec();
            let chats = tokio::task::spawn_blocking(move || {
                let ids: Vec<String> = if ids.is_empty() { store.list().into_iter().map(|m| m.id).collect() } else { ids };
                ids.iter().take(MAX_CHATS).filter_map(|id| store.load(id).ok()).collect::<Vec<_>>()
            })
            .await
            .map_err(err500)?;
            Ok(prompts_from_chats(&chats, max))
        }
        _ => Err(fail(coded("err_distill_source", &[], "Choose where the prompts come from: a file or the saved chats."))),
    }
}

// ------------------------------------------------------------------------------------------------ handlers

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let loaded = loaded_name(&st).await;
    let (st2, l2) = (st.clone(), loaded.clone());
    let list = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(err500)?;
    let items: Vec<Value> = list.iter().map(|n| model_json(n)).collect();
    Ok(Json(json!({ "models": items, "loaded": loaded, "limits": limits(), "speed_tok_s": last_speed(), "running": any_running() })))
}

#[derive(Deserialize)]
struct PreviewBody {
    #[serde(default)]
    source: String,
    #[serde(default)]
    file: String,
    #[serde(default)]
    chat_ids: Vec<String>,
    #[serde(default)]
    max_prompts: Option<usize>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

async fn preview(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<PreviewBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let p = gather(&st, &headers, &b.source, &b.file, &b.chat_ids, b.max_prompts, None).await?;
    let max_tokens = b.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(16, MAX_TOKENS_LIMIT);
    let sample: Vec<String> = p.list.iter().take(3).map(|s| s.chars().take(200).collect()).collect();
    Ok(Json(json!({
        "prompts": p.list.len(), "skipped_long": p.skipped_long, "skipped_dupes": p.skipped_dupes, "capped": p.capped, "sample": sample,
        "max_tokens": max_tokens, "speed_tok_s": last_speed(), "estimate_seconds": estimate_seconds(p.list.len(), max_tokens, last_speed()), "estimate_is_ceiling": true,
    })))
}

#[derive(Deserialize)]
struct StartBody {
    #[serde(default)]
    model: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    file: String,
    #[serde(default)]
    chat_ids: Vec<String>,
    #[serde(default)]
    out_dir: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    max_prompts: Option<usize>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    licence_ack: bool,
    /// the filter stage (A55-TEACH): absent and a plain source = the plain data step
    #[serde(default)]
    filter: Option<super::teach_api::FilterBody>,
    /// shuffles a task file before the limit is applied (a seeded sample, the same sample on every run)
    #[serde(default)]
    seed: Option<u64>,
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if any_running() {
        return Err(busy());
    }
    if crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) {
        return Err(busy_other());
    }
    let loaded = loaded_name(&st).await;
    let (st2, l2) = (st.clone(), loaded.clone());
    let installed = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(err500)?;
    let max_n = b.max_prompts.unwrap_or(DEFAULT_PROMPTS).clamp(1, MAX_PROMPTS);
    let prompts = gather(&st, &headers, &b.source, &b.file, &b.chat_ids, b.max_prompts, b.seed).await?;
    // the filter stage and the expected answers (the task file is read a second time: the same text gives the same tasks)
    let tasks = if b.source.trim() == "tasks" { Some(super::teach_api::read_tasks(&st, &b.file, max_n, b.seed).await?) } else { None };
    let rules = if b.filter.is_some() || tasks.is_some() { Some(super::teach_api::rules_of(&b.filter.clone().unwrap_or_default(), tasks.as_ref()).map_err(fail)?) } else { None };
    validate(&b.model, &installed, b.licence_ack, prompts.list.len()).map_err(fail)?;
    if b.out_dir.trim().is_empty() {
        return Err(fail(coded("err_distill_no_folder", &[], "Choose the folder where the training file will be saved.")));
    }
    // the model swap (`compare::Backend::answer`) loads the chosen model for each answer, so nothing has to be loaded now
    let (dir, name, deny, stamp) = (PathBuf::from(b.out_dir.trim()), b.name.clone(), deny_list(&st), crate::recipes::local_stamp());
    let (path, file) = tokio::task::spawn_blocking(move || open_output(&dir, &name, &deny, &stamp)).await.map_err(err500)?.map_err(fail)?;
    let params = Params {
        model: b.model.trim().to_string(),
        prompts: prompts.list,
        max_tokens: b.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(16, MAX_TOKENS_LIMIT),
        temperature: b.temperature.filter(|t| t.is_finite()).unwrap_or(0.5).clamp(0.0, 2.0),
        answer_timeout: ANSWER_TIMEOUT,
        load_timeout: LOAD_TIMEOUT,
        min_free_mb: MIN_FREE_MB,
        poll: Duration::from_millis(300),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let pause = Arc::new(AtomicBool::new(false));
    let wants_think = rules.as_ref().is_some_and(|r| r.require_think);
    let mut runner = Runner::new(params, file, crate::recipes::display_path(&path), cancel.clone(), pause.clone());
    if let Some(r) = rules {
        runner = runner.with_filter(r, tasks.map(|t| t.expected).unwrap_or_default());
    }
    let a = Arc::new(Active { view: runner.view_handle(), cancel, pause, running: AtomicBool::new(true) });
    {
        let mut slot = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        // two starts at the same moment: the second one loses (its empty file is removed)
        if slot.as_ref().is_some_and(|x| is_busy(x)) {
            let _ = std::fs::remove_file(&path);
            return Err(busy());
        }
        *slot = Some(a.clone());
    }
    let first = view_json(&a);
    // a teacher is asked to reason when the filter wants a think block (see `RealBackend::thinking`)
    let be = RealBackend { st: st.clone(), thinking: wants_think };
    // the answers carry the source of this request and the route `distill` in the run log (a spawned task has no request)
    tokio::spawn(crate::runlog::scoped_route("distill", async move {
        let _guard = RunGuard(a);
        let free = || crate::fit::machine_ram(0).1;
        runner.run(&be, &free).await;
    }));
    Ok(Json(first))
}

async fn job(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(match active_run() {
        Some(a) => view_json(&a),
        None => json!({ "run": null }),
    }))
}

async fn pause(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match active_run() {
        Some(a) => {
            if is_busy(&a) {
                a.pause.store(true, Ordering::SeqCst);
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

async fn resume(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match active_run() {
        Some(a) => {
            if is_busy(&a) {
                a.pause.store(false, Ordering::SeqCst);
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}

async fn cancel(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match active_run() {
        Some(a) => {
            if is_busy(&a) {
                a.cancel.store(true, Ordering::SeqCst);
                a.pause.store(false, Ordering::SeqCst);
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}
