//! HTTP routes of the batch job (P13, a56). Every route sits behind the session token and the loopback `Host` check like the rest of `/api`, and
//! every handler also refuses a request that came through the network gate (`compare::api::owner_only`): the class of `/api/jobs/batch` in
//! `lan::ROUTE_CLASSES` is OWNER, because the job takes a file path, writes a file and keeps the model of this computer busy for hours.
//!
//! - `GET  /api/jobs/batch/models`        the installed chat models, the loaded one, the limits, the width the settings give, the last speed
//! - `POST /api/jobs/batch/preview`       `{prompts? | file?, max_prompts?, max_tokens?, width?}` -> how many prompts, a sample, the time ceiling, the disk floor
//! - `POST /api/jobs/batch`               `{model, prompts? | file?, out_dir, name?, max_prompts?, max_tokens?, temperature?, width?}`; ONE at a time
//! - `GET  /api/jobs/batch`               the state of the last job (`{"run": null}` if none)
//! - `GET  /api/jobs/batch/{id}`          the state of job `id` (404 when it is not the last one)
//! - `POST /api/jobs/batch/{id}/pause`    pause after the window in progress; `/resume` goes on; `/cancel` stops (the file keeps what was written)
//! - `GET  /api/jobs/batch/stream`        which layer-streaming mode runs (`native/layer_stream.rs`): pinned and streamed layers, what it does not do

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    clean_width, collect_inline, estimate_seconds, open_result_file, stream_floor_seconds, validate, Params, Runner, View, DEFAULT_MAX_TOKENS, DEFAULT_WIDTH, MAX_PROMPTS, MAX_TOKENS_LIMIT,
    MAX_WIDTH, MIN_FREE_MB,
};
use crate::{
    compare::{
        api::{owner_only, RealBackend},
        Backend, ANSWER_TIMEOUT, LOAD_TIMEOUT,
    },
    distill::{last_speed, parse_prompts, read_prompt_file, Prompts, DEFAULT_PROMPTS},
    errcode::coded,
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/jobs/batch", post(start).get(current))
        .route("/jobs/batch/models", get(models))
        .route("/jobs/batch/preview", post(preview))
        .route("/jobs/batch/stream", get(stream))
        .route("/jobs/batch/{id}", get(by_id))
        .route("/jobs/batch/{id}/pause", post(pause))
        .route("/jobs/batch/{id}/resume", post(resume))
        .route("/jobs/batch/{id}/cancel", post(cancel))
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_batch_busy" | "err_distill_busy_other" | "err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_batch_unknown") => StatusCode::NOT_FOUND,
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
    j["pause_requested"] = json!(a.pause.load(Ordering::SeqCst));
    json!({ "run": j })
}

fn is_busy(a: &Active) -> bool {
    a.running.load(Ordering::SeqCst) && matches!(a.view.lock().unwrap_or_else(|e| e.into_inner()).status, "running" | "paused" | "restoring")
}

/// A batch job is going on: the comparison, the training-data job, the recipes, the pictures and the LoRA training refuse to start meanwhile
/// (`compare::api::any_running` includes this one).
pub fn any_running() -> bool {
    active_run().is_some_and(|a| is_busy(&a))
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_batch_busy", &[], "A batch job is already running. Wait for it to finish or cancel it."))
}

fn busy_other() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_distill_busy_other", &[], "The computer is busy with another job (a chat answer, a picture, a video, a comparison, a recipe or a training). Wait until it ends, then try again."))
}

fn unknown() -> ApiErr {
    (StatusCode::NOT_FOUND, coded("err_batch_unknown", &[], "There is no batch job with this number."))
}

// ------------------------------------------------------------------------------------------------ helpers

/// Folders the program owns: a result is never written there and a prompt file is never read from there.
fn deny_list(st: &Shared) -> Vec<PathBuf> {
    vec![st.paths.home.canonicalize().unwrap_or_else(|_| st.paths.home.clone())]
}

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

async fn loaded_name(st: &Shared) -> Option<String> {
    RealBackend { st: st.clone(), thinking: false }.loaded().await
}

fn limits() -> Value {
    json!({
        "max_prompts": MAX_PROMPTS, "default_prompts": DEFAULT_PROMPTS, "default_max_tokens": DEFAULT_MAX_TOKENS, "max_tokens": MAX_TOKENS_LIMIT,
        "default_width": DEFAULT_WIDTH, "max_width": MAX_WIDTH, "min_free_mb": MIN_FREE_MB, "extensions": crate::distill::PROMPT_EXTENSIONS,
    })
}

#[derive(Deserialize, Default)]
struct Body {
    #[serde(default)]
    model: String,
    /// the prompts as a list (a prompt may have line breaks)
    #[serde(default)]
    prompts: Vec<String>,
    /// or the path of a text / JSONL file with one prompt per line (chosen with the file browser, read where it is)
    #[serde(default)]
    file: String,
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
    width: Option<usize>,
}

/// The prompts of the request, with the limits applied: a list OR a file, never both, never neither.
async fn gather(st: &Shared, b: &Body) -> Result<Prompts, ApiErr> {
    let max = b.max_prompts.unwrap_or(DEFAULT_PROMPTS).clamp(1, MAX_PROMPTS);
    let has_list = b.prompts.iter().any(|p| !p.trim().is_empty());
    let has_file = !b.file.trim().is_empty();
    if has_list == has_file {
        return Err(fail(coded("err_batch_source", &[], "Give the prompts as a list or as a file with one prompt per line (not both).")));
    }
    if has_list {
        return Ok(collect_inline(&b.prompts, max));
    }
    let path = PathBuf::from(b.file.trim());
    let deny = deny_list(st);
    let text = tokio::task::spawn_blocking(move || read_prompt_file(&path, &deny)).await.map_err(err500)?.map_err(fail)?;
    Ok(parse_prompts(&text, max))
}

async fn width_of(st: &Shared, b: &Body) -> usize {
    let parallel = st.settings.read().await.parallel.clone();
    clean_width(b.width, &parallel)
}

// ------------------------------------------------------------------------------------------------ handlers

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let loaded = loaded_name(&st).await;
    let (st2, l2) = (st.clone(), loaded.clone());
    let list = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(err500)?;
    let items: Vec<Value> = list.iter().map(|n| json!({ "name": n, "title": n })).collect();
    let parallel = st.settings.read().await.parallel.clone();
    Ok(Json(json!({
        "models": items, "loaded": loaded, "limits": limits(), "speed_tok_s": last_speed(), "running": any_running(),
        "width": clean_width(None, &parallel), "stream_layers": st.settings.read().await.stream_layers.clone(),
    })))
}

async fn stream(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(crate::native::model::layer_stream::live_json()))
}

async fn preview(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let p = gather(&st, &b).await?;
    let max_tokens = b.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(16, MAX_TOKENS_LIMIT);
    let width = width_of(&st, &b).await;
    let sample: Vec<String> = p.list.iter().take(3).map(|s| s.chars().take(200).collect()).collect();
    let live = crate::native::model::layer_stream::live_json();
    // arithmetic of the disk floor, only when streaming is on: the least time the reads need at three reference speeds
    let floor = if live["active"].as_bool().unwrap_or(false) {
        let bytes = live["streamed_bytes"].as_u64().unwrap_or(0);
        let at = |mb_s: f64| stream_floor_seconds(bytes, mb_s, p.list.len(), max_tokens, width);
        json!({ "hdd_100_mb_s": at(100.0), "sata_500_mb_s": at(500.0), "nvme_3000_mb_s": at(3000.0) })
    } else {
        Value::Null
    };
    Ok(Json(json!({
        "prompts": p.list.len(), "skipped_long": p.skipped_long, "skipped_dupes": p.skipped_dupes, "capped": p.capped, "sample": sample,
        "max_tokens": max_tokens, "width": width, "speed_tok_s": last_speed(), "estimate_seconds": estimate_seconds(p.list.len(), max_tokens, last_speed()),
        "estimate_is_ceiling": true, "stream": live, "stream_floor_seconds": floor,
    })))
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Body>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if any_running() {
        return Err(busy());
    }
    if crate::compare::api::any_running() || crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) {
        return Err(busy_other());
    }
    let loaded = loaded_name(&st).await;
    let (st2, l2) = (st.clone(), loaded.clone());
    let installed = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(err500)?;
    let prompts = gather(&st, &b).await?;
    validate(&b.model, &installed, prompts.list.len()).map_err(fail)?;
    if b.out_dir.trim().is_empty() {
        return Err(fail(coded("err_batch_no_folder", &[], "Choose the folder where the results file will be saved.")));
    }
    let width = width_of(&st, &b).await;
    let (dir, name, deny, stamp) = (PathBuf::from(b.out_dir.trim()), b.name.clone(), deny_list(&st), crate::recipes::local_stamp());
    let (path, file) = tokio::task::spawn_blocking(move || open_result_file(&dir, &name, &deny, &stamp)).await.map_err(err500)?.map_err(fail)?;
    let params = Params {
        model: b.model.trim().to_string(),
        prompts: prompts.list,
        max_tokens: b.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(16, MAX_TOKENS_LIMIT),
        temperature: b.temperature.filter(|t| t.is_finite()).unwrap_or(0.0).clamp(0.0, 2.0),
        width,
        answer_timeout: ANSWER_TIMEOUT,
        load_timeout: LOAD_TIMEOUT,
        min_free_mb: MIN_FREE_MB,
        poll: Duration::from_millis(300),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let pause = Arc::new(AtomicBool::new(false));
    let mut runner = Runner::new(params, file, crate::recipes::display_path(&path), cancel.clone(), pause.clone());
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
    let be = RealBackend { st: st.clone(), thinking: false };
    tokio::spawn(crate::runlog::scoped_route("batch", async move {
        let _guard = RunGuard(a);
        let free = || crate::fit::machine_ram(0).1;
        runner.run(&be, &free).await;
    }));
    Ok(Json(first))
}

async fn current(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(match active_run() {
        Some(a) => view_json(&a),
        None => json!({ "run": null }),
    }))
}

/// The job with this number, if it is the last one.
fn find(id: u64) -> Result<Arc<Active>, ApiErr> {
    match active_run() {
        Some(a) if a.view.lock().unwrap_or_else(|e| e.into_inner()).id == id => Ok(a),
        _ => Err(unknown()),
    }
}

async fn by_id(headers: HeaderMap, Path(id): Path<u64>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let run = find(id)?;
    Ok(Json(view_json(&run)))
}

async fn pause(headers: HeaderMap, Path(id): Path<u64>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let a = find(id)?;
    if is_busy(&a) {
        a.pause.store(true, Ordering::SeqCst);
    }
    Ok(Json(view_json(&a)))
}

async fn resume(headers: HeaderMap, Path(id): Path<u64>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let a = find(id)?;
    if is_busy(&a) {
        a.pause.store(false, Ordering::SeqCst);
    }
    Ok(Json(view_json(&a)))
}

async fn cancel(headers: HeaderMap, Path(id): Path<u64>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let a = find(id)?;
    if is_busy(&a) {
        a.cancel.store(true, Ordering::SeqCst);
        a.pause.store(false, Ordering::SeqCst);
    }
    Ok(Json(view_json(&a)))
}
