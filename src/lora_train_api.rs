//! HTTP routes of the LoRA TRAINER (A24-LORAP1; the contract of the round, written with the screen `web/lora.js`). The routes of the adapters that are
//! already in use by the chat stay in `lora_api.rs`. Everything here is OWNER ONLY (`lan.rs::classify` lists the paths): a training
//! takes the whole computer for hours and reads the person's conversations.
//!
//! * `GET  /api/lora/models`               installed models, `ok` or greyed with the reason (dense Llama, Mistral, Qwen2, Qwen3,
//!   Gemma 3, Phi-3, Phi-4-mini, Granite 4.2 and SmolLM3 only; `product::SUPPORTED`)
//! * `POST /api/lora/data/preview`         `{kind: jsonl|csv|text|chats, name, text?, ids?, all?}` -> the data set held in memory for the start
//! * `POST /api/lora/estimate`             `{model, data_id, mode, advanced?}` -> time, memory, verdict, the settings that will be used
//! * `POST /api/lora/train/start`          `{model, data_id, mode, advanced?, name}` -> `{job}`; one at a time, the chat model is unloaded
//! * `GET  /api/lora/train/status`         state, step, loss curve, speed, ETA
//! * `POST /api/lora/train/pause|resume|stop`   (resume also takes `{checkpoint_id}` after a restart)
//! * `GET  /api/lora/checkpoints`, `POST /api/lora/checkpoints/delete {checkpoint_id}`
//! * `GET  /api/lora/adapters`, `POST /api/lora/adapters/delete {id}`, `GET /api/lora/adapters/export?id=&format=gguf|peft`,
//!   `POST /api/lora/adapters/use {id|null}`
//! * `POST /api/lora/compare {id, prompt}`  the same prompt to the base model and to the adapted one (greedy, short)
//!
//! Errors: status plus a coded body `{code, args, en, error}` (`error` repeats `en`; the page translates by `code`).

use std::{path::PathBuf, sync::Arc, time::Duration};

use axum::{
    extract::{DefaultBodyLimit, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    config::LoraEntry,
    lora_data::{self, Caps},
    lora_job::{self as job, jerr, Advanced, JobErr, Launch, Trainer},
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/lora/models", get(models))
        .route("/lora/data/preview", post(preview).layer(DefaultBodyLimit::max(lora_data::MAX_DATA_BYTES + (2 << 20))))
        .route("/lora/estimate", post(estimate))
        .route("/lora/train/start", post(start))
        .route("/lora/train/status", get(status))
        .route("/lora/train/pause", post(pause))
        .route("/lora/train/resume", post(resume))
        .route("/lora/train/stop", post(stop))
        .route("/lora/checkpoints", get(checkpoints))
        .route("/lora/checkpoints/delete", post(checkpoint_delete))
        .route("/lora/adapters", get(adapters))
        .route("/lora/adapters/delete", post(adapter_delete))
        .route("/lora/adapters/export", get(adapter_export))
        .route("/lora/adapters/use", post(adapter_use))
        .route("/lora/compare", post(compare))
}

/// The paths of this file for `lan.rs::classify` (owner only, never from the network). Since 0.8.7 (owner decision 2026-12-19) the older
/// routes of the adapters in use (`GET /api/lora` and `add`, `remove`, `scale`, `validate`) are owner-only too: they change what the model loads.
pub fn is_owner_path(path: &str) -> bool {
    if job::plant(31) {
        return false;
    }
    const EXACT: [&str; 9] = ["/api/lora/models", "/api/lora/estimate", "/api/lora/compare", "/api/lora/checkpoints", "/api/lora", "/api/lora/add", "/api/lora/remove", "/api/lora/scale", "/api/lora/validate"];
    EXACT.contains(&path) || path.starts_with("/api/lora/train/") || path.starts_with("/api/lora/data/") || path.starts_with("/api/lora/checkpoints/") || path == "/api/lora/adapters" || path == "/api/lora/join" || path.starts_with("/api/lora/join/") || path.starts_with("/api/lora/adapters/")
}

// ------------------------------------------------------------------------------------------------ errors

pub(crate) fn fail(e: JobErr) -> ApiErr {
    let status = StatusCode::from_u16(e.status).unwrap_or(StatusCode::BAD_REQUEST);
    let mut v: Value = serde_json::from_str(&crate::errcode::coded_owned(e.code, e.args, &e.en)).unwrap_or(Value::Null);
    if !job::plant(36) {
        v["error"] = json!(e.en);
    }
    (status, v.to_string())
}

fn bad(code: &'static str, en: &str) -> ApiErr {
    fail(jerr(400, code, vec![], en))
}

fn join_err(e: tokio::task::JoinError) -> ApiErr {
    join_err_for("train", e)
}

/// What the failed operation was, so the message does not say "training" for a comparison, a data check or an export (A34-MEM-2).
/// `kind`: "train" | "inspect" | "compare" | "export" | "join". Returns (code, English text) for the plain text `e`.
pub(crate) fn failed_for(kind: &str, e: &str) -> (&'static str, String) {
    // planted (BURITI_PLANT_A34_MEM=4, tests only): every operation says "Training failed"
    let kind = if cfg!(test) && std::env::var("BURITI_PLANT_A34_MEM").is_ok_and(|v| v == "4") { "train" } else { kind };
    match kind {
        "inspect" => ("err_lora_inspect_failed", format!("Checking the data failed: {e}")),
        "compare" => ("err_lora_compare_failed", format!("The comparison failed: {e}")),
        "join" => ("err_lora_join_failed", format!("Joining failed: {e}")),
        "export" => ("err_lora_export_failed", format!("Exporting the adapter failed: {e}")),
        _ => ("err_lora_failed", format!("Training failed: {e}")),
    }
}

pub(crate) fn join_err_for(kind: &str, e: tokio::task::JoinError) -> ApiErr {
    let (code, en) = failed_for(kind, &e.to_string());
    fail(jerr(500, code, vec![e.to_string()], en))
}

pub(crate) fn owner(headers: &HeaderMap) -> Result<(), ApiErr> {
    crate::compare::api::owner_only(headers)
}

// ------------------------------------------------------------------------------------------------ helpers

pub(crate) fn trainer(st: &Shared) -> Arc<dyn Trainer> {
    job::trainer_for(st.port)
}

/// Does another job use the computer (a picture, a video, a comparison, a recipe, a chat answer in progress)?
pub fn other_busy(port: u16) -> bool {
    if job::plant(32) {
        return false;
    }
    crate::imagegen::api::is_busy(port)
        || crate::videogen::api::is_busy(port)
        || crate::compare::images::any_running_on(port)
        || crate::compare::video::any_running_on(port)
        || crate::compare::api::any_running()
        || crate::recipes::api::any_running()
        || crate::grpo::api::is_running_on(port)
        || crate::tinytrain::api::is_running_on(port)
        || crate::idle::requests_in_progress() > 0
}

fn busy_err() -> JobErr {
    jerr(409, "err_lora_busy_other", vec![], "The computer is busy with a chat answer, a picture, a video or a comparison. Wait until it ends, then try again.")
}

/// The path of an installed model by its file name.
pub(crate) fn model_path(st: &Shared, name: &str) -> Result<PathBuf, JobErr> {
    let name = name.trim();
    let listed = crate::v1_swap::installed_ids(&st.paths);
    if name.is_empty() || !name.to_ascii_lowercase().ends_with(".gguf") || !listed.iter().any(|m| m == name) {
        return Err(jerr(404, "err_lora_model_missing", vec![name.to_string()], format!("The model {name} is not installed.")));
    }
    Ok(st.paths.models.join(name))
}

fn dataset(st: &Shared, id: &str) -> Result<Arc<job::Dataset>, JobErr> {
    job::find_dataset(st.port, id).ok_or_else(|| jerr(404, "err_lora_data_gone", vec![], "The data was not found (the app may have been restarted). Choose the data again."))
}

#[derive(Deserialize)]
struct RunBody {
    #[serde(default)]
    model: String,
    #[serde(default)]
    data_id: String,
    #[serde(default)]
    mode: String,
    #[serde(default)]
    advanced: Option<Value>,
    #[serde(default)]
    name: String,
}

fn params_of(b: &RunBody) -> Result<job::Params, JobErr> {
    let adv = b.advanced.as_ref().map(Advanced::from_json).unwrap_or_default();
    job::GPU_REQUESTED.store(adv.gpu, std::sync::atomic::Ordering::Relaxed);
    job::params_for(if b.mode.is_empty() { "balanced" } else { &b.mode }, &adv)
}

fn warnings_json(w: &[lora_data::Warning]) -> Vec<Value> {
    w.iter().map(|x| x.to_json()).collect()
}

/// RAM that unloading the chat model gives back (0 when none is loaded).
async fn loaded_release_mb(st: &Shared) -> u64 {
    crate::resident::held_mb(st) + primary_release_mb(st).await
}

async fn primary_release_mb(st: &Shared) -> u64 {
    let s = st.settings.read().await.clone();
    if !s.has_model() {
        return 0;
    }
    let ready = matches!(crate::server::active(st).await.status().await.state, "ready" | "starting");
    if !ready {
        return 0;
    }
    s.model_file(&st.paths).ok().map(|p| crate::fit::weights_bytes_of(&p) >> 20).unwrap_or(0)
}

/// Unloads the chat model (the trainer opens its own copy of the weights from the file). The chat reloads it on the next request.
async fn unload_chat(st: &Shared) {
    crate::resident::unload_all(st).await;
    let e = crate::server::active(st).await;
    e.apply_keep_alive(Some(crate::idle::KeepAlive::For(Duration::ZERO))).await;
}

/// The checks every job of this module starts with (owner, one at a time, nothing else running).
pub(crate) fn may_start(st: &Shared) -> Result<(), JobErr> {
    if crate::lora_join::is_running(st.port) {
        return Err(crate::lora_join::err_busy());
    }
    if !job::plant(23) && job::is_busy(st.port) {
        return Err(job::err_busy());
    }
    if other_busy(st.port) {
        return Err(busy_err());
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ models

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let tr = trainer(&st);
    let paths = st.paths.clone();
    let list = tokio::task::spawn_blocking(move || {
        crate::v1_swap::installed_ids(&paths)
            .into_iter()
            .filter(|n| n.to_ascii_lowercase().ends_with(".gguf"))
            .map(|n| {
                let p = paths.models.join(&n);
                let size = crate::fit::weights_bytes_of(&p);
                match tr.supports(&p) {
                    Ok(arch) => json!({ "id": n, "name": n, "ok": true, "arch": arch, "size_bytes": size }),
                    Err(k) => json!({ "id": n, "name": n, "ok": false, "why_key": k, "size_bytes": size }),
                }
            })
            .collect::<Vec<Value>>()
    })
    .await
    .map_err(join_err)?;
    Ok(Json(Value::Array(list)))
}

// ------------------------------------------------------------------------------------------------ data

#[derive(Deserialize)]
struct PreviewBody {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    text: Option<String>,
    /// for `chats`: the ids of the conversations. A request that names none is refused unless it says `all`: until 0.9.6 it meant all of
    /// them, and a page that sent the list under another name trained on the chats the person had left out.
    #[serde(default)]
    ids: Option<Vec<String>>,
    #[serde(default)]
    all: bool,
}

const MAX_CHATS: usize = 5000;

async fn preview(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<PreviewBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let kind = b.kind.trim().to_ascii_lowercase();
    let res = if kind == "chats" {
        let store = crate::lan::history_store(&st, &headers);
        let ids: Vec<String> = match (&b.ids, &b.text) {
            (Some(v), _) => v.clone(),
            (None, Some(t)) if !t.trim().is_empty() => t.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()).map(str::to_string).collect(),
            _ if b.all => store.list().into_iter().map(|m| m.id).collect(),
            _ => return Err(bad("err_lora_data_empty", "No conversation was chosen for the training.")),
        };
        tokio::task::spawn_blocking(move || {
            let chats: Vec<crate::history::Chat> = ids.iter().take(MAX_CHATS).filter_map(|id| store.load(id).ok()).collect();
            lora_data::from_chats(&chats, &Caps::default())
        })
        .await
        .map_err(join_err)?
    } else {
        let text = b.text.unwrap_or_default();
        if text.trim().is_empty() {
            return Err(bad("err_lora_data_empty", "No usable examples were found in this data. Each example needs a question and an answer."));
        }
        let k = kind.clone();
        tokio::task::spawn_blocking(move || lora_data::parse(&k, &text, &Caps::default())).await.map_err(join_err)?
    };
    let parsed = res.map_err(|e| fail(e.into()))?;
    let n = parsed.examples.len();
    let valid = lora_data::valid_count(n);
    let tokens: usize = parsed.examples.iter().map(|e| e.approx_tokens()).sum();
    let name: String = b.name.trim().chars().take(80).collect();
    let id = job::new_id();
    let sample = lora_data::sample(&parsed.examples, 5);
    let warnings = warnings_json(&parsed.warnings);
    job::store_dataset(st.port, job::Dataset { id: id.clone(), name, kind, examples: parsed.examples, warnings: parsed.warnings, chars: parsed.chars });
    Ok(Json(json!({ "data_id": id, "examples": n, "tokens": tokens, "tokens_estimated": true, "train": n - valid, "valid": valid, "sample": sample, "warnings": warnings })))
}

// ------------------------------------------------------------------------------------------------ estimate

async fn estimate(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let params = params_of(&b).map_err(fail)?;
    let path = model_path(&st, &b.model).map_err(fail)?;
    let ds = dataset(&st, &b.data_id).map_err(fail)?;
    let tr = trainer(&st);
    let release = loaded_release_mb(&st).await;
    let p2 = params.clone();
    let ds2 = ds.clone();
    let ins = tokio::task::spawn_blocking(move || tr.inspect(&path, &ds2.examples, &p2, 1200)).await.map_err(|e| join_err_for("inspect", e))?.map_err(|e| fail(coded_in_for("inspect", &e)))?;
    let (total, avail) = crate::fit::machine_ram(release);
    let e = job::estimate(&ins, &params, 0.1, total, avail);
    let mut warnings = warnings_json(&ds.warnings);
    if ins.cut > 0 {
        warnings.push(json!({ "code": "too_long", "text_key": "lora_warn_toolong", "vars": { "n": ins.cut, "ctx": params.ctx } }));
    }
    if ins.skipped > 0 {
        warnings.push(json!({ "code": "no_answer_in_ctx", "text_key": "lora_warn_noanswer", "vars": { "n": ins.skipped } }));
    }
    let mut out = json!({
        "seconds": e.seconds, "mem_mb": e.mem_mb, "free_mb": e.free_mb, "estimate": true,
        "verdict": { "level": e.level, "text_key": e.text_key, "vars": e.vars },
        "settings": job::params_json(&params), "ckpt_layers": e.ckpt_layers, "examples": ins.examples, "tokens": ins.tokens,
        "counted_pct": e.counted_pct, "warnings": warnings, "calibration": "115 ms per position at a 21% counted share on a 4-thread laptop (one measured run)",
    });
    if let Some(c) = e.ctx_proposal {
        out["ctx_proposal"] = json!(c);
    }
    Ok(Json(out))
}

// ------------------------------------------------------------------------------------------------ training

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    may_start(&st).map_err(fail)?;
    let params = params_of(&b).map_err(fail)?;
    let name: String = b.name.trim().chars().take(80).collect();
    if name.is_empty() {
        return Err(bad("err_lora_name", "Give the adapter a name."));
    }
    let path = model_path(&st, &b.model).map_err(fail)?;
    let ds = dataset(&st, &b.data_id).map_err(fail)?;
    let tr = trainer(&st);
    let release = loaded_release_mb(&st).await;
    let (p2, ds2, path2) = (params.clone(), ds.clone(), path.clone());
    let tr2 = tr.clone();
    let ins = tokio::task::spawn_blocking(move || tr2.inspect(&path2, &ds2.examples, &p2, 1200)).await.map_err(|e| join_err_for("inspect", e))?.map_err(|e| fail(coded_in_for("inspect", &e)))?;
    let (total, avail) = crate::fit::machine_ram(release);
    let est = job::estimate(&ins, &params, 0.1, total, avail);
    if est.level == "no" {
        let (need, free) = (crate::fit::fmt_mb(est.mem_mb as f64), crate::fit::fmt_mb(est.free_mb as f64));
        return Err(fail(jerr(400, "err_lora_nofit", vec![need.clone(), free.clone()], format!("This training needs about {need} of memory and {free} are free. Close other programs, choose a smaller model or a shorter context."))));
    }
    // a second request that got here while the first one was registering
    may_start(&st).map_err(fail)?;
    unload_chat(&st).await;
    let (train, valid) = job::split(&ds, params.seed);
    let l = Launch { name, model: b.model.trim().to_string(), model_path: path, params, ckpt_layers: est.ckpt_layers, mem_mb: est.mem_mb, train, valid, base_sha: None };
    let j = job::launch(st.port, &st.paths.home, tr, l).map_err(fail)?;
    Ok(Json(json!({ "job": j.id })))
}

async fn status(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    Ok(Json(match job::current(st.port) {
        Some(j) => j.status_json(),
        None => job::idle_status(&st.paths.home),
    }))
}

async fn pause(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    job::pause(st.port).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

async fn stop(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    job::stop(st.port).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize, Default)]
struct ResumeBody {
    #[serde(default)]
    checkpoint_id: Option<String>,
}

async fn resume(State(st): State<Shared>, headers: HeaderMap, body: Option<Json<ResumeBody>>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    may_start(&st).map_err(fail)?;
    let tr = trainer(&st);
    let b = body.map(|Json(b)| b).unwrap_or_default();
    unload_chat(&st).await;
    let j = match b.checkpoint_id.filter(|c| !c.is_empty()) {
        Some(id) => {
            let st2 = st.clone();
            let resolve = move |name: &str| model_path(&st2, name).ok();
            job::resume_checkpoint(st.port, &st.paths.home, &id, &resolve, tr).map_err(fail)?
        }
        None => job::resume_paused(st.port, tr).map_err(fail)?,
    };
    Ok(Json(json!({ "job": j.id })))
}

pub(crate) fn coded_in(e: &str) -> JobErr {
    coded_in_for("train", e)
}

/// `coded_in` for an operation that is not a training: a text without a code, or with a code this route does not know, keeps the
/// wording of `kind` (see `failed_for`).
pub(crate) fn coded_in_for(kind: &str, e: &str) -> JobErr {
    match crate::errcode::parse(e) {
        Some((code, args, en)) => {
            // `code` of a coded error from the trainer: keep it (the leak of a `&'static str` is avoided by mapping known codes)
            let mut remapped = false;
            let code: &'static str = match code.as_str() {
                "err_lora_arch" => "err_lora_arch",
                "err_lora_no_answers" => "err_lora_no_answers",
                "err_lora_ctx_rope" => "err_lora_ctx_rope",
                "err_lora_compare_crashed" => "err_lora_compare_crashed",
                "err_lora_inspect_crashed" => "err_lora_inspect_crashed",
                "err_lora_tools_family" => "err_lora_tools_family",
                "err_lora_tools_render" => "err_lora_tools_render",
                _ => {
                    remapped = true;
                    failed_for(kind, "").0
                }
            };
            // the text of a code this route does not know can name another operation ("the training process stopped"): a comparison,
            // a data check or an export says its own words (D424); training keeps the text it came with
            let en = if remapped && kind != "train" { failed_for(kind, args.first().map(String::as_str).unwrap_or(&en)).1 } else { en };
            jerr(400, code, args, en)
        }
        None => {
            let (code, en) = failed_for(kind, e);
            jerr(400, code, vec![e.to_string()], en)
        }
    }
}

async fn checkpoints(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let home = st.paths.home.clone();
    let list = tokio::task::spawn_blocking(move || job::list_checkpoints(&home)).await.map_err(join_err)?;
    Ok(Json(Value::Array(list)))
}

#[derive(Deserialize)]
struct CkBody {
    #[serde(default)]
    checkpoint_id: String,
}

async fn checkpoint_delete(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<CkBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    job::delete_checkpoint(st.port, &st.paths.home, &b.checkpoint_id).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

// ------------------------------------------------------------------------------------------------ adapters

pub(crate) fn path_str(p: &std::path::Path) -> String {
    p.display().to_string()
}

fn same_path(a: &str, b: &str) -> bool {
    if cfg!(windows) {
        a.eq_ignore_ascii_case(b)
    } else {
        a == b
    }
}

async fn adapters(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let home = st.paths.home.clone();
    let models = crate::v1_swap::installed_ids(&st.paths);
    let used: Vec<String> = st.settings.read().await.lora.iter().map(|e| e.path.clone()).collect();
    let list = tokio::task::spawn_blocking(move || {
        job::list_adapters(&home)
            .into_iter()
            .map(|mut m| {
                let id = m["id"].as_str().unwrap_or("").to_string();
                let file = job::adapter_file(&home, &id).map(|p| path_str(&p)).unwrap_or_default();
                m["active"] = json!(!file.is_empty() && used.iter().any(|u| same_path(u, &file)));
                m["base_installed"] = json!(m["base_name"].as_str().is_some_and(|n| models.iter().any(|x| x == n)));
                m
            })
            .collect::<Vec<Value>>()
    })
    .await
    .map_err(join_err)?;
    Ok(Json(Value::Array(list)))
}

#[derive(Deserialize)]
struct IdBody {
    #[serde(default)]
    id: Option<String>,
}

/// Takes the trained adapters out of the list of the settings (the person's own adapters stay) and puts `add` in.
pub(crate) async fn set_active(st: &Shared, add: Option<String>) -> Result<Value, ApiErr> {
    let s = st.settings.read().await.clone();
    let dir = job::adapters_dir(&st.paths.home);
    let mut list: Vec<LoraEntry> = s.lora.iter().filter(|e| !std::path::Path::new(&e.path).starts_with(&dir)).cloned().collect();
    if let Some(p) = add {
        list.push(LoraEntry { path: p, scale: 1.0 });
    }
    let Json(v) = crate::lora_api::commit(st.clone(), list, json!({})).await?;
    Ok(v)
}

async fn adapter_use(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let add = match b.id.filter(|i| !i.is_empty()) {
        None => None,
        Some(id) => {
            let file = job::adapter_file(&st.paths.home, &id).ok_or_else(|| fail(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist.")))?;
            let path = path_str(&file);
            // the adapter must fit the model that is selected now: the reason comes back as it does in the adapters card
            let s = crate::fallback::effective(&st.engines, &*st.settings.read().await);
            let (paths, p2) = (st.paths.clone(), path.clone());
            // an adapter of another base model is told as that, not as the first tensor that does not fit
            let base = job::adapter_meta(&st.paths.home, &id).and_then(|m| m["base_name"].as_str().map(str::to_string));
            let selected = std::path::Path::new(&s.model_path).file_name().map(|n| n.to_string_lossy().into_owned());
            let other_base = base.is_some() && base != selected;
            tokio::task::spawn_blocking(move || crate::lora_api::check(&s, &paths, &p2)).await.map_err(join_err)?.map_err(|e| {
                let e = if other_base { crate::errcode::coded("err_teach_adapter_base", &[], "This adapter was trained on another model. Choose the model it was trained on.") } else { e };
                (StatusCode::BAD_REQUEST, e)
            })?;
            Some(path)
        }
    };
    Ok(Json(set_active(&st, add).await?))
}

async fn adapter_delete(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<IdBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let id = b.id.unwrap_or_default();
    let file = job::adapter_file(&st.paths.home, &id).ok_or_else(|| fail(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist.")))?;
    let file = path_str(&file);
    if st.settings.read().await.lora.iter().any(|e| same_path(&e.path, &file)) {
        set_active(&st, None).await?;
    }
    job::delete_adapter(&st.paths.home, &id).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct ExportQuery {
    #[serde(default)]
    id: String,
    #[serde(default)]
    format: String,
}

/// A file name for the download: letters, digits, dash and underscore of the adapter's name.
pub(crate) fn slug(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' }).collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "adapter".to_string()
    } else {
        s.chars().take(60).collect()
    }
}

async fn adapter_export(State(st): State<Shared>, headers: HeaderMap, Query(q): Query<ExportQuery>) -> Result<Response, ApiErr> {
    owner(&headers)?;
    let file = job::adapter_file(&st.paths.home, &q.id).ok_or_else(|| fail(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist.")))?;
    let meta = job::adapter_meta(&st.paths.home, &q.id).unwrap_or(Value::Null);
    let base = slug(meta["name"].as_str().unwrap_or("adapter"));
    let (bytes, ctype, fname) = match q.format.as_str() {
        "gguf" => {
            let f = file.clone();
            let bytes = tokio::task::spawn_blocking(move || std::fs::read(f)).await.map_err(join_err)?.map_err(|e| fail(jerr(500, "err_lora_io", vec![e.to_string()], format!("Could not read the adapter: {e}"))))?;
            (bytes, "application/octet-stream", format!("{base}.gguf"))
        }
        "peft" => {
            let model = meta["base_name"].as_str().unwrap_or("").to_string();
            let mp = model_path(&st, &model).map_err(fail)?;
            let tr = trainer(&st);
            let f = file.clone();
            let bytes = tokio::task::spawn_blocking(move || tr.export_peft(&f, &mp)).await.map_err(|e| join_err_for("export", e))?.map_err(|e| fail(coded_in_for("export", &e)))?;
            (bytes, "application/zip", format!("{base}-peft.zip"))
        }
        _ => return Err(bad("err_lora_format", "The format must be gguf or peft.")),
    };
    Ok(([(header::CONTENT_TYPE, ctype.to_string()), (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{fname}\""))], bytes).into_response())
}

// ------------------------------------------------------------------------------------------------ compare

#[derive(Deserialize)]
struct CompareBody {
    #[serde(default)]
    id: String,
    #[serde(default)]
    prompt: String,
}

const PROMPT_MAX: usize = 2000;

async fn compare(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<CompareBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let prompt = b.prompt.trim().to_string();
    if prompt.is_empty() || prompt.chars().count() > PROMPT_MAX {
        return Err(bad("err_lora_prompt", "The question must have 1 to 2000 characters."));
    }
    let file = job::adapter_file(&st.paths.home, &b.id).ok_or_else(|| fail(jerr(404, "err_lora_adapter_missing", vec![], "That adapter does not exist.")))?;
    let meta = job::adapter_meta(&st.paths.home, &b.id).unwrap_or(Value::Null);
    let mp = model_path(&st, meta["base_name"].as_str().unwrap_or("")).map_err(fail)?;
    may_start(&st).map_err(fail)?;
    let guard = job::begin_compare(st.port).map_err(fail)?;
    unload_chat(&st).await;
    let tr = trainer(&st);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let c2 = cancel.clone();
    let r = tokio::task::spawn_blocking(move || tr.compare(&mp, &file, &prompt, &c2)).await;
    drop(guard);
    let (base, adapted) = r.map_err(|e| join_err_for("compare", e))?.map_err(|e| fail(coded_in_for("compare", &e)))?;
    Ok(Json(json!({ "base": base, "adapted": adapted })))
}

#[cfg(test)]
mod a34_failed_wording_tests {
    use super::*;

    #[test]
    fn a_failure_names_the_operation_that_failed() {
        for (kind, code, word) in [
            ("inspect", "err_lora_inspect_failed", "data"),
            ("compare", "err_lora_compare_failed", "comparison"),
            ("export", "err_lora_export_failed", "adapter"),
        ] {
            let e = coded_in_for(kind, "disk full");
            assert_eq!(e.code, code, "{kind}");
            assert!(e.en.contains(word) && e.en.contains("disk full") && !e.en.to_lowercase().contains("training"), "{kind}: {}", e.en);
            assert_eq!(e.args, vec!["disk full".to_string()]);
        }
        let t = coded_in("disk full");
        assert_eq!(t.code, "err_lora_failed");
        assert_eq!(t.en, "Training failed: disk full");
    }

    #[test]
    fn a_code_this_route_does_not_map_keeps_the_wording_of_the_operation() {
        let coded = crate::errcode::coded("err_lora_io", &["x"], "I/O: x".to_string());
        assert_eq!(coded_in_for("compare", &coded).code, "err_lora_compare_failed");
        assert_eq!(coded_in(&coded).code, "err_lora_failed");
        // a known code passes through unchanged for every kind
        let known = crate::errcode::coded("err_lora_arch", &["x"], "arch x".to_string());
        assert_eq!(coded_in_for("export", &known).code, "err_lora_arch");
    }

    #[test]
    fn a_comparison_never_says_training_even_for_a_code_it_does_not_map() {
        // a child-crash text of the training arriving on the comparison route (D424): code and words follow the operation
        let coded = crate::errcode::coded("err_lora_child_crashed", &["exit code 1"], "The training process stopped unexpectedly (exit code 1).".to_string());
        let e = coded_in_for("compare", &coded);
        assert_eq!(e.code, "err_lora_compare_failed");
        assert!(!e.en.to_lowercase().contains("training") && e.en.contains("exit code 1"), "{}", e.en);
        // the training keeps its own text
        assert!(coded_in(&coded).en.contains("training process"));
    }

    #[test]
    fn a_panicked_task_is_named_by_its_operation() {
        let (code, en) = failed_for("compare", "task panicked");
        assert_eq!((code, en.as_str()), ("err_lora_compare_failed", "The comparison failed: task panicked"));
        assert_eq!(failed_for("train", "x").0, "err_lora_failed");
        assert_eq!(failed_for("whatever", "x").0, "err_lora_failed");
    }
}
