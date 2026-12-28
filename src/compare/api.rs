//! HTTP routes of the comparison and the real backend. All routes sit behind the session token and the loopback `Host` check like the
//! rest of `/api`, and they are LOOPBACK OWNER ONLY like `/api/recipes*`: a device of the private network is refused twice, by the gate
//! (`lan::classify` lists `/api/compare` as a management path) and here (the `x-buriti-remote` header the gate puts on network requests).
//! A comparison unloads and loads models of this computer, so it is not something a network device may start.
//!
//! - `GET  /api/compare/models`       the installed models the screen offers, the one that is loaded, the limits
//! - `POST /api/compare/run`          start one: `{model_a, model_b, prompt, system?, temperature?, max_tokens?}`; ONE at a time
//! - `GET  /api/compare/run`          the state of the last comparison (`{"run": null}` if none), polled by the screen
//! - `POST /api/compare/run/cancel`   stops it (also the model request in progress) and puts the previous model back

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{
    plant, validate, Answer, Backend, Params, Runner, View, ANSWER_TIMEOUT, CANCELLED, DEFAULT_MAX_TOKENS, LOAD_TIMEOUT, MAX_ANSWER_CHARS, MAX_PROMPT_CHARS, MAX_SYSTEM_CHARS,
    MAX_TOKENS_LIMIT,
};
use crate::{
    engine::{ChatMsg, ChatRequest, SamplingOpts},
    errcode::coded,
    recipes::api::{sse_piece, Piece},
    server::{active, Shared},
};

pub(super) type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/compare/models", get(models)).route("/compare/run", get(run_state).post(run_start)).route("/compare/run/cancel", post(run_cancel)).merge(super::evals::routes()).merge(super::images::routes()).merge(super::video::routes())
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_cmp_busy" | "err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_cmp_owner") => StatusCode::FORBIDDEN,
        _ => StatusCode::BAD_REQUEST,
    }
}

fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

/// The comparison belongs to the person at this computer: a request that came through the network gate is refused.
pub fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(8) {
        return Err((StatusCode::FORBIDDEN, coded("err_cmp_owner", &[], "Comparing models can only be done on the computer that runs Buriti.")));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ the real backend

/// The model swap of `/v1` (`v1_swap::acquire`: one swap at a time, the previous model unloaded, a failed load restores the previous
/// one), then the loaded engine asked like a chat message without history. The lease on the model is held until the answer ends.
pub struct RealBackend {
    pub st: Shared,
    /// Ask for the model's reasoning (`enable_thinking: true`). The Compare screen and the guard keep the plain answer (false); the teaching flow turns it on
    /// when the filter requires a think block, because a Qwen3-class teacher writes none otherwise and every answer would be dropped.
    pub thinking: bool,
}

impl RealBackend {
    /// Waits while the engine loads. A changed setting (the adapter switch of the held-out table of the teaching flow) restarts the engine
    /// and comes back at once, and the swap sees the same model name and has nothing to wait for: asking then was refused as "not ready"
    /// (found in the first real run of the flow). A load that fails gives its own reason.
    async fn wait_loaded(&self, cancel: &AtomicBool, limit: Duration) -> Result<(), String> {
        if plant(11) || active(&self.st).await.status().await.state != "starting" {
            return Ok(());
        }
        let s = self.st.settings.read().await.clone();
        let wait = crate::fallback::wait_ready(&self.st.engines, &self.st.paths, &s, limit);
        tokio::pin!(wait);
        loop {
            tokio::select! {
                r = &mut wait => return r.map_err(|e| coded("err_cmp_load", &[e.as_str()], format!("The model could not be loaded: {e}"))),
                _ = tokio::time::sleep(Duration::from_millis(200)) => {
                    if cancel.load(Ordering::SeqCst) {
                        return Err(CANCELLED.to_string());
                    }
                }
            }
        }
    }
}

/// The message of a refused swap (`v1_swap::SwapErr::response`) as an error of the screen.
async fn swap_error(resp: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap_or_default();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let msg = v["error"]["message"].as_str().unwrap_or("the model could not be loaded").to_string();
    coded("err_cmp_load", &[msg.as_str()], format!("The model could not be loaded: {msg}"))
}

#[async_trait]
impl Backend for RealBackend {
    async fn loaded(&self) -> Option<String> {
        let s = self.st.settings.read().await;
        s.has_model().then(|| crate::openai::model_id(&s)).filter(|m| !m.is_empty())
    }

    async fn answer(&self, model: &str, p: &Params, cancel: &AtomicBool, on_loaded: &(dyn Fn(u64) + Send + Sync)) -> Result<Answer, String> {
        let t_load = Instant::now();
        // the swap runs in its own task (`v1_swap`): giving up here while it loads leaves the engine in a sound state
        let acq = crate::v1_swap::acquire_single(&self.st, Some(model));
        tokio::pin!(acq);
        let lease = loop {
            tokio::select! {
                r = &mut acq => break match r { Ok(l) => l, Err(resp) => return Err(swap_error(resp).await) },
                _ = tokio::time::sleep(Duration::from_millis(200)) => {
                    if cancel.load(Ordering::SeqCst) {
                        return Err(CANCELLED.to_string());
                    }
                }
            }
        };
        self.wait_loaded(cancel, p.load_timeout).await?;
        on_loaded(t_load.elapsed().as_millis() as u64);
        let engine = active(&self.st).await;
        engine.wake().await?;
        if engine.status().await.state != "ready" {
            return Err(coded("err_engine_not_ready", &[], "The engine is not ready."));
        }
        let mut messages = vec![];
        if !p.system.trim().is_empty() {
            messages.push(ChatMsg { role: "system".into(), content: p.system.clone() });
        }
        messages.push(ChatMsg { role: "user".into(), content: p.prompt.clone() });
        let req = ChatRequest {
            messages,
            temperature: Some(p.temperature),
            max_tokens: Some(p.max_tokens),
            stop: vec![],
            // a seed too, so a temperature above 0 can be repeated
            sampling: SamplingOpts { enable_thinking: Some(self.thinking), seed: Some(1), ..Default::default() },
            images: vec![],
            audios: vec![],
            constraint: None,
        };
        let t0 = Instant::now();
        let deadline = t0 + p.answer_timeout;
        let mut s = engine.chat(req).await?;
        let mut buf: Vec<u8> = vec![];
        let mut text = String::new();
        let (mut tokens, mut first): (u64, Option<u64>) = (0, None);
        loop {
            if cancel.load(Ordering::SeqCst) {
                return Err(CANCELLED.to_string());
            }
            if Instant::now() >= deadline {
                return Err(coded("err_cmp_timeout", &[], "The model took too long to answer and was stopped."));
            }
            match tokio::time::timeout(Duration::from_millis(200), s.next()).await {
                Err(_) => continue,
                Ok(None) => break,
                Ok(Some(Err(e))) => return Err(e.to_string()),
                Ok(Some(Ok(b))) => {
                    buf.extend_from_slice(&b);
                    while let Some(pos) = buf.iter().position(|&c| c == b'\n') {
                        let line: Vec<u8> = buf.drain(..=pos).collect();
                        match sse_piece(String::from_utf8_lossy(&line).trim())? {
                            Piece::Text(t) => {
                                first.get_or_insert(t0.elapsed().as_millis() as u64);
                                tokens += 1;
                                if text.chars().count() <= MAX_ANSWER_CHARS {
                                    text.push_str(&t);
                                }
                            }
                            Piece::Done => return Ok(Answer { text, tokens, first_token_ms: first, total_ms: t0.elapsed().as_millis() as u64 }),
                            Piece::Skip => {}
                        }
                    }
                }
            }
        }
        if !buf.is_empty() {
            if let Piece::Text(t) = sse_piece(String::from_utf8_lossy(&buf).trim())? {
                first.get_or_insert(t0.elapsed().as_millis() as u64);
                tokens += 1;
                text.push_str(&t);
            }
        }
        drop(lease);
        Ok(Answer { text, tokens, first_token_ms: first, total_ms: t0.elapsed().as_millis() as u64 })
    }

    async fn restore(&self, model: &str) -> Result<(), String> {
        // the same swap: when the model is already the loaded one nothing happens
        match crate::v1_swap::acquire_single(&self.st, Some(model)).await {
            Ok(_lease) => Ok(()),
            Err(resp) => Err(swap_error(resp).await),
        }
    }
}

// ------------------------------------------------------------------------------------------------ the run in progress

struct Active {
    view: Arc<Mutex<View>>,
    cancel: Arc<AtomicBool>,
    running: AtomicBool,
}

static ACTIVE: Mutex<Option<Arc<Active>>> = Mutex::new(None);

#[cfg(test)]
pub(crate) static TEST_BACKEND: Mutex<Option<Arc<dyn Backend>>> = Mutex::new(None);

pub(super) fn backend_for(st: &Shared) -> Arc<dyn Backend> {
    #[cfg(test)]
    {
        if let Some(b) = TEST_BACKEND.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return b;
        }
    }
    Arc::new(RealBackend { st: st.clone(), thinking: false })
}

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
    json!({ "run": serde_json::to_value(&*v).unwrap_or(Value::Null) })
}

/// Busy while the state says so (including the put-back of the previous model, which also moves models).
fn is_busy(a: &Active) -> bool {
    a.running.load(Ordering::SeqCst) && matches!(a.view.lock().unwrap_or_else(|e| e.into_inner()).status, "running" | "restoring")
}

/// A comparison is going on (the recipes refuse to start while it is: both move models).
pub fn any_running() -> bool {
    active_run().is_some_and(|a| is_busy(&a)) || super::evals::any_running() || crate::distill::api::any_running() || crate::batchjob::api::any_running()
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_cmp_busy", &[], "A comparison is already running. Wait for it to finish or cancel it."))
}

/// Names the screen offers: the installed chat models plus the loaded one (which may have been chosen by path).
pub(super) fn offered(st: &Shared, loaded: Option<&str>) -> Vec<String> {
    let mut v = crate::v1_swap::installed_ids(&st.paths);
    if let Some(l) = loaded {
        if !v.iter().any(|x| x == l) {
            v.push(l.to_string());
            v.sort();
        }
    }
    v
}

pub(super) async fn loaded_name(st: &Shared) -> Option<String> {
    RealBackend { st: st.clone(), thinking: false }.loaded().await
}

fn limits() -> Value {
    json!({ "max_prompt": MAX_PROMPT_CHARS, "max_system": MAX_SYSTEM_CHARS, "default_max_tokens": DEFAULT_MAX_TOKENS, "max_tokens": MAX_TOKENS_LIMIT })
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let loaded = loaded_name(&st).await;
    let st2 = st.clone();
    let l2 = loaded.clone();
    let list = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "models": list, "loaded": loaded, "limits": limits(), "running": any_running() })))
}

#[derive(Deserialize)]
struct RunBody {
    #[serde(default)]
    model_a: String,
    #[serde(default)]
    model_b: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    system: String,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

async fn run_start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if any_running() || crate::lora_job::is_busy(st.port) || crate::recipes::api::any_running() || super::images::any_running_on(st.port) || super::video::any_running_on(st.port) {
        return Err(busy());
    }
    let loaded = loaded_name(&st).await;
    let st2 = st.clone();
    let l2 = loaded.clone();
    let list = tokio::task::spawn_blocking(move || offered(&st2, l2.as_deref())).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    validate(&b.model_a, &b.model_b, &b.prompt, &b.system, &list).map_err(fail)?;
    let temperature = b.temperature.filter(|t| t.is_finite()).unwrap_or(0.0).clamp(0.0, 2.0);
    let params = Params {
        models: [b.model_a.trim().to_string(), b.model_b.trim().to_string()],
        prompt: b.prompt,
        system: b.system,
        temperature,
        max_tokens: b.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(16, MAX_TOKENS_LIMIT),
        answer_timeout: ANSWER_TIMEOUT,
        load_timeout: LOAD_TIMEOUT,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let runner = Runner::new(params, cancel.clone());
    let a = Arc::new(Active { view: runner.view_handle(), cancel, running: AtomicBool::new(true) });
    {
        let mut slot = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        // two starts at the same moment: the second one loses
        if slot.as_ref().is_some_and(|x| is_busy(x)) {
            return Err(busy());
        }
        *slot = Some(a.clone());
    }
    let first = view_json(&a);
    let be = backend_for(&st);
    // the answers of both models carry the source of this request and the route `compare` in the run log (a spawned task has no request)
    tokio::spawn(crate::runlog::scoped_route("compare", async move {
        let _guard = RunGuard(a);
        runner.run(be.as_ref()).await;
    }));
    Ok(Json(first))
}

async fn run_state(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Ok(Json(match active_run() {
        Some(a) => view_json(&a),
        None => json!({ "run": null }),
    }))
}

async fn run_cancel(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    match active_run() {
        Some(a) => {
            if is_busy(&a) {
                a.cancel.store(true, Ordering::SeqCst);
            }
            Ok(Json(view_json(&a)))
        }
        None => Ok(Json(json!({ "run": null }))),
    }
}
