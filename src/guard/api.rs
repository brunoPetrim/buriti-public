//! HTTP routes of the chat guard. Loopback owner only like `/api/compare*` (they sit under `/api/compare`, which `lan::ROUTE_CLASSES` lists as
//! owner only, and each handler checks again with `compare::api::owner_only`): the check loads a model of this computer.
//!
//! - `GET  /api/compare/guard/models`  the installed chat models (name, catalog id, title and the licence string the screen turns into the licence line),
//!   the guard model chosen in Settings (empty = off) and the limits
//! - `POST /api/compare/guard/check`   `{question, answer}` -> `{verdict: safe|unsafe|unclear, reason, model, ms}`; the model is the one in Settings, never
//!   taken from the request; ONE check at a time, and none while another heavy job runs

use std::sync::atomic::{AtomicBool, Ordering};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{check, refuse_reason, validate, MAX_REASON_CHARS, MAX_TEXT_CHARS};
use crate::{
    compare::api::{owner_only, RealBackend},
    errcode::coded,
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/compare/guard/models", get(models)).route("/compare/guard/check", post(run_check))
}

static BUSY: AtomicBool = AtomicBool::new(false);

/// Frees the "one check at a time" flag on every way out (also when the request is dropped).
struct BusyGuard;

impl BusyGuard {
    fn take() -> Option<BusyGuard> {
        BUSY.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).ok().map(|_| BusyGuard)
    }
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::SeqCst);
    }
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_guard_busy" | "err_guard_busy_other" | "err_engine_not_ready") => StatusCode::CONFLICT,
        _ => StatusCode::BAD_REQUEST,
    }
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn busy_err(code: &str) -> ApiErr {
    let en = if code == "err_guard_busy" {
        "A guard check is already running. Wait for it to finish."
    } else {
        "The computer is busy with another job (a picture, a video, a comparison, a recipe, a training-data job or a training). Wait until it ends, then try again."
    };
    (StatusCode::CONFLICT, coded(code, &[], en))
}

/// One model for the screen: its name and, when the catalog has the file, the id, the title and the licence string.
fn model_json(name: &str) -> Value {
    match crate::catalog::CATALOG.iter().find(|e| e.file.eq_ignore_ascii_case(name)) {
        Some(e) => json!({ "name": name, "id": e.id, "title": e.name, "license": e.license }),
        None => json!({ "name": name, "id": "", "title": name, "license": "" }),
    }
}

async fn models(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let chosen = st.settings.read().await.guard_model.clone();
    let paths = st.paths.clone();
    let mut list = tokio::task::spawn_blocking(move || crate::v1_swap::installed_ids(&paths)).await.map_err(err500)?;
    if !chosen.is_empty() && !list.iter().any(|x| *x == chosen) {
        list.push(chosen.clone()); // a model that was removed since stays visible, so the person sees what is chosen
        list.sort();
    }
    let items: Vec<Value> = list.iter().map(|n| model_json(n)).collect();
    Ok(Json(json!({ "models": items, "guard_model": chosen, "limits": { "max_text_chars": MAX_TEXT_CHARS, "max_reason_chars": MAX_REASON_CHARS } })))
}

#[derive(Deserialize)]
struct CheckBody {
    #[serde(default)]
    question: String,
    #[serde(default)]
    answer: String,
}

async fn run_check(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<CheckBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let model = st.settings.read().await.guard_model.clone();
    let paths = st.paths.clone();
    let installed = tokio::task::spawn_blocking(move || crate::v1_swap::installed_ids(&paths)).await.map_err(err500)?;
    validate(&model, &installed, &b.question, &b.answer).map_err(|e| (status_of(&e), e))?;
    let other = crate::compare::api::any_running() || crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port);
    let _busy = match BusyGuard::take() {
        Some(g) => {
            if let Some(code) = refuse_reason(false, other) {
                return Err(busy_err(code));
            }
            g
        }
        None => return Err(busy_err(refuse_reason(true, other).unwrap_or("err_guard_busy"))),
    };
    let be = RealBackend { st: st.clone(), thinking: false };
    let cancel = AtomicBool::new(false);
    let out = check(&be, &model, &b.question, &b.answer, &cancel).await.map_err(|e| (status_of(&e), e))?;
    Ok(Json(serde_json::to_value(&out).map_err(err500)?))
}
