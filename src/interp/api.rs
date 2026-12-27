//! Routes of the restricted language (A55-INTERP, A63). They are OWNER ONLY (`lan::ROUTE_CLASSES` row `/api/interp`): a program runs on this computer
//! with the table of a spreadsheet the owner opened, so the private-network gate refuses it.
//!
//! - `POST /api/interp/run` `{code, id?}`: `id` is the id of a table returned by `POST /api/sheets/open` (optional: without it the program has no table).
//!   The program is checked first (a refused program starts nothing), then run in a child process with the default limits (`Limits::default()`).
//!   Answers `{ok: true, output, result, steps, floats}` (`floats` = the columns whose decimals became binary floats) or the coded
//!   error (`err_interp_*`, 400; an unknown table is `err_sheet_unknown`, 404).
//! - `POST /api/interp/ask` `{id, question}` (A63): the loaded chat model writes a program for the question, which is checked and run the same way;
//!   a program that does not work goes back to the model at most `ask::REPAIRS` times. Answers `{code, ok, output, result, steps, error, attempts,
//!   floats}`: `ok: false` with the program and its coded `error` when no program worked (status 200: the person can correct it and run it).

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::post,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{ask, child, Limits};
use crate::{
    engine::Engine,
    grammar::Grammar,
    server::Shared,
    sheets::{api as sheets_api, ask::Model, Table},
};

/// Longest time one question may take: up to three programs written by a slow machine, and their runs.
const ASK_TIMEOUT: Duration = Duration::from_secs(600);

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/interp/run", post(run_route).layer(DefaultBodyLimit::max(64 * 1024)))
        .route("/interp/ask", post(ask_route).layer(DefaultBodyLimit::max(64 * 1024)))
}

fn fail(e: String) -> ApiErr {
    let code = match crate::errcode::code_of(&e).as_deref() {
        Some("err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_sheet_unknown") => StatusCode::NOT_FOUND,
        Some("err_interp_crash") => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::BAD_REQUEST,
    };
    (code, e)
}

#[derive(Deserialize)]
struct RunBody {
    code: String,
    id: Option<String>,
}

async fn run_route(Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    let table = match b.id.as_deref().filter(|s| !s.is_empty()) {
        Some(id) => Some(crate::sheets::store_get(id).ok_or_else(|| fail(crate::sheets::err_unknown_table()))?),
        None => None,
    };
    let floats = table.as_deref().map(ask::float_columns).unwrap_or_default();
    let code = b.code;
    // the check, the table encoding and the wait for the child are blocking work: off the async executor
    let out = tokio::task::spawn_blocking(move || child::run_isolated(&code, table.as_deref(), &Limits::default()))
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "The program could not be run: internal failure".to_string()))?
        .map_err(fail)?;
    Ok(Json(json!({ "ok": true, "output": out.output, "result": out.result, "steps": out.steps, "floats": floats })))
}

/// The loaded engine asked like a chat without history (the path of the spreadsheet questions), with room for a program. No grammar: the language is not
/// JSON, the checker is what guards.
struct ProgramModel {
    engine: Arc<dyn Engine>,
}

#[async_trait]
impl Model for ProgramModel {
    async fn complete(&self, messages: &[(String, String)], grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        sheets_api::engine_complete(&self.engine, messages, grammar, ask::MAX_TOKENS).await
    }
}

#[derive(Deserialize)]
struct AskBody {
    id: String,
    question: String,
}

pub(super) fn answer_json(a: &ask::Answer, floats: &[String]) -> Value {
    json!({
        "code": a.code,
        "ok": a.run.is_some(),
        "output": a.run.as_ref().map(|r| r.output.as_str()),
        "result": a.run.as_ref().and_then(|r| r.result.as_deref()),
        "steps": a.run.as_ref().map(|r| r.steps),
        "error": a.error,
        "attempts": a.attempts.iter().map(|x| json!({ "code": x.code, "error": x.error })).collect::<Vec<_>>(),
        "floats": floats,
    })
}

async fn ask_route(State(st): State<Shared>, Json(b): Json<AskBody>) -> Result<Json<Value>, ApiErr> {
    let table = crate::sheets::store_get(&b.id).ok_or_else(|| fail(crate::sheets::err_unknown_table()))?;
    let model = ProgramModel { engine: sheets_api::ready_engine(&st).await.map_err(fail)? };
    let floats = ask::float_columns(&table);
    let runner: ask::Runner = Arc::new(|code: &str, t: &Table| child::run_isolated(code, Some(t), &Limits::default()));
    let a = match tokio::time::timeout(ASK_TIMEOUT, ask::ask(table, &b.question, &model, runner)).await {
        Ok(r) => r.map_err(fail)?,
        Err(_) => return Err(fail(ask::err_ask_timeout())),
    };
    Ok(Json(answer_json(&a, &floats)))
}
