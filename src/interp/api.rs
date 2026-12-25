//! Route of the restricted-language runner (A55-INTERP). It is OWNER ONLY (`lan::ROUTE_CLASSES` row `/api/interp`): a program runs on this computer
//! with the table of a spreadsheet the owner opened, so the private-network gate refuses it.
//!
//! - `POST /api/interp/run` `{code, id?}`: `id` is the id of a table returned by `POST /api/sheets/open` (optional: without it the program has no table).
//!   The program is checked first (a refused program starts nothing), then run in a child process with the default limits (`Limits::default()`).
//!   Answers `{ok: true, output, result, steps}` or the coded error (`err_interp_*`, 400; an unknown table is `err_sheet_unknown`, 404).

use axum::{extract::DefaultBodyLimit, http::StatusCode, routing::post, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{child, Limits};
use crate::server::Shared;

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/interp/run", post(run_route).layer(DefaultBodyLimit::max(64 * 1024)))
}

fn fail(e: String) -> ApiErr {
    let code = match crate::errcode::code_of(&e).as_deref() {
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
    let code = b.code;
    // the check, the table encoding and the wait for the child are blocking work: off the async executor
    let out = tokio::task::spawn_blocking(move || child::run_isolated(&code, table.as_deref(), &Limits::default()))
        .await
        .map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "The program could not be run: internal failure".to_string()))?
        .map_err(fail)?;
    Ok(Json(json!({ "ok": true, "output": out.output, "result": out.result, "steps": out.steps })))
}
