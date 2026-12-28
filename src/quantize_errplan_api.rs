//! `GET /api/quantize/errplan` (A55-QUANT, ROADMAP-PERFORMANCE P16): the plan by measured error for the "Make a model smaller" window.
//!
//! Query: `model` (a .gguf of the models folder) or `path` (absolute file), `bpw` (size target, bits per weight, 1.5 to 16) and the optional
//! `imatrix` (a name of `GET /api/imatrix`; its weights make the error count where the model looks hardest). The answer is the summary
//! of `quantize::errplan::summary`, with an `id`. The window then sends `plan_id=<id>` inside the `overrides` of the estimates route and of
//! `POST /api/quantize/start` (`download::quantize_job::expand_plan` replaces it by the per-tensor choices). Owner only: the route is
//! under `/api/quantize`, a row of `lan::ROUTE_CLASSES`.
//!
//! The measurement reads a few rows of every tensor (a model of 3 GB takes seconds on a notebook); it runs on a blocking thread.

use std::sync::atomic::AtomicBool;

use axum::{extract::{Query, State}, http::StatusCode, routing::get, Json, Router};
use serde::Deserialize;
use serde_json::Value;

use crate::server::Shared;

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/quantize/errplan", get(errplan))
}

#[derive(Deserialize)]
struct PlanQuery {
    model: Option<String>,
    path: Option<String>,
    bpw: Option<f64>,
    #[serde(default)]
    imatrix: String,
}

async fn errplan(State(st): State<Shared>, Query(q): Query<PlanQuery>) -> Result<Json<Value>, ApiErr> {
    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
    let src = crate::download::quantize_job::resolve_source(&st.paths, q.model.as_deref(), q.path.as_deref()).map_err(bad)?;
    let bpw = q.bpw.unwrap_or(4.5);
    let name = q.imatrix.trim().to_string();
    let im = if name.is_empty() {
        None
    } else {
        let p = crate::imatrix::path_of(&st.paths, &name).map_err(bad)?;
        Some(crate::quantize::imatrix::read(&p).map_err(bad)?)
    };
    let out = tokio::task::spawn_blocking(move || {
        let req = crate::quantize::errplan::Request::for_page(bpw, im.is_some());
        let cancel = AtomicBool::new(false);
        let plan = crate::quantize::errplan::plan_by_error(&src, &req, im.as_ref(), &cancel)?;
        let (id, arc) = crate::quantize::errplan::store(plan);
        Ok::<Value, String>(crate::quantize::errplan::summary(&id, &arc))
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    out.map(Json).map_err(bad)
}
