//! HTTP routes of the importance matrices (A33-IMATRIX, Contract B):
//!
//! * `GET  /api/imatrix`          -> `{"items":[Item...], "default_chunks":40, "default_ctx":512}` (read-only; open like the model list)
//! * `POST /api/imatrix/start`    `{model | path, text_path?, chunks?, ctx?}` -> `{ok, id:"imatrix:<output>", output, seq}`; OWNER ONLY
//! * `POST /api/imatrix/cancel`   `{}` -> `{ok}`; OWNER ONLY
//! * `POST /api/imatrix/delete`   `{name}` -> `{ok}`; OWNER ONLY
//!
//! Progress is in the downloads list (`/api/downloads`: kind `imatrix`, id `imatrix:<output>`, `detail {chunk, chunks, seq, phase}`).
//! Errors: a status plus a coded body (`err_imatrix_*`, English text in `en`; the page translates by `code`).
//! A start is refused while another heavy job runs (`err_imatrix_busy`: a conversion, a quantization, a training, a picture, a video, a
//! comparison, a chat answer) and when the memory check says the model does not fit (`err_imatrix_nofit`). The chat model is unloaded
//! before the job starts (the child process opens its own copy of the weights), as the LoRA training does.

use std::time::Duration;

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    download::{imatrix_job::ImPrepared, quantize_job},
    errcode::coded,
    server::Shared,
};

use super::{child, dir, output_name, plant, run, DEFAULT_CHUNKS, DEFAULT_CTX, MAX_CHUNKS, MAX_CTX, MIN_CTX};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/imatrix", get(list)).route("/imatrix/start", post(start)).route("/imatrix/cancel", post(cancel)).route("/imatrix/delete", post(delete))
}

fn err(status: StatusCode, e: impl ToString) -> ApiErr {
    (status, e.to_string())
}

fn bad(e: impl ToString) -> ApiErr {
    err(StatusCode::BAD_REQUEST, e)
}

fn busy() -> ApiErr {
    err(StatusCode::CONFLICT, coded("err_imatrix_busy", &[], "Another heavy job is running (a conversion, a quantization, a training, a picture, a video, a comparison, a chat answer or another importance matrix). Wait until it ends, then try again."))
}

/// Making, stopping and deleting matrices is for the computer that runs Buriti, not for a paired device of the network.
fn owner(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(16) {
        return Err(err(StatusCode::FORBIDDEN, coded("err_imatrix_owner", &[], "Importance matrices can only be made on the computer that runs Buriti.")));
    }
    Ok(())
}

async fn list(State(st): State<Shared>) -> Result<Json<Value>, ApiErr> {
    let paths = st.paths.clone();
    let items = tokio::task::spawn_blocking(move || super::list(&paths)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(json!({ "items": items, "default_chunks": DEFAULT_CHUNKS, "default_ctx": DEFAULT_CTX })))
}

#[derive(Deserialize, Default)]
struct StartBody {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    text_path: Option<String>,
    #[serde(default)]
    chunks: Option<u32>,
    #[serde(default)]
    ctx: Option<u32>,
}

/// Does another job use the computer (a training, a picture, a video, a comparison, a recipe, a chat answer in progress)?
fn other_heavy(st: &Shared) -> bool {
    crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port)
}

/// Unloads the chat model (the child opens its own copy of the weights). The chat reloads it on the next request.
async fn unload_chat(st: &Shared) {
    crate::resident::unload_all(st).await;
    let e = crate::server::active(st).await;
    e.apply_keep_alive(Some(crate::idle::KeepAlive::For(Duration::ZERO))).await;
}

/// The refusal for a model that does not fit in memory (`None` = go on). Only a clear "does not fit" stops the job: "tight" and "unknown" go on.
pub(crate) fn nofit_error(r: &crate::fit::FitResult) -> Option<String> {
    if r.verdict != crate::fit::Verdict::NoFit || plant(17) {
        return None; // planted (17): a model that does not fit is let through
    }
    let (need, free) = (crate::fit::fmt_mb(r.needed_mb as f64), crate::fit::fmt_mb(r.available_mb as f64));
    Some(crate::errcode::coded_owned(
        "err_imatrix_nofit",
        vec![need.clone(), free.clone()],
        format!("This model needs about {need} of memory and {free} are free. Close other programs or choose a smaller model."),
    ))
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let chunks = b.chunks.unwrap_or(DEFAULT_CHUNKS);
    let ctx = b.ctx.unwrap_or(DEFAULT_CTX);
    if !(1..=MAX_CHUNKS).contains(&chunks) || !(MIN_CTX..=MAX_CTX).contains(&ctx) {
        return Err(bad(coded("err_imatrix_params", &[], "Blocks must be 1 to 400 and the context 64 to 2048 tokens.")));
    }
    let src = quantize_job::resolve_source(&st.paths, b.model.as_deref(), b.path.as_deref()).map_err(bad)?;
    let text_path = b.text_path.as_deref().map(|s| s.trim().trim_matches('"')).filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
    if let Some(p) = &text_path {
        let p2 = p.clone();
        tokio::task::spawn_blocking(move || run::check_text_path(&p2)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?.map_err(bad)?;
    }
    if st.downloads.imatrix_blocked() || other_heavy(&st) {
        return Err(busy());
    }
    // the memory check, for the own engine on the CPU with the block size asked for (what is loaded now is given back below)
    let fc = crate::fit_api::context(&st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ctx: Some(ctx), ..Default::default() }).await;
    let src2 = src.clone();
    let spec = tokio::task::spawn_blocking(move || crate::fit::ModelSpec::of_file(&src2)).await.map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    if let Some(e) = nofit_error(&fc.eval(&spec, &st.paths)) {
        return Err(bad(e));
    }
    // a second request that got here while the first one was checking
    if st.downloads.imatrix_blocked() || other_heavy(&st) {
        return Err(busy());
    }
    unload_chat(&st).await;
    let folder = dir(&st.paths);
    let model_name = src.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = src.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let name = output_name(&folder, &stem);
    let threads = st.settings.read().await.threads as usize;
    let prep = ImPrepared { out_path: folder.join(&name), name: name.clone(), model_path: src, model_name, text_path, chunks, ctx, threads };
    let (id, seq) = st.downloads.start_imatrix(prep, child::runner_for(st.port)).map_err(|e| err(StatusCode::CONFLICT, e))?;
    Ok(Json(json!({ "ok": true, "id": id, "seq": seq, "output": name })))
}

async fn cancel(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    st.downloads.cancel_imatrix();
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize, Default)]
struct DeleteBody {
    #[serde(default)]
    name: String,
}

async fn delete(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<DeleteBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let paths = st.paths.clone();
    let name = b.name;
    tokio::task::spawn_blocking(move || super::delete(&paths, &name))
        .await
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e))?
        .map_err(|e| {
            let status = if crate::errcode::code_of(&e).as_deref() == Some("err_imatrix_missing") { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST };
            err(status, e)
        })?;
    Ok(Json(json!({ "ok": true })))
}
