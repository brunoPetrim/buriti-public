//! HTTP routes of the presets and folders (D139). All of them sit behind the session token and the loopback `Host` check
//! like the rest of `/api`. The data is in the encrypted file of `organize.rs`.
//!
//! - `GET    /api/organize`                     presets (each with its final `prompt`), folders, and the assignment of every conversation that still exists
//! - `POST   /api/organize/presets`             create (body: name, system, temperature, ctx, language)
//! - `PUT    /api/organize/presets/{id}`        replace
//! - `DELETE /api/organize/presets/{id}`
//! - `POST   /api/organize/folders`             create (body: name)
//! - `PUT    /api/organize/folders/{id}`        rename
//! - `DELETE /api/organize/folders/{id}`        the conversations stay, without a folder
//! - `PUT    /api/organize/chats/{id}`          body: `folder` and/or `preset` ("" clears, absent keeps)

use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    routing::{get, put},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    errcode::coded,
    organize::{Organize, OrganizeStore, Preset},
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/organize", get(overview))
        .route("/organize/presets", axum::routing::post(preset_create))
        .route("/organize/presets/{id}", put(preset_replace).delete(preset_delete))
        .route("/organize/folders", axum::routing::post(folder_create))
        .route("/organize/folders/{id}", put(folder_rename).delete(folder_delete))
        .route("/organize/chats/{id}", put(chat_assign))
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_org_not_found") => StatusCode::NOT_FOUND,
        Some("err_org_name" | "err_org_system" | "err_org_value" | "err_org_limit") => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}
fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

fn view(o: &Organize) -> Value {
    let presets: Vec<Value> = o
        .presets
        .iter()
        .map(|p| {
            let mut v = json!(p);
            v["prompt"] = json!(p.prompt());
            v
        })
        .collect();
    json!({ "presets": presets, "folders": o.folders, "assign": o.assign })
}

async fn overview(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    let hist = crate::lan::history_store(&st, &headers);
    let store = OrganizeStore::new(&hist);
    // conversations that were deleted leave no trace here: forget them now
    let o = store
        .edit(|o| {
            o.assign.retain(|id, _| hist.exists(id));
            Ok(o.clone())
        })
        .map_err(fail)?;
    Ok(Json(view(&o)))
}

async fn preset_create(State(st): State<Shared>, headers: HeaderMap, Json(p): Json<Preset>) -> Result<Json<Value>, ApiErr> {
    let made = OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.add_preset(p)).map_err(fail)?;
    let mut v = json!(made);
    v["prompt"] = json!(made.prompt());
    Ok(Json(v))
}

async fn preset_replace(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(p): Json<Preset>) -> Result<Json<Value>, ApiErr> {
    let made = OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.update_preset(&id, p)).map_err(fail)?;
    let mut v = json!(made);
    v["prompt"] = json!(made.prompt());
    Ok(Json(v))
}

async fn preset_delete(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.delete_preset(&id)).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct NameBody {
    name: String,
}

async fn folder_create(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<NameBody>) -> Result<Json<Value>, ApiErr> {
    let f = OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.add_folder(&b.name)).map_err(fail)?;
    Ok(Json(json!(f)))
}

async fn folder_rename(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<NameBody>) -> Result<Json<Value>, ApiErr> {
    let f = OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.rename_folder(&id, &b.name)).map_err(fail)?;
    Ok(Json(json!(f)))
}

async fn folder_delete(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.delete_folder(&id)).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

#[derive(Deserialize)]
struct AssignBody {
    folder: Option<String>,
    preset: Option<String>,
}

async fn chat_assign(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<AssignBody>) -> Result<Json<Value>, ApiErr> {
    let hist = crate::lan::history_store(&st, &headers);
    if !hist.exists(&id) {
        return Err((StatusCode::NOT_FOUND, coded("err_org_not_found", &["conversation"], "Not found: conversation")));
    }
    OrganizeStore::new(&crate::lan::history_store(&st, &headers)).edit(|o| o.assign(&id, b.folder.as_deref(), b.preset.as_deref())).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

#[cfg(test)]
#[path = "organize_http_tests.rs"]
mod http_tests;
