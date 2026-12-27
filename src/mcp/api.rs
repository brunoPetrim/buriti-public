//! Routes of the MCP client. OWNER ONLY (`lan::ROUTE_CLASSES` row `/api/mcp`), and every handler refuses a request of the network again. They sit behind
//! the session token, so the `/v1` key does not open them. No route gives back the value of a variable or of a header.
//!
//! - `GET  /api/mcp`                            the switch, the servers, their state, tools and permissions
//! - `POST /api/mcp/enabled`                    `{on}`; off ends every server
//! - `POST /api/mcp/servers`                    `{name, kind: "stdio"|"http", program, args, env | url, headers}` -> `{id}`; starts nothing
//! - `GET  /api/mcp/servers/{id}/confirm`       what a start would run and its hash (`{confirm: null}` for an address)
//! - `POST /api/mcp/servers/{id}/start`         `{consent?}`: the hash the person accepted; 409 `err_mcp_consent` when it is needed
//! - `POST /api/mcp/servers/{id}/stop`, `/remove`, `/refresh`
//! - `POST /api/mcp/servers/{id}/permission`    `{tool, permission: "off"|"ask"|"always", fingerprint}`: for the tool as the page showed it
//! - `POST /api/mcp/servers/{id}/call`          `{tool, args, fingerprint}`: one call by hand; the press is the approval of this one call

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{hub, plant, store::NewServer, Permission};
use crate::{errcode::coded, server::Shared};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/mcp", get(list))
        .route("/mcp/enabled", post(enabled))
        .route("/mcp/servers", post(add).layer(DefaultBodyLimit::max(512 * 1024)))
        .route("/mcp/servers/{id}/confirm", get(confirm))
        .route("/mcp/servers/{id}/start", post(start))
        .route("/mcp/servers/{id}/stop", post(stop))
        .route("/mcp/servers/{id}/remove", post(remove))
        .route("/mcp/servers/{id}/refresh", post(refresh))
        .route("/mcp/servers/{id}/permission", post(permission))
        .route("/mcp/servers/{id}/call", post(call).layer(DefaultBodyLimit::max(512 * 1024)))
}

fn fail(e: String) -> ApiErr {
    let code = match crate::errcode::code_of(&e).as_deref() {
        Some("err_mcp_unknown" | "err_mcp_no_tool") => StatusCode::NOT_FOUND,
        Some("err_mcp_consent" | "err_mcp_running" | "err_mcp_off" | "err_mcp_closed" | "err_mcp_changed") => StatusCode::CONFLICT,
        Some("err_mcp_ask" | "err_mcp_tool_off") => StatusCode::FORBIDDEN,
        Some("err_mcp_store" | "err_mcp_save") => StatusCode::INTERNAL_SERVER_ERROR,
        _ => StatusCode::BAD_REQUEST,
    };
    (code, e)
}

fn owner(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(34) {
        return Err((StatusCode::FORBIDDEN, coded("err_mcp_owner", &[], "MCP servers can only be used on the computer that runs Buriti.")));
    }
    Ok(())
}

async fn list(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    Ok(Json(hub(&st).view()))
}

#[derive(Deserialize)]
struct OnBody {
    on: bool,
}

async fn enabled(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<OnBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    h.set_enabled(b.on).await.map_err(fail)?;
    Ok(Json(h.view()))
}

async fn add(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<NewServer>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let id = hub(&st).add(&b).map_err(fail)?;
    Ok(Json(json!({ "id": id })))
}

async fn confirm(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let c = hub(&st).confirm(&id).await.map_err(fail)?;
    Ok(Json(match c {
        Some((c, agreed)) => json!({ "confirm": c, "agreed": agreed }),
        None => json!({ "confirm": null, "agreed": true }),
    }))
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct StartBody {
    consent: Option<String>,
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<StartBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    h.start(&id, b.consent.as_deref()).await.map_err(fail)?;
    Ok(Json(h.view()))
}

async fn stop(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    h.stop(&id).await;
    Ok(Json(h.view()))
}

async fn remove(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    h.remove(&id).await.map_err(fail)?;
    Ok(Json(h.view()))
}

async fn refresh(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    let live = h.live(&id).map_err(fail)?;
    h.refresh(&live, true, &AtomicBool::new(false)).await.map_err(fail)?;
    Ok(Json(h.view()))
}

#[derive(Deserialize)]
struct PermissionBody {
    tool: String,
    permission: Permission,
    fingerprint: String,
}

async fn permission(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<PermissionBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    h.permit(&id, &b.tool, b.permission, &b.fingerprint).map_err(fail)?;
    Ok(Json(h.view()))
}

#[derive(Deserialize)]
struct CallBody {
    tool: String,
    #[serde(default)]
    args: Value,
    fingerprint: String,
}

/// The page went away: the call it asked for is cancelled.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

async fn call(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<CallBody>) -> Result<Json<Value>, ApiErr> {
    owner(&headers)?;
    let h = hub(&st);
    if h.live(&id).map_err(fail)?.tool(&b.tool).is_some_and(|t| t.fingerprint != b.fingerprint) {
        return Err(fail(super::err_tool_changed(&b.tool)));
    }
    let stop = Arc::new(AtomicBool::new(false));
    let _gone = StopOnDrop(stop.clone());
    // in a task of its own, so that a page that goes away does not leave the server with a call nobody cancelled
    let r = tokio::spawn(async move { h.call(&id, &b.tool, b.args, true, &stop).await }).await;
    let o = r.map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "internal failure".to_string()))?.map_err(fail)?;
    Ok(Json(json!({ "text": o.text, "is_error": o.is_error, "truncated": o.truncated })))
}
