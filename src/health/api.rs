//! The hardware health over HTTP. Owner only: the row `/api/health` of `lan::ROUTE_CLASSES`, and every handler checks again.
//!
//! - `GET  /api/health`            `{on, gentle, pending, info, reading, log, findings, incident, confirmed, text}`. Takes about half a second (two
//!   readings); it starts no process: the slow sources start in the background the first time, and `pending` says they have not answered yet
//! - `GET  /api/health/last`       `{incident, confirmed}`: the last run that was cut and not dismissed. Takes no reading, for the start of the page
//! - `POST /api/health/recorder`   `{on}`: the switch of the flight recorder (setting `health_recorder`); the engine is not restarted
//! - `POST /api/health/gentle`     `{on, reload}`: the gentle mode (setting `gentle`); `reload` loads the model again with it, when one is in use
//! - `POST /api/health/dismiss`    the card about the last stop is not shown again

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{events, gentle, plant};
use crate::{config::Settings, errcode::coded, server::Shared};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/health", get(show)).route("/health/last", get(last)).route("/health/recorder", post(recorder)).route("/health/gentle", post(gentle_mode)).route("/health/dismiss", post(dismiss))
}

fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(8) {
        return Err((StatusCode::FORBIDDEN, coded("err_hl_owner", &[], "The hardware health can only be seen on the computer that runs Buriti.")));
    }
    Ok(())
}

async fn show(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    events::start();
    let (on, soft) = {
        let s = st.settings.read().await;
        (s.health_recorder, s.gentle)
    };
    let mut j = tokio::task::spawn_blocking(|| super::look().map(|v| v.json())).await.ok().flatten().unwrap_or_else(|| json!({}));
    j["on"] = json!(on);
    j["gentle"] = json!(soft);
    j["pending"] = json!(events::known().is_none());
    Ok(Json(j))
}

async fn last(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let (incident, confirmed) = super::last_stop();
    if incident.is_some() {
        events::start(); // whether the system recorded it too: known the next time the page asks
    }
    Ok(Json(json!({ "incident": incident, "confirmed": confirmed })))
}

#[derive(Deserialize)]
struct Switch {
    on: bool,
    #[serde(default)]
    reload: bool,
}

/// Saves one field without going through the settings page's route, which restarts the engine.
async fn save(st: &Shared, change: impl FnOnce(&mut Settings)) -> Result<Settings, ApiErr> {
    let mut g = st.settings.write().await;
    let mut n = g.clone();
    change(&mut n);
    st.paths.save_settings(&n).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("could not save the settings: {}", crate::server::io_kind_text(&e))))?;
    *g = n.clone();
    Ok(n)
}

async fn recorder(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Switch>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    save(&st, |s| s.health_recorder = b.on).await?;
    super::set_recorder(b.on);
    Ok(Json(json!({ "on": b.on })))
}

async fn gentle_mode(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<Switch>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let s = save(&st, |s| s.gentle = b.on).await?;
    gentle::set(b.on);
    let mut reloaded = false;
    // never under an answer in progress: the threads then change the next time the model is loaded
    if b.reload && crate::idle::requests_in_progress() == 0 && st.engines.get(&s.engine_kind).status().await.state != "stopped" {
        crate::fallback::start(&st.engines, &st.paths, &s).await.map_err(|e| (StatusCode::CONFLICT, e))?;
        reloaded = true;
    }
    Ok(Json(json!({ "gentle": b.on, "reloaded": reloaded })))
}

pub(super) async fn dismiss(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    tokio::task::spawn_blocking(super::dismiss).await.map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(json!({ "ok": true })))
}
