//! `/v1/videos`: video generation for other programs, in the shape of OpenAI's Videos API (asynchronous: create a job, ask how far it is,
//! fetch the bytes). Behind the `/v1` guard (API key + loopback `Host`, no CORS) and owner only in the network gate (`lan.rs`).
//!
//! * `POST /v1/videos`                 JSON `{prompt, model?, size?, seconds? | frames?, input_reference?: {image_url}}`, plus the extensions
//!                                     `steps`, `seed`, `guidance`, `negative_prompt`
//! * `GET /v1/videos/{id}`             the video object (`in_progress`, `completed`, `failed`); its extension `warning` is an English
//!                                     sentence when the size is below the smallest one that gives a picture (accepted, never refused), else null
//! * `GET /v1/videos/{id}/content`     the file (animated WebP or APNG, NOT the MP4 of the OpenAI service)
//! * `DELETE /v1/videos/{id}`          stops a running job, or forgets a finished one
//!
//! Not implemented, and refused rather than ignored: multipart bodies, `input_reference.file_id`, remote picture URLs, `variant` other than
//! `video`, listing, remix, extensions and edits. Only the CURRENT job of the server is known: the next video replaces it. The defaults are
//! the model's (a few frames), not the OpenAI ones (4 seconds would take days on a laptop). Errors are English.

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde_json::{json, Map, Value};

use super::{begin, current_for, device_of, parse, resolve, Bad, Job, MAX_BODY};
use crate::{server::Shared, videogen::first_frame::plant};

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/videos", post(create).layer(DefaultBodyLimit::max(MAX_BODY)))
        .route("/videos/{id}", get(retrieve).delete(remove))
        .route("/videos/{id}/content", get(content))
}

const FIELDS: &[&str] = &["prompt", "model", "size", "seconds", "frames", "input_reference", "steps", "seed", "guidance", "negative_prompt"];

fn refuse(status: StatusCode, msg: impl Into<String>) -> Response {
    let kind = if status.is_server_error() { "server_error" } else { "invalid_request_error" };
    crate::openai::oai_err(status, kind, msg)
}

fn invalid(msg: impl Into<String>) -> Response {
    refuse(StatusCode::BAD_REQUEST, msg)
}

fn bad(e: Bad) -> Response {
    refuse(e.status, e.en)
}

/// `seconds` as the OpenAI clients send it (a text) or as a number.
fn seconds_of(v: &Value) -> Option<f64> {
    let s = match v {
        Value::String(s) => s.trim().parse::<f64>().ok()?,
        v => v.as_f64()?,
    };
    (s.is_finite() && s > 0.0 && s <= 3600.0).then_some(s)
}

/// The `/v1` request as the body `/api/videogen/generate` takes, so that both have the same checks.
fn translate(st: &Shared, o: &Map<String, Value>) -> Result<Value, Response> {
    if !plant(5) {
        if let Some(k) = o.keys().find(|k| !FIELDS.contains(&k.as_str())) {
            return Err(invalid(format!("`{k}` is not supported by this server.")));
        }
    }
    let given = |k: &str| o.get(k).filter(|v| !v.is_null());
    let mut out = Map::new();
    for k in ["prompt", "model", "size", "frames", "steps", "seed", "guidance", "negative_prompt"] {
        if let Some(v) = given(k) {
            out.insert(k.to_string(), v.clone());
        }
    }
    if out.get("model").is_some_and(|v| !v.is_string()) {
        return Err(invalid("`model` must be text."));
    }
    if let Some(r) = given("input_reference") {
        let Some(r) = r.as_object() else { return Err(invalid("`input_reference` must be an object with `image_url`.")) };
        if let Some(k) = r.keys().find(|k| k.as_str() != "image_url") {
            return Err(invalid(format!("`input_reference.{k}` is not supported: send the picture as a base64 data URL in `image_url`.")));
        }
        let Some(url) = r.get("image_url").and_then(Value::as_str) else { return Err(invalid("`input_reference.image_url` is missing.")) };
        out.insert("image".into(), Value::String(url.to_string()));
    }
    if let Some(v) = given("seconds") {
        if out.contains_key("frames") {
            return Err(invalid("Give `seconds` or `frames`, not both."));
        }
        let Some(s) = seconds_of(v) else { return Err(invalid("`seconds` must be a number above 0.")) };
        let e = resolve(st, out.get("model").and_then(Value::as_str).unwrap_or("").trim()).map_err(bad)?;
        let step = e.arch.frames_per_latent.max(1);
        let asked = (s * e.fps as f64).round().max(1.0) as u32;
        // the nearest length of the form step*k+1, at least one latent step
        let mut frames = crate::videogen::snap_frames(asked, step, u32::MAX).max(step + 1);
        if frames > e.frames_max {
            if !plant(8) {
                return Err(invalid(format!("This model makes at most {} seconds ({} frames at {} per second).", e.frames_max as f64 / e.fps as f64, e.frames_max, e.fps)));
            }
            frames = e.frames_max;
        }
        out.insert("frames".into(), json!(frames));
    }
    Ok(Value::Object(out))
}

/// The video object of a job. `progress` is 0 to 100. `warning` (an extension) is null or the English warning of a size below the
/// smallest one that gives a picture: the job runs all the same.
fn object(job: &Job) -> Value {
    let s = job.status_json();
    let (status, error) = match s["state"].as_str() {
        Some("done") => ("completed", Value::Null),
        Some("failed") => ("failed", json!({ "code": "generation_failed", "message": crate::errcode::english(s["error"].as_str().unwrap_or("")) })),
        Some("stopped") => ("failed", json!({ "code": "cancelled", "message": "The generation was stopped." })),
        _ => ("in_progress", Value::Null),
    };
    let progress = (s["fraction"].as_f64().unwrap_or(0.0) * 100.0).round().clamp(0.0, 100.0) as u64;
    let (width, height, frames, fps) = (s["width"].as_u64().unwrap_or(0), s["height"].as_u64().unwrap_or(0), s["frames"].as_u64().unwrap_or(0), s["fps"].as_u64().unwrap_or(1).max(1));
    let seconds = (frames as f64 / fps as f64 * 1000.0).round() / 1000.0;
    let ended = {
        let i = job.lock();
        i.ended.map(|t| job.created + t.saturating_duration_since(i.started).as_secs())
    };
    json!({
        "id": job.public_id, "object": "video", "status": status, "progress": progress, "created_at": job.created,
        "completed_at": ended, "expires_at": null, "model": s["model"], "size": format!("{width}x{height}"), "seconds": seconds.to_string(),
        "seed": s["seed"], "error": error,
        "warning": if crate::videogen::catalog::size_plant(4) { None } else { job.size_warning_english() },
    })
}

async fn create(State(st): State<Shared>, headers: HeaderMap, body: Bytes) -> Response {
    let json_type = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).is_some_and(|v| v.trim().to_ascii_lowercase().starts_with("application/json"));
    if !json_type {
        return refuse(StatusCode::UNSUPPORTED_MEDIA_TYPE, "Only a JSON body is supported (Content-Type: application/json); multipart is not.");
    }
    let Ok(Value::Object(o)) = serde_json::from_slice::<Value>(&body) else { return invalid("The request body must be a JSON object.") };
    let b = match translate(&st, &o) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let p = match parse(&b) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    let (g, scope) = device_of(&st, &headers);
    match begin(&st, p, g, scope).await {
        Ok(job) => Json(object(&job)).into_response(),
        Err(e) => bad(e),
    }
}

/// The current job, when it is the one named and belongs to the device of the request.
fn find(st: &Shared, headers: &HeaderMap, id: &str) -> Result<std::sync::Arc<Job>, Response> {
    let (_, scope) = device_of(st, headers);
    current_for(st.port, &scope)
        .filter(|j| plant(7) || j.public_id == id)
        .filter(|j| !j.deleted.load(std::sync::atomic::Ordering::SeqCst))
        .ok_or_else(|| refuse(StatusCode::NOT_FOUND, "No video with that id. Only the latest video of this run of the server is kept."))
}

async fn retrieve(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    match find(&st, &headers, &id) {
        Ok(j) => Json(object(&j)).into_response(),
        Err(r) => r,
    }
}

#[derive(serde::Deserialize)]
struct ContentQuery {
    variant: Option<String>,
}

async fn content(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Query(q): Query<ContentQuery>) -> Response {
    if q.variant.as_deref().is_some_and(|v| v != "video") {
        return invalid("Only `variant` = \"video\" is supported: there is no thumbnail or spritesheet.");
    }
    let job = match find(&st, &headers, &id) {
        Ok(j) => j,
        Err(r) => return r,
    };
    let (video, ct) = {
        let i = job.lock();
        (i.video.clone(), i.content_type)
    };
    match video {
        Some(b) => super::video_response((*b).clone(), ct),
        None => refuse(StatusCode::CONFLICT, "The video is not ready: its status is not \"completed\"."),
    }
}

async fn remove(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    let job = match find(&st, &headers, &id) {
        Ok(j) => j,
        Err(r) => return r,
    };
    // the job stays registered until its worker ends, so that nothing else starts on top of it
    if !plant(10) {
        job.stop();
    }
    job.deleted.store(true, std::sync::atomic::Ordering::SeqCst);
    if !job.is_active() {
        job.lock().video = None;
    }
    Json(json!({ "id": job.public_id, "object": "video.deleted", "deleted": true })).into_response()
}
