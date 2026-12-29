//! The Ollama-format API (`/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/tags`, `/api/show`, `/api/ps`,
//! `/api/version`, `/api/pull`), a thin translator on top of the shared chat core (`openai::start_chat`, `openai::ready_engine_for`,
//! `embeddings::handler`), next to `/v1` (OpenAI) and `/v1/messages` (Anthropic). Tools written for Ollama (Open WebUI, Continue,
//! the Ollama libraries with `OLLAMA_HOST`) can then use the model Buriti has loaded.
//!
//! Security is the one of `/v1`: loopback `Host`, the stable key of the API screen in `Authorization: Bearer` or `x-api-key`
//! (constant-time compare), no CORS. The key is ALWAYS required (owner decision, 2026-12-08); a client that cannot send one is not
//! served. Errors have the Ollama shape `{"error": "..."}` with a real HTTP status.
//!
//! The routes live under `/api/`, where the web interface has its own routes (guarded by the session token): the only name they
//! share is `POST /api/chat`, which `server::guard` hands to `serve_chat` when the request carries no `x-buriti-token`. Every other
//! Ollama name is registered here with its full path, so a duplicate with a web route makes the router panic at start (and the
//! collision test in `ollama_http_tests.rs` fail before that).
//!
//! `DELETE /api/delete` is in `ollama_delete.rs` (owner only, A35-DECIDE).
//!
//! What is not implemented is refused by name rather than ignored; the few things accepted without effect are listed in `options`
//! and answered with the header `x-buriti-ignored-options`.

use std::{collections::VecDeque, pin::Pin, time::Instant};

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Request, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{any, delete, get, post},
    Json, Router,
};
use futures_util::{stream, Stream, StreamExt};
use serde_json::{json, Value};

use crate::{
    engine::{sse_events, ByteStream, CompletionRequest, SamplingOpts},
    openai,
    server::{active, Shared},
    tools,
};

/// Every (method, path) this module answers. `POST /api/chat` is served through `serve_chat` (see the module comment).
pub const ROUTES: &[(&str, &str)] = &[
    ("POST", "/api/chat"),
    ("POST", "/api/generate"),
    ("POST", "/api/embed"),
    ("POST", "/api/embeddings"),
    ("GET", "/api/tags"),
    ("POST", "/api/show"),
    ("GET", "/api/ps"),
    ("GET", "/api/version"),
    ("POST", "/api/pull"),
    ("POST", "/api/create"),
    ("POST", "/api/copy"),
    ("POST", "/api/push"),
    ("DELETE", "/api/delete"),
    ("POST", "/api/blobs/{digest}"),
];

const MAX_BODY: usize = 32 * 1024 * 1024;

// ------------------------------------------------------------------------------------------------ test seam

/// Test-only: `BURITI_PLANT_OLLAMA=<n>` plants defect `n` in the real code, to prove the tests reprove it. Never active outside tests.
#[cfg(test)]
fn planted(n: u32) -> bool {
    std::env::var("BURITI_PLANT_OLLAMA").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn planted(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ router and security

pub fn router(state: Shared) -> Router<Shared> {
    Router::new()
        .route("/api/generate", post(generate))
        .route("/api/embed", post(embed))
        .route("/api/embeddings", post(embeddings_legacy))
        .route("/api/tags", get(tags))
        .route("/api/show", post(show))
        .route("/api/ps", get(ps))
        .route("/api/version", get(version))
        .route("/api/pull", post(pull))
        .route("/api/create", post(|| async { refused("create") }))
        .route("/api/copy", post(|| async { refused("copy") }))
        .route("/api/push", post(|| async { refused("push") }))
        .route("/api/delete", delete(crate::ollama_delete::delete_model))
        .route("/api/blobs/{digest}", any(|| async { refused("blobs") }))
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(middleware::from_fn_with_state(state, guard))
}

/// An Ollama-shaped error.
pub(crate) fn err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

fn bad(msg: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, msg)
}

fn refused(what: &str) -> Response {
    let msg = match what {
        "create" => "/api/create is not implemented: Buriti has no Modelfiles. Add a model in the Models tab of Buriti (a file, a catalog model or a Hugging Face address).",
        "copy" => "/api/copy is not implemented: Buriti models are files in the models folder, not tagged names.",
        "push" => "/api/push is not implemented: Buriti does not publish models.",
        _ => "/api/blobs is not implemented: Buriti has no blob store (models are files in the models folder).",
    };
    err(StatusCode::NOT_IMPLEMENTED, msg)
}

/// Comparison in constant time (the time does not tell how many characters of the key are right).
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// `Some(response)` when the request must not go on: a `Host` that is not loopback (DNS rebinding) or a missing or wrong key.
async fn check(st: &Shared, headers: &HeaderMap) -> Option<Response> {
    let host_ok = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .map(|h| {
            let h = h.to_ascii_lowercase();
            h == format!("127.0.0.1:{}", st.port) || h == format!("localhost:{}", st.port)
        })
        .unwrap_or(false);
    if !host_ok {
        return Some(err(StatusCode::UNAUTHORIZED, "Invalid Host: use http://127.0.0.1:<port>"));
    }
    let given = headers
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
        .or_else(|| headers.get("x-api-key").and_then(|h| h.to_str().ok()))
        .map(str::trim)
        .unwrap_or("");
    let key = st.api_key.read().await.clone();
    if !planted(2) && (given.is_empty() || !ct_eq(given, &key)) {
        return Some(err(
            StatusCode::UNAUTHORIZED,
            "API key missing or incorrect. Copy the key from the \"API\" screen of Buriti and send it as `Authorization: Bearer <key>` (or `x-api-key: <key>`); Buriti always requires it.",
        ));
    }
    None
}

async fn guard(State(st): State<Shared>, req: Request, next: Next) -> Response {
    if let Some(r) = check(&st, req.headers()).await {
        return r;
    }
    let (method, path, t0) = (req.method().to_string(), req.uri().path().to_string(), Instant::now());
    let r = next.run(req).await;
    crate::devpanel::log_request(&method, &path, r.status().as_u16(), t0.elapsed().as_millis());
    r
}

/// Is this the Ollama `POST /api/chat` (and not the web interface's, which carries the session token)? Called by `server::guard`.
pub fn is_ollama_chat(req: &Request) -> bool {
    let path_is_chat = req.uri().path() == "/api/chat" || req.extensions().get::<axum::extract::OriginalUri>().is_some_and(|o| o.0.path() == "/api/chat");
    req.method() == axum::http::Method::POST && path_is_chat && !req.headers().contains_key("x-buriti-token")
}

/// `POST /api/chat`, entered from `server::guard` (it does its own Host and key checks).
pub async fn serve_chat(st: Shared, req: Request) -> Response {
    if let Some(r) = check(&st, req.headers()).await {
        return r;
    }
    let headers = req.headers().clone();
    let raw = match axum::body::to_bytes(req.into_body(), MAX_BODY).await {
        Ok(b) => b,
        Err(_) => return err(StatusCode::PAYLOAD_TOO_LARGE, "The request body is too large."),
    };
    chat(State(st), headers, raw).await
}

// ------------------------------------------------------------------------------------------------ helpers

fn parse_obj(raw: &Bytes) -> Result<Value, Response> {
    match serde_json::from_slice::<Value>(raw) {
        Ok(v) if v.is_object() => Ok(v),
        Ok(_) => Err(bad("The body must be a JSON object.")),
        Err(e) => Err(bad(format!("Invalid JSON: {e}"))),
    }
}

/// An OpenAI-shaped error of the shared core (or a `{"error": {"message"}}` of any module) as an Ollama one, status kept.
async fn convert_error(r: Response) -> Response {
    let (parts, body) = r.into_parts();
    let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap_or_default();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let msg = v["error"]["message"].as_str().or_else(|| v["error"].as_str()).unwrap_or("The request failed.").to_string();
    err(parts.status, msg)
}

/// A failure the engine reported inside the stream: a prompt that does not fit is the client's, anything else is ours.
fn engine_failure_status(msg: &str) -> StatusCode {
    if msg.to_ascii_lowercase().contains("context") {
        StatusCode::BAD_REQUEST
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    }
}

/// The model name of a request as the shared core knows it: Ollama's `:latest` tag means nothing here, and `buriti` (the name the
/// examples of the API screen use) means the loaded model: it goes to the shared core as `buriti`, which answers it like every other
/// route (the loaded model, or a coded error when none is loaded; A19-BURITI-1). `None` = no name.
fn model_name(v: &Value) -> Result<Option<String>, String> {
    match v.get("model").filter(|m| !m.is_null()) {
        None => Ok(None),
        Some(Value::String(s)) => {
            let s = s.trim();
            let s = s.strip_suffix(":latest").unwrap_or(s);
            if s.eq_ignore_ascii_case(crate::v1_swap::LOADED_ALIAS) {
                return Ok(Some(crate::v1_swap::LOADED_ALIAS.to_string()));
            }
            Ok((!s.is_empty()).then(|| s.to_string()))
        }
        Some(_) => Err("`model` must be a string.".into()),
    }
}

fn now_parts() -> (i64, u32) {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    (d.as_secs() as i64, d.subsec_nanos())
}

/// `YYYY-MM-DDTHH:MM:SS.nnnnnnnnnZ` (UTC; Howard Hinnant's civil-from-days).
pub(crate) fn rfc3339(secs: i64, nanos: u32) -> String {
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    let sod = secs.rem_euclid(86_400);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{nanos:09}Z", sod / 3600, sod % 3600 / 60, sod % 60)
}

fn created_at() -> String {
    let (s, n) = now_parts();
    rfc3339(s, n)
}

fn ns(d: std::time::Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

// ------------------------------------------------------------------------------------------------ options

/// What `options` (and the top-level fields) turn into. Fills the chat body the shared core takes; `ignored` collects the option names
/// accepted without effect (the answer lists them in `x-buriti-ignored-options`), `num_ctx` is compared with the real context later.
fn apply_options(opts: &Value, chat: &mut Value, ignored: &mut Vec<String>, num_ctx: &mut Option<u64>) -> Result<(), String> {
    let o = match opts {
        Value::Null => return Ok(()),
        Value::Object(o) => o,
        _ => return Err("`options` must be an object.".into()),
    };
    let f = |k: &str| -> Result<Option<f64>, String> {
        match o.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(v) => v.as_f64().filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("`options.{k}` must be a number.")),
        }
    };
    let int = |k: &str| -> Result<Option<i64>, String> {
        match f(k)? {
            None => Ok(None),
            Some(x) if x.fract() == 0.0 && x.abs() < 9.0e15 => Ok(Some(x as i64)),
            Some(_) => Err(format!("`options.{k}` must be an integer.")),
        }
    };
    if let Some(x) = f("temperature")? {
        if x < 0.0 {
            return Err("`options.temperature` must be 0 or more.".into());
        }
        chat["temperature"] = json!(x);
    }
    if let Some(x) = f("top_p")? {
        if !(0.0..=1.0).contains(&x) {
            return Err("`options.top_p` must be from 0 to 1.".into());
        }
        chat["top_p"] = json!(x);
    }
    if let Some(x) = int("top_k")? {
        if x < 0 {
            return Err("`options.top_k` must be 0 or more.".into());
        }
        if !planted(3) {
            chat["top_k"] = json!(x);
        }
    }
    if let Some(x) = f("min_p")? {
        if !(0.0..=1.0).contains(&x) {
            return Err("`options.min_p` must be from 0 to 1.".into());
        }
        chat["min_p"] = json!(x);
    }
    if let Some(x) = f("repeat_penalty")? {
        if x <= 0.0 {
            return Err("`options.repeat_penalty` must be above 0.".into());
        }
        chat["repeat_penalty"] = json!(x);
    }
    for k in ["presence_penalty", "frequency_penalty"] {
        if let Some(x) = f(k)? {
            chat[k] = json!(x);
        }
    }
    if let Some(x) = int("seed")? {
        chat["seed"] = json!(x);
    }
    // -1 = no limit, -2 = fill the context: both mean "no limit of its own" here (the context still ends the answer)
    if let Some(x) = int("num_predict")? {
        if x < -2 {
            return Err("`options.num_predict` must be -2, -1 or a positive number.".into());
        }
        if x > 0 {
            chat["max_tokens"] = json!(x);
        } else if x == 0 {
            return Err("`options.num_predict` of 0 asks for no tokens.".into());
        }
    }
    if let Some(x) = int("num_ctx")? {
        *num_ctx = u64::try_from(x).ok();
    }
    match o.get("stop") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if !s.is_empty() => chat["stop"] = json!([s]),
        Some(Value::Array(a)) if a.iter().all(|s| s.as_str().is_some_and(|s| !s.is_empty())) => {
            if a.len() > 8 {
                return Err("`options.stop` takes up to 8 strings.".into());
            }
            if !a.is_empty() {
                chat["stop"] = json!(a);
            }
        }
        Some(_) => return Err("`options.stop` must be a string or a list of non-empty strings.".into()),
    }
    // sampling this server has no sampler for: refused, not ignored (a different sampler would change the answer)
    if f("mirostat")?.is_some_and(|x| x != 0.0) {
        return Err("`options.mirostat` is not supported (Buriti has no Mirostat sampler).".into());
    }
    for k in ["tfs_z", "typical_p"] {
        if f(k)?.is_some_and(|x| x != 1.0) {
            return Err(format!("`options.{k}` other than 1 is not supported (Buriti has no such sampler)."));
        }
    }
    for k in o.keys() {
        if !matches!(k.as_str(), "temperature" | "top_p" | "top_k" | "min_p" | "repeat_penalty" | "presence_penalty" | "frequency_penalty" | "seed" | "num_predict" | "num_ctx" | "stop" | "mirostat" | "tfs_z" | "typical_p") {
            let clean: String = k.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').take(32).collect();
            if !clean.is_empty() && !ignored.contains(&clean) && ignored.len() < 24 {
                ignored.push(clean);
            }
        }
    }
    Ok(())
}

/// `format`: `"json"` or a JSON schema object, as the core's `response_format`.
fn apply_format(v: &Value, chat: &mut Value) -> Result<(), String> {
    match v.get("format") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(s)) if s == "json" => {
            chat["response_format"] = json!({ "type": "json_object" });
            Ok(())
        }
        Some(Value::String(s)) if s.is_empty() => Ok(()),
        Some(o @ Value::Object(_)) => {
            chat["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "format", "schema": o } });
            Ok(())
        }
        Some(_) => Err("`format` must be \"json\" or a JSON schema object.".into()),
    }
}

/// `think`: true/false, or a level (`low`, `medium`, `high`), which only means "on" here.
fn parse_think(v: &Value) -> Result<Option<bool>, String> {
    match v.get("think") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(Value::String(s)) if matches!(s.as_str(), "low" | "medium" | "high") => Ok(Some(true)),
        Some(_) => Err("`think` must be true, false, \"low\", \"medium\" or \"high\".".into()),
    }
}

/// A21: the level of `think` when it is one of `low`, `medium`, `high` (`parse_think` has already refused every other string).
fn think_level(v: &Value) -> Option<&'static str> {
    if crate::reasoning_effort::plant(7) {
        return None;
    }
    match v.get("think").and_then(Value::as_str) {
        Some("low") => Some("low"),
        Some("medium") => Some("medium"),
        Some("high") => Some("high"),
        _ => None,
    }
}

fn parse_stream(v: &Value) -> Result<bool, String> {
    match v.get("stream") {
        None | Some(Value::Null) => Ok(true),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err("`stream` must be true or false.".into()),
    }
}

/// `keep_alive` (seconds, a duration string such as "5m", 0 = unload after the answer, negative = keep loaded) is checked here and
/// honoured by `idle.rs`; a bad value is a 400.
fn check_keep_alive(v: &Value) -> Result<(), String> {
    crate::idle::parse_keep_alive(v).map(|_| ())
}

/// Copies a valid `keep_alive` into the equivalent chat body, where the shared chat core (`openai::start_chat`) reads it.
fn carry_keep_alive(v: &Value, chat: &mut Value) {
    if let Some(k) = v.get("keep_alive").filter(|k| !k.is_null()) {
        chat["keep_alive"] = k.clone();
    }
}

fn reject_unknown(v: &Value, allowed: &[&str]) -> Result<(), String> {
    for (k, x) in v.as_object().into_iter().flatten() {
        if !x.is_null() && !allowed.contains(&k.as_str()) {
            let name: String = k.chars().take(40).collect();
            return Err(format!("`{name}` is not supported by this server's Ollama API."));
        }
    }
    Ok(())
}

/// The mime of a base64 image by its first bytes (Ollama sends bare base64): a data URL is passed as it is.
fn image_url(b64: &str) -> Result<String, String> {
    let b64 = b64.trim();
    if b64.starts_with("data:image/") {
        return Ok(b64.to_string());
    }
    let mime = if b64.starts_with("iVBOR") {
        "image/png"
    } else if b64.starts_with("/9j/") {
        "image/jpeg"
    } else if b64.starts_with("R0lGOD") {
        "image/gif"
    } else if b64.starts_with("UklGR") {
        "image/webp"
    } else {
        return Err("`images` must hold base64 of a PNG, JPEG, GIF or WebP image.".into());
    };
    Ok(format!("data:{mime};base64,{b64}"))
}

/// A user content: the text, or the images as `image_url` parts and then the text (`images` has no place in the text, and Ollama puts them first).
fn user_content(text: &str, images: &Value, where_: &str) -> Result<Value, String> {
    let list = match images {
        Value::Null => return Ok(json!(text)),
        Value::Array(a) => a,
        _ => return Err(format!("{where_}`images` must be a list of base64 strings.")),
    };
    if list.is_empty() {
        return Ok(json!(text));
    }
    let mut parts = Vec::with_capacity(list.len() + 1);
    for i in list {
        let s = i.as_str().ok_or_else(|| format!("{where_}`images` must be a list of base64 strings."))?;
        parts.push(json!({ "type": "image_url", "image_url": { "url": image_url(s)? } }));
    }
    parts.push(json!({ "type": "text", "text": text }));
    Ok(Value::Array(parts))
}

// ------------------------------------------------------------------------------------------------ request conversion

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Generate,
}

struct Conv {
    /// the equivalent chat completions body
    chat: Value,
    /// `/api/generate` with `raw` or `suffix`: a completion of the prompt, no chat template
    completion: Option<(String, Option<String>)>,
    stream: bool,
    think: bool,
    model: Option<String>,
    ignored: Vec<String>,
    num_ctx: Option<u64>,
    /// nothing to answer: the request only loads the model (Ollama's way to preload)
    load_only: bool,
}

fn text_of(v: &Value, what: &str) -> Result<String, String> {
    match v {
        Value::Null => Ok(String::new()),
        Value::String(s) => Ok(s.clone()),
        _ => Err(format!("`{what}` must be a string.")),
    }
}

fn convert_chat(v: &Value) -> Result<Conv, String> {
    reject_unknown(v, &["model", "messages", "tools", "format", "options", "stream", "keep_alive", "think"])?;
    check_keep_alive(v)?;
    let model = model_name(v)?;
    if v.get("model").is_none_or(|m| m.is_null()) {
        return Err("`model` is required.".into());
    }
    let stream = parse_stream(v)?;
    let think = parse_think(v)?;
    let mut chat = json!({});
    let (mut ignored, mut num_ctx) = (Vec::new(), None);
    apply_options(v.get("options").unwrap_or(&Value::Null), &mut chat, &mut ignored, &mut num_ctx)?;
    apply_format(v, &mut chat)?;
    carry_keep_alive(v, &mut chat);
    if let Some(t) = think {
        chat["enable_thinking"] = json!(t);
    }
    if let Some(l) = think_level(v) {
        chat["reasoning_effort"] = json!(l); // A21: gpt-oss reads the level, the other models only the on/off above
    }
    let empty: Vec<Value> = Vec::new();
    let list = match v.get("messages") {
        None | Some(Value::Null) => &empty,
        Some(Value::Array(a)) => a,
        Some(_) => return Err("`messages` must be a list.".into()),
    };
    let mut msgs = Vec::new();
    for (i, m) in list.iter().enumerate() {
        let w = format!("messages[{i}]: ");
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            return Err(format!("{w}`role` must be \"system\", \"user\", \"assistant\" or \"tool\"."));
        }
        let text = text_of(m.get("content").unwrap_or(&Value::Null), &format!("messages[{i}].content"))?;
        let images = m.get("images").unwrap_or(&Value::Null);
        if role != "user" && images.as_array().is_some_and(|a| !a.is_empty()) {
            return Err(format!("{w}images are only accepted in user messages."));
        }
        let mut out = json!({ "role": role });
        out["content"] = if role == "user" { user_content(&text, images, &w)? } else { json!(text) };
        if role == "assistant" {
            if let Some(calls) = m.get("tool_calls").filter(|c| !c.is_null()) {
                let a = calls.as_array().ok_or_else(|| format!("{w}`tool_calls` must be a list."))?;
                if !a.is_empty() {
                    out["tool_calls"] = calls.clone();
                }
            }
        }
        msgs.push(out);
    }
    let load_only = msgs.is_empty();
    chat["messages"] = Value::Array(msgs);
    if let Some(t) = v.get("tools").filter(|t| !t.is_null()) {
        let a = t.as_array().ok_or("`tools` must be a list.")?;
        if !a.is_empty() {
            chat["tools"] = t.clone();
        }
    }
    Ok(Conv { chat, completion: None, stream, think: think.unwrap_or(false), model, ignored, num_ctx, load_only })
}

fn convert_generate(v: &Value) -> Result<Conv, String> {
    reject_unknown(v, &["model", "prompt", "suffix", "images", "system", "template", "context", "stream", "raw", "format", "options", "keep_alive", "think"])?;
    check_keep_alive(v)?;
    let model = model_name(v)?;
    if v.get("model").is_none_or(|m| m.is_null()) {
        return Err("`model` is required.".into());
    }
    if v.get("template").is_some_and(|t| t.as_str().is_none_or(|s| !s.is_empty())) && !v["template"].is_null() {
        return Err("`template` is not supported: the chat template comes from the model file.".into());
    }
    if v.get("context").is_some_and(|c| !c.is_null() && c.as_array().is_none_or(|a| !a.is_empty())) {
        return Err("`context` (the token list of an earlier answer) is not supported; send the conversation to /api/chat.".into());
    }
    let stream = parse_stream(v)?;
    let think = parse_think(v)?;
    let raw = match v.get("raw") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`raw` must be true or false.".into()),
    };
    let prompt = text_of(v.get("prompt").unwrap_or(&Value::Null), "prompt")?;
    let suffix = match v.get("suffix") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("`suffix` must be a string.".into()),
    };
    let system = text_of(v.get("system").unwrap_or(&Value::Null), "system")?;
    let images = v.get("images").unwrap_or(&Value::Null);
    let mut chat = json!({});
    let (mut ignored, mut num_ctx) = (Vec::new(), None);
    apply_options(v.get("options").unwrap_or(&Value::Null), &mut chat, &mut ignored, &mut num_ctx)?;
    apply_format(v, &mut chat)?;
    carry_keep_alive(v, &mut chat);
    if let Some(t) = think {
        chat["enable_thinking"] = json!(t);
    }
    if let Some(l) = think_level(v) {
        chat["reasoning_effort"] = json!(l); // A21: gpt-oss reads the level, the other models only the on/off above
    }
    let has_images = images.as_array().is_some_and(|a| !a.is_empty());
    let load_only = prompt.is_empty() && suffix.is_none() && !has_images;
    let mut completion = None;
    if raw || suffix.is_some() {
        if has_images || !system.is_empty() {
            return Err("With `raw` or `suffix` the prompt is completed as it is: `images` and `system` are not accepted.".into());
        }
        if chat.get("response_format").is_some() {
            return Err("`format` cannot be combined with `raw` or `suffix`.".into());
        }
        completion = Some((prompt.clone(), suffix));
        chat["messages"] = json!([]);
    } else {
        let mut msgs = Vec::new();
        if !system.is_empty() {
            msgs.push(json!({ "role": "system", "content": system }));
        }
        msgs.push(json!({ "role": "user", "content": user_content(&prompt, images, "")? }));
        chat["messages"] = Value::Array(msgs);
    }
    Ok(Conv { chat, completion, stream, think: think.unwrap_or(false), model, ignored, num_ctx, load_only })
}

fn sampling_of(chat: &Value) -> SamplingOpts {
    let f = |k: &str| chat.get(k).and_then(Value::as_f64).map(|x| x as f32);
    SamplingOpts {
        top_p: f("top_p"),
        top_k: chat.get("top_k").and_then(Value::as_u64).map(|x| x.min(100_000) as u32),
        min_p: f("min_p"),
        repeat_penalty: f("repeat_penalty"),
        frequency_penalty: f("frequency_penalty").map(|x| x.clamp(-2.0, 2.0)),
        presence_penalty: f("presence_penalty").map(|x| x.clamp(-2.0, 2.0)),
        seed: chat.get("seed").and_then(|s| s.as_u64().or_else(|| s.as_i64().map(|i| i as u64))),
        logprobs: None,
        enable_thinking: chat.get("enable_thinking").and_then(Value::as_bool),
        truncate_history_thinking: None, // A19: Ollama's API has no template variables (only `think`)
        reasoning_effort: crate::reasoning_effort::parse_request(chat).ok().flatten(), // A21: set from the `think` level
        think_limit: None,
        answer_now: None,
        adapters: None, // Ollama's API has no such field
    }
}

// ------------------------------------------------------------------------------------------------ answer assembly

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

enum Piece {
    Think(String),
    Text(String),
}

/// Splits a leading `<think>...</think>` (the way Qwen3 and DeepSeek-R1 think inside the text) from the answer.
enum Splitter {
    Start(String),
    Think(String),
    /// `true` while the newlines right after `</think>` are still to be dropped
    Plain(bool),
}

impl Splitter {
    fn feed(&mut self, t: &str) -> Vec<Piece> {
        let mut out = Vec::new();
        match self {
            Splitter::Start(buf) => {
                buf.push_str(t);
                let trimmed = buf.trim_start();
                if trimmed.is_empty() || (THINK_OPEN.starts_with(trimmed) && trimmed.len() < THINK_OPEN.len()) {
                    return out;
                }
                if let Some(rest) = trimmed.strip_prefix(THINK_OPEN) {
                    let rest = rest.to_string();
                    *self = Splitter::Think(String::new());
                    return self.feed(&rest);
                }
                let all = std::mem::take(buf);
                *self = Splitter::Plain(false);
                out.push(Piece::Text(all));
            }
            Splitter::Think(hold) => {
                hold.push_str(t);
                if let Some(p) = hold.find(THINK_CLOSE) {
                    let (think, after) = (hold[..p].to_string(), hold[p + THINK_CLOSE.len()..].to_string());
                    if !think.is_empty() {
                        out.push(Piece::Think(think));
                    }
                    *self = Splitter::Plain(true);
                    out.extend(self.feed(&after));
                } else {
                    // keep the end that may still grow into `</think>`
                    let keep = (1..THINK_CLOSE.len()).rev().find(|&n| n <= hold.len() && hold.is_char_boundary(hold.len() - n) && hold.ends_with(&THINK_CLOSE[..n])).unwrap_or(0);
                    let cut = hold.len() - keep;
                    let emit: String = hold.drain(..cut).collect();
                    if !emit.is_empty() {
                        out.push(Piece::Think(emit));
                    }
                }
            }
            Splitter::Plain(strip) => {
                let t = if *strip { t.trim_start_matches('\n') } else { t };
                if !t.is_empty() {
                    *strip = false;
                    out.push(Piece::Text(t.to_string()));
                }
            }
        }
        out
    }

    fn flush(&mut self) -> Vec<Piece> {
        match std::mem::replace(self, Splitter::Plain(false)) {
            Splitter::Start(b) if !b.is_empty() => vec![Piece::Text(b)],
            Splitter::Think(h) if !h.is_empty() => vec![Piece::Think(h)],
            _ => vec![],
        }
    }
}

type ToolPlan = (tools::ToolFormat, Vec<String>, tools::ToolChoice);

/// Turns the engine's chunks into pieces of text, thinking and (at the end) tool calls.
struct Acc {
    split: Option<Splitter>,
    tool: Option<tools::ToolStream>,
    think: bool,
    finish: Option<String>,
    /// (prompt, completion) tokens as the engine counted them
    usage: Option<(u64, u64)>,
    chunks: u64,
    calls: Vec<Value>,
    error: Option<String>,
    first: Option<Instant>,
    closed: bool,
}

impl Acc {
    fn new(think: bool, tool: Option<ToolPlan>) -> Acc {
        Acc {
            split: think.then(|| Splitter::Start(String::new())),
            tool: tool.map(|(fmt, offered, _)| tools::ToolStream::new(&fmt, &offered)),
            think,
            finish: None,
            usage: None,
            chunks: 0,
            calls: vec![],
            error: None,
            first: None,
            closed: false,
        }
    }

    fn answer(&mut self, t: &str, out: &mut Vec<Piece>) {
        let live = match self.tool.as_mut() {
            Some(ts) if !t.is_empty() => ts.feed(t),
            _ => t.to_string(),
        };
        if !live.is_empty() {
            out.push(Piece::Text(live));
        }
    }

    fn route(&mut self, t: &str, out: &mut Vec<Piece>) {
        match self.split.as_mut() {
            Some(sp) => {
                for p in sp.feed(t) {
                    match p {
                        Piece::Think(x) => out.push(Piece::Think(x)),
                        Piece::Text(x) => self.answer(&x, out),
                    }
                }
            }
            None => self.answer(t, out),
        }
    }

    /// The answer is complete: flushes what was held back and reads the tool calls.
    fn close(&mut self, out: &mut Vec<Piece>) {
        if self.closed {
            return;
        }
        self.closed = true;
        if let Some(sp) = self.split.as_mut() {
            for p in sp.flush() {
                match p {
                    Piece::Think(x) => out.push(Piece::Think(x)),
                    Piece::Text(x) => self.answer(&x, out),
                }
            }
        }
        if let Some(mut ts) = self.tool.take() {
            let done = ts.finish(&mut openai::call_id);
            if !done.tail.is_empty() {
                out.push(Piece::Text(done.tail));
            }
            for (i, c) in done.outcome.calls.iter().enumerate() {
                let args: Value = serde_json::from_str(&c.arguments).ok().filter(Value::is_object).unwrap_or_else(|| json!({}));
                self.calls.push(json!({ "id": c.id, "function": { "index": i, "name": c.name, "arguments": args } }));
            }
        }
    }

    /// One chunk of the engine (`chat`: `delta.content`; otherwise a completion's `text`).
    fn feed(&mut self, v: &Value, chat: bool) -> Vec<Piece> {
        let mut out = Vec::new();
        if self.error.is_some() {
            return out;
        }
        if let Some(e) = crate::transcribe::engine_error(v) {
            self.error = Some(e);
            return out;
        }
        // the token count may come with the last chunk or after it (llama-server)
        if let Some(u) = openai::normalize_usage(v) {
            self.usage = Some((u["prompt_tokens"].as_u64().unwrap_or(0), u["completion_tokens"].as_u64().unwrap_or(0)));
        }
        if self.closed {
            return out;
        }
        let ch = &v["choices"][0];
        if chat {
            if let Some(r) = ch["delta"]["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
                if self.think {
                    self.first.get_or_insert_with(Instant::now);
                    out.push(Piece::Think(r.to_string()));
                }
            }
        }
        let text = if chat { ch["delta"]["content"].as_str() } else { ch["text"].as_str() };
        if let Some(t) = text.filter(|t| !t.is_empty()) {
            self.first.get_or_insert_with(Instant::now);
            self.chunks += 1;
            self.route(t, &mut out);
        }
        if let Some(f) = ch["finish_reason"].as_str() {
            self.finish = Some(f.to_string());
            self.close(&mut out);
        }
        out
    }

    /// The stream ended: the closing pieces, or the error.
    fn end(&mut self) -> Vec<Piece> {
        let mut out = Vec::new();
        if self.error.is_none() && self.finish.is_none() {
            self.error = Some("The engine stopped before finishing the answer.".into());
        }
        if self.error.is_none() {
            self.close(&mut out);
        }
        out
    }

    fn done_reason(&self) -> &'static str {
        if self.finish.as_deref() == Some("length") {
            "length"
        } else {
            "stop"
        }
    }
}

/// One object of the answer: `message` (chat) or `response` (generate).
fn frame(kind: Kind, model: &str, text: &str, thinking: &str, calls: &[Value]) -> Value {
    match kind {
        Kind::Chat => {
            let mut m = json!({ "role": "assistant", "content": text });
            if !thinking.is_empty() {
                m["thinking"] = json!(thinking);
            }
            if !calls.is_empty() {
                m["tool_calls"] = json!(calls);
            }
            json!({ "model": model, "created_at": created_at(), "message": m })
        }
        Kind::Generate => {
            let mut o = json!({ "model": model, "created_at": created_at(), "response": text });
            if !thinking.is_empty() {
                o["thinking"] = json!(thinking);
            }
            o
        }
    }
}

struct Timing {
    t0: Instant,
    started: Instant,
}

/// The last object: `done`, the reason and the counts and durations (nanoseconds, as Ollama). `prompt_eval_count` is only there when
/// the engine reported it; `eval_count` falls back to the number of text chunks. `load_duration` is the time the request spent before
/// the engine started (model swap and checks): an approximation of Ollama's field.
fn done_frame(kind: Kind, model: &str, acc: &Acc, t: &Timing, text: &str, thinking: &str, calls: &[Value]) -> Value {
    let mut o = frame(kind, model, text, thinking, calls);
    o["done"] = json!(!planted(1));
    o["done_reason"] = json!(acc.done_reason());
    let now = Instant::now();
    let first = acc.first.unwrap_or(now);
    o["total_duration"] = json!(ns(now.duration_since(t.t0)));
    o["load_duration"] = json!(ns(t.started.duration_since(t.t0)));
    if let Some((p, _)) = acc.usage {
        o["prompt_eval_count"] = json!(p);
    }
    o["prompt_eval_duration"] = json!(ns(first.saturating_duration_since(t.started)));
    o["eval_count"] = json!(acc.usage.map_or(acc.chunks, |(_, c)| c));
    o["eval_duration"] = json!(ns(now.saturating_duration_since(first)));
    o
}

fn line(v: &Value) -> Bytes {
    Bytes::from(format!("{v}\n"))
}

fn with_ignored(mut r: Response, ignored: &[String]) -> Response {
    if !ignored.is_empty() {
        if let Ok(v) = HeaderValue::from_str(&ignored.join(",")) {
            r.headers_mut().insert(HeaderName::from_static("x-buriti-ignored-options"), v);
        }
    }
    r
}

fn ndjson_response(body: impl Stream<Item = Bytes> + Send + 'static) -> Response {
    let body = body.map(Ok::<_, std::convert::Infallible>);
    Response::builder()
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(axum::body::Body::from_stream(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

struct Live {
    events: Pin<Box<dyn Stream<Item = Value> + Send>>,
    acc: Acc,
    queue: VecDeque<Bytes>,
    over: bool,
    kind: Kind,
    chat: bool,
    model: String,
    timing: Timing,
}

fn emit(l: &mut Live, pieces: Vec<Piece>) {
    for p in pieces {
        let f = match p {
            Piece::Text(t) => frame(l.kind, &l.model, &t, "", &[]),
            Piece::Think(t) => frame(l.kind, &l.model, "", &t, &[]),
        };
        let mut f = f;
        f["done"] = json!(false);
        l.queue.push_back(line(&f));
    }
}

fn finish_stream(l: &mut Live) {
    let calls = std::mem::take(&mut l.acc.calls);
    if let Some(e) = l.acc.error.clone() {
        l.queue.push_back(line(&json!({ "error": e })));
    } else {
        if !calls.is_empty() {
            let mut f = frame(l.kind, &l.model, "", "", &calls);
            f["done"] = json!(false);
            l.queue.push_back(line(&f));
        }
        let d = done_frame(l.kind, &l.model, &l.acc, &l.timing, "", "", &[]);
        l.queue.push_back(line(&d));
    }
    l.over = true;
}

// ------------------------------------------------------------------------------------------------ chat and generate

/// `POST /api/chat`
pub async fn chat(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad(e);
    }
    match convert_chat(&body) {
        Ok(c) => respond(&st, Kind::Chat, c, &raw).await,
        Err(e) => bad(e),
    }
}

/// `POST /api/generate`
async fn generate(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad(e);
    }
    match convert_generate(&body) {
        Ok(c) => respond(&st, Kind::Generate, c, &raw).await,
        Err(e) => bad(e),
    }
}

async fn respond(st: &Shared, kind: Kind, mut conv: Conv, raw: &[u8]) -> Response {
    let t0 = Instant::now();
    let mut ignored = std::mem::take(&mut conv.ignored);
    if let Some(n) = conv.num_ctx {
        if n != st.settings.read().await.ctx_size as u64 {
            ignored.push("num_ctx".into());
        }
    }
    let r = run(st, kind, conv, raw, t0).await;
    with_ignored(r, &ignored)
}

async fn run(st: &Shared, kind: Kind, conv: Conv, raw: &[u8], t0: Instant) -> Response {
    let model_req = conv.model.clone();
    if conv.load_only {
        // an empty request only loads the model; with `keep_alive` 0 it unloads it again (what `ollama stop` sends)
        let keep = crate::idle::parse_keep_alive(&conv.chat).ok().flatten();
        return match openai::ready_engine_for(st, model_req.as_deref()).await {
            Ok((e, lease)) => {
                let served = lease.served();
                drop(lease);
                e.apply_keep_alive(keep).await;
                let unload = keep == Some(crate::idle::KeepAlive::For(std::time::Duration::ZERO));
                let model = match served {
                    Some(m) => m,
                    None => openai::model_id(&*st.settings.read().await),
                };
                let mut o = frame(kind, &model, "", "", &[]);
                o["done"] = json!(true);
                o["done_reason"] = json!(if unload { "unload" } else { "load" });
                Json(o).into_response()
            }
            Err(r) => convert_error(r).await,
        };
    }
    let mut chat = conv.chat.clone();
    if let Some(m) = &model_req {
        chat["model"] = json!(m);
    }
    let is_chat = conv.completion.is_none();
    let (upstream, tool, served): (ByteStream, Option<ToolPlan>, Option<String>) = match &conv.completion {
        None => match openai::start_chat(st, chat, raw_for_tools(raw)).await {
            Ok(run) => (run.upstream, run.tool, run.served),
            Err(r) => return convert_error(r).await,
        },
        Some((prompt, suffix)) => {
            let (engine, lease) = match openai::ready_engine_for(st, model_req.as_deref()).await {
                Ok(e) => e,
                Err(r) => return convert_error(r).await,
            };
            engine.set_keep_alive(crate::idle::parse_keep_alive(&chat).ok().flatten());
            let req = CompletionRequest {
                prompt: prompt.clone(),
                suffix: suffix.clone(),
                temperature: chat.get("temperature").and_then(Value::as_f64).map(|v| v as f32),
                max_tokens: chat.get("max_tokens").and_then(Value::as_u64).map(|n| n.min(u32::MAX as u64) as u32),
                stop: chat.get("stop").and_then(Value::as_array).map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default(),
                sampling: sampling_of(&chat),
                max_prompt_tokens: suffix.as_ref().map(|_| crate::engine::FIM_DEFAULT_PROMPT_TOKENS),
            };
            let served = lease.served();
            match engine.complete(req).await {
                Ok(s) => (lease.hold(s), None, served),
                Err(e) => return convert_error(openai::engine_failure(e)).await,
            }
        }
    };
    let started = Instant::now();
    let model = match served {
        Some(m) => m,
        None => openai::model_id(&*st.settings.read().await),
    };
    let timing = Timing { t0, started };
    let mut acc = Acc::new(conv.think, tool);
    let events: Pin<Box<dyn Stream<Item = Value> + Send>> = Box::pin(sse_events(upstream));
    if conv.stream {
        let live = Live { events, acc, queue: VecDeque::new(), over: false, kind, chat: is_chat, model, timing };
        let body = stream::unfold(live, |mut l| async move {
            loop {
                if let Some(b) = l.queue.pop_front() {
                    return Some((b, l));
                }
                if l.over {
                    return None;
                }
                match l.events.next().await {
                    Some(v) => {
                        let ps = l.acc.feed(&v, l.chat);
                        emit(&mut l, ps);
                        if l.acc.error.is_some() {
                            finish_stream(&mut l);
                        }
                    }
                    None => {
                        let ps = l.acc.end();
                        emit(&mut l, ps);
                        finish_stream(&mut l);
                    }
                }
            }
        });
        return ndjson_response(body);
    }
    let (mut text, mut thinking) = (String::new(), String::new());
    let mut events = events;
    let mut take = |ps: Vec<Piece>| {
        for p in ps {
            match p {
                Piece::Text(t) => text.push_str(&t),
                Piece::Think(t) => thinking.push_str(&t),
            }
        }
    };
    while let Some(v) = events.next().await {
        take(acc.feed(&v, is_chat));
        if acc.error.is_some() {
            break;
        }
    }
    take(acc.end());
    if let Some(e) = &acc.error {
        return err(engine_failure_status(e), e.clone());
    }
    let calls = std::mem::take(&mut acc.calls);
    Json(done_frame(kind, &model, &acc, &timing, &text, &thinking, &calls)).into_response()
}

/// `tools::plan` reads `tools` out of the raw body to keep the key order the template shows; the Ollama body has the same
/// `tools` member, so it goes as it came.
fn raw_for_tools(raw: &[u8]) -> &[u8] {
    raw
}

// ------------------------------------------------------------------------------------------------ embeddings

async fn embed_via_core(st: &Shared, body: Value) -> Result<(Value, std::time::Duration), Response> {
    let t0 = Instant::now();
    let r = crate::embeddings::handler(State(st.clone()), HeaderMap::new(), Bytes::from(body.to_string())).await;
    if !r.status().is_success() {
        return Err(convert_error(r).await);
    }
    let bytes = axum::body::to_bytes(r.into_body(), 256 << 20).await.map_err(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "Could not read the embeddings."))?;
    let v: Value = serde_json::from_slice(&bytes).map_err(|_| err(StatusCode::INTERNAL_SERVER_ERROR, "Could not read the embeddings."))?;
    Ok((v, t0.elapsed()))
}

fn vectors_of(v: &Value) -> Vec<Value> {
    v["data"].as_array().map(|a| a.iter().map(|d| d["embedding"].clone()).collect()).unwrap_or_default()
}

/// `POST /api/embed`: `input` is a text or a list of texts; vectors are normalized. `truncate` is accepted, but a text longer than the
/// model takes is an error here (it is never cut).
async fn embed(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad(e);
    }
    if let Err(e) = reject_unknown(&body, &["model", "input", "truncate", "options", "keep_alive", "dimensions"]) {
        return bad(e);
    }
    if let Err(e) = check_keep_alive(&body) {
        return bad(e);
    }
    if body.get("truncate").is_some_and(|t| !t.is_null() && !t.is_boolean()) {
        return bad("`truncate` must be true or false.");
    }
    let model = match model_name(&body) {
        Ok(m) => m,
        Err(e) => return bad(e),
    };
    let mut core = json!({ "input": body.get("input").cloned().unwrap_or(Value::Null), "normalize": true });
    if let Some(m) = model {
        core["model"] = json!(m);
    }
    if let Some(d) = body.get("dimensions").filter(|d| !d.is_null()) {
        core["dimensions"] = d.clone();
    }
    carry_keep_alive(&body, &mut core);
    // `options` change nothing for embeddings: they are validated and listed as ignored
    let mut ignored: Vec<String> = Vec::new();
    let mut scratch = json!({});
    if let Err(e) = apply_options(body.get("options").unwrap_or(&Value::Null), &mut scratch, &mut ignored, &mut None) {
        return bad(e);
    }
    if let Some(o) = body.get("options").and_then(Value::as_object) {
        ignored.extend(o.keys().filter(|k| ["temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty", "seed", "num_predict", "stop", "mirostat", "tfs_z", "typical_p"].contains(&k.as_str())).cloned());
    }
    match embed_via_core(&st, core).await {
        Ok((v, took)) => {
            let out = json!({
                "model": v["model"],
                "embeddings": vectors_of(&v),
                "total_duration": ns(took),
                "prompt_eval_count": v["usage"]["prompt_tokens"],
            });
            with_ignored(Json(out).into_response(), &ignored)
        }
        Err(r) => r,
    }
}

/// `POST /api/embeddings` (the older route): `prompt` is one text; the vector is not normalized.
async fn embeddings_legacy(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let mut body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad(e);
    }
    if let Err(e) = reject_unknown(&body, &["model", "prompt", "options", "keep_alive"]) {
        return bad(e);
    }
    if let Err(e) = check_keep_alive(&body) {
        return bad(e);
    }
    let model = match model_name(&body) {
        Ok(m) => m,
        Err(e) => return bad(e),
    };
    let Some(prompt) = body.get("prompt").and_then(Value::as_str) else { return bad("`prompt` must be a string.") };
    let mut core = json!({ "input": prompt, "normalize": false });
    if let Some(m) = model {
        core["model"] = json!(m);
    }
    carry_keep_alive(&body, &mut core);
    match embed_via_core(&st, core).await {
        Ok((v, _)) => Json(json!({ "embedding": vectors_of(&v).into_iter().next().unwrap_or(Value::Null) })).into_response(),
        Err(r) => r,
    }
}

// ------------------------------------------------------------------------------------------------ models

struct Local {
    name: String,
    size: u64,
    modified: i64,
    entry: Option<&'static crate::catalog::CatalogEntry>,
}

/// The quantization of a file name (`...-Q4_K_M.gguf`): its last dash-separated part that looks like one.
pub(crate) fn quant_of(file: &str) -> String {
    let stem = file.strip_suffix(".gguf").or_else(|| file.strip_suffix(".GGUF")).unwrap_or(file);
    stem.rsplit('-')
        .find(|s| {
            let u = s.to_ascii_uppercase();
            let digit_after = |p: &str| u.strip_prefix(p).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
            digit_after("Q") || digit_after("IQ") || matches!(u.as_str(), "F16" | "F32" | "BF16" | "MXFP4")
        })
        .map(str::to_ascii_uppercase)
        .unwrap_or_default()
}

fn local_models(st: &crate::server::AppState, loaded: &str) -> Vec<Local> {
    let mut out: Vec<Local> = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&st.paths.models) {
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let p = e.path();
            if !crate::config::valid_model_name(&name) || !name.to_ascii_lowercase().ends_with(".gguf") || crate::split::is_later_shard(&name) || !crate::config::is_gguf(&p) {
                continue;
            }
            let md = e.metadata().ok();
            let modified = md.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs() as i64);
            let entry = crate::catalog::CATALOG.iter().find(|c| c.file == name);
            out.push(Local { name, size: md.map_or(0, |m| m.len()), modified, entry });
        }
    }
    if crate::hfmodel::gate::mlx_supported() {
        for n in crate::v1_swap::installed_ids(&st.paths).into_iter().filter(|n| !n.to_ascii_lowercase().ends_with(".gguf")) {
            out.push(Local { name: n, size: 0, modified: 0, entry: None });
        }
    }
    // a model loaded by path (outside the models folder)
    if !loaded.is_empty() && !out.iter().any(|l| l.name == loaded) {
        out.push(Local { name: loaded.to_string(), size: 0, modified: 0, entry: None });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn details(l: &Local) -> Value {
    json!({
        "parent_model": "",
        "format": "gguf",
        "family": "",
        "families": null,
        "parameter_size": l.entry.map_or("", |e| e.params),
        "quantization_level": quant_of(&l.name),
    })
}

fn digest(l: &Local) -> String {
    l.entry.map(|e| format!("sha256:{}", e.sha256)).unwrap_or_default()
}

/// `GET /api/tags`: the models of the models folder (every `.gguf`, embedding models too, as Ollama lists them).
async fn tags(State(st): State<Shared>) -> Response {
    let loaded = openai::model_id(&*st.settings.read().await);
    let mut models: Vec<Value> = local_models(&st, &loaded)
        .iter()
        .map(|l| json!({ "name": l.name, "model": l.name, "modified_at": rfc3339(l.modified, 0), "size": l.size, "digest": digest(l), "details": details(l) }))
        .collect();
    // named custom models (`named_models.rs`): the chat route takes them as `model`
    for (name, base) in crate::named_models::listed(&st.paths) {
        models.push(json!({ "name": name, "model": name, "modified_at": rfc3339(0, 0), "size": 0, "digest": "", "details": { "parent_model": base, "format": "gguf", "family": "", "families": null, "parameter_size": "", "quantization_level": "" } }));
    }
    Json(json!({ "models": models })).into_response()
}

/// `POST /api/show`
async fn show(State(st): State<Shared>, raw: Bytes) -> Response {
    let body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    let name = body.get("model").or_else(|| body.get("name"));
    let Some(Value::String(n)) = name else { return bad("`model` is required.") };
    let n = n.trim();
    let n = n.strip_suffix(":latest").unwrap_or(n);
    let loaded = openai::model_id(&*st.settings.read().await);
    let want = if n.eq_ignore_ascii_case("buriti") { loaded.clone() } else { n.to_string() };
    let all = local_models(&st, &loaded);
    let found = all.iter().find(|l| l.name == want || l.entry.is_some_and(|e| e.id == want));
    let Some(l) = found else { return err(StatusCode::NOT_FOUND, format!("model '{n}' not found")) };
    let mut caps: Vec<&str> = Vec::new();
    if l.entry.is_some_and(|e| e.embedding) {
        // a model that only translates (a64) neither chats nor makes vectors
        if l.entry.is_some_and(|e| !e.translation) {
            caps.push("embedding");
        }
    } else {
        caps.push("completion");
        if l.entry.is_some_and(|e| e.thinking) {
            caps.push("thinking");
        }
        // what the engine says it takes is only known for the model that is loaded
        if l.name == loaded {
            let e = active(&st).await;
            if matches!(e.status().await.state, "ready" | "sleeping") {
                if matches!(e.tool_support(), tools::ToolSupport::Yes(_) | tools::ToolSupport::Generic(_)) {
                    caps.push("tools");
                }
                if e.vision().is_some() {
                    caps.push("vision");
                }
            }
        }
    }
    let lic = l.entry.map_or("", |e| e.license);
    Json(json!({
        "license": lic,
        "modelfile": "",
        "parameters": "",
        "template": "",
        "details": details(l),
        "model_info": { "general.file_name": l.name, "general.size_bytes": l.size },
        "capabilities": caps,
        "modified_at": rfc3339(l.modified, 0),
    }))
    .into_response()
}

/// `GET /api/ps`: the loaded model; `expires_at` is when the idle unload takes it out of memory (the same time `/api/loaded` shows).
/// A model unloaded for being idle is not in memory, so it is not listed.
async fn ps(State(st): State<Shared>) -> Response {
    let loaded = openai::model_id(&*st.settings.read().await);
    let e = active(&st).await;
    let extras = crate::resident::loaded(&st).await;
    if (loaded.is_empty() || e.status().await.state != "ready") && extras.is_empty() {
        return Json(json!({ "models": [] })).into_response();
    }
    let all = local_models(&st, &loaded);
    let size = st.settings.read().await.model_file(&st.paths).ok().map_or(0, |p| crate::fit::weights_bytes_of(&p));
    let l = all.iter().find(|l| l.name == loaded);
    let d = l.map(details).unwrap_or_else(|| json!({ "parent_model": "", "format": "gguf", "family": "", "families": null, "parameter_size": "", "quantization_level": quant_of(&loaded) }));
    let dg = l.map(digest).unwrap_or_default();
    let mut models = vec![];
    if !loaded.is_empty() && e.status().await.state == "ready" {
        models.push(json!({ "name": loaded, "model": loaded, "size": size, "digest": dg, "details": d, "expires_at": crate::devpanel::expires_at(e.keep_info().as_ref(), crate::devpanel::now_secs()), "size_vram": 0 }));
    }
    // the extra resident models
    for x in extras {
        let l = all.iter().find(|l| l.name == x.model);
        let d = l.map(details).unwrap_or_else(|| json!({ "parent_model": "", "format": "gguf", "family": "", "families": null, "parameter_size": "", "quantization_level": quant_of(&x.model) }));
        let dg = l.map(digest).unwrap_or_default();
        let size = crate::fit::weights_bytes_of(&st.paths.models.join(&x.model));
        models.push(json!({ "name": x.model, "model": x.model, "size": size, "digest": dg, "details": d, "expires_at": crate::devpanel::expires_at(x.info.as_ref(), crate::devpanel::now_secs()), "size_vram": 0 }));
    }
    Json(json!({ "models": models })).into_response()
}

/// `GET /api/version`: Buriti's own version (not an Ollama one).
async fn version() -> Response {
    Json(json!({ "version": env!("CARGO_PKG_VERSION") })).into_response()
}

// ------------------------------------------------------------------------------------------------ pull

/// One progress object of a pull, from the state of the download job.
pub(crate) fn pull_line(p: &crate::download::Progress, sha256: &str) -> Value {
    match p.state {
        "done" => json!({ "status": "success" }),
        "error" => json!({ "error": p.message.clone().unwrap_or_else(|| "The download failed.".into()) }),
        _ => json!({ "status": format!("pulling {}", p.id), "digest": format!("sha256:{sha256}"), "total": p.total, "completed": p.done }),
    }
}

/// `POST /api/pull`: only a model of Buriti's catalog, through the same download path as the Models tab (the SHA-256 of the catalog is
/// checked before the file is kept). A Hugging Face address or any other name is refused.
async fn pull(State(st): State<Shared>, raw: Bytes) -> Response {
    let body = match parse_obj(&raw) {
        Ok(b) => b,
        Err(r) => return r,
    };
    if let Err(e) = reject_unknown(&body, &["model", "name", "stream", "insecure"]) {
        return bad(e);
    }
    if body.get("insecure").and_then(Value::as_bool) == Some(true) {
        return bad("`insecure` is not supported: downloads are always verified.");
    }
    let stream_out = match parse_stream(&body) {
        Ok(s) => s,
        Err(e) => return bad(e),
    };
    let Some(Value::String(n)) = body.get("model").or_else(|| body.get("name")) else { return bad("`model` is required.") };
    let n = n.trim();
    let n = n.strip_suffix(":latest").unwrap_or(n);
    let Some(entry) = crate::catalog::find(n) else {
        if n.contains('/') || n.contains("hf.co") || n.contains("huggingface") {
            return err(
                StatusCode::NOT_IMPLEMENTED,
                "Pulling from a Hugging Face address through the API is not implemented in this version: add it in the Models tab of Buriti (it checks the SHA-256 the same way), then use the file name here.",
            );
        }
        return err(StatusCode::NOT_FOUND, format!("model '{n}' was not found in the Buriti catalog (GET /api/tags lists what is installed; the catalog ids are in the Models tab)."));
    };
    let installed = st.paths.models.join(entry.file).is_file();
    let running = st.downloads.list().iter().any(|p| p.id == entry.id && p.state == "running");
    if !installed && !running {
        if let Err(e) = st.downloads.start_model(st.paths.clone(), entry) {
            return err(StatusCode::INTERNAL_SERVER_ERROR, crate::errcode::english(&e));
        }
    }
    let id = entry.id;
    let sha = entry.sha256;
    // the job in the registry may be an old finished one for a model already installed: an installed file is success at once
    let poll = move |st: Shared| async move { st.downloads.list().into_iter().find(|p| p.id == id) };
    if !stream_out {
        if installed {
            return Json(json!({ "status": "success" })).into_response();
        }
        loop {
            match poll(st.clone()).await {
                Some(p) if p.state == "done" => return Json(json!({ "status": "success" })).into_response(),
                Some(p) if p.state == "error" => return err(StatusCode::INTERNAL_SERVER_ERROR, p.message.unwrap_or_else(|| "The download failed.".into())),
                _ => tokio::time::sleep(std::time::Duration::from_millis(500)).await,
            }
        }
    }
    struct P {
        st: Shared,
        first: bool,
        over: bool,
        installed: bool,
    }
    let body = stream::unfold(P { st, first: true, over: false, installed }, move |mut s| async move {
        if s.over {
            return None;
        }
        if s.first {
            s.first = false;
            return Some((line(&json!({ "status": "pulling manifest" })), s));
        }
        if s.installed {
            s.over = true;
            return Some((line(&json!({ "status": "success" })), s));
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        let p = poll(s.st.clone()).await;
        let v = match &p {
            Some(p) => pull_line(p, sha),
            None => json!({ "status": format!("pulling {id}"), "digest": format!("sha256:{sha}") }),
        };
        if v.get("status").and_then(Value::as_str) == Some("success") || v.get("error").is_some() {
            s.over = true;
        }
        Some((line(&v), s))
    });
    ndjson_response(body)
}

#[cfg(test)]
#[path = "ollama_http_tests.rs"]
mod tests;
