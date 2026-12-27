//! Named custom models, Modelfile style (a18): a NAME that any API client can pass as `model`, standing for an existing base model plus a
//! saved system prompt and sampling parameters.
//!
//! - Stored as plain JSON in `buriti-data/named-models.json` (next to `settings.json`; NOT in the encrypted history). Written atomically.
//! - `POST /v1/chat/completions`, `/v1/messages` (Anthropic), `/v1/responses` and the Ollama chat route take the name as `model`:
//!   `openai::start_chat` calls [`resolve_body`] first, which swaps the name for the base model and merges the stored values into the
//!   request body. `v1_swap::acquire` calls [`redirect`] so the routes that do not go through `start_chat` (completions, `count_tokens`,
//!   embeddings, Ollama generate) at least run on the base model (they do not get the stored system prompt or parameters).
//! - Merge rule (tested): every value the REQUEST carries (not null) wins over the stored one. The stored system prompt is PREPENDED as
//!   the first message only when the request has no `system` or `developer` message of its own; if it has one, the stored prompt is
//!   not used at all (no concatenation). `stop` is all or nothing: the request's list, if present, replaces the stored list.
//! - Deleting a name only removes the entry; the base model file is never touched. A name whose base model cannot be used answers 404
//!   with the code `named_model_base_missing` and a message that names both.
//! - CRUD under `/api/named-models` (session token). The network gate classifies the path as `Manage`: loopback only (`lan.rs`).
//!
//! A35-DECIDE: a name may also carry `ctx` (context size, 256 to 32768) and `template` (`auto` or `generic`). On a chat route the name's
//! values are written into the Settings (`chat_template` has no control on the Settings page) and, when the base model is the one loaded, the
//! engine restarts with them (`v1_swap::apply_runtime`); when another model is loaded the normal swap loads the base with them. They STAY
//! after the request: a request for another name or a plain model does not put the old values back. Only the chat routes apply them
//! (completions, embeddings and `count_tokens` only find the base model).

use std::sync::Mutex;

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, put},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::{
    config::{Paths, Settings},
    errcode::coded,
    server::Shared,
    v1_swap::{self, Resolved, SwapErr},
};

pub const FILE: &str = "named-models.json";
pub const MAX_NAMED: usize = 64;
pub const MAX_NAME: usize = 48;
pub const MAX_SYSTEM_CHARS: usize = 20_000;
pub const MAX_STOPS: usize = 8;
pub const MAX_STOP_CHARS: usize = 64;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Named {
    pub name: String,
    /// the base model: a catalog id or a model file name of the models folder (what `GET /v1/models` lists)
    pub base: String,
    pub system: String,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub repeat_penalty: Option<f64>,
    pub stop: Vec<String>,
    /// A35-DECIDE: the context size (tokens) this name wants, `None` = leave the Settings value alone. Applied when the name is used on a chat route.
    pub ctx: Option<u32>,
    /// A35-DECIDE: the chat template this name wants: `auto` or `generic` (the own engine writes the prompt from the Jinja template of the file);
    /// `None` = leave the Settings value alone. The llama.cpp engine ignores it.
    pub template: Option<String>,
}

/// The ids `template` may have.
pub const TEMPLATES: [&str; 2] = ["auto", "generic"];
/// The context sizes `ctx` may have (the range `Settings::sanitize` keeps).
pub const CTX_MIN: u32 = 256;
pub const CTX_MAX: u32 = 32768;

/// Test only: `BURITI_PLANT_A35_DECIDE=<n>` (ids 6, 11, 12 and 13 live here; see `ollama_delete::plant`).
fn a35(n: u32) -> bool {
    crate::ollama_delete::plant(n)
}

/// Test only: `BURITI_PLANT_A18_NAMED=<n>` plants defect `n` in this code; never true outside the tests.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A18_NAMED").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

// ------------------------------------------------------------------------------------------------ storage

static LOCK: Mutex<()> = Mutex::new(());

fn file(paths: &Paths) -> std::path::PathBuf {
    paths.home.join(FILE)
}

/// The saved list; a missing or unreadable file is an empty list.
pub fn load(paths: &Paths) -> Vec<Named> {
    let Ok(text) = std::fs::read_to_string(file(paths)) else { return Vec::new() };
    serde_json::from_str::<Value>(&text).ok().and_then(|v| serde_json::from_value::<Vec<Named>>(v["models"].clone()).ok()).unwrap_or_default()
}

fn save(paths: &Paths, list: &[Named]) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&json!({ "models": list })).map_err(|e| e.to_string())?;
    let _ = std::fs::create_dir_all(&paths.home);
    crate::fsafe::write_atomic_with(&file(paths), text.as_bytes(), true).map_err(|e| e.to_string())
}

// ------------------------------------------------------------------------------------------------ validation

fn err_name(detail: &str) -> String {
    coded("err_nm_name", &[detail], format!("This name cannot be used: {detail}"))
}

fn err_invalid(detail: &str) -> String {
    coded("err_nm_invalid", &[detail], format!("Invalid value: {detail}"))
}

/// The name itself: length, characters and the words that already mean something to the API. Collisions with real model ids are
/// checked by [`collides`].
pub fn check_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.chars().count() > MAX_NAME {
        return Err(err_name(&format!("1 to {MAX_NAME} characters")));
    }
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    if !first_ok || !name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')) {
        return Err(err_name("letters, digits, dot, underscore and dash only, starting with a letter or digit"));
    }
    let low = name.to_ascii_lowercase();
    // `buriti` and `claude...` already mean "the loaded model" on the API; a `.gguf` name is a file; the Ollama routes cut a `:latest` tag (no colon is allowed here)
    if !plant(4) && (low == "buriti" || low.starts_with("claude")) {
        return Err(err_name("reserved (it already means the loaded model)"));
    }
    if low.ends_with(".gguf") {
        return Err(err_name("it must not look like a model file"));
    }
    Ok(())
}

/// Does `name` equal (ignoring case) a real model: a catalog id or file, an installed model, or the loaded one?
pub fn collides(paths: &Paths, loaded: &str, name: &str) -> bool {
    let same = |s: &str| s.eq_ignore_ascii_case(name);
    crate::catalog::CATALOG.iter().any(|e| same(e.id) || same(e.file)) || v1_swap::installed_ids(paths).iter().any(|i| same(i)) || (!loaded.is_empty() && same(loaded))
}

fn num_in(name: &str, v: Option<f64>, lo: f64, hi: f64, open_low: bool) -> Result<(), String> {
    match v {
        None => Ok(()),
        Some(x) if x.is_finite() && x <= hi && (if open_low { x > lo } else { x >= lo }) => Ok(()),
        Some(_) => Err(err_invalid(&format!("{name} must be from {lo} to {hi}"))),
    }
}

/// Trims and checks the values (not the name, not the base).
pub fn normalize(n: &mut Named) -> Result<(), String> {
    n.system = n.system.trim().to_string();
    if n.system.chars().count() > MAX_SYSTEM_CHARS {
        return Err(err_invalid(&format!("the system prompt is longer than {MAX_SYSTEM_CHARS} characters")));
    }
    num_in("temperature", n.temperature, 0.0, 2.0, false)?;
    num_in("top_p", n.top_p, 0.0, 1.0, false)?;
    num_in("repeat_penalty", n.repeat_penalty, 0.0, 4.0, true)?;
    if n.top_k.is_some_and(|k| k > 100_000) {
        return Err(err_invalid("top_k must be from 0 to 100000"));
    }
    if !a35(11) && n.ctx.is_some_and(|c| !(CTX_MIN..=CTX_MAX).contains(&c)) {
        return Err(err_invalid(&format!("ctx must be from {CTX_MIN} to {CTX_MAX}")));
    }
    if let Some(t) = n.template.as_mut() {
        *t = t.trim().to_ascii_lowercase();
        if t.is_empty() {
            n.template = None;
        }
    }
    if !a35(12) && n.template.as_deref().is_some_and(|t| !TEMPLATES.contains(&t)) {
        return Err(err_invalid(&format!("template must be one of: {}", TEMPLATES.join(", "))));
    }
    n.stop.retain(|s| !s.is_empty());
    if n.stop.len() > MAX_STOPS || n.stop.iter().any(|s| s.chars().count() > MAX_STOP_CHARS) {
        return Err(err_invalid(&format!("at most {MAX_STOPS} stop strings of {MAX_STOP_CHARS} characters")));
    }
    Ok(())
}

fn base_reason(e: &SwapErr) -> String {
    match e {
        SwapErr::NotInstalled(_) => "it is not installed".into(),
        SwapErr::Unknown(_) => "it is not a model of this server".into(),
        SwapErr::NotChat(_) => "it is not a chat model".into(),
        other => other.code().to_string(),
    }
}

/// Can the base model of `n` serve a request now? The same resolution the `/v1` model switch uses (installed, chat model, engine).
pub fn check_base(paths: &Paths, cur: &Settings, n: &Named) -> Result<(), String> {
    if plant(5) {
        return Ok(());
    }
    match v1_swap::resolve(paths, cur, Some(&n.base)) {
        Ok(Resolved::Current | Resolved::Other(_)) => Ok(()),
        Err(e) => Err(format!("The named model `{}` is built on `{}`, which cannot be used ({}). Install the base model in the Models tab or edit the named model.", n.name, n.base, base_reason(&e))),
    }
}

// ------------------------------------------------------------------------------------------------ the merge

fn set_default(o: &mut Map<String, Value>, key: &str, v: Value) {
    if plant(1) || o.get(key).is_none_or(Value::is_null) {
        o.insert(key.to_string(), v);
    }
}

/// Puts the stored values into a chat body (see the module notes for the rule) and points `model` at the base model.
pub fn merge(n: &Named, body: &mut Value) {
    let Some(o) = body.as_object_mut() else { return };
    o.insert("model".into(), json!(n.base));
    if let Some(x) = n.temperature {
        set_default(o, "temperature", json!(x));
    }
    if let Some(x) = n.top_p {
        set_default(o, "top_p", json!(x));
    }
    if let Some(x) = n.top_k {
        set_default(o, "top_k", json!(x));
    }
    if let Some(x) = n.repeat_penalty {
        set_default(o, "repeat_penalty", json!(x));
    }
    if !n.stop.is_empty() {
        if plant(3) {
            o.insert("stop".into(), json!(n.stop)); // planted: the stored list replaces the request's
        } else if o.get("stop").is_none_or(Value::is_null) {
            o.insert("stop".into(), json!(n.stop));
        }
    }
    if !n.system.is_empty() {
        let has_own = o.get("messages").and_then(Value::as_array).is_some_and(|m| m.iter().any(|x| matches!(x["role"].as_str(), Some("system" | "developer"))));
        if !has_own || plant(2) {
            if let Some(Value::Array(m)) = o.get_mut("messages") {
                m.insert(0, json!({ "role": "system", "content": n.system }));
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the API side

fn base_missing(msg: String) -> Response {
    (StatusCode::NOT_FOUND, Json(json!({ "error": { "message": msg, "type": "model_not_found", "param": "model", "code": "named_model_base_missing" } }))).into_response()
}

/// The saved entry a request's `model` names (exact, after trimming).
fn find(paths: &Paths, requested: Option<&str>) -> Option<Named> {
    let r = requested.map(str::trim).filter(|r| !r.is_empty())?;
    load(paths).into_iter().find(|n| n.name == r)
}

/// If `requested` is a named model: its base model name (after checking the base can be used). `Ok(None)`: not a named model.
pub async fn redirect(st: &Shared, requested: Option<&str>) -> Result<Option<String>, Response> {
    let Some(n) = find(&st.paths, requested) else { return Ok(None) };
    let cur = st.settings.read().await.clone();
    check_base(&st.paths, &cur, &n).map_err(base_missing)?;
    Ok(Some(n.base))
}

/// Start of every chat request (`openai::start_chat`): a named `model` becomes its base model and the stored values are merged in.
pub async fn resolve_body(st: &Shared, body: &mut Value) -> Result<(), Response> {
    let Some(n) = find(&st.paths, body.get("model").and_then(Value::as_str)) else { return Ok(()) };
    let cur = st.settings.read().await.clone();
    check_base(&st.paths, &cur, &n).map_err(base_missing)?;
    merge(&n, body);
    // A35-DECIDE: the context size and the chat template of the name (the settings change and the engine restarts only when they differ)
    if !a35(13) && (n.ctx.is_some() || n.template.is_some()) {
        crate::v1_swap::apply_runtime(st, &n.base, n.ctx, n.template.as_deref()).await?;
    }
    Ok(())
}

/// Removes the entry called `name` (exact); the base model is never touched. `Ok(false)` = there is no such name (A35-DECIDE, Ollama `DELETE /api/delete`).
pub fn remove(paths: &Paths, name: &str) -> Result<bool, String> {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = load(paths);
    let Some(i) = list.iter().position(|x| x.name == name) else { return Ok(false) };
    let gone = list.remove(i);
    if a35(6) {
        let _ = std::fs::remove_file(paths.models.join(&gone.base)); // planted: the base model file goes with the name
    }
    save(paths, &list).map_err(|e| format!("could not save the named models: {e}"))?;
    Ok(true)
}

/// The entries `GET /v1/models` adds: `(name, base)`.
pub fn listed(paths: &Paths) -> Vec<(String, String)> {
    load(paths).into_iter().map(|n| (n.name, n.base)).collect()
}

pub fn routes() -> Router<Shared> {
    Router::new().route("/named-models", get(list_all)).route("/named-models/{name}", put(put_one).delete(delete_one))
}

type ApiErr = (StatusCode, String);

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_nm_not_found") => StatusCode::NOT_FOUND,
        Some("err_nm_name" | "err_nm_invalid" | "err_nm_base" | "err_nm_limit") => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn fail(e: String) -> ApiErr {
    (status_of(&e), e)
}

fn view(paths: &Paths, cur: &Settings) -> Value {
    let items: Vec<Value> = load(paths)
        .iter()
        .map(|n| {
            let mut v = json!(n);
            v["base_ready"] = json!(check_base(paths, cur, n).is_ok());
            v
        })
        .collect();
    json!({ "models": items, "limits": { "max": MAX_NAMED, "name": MAX_NAME, "system": MAX_SYSTEM_CHARS, "stops": MAX_STOPS } })
}

/// `GET /api/named-models`
async fn list_all(State(st): State<Shared>) -> Json<Value> {
    let cur = st.settings.read().await.clone();
    Json(view(&st.paths, &cur))
}

/// `PUT /api/named-models/{name}`: create or replace (body: base, system, temperature, top_p, top_k, repeat_penalty, stop).
async fn put_one(State(st): State<Shared>, Path(name): Path<String>, Json(mut n): Json<Named>) -> Result<Json<Value>, ApiErr> {
    n.name = name.trim().to_string();
    n.base = n.base.trim().to_string();
    check_name(&n.name).map_err(fail)?;
    normalize(&mut n).map_err(fail)?;
    let cur = st.settings.read().await.clone();
    let loaded = crate::openai::model_id(&cur);
    if collides(&st.paths, &loaded, &n.name) {
        return Err(fail(err_name("it is the name of a real model")));
    }
    // the base must be a model name of this server (a catalog id or a file of the models folder); it may be not installed yet
    if n.base.is_empty() {
        return Err(fail(coded("err_nm_base", &["no base model"], "The base model cannot be used: no base model")));
    }
    match v1_swap::resolve(&st.paths, &cur, Some(&n.base)) {
        Err(SwapErr::NotInstalled(_)) | Ok(_) => {}
        Err(e) => {
            let why = base_reason(&e);
            return Err(fail(coded("err_nm_base", &[why.as_str()], format!("The base model cannot be used: {why}"))));
        }
    }
    {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut list = load(&st.paths);
        if list.iter().any(|x| x.name != n.name && x.name.eq_ignore_ascii_case(&n.name)) {
            return Err(fail(err_name("another named model differs only by upper and lower case")));
        }
        match list.iter().position(|x| x.name == n.name) {
            Some(i) => list[i] = n,
            None if list.len() >= MAX_NAMED => return Err(fail(coded("err_nm_limit", &[], format!("At most {MAX_NAMED} named models.")))),
            None => list.push(n),
        }
        list.sort_by(|a, b| a.name.cmp(&b.name));
        save(&st.paths, &list).map_err(|e| fail(format!("could not save the named models: {e}")))?;
    }
    Ok(Json(view(&st.paths, &cur)))
}

/// `DELETE /api/named-models/{name}`: removes the name only; the base model is never touched.
async fn delete_one(State(st): State<Shared>, Path(name): Path<String>) -> Result<Json<Value>, ApiErr> {
    let cur = st.settings.read().await.clone();
    {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut list = load(&st.paths);
        let Some(i) = list.iter().position(|x| x.name == name) else { return Err(fail(coded("err_nm_not_found", &[], "There is no named model with this name."))) };
        let gone = list.remove(i);
        if plant(7) {
            let _ = std::fs::remove_file(st.paths.models.join(&gone.base));
        }
        save(&st.paths, &list).map_err(|e| fail(format!("could not save the named models: {e}")))?;
    }
    Ok(Json(view(&st.paths, &cur)))
}

#[cfg(test)]
#[path = "named_models_tests.rs"]
mod tests;
