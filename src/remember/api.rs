//! The saved facts over HTTP and in the chat of the page (see the notes of `remember/mod.rs`). Owner only: the row `/api/remember` of
//! `lan::ROUTE_CLASSES`, and every handler checks again.
//!
//! - `GET    /api/remember`               `{on, facts, chats, limits, problem}`; `problem` = a coded error when the file cannot be read
//! - `POST   /api/remember/enable`        `{on}`: the switch (setting `remember`); it does not restart the engine and it keeps the facts
//! - `POST   /api/remember/facts`         `{text, chat}`: saves ONE fact, the text the person pressed Save on
//! - `PUT    /api/remember/facts/{id}`    `{text?, on?}`;  `DELETE` removes it
//! - `DELETE /api/remember`               removes the whole file
//! - `PUT    /api/remember/chats/{id}`    `{off, used}`: the switch of one conversation and which facts went with which message
//! - `POST   /api/remember/suggest`       `{chat}` -> `{facts: [text]}`: asks the loaded model; saves nothing
//!
//! The chat request of the page carries `remember: {question}` and, on older user messages, `remember: [ids]`; `add` does the rest.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    extract::{Path, State},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::Response,
    routing::{get, post, put},
    Json, Router,
};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{parse_suggestions, plant, suggest_prompt, weave, ChatUse, Fact, Store, Woven, MAX_FACTS, MAX_TEXT, SUGGEST_TOKENS};
use crate::{
    config::Settings,
    engine::{ByteStream, ChatMsg, ChatRequest, Engine, SamplingOpts},
    errcode::coded,
    server::Shared,
};

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/remember", get(state).delete(clear))
        .route("/remember/enable", post(enable))
        .route("/remember/facts", post(add_fact))
        .route("/remember/facts/{id}", put(change_fact).delete(remove_fact))
        .route("/remember/chats/{id}", put(note_chat))
        .route("/remember/suggest", post(suggest))
}

fn owner_only(headers: &HeaderMap) -> Result<(), ApiErr> {
    if crate::lan::from_network(headers) && !plant(3) {
        return Err((StatusCode::FORBIDDEN, coded("err_rem_owner", &[], "The saved facts can only be used on the computer that runs Buriti.")));
    }
    Ok(())
}

fn fail(e: String) -> ApiErr {
    let status = match crate::errcode::code_of(&e).as_deref() {
        Some("err_rem_not_found") => StatusCode::NOT_FOUND,
        Some("err_rem_twice" | "err_rem_busy" | "err_rem_off" | "err_engine_not_ready") => StatusCode::CONFLICT,
        Some("err_rem_empty" | "err_rem_long" | "err_rem_card" | "err_rem_key" | "err_rem_full" | "err_rem_nothing") => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, e)
}

async fn must_be_on(st: &Shared) -> Result<(), ApiErr> {
    if st.settings.read().await.remember {
        return Ok(());
    }
    Err(fail(coded("err_rem_off", &[], "The saved facts are switched off in Settings.")))
}

async fn state(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let on = st.settings.read().await.remember;
    let (mut saved, problem) = match Store::new(&st.history).load() {
        Ok(s) => (s, None),
        Err(e) => (super::Saved::default(), Some(e)),
    };
    saved.chats.retain(|id, _| st.history.exists(id));
    Ok(Json(json!({ "on": on, "facts": saved.facts, "chats": saved.chats, "limits": { "text": MAX_TEXT, "facts": MAX_FACTS }, "problem": problem })))
}

#[derive(Deserialize)]
struct OnBody {
    on: bool,
}

async fn enable(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<OnBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    let mut s = st.settings.write().await;
    let mut n = s.clone();
    n.remember = b.on;
    st.paths.save_settings(&n).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("could not save the settings: {}", crate::server::io_kind_text(&e))))?;
    *s = n;
    Ok(Json(json!({ "on": b.on })))
}

#[derive(Deserialize)]
struct FactBody {
    text: String,
    #[serde(default)]
    chat: String,
}

async fn add_fact(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<FactBody>) -> Result<Json<Fact>, ApiErr> {
    owner_only(&headers)?;
    must_be_on(&st).await?;
    Store::new(&st.history).edit(|s| s.add(&b.text, &b.chat)).map(Json).map_err(fail)
}

#[derive(Deserialize)]
struct ChangeBody {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    on: Option<bool>,
}

async fn change_fact(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<ChangeBody>) -> Result<Json<Fact>, ApiErr> {
    owner_only(&headers)?;
    Store::new(&st.history).edit(|s| s.change(&id, b.text.as_deref(), b.on)).map(Json).map_err(fail)
}

async fn remove_fact(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Store::new(&st.history).edit(|s| s.remove(&id)).map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

async fn clear(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    Store::new(&st.history).clear().map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

async fn note_chat(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<ChatUse>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    if !st.history.exists(&id) {
        return Err((StatusCode::NOT_FOUND, coded("err_chat_id", &[], "invalid conversation id")));
    }
    Store::new(&st.history)
        .edit(|s| {
            s.note_chat(&id, b, |x| st.history.exists(x));
            Ok(())
        })
        .map_err(fail)?;
    Ok(Json(json!({ "ok": true })))
}

// ------------------------------------------------------------------------------------------------ suggestions

static BUSY: AtomicBool = AtomicBool::new(false);
/// A suggestion that takes longer than this is given up (the model of a slow computer reads the messages first).
const SUGGEST_LIMIT: Duration = Duration::from_secs(600);

/// Frees the "one at a time" flag on every way out, also when the page goes away.
struct BusyGuard;

impl Drop for BusyGuard {
    fn drop(&mut self) {
        BUSY.store(false, Ordering::SeqCst);
    }
}

async fn collect(stream: ByteStream) -> Result<String, String> {
    let mut events = Box::pin(crate::engine::sse_events(stream));
    let mut out = String::new();
    while let Some(v) = events.next().await {
        if let Some(e) = v.get("buriti_error") {
            return Err(e.to_string());
        }
        if let Some(t) = v["choices"][0]["delta"]["content"].as_str() {
            out.push_str(t);
        }
        if out.len() > 20_000 {
            break;
        }
    }
    Ok(out)
}

#[derive(Deserialize)]
struct SuggestBody {
    chat: String,
}

async fn suggest(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<SuggestBody>) -> Result<Json<Value>, ApiErr> {
    owner_only(&headers)?;
    must_be_on(&st).await?;
    let store = Store::new(&st.history);
    let saved = store.load().map_err(fail)?;
    let chat = st.history.load(&b.chat).map_err(|e| (StatusCode::NOT_FOUND, e))?;
    let ctx = st.settings.read().await.ctx_size;
    let prompt = suggest_prompt(&chat.messages, ctx).ok_or_else(|| fail(coded("err_rem_nothing", &[], "There is no message of yours in this conversation.")))?;
    if BUSY.swap(true, Ordering::SeqCst) {
        return Err(fail(coded("err_rem_busy", &[], "The model is already looking for facts. Wait until it ends.")));
    }
    let _busy = BusyGuard;
    let engine = crate::server::active(&st).await;
    engine.wake().await.map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if engine.status().await.state != "ready" {
        return Err(fail(coded("err_engine_not_ready", &[], "The engine is not ready.")));
    }
    let req = ChatRequest {
        messages: vec![ChatMsg { role: "user".into(), content: prompt }],
        temperature: Some(0.0),
        max_tokens: Some(SUGGEST_TOKENS),
        stop: vec![],
        sampling: SamplingOpts { enable_thinking: Some(false), ..Default::default() },
        images: vec![],
        audios: vec![],
        constraint: None,
    };
    let answer = tokio::time::timeout(SUGGEST_LIMIT, async { collect(engine.chat(req).await?).await })
        .await
        .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, coded("err_rem_slow", &[], "The model took too long, so nothing was suggested.")))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, e))?;
    let facts = parse_suggestions(&answer, &saved.facts);
    if plant(8) {
        for f in &facts {
            let _ = store.edit(|s| s.add(f, &b.chat));
        }
    }
    Ok(Json(json!({ "facts": facts })))
}

// ------------------------------------------------------------------------------------------------ the chat of the page

/// What the answer of the chat says about the facts.
#[derive(Debug, Default)]
pub struct Used {
    pub new: Vec<String>,
    pub seen: Vec<String>,
    /// the file could not be read: the question was answered without the facts
    pub failed: bool,
}

/// Every id the model saw / the ids that went before this question / the file could not be read.
pub const HEADER_SEEN: &str = "x-buriti-remembered";
pub const HEADER_NEW: &str = "x-buriti-remembered-new";
pub const HEADER_FAILED: &str = "x-buriti-remember-failed";

/// Do these messages go to the engine as they are, with nothing refused? The number of messages the overflow policy leaves out, or `None`.
async fn fits(engine: &Arc<dyn Engine>, s: &Settings, body: &Value, messages: &[ChatMsg], media: Option<usize>) -> Option<usize> {
    crate::attach::check_context(messages, s.ctx_size, media.unwrap_or(0)).ok()?;
    if media.is_some() {
        return Some(0); // the overflow policy is not used with a picture or a recording
    }
    let max = body.get("max_tokens").and_then(Value::as_u64).map(|v| v as u32);
    let think = crate::openai::parse_enable_thinking(body).unwrap_or(true);
    crate::ctxpolicy::prepare(engine, s, messages.to_vec(), max, think).await.ok().map(|(_, dropped)| dropped)
}

/// Puts the facts into the messages of a chat request of the page. The messages come back unchanged when the feature is off, for a device of the
/// network, when the request does not ask for them, and when they would be the reason a message is refused. `media` = the tokens of the audio when
/// the request has a picture or a recording.
pub async fn add(st: &Shared, headers: &HeaderMap, body: &Value, engine: &Arc<dyn Engine>, messages: Vec<ChatMsg>, media: Option<usize>) -> (Vec<ChatMsg>, Option<Used>) {
    let Some(ask) = body.get("remember").and_then(Value::as_object) else { return (messages, None) };
    let s = st.settings.read().await.clone();
    if (!s.remember && !plant(7)) || (crate::lan::from_network(headers) && !plant(4)) {
        return (messages, None);
    }
    let facts = match Store::new(&st.history).load() {
        Ok(x) => x.facts,
        Err(_) => return (messages, Some(Used { failed: true, ..Default::default() })),
    };
    let question: String = ask.get("question").and_then(Value::as_str).unwrap_or("").chars().take(2000).collect();
    let past = past_ids(body);
    // as the conversation is: the older messages keep the facts they had, so the model has read them already
    let whole = if plant(14) { &[][..] } else { &past[..] };
    let Some(w) = weave(&facts, &messages, whole, &question, s.ctx_size) else { return (messages, None) };
    if plant(15) || fits(engine, &s, body, &w.messages, media).await == Some(0) {
        return done(w);
    }
    // the oldest turns will be left out, and the facts in them with them: choose again, all before this question
    let Some(w) = weave(&facts, &messages, &[], &question, s.ctx_size) else { return (messages, None) };
    if fits(engine, &s, body, &w.messages, media).await.is_some() {
        return done(w);
    }
    (messages, None)
}

fn done(w: Woven) -> (Vec<ChatMsg>, Option<Used>) {
    (w.messages, Some(Used { new: w.new, seen: w.seen, failed: false }))
}

/// `messages[i].remember` of the request: the ids the page recorded for that message.
fn past_ids(body: &Value) -> Vec<Vec<String>> {
    let Some(list) = body.get("messages").and_then(Value::as_array) else { return vec![] };
    list.iter()
        .map(|m| m.get("remember").and_then(Value::as_array).map(|a| a.iter().take(MAX_FACTS).filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default())
        .collect()
}

/// Tells the page which facts were used (ids only; the page has the texts).
pub fn mark(mut resp: Response, used: &Option<Used>) -> Response {
    let Some(u) = used else { return resp };
    let mut put = |name: &'static str, value: String| {
        if let (false, Ok(v)) = (value.is_empty(), HeaderValue::from_str(&value)) {
            resp.headers_mut().insert(HeaderName::from_static(name), v);
        }
    };
    put(HEADER_SEEN, u.seen.join(","));
    put(HEADER_NEW, u.new.join(","));
    put(HEADER_FAILED, if u.failed { "1".into() } else { String::new() });
    resp
}
