//! Rename and import of conversations (a24 x2).
//!
//! - `PUT  /api/chats/{id}/title`  body `{ "title": "..." }`: renames a conversation. The title is stored in the same encrypted
//!   file and marked as chosen by the person (`Chat::custom_title`), so the automatic title that the page sends with every save
//!   (`PUT /api/chats/{id}`) no longer replaces it. Goes through `lan::history_store` like the other history routes.
//! - `POST /api/chats/import`      body `{ "text": "<file text>", "confirm": false|true }`: owner only (the network gate classifies
//!   it as `Manage`). The browser sends the TEXT of the file, never a path. With `confirm` false (or absent) nothing is written and
//!   the answer is a preview (conversations and messages); with `confirm` true the conversations are saved as new ones.
//!
//! Two formats are read (`parse`, a pure function):
//! 1. The ChatGPT data export `conversations.json` (a JSON array; each conversation has a `mapping` tree of messages and a
//!    `current_node`; the messages of the visible branch are found by walking from `current_node` back through the `parent` links).
//! 2. The Buriti export `{"format":"buriti-chats","version":1,"chats":[{"title","created","updated","model","messages":[{"role","content"}]}]}`
//!    (the page writes it with "Export all as JSON").
//!
//! Only text is imported. Roles `user` and `assistant` are kept. A `system` message of the file becomes a `note` (`NOTE`): the page shows it with a
//! label that says it came from the file, it stays a note when the conversation is saved, exported and imported again, and it is never sent to a
//! model (the page leaves it out, the chat route refuses the role). The rest: `tool` messages and the other roles are skipped
//! (the chat route refuses a history that holds them, so keeping them would break continuing the conversation); hidden messages,
//! empty ones and parts that are not text (images, files, code results) are skipped. Everything stays on this computer.

use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    routing::{post, put},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    errcode::coded,
    history::{now, Chat, HistoryStore, Message},
    server::Shared,
};

pub const BURITI_FORMAT: &str = "buriti-chats";
/// The largest file text accepted (the web server body limit is this plus a margin).
pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_CHATS: usize = 2000;
pub const MAX_MESSAGES: usize = 5000;
pub const MAX_MSG_CHARS: usize = 100_000;
pub const MAX_TITLE: usize = 80;
/// The role of a text that came with an imported file and that neither the person nor a model of this computer wrote.
pub const NOTE: &str = "note";

/// Test only: `BURITI_PLANT_A24_IMPORT=<n>` plants defect `n` in this code; never true outside the tests.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A24_IMPORT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[derive(Debug)]
pub struct ImportedChat {
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub model: String,
    pub messages: Vec<Message>,
}

#[derive(Default, Debug)]
pub struct Parsed {
    pub format: &'static str,
    pub chats: Vec<ImportedChat>,
    /// conversations with no usable message (not imported)
    pub empty_chats: usize,
    /// conversations beyond `MAX_CHATS` (the oldest ones are left out)
    pub dropped_chats: usize,
    /// messages left out: tool or unknown role, hidden, parts that are not text, beyond `MAX_MESSAGES`
    pub skipped_messages: usize,
    /// messages cut at `MAX_MSG_CHARS`
    pub truncated_messages: usize,
}

impl Parsed {
    pub fn message_count(&self) -> usize {
        self.chats.iter().map(|c| c.messages.len()).sum()
    }
}

/// A title as the page stores it: no control characters, trimmed, at most `MAX_TITLE` characters.
pub fn clean_title(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    t.trim().chars().take(MAX_TITLE).collect::<String>().trim().to_string()
}

fn clip(s: &str, truncated: &mut usize) -> String {
    if s.chars().count() > MAX_MSG_CHARS {
        *truncated += 1;
        s.chars().take(MAX_MSG_CHARS).collect()
    } else {
        s.to_string()
    }
}

/// The role that an imported message is saved with; `None`: it is left out.
fn role_of(role: &str) -> Option<&'static str> {
    match role {
        "user" => Some("user"),
        "assistant" => Some("assistant"),
        "system" if crate::hardening::plant_a63(24) => Some("system"),
        "note" if crate::hardening::plant_a63(25) => None,
        "system" | "note" => Some(NOTE),
        _ => None,
    }
}

fn secs(v: Option<&Value>) -> Option<u64> {
    let f = v?.as_f64()?;
    (f.is_finite() && f > 0.0).then_some(f as u64)
}

pub fn parse(text: &str) -> Result<Parsed, String> {
    if !plant(3) && text.len() > MAX_FILE_BYTES {
        return Err(coded("err_import_big", &[&(MAX_FILE_BYTES / (1024 * 1024)).to_string()], format!("the file is larger than {} MB", MAX_FILE_BYTES / (1024 * 1024))));
    }
    let text = text.trim_start_matches('\u{feff}');
    let v: Value = serde_json::from_str(text).map_err(|e| coded("err_import_json", &[&e.to_string()], format!("the file is not valid JSON: {e}")))?;
    let mut p = if let Some(arr) = v.as_array() {
        parse_chatgpt(arr)?
    } else if v.get("format").and_then(Value::as_str) == Some(BURITI_FORMAT) {
        parse_buriti(&v)?
    } else {
        return Err(coded("err_import_format", &[], "the file is neither a ChatGPT export (conversations.json) nor a Buriti export"));
    };
    // newest first; keep the newest MAX_CHATS
    p.chats.sort_by(|a, b| b.updated.cmp(&a.updated));
    if p.chats.len() > MAX_CHATS {
        p.dropped_chats = p.chats.len() - MAX_CHATS;
        p.chats.truncate(MAX_CHATS);
    }
    if p.chats.is_empty() {
        return Err(coded("err_import_empty", &[], "the file has no conversation with text to import"));
    }
    Ok(p)
}

/// The visible branch of a ChatGPT conversation: from `current_node` back through the parents, in conversation order.
fn gpt_branch<'a>(conv: &'a Value) -> Vec<&'a Value> {
    let Some(mapping) = conv.get("mapping").and_then(Value::as_object) else { return vec![] };
    let mut start: Option<&str> = conv.get("current_node").and_then(Value::as_str).filter(|id| mapping.contains_key(*id));
    if start.is_none() {
        // no usable current_node: the node whose message is the newest
        let mut best: Option<(&str, f64)> = None;
        for (id, node) in mapping {
            let t = node.get("message").and_then(|m| m.get("create_time")).and_then(Value::as_f64).unwrap_or(0.0);
            if node.get("message").map(|m| m.is_object()).unwrap_or(false) && best.map(|(_, bt)| t >= bt).unwrap_or(true) {
                best = Some((id.as_str(), t));
            }
        }
        start = best.map(|(id, _)| id);
    }
    let mut order: Vec<&Value> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut cur = start;
    while let Some(id) = cur {
        if !seen.insert(id) {
            break; // a cycle in a damaged file
        }
        let Some(node) = mapping.get(id) else { break };
        order.push(node);
        cur = node.get("parent").and_then(Value::as_str);
    }
    if !plant(1) {
        order.reverse();
    }
    order
}

enum Gpt {
    Keep(Message, Option<u64>),
    /// counted as skipped
    Skip,
    /// empty text: not counted
    Empty,
}

fn gpt_message(node: &Value) -> Gpt {
    let Some(m) = node.get("message").filter(|m| m.is_object()) else { return Gpt::Empty };
    let role = m.get("author").and_then(|a| a.get("role")).and_then(Value::as_str).unwrap_or("");
    if m.get("metadata").and_then(|x| x.get("is_visually_hidden_from_conversation")).and_then(Value::as_bool) == Some(true) && !plant(6) {
        return Gpt::Skip;
    }
    let role = match role_of(role) {
        Some(r) => r,
        None if role == "tool" && plant(5) => "user",
        None => return Gpt::Skip,
    };
    let content = m.get("content").unwrap_or(&Value::Null);
    let ct = content.get("content_type").and_then(Value::as_str).unwrap_or("text");
    if !matches!(ct, "text" | "multimodal_text") {
        return Gpt::Skip;
    }
    let text = content
        .get("parts")
        .and_then(Value::as_array)
        .map(|ps| ps.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n"))
        .unwrap_or_default();
    if text.trim().is_empty() && !plant(2) {
        return Gpt::Empty;
    }
    Gpt::Keep(Message { role: role.to_string(), content: text, attachments: vec![] }, secs(m.get("create_time")))
}

fn parse_chatgpt(arr: &[Value]) -> Result<Parsed, String> {
    if arr.is_empty() {
        return Err(coded("err_import_empty", &[], "the file has no conversation with text to import"));
    }
    if !arr.iter().any(|c| c.get("mapping").map(Value::is_object).unwrap_or(false)) {
        return Err(coded("err_import_format", &[], "the file is neither a ChatGPT export (conversations.json) nor a Buriti export"));
    }
    let mut p = Parsed { format: "chatgpt", ..Default::default() };
    for conv in arr {
        let mut messages = Vec::new();
        let mut first_time = None;
        let mut last_time = None;
        for node in gpt_branch(conv) {
            match gpt_message(node) {
                Gpt::Keep(mut m, t) => {
                    if messages.len() >= MAX_MESSAGES {
                        p.skipped_messages += 1;
                        continue;
                    }
                    m.content = clip(&m.content, &mut p.truncated_messages);
                    messages.push(m);
                    first_time = first_time.or(t);
                    last_time = t.or(last_time);
                }
                Gpt::Skip => p.skipped_messages += 1,
                Gpt::Empty => {}
            }
        }
        if !messages.iter().any(|m| matches!(m.role.as_str(), "user" | "assistant")) {
            p.empty_chats += 1;
            continue;
        }
        let mut title = clean_title(conv.get("title").and_then(Value::as_str).unwrap_or(""));
        if title.is_empty() {
            title = clean_title(&messages.iter().find(|m| m.role == "user").map(|m| m.content.chars().take(60).collect::<String>()).unwrap_or_default());
        }
        if title.is_empty() {
            title = "ChatGPT".into();
        }
        let created = secs(conv.get("create_time")).or(first_time).unwrap_or_else(now);
        let updated = secs(conv.get("update_time")).or(last_time).unwrap_or(created);
        p.chats.push(ImportedChat { title, created, updated, model: String::new(), messages });
    }
    Ok(p)
}

fn parse_buriti(v: &Value) -> Result<Parsed, String> {
    let Some(chats) = v.get("chats").and_then(Value::as_array) else {
        return Err(coded("err_import_format", &[], "the file is neither a ChatGPT export (conversations.json) nor a Buriti export"));
    };
    let mut p = Parsed { format: BURITI_FORMAT, ..Default::default() };
    for c in chats {
        let mut messages = Vec::new();
        for raw in c.get("messages").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let ok = <Message as serde::Deserialize>::deserialize(raw).ok().and_then(|mut m| {
                m.role = role_of(&m.role)?.to_string();
                Some(m)
            });
            match ok {
                Some(mut m) if messages.len() < MAX_MESSAGES => {
                    m.sanitize();
                    if m.content.trim().is_empty() {
                        continue;
                    }
                    m.content = clip(&m.content, &mut p.truncated_messages);
                    messages.push(m);
                }
                _ => p.skipped_messages += 1,
            }
        }
        if !messages.iter().any(|m| matches!(m.role.as_str(), "user" | "assistant")) {
            p.empty_chats += 1;
            continue;
        }
        let mut title = clean_title(c.get("title").and_then(Value::as_str).unwrap_or(""));
        if title.is_empty() {
            title = clean_title(&messages.iter().find(|m| m.role == "user").map(|m| m.content.chars().take(60).collect::<String>()).unwrap_or_default());
        }
        let created = secs(c.get("created")).unwrap_or_else(now);
        let updated = secs(c.get("updated")).unwrap_or(created);
        let model: String = c.get("model").and_then(Value::as_str).unwrap_or("").chars().filter(|ch| !ch.is_control()).take(1000).collect();
        p.chats.push(ImportedChat { title, created, updated, model, messages });
    }
    Ok(p)
}

// ------------------------------------------------------------------------------------------------ routes

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/chats/{id}/title", put(chat_title))
        .route("/chats/import", post(chat_import).layer(DefaultBodyLimit::max(MAX_FILE_BYTES + 1024 * 1024)))
}

#[derive(Deserialize)]
struct TitleBody {
    title: String,
}

async fn chat_title(State(st): State<Shared>, headers: HeaderMap, Path(id): Path<String>, Json(b): Json<TitleBody>) -> Result<Json<Value>, ApiErr> {
    let title = clean_title(&b.title);
    if title.is_empty() {
        return Err((StatusCode::BAD_REQUEST, coded("err_chat_title", &[], "The title is empty.")));
    }
    let store = crate::lan::history_store(&st, &headers);
    let mut chat = store.load(&id).map_err(|e| (StatusCode::NOT_FOUND, e))?;
    chat.title = title.clone();
    chat.custom_title = !plant(4);
    // `updated` stays: renaming must not move the conversation to the top of the list
    store.save(&chat).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(json!({ "ok": true, "title": title })))
}

#[derive(Deserialize)]
struct ImportBody {
    text: String,
    #[serde(default)]
    confirm: bool,
}

fn status_of(e: &str) -> StatusCode {
    match crate::errcode::code_of(e).as_deref() {
        Some("err_import_big") => StatusCode::PAYLOAD_TOO_LARGE,
        Some("err_import_json" | "err_import_format" | "err_import_empty") => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn summary(p: &Parsed) -> Value {
    json!({
        "format": p.format,
        "chats": p.chats.len(),
        "messages": p.message_count(),
        "empty_chats": p.empty_chats,
        "dropped_chats": p.dropped_chats,
        "skipped_messages": p.skipped_messages,
        "truncated_messages": p.truncated_messages,
        "titles": p.chats.iter().take(5).map(|c| c.title.clone()).collect::<Vec<_>>(),
    })
}

async fn chat_import(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<ImportBody>) -> Result<Json<Value>, ApiErr> {
    if crate::lan::from_network(&headers) {
        return Err((StatusCode::FORBIDDEN, coded("err_import_owner", &[], "Only the owner of this computer can import conversations.")));
    }
    let store = crate::lan::history_store(&st, &headers);
    let confirm = b.confirm;
    let out = tokio::task::spawn_blocking(move || -> Result<Value, ApiErr> {
        let p = parse(&b.text).map_err(|e| (status_of(&e), e))?;
        let mut v = summary(&p);
        if confirm || plant(7) {
            for c in p.chats {
                let chat = Chat { id: HistoryStore::new_id(), title: c.title, created: c.created, updated: c.updated, messages: c.messages, model: c.model, custom_title: true, adapter: String::new() };
                store.save(&chat).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
            }
        }
        v["imported"] = json!(confirm);
        Ok(v)
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))??;
    Ok(Json(out))
}

#[cfg(test)]
#[path = "import_chats_tests.rs"]
mod tests;
