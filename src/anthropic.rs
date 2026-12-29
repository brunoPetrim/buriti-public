//! `POST /v1/messages`, `POST /v1/messages/count_tokens` and the Anthropic shape of `GET /v1/models`: a subset of the Anthropic
//! Messages API on top of `/v1/chat/completions`, so tools written for that API (Claude Code with `ANTHROPIC_BASE_URL`, the SDKs)
//! can use the loaded local model. Layered like `/v1/responses` (D103): the request is turned into an equivalent chat completions
//! body and goes through the same checks and engine call (`openai::start_chat`); the engine's chunks are assembled into the
//! Anthropic message or its streaming events by one code path (`Assembler`).
//!
//! Auth is the one of `/v1` (`openai::guard`: loopback `Host`, the stable key in `x-api-key` or `Authorization: Bearer`, no CORS).
//! Errors have the Anthropic shape (`{"type":"error","error":{"type","message"}}`) on these routes and whenever a request carries
//! `anthropic-version`. Anything this server cannot do is refused by name rather than ignored; the few things accepted without
//! effect are listed in `convert`.
//!
//! Shapes and event names follow Anthropic's API reference (Messages, streaming, count_tokens, models; read on 2026-12-08).

use std::{collections::VecDeque, pin::Pin};

use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{stream, Stream, StreamExt};
use serde_json::{json, Map, Value};

use crate::{
    engine::{sse_events, ChatMsg},
    openai::{self, ChatRun},
    server::Shared,
    tools::{self, J},
};

// ------------------------------------------------------------------------------------------------ errors

/// An Anthropic-shaped error.
pub(crate) fn err(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "type": "error", "error": { "type": kind, "message": msg.into() } }))).into_response()
}

fn bad(msg: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// Do the errors of this request use the Anthropic shape? On the messages routes, and for any client that says which API it speaks.
pub(crate) fn wants_anthropic_errors(headers: &HeaderMap, path: &str) -> bool {
    headers.contains_key("anthropic-version") || path.contains("/messages")
}

/// An OpenAI-shaped error response of the shared chat core, as an Anthropic one (status and type mapped).
async fn convert_error(r: Response) -> Response {
    let (parts, body) = r.into_parts();
    let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap_or_default();
    let v: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let msg = v["error"]["message"].as_str().unwrap_or("The request failed.").to_string();
    let oai_kind = v["error"]["type"].as_str().unwrap_or("");
    let (status, kind) = match (parts.status.as_u16(), oai_kind) {
        (_, "model_not_ready") => (StatusCode::SERVICE_UNAVAILABLE, "api_error"),
        (401, _) => (StatusCode::UNAUTHORIZED, "authentication_error"),
        (403, _) => (StatusCode::FORBIDDEN, "permission_error"),
        (404, _) => (StatusCode::NOT_FOUND, "not_found_error"),
        (413, _) => (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large"),
        (429, _) => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
        (503 | 529, _) => (StatusCode::SERVICE_UNAVAILABLE, "overloaded_error"),
        (s, _) if s >= 500 => (StatusCode::INTERNAL_SERVER_ERROR, "api_error"),
        _ => (StatusCode::BAD_REQUEST, "invalid_request_error"),
    };
    err(status, kind, msg)
}

/// A failure the engine reported inside the stream: a prompt that does not fit is the client's, anything else is ours.
fn engine_failure(msg: &str) -> (StatusCode, &'static str) {
    if msg.to_ascii_lowercase().contains("context") {
        (StatusCode::BAD_REQUEST, "invalid_request_error")
    } else {
        (StatusCode::INTERNAL_SERVER_ERROR, "api_error")
    }
}

// ------------------------------------------------------------------------------------------------ request

pub struct Converted {
    /// the equivalent chat completions body
    pub chat: Value,
    /// `{"tools": [...]}` with the client's key order (the model template writes the schemas in that order)
    pub raw: String,
    pub stream: bool,
    /// `thinking` asked for: reasoning is returned as `thinking` blocks
    pub thinking: bool,
    pub stops: Vec<String>,
    pub model: Option<String>,
    pub has_images: bool,
}

fn text_of(v: &Value, what: &str) -> Result<String, String> {
    v.as_str().map(str::to_string).ok_or_else(|| format!("`{what}` must be a string."))
}

/// Fields that only turn on caching or carry bookkeeping: accepted, no effect.
fn is_cache_control(k: &str) -> bool {
    k == "cache_control"
}

/// One content block of a message, as what the chat core takes. `where_` names it in errors (`messages[1].content[0]`).
enum Part {
    Text(String),
    /// a data URL
    Image(String),
}

fn image_part(b: &Value, where_: &str) -> Result<Part, String> {
    let src = b.get("source").and_then(Value::as_object).ok_or_else(|| format!("{where_}: an `image` block needs a `source` object."))?;
    match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mime = src.get("media_type").and_then(Value::as_str).unwrap_or("");
            if !["image/jpeg", "image/png", "image/gif", "image/webp"].contains(&mime) {
                return Err(format!("{where_}: `source.media_type` must be image/jpeg, image/png, image/gif or image/webp."));
            }
            let data = text_of(src.get("data").unwrap_or(&Value::Null), "source.data")?;
            Ok(Part::Image(format!("data:{mime};base64,{data}")))
        }
        Some(other) => Err(format!("{where_}: image sources of type `{other}` are not supported (this server never fetches URLs); send `base64`, or `file` with the id of a file sent to /v1/files.")),
        None => Err(format!("{where_}: `source.type` is missing.")),
    }
}

/// Refuses what Buriti cannot do in a block, by name.
fn refuse_block(kind: &str, where_: &str) -> String {
    match kind {
        "document" => format!("{where_}: `document` blocks (PDF and text documents) are only accepted with a `file` source (a file sent to /v1/files); send the text itself otherwise."),
        "search_result" | "web_search_tool_result" | "web_fetch_tool_result" | "code_execution_tool_result" | "server_tool_use" | "mcp_tool_use" | "mcp_tool_result" | "container_upload" => {
            format!("{where_}: `{kind}` blocks are not supported (there are no server tools here).")
        }
        other => format!("{where_}: content block type `{}` is not supported.", if other.is_empty() { "(none)" } else { other }),
    }
}

/// Checks the fields every block may carry. `citations` would promise something the model cannot do.
fn check_block_fields(b: &Value, where_: &str) -> Result<(), String> {
    if b.get("citations").is_some_and(|c| !c.is_null() && c != &json!([]) && c != &json!({ "enabled": false })) {
        return Err(format!("{where_}: `citations` are not supported."));
    }
    Ok(())
}

fn text_blocks(c: &Value, where_: &str) -> Result<String, String> {
    match c {
        Value::String(s) => Ok(s.clone()),
        Value::Array(a) => {
            let mut out: Vec<String> = Vec::new();
            for (i, b) in a.iter().enumerate() {
                let w = format!("{where_}[{i}]");
                check_block_fields(b, &w)?;
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        let t = text_of(b.get("text").unwrap_or(&Value::Null), &format!("{w}.text"))?;
                        if !t.is_empty() {
                            out.push(t);
                        }
                    }
                    Some("image") => return Err(format!("{w}: images are only accepted in user text, not here.")),
                    other => return Err(refuse_block(other.unwrap_or(""), &w)),
                }
            }
            Ok(out.join("\n\n"))
        }
        _ => Err(format!("{where_} must be a string or a list of text blocks.")),
    }
}

fn user_content(parts: Vec<Part>) -> Value {
    if parts.iter().all(|p| matches!(p, Part::Text(_))) {
        let t: Vec<String> = parts.into_iter().filter_map(|p| if let Part::Text(t) = p { Some(t) } else { None }).collect();
        return Value::String(t.join("\n\n"));
    }
    Value::Array(
        parts
            .into_iter()
            .map(|p| match p {
                Part::Text(t) => json!({ "type": "text", "text": t }),
                Part::Image(u) => json!({ "type": "image_url", "image_url": { "url": u } }),
            })
            .collect(),
    )
}

/// `messages` as chat messages: `tool_use` becomes `tool_calls` and `tool_result` a `tool` message.
fn messages(v: &Value) -> Result<Vec<Value>, String> {
    let list = v.as_array().filter(|a| !a.is_empty()).ok_or("`messages` must be a non-empty list.")?;
    let mut out: Vec<Value> = Vec::new();
    for (mi, m) in list.iter().enumerate() {
        let w = format!("messages[{mi}]");
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role != "user" && role != "assistant" {
            return Err(format!("{w}.role must be \"user\" or \"assistant\" (the system prompt goes in `system`)."));
        }
        let content = m.get("content").unwrap_or(&Value::Null);
        let blocks: Vec<Value> = match content {
            Value::String(s) => vec![json!({ "type": "text", "text": s })],
            Value::Array(a) if !a.is_empty() => a.clone(),
            _ => return Err(format!("{w}.content must be a string or a non-empty list of content blocks.")),
        };
        let mut parts: Vec<Part> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        for (bi, b) in blocks.iter().enumerate() {
            let bw = format!("{w}.content[{bi}]");
            check_block_fields(b, &bw)?;
            let kind = b.get("type").and_then(Value::as_str).unwrap_or("");
            match (role, kind) {
                (_, "text") => {
                    let t = text_of(b.get("text").unwrap_or(&Value::Null), &format!("{bw}.text"))?;
                    if !t.is_empty() {
                        parts.push(Part::Text(t));
                    }
                }
                ("user", "image") => parts.push(image_part(b, &bw)?),
                ("user", "tool_result") => {
                    // what came before is its own turn; tool results come first in a real request
                    if !parts.is_empty() {
                        out.push(json!({ "role": "user", "content": user_content(std::mem::take(&mut parts)) }));
                    }
                    let id = text_of(b.get("tool_use_id").unwrap_or(&Value::Null), &format!("{bw}.tool_use_id"))?;
                    let mut text = match b.get("content") {
                        None | Some(Value::Null) => String::new(),
                        Some(c) => text_blocks(c, &format!("{bw}.content"))?,
                    };
                    if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                        text = format!("Error: {text}");
                    }
                    out.push(json!({ "role": "tool", "tool_call_id": id, "content": text }));
                }
                ("assistant", "tool_use") => {
                    let id = text_of(b.get("id").unwrap_or(&Value::Null), &format!("{bw}.id"))?;
                    let name = text_of(b.get("name").unwrap_or(&Value::Null), &format!("{bw}.name"))?;
                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                    if !input.is_object() {
                        return Err(format!("{bw}.input must be an object."));
                    }
                    calls.push(json!({ "id": id, "type": "function", "function": { "name": name, "arguments": input.to_string() } }));
                }
                // earlier thinking is not given back to the model (the chat templates drop it from history too)
                ("assistant", "thinking" | "redacted_thinking") => {}
                (_, "image") => return Err(format!("{bw}: images are only accepted in user messages.")),
                (_, "tool_result") => return Err(format!("{bw}: `tool_result` belongs in a user message.")),
                (_, "tool_use") => return Err(format!("{bw}: `tool_use` belongs in an assistant message.")),
                _ => return Err(refuse_block(kind, &bw)),
            }
        }
        if role == "user" {
            if !parts.is_empty() {
                out.push(json!({ "role": "user", "content": user_content(parts) }));
            }
        } else {
            let text: Vec<String> = parts.into_iter().filter_map(|p| if let Part::Text(t) = p { Some(t) } else { None }).collect();
            let text = text.join("\n\n");
            if calls.is_empty() {
                out.push(json!({ "role": "assistant", "content": text }));
            } else {
                out.push(json!({ "role": "assistant", "content": if text.is_empty() { Value::Null } else { Value::String(text) }, "tool_calls": calls }));
            }
        }
    }
    if out.last().is_some_and(|m| m["role"] == "assistant") {
        return Err("The last message must come from the user: continuing a partial assistant answer (prefill) is not supported.".into());
    }
    if out.is_empty() {
        return Err("`messages` has no content.".into());
    }
    Ok(out)
}

/// `system`: a string, or text blocks.
fn system_text(v: &Value) -> Result<String, String> {
    text_blocks(v, "system")
}

/// Anthropic `tools` as chat `tools` (and the same, as ordered JSON, for the template).
fn tools_of(v: &Value, ordered: Option<&J>) -> Result<(Vec<Value>, Vec<J>), String> {
    let list = v.as_array().ok_or("`tools` must be a list.")?;
    let empty = Vec::new();
    let ordered = match ordered {
        Some(J::Arr(a)) => a,
        _ => &empty,
    };
    let (mut chat, mut raw) = (Vec::new(), Vec::new());
    for (i, t) in list.iter().enumerate() {
        let o = t.as_object().ok_or("`tools` items must be objects.")?;
        match o.get("type").and_then(Value::as_str) {
            None | Some("custom") => {}
            Some(other) => return Err(format!("tools[{i}]: tools of type `{other}` are not supported (only your own tools with an `input_schema`; there are no server tools such as web search or code execution here).")),
        }
        if let Some(k) = o.iter().find(|(k, v)| !v.is_null() && !is_cache_control(k) && !matches!(k.as_str(), "type" | "name" | "description" | "input_schema")).map(|(k, _)| k) {
            return Err(format!("tools[{i}].{} is not supported.", k.chars().take(40).collect::<String>()));
        }
        let name = o.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or_else(|| format!("tools[{i}].name is required."))?;
        let schema = o.get("input_schema").filter(|s| s.is_object()).ok_or_else(|| format!("tools[{i}].input_schema must be a JSON Schema object."))?;
        let mut f = Map::new();
        f.insert("name".into(), json!(name));
        if let Some(d) = o.get("description").filter(|d| !d.is_null()) {
            f.insert("description".into(), d.clone());
        }
        f.insert("parameters".into(), schema.clone());
        chat.push(json!({ "type": "function", "function": f }));
        let members = match ordered.get(i) {
            Some(J::Obj(m)) => m
                .iter()
                .filter(|(k, v)| matches!(k.as_str(), "name" | "description" | "input_schema") && *v != J::Null)
                .map(|(k, v)| (if k == "input_schema" { "parameters".to_string() } else { k.clone() }, v.clone()))
                .collect(),
            _ => Vec::new(),
        };
        raw.push(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(members))]));
    }
    Ok((chat, raw))
}

/// Checks a Messages request and turns it into a chat completions body. `count` is `count_tokens`: no `max_tokens`, nothing is run.
pub fn convert(body: &Value, raw: &str, count: bool) -> Result<Converted, String> {
    let obj = body.as_object().ok_or("The body must be a JSON object.")?;
    let ordered = J::parse(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let get = |k: &str| obj.get(k).filter(|v| !v.is_null());
    for (k, v) in obj.iter().filter(|(_, v)| !v.is_null()) {
        let ok = match k.as_str() {
            "model" | "messages" | "system" | "tools" | "tool_choice" | "thinking" => true,
            "max_tokens" | "stop_sequences" | "stream" | "temperature" | "top_p" | "top_k" => true,
            // bookkeeping and hints that change nothing about what the model can do
            "metadata" | "cache_control" | "context_management" => true,
            // Buriti extension (not in the Anthropic API; a client sends it through its `extra_body`): how long the model stays loaded
            "keep_alive" => true,
            // a70: the LoRA adapters of this request (`lora_pick.rs`)
            "lora" | "adapter" => true,
            "service_tier" => v == "auto" || v == "standard_only",
            "output_config" => v.as_object().is_some_and(|o| o.iter().all(|(k, v)| v.is_null() || k == "effort")),
            _ => false,
        };
        if !ok {
            let name: String = k.chars().take(40).collect();
            return Err(match k.as_str() {
                "mcp_servers" => "`mcp_servers` is not supported: there are no server-side tools here (use `tools`).".to_string(),
                "container" => "`container` is not supported: there is no code execution here.".to_string(),
                "output_config" => "`output_config` is only accepted with `effort`; structured output formats are not supported.".to_string(),
                _ => format!("`{name}` (or this value of it) is not supported by this server's /v1/messages."),
            });
        }
    }
    let model = get("model").map(|m| text_of(m, "model")).transpose()?.map(|m| m.trim().to_string()).filter(|m| !m.is_empty());
    if model.is_none() {
        return Err("`model` is required.".into());
    }
    let mut chat = json!({});
    match get("max_tokens") {
        Some(n) => {
            let n = n.as_u64().filter(|n| *n >= 1).ok_or("`max_tokens` must be an integer of at least 1.")?;
            chat["max_tokens"] = json!(n);
        }
        None if count => {}
        None => return Err("`max_tokens` is required.".into()),
    }
    for (k, max) in [("temperature", 1.0), ("top_p", 1.0)] {
        if let Some(x) = get(k) {
            x.as_f64().filter(|x| (0.0..=max).contains(x)).ok_or_else(|| format!("`{k}` must be a number from 0 to {max}."))?;
            chat[k] = x.clone();
        }
    }
    if let Some(k) = get("top_k") {
        k.as_u64().ok_or("`top_k` must be an integer of 0 or more.")?;
        chat["top_k"] = k.clone();
    }
    let stream = match get("stream") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`stream` must be true or false.".into()),
    };
    if count && stream {
        return Err("`stream` is not accepted by count_tokens.".into());
    }
    let mut stops = Vec::new();
    if let Some(s) = get("stop_sequences") {
        for x in s.as_array().ok_or("`stop_sequences` must be a list of strings.")? {
            match x.as_str() {
                Some(t) if !t.is_empty() => stops.push(t.to_string()),
                _ => return Err("`stop_sequences` must be a list of non-empty strings.".into()),
            }
        }
    }
    // thinking: the model's own switch (only Qwen3.5 has one); `budget_tokens` becomes the reasoning effort of the models that have
    // that setting (A27-E7, `reasoning_effort::of_budget`); without a budget the Settings value stays
    let mut thinking = false;
    if let Some(t) = get("thinking") {
        match t.get("type").and_then(Value::as_str) {
            Some("enabled" | "adaptive") => {
                if let Some(b) = t.get("budget_tokens").filter(|b| !b.is_null()) {
                    let n = b.as_u64().ok_or("`thinking.budget_tokens` must be an integer.")?;
                    if !crate::imagegen::loadclock::plant(1) {
                        chat["reasoning_effort"] = json!(crate::reasoning_effort::of_budget(n));
                    }
                }
                thinking = true;
                chat["enable_thinking"] = json!(true);
            }
            Some("disabled") => chat["enable_thinking"] = json!(false),
            _ => return Err("`thinking.type` must be \"enabled\", \"adaptive\" or \"disabled\".".into()),
        }
    }
    let mut msgs = messages(get("messages").unwrap_or(&Value::Null))?;
    if let Some(s) = get("system") {
        let s = system_text(s)?;
        if !s.is_empty() {
            msgs.insert(0, json!({ "role": "system", "content": s }));
        }
    }
    let has_images = msgs.iter().any(|m| m["content"].as_array().is_some_and(|a| a.iter().any(|p| p["type"] == "image_url")));
    chat["messages"] = Value::Array(msgs);
    let (mut names, mut tools_raw) = (Vec::<String>::new(), Vec::new());
    if let Some(t) = get("tools") {
        let (list, raw) = tools_of(t, ordered.get("tools"))?;
        names = list.iter().filter_map(|t| t["function"]["name"].as_str().map(str::to_string)).collect();
        if !list.is_empty() {
            chat["tools"] = Value::Array(list);
        }
        tools_raw = raw;
    }
    if let Some(c) = get("tool_choice") {
        let o = c.as_object().ok_or("`tool_choice` must be an object such as {\"type\": \"auto\"}.")?;
        let mapped = match o.get("type").and_then(Value::as_str) {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => json!({ "type": "function", "function": { "name": text_of(o.get("name").unwrap_or(&Value::Null), "tool_choice.name")? } }),
            _ => return Err("`tool_choice.type` must be \"auto\", \"any\", \"tool\" or \"none\".".into()),
        };
        if o.get("disable_parallel_tool_use").and_then(Value::as_bool) == Some(true) {
            chat["parallel_tool_calls"] = json!(false);
        }
        if (mapped.is_object() || mapped == "required") && names.is_empty() {
            return Err("`tool_choice` forces a tool call, but there are no `tools`.".into());
        }
        if !names.is_empty() {
            chat["tool_choice"] = mapped;
        }
    }
    if get("keep_alive").is_some() && !crate::idle::plant(4) {
        crate::idle::parse_keep_alive(body)?;
        chat["keep_alive"] = body["keep_alive"].clone();
    }
    crate::lora_pick::carry(body, &mut chat);
    chat["model"] = json!(model.clone().unwrap_or_default());
    let raw = J::Obj(vec![("tools".into(), J::Arr(tools_raw))]).render(tools::Style::Compact);
    Ok(Converted { chat, raw, stream, thinking, stops, model, has_images })
}

/// The model the request means. The names clients send by default (`claude-...`) have no meaning here: they mean the loaded model.
/// `buriti` (the name the examples of the API screen use) also means the loaded model, but it goes to the shared core as it is, so
/// every route answers it the same way (`v1_swap::resolve`, A19-BURITI-1). Any other name is one of `GET /v1/models`, and the chat
/// core swaps to it if it is installed.
fn model_for_core(chat: &mut Value, requested: &str) {
    let r = requested.to_ascii_lowercase();
    if r.starts_with("claude") {
        if let Some(o) = chat.as_object_mut() {
            o.remove("model");
        }
    }
}

// ------------------------------------------------------------------------------------------------ answer

/// Cuts the generated text at the first of the client's `stop_sequences` (and says which). The engine is not given the sequences:
/// it cannot tell a stop text from the end of the answer, and `stop_reason` has to.
struct StopScan {
    stops: Vec<String>,
    hold: String,
}

impl StopScan {
    /// Text that is safe to send, and the sequence that ended the answer, if one did.
    fn feed(&mut self, t: &str) -> (String, Option<String>) {
        self.hold.push_str(t);
        let mut best: Option<(usize, &String)> = None;
        for s in &self.stops {
            if let Some(p) = self.hold.find(s.as_str()) {
                if best.map_or(true, |(bp, bs)| p < bp || (p == bp && s.len() > bs.len())) {
                    best = Some((p, s));
                }
            }
        }
        if let Some((p, s)) = best {
            let (out, hit) = (self.hold[..p].to_string(), s.clone());
            self.hold.clear();
            return (out, Some(hit));
        }
        // keep the end that may still grow into a stop sequence
        let mut keep = 0;
        for s in &self.stops {
            for n in (1..s.len()).rev() {
                if n <= self.hold.len() && s.is_char_boundary(n) && self.hold.is_char_boundary(self.hold.len() - n) && self.hold.ends_with(&s[..n]) {
                    keep = keep.max(n);
                    break;
                }
            }
        }
        let cut = self.hold.len() - keep;
        (self.hold.drain(..cut).collect(), None)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.hold)
    }
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Splits a leading `<think>...</think>` (the way Qwen3 and DeepSeek-R1 think inside the text) from the answer.
enum Splitter {
    /// still deciding whether the text opens with `<think>`
    Start(String),
    Think(String),
    /// the answer; `true` while the newlines right after `</think>` are still to be dropped
    Plain(bool),
}

enum Piece {
    Think(String),
    Text(String),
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
                    let mut keep = 0;
                    for n in (1..THINK_CLOSE.len()).rev() {
                        if n <= hold.len() && hold.is_char_boundary(hold.len() - n) && hold.ends_with(&THINK_CLOSE[..n]) {
                            keep = n;
                            break;
                        }
                    }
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

#[derive(Clone, Copy, PartialEq)]
enum BlockKind {
    Text,
    Thinking,
}

struct Open {
    kind: BlockKind,
    text: String,
}

/// A `tool_use` block that is open in the stream: its arguments arrive as `input_json_delta` pieces (A24).
struct OpenTool {
    id: String,
    name: String,
    args: String,
}

/// Test only: `BURITI_PLANT_A24_ANTHSTREAM=<n>` plants defect `n` in the tool-call streaming; never true outside the tests.
#[cfg(test)]
fn plant_a24(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A24_ANTHSTREAM").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant_a24(_: u32) -> bool {
    false
}

fn ev(kind: &str, mut body: Value) -> Value {
    body["type"] = json!(kind);
    body
}

fn tool_use_id() -> String {
    openai::rand_id("toolu").replacen('-', "_", 1)
}

type Tool = (tools::ToolFormat, Vec<String>, tools::ToolChoice);

/// Turns the engine's chat chunks into Messages events and, at the end, the message.
pub struct Assembler {
    id: String,
    model: String,
    thinking: bool,
    stops: Option<StopScan>,
    split: Option<Splitter>,
    tool: Option<tools::ToolStream>,
    open: Option<Open>,
    open_tool: Option<OpenTool>,
    /// how many `tool_use` blocks were closed after being streamed in pieces
    tool_blocks: usize,
    /// finished content blocks
    content: Vec<Value>,
    pinged: bool,
    /// the engine's `finish_reason`
    finish: Option<String>,
    stop_hit: Option<String>,
    /// a stop sequence ended the answer: the rest of the engine's stream is not read
    pub early: bool,
    reason: &'static str,
    /// (prompt, completion) tokens as the engine counted them
    usage: Option<(u64, u64)>,
    /// A44: prompt tokens the engine served from its cache (`usage.prompt_tokens_details.cached_tokens`); `None` when it did not say
    cached: Option<u64>,
    /// prompt tokens counted before the stream started
    announced: Option<u64>,
    chunks: u64,
    tool_error: Option<String>,
    pub error: Option<String>,
    /// A27: time since something went out (`tools/pings.rs`)
    quiet: tools::pings::Quiet,
}

impl Assembler {
    pub fn new(model: String, thinking: bool, stops: Vec<String>, tool: Option<Tool>) -> Assembler {
        Assembler {
            id: openai::rand_id("msg").replacen('-', "_", 1),
            model,
            thinking,
            stops: (!stops.is_empty()).then(|| StopScan { stops, hold: String::new() }),
            split: thinking.then(|| Splitter::Start(String::new())),
            tool: tool.map(|(fmt, offered, _)| tools::ToolStream::new(&fmt, &offered)),
            open: None,
            open_tool: None,
            tool_blocks: 0,
            content: vec![],
            pinged: false,
            finish: None,
            stop_hit: None,
            early: false,
            reason: "end_turn",
            usage: None,
            cached: None,
            announced: None,
            chunks: 0,
            tool_error: None,
            error: None,
            quiet: tools::pings::Quiet::new(),
        }
    }

    #[cfg(test)]
    fn ping_every(&mut self, every: std::time::Duration) {
        self.quiet.set_every(every);
    }

    fn usage_json(&self) -> Value {
        let (p, c) = self.usage.unwrap_or((0, self.chunks));
        let mut u = json!({ "input_tokens": p, "output_tokens": c });
        // A44: `input_tokens` stays the whole prompt (unchanged); `cache_read_input_tokens` says how much of it was reused. The engine has no
        // notion of cache WRITES (it caches everything it computes, nothing is requested), so `cache_creation_input_tokens` is left out
        // rather than reported as a made-up number.
        if let Some(n) = self.cached {
            u[if crate::openai::reuse_plant(4) { "cache_read_tokens" } else { "cache_read_input_tokens" }] = json!(n.min(p));
        }
        u
    }

    /// The prompt size counted before the stream starts (see `count_prompt`); `None` when it could not be counted.
    pub fn announce_input_tokens(&mut self, n: Option<u64>) {
        self.announced = n;
    }

    /// `message_start`: `input_tokens` is the prompt count made before the stream (0 when it could not be counted); the
    /// output count is not known yet. `message_delta` carries the engine's final usage.
    pub fn start(&self) -> Vec<Value> {
        let m = json!({ "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [], "stop_reason": null, "stop_sequence": null,
            "usage": { "input_tokens": if crate::named_models::plant(8) { 0 } else { self.announced.unwrap_or(0) }, "output_tokens": 0 } });
        vec![ev("message_start", json!({ "message": m }))]
    }

    /// A24: the calls of the JSON formats go out as `input_json_delta` pieces while the model writes them (the other formats keep the
    /// whole call in one delta at the end, which the protocol allows). Only the streamed answer turns it on.
    pub fn stream_tool_fragments(&mut self) {
        if let Some(ts) = self.tool.as_mut() {
            ts.stream_fragments(tool_use_id);
        }
    }

    fn begin_tool(&mut self, id: String, name: String, out: &mut Vec<Value>) {
        let index = self.content.len();
        out.push(ev("content_block_start", json!({ "index": index, "content_block": { "type": "tool_use", "id": id, "name": name, "input": {} } })));
        if !self.pinged {
            self.pinged = true;
            out.push(ev("ping", json!({})));
        }
        self.open_tool = Some(OpenTool { id, name, args: String::new() });
    }

    fn close_tool(&mut self, out: &mut Vec<Value>) {
        let Some(o) = self.open_tool.take() else { return };
        if !plant_a24(2) {
            out.push(ev("content_block_stop", json!({ "index": self.content.len() })));
        }
        let input: Value = serde_json::from_str(&o.args).ok().filter(Value::is_object).unwrap_or_else(|| json!({}));
        self.content.push(json!({ "type": "tool_use", "id": o.id, "name": o.name, "input": input }));
        self.tool_blocks += 1;
    }

    /// The fragments of the call reader: a start closes whatever block is open and opens a `tool_use` block; the pieces of the arguments
    /// are `input_json_delta` events of that block.
    fn frags(&mut self, frags: Vec<tools::incr::Frag>, out: &mut Vec<Value>) {
        for f in frags {
            match f {
                tools::incr::Frag::Start { id, name, .. } => {
                    // planted 5: the previous block is not closed (the next call overwrites it)
                    if !plant_a24(5) {
                        self.close(out);
                    }
                    self.begin_tool(id, name, out);
                }
                tools::incr::Frag::Args { text, .. } => {
                    let Some(o) = self.open_tool.as_mut() else { continue };
                    if text.is_empty() {
                        continue;
                    }
                    let piece = if plant_a24(3) && !o.args.is_empty() { text.chars().skip(1).collect::<String>() } else { text.clone() };
                    o.args.push_str(&text);
                    let index = if plant_a24(1) { self.content.len() + 1 } else { self.content.len() };
                    out.push(ev("content_block_delta", json!({ "index": index, "delta": { "type": "input_json_delta", "partial_json": piece } })));
                }
            }
        }
    }

    fn begin(&mut self, kind: BlockKind, out: &mut Vec<Value>) {
        self.close_tool(out);
        if self.open.as_ref().is_some_and(|o| o.kind != kind) {
            self.close(out);
        }
        if self.open.is_none() {
            let block = match kind {
                BlockKind::Text => json!({ "type": "text", "text": "" }),
                BlockKind::Thinking => json!({ "type": "thinking", "thinking": "", "signature": "" }),
            };
            out.push(ev("content_block_start", json!({ "index": self.content.len(), "content_block": block })));
            if !self.pinged {
                self.pinged = true;
                out.push(ev("ping", json!({})));
            }
            self.open = Some(Open { kind, text: String::new() });
        }
    }

    fn delta(&mut self, kind: BlockKind, s: &str, out: &mut Vec<Value>) {
        if s.is_empty() {
            return;
        }
        self.begin(kind, out);
        let d = match kind {
            BlockKind::Text => json!({ "type": "text_delta", "text": s }),
            BlockKind::Thinking => json!({ "type": "thinking_delta", "thinking": s }),
        };
        out.push(ev("content_block_delta", json!({ "index": self.content.len(), "delta": d })));
        if let Some(o) = self.open.as_mut() {
            o.text.push_str(s);
        }
    }

    fn close(&mut self, out: &mut Vec<Value>) {
        self.close_tool(out);
        let Some(o) = self.open.take() else { return };
        out.push(ev("content_block_stop", json!({ "index": self.content.len() })));
        self.content.push(match o.kind {
            BlockKind::Text => json!({ "type": "text", "text": o.text }),
            BlockKind::Thinking => json!({ "type": "thinking", "thinking": o.text, "signature": "" }),
        });
    }

    /// Answer text after the stop scan and the think splitter: tool calls are read out of it.
    fn answer(&mut self, t: &str, out: &mut Vec<Value>) {
        let (live, frags) = match self.tool.as_mut() {
            Some(ts) if !t.is_empty() => {
                let live = ts.feed(t);
                (live, ts.take_fragments())
            }
            _ => (t.to_string(), Vec::new()),
        };
        self.delta(BlockKind::Text, &live, out);
        self.frags(frags, out);
    }

    fn pieces(&mut self, ps: Vec<Piece>, out: &mut Vec<Value>) {
        for p in ps {
            match p {
                Piece::Think(t) => self.delta(BlockKind::Thinking, &t, out),
                Piece::Text(t) => self.answer(&t, out),
            }
        }
    }

    fn route(&mut self, t: &str, out: &mut Vec<Value>) {
        match self.split.as_mut() {
            Some(sp) => {
                let ps = sp.feed(t);
                self.pieces(ps, out);
            }
            None => self.answer(t, out),
        }
    }

    fn ingest(&mut self, t: &str, out: &mut Vec<Value>) {
        let Some(sc) = self.stops.as_mut() else { return self.route(t, out) };
        let (text, hit) = sc.feed(t);
        self.route(&text, out);
        if hit.is_some() {
            self.stop_hit = hit;
            self.early = true;
        }
    }

    /// The answer is complete (the engine said so, or a stop sequence came): flushes what was held back and closes the blocks.
    fn finish_all(&mut self, engine_finish: &str, out: &mut Vec<Value>) {
        self.finish = Some(engine_finish.to_string());
        if self.stop_hit.is_none() {
            if let Some(sc) = self.stops.as_mut() {
                let rest = sc.flush();
                self.route(&rest, out);
            }
        }
        if let Some(sp) = self.split.as_mut() {
            let ps = sp.flush();
            self.pieces(ps, out);
        }
        let mut calls = Vec::new();
        let mut started = 0;
        if let Some(mut ts) = self.tool.take() {
            let done = ts.finish(&mut tool_use_id);
            started = ts.fragment_calls().len();
            if !plant_a24(4) {
                self.delta(BlockKind::Text, &done.tail, out);
            }
            self.tool_error = done.outcome.error.clone().or_else(|| openai::fragment_mismatch(ts.fragment_calls(), &done.outcome));
            calls = done.outcome.calls;
        }
        self.close(out);
        // the calls already sent in pieces are not sent again; the others (the formats that are not streamed) go whole in one delta
        for c in calls.iter().skip(started) {
            let index = self.content.len();
            self.begin_tool(c.id.clone(), c.name.clone(), out);
            out.push(ev("content_block_delta", json!({ "index": index, "delta": { "type": "input_json_delta", "partial_json": c.arguments } })));
            if let Some(o) = self.open_tool.as_mut() {
                o.args = c.arguments.clone();
            }
            self.close_tool(out);
        }
        if self.content.is_empty() {
            // an empty answer still has a text block (clients index into `content`)
            self.begin(BlockKind::Text, out);
            self.close(out);
        }
        // planted 6: only the calls sent whole count for the stop reason
        let called = if plant_a24(6) { calls.len() > started } else { !calls.is_empty() || self.tool_blocks > 0 };
        self.reason = if called {
            "tool_use"
        } else if self.stop_hit.is_some() {
            "stop_sequence"
        } else if engine_finish == "length" {
            "max_tokens"
        } else {
            "end_turn"
        };
    }

    /// One chunk of the engine.
    pub fn feed(&mut self, v: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        if self.error.is_some() || self.early {
            return out;
        }
        if let Some(e) = crate::transcribe::engine_error(v) {
            self.error = Some(e);
            return out;
        }
        // the token count may come with the last chunk or after it (llama-server)
        if let Some(u) = openai::normalize_usage(v) {
            self.usage = Some((u["prompt_tokens"].as_u64().unwrap_or(0), u["completion_tokens"].as_u64().unwrap_or(0)));
            self.cached = u["prompt_tokens_details"]["cached_tokens"].as_u64();
        }
        if self.finish.is_some() {
            return out;
        }
        let ch = &v["choices"][0];
        if let Some(r) = ch["delta"]["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
            if self.thinking {
                self.delta(BlockKind::Thinking, r, &mut out);
            }
        }
        if let Some(t) = ch["delta"]["content"].as_str().filter(|t| !t.is_empty()) {
            self.chunks += 1;
            self.ingest(t, &mut out);
        }
        if self.early {
            self.finish_all("stop", &mut out);
        } else if let Some(f) = ch["finish_reason"].as_str() {
            self.finish_all(f, &mut out);
        }
        // A27: the model is writing but nothing can go out yet (a held call, reasoning nobody asked for)
        if self.finish.is_none() && self.quiet.after(!out.is_empty(), std::time::Instant::now()) && !tools::pings::plant(6) {
            out.push(ev("ping", json!({})));
        }
        out
    }

    /// The engine's stream ended (or the answer was cut by a stop sequence): the closing events, or the error.
    pub fn end(&mut self) -> Vec<Value> {
        if self.error.is_none() && self.finish.is_none() {
            self.error = Some("The engine stopped before finishing the answer.".into());
        }
        if let Some(e) = &self.error {
            let (_, kind) = engine_failure(e);
            return vec![ev("error", json!({ "error": { "type": kind, "message": e } }))];
        }
        vec![
            ev("message_delta", json!({ "delta": { "stop_reason": self.reason, "stop_sequence": self.stop_hit }, "usage": self.usage_json() })),
            ev("message_stop", json!({})),
        ]
    }

    /// The finished message (non-streaming answer).
    pub fn message(&self) -> Value {
        let mut m = json!({ "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": self.content,
            "stop_reason": self.reason, "stop_sequence": self.stop_hit, "usage": self.usage_json() });
        if let Some(t) = &self.tool_error {
            m["buriti_tool_call_error"] = json!(t);
        }
        m
    }
}

fn sse(v: &Value) -> Bytes {
    Bytes::from(format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or("error")))
}

// ------------------------------------------------------------------------------------------------ handlers

fn parse(raw: &Bytes) -> Result<(Value, String), Response> {
    let text = std::str::from_utf8(raw).map_err(|_| bad("The body is not UTF-8."))?;
    match serde_json::from_str::<Value>(text) {
        Ok(v) if v.is_object() => Ok((v, text.to_string())),
        Ok(_) => Err(bad("The body must be a JSON object.")),
        Err(e) => Err(bad(format!("Invalid JSON: {e}"))),
    }
}

/// How long the stream may stay silent before a `ping` event goes out (a long prefill sends nothing for a long time, and
/// proxies and SDK clients drop a connection that stays quiet). Short under test so the HTTP test needs no long wait.
#[cfg(not(test))]
const PING_EVERY: std::time::Duration = std::time::Duration::from_secs(10);
#[cfg(test)]
const PING_EVERY: std::time::Duration = std::time::Duration::from_millis(40);

/// Test only: `BURITI_PLANT_A21_PING=<n>` plants defect `n` in the ping timer; never true outside the tests.
fn plant_ping(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A21_PING").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// What `next_or_ping` found: the next item (`None` = the stream ended) or a silence that lasted until `wait` finished.
#[derive(Debug, PartialEq)]
enum Tick<T> {
    Item(Option<T>),
    Ping,
}

/// Waits for the next item of `s`; if `wait` (the silence timer) finishes first, answers `Ping`. An item that is already ready
/// always wins over a finished timer, so a busy stream never gets a ping. The timer is a parameter so tests need no real time.
async fn next_or_ping<S, W>(s: &mut S, wait: W) -> Tick<S::Item>
where
    S: Stream + Unpin,
    W: std::future::Future<Output = ()>,
{
    if plant_ping(1) {
        // planted: no timer at all
        return Tick::Item(s.next().await);
    }
    if plant_ping(2) {
        // planted: the timer wins over a ready item
        tokio::select! {
            biased;
            _ = wait => return Tick::Ping,
            v = s.next() => return Tick::Item(v),
        }
    }
    tokio::select! {
        biased;
        v = s.next() => Tick::Item(v),
        _ = wait => Tick::Ping,
    }
}

struct Live {
    events: Pin<Box<dyn Stream<Item = Value> + Send>>,
    a: Assembler,
    queue: VecDeque<Bytes>,
    over: bool,
}

/// `POST /v1/messages`
pub async fn messages_handler(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let (mut body, text) = match parse(&raw) {
        Ok(p) => p,
        Err(r) => return r,
    };
    // `X-Buriti-Keep-Alive`: the body field wins, the header comes next (for clients that cannot put a field in the body)
    if !crate::idle::plant_s2(1) {
        if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
            return bad(e);
        }
    }
    if let Err(e) = crate::v1_files::resolve(&st, &headers, &mut body, crate::v1_files::Door::Anthropic).await {
        return e.answer(true);
    }
    let mut conv = match convert(&body, &text, false) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    model_for_core(&mut conv.chat, conv.model.as_deref().unwrap_or(""));
    // a named custom model: its stored prompt and parameters are in the body before the prompt is counted (`named_models.rs`)
    if let Err(r) = crate::named_models::resolve_body(&st, &mut conv.chat).await {
        return convert_error(r).await;
    }
    // a stream announces the prompt size in `message_start` (before any token exists): count it first, with the very path of
    // `count_tokens`. Best effort: images, an engine that cannot count, or any failure leave 0 there (the request still runs and
    // its own error, if any, comes from `start_chat` below).
    let announced = if conv.stream && !conv.has_images { count_prompt(&st, &conv.chat, conv.raw.as_bytes()).await.ok().flatten() } else { None };
    let ChatRun { upstream, served, tool, .. } = match openai::start_chat(&st, conv.chat, conv.raw.as_bytes()).await {
        Ok(r) => r,
        Err(r) => return convert_error(r).await,
    };
    let model = match served {
        Some(m) => m,
        None => openai::model_id(&*st.settings.read().await),
    };
    let mut a = Assembler::new(model, conv.thinking, conv.stops, tool);
    a.announce_input_tokens(announced);
    if conv.stream {
        a.stream_tool_fragments();
    }
    let events = Box::pin(sse_events(upstream));
    if conv.stream {
        let queue: VecDeque<Bytes> = a.start().iter().map(sse).collect();
        let live = Live { events, a, queue, over: false };
        let body = stream::unfold(live, |mut l| async move {
            loop {
                if let Some(b) = l.queue.pop_front() {
                    return Some((b, l));
                }
                if l.over {
                    return None;
                }
                let next = if l.a.early { Tick::Item(None) } else { next_or_ping(&mut l.events, tokio::time::sleep(PING_EVERY)).await };
                match next {
                    Tick::Ping => {
                        // the model is still reading the prompt: keep the connection alive
                        l.queue.push_back(sse(&ev("ping", json!({}))));
                        l.a.quiet.after(true, std::time::Instant::now());
                    }
                    Tick::Item(Some(v)) => {
                        let evs = l.a.feed(&v);
                        l.queue.extend(evs.iter().map(sse));
                        if l.a.early || l.a.error.is_some() {
                            l.queue.extend(l.a.end().iter().map(sse));
                            l.over = true;
                        }
                    }
                    Tick::Item(None) => {
                        // an early stop already produced its events in `feed`
                        let evs = l.a.end();
                        l.queue.extend(evs.iter().map(sse));
                        l.over = true;
                    }
                }
            }
        });
        return openai::sse_response(body);
    }
    let mut events = events;
    while let Some(v) = events.next().await {
        a.feed(&v);
        if a.early || a.error.is_some() {
            break;
        }
    }
    a.end();
    if let Some(e) = &a.error {
        let (status, kind) = engine_failure(e);
        return err(status, kind, e.clone());
    }
    Json(a.message()).into_response()
}

/// `POST /v1/messages/count_tokens`: the prompt tokens of the same request, with the loaded model's chat template and tokenizer.
pub async fn count_tokens_handler(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    let (mut body, text) = match parse(&raw) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if let Err(e) = crate::v1_files::resolve(&st, &headers, &mut body, crate::v1_files::Door::Anthropic).await {
        return e.answer(true);
    }
    let mut conv = match convert(&body, &text, true) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    if conv.has_images {
        return bad("Image blocks cannot be counted: the number of tokens of an image depends on the vision model and its tiling.");
    }
    model_for_core(&mut conv.chat, conv.model.as_deref().unwrap_or(""));
    if let Err(r) = crate::named_models::resolve_body(&st, &mut conv.chat).await {
        return convert_error(r).await;
    }
    match count_prompt(&st, &conv.chat, conv.raw.as_bytes()).await {
        Ok(Some(n)) => Json(json!({ "input_tokens": n })).into_response(),
        Ok(None) => bad("The active engine cannot count tokens: use Buriti's own engine (Settings, Engine)."),
        Err(r) => r,
    }
}

/// The prompt tokens of a converted request (the prompt after the chat template, with tools when the request has them): the ONE
/// counting path of `count_tokens` and of `message_start.usage.input_tokens`, so the two numbers always agree. `Ok(None)`: the
/// engine in use cannot count (llama.cpp). `Err`: the response to send (a request error, or the engine could not be made ready).
async fn count_prompt(st: &Shared, chat: &Value, raw: &[u8]) -> Result<Option<u64>, Response> {
    let (engine, _lease) = match openai::ready_engine_for(st, chat.get("model").and_then(Value::as_str)).await {
        Ok(e) => e,
        Err(r) => return Err(convert_error(r).await),
    };
    let msgs: Vec<ChatMsg> = if tools::wants_tools(chat) {
        match tools::plan(chat, raw, &engine.tool_support()) {
            Ok(p) => p.messages,
            Err(e) => return Err(bad(e)),
        }
    } else {
        let mut v = Vec::new();
        for m in chat["messages"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            match openai::content_text(&m["content"]) {
                Ok(content) => v.push(ChatMsg { role: m["role"].as_str().unwrap_or("user").to_string(), content }),
                Err(e) => return Err(bad(e)),
            }
        }
        v
    };
    let thinking = chat["enable_thinking"].as_bool().unwrap_or(true);
    Ok(tokio::task::spawn_blocking(move || engine.count_prompt_tokens(&msgs, thinking)).await.ok().flatten().map(|n| n as u64))
}

/// `GET /v1/models`: the OpenAI list, or the Anthropic one for a client that sends `anthropic-version`.
pub async fn models_handler(State(st): State<Shared>, headers: HeaderMap) -> Response {
    if !headers.contains_key("anthropic-version") {
        return openai::models(State(st)).await.into_response();
    }
    let ids: Vec<String> = {
        let list = openai::models(State(st)).await.0;
        list["data"].as_array().map(|a| a.iter().filter_map(|m| m["id"].as_str().map(str::to_string)).collect()).unwrap_or_default()
    };
    let data: Vec<Value> = ids.iter().map(|id| json!({ "type": "model", "id": id, "display_name": id, "created_at": "1970-01-01T00:00:00Z" })).collect();
    Json(json!({ "data": data, "has_more": false, "first_id": ids.first(), "last_id": ids.last() })).into_response()
}

// `anthropic-version` (any value) and `anthropic-beta` are read by nobody: the headers are accepted and ignored.

#[cfg(test)]
#[path = "anthropic_http_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "anthropic_a44_tests.rs"]
mod anthropic_a44_tests;
