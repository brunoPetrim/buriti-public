//! Mistral tool calls (0.8.5): the two layouts of the `[AVAILABLE_TOOLS]` family, as the templates of the real files write them.
//!
//! * `Kind::Json` (Mistral Nemo 12B, `Chat::Tekken` without system tags): the tools block is written in FRONT of the `[INST]` of the LAST user
//!   message; a call is `[TOOL_CALLS][{"name": ..., "arguments": {...}, "id": "<9 alphanumeric>"}, ...]` and the text of the assistant message
//!   is dropped; a result is `[TOOL_RESULTS]{"content": <text as is>, "call_id": "<id>"}[/TOOL_RESULTS]`.
//! * `Kind::Args` (Ministral 3, Devstral Small 2, arch `mistral3`): the tools block (`tools | tojson`) comes right after the system block; a call is
//!   `[TOOL_CALLS]name[ARGS]{json}` (after the text of the assistant message, calls written one after the other); a result is
//!   `[TOOL_RESULTS]text[/TOOL_RESULTS]` with no id.
//!
//! The markers are CONTROL tokens of the vocabulary. The renderer therefore does not write them as text: it hands the tokenizer three internal
//! roles (never sent by a client; `parse_messages` lets only the OpenAI roles through) and two private-use characters that only mean something
//! inside the role `CALLS_ROLE`. Text of the client never becomes a marker: the characters are removed from every client string.
//!
//! The tool-call ids: the Nemo template raises an exception unless an id is 9 characters long. The renderer keeps an id that already is 9 ASCII
//! letters or digits and otherwise derives one from the client's id (FNV-1a, base 36), so the call and its result agree. The Ministral/Devstral
//! templates carry no id. The ids of the calls the model writes are replaced by the ones of the server (`new_id`), as in the other formats.
//!
//! Nothing here was compared with the C++ parser of llama.cpp b12606 (its source was not readable); the layouts follow the template text and
//! the recorded renderings in `tools/fixtures/tool-prompts/`.

use serde_json::Value;

use super::{args_spaced, msg, Call, Outcome, Style, Tool, J};
use crate::engine::ChatMsg;

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>` (50..59) makes the code wrong in one known way.
/// Compiled to `false` outside tests.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Mistral Nemo: JSON list of calls with ids
    Json,
    /// Ministral 3 / Devstral Small 2: `name[ARGS]{json}`
    Args,
}

/// Internal role: the tools block (the content is the text between `[AVAILABLE_TOOLS]` and `[/AVAILABLE_TOOLS]`). It follows the system message.
/// It starts with `system` so the context policy keeps it with the system prefix.
pub const TOOLS_ROLE: &str = "system+mistral-tools";
/// Internal role: an assistant message with calls. The content holds `CALL` where the token `[TOOL_CALLS]` goes and `ARGS` where `[ARGS]` goes.
pub const CALLS_ROLE: &str = "assistant+mistral";
/// Internal role: a tool result; the tokenizer wraps the content in `[TOOL_RESULTS]` ... `[/TOOL_RESULTS]`.
pub const RESULT_ROLE: &str = "tool+mistral";
/// Private-use characters standing for the control tokens `[TOOL_CALLS]` and `[ARGS]` inside `CALLS_ROLE`.
pub const CALL: char = '\u{E000}';
pub const ARGS: char = '\u{E001}';

/// What the model writes before a call (a control token whose text the decoder keeps in the tekken vocabulary).
pub const OPEN: &str = "[TOOL_CALLS]";
const ARGS_TEXT: &str = "[ARGS]";

/// For the arm of `Chat::Tekken` in `native/tokenizer.rs` (planted bug 55, tests only; `false` otherwise).
pub(crate) fn planted(n: u8) -> bool {
    plant(n)
}

fn clean(s: &str) -> String {
    if plant(53) {
        return s.to_string();
    }
    s.chars().filter(|c| *c != CALL && *c != ARGS).collect()
}

/// An id the Nemo template accepts: 9 ASCII letters or digits.
pub fn id_fits(id: &str) -> bool {
    id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// The id written in the prompt for a client id (the same function for the call and for its result, so they always agree).
pub fn template_id(client_id: &str) -> String {
    if id_fits(client_id) && !plant(54) {
        return client_id.to_string();
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for b in client_id.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    let mut out = String::with_capacity(9);
    for _ in 0..9 {
        out.push(char::from_digit((h % 36) as u32, 36).unwrap_or('0'));
        h /= 36;
    }
    out
}

/// `[AVAILABLE_TOOLS]` text of the Nemo template: for each tool `{"type": "function", "function": {` then the members of `function` (the key
/// `return` is skipped) as `"key": "text"` for a string (the text is NOT escaped) and `"key": tojson` otherwise, `, ` between them.
fn nemo_tools(tools: &[Tool]) -> String {
    let mut out = String::from("[");
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str("{\"type\": \"function\", \"function\": {");
        if let Some(J::Obj(members)) = t.json.get("function") {
            let mut first = true;
            for (k, v) in members.iter().filter(|(k, _)| k != "return") {
                if !first {
                    out.push_str(", ");
                }
                first = false;
                match v {
                    // planted 50: the text goes through `tojson` (escaped) instead of being written as it is
                    J::Str(s) if plant(50) => out.push_str(&format!("\"{k}\": {}", J::Str(s.clone()).render(Style::Spaced))),
                    J::Str(s) => out.push_str(&format!("\"{k}\": \"{s}\"")),
                    other => out.push_str(&format!("\"{k}\": {}", other.render(Style::Spaced))),
                }
            }
        }
        out.push_str("}}");
    }
    out.push(']');
    out
}

/// `tools | tojson` of the Ministral/Devstral templates: the list exactly as the client sent it.
fn args_tools(tools: &[Tool]) -> String {
    J::Arr(tools.iter().map(|t| t.json.clone()).collect()).render(Style::Spaced)
}

/// The prompt side: the client's `messages` as messages for the tokenizer (see the module text for the internal roles).
pub(super) fn render(kind: Kind, messages: &Value, tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let arr = messages.as_array().ok_or("`messages` is missing.")?;
    let mut out: Vec<ChatMsg> = Vec::new();
    let mut tools_done = tools.is_empty();
    let mut next_call = 0usize;
    // the ids of the last assistant message with calls, for a result that names none
    let mut pending: Vec<String> = Vec::new();
    for (i, m) in arr.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let content = crate::openai::content_text(m.get("content").unwrap_or(&Value::Null))?;
        if !tools_done && !(i == 0 && matches!(role, "system" | "developer")) {
            // the tools block follows the (optional) system message
            out.push(msg(TOOLS_ROLE, if kind == Kind::Json { nemo_tools(tools) } else { args_tools(tools) }));
            tools_done = true;
        }
        match role {
            "system" | "developer" => {
                if i != 0 {
                    return Err("The Mistral templates only accept a system message at the start of the conversation.".into());
                }
                out.push(msg("system", content));
            }
            "user" => out.push(msg("user", content)),
            "assistant" => {
                let calls = m.get("tool_calls").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
                if calls.is_empty() {
                    out.push(msg("assistant", content));
                    continue;
                }
                let mut body = String::new();
                if kind == Kind::Args {
                    body.push_str(&clean(&content));
                } else {
                    body.push(CALL);
                    body.push('[');
                }
                pending.clear();
                for (j, c) in calls.iter().enumerate() {
                    let f = c.get("function").ok_or("`tool_calls[].function` is missing.")?;
                    let name = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or("`tool_calls[].function.name` is missing.")?;
                    let raw_args = match f.get("arguments") {
                        None | Some(Value::Null) => "{}".to_string(),
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                    };
                    let args = args_spaced(&raw_args, name)?;
                    let client_id = c.get("id").and_then(Value::as_str).unwrap_or("");
                    let seed = if client_id.is_empty() { format!("call-index-{next_call}") } else { client_id.to_string() };
                    let id = template_id(&seed);
                    next_call += 1;
                    pending.push(id.clone());
                    let name_json = serde_json::to_string(name).unwrap_or_default();
                    match kind {
                        Kind::Json => {
                            if j > 0 {
                                body.push_str(if plant(51) { "," } else { ", " });
                            }
                            body.push_str(&format!("{{\"name\": {name_json}, \"arguments\": {args}, \"id\": \"{id}\"}}"));
                        }
                        Kind::Args => {
                            body.push(CALL);
                            body.push_str(name);
                            body.push(ARGS);
                            body.push_str(&args);
                        }
                    }
                }
                if kind == Kind::Json {
                    body.push(']');
                }
                out.push(msg(CALLS_ROLE, body));
            }
            "tool" => {
                let text = match kind {
                    Kind::Args => content,
                    Kind::Json => {
                        let given = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                        let id = if !given.is_empty() {
                            template_id(given)
                        } else if !pending.is_empty() {
                            pending.remove(0)
                        } else {
                            return Err("A tool message without `tool_call_id` has no call to answer.".into());
                        };
                        format!("{{\"content\": {content}, \"call_id\": \"{id}\"}}")
                    }
                };
                out.push(msg(RESULT_ROLE, text));
            }
            other => return Err(format!("role `{other}` is not supported (use system, user, assistant or tool).")),
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

/// Length of the longest end of `pending` that could still become `[TOOL_CALLS]` (the stream holds it back).
pub(super) fn partial_open_len(pending: &str) -> usize {
    if plant(56) {
        return 0;
    }
    for n in (1..=OPEN.len().min(pending.len())).rev() {
        let from = pending.len() - n;
        if pending.is_char_boundary(from) && OPEN.starts_with(&pending[from..]) {
            return n;
        }
    }
    0
}

/// Reads the generated text. No `[TOOL_CALLS]`: plain text. With it, EVERY call must be valid (offered name, JSON object as arguments) or the whole
/// text comes back as `content` with the error; nothing is invented. The text before the marker is the `content`.
pub(super) fn parse(kind: Kind, text: &str, offered: &[String], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = text.find(OPEN) else { return Outcome::plain(text) };
    let content = text[..first].trim_end();
    let after = &text[first + OPEN.len()..];
    let mut calls: Vec<Call> = Vec::new();
    match kind {
        Kind::Json => {
            let body = after.trim();
            let items = match J::parse(body) {
                Ok(J::Arr(items)) => items,
                Ok(_) => return Outcome::invalid(text, "the text after `[TOOL_CALLS]` is not a JSON list".into()),
                Err(e) => return Outcome::invalid(text, format!("the call list is not valid JSON ({e})")),
            };
            if items.is_empty() {
                return Outcome::invalid(text, "the call list is empty".into());
            }
            for item in &items {
                // `one_call` checks the name against `offered` and that `arguments` is a JSON object (an `id` member is ignored)
                match super::one_call(&item.render(Style::Compact), offered, new_id) {
                    Ok(c) => calls.push(c),
                    Err(e) => return Outcome::invalid(text, e),
                }
            }
        }
        Kind::Args => {
            for seg in after.split(OPEN) {
                let Some(p) = seg.find(ARGS_TEXT) else { return Outcome::invalid(text, "a call has no `[ARGS]`".into()) };
                let name = seg[..p].trim();
                if !offered.iter().any(|o| o == name) {
                    return Outcome::invalid(text, format!("the function `{name}` is not in `tools`"));
                }
                let raw = seg[p + ARGS_TEXT.len()..].trim();
                let arguments = if raw.is_empty() {
                    "{}".to_string()
                } else {
                    match J::parse(raw) {
                        Ok(a @ J::Obj(_)) => a.render(Style::Compact),
                        Ok(_) => return Outcome::invalid(text, format!("`arguments` of `{name}` must be a JSON object")),
                        Err(e) => return Outcome::invalid(text, format!("`arguments` of `{name}` is not valid JSON ({e})")),
                    }
                };
                calls.push(Call { id: new_id(), name: name.to_string(), arguments });
            }
        }
    }
    if plant(52) {
        // planted: a second call is lost
        calls.truncate(1);
    }
    Outcome { content: if content.is_empty() { None } else { Some(content.to_string()) }, calls, error: None }
}

#[cfg(test)]
#[path = "mistral_tests.rs"]
mod tests;
