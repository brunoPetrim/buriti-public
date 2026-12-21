//! Tool calls through the GENERIC chat path (round a34, ROADMAP item 122/141): a model whose chat format has no hand-written builder is
//! rendered by the Jinja template of its own file (`native::chat_generic`). This module does the two things the request needs:
//!
//! 1. **The request.** `plan` (`ToolSupport::Generic`) does NOT write the tools block or the call history itself (the template does). It
//!    carries the OpenAI messages and the `tools` array, as the client sent them and in the client's key order, to the Jinja render:
//!    a message that is only `{role, content: text}` stays an ordinary `ChatMsg` (so the context policy still sees user turns); every
//!    other message (`tool_calls`, a `tool` result with its `tool_call_id`, content as a list of text parts, extra keys) becomes ONE
//!    `ChatMsg` with the internal role [`MSG_ROLE`] whose content is that message as compact JSON; the `tools` array is one leading
//!    `ChatMsg` with the internal role [`TOOLS_ROLE`] (it starts with `system`, so the context policy keeps it with the system prefix).
//!    The tokenizer rebuilds the Jinja values from them (`chat_generic::decode_msgs`). What llama.cpp does with these values is copied
//!    in `chat_generic` and nothing more: the recordings of `tools/fixtures/tool-prompts` prove that a template without tool support (Mistral
//!    v0.3, the DeepSeek-R1 distills) just ignores `tools` and that the `tool` role is written by the template, never rewritten.
//! 2. **The reply.** The call syntax is DETECTED from the template text (`detect_format`) and the existing parser of that syntax reads
//!    the reply (`ToolFormat::XmlChat`, `GlmXml`, `Hermes`). A template whose call syntax is not one of those is refused with the
//!    reason (`ToolSupport::No`), never guessed; a template that never mentions `tools` has no function calling at all.
//!    A forced `tool_choice` ("required" or a named function) is refused in the generic path: the grammars were checked against the
//!    hand-written layouts only.
//!
//! The internal roles never come from the API (`openai::parse_messages` and `normalize` only let the OpenAI roles through).

use crate::engine::ChatMsg;

use super::{J, Style, Tool, ToolFormat, ToolSupport};

/// Internal role: ONE OpenAI message as compact JSON (key order of the client kept).
pub const MSG_ROLE: &str = "generic+json";
/// Internal role: the `tools` array as compact JSON. Starts with `system`: the context policy keeps it in the prefix.
pub const TOOLS_ROLE: &str = "system+generic-tools";

/// Planted defects of this module and of `chat_generic` (`BURITI_PLANT_A34_J122=<n>`, tests only; the table is in `tools/plants.js`):
/// 1 the parsed-template cache compares the length only        2 the tools message is dropped when decoding
/// 3 a template without `tools` is taken as supporting them     4 every message is sent as plain role + content (tool_calls lost)
/// 5 a forced `tool_choice` is not refused                       6 the tools message goes LAST instead of first
/// 7 a non-text content part is accepted                         8 the Hermes markers are checked BEFORE the XML ones
#[cfg(test)]
pub(crate) fn plant_j122(n: u32) -> bool {
    use std::sync::OnceLock;
    static CURRENT: OnceLock<u32> = OnceLock::new();
    *CURRENT.get_or_init(|| std::env::var("BURITI_PLANT_A34_J122").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
pub(crate) fn plant_j122(_: u32) -> bool {
    false
}

/// The call syntax a template asks the model to write, read from the template text. `None` = not one of the syntaxes with a parser.
/// Order matters: the XML markers first (a template that has `<function=` AND `<tool_call>` writes XML calls, even when it also shows JSON
/// somewhere), then the GLM key/value markers, then the Hermes JSON markers.
pub fn detect_format(template: &str) -> Option<ToolFormat> {
    let has = |s: &str| template.contains(s);
    let xml = has("<function=") && has("<parameter=") && has("<tool_call>");
    let glm = has("<tool_call>") && has("</tool_call>") && has("<arg_key>") && has("<arg_value>");
    let hermes_markers = has("<tool_call>") && has("</tool_call>") && has("\"name\"") && has("\"arguments\"");
    let hermes = hermes_markers && !has("<function=") && !has("<arg_key>");
    if plant_j122(8) && hermes_markers {
        return Some(ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None });
    }
    if xml {
        // the kind only matters for the hand-written layouts; the parser reads the calls the same way for every kind
        return Some(ToolFormat::XmlChat { kind: super::xml::Kind::Qwen35, schemas: vec![] });
    }
    if glm {
        return Some(ToolFormat::GlmXml { schemas: vec![] });
    }
    if hermes {
        return Some(ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None });
    }
    None
}

/// What the generic path tells the clients about tools for this template.
pub fn support_for(template: &str) -> ToolSupport {
    if !template.contains("tools") && !plant_j122(3) {
        return ToolSupport::No(format!("The chat template of this model never reads `tools`, so it cannot call functions. {}", super::RECOMMEND));
    }
    match detect_format(template) {
        Some(f) => ToolSupport::Generic(f),
        None => ToolSupport::not_implemented("generic chat template: the way it writes tool calls is not one Buriti can read back (XML calls or JSON calls between <tool_call> tags)"),
    }
}

/// The messages of the request for the generic render. `raw` is the raw request body (the key order of the client is kept), `tools` the offered tools
/// (already validated by `parse_tools`).
pub fn render(raw: &str, tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let members = J::parse_members(raw, &["messages"])?;
    let items = match members.iter().rev().find(|(k, _)| k == "messages") {
        Some((_, J::Arr(a))) => a,
        _ => return Err("`messages` is missing.".into()),
    };
    if items.is_empty() {
        return Err("`messages` is empty.".into());
    }
    let mut out: Vec<ChatMsg> = Vec::with_capacity(items.len() + 1);
    let tools_msg = if tools.is_empty() { None } else { Some(ChatMsg { role: TOOLS_ROLE.to_string(), content: J::Arr(tools.iter().map(|t| t.json.clone()).collect()).render(Style::Compact) }) };
    if let (Some(t), false) = (&tools_msg, plant_j122(6)) {
        out.push(t.clone());
    }
    for (i, m) in items.iter().enumerate() {
        let J::Obj(fields) = m else { return Err(format!("messages[{i}] must be an object.")) };
        let role = m.get("role").and_then(J::as_str).unwrap_or("");
        if !matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(format!("role `{role}` is not supported (use system, user, assistant or tool)."));
        }
        match m.get("content") {
            None | Some(J::Null) | Some(J::Str(_)) => {}
            Some(J::Arr(parts)) => {
                for p in parts {
                    match p.get("type").and_then(J::as_str) {
                        Some("text") | None => {}
                        Some(_) if plant_j122(7) => {}
                        Some(other) => return Err(format!("content of type `{other}` is not supported (text only).")),
                    }
                }
            }
            _ => return Err("Invalid `content`.".into()),
        }
        // a message that is exactly `{role, content: text}` is an ordinary chat message; anything else is carried whole
        let plain = fields.len() == 2 && matches!(m.get("content"), Some(J::Str(_))) && fields.iter().all(|(k, _)| k == "role" || k == "content");
        if plain || plant_j122(4) {
            let content = match m.get("content") {
                Some(J::Str(s)) => s.clone(),
                _ => String::new(),
            };
            out.push(ChatMsg { role: role.to_string(), content });
        } else {
            out.push(ChatMsg { role: MSG_ROLE.to_string(), content: m.render(Style::Compact) });
        }
    }
    if let (Some(t), true) = (tools_msg, plant_j122(6)) {
        out.push(t);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "generic_tests.rs"]
mod tests;
