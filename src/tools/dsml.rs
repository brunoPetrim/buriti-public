//! DeepSeek-V4.1 tool calls (the "DSML" format), `ToolFormat::Dsml` (ROADMAP item 51).
//!
//! Prompt side (`render`): the messages become `ChatMsg`s with internal roles (a client cannot send them: `parse_messages` accepts only
//! system / user / assistant); `Tokenizer` (`native/dsv41/prompt.rs`) writes them with the marker tokens as `chat_template.jinja` does.
//! Output side (`parse`): the generated `<｜DSML｜ calls>` block is read back as `tool_calls`, all or nothing and typed by the offered schemas:
//! an unknown function, an undeclared or repeated parameter, a missing required one, a value of the wrong type or a cut call leaves the raw
//! text as `content` with an error. `tool_choice` "required" / a named function is enforced by the grammar of `forced_dsml.rs` (A34).
//!
//! Source: the official `chat_template.jinja` and `encoding/encoding.py` (MIT), read as text.

use serde_json::Value;

use super::xml::{self, XmlTool};
use super::{msg, Call, Outcome, Style, Tool, J};
use crate::engine::ChatMsg;

pub(crate) const DSML: &str = "｜DSML｜";
pub(crate) const SYSTEM: &str = "<｜System｜>";
/// Internal roles.
pub(crate) const TOOLS_ROLE: &str = "dsml:tools";
pub(crate) const CALLS_ROLE: &str = "dsml:calls";
pub(crate) const REASONING_ROLE: &str = "dsml:reasoning";

/// The text of `render_tools` of the template before the schema lines (it starts with the blank line that follows the system text).
pub(crate) const TOOLS_HEAD: &str = "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
/// The text after the schema lines.
pub(crate) const TOOLS_TAIL: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

const OPEN: &str = "<｜DSML｜ calls>";
const CLOSE: &str = "</｜DSML｜ calls>";
const INVOKE: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜ invoke>";
const PARAM: &str = "<｜DSML｜ parameter name=\"";
const PARAM_END: &str = "</｜DSML｜ parameter>";

/// Planted bugs for the tests (`BURITI_PLANT_A27_DSML=<n>`). Compiled to `false` outside tests.
#[cfg(test)]
thread_local!(pub(crate) static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) });
#[cfg(test)]
fn planted(n: u8) -> bool {
    PLANT.with(|p| p.get()) == n || std::env::var("BURITI_PLANT_A27_DSML").is_ok_and(|v| v == n.to_string())
}
#[cfg(not(test))]
fn planted(_: u8) -> bool {
    false
}

/// A call of the history, as `prompt.rs` writes it: `(parameter, is a string, text)`.
pub(crate) struct HistoryCall {
    pub name: String,
    pub args: Vec<(String, bool, String)>,
}

fn encode_history(calls: &[HistoryCall]) -> String {
    Value::Array(calls.iter().map(|c| serde_json::json!([c.name, c.args.iter().map(|(k, s, v)| serde_json::json!([k, s, v])).collect::<Vec<_>>()])).collect()).to_string()
}

/// The reverse of what `render` wrote into a `CALLS_ROLE` message.
pub(crate) fn decode_history(content: &str) -> Vec<HistoryCall> {
    let v: Value = serde_json::from_str(content).unwrap_or(Value::Null);
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    v.as_array()
        .into_iter()
        .flatten()
        .map(|c| HistoryCall { name: s(&c[0]), args: c[1].as_array().into_iter().flatten().map(|a| (s(&a[0]), a[1].as_bool().unwrap_or(false), s(&a[2]))).collect() })
        .collect()
}

/// `arguments` of one call of the history as the template writes them: a string as it is, every other value with `tojson`.
fn history_args(name: &str, args: Option<&Value>) -> Result<Vec<(String, bool, String)>, String> {
    let raw = match args {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    };
    let raw = if raw.trim().is_empty() { "{}" } else { raw.trim() };
    let j = J::parse(raw).map_err(|e| format!("`arguments` of the call `{name}` is not valid JSON: {e}"))?;
    let items = match j {
        J::Obj(items) => items,
        other => vec![("arguments".to_string(), other)],
    };
    Ok(items
        .into_iter()
        .map(|(k, v)| match v {
            J::Str(s) => (k, true, s),
            other => (k, false, other.render(if planted(1) { Style::Compact } else { Style::Spaced })),
        })
        .collect())
}

pub(super) fn render(messages: &Value, tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let arr = messages.as_array().ok_or("`messages` is missing.")?;
    let mut out = Vec::new();
    // one line per tool: the `function` object as `tojson` writes it
    let block = (!tools.is_empty()).then(|| tools.iter().filter_map(|t| t.json.get("function")).map(|f| f.render(Style::Spaced)).collect::<Vec<_>>().join("\n"));
    let mut block = block.map(|b| msg(TOOLS_ROLE, b));
    for (i, m) in arr.iter().enumerate() {
        let content = crate::openai::content_text(m.get("content").unwrap_or(&Value::Null))?;
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let system = matches!(role, "system" | "developer");
        // the tools follow a leading system message, or come first
        if i == 0 && !system {
            out.extend(block.take());
        }
        match role {
            "system" | "developer" => out.push(msg("system", content)),
            "user" => out.push(msg("user", content)),
            "tool" => out.push(msg("tool", content)),
            "assistant" => {
                let reasoning = m.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
                if !reasoning.is_empty() && !planted(2) {
                    out.push(msg(REASONING_ROLE, reasoning.to_string()));
                }
                out.push(msg("assistant", content));
                let mut calls = Vec::new();
                for c in m.get("tool_calls").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
                    let f = c.get("function").ok_or("`tool_calls[].function` is missing.")?;
                    let name = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or("`tool_calls[].function.name` is missing.")?;
                    calls.push(HistoryCall { name: name.to_string(), args: history_args(name, f.get("arguments"))? });
                }
                if !calls.is_empty() {
                    out.push(msg(CALLS_ROLE, encode_history(&calls)));
                }
            }
            other => return Err(format!("role `{other}` is not supported (use system, user, assistant or tool).")),
        }
        if i == 0 && system {
            out.extend(block.take());
        }
    }
    if out.is_empty() {
        return Err("`messages` vazio.".into());
    }
    Ok(out)
}

/// Where the call block starts.
pub(super) fn find_open(text: &str) -> Option<usize> {
    text.find(OPEN)
}

/// How many bytes at the end of `pending` could still turn into the opener (held back in a stream).
pub(super) fn partial_open_len(pending: &str) -> usize {
    for n in (1..=(OPEN.len() - 1).min(pending.len())).rev() {
        let from = pending.len() - n;
        if pending.is_char_boundary(from) && OPEN.starts_with(&pending[from..]) {
            return if planted(3) { n - 1 } else { n };
        }
    }
    0
}

const CUT: &str = "the call block is cut off";

/// `rest` without the white space in front and then without `tag`.
fn eat<'a>(rest: &'a str, tag: &str) -> Option<&'a str> {
    rest.trim_start().strip_prefix(tag)
}

fn value_of(raw: &str, string: bool, tool: &str, p: &xml::XmlParam) -> Result<J, String> {
    if planted(4) {
        return Ok(J::Str(raw.to_string()));
    }
    if string {
        if p.kinds != 0 && p.kinds & xml::STR == 0 {
            return Err(format!("the value of `{}` of `{tool}` is marked as a string, which the schema does not allow", p.name));
        }
        return Ok(J::Str(raw.to_string()));
    }
    let j = J::parse(raw.trim()).map_err(|e| format!("the value of `{}` of `{tool}` is not valid JSON: {e}", p.name))?;
    if p.kinds != 0 && !xml::kind_ok(&j, p.kinds) {
        return Err(format!("the value of `{}` of `{tool}` has a type the schema does not allow", p.name));
    }
    Ok(j)
}

/// One `invoke`, from after its opener. Returns the call and what follows its closing tag.
fn one_call<'a>(body: &'a str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    let q = body.find("\">").ok_or(CUT)?;
    let name = &body[..q];
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let schema = schemas.iter().find(|t| t.name == name);
    let mut rest = &body[q + 2..];
    let mut args: Vec<(String, J)> = Vec::new();
    loop {
        if let Some(r) = eat(rest, INVOKE_END) {
            rest = r;
            break;
        }
        let r = eat(rest, PARAM).ok_or(CUT)?;
        let q = r.find('"').ok_or(CUT)?;
        let key = &r[..q];
        let r = &r[q + 1..];
        let (string, r) = if let Some(r) = r.strip_prefix(" string=\"true\">") {
            (true, r)
        } else if let Some(r) = r.strip_prefix(" string=\"false\">") {
            (false, r)
        } else {
            return Err(format!("the parameter `{key}` has no `string=\"true|false\"`"));
        };
        let end = r.find(PARAM_END).ok_or_else(|| format!("the parameter `{key}` is not closed"))?;
        let p = schema.and_then(|t| t.params.iter().find(|p| p.name == key)).ok_or_else(|| format!("the parameter `{key}` is not declared by `{name}`"))?;
        if args.iter().any(|(k, _)| k == key) {
            return Err(format!("the parameter `{key}` is repeated"));
        }
        args.push((key.to_string(), value_of(&r[..end], string, name, p)?));
        rest = &r[end + PARAM_END.len()..];
    }
    if let Some(t) = schema {
        if let Some(p) = t.params.iter().find(|p| p.required && !args.iter().any(|(k, _)| *k == p.name)) {
            if !planted(5) {
                return Err(format!("the required parameter `{}` of `{name}` is missing", p.name));
            }
        }
    }
    Ok((Call { id: new_id(), name: name.to_string(), arguments: J::Obj(args).render(Style::Compact) }, rest))
}

pub(super) fn parse(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(at) = find_open(text) else { return Outcome::plain(text) };
    let mut rest = &text[at + OPEN.len()..];
    let mut calls = Vec::new();
    loop {
        if let Some(r) = eat(rest, CLOSE) {
            if !r.trim().is_empty() && !planted(6) {
                return Outcome::invalid(text, "unexpected text after the call block".into());
            }
            break;
        }
        let Some(r) = eat(rest, INVOKE) else { return Outcome::invalid(text, CUT.into()) };
        match one_call(r, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
                rest = after;
            }
            Err(e) => return Outcome::invalid(text, e),
        }
    }
    if calls.is_empty() {
        return Outcome::invalid(text, "the call block has no call".into());
    }
    let before = text[..at].trim_end();
    Outcome { content: (!before.is_empty()).then(|| before.to_string()), calls, error: None }
}

#[cfg(test)]
#[path = "dsml_tests.rs"]
mod tests;
