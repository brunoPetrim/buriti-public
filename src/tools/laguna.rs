//! Laguna (Poolside) tool calls: the key/value XML format of the GLM family, `ToolFormat::GlmXml`.
//!
//! Prompt side (`render`): written exactly as the Jinja template of the model file (`tools/fixtures/templates/laguna.jinja`, checked against
//! llama.cpp b12606 through `tools/fixtures/tool-prompts/laguna.json`) writes it. The tools go into the `<system>` block after the system text
//! (`### Tools`, then one `tool | tojson` line per tool between `<available_tools>` tags), a call of the history is
//! `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` (a string value as it is, every other value with `tojson`, no
//! separators anywhere), and a tool result is a turn of its own, `<tool_response>..</tool_response>`.
//!
//! Output side (`parse`): the generated text is read back as `tool_calls`. Like `xml::parse` it is all-or-nothing and typed by the JSON Schema
//! of the offered tools (`xml::typed`: a string-only parameter keeps the text as written, the others must be JSON of an allowed type): an
//! unknown function, an undeclared or repeated argument, a missing required argument, a value of the wrong type or a call cut by the token
//! limit leaves the raw text as `content` with an error, and nothing is invented. Whitespace BETWEEN the elements of a call is tolerated (the
//! template writes none, a model may); whitespace inside a value is part of the value.

use crate::engine::ChatMsg;

use super::xml::{self, XmlTool};
use super::{msg, Call, Outcome, Style, Tool, J, M};

/// The system text the template uses when the client sends no system message.
const DEFAULT_SYSTEM: &str = "You are a helpful, conversationally-fluent assistant made by Poolside. You are here to be helpful to users through natural language conversations.";
const TOOLS_HEAD: &str = "### Tools\n\nYou may call functions to assist with the user query.\nAll available function signatures are listed below:\n<available_tools>\n";
const TOOLS_END: &str = "</available_tools>";

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VAL_OPEN: &str = "<arg_value>";
const VAL_CLOSE: &str = "</arg_value>";

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>` (40..49) makes the code wrong in one known way.
/// Compiled to `false` outside tests.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ prompt side

/// `v | tojson(ensure_ascii=False) if v is not string else v`.
fn value_text(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        // planted bug 40: the compact separators instead of the `tojson` ones (`, ` and `: `)
        other => other.render(if plant(40) { Style::Compact } else { Style::Spaced }),
    }
}

/// The text of one tool call of the history, as the template writes it.
fn call_text(name: &str, args: &str) -> Result<String, String> {
    let a = args.trim();
    let obj = if a.is_empty() { J::Obj(vec![]) } else { J::parse(a).map_err(|e| format!("`arguments` of the call `{name}` is not valid JSON: {e}"))? };
    let J::Obj(items) = obj else { return Err(format!("`arguments` of the call `{name}` must be a JSON object.")) };
    let mut s = format!("{OPEN}{name}");
    for (k, v) in &items {
        s.push_str(&format!("{KEY_OPEN}{k}{KEY_CLOSE}{VAL_OPEN}{}{VAL_CLOSE}", value_text(v)));
    }
    s.push_str(CLOSE);
    Ok(s)
}

/// Messages -> the chat messages the tokenizer wraps in `<system>..</system>`, `<user>..</user>`, `<assistant>..</assistant>` and
/// `<tool_response>..</tool_response>` (the `Chat::Laguna` arm of `chat_prompt_think`).
pub(super) fn render(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let (sys, rest) = match msgs.first() {
        Some(M::Sys(s)) => (Some(s.as_str()), &msgs[1..]),
        _ => (None, msgs),
    };
    let mut out = Vec::new();
    if tools.is_empty() {
        // no tools: only a system message the client sent (the tokenizer writes the default one when there is none)
        if let Some(s) = sys {
            out.push(msg("system", s.to_string()));
        }
    } else {
        // the system text (the default one when the client sent none; a blank one opts out of it), `rstrip`ped, then a blank line, then the tools
        let text = sys.unwrap_or(DEFAULT_SYSTEM);
        let mut s = String::new();
        if !text.trim().is_empty() {
            s.push_str(text.trim_end());
            s.push_str("\n\n");
        }
        s.push_str(TOOLS_HEAD);
        for t in tools {
            s.push_str(&t.json.render(Style::Spaced));
            s.push('\n');
        }
        s.push_str(TOOLS_END);
        out.push(msg("system", s));
    }
    for m in rest {
        match m {
            // a later system message is written as a block of its own
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) => {
                // the content as it is, then every call with nothing between them
                let mut s = c.clone();
                for call in calls {
                    s.push_str(&call_text(&call.name, &call.args)?);
                }
                out.push(msg("assistant", s));
            }
            // every tool result is a turn of its own (they are NOT merged, unlike the Qwen templates)
            M::Tool(c) => out.push(msg("tool", c.clone())),
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

/// Where the first call starts.
pub(super) fn find_open(text: &str) -> Option<usize> {
    text.find(OPEN)
}

/// How many bytes at the end of `pending` could still turn into the opener (they are held back in a stream).
pub(super) fn partial_open_len(pending: &str) -> usize {
    let mut keep = 0;
    for n in (1..=(OPEN.len() - 1).min(pending.len())).rev() {
        let from = pending.len() - n;
        if pending.is_char_boundary(from) && OPEN.starts_with(&pending[from..]) {
            keep = n;
            break;
        }
    }
    if plant(42) {
        // planted bug 42: one byte of the partial opener leaks into the stream
        keep.saturating_sub(1)
    } else {
        keep
    }
}

/// Splits a value from what follows it: the value ends at the first `</arg_value>` that is followed (after optional whitespace) by the next
/// `<arg_key>` or by `</tool_call>`, so a value that contains the closing tag text on its own does not end early. Returns the value and the
/// text after the closing tag.
fn split_value(v: &str) -> Option<(&str, &str)> {
    let mut from = 0;
    while let Some(i) = v[from..].find(VAL_CLOSE) {
        let at = from + i;
        let after = &v[at + VAL_CLOSE.len()..];
        let t = after.trim_start();
        // planted bug 41: the first closing tag always ends the value
        if plant(41) || t.starts_with(KEY_OPEN) || t.starts_with(CLOSE) {
            return Some((&v[..at], after));
        }
        from = at + 1;
    }
    None
}

/// One call, from the function name on (the opener is already gone). Returns the call and the text after `</tool_call>`.
fn one_call<'a>(body: &'a str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    // the name runs to the first `<arg_key>` or to the closing tag
    let end = [KEY_OPEN, CLOSE].iter().filter_map(|m| body.find(*m)).min().ok_or("the call is cut off before `</tool_call>`")?;
    let name = body[..end].trim();
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let schema = schemas.iter().find(|t| t.name == name);
    let mut rest = &body[end..];
    let mut args: Vec<(String, J)> = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix(CLOSE) {
            rest = r;
            break;
        }
        let Some(r) = rest.strip_prefix(KEY_OPEN) else {
            return Err(if rest.is_empty() { "the call is cut off before `</tool_call>`" } else { "unexpected text inside the call" }.into());
        };
        let ke = r.find(KEY_CLOSE).ok_or("the argument name is not closed")?;
        let key = r[..ke].trim();
        if key.is_empty() || key.contains(|c: char| c == '<' || c.is_whitespace()) {
            return Err("invalid argument name".into());
        }
        let r = r[ke + KEY_CLOSE.len()..].trim_start();
        let Some(v) = r.strip_prefix(VAL_OPEN) else {
            return Err(format!("the argument `{key}` has no `<arg_value>`"));
        };
        let (raw, next) = split_value(v).ok_or_else(|| format!("the argument `{key}` is not closed"))?;
        let Some(p) = schema.and_then(|t| t.params.iter().find(|p| p.name == key)) else {
            return Err(format!("the argument `{key}` is not declared by `{name}`"));
        };
        if args.iter().any(|(k, _)| k == key) {
            return Err(format!("the argument `{key}` is repeated"));
        }
        // planted bug 43: every value stays text, whatever the schema says
        let value = if plant(43) { J::Str(raw.to_string()) } else { xml::typed(raw, p)? };
        args.push((key.to_string(), value));
        rest = next;
    }
    if let Some(t) = schema {
        if let Some(p) = t.params.iter().find(|p| p.required && !args.iter().any(|(k, _)| *k == p.name)) {
            return Err(format!("the required argument `{}` of `{name}` is missing", p.name));
        }
    }
    Ok((Call { id: new_id(), name: name.to_string(), arguments: J::Obj(args).render(Style::Compact) }, rest))
}

fn push_text(content: &mut String, t: &str) {
    let t = t.trim();
    if !t.is_empty() {
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str(t);
    }
}

/// Reads the generated text as GLM-style calls. All or nothing: any call that does not validate returns the raw text with an error.
pub(super) fn parse(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(text) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    loop {
        let body = rest.strip_prefix(OPEN).unwrap_or(rest);
        match one_call(body, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
                match find_open(after) {
                    Some(p) => {
                        push_text(&mut content, &after[..p]);
                        rest = &after[p..];
                    }
                    None => {
                        push_text(&mut content, after);
                        break;
                    }
                }
            }
            Err(e) => return Outcome::invalid(text, e),
        }
    }
    Outcome { content: if content.is_empty() { None } else { Some(content) }, calls, error: None }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
#[path = "laguna_tests.rs"]
mod tests;
