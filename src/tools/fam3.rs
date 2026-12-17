//! Tool calls of three more chat templates (0.8.5): SmolLM3 (XML-tools mode), Phi-4-mini and Granite 3.x. All three write the call as a JSON
//! object `{"name": ..., "arguments": {...}}`; only the wrapper differs:
//!
//! | `Kind`     | model writes                                              | tools are written                                              |
//! |------------|-----------------------------------------------------------|----------------------------------------------------------------|
//! | `SmolXml`  | `<tool_call>\n{json}\n</tool_call>` (one per call)        | `### Tools` block of the system turn, one `tool \| string` per line |
//! | `Phi4Mini` | `functools[{json}, {json}]`                               | `<|tool|>[json list]<|/tool|>` inside the system turn           |
//! | `Granite3` | `<|tool_call|>[{json}, {json}]`                           | a turn of its own, role `tools`, `tools \| tojson(indent=4)`   |
//!
//! Prompt side: `render` turns the OpenAI messages into the `ChatMsg` list the tokenizer wraps in the turn tags of the family. Where the layout
//! cannot come out of plain messages the tokenizer has a small special case (SmolLM3: the message with the role `TOOLS_SYSTEM_ROLE` is the tools text that
//! closes the system block; Phi-4-mini: the same role carries `system text + PHI_SEP + tool list`, written between the special tokens `<|tool|>` and `<|/tool|>`).
//! Like the real templates, an assistant message with calls is written with its TEXT only (the three templates do not write `tool_calls`), and a tool
//! result is a turn of its own (`user` for SmolLM3, `<|tool|>` for Phi-4-mini, `tool` for Granite).
//!
//! Output side: `parse` reads the generated text back as calls, all or nothing, each call validated against the schema of the offered tool (name,
//! declared parameters only, required parameters present, JSON types). A call that does not validate leaves the raw text as `content` with an error.
//! Nothing is invented.
//!
//! What llama.cpp b12606 does with these templates: it renders NONE of the three tool blocks from the OpenAI `tools` field (the templates read other
//! variables: `xml_tools`/`python_tools`, a `tools` key of the system message, or `tools` with its own layout for Granite, which it does render); see
//! `tools/fixtures/tool-prompts/{smollm3,phi4mini,granite3}.json` and the decision text.

use crate::engine::ChatMsg;
use crate::jsonschema::CallShape;

use super::{msg, xml, Call, Mode, Outcome, Style, Tool, ToolStream, J, M, P, TOOLS_SYSTEM_ROLE};

/// Planted bugs (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>`, numbers 60..69 of this file. Compiled to `false` outside tests.
/// 60 SmolLM3 tools text loses its closing blank line; 61 the Python-style string quoting of `tool | string` becomes JSON quoting; 62 the Phi-4-mini tool list is
/// written compact; 63 Granite writes its default system text without the tools sentence; 64 the parsers skip the schema check; 65 the parsers accept a function
/// that was not offered; 66 the stream holds back nothing of a partial opener; 67 the Granite tool list is written with `Spaced` instead of `Indent(4)`.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

/// The chat templates handled here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// SmolLM3, the `xml_tools` mode of its template (`<tool_call>` JSON calls in ChatML). The `python_tools` mode (code between `<code>` tags) is NOT implemented.
    SmolXml,
    /// Phi-4-mini: `functools[...]`.
    Phi4Mini,
    /// Granite 3.x (the `granitemoe` architecture): `<|tool_call|>[...]`.
    Granite3,
}

impl Kind {
    /// The name in `GET /v1/models` (`buriti_tools.format`).
    pub fn name(self) -> &'static str {
        match self {
            Kind::SmolXml => "smollm3_xml",
            Kind::Phi4Mini => "phi4mini_functools",
            Kind::Granite3 => "granite3_json",
        }
    }

    /// The text that opens a call in the generated text.
    pub fn opener(self) -> &'static str {
        match self {
            Kind::SmolXml => "<tool_call>",
            Kind::Phi4Mini => "functools[",
            Kind::Granite3 => "<|tool_call|>",
        }
    }
}

const CLOSE: &str = "</tool_call>";

impl Kind {
    /// Every text that opens a call in what the REAL models write (2026-12-17, real runs of `tool_call_real`): Phi-4-mini wrote `<|tool_call|>[...]<|/tool_call|>`
    /// (not the `functools[...]` of its model card) and Granite 3.1 wrote `<tool_call>[...]` (the text of its marker token) instead of `<|tool_call|>[...]`.
    pub fn openers(self) -> &'static [&'static str] {
        match self {
            Kind::SmolXml => &["<tool_call>"],
            Kind::Phi4Mini => &["functools[", "<|tool_call|>"],
            Kind::Granite3 => &["<|tool_call|>", "<tool_call>"],
        }
    }
}

/// The generated text with the marker variants of `Kind::openers` written as the canonical opener of the family (the parser below only knows that one).
fn canon(kind: Kind, text: &str) -> std::borrow::Cow<'_, str> {
    match kind {
        Kind::Phi4Mini if text.contains("<|tool_call|>") => std::borrow::Cow::Owned(text.replace("<|tool_call|>", "functools").replace("<|/tool_call|>", "")),
        Kind::Granite3 if !text.contains("<|tool_call|>") && text.contains("<tool_call>") => std::borrow::Cow::Owned(text.replace("<tool_call>", "<|tool_call|>")),
        _ => std::borrow::Cow::Borrowed(text),
    }
}

/// Separator between the system text and the tool list inside the content of the `TOOLS_SYSTEM_ROLE` message of Phi-4-mini (a control character that no
/// client text is expected to carry; the tokenizer splits on its first occurrence).
pub const PHI_SEP: &str = "\u{1}";
/// The system text the Phi-4-mini tool prompt uses when the client sent none (the one of the Microsoft model card example).
pub const PHI_DEFAULT_SYSTEM: &str = "You are a helpful assistant with some tools.";

const GRANITE_BASE: &str = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM.";
const GRANITE_TOOLS_SENTENCE: &str = " You are a helpful AI assistant with access to the following tools. When a tool is required to answer the user's query, respond with <|tool_call|> followed by a JSON list of tools used. If a tool does not exist in the provided list of tools, notify the user that you do not have the ability to fulfill the request.";
const GRANITE_PLAIN_SENTENCE: &str = " You are a helpful AI assistant.";

// ------------------------------------------------------------------ prompt side

/// The `function` object of an offered tool (what the three templates are given as the tool).
fn function_of(tool: &J) -> J {
    tool.get("function").cloned().unwrap_or_else(|| tool.clone())
}

/// A string as the `string` filter of the Jinja engine of llama.cpp (minja) writes it inside a container: when the JSON form has no escape the text
/// is quoted with single quotes (a single quote inside is escaped), otherwise the JSON form (double quotes) is kept.
fn py_str(s: &str) -> String {
    let j = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
    if j.contains('\\') || plant(61) {
        return j;
    }
    format!("'{}'", j[1..j.len() - 1].replace('\'', "\\'"))
}

/// `tool | string` of a container: Python style (`None`, `True`, `False`, single quotes, `, ` and `: `).
fn py_repr(v: &J) -> String {
    match v {
        J::Null => "None".to_string(),
        J::Bool(true) => "True".to_string(),
        J::Bool(false) => "False".to_string(),
        J::Num(n) => n.clone(),
        J::Str(s) => py_str(s),
        J::Arr(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        J::Obj(m) => format!("{{{}}}", m.iter().map(|(k, x)| format!("{}: {}", py_str(k), py_repr(x))).collect::<Vec<_>>().join(", ")),
    }
}

/// The tools text of the SmolLM3 system block (everything the template writes from `### Tools` up to, not including, the end tag).
pub(super) fn smol_tools_text(tools: &[Tool]) -> String {
    let mut s = String::from("### Tools\n\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n\n<tools>\n");
    for t in tools {
        s.push_str(&py_repr(&function_of(&t.json)));
        s.push('\n');
    }
    s.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
    if !plant(60) {
        s.push_str("\n\n");
    }
    s
}

/// The Phi-4-mini tool list: a JSON list of the `function` objects as the client sent them.
fn phi_tools_json(tools: &[Tool]) -> String {
    let list = J::Arr(tools.iter().map(|t| function_of(&t.json)).collect());
    list.render(if plant(62) { Style::Compact } else { Style::Spaced })
}

/// The Granite 3.x tool list: `tools | tojson(indent=4)`, the whole OpenAI tool objects.
fn granite_tools_json(tools: &[Tool]) -> String {
    J::Arr(tools.iter().map(|t| t.json.clone()).collect()).render(if plant(67) { Style::Spaced } else { Style::Indent(4) })
}

/// Messages -> the chat messages the tokenizer wraps in the turn tags of `kind`.
pub(super) fn render(kind: Kind, msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    // the system text of the template is the FIRST message when it is a system one
    let sys: Option<&str> = match msgs.first() {
        Some(M::Sys(s)) => Some(s.as_str()),
        _ => None,
    };
    let rest = if sys.is_some() { &msgs[1..] } else { msgs };
    if tools.is_empty() {
        if let Some(s) = sys {
            out.push(msg("system", s.to_string()));
        }
    } else {
        match kind {
            Kind::SmolXml => {
                if let Some(s) = sys {
                    out.push(msg("system", s.to_string()));
                }
                out.push(msg(TOOLS_SYSTEM_ROLE, smol_tools_text(tools)));
            }
            Kind::Phi4Mini => {
                // the template writes the tool list inside a system message that has a `tools` key: the client has none, so the system turn is made here
                out.push(msg(TOOLS_SYSTEM_ROLE, format!("{}{}{}", sys.unwrap_or(PHI_DEFAULT_SYSTEM), PHI_SEP, phi_tools_json(tools))));
            }
            Kind::Granite3 => {
                let text = match sys {
                    Some(s) => s.to_string(),
                    None if plant(63) => format!("{GRANITE_BASE}{GRANITE_PLAIN_SENTENCE}"),
                    None => format!("{GRANITE_BASE}{GRANITE_TOOLS_SENTENCE}"),
                };
                out.push(msg("system", text));
                out.push(msg("tools", granite_tools_json(tools)));
            }
        }
    }
    for m in rest {
        match m {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            // the three templates write the text of the message and nothing of its `tool_calls`
            M::Asst(c, _) => out.push(msg("assistant", c.clone())),
            M::Tool(c) => out.push(msg("tool", c.clone())),
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ forced choice

/// The shape of a forced call for the byte grammar (`forced.rs`). Granite 3.x is refused: its opener `<|tool_call|>` is a single special token that the grammar
/// (which only spells text) cannot produce as that token, and a model forced to spell it is outside what it was trained on.
pub fn call_shape(kind: Kind, many: bool, cap: usize) -> Result<CallShape, String> {
    match kind {
        Kind::SmolXml => Ok(CallShape { before: "<tool_call>\n{\"name\": ", middle: ", \"arguments\": ", after: "}\n</tool_call>", separator: "\n", max_calls: if many { cap } else { 1 } }),
        // one list with one call: the list brackets surround the whole answer, so more than one call cannot be written with a per-call shape
        Kind::Phi4Mini => Ok(CallShape { before: "functools[{\"name\": ", middle: ", \"arguments\": ", after: "}]", separator: "", max_calls: 1 }),
        Kind::Granite3 => Err("`tool_choice` \"required\" or a named function cannot be enforced for the Granite 3 call format yet (its `<|tool_call|>` opener is one special token); use \"auto\".".into()),
    }
}

// ------------------------------------------------------------------ output side

const STR: u8 = 1;
const NUM: u8 = 2;
const INT: u8 = 4;
const BOOL: u8 = 8;
const NULL: u8 = 16;
const OBJ: u8 = 32;
const ARR: u8 = 64;

/// Same bit values as `xml.rs` (`XmlParam::kinds`); a test pins them.
fn kind_ok(j: &J, mask: u8) -> bool {
    match j {
        J::Str(_) => mask & STR != 0,
        J::Obj(_) => mask & OBJ != 0,
        J::Arr(_) => mask & ARR != 0,
        J::Bool(_) => mask & BOOL != 0,
        J::Null => mask & NULL != 0,
        J::Num(n) => mask & NUM != 0 || (mask & INT != 0 && !n.contains(['.', 'e', 'E'])),
    }
}

/// The arguments against the schema of the tool: declared parameters only, none repeated, required ones present, JSON types as declared (a parameter
/// without a usable `type` takes anything).
fn check_args(name: &str, args: &[(String, J)], schema: Option<&xml::XmlTool>) -> Result<(), String> {
    if plant(64) {
        return Ok(());
    }
    let Some(t) = schema else { return Ok(()) };
    for (i, (k, v)) in args.iter().enumerate() {
        if args[..i].iter().any(|(k2, _)| k2 == k) {
            return Err(format!("the parameter `{k}` is repeated"));
        }
        let Some(p) = t.params.iter().find(|p| &p.name == k) else {
            return Err(format!("the parameter `{k}` is not declared by `{name}`"));
        };
        if p.kinds != 0 && !kind_ok(v, p.kinds) {
            return Err(format!("the value of `{k}` is not of the declared type"));
        }
    }
    if let Some(p) = t.params.iter().find(|p| p.required && !args.iter().any(|(k, _)| *k == p.name)) {
        return Err(format!("the required parameter `{}` of `{name}` is missing", p.name));
    }
    Ok(())
}

/// One call as parsed JSON: `{"name": ..., "arguments": {...}}`.
fn call_from_j(j: &J, offered: &[String], schemas: &[xml::XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<Call, String> {
    if !matches!(j, J::Obj(_)) {
        return Err("the call is not a JSON object".into());
    }
    let name = j.get("name").and_then(J::as_str).ok_or("the call has no `name`")?;
    if !plant(65) && !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let args: Vec<(String, J)> = match j.get("arguments") {
        None | Some(J::Null) => vec![],
        Some(J::Obj(m)) => m.clone(),
        Some(J::Str(s)) => match J::parse(s) {
            Ok(J::Obj(m)) => m,
            _ => return Err(format!("`arguments` of `{name}` is not a valid JSON object")),
        },
        Some(_) => return Err(format!("`arguments` of `{name}` must be a JSON object")),
    };
    check_args(name, &args, schemas.iter().find(|t| t.name == name))?;
    Ok(Call { id: new_id(), name: name.to_string(), arguments: J::Obj(args).render(Style::Compact) })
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

/// Reads the generated text as calls of the family. All or nothing: any call that does not validate returns the raw text with an error.
pub(super) fn parse(kind: Kind, text: &str, offered: &[String], schemas: &[xml::XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let canonical = canon(kind, text);
    let text: &str = &canonical;
    let open = kind.opener();
    let Some(first) = text.find(open) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut at = first;
    loop {
        let after_open = at + open.len();
        // where the JSON of this group starts: SmolLM3 and Granite: after the opener (and spaces); Phi-4-mini: the `[` is the last character of the opener
        let json_from = match kind {
            Kind::Phi4Mini => after_open - 1,
            _ => after_open + (text.len() - after_open - text[after_open..].trim_start().len()),
        };
        let src = &text[json_from..];
        let mut p = P { b: src.as_bytes(), s: src, i: 0 };
        let (items, end): (Vec<J>, usize) = match kind {
            Kind::SmolXml => {
                // one JSON object, then `</tool_call>` (missing when the model stopped right after the JSON)
                let value = match p.value(true, 0) {
                    Ok(v) => v,
                    Err(e) => return Outcome::invalid(text, format!("the call is not valid JSON ({e})")),
                };
                let mut end = json_from + p.i;
                let tail = text[end..].trim_start();
                if let Some(t) = tail.strip_prefix(CLOSE) {
                    end = text.len() - t.len();
                } else if !(tail.is_empty() || tail.starts_with(open)) {
                    return Outcome::invalid(text, "unexpected text after the JSON of the call".into());
                }
                (vec![value], end)
            }
            _ => {
                p.ws();
                if p.peek() != Some(b'[') {
                    return Outcome::invalid(text, "no JSON list of calls follows the marker".into());
                }
                let value = match p.value(true, 0) {
                    Ok(v) => v,
                    Err(e) => return Outcome::invalid(text, format!("the list of calls is not valid JSON ({e})")),
                };
                match value {
                    J::Arr(a) if !a.is_empty() => (a, json_from + p.i),
                    _ => return Outcome::invalid(text, "the list of calls is empty".into()),
                }
            }
        };
        for it in &items {
            match call_from_j(it, offered, schemas, new_id) {
                Ok(c) => calls.push(c),
                Err(e) => return Outcome::invalid(text, e),
            }
        }
        let tail = &text[end..];
        match tail.find(open) {
            Some(q) => {
                push_text(&mut content, &tail[..q]);
                at = end + q;
            }
            None => {
                push_text(&mut content, tail);
                break;
            }
        }
    }
    Outcome { content: if content.is_empty() { None } else { Some(content) }, calls, error: None }
}

// ------------------------------------------------------------------ stream

impl ToolStream {
    /// Like `feed_hermes`, for an opener given by the family: text before the opener goes out (without its trailing spaces), the end that could still
    /// become the opener is held back, and from the opener on everything is buffered until the model ends.
    pub(super) fn feed_opener(&mut self, openers: &[&str]) -> String {
        if self.mode == Mode::Buffer {
            return String::new();
        }
        let pending = &self.all[self.sent..];
        if let Some(p) = openers.iter().filter_map(|o| pending.find(*o)).min() {
            let emit = pending[..p].trim_end().to_string();
            self.sent += emit.len();
            self.mode = Mode::Buffer;
            return emit;
        }
        let mut keep = 0;
        for open in openers {
            for n in (1..=(open.len() - 1).min(pending.len())).rev() {
                let from = pending.len() - n;
                if pending.is_char_boundary(from) && open.starts_with(&pending[from..]) {
                    keep = keep.max(n);
                    break;
                }
            }
        }
        if plant(66) {
            keep = 0;
        }
        let emit = pending[..pending.len() - keep].trim_end().to_string();
        self.sent += emit.len();
        emit
    }
}

#[cfg(test)]
#[path = "fam3_tests.rs"]
mod tests;
