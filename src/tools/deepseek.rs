//! Tool calls of two chat templates that write them with SPECIAL TOKENS of the model (0.8.5): DeepSeek-R1-0528-Qwen3-8B (`ToolFormat::DeepSeek`) and
//! GigaChat 3.1 (`ToolFormat::GigaChat`). Both templates were read from the real GGUF files (`tools/fixtures/templates/`), the prompts compared with what
//! llama.cpp b12606 renders (`tools/fixtures/tool-prompts/`).
//!
//! DeepSeek-R1-0528 (`deepseek-r1-0528.jinja`): the tools go at the END of the system text (all system messages joined by a blank line, then the fixed
//! header and one fenced json block per tool); an answer with calls is `text<calls_begin><call_begin>function<sep>NAME\n```json\nARGS\n```<call_end>` (the
//! next calls after a newline) `<calls_end><eos>`; the results are `<outputs_begin><output_begin>TEXT<output_end>` (the next ones after a newline) and
//! `<outputs_end>`. The older R1 distills (January 2025 templates) ignore `tools` completely and stay refused (`r1_without_tools`).
//!
//! GigaChat 3.1 (`gigachat.jinja`): a `function descriptions` message with TypeScript declarations after the system message, a call written
//! `<|function_call|>{"name": "NAME", "arguments": {..}}` at the end of the assistant message (the template writes ONLY the first call of a message), a result
//! is a `function result` message.
//!
//! Prompt side: the renderers here return `ChatMsg`s with INTERNAL roles (`TOOLS_SYSTEM_ROLE`, `CALLS_ROLE`, `GIGA_TOOLS_ROLE`, `tool`) that the tokenizer
//! (`native/ds_tools.rs`) turns into ids: the special tokens are written there as ids and the text of the client never becomes one. Output side: the parsers
//! read the generated TEXT. FINDING (read from `native::run` and `Tokenizer::token_bytes`): for a byte-level BPE vocabulary `token_bytes` does not look at the
//! token type, so the special tokens of these two formats are decoded to their literal text and reach `ToolStream` / `parse_output` as such (only the EOS stops
//! the loop and is not part of the text). The parsers are all-or-nothing and validate the arguments against the offered schemas; nothing is invented.

use serde_json::json;

use crate::engine::ChatMsg;

use super::xml::XmlTool;
use super::{args_spaced, msg, Call, Outcome, Style, Tool, J, M, TOOLS_SYSTEM_ROLE};

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>` (70..79) makes the code wrong in one known way. Compiled to `false`
/// outside tests. 70: required parameter not checked; 71: undeclared parameter accepted; 72: no newline between two tool outputs; 73: the tools written with
/// compact JSON; 74: no `outputs_end` before the answer that follows tool results; 75: the streaming hold-back one byte short; 76: GigaChat writes every
/// call of a message; 77: GigaChat accepts a function that was not offered; 78: GigaChat marks a required property as optional; 79: value types not checked.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ the special tokens (full-width bars U+FF5C and the block U+2581, as in the template text)

pub(crate) const CALLS_BEGIN: &str = "<\u{FF5C}tool\u{2581}calls\u{2581}begin\u{FF5C}>";
pub(crate) const CALLS_END: &str = "<\u{FF5C}tool\u{2581}calls\u{2581}end\u{FF5C}>";
pub(crate) const CALL_BEGIN: &str = "<\u{FF5C}tool\u{2581}call\u{2581}begin\u{FF5C}>";
pub(crate) const CALL_END: &str = "<\u{FF5C}tool\u{2581}call\u{2581}end\u{FF5C}>";
pub(crate) const SEP: &str = "<\u{FF5C}tool\u{2581}sep\u{FF5C}>";
pub(crate) const OUTPUTS_BEGIN: &str = "<\u{FF5C}tool\u{2581}outputs\u{2581}begin\u{FF5C}>";
pub(crate) const OUTPUTS_END: &str = "<\u{FF5C}tool\u{2581}outputs\u{2581}end\u{FF5C}>";
pub(crate) const OUTPUT_BEGIN: &str = "<\u{FF5C}tool\u{2581}output\u{2581}begin\u{FF5C}>";
pub(crate) const OUTPUT_END: &str = "<\u{FF5C}tool\u{2581}output\u{2581}end\u{FF5C}>";

/// Every special token the DeepSeek tool layout writes (the tokenizer needs all of them in its vocabulary).
pub(crate) const R1_MARKERS: [&str; 9] = [CALLS_BEGIN, CALLS_END, CALL_BEGIN, CALL_END, SEP, OUTPUTS_BEGIN, OUTPUTS_END, OUTPUT_BEGIN, OUTPUT_END];

/// GigaChat: the token that opens a call, and the start of the token that closes a message (the token also holds the two newlines after it).
pub(crate) const FUNCTION_CALL: &str = "<|function_call|>";
pub(crate) const GIGA_MESSAGE_SEP: &str = "<|message_sep|>";

/// Internal role of an assistant message that carries calls (never sent by a client: `normalize` only passes the OpenAI roles). Its content is the JSON
/// written by `calls_msg`.
pub(crate) const CALLS_ROLE: &str = "assistant+calls";
/// Internal role of the GigaChat tools message; the tokenizer writes the role text as it is, so it is also the role the template writes.
pub(crate) const GIGA_TOOLS_ROLE: &str = "function descriptions";

/// The fixed header the DeepSeek template writes before the tool blocks (the special tokens are text here; the tokenizer turns them into ids).
pub(crate) fn r1_tools_header() -> String {
    format!(
        "You are a helpful assistant with tool calling capabilities. When a tool call is needed, you MUST use the following format to issue the call:\n{CALLS_BEGIN}{CALL_BEGIN}function{SEP}FUNCTION_NAME\n```json\n{{\"param1\": \"value1\", \"param2\": \"value2\"}}\n```{CALL_END}{CALLS_END}\n\nMake sure the JSON is valid.## Tools\n\n### Function\n\nYou have the following functions available:\n\n"
    )
}

/// Why the January 2025 R1 distills (Qwen-7B, Llama-8B) cannot do function calling: their template ignores `tools` (checked from the llama.cpp renderings:
/// the prompt with tools equals the prompt without).
pub(crate) fn r1_without_tools() -> crate::tools::ToolSupport {
    crate::tools::ToolSupport::No("The chat template of this DeepSeek-R1 distill has no tool support: it ignores the `tools` of a request, so the model is never told which functions exist. Use DeepSeek-R1-0528-Qwen3-8B, Qwen2.5/Qwen3 or Llama 3.1/3.2 for function calling.".to_string())
}

// ------------------------------------------------------------------ internal message of an assistant turn with calls

/// The assistant message with calls as the tokenizer reads it: `{"text": .., "calls": [{"name": .., "args": <JSON text of the arguments>}]}`.
pub(crate) fn calls_msg(text: &str, calls: &[(String, String)]) -> ChatMsg {
    let items: Vec<serde_json::Value> = calls.iter().map(|(n, a)| json!({ "name": n, "args": a })).collect();
    msg(CALLS_ROLE, json!({ "text": text, "calls": items }).to_string())
}

/// Reads what `calls_msg` wrote: the text and the (name, arguments) pairs.
pub(crate) fn read_calls_msg(content: &str) -> Option<(String, Vec<(String, String)>)> {
    let v: serde_json::Value = serde_json::from_str(content).ok()?;
    let text = v.get("text")?.as_str()?.to_string();
    let calls = v.get("calls")?.as_array()?.iter().map(|c| Some((c.get("name")?.as_str()?.to_string(), c.get("args")?.as_str()?.to_string()))).collect::<Option<Vec<_>>>()?;
    Some((text, calls))
}

// ------------------------------------------------------------------ DeepSeek-R1-0528: prompt side

/// The tool blocks after the fixed header: `'\n```json\n' + (tool | tojson) + '\n```\n'` for every tool (`tojson` = the tool as the client sent it, with `, ` and `: `).
fn r1_tools_text(tools: &[Tool]) -> String {
    let style = if plant(73) { Style::Compact } else { Style::Spaced };
    let mut s = String::new();
    for t in tools {
        s.push_str("\n```json\n");
        s.push_str(&t.json.render(style));
        s.push_str("\n```\n");
    }
    s
}

/// Messages -> the chat messages the tokenizer lays out as the R1-0528 template does. The system messages stay as they are (the template joins all of them);
/// the tools text is ONE message with the role `TOOLS_SYSTEM_ROLE`, put after the leading system messages (the tokenizer writes it after the joined system
/// text); an assistant turn with calls is a `CALLS_ROLE` message; a result is a `tool` message.
pub(super) fn render_r1(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    let mut tools_put = tools.is_empty();
    for m in msgs {
        if !tools_put && !matches!(m, M::Sys(_)) {
            out.push(msg(TOOLS_SYSTEM_ROLE, r1_tools_text(tools)));
            tools_put = true;
        }
        match m {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                let mut v = Vec::new();
                for call in calls {
                    v.push((call.name.clone(), args_spaced(&call.args, &call.name)?));
                }
                out.push(calls_msg(c, &v));
            }
            M::Tool(c) => out.push(msg("tool", c.clone())),
        }
    }
    if !tools_put {
        out.push(msg(TOOLS_SYSTEM_ROLE, r1_tools_text(tools)));
    }
    Ok(out)
}

// ------------------------------------------------------------------ GigaChat: prompt side

/// Messages -> the chat messages the GigaChat arm of the tokenizer writes as `role + ROLE_SEP + content + MESSAGE_SEP`: the first message when it is a system
/// one, then the `function descriptions` message, then the rest (a result is a `tool` message, which the tokenizer writes as `function result`).
pub(super) fn render_giga(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    let mut rest = msgs;
    if let Some(M::Sys(s)) = msgs.first() {
        out.push(msg("system", s.clone()));
        rest = &msgs[1..];
    }
    if !tools.is_empty() {
        out.push(msg(GIGA_TOOLS_ROLE, giga_namespace(tools)));
    }
    for m in rest {
        match m {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                let mut v = Vec::new();
                for call in calls {
                    v.push((call.name.clone(), args_spaced(&call.args, &call.name)?));
                }
                out.push(calls_msg(c, &v));
            }
            M::Tool(c) => out.push(msg("tool", c.clone())),
        }
    }
    Ok(out)
}

const ADDITIONAL_KEYS: [&str; 6] = ["format", "maxItems", "maximum", "minItems", "minimum", "pattern"];

/// `x ~ ''` of the template for a value that is not a string.
fn jstr(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        J::Num(n) => n.clone(),
        J::Bool(true) => "true".to_string(),
        J::Bool(false) => "false".to_string(),
        J::Null => "None".to_string(),
        other => other.render(Style::Spaced),
    }
}

/// The macro `json_schema_to_typescript` of the GigaChat template.
fn ts_type(schema: &J, indent: &str) -> String {
    match schema.get("type").and_then(J::as_str) {
        Some("object") => ts_object(schema, indent),
        Some("string") => {
            if let Some(J::Arr(e)) = schema.get("enum") {
                if !e.is_empty() {
                    return e.iter().map(|x| format!("\"{}\"", jstr(x))).collect::<Vec<_>>().join(" | ");
                }
            }
            if matches!(schema.get("format").and_then(J::as_str), Some("date-time") | Some("date")) {
                "Date".to_string()
            } else {
                "string".to_string()
            }
        }
        Some("number") | Some("integer") => {
            if let Some(J::Arr(e)) = schema.get("enum") {
                if !e.is_empty() {
                    return e.iter().map(jstr).collect::<Vec<_>>().join(" | ");
                }
            }
            "number".to_string()
        }
        Some("boolean") => "boolean".to_string(),
        Some("array") => match schema.get("items") {
            Some(items) => format!("{}[]", ts_type(items, indent)),
            None => "Array<any>".to_string(),
        },
        // also a `type` that is a list (`["string", "null"]`): the Jinja falls through to `any` (llama.cpp's own engine refuses to render such a tool, see the fixture)
        _ => "any".to_string(),
    }
}

fn ts_object(schema: &J, indent: &str) -> String {
    let mut out = String::from("{\n");
    let required: Vec<&str> = match schema.get("required") {
        Some(J::Arr(a)) => a.iter().filter_map(J::as_str).collect(),
        _ => vec![],
    };
    if let Some(J::Obj(props)) = schema.get("properties") {
        for (key, val) in props {
            if let Some(J::Str(d)) = val.get("description") {
                for line in d.split('\n') {
                    if !line.trim().is_empty() {
                        out.push_str(&format!("{indent}// {line}\n"));
                    }
                }
            }
            if let J::Obj(items) = val {
                for (k, v) in items {
                    if ADDITIONAL_KEYS.contains(&k.as_str()) {
                        match v {
                            J::Str(s) => out.push_str(&format!("{indent}// {k}: \"{s}\"\n")),
                            other => out.push_str(&format!("{indent}// {k}: {}\n", jstr(other))),
                        }
                    }
                }
            }
            let type_str = ts_type(val, &format!("{indent}  "));
            let optional = !required.contains(&key.as_str()) || plant(78);
            out.push_str(&format!("{indent}{key}{}: {type_str},", if optional { "?" } else { "" }));
            if let Some(d) = val.get("default").or_else(|| val.get("defalut_value")) {
                match d {
                    J::Str(s) => out.push_str(&format!(" // default: \"{s}\"")),
                    other => out.push_str(&format!(" // default: {}", jstr(other))),
                }
            }
            out.push('\n');
        }
    }
    // `additionalProperties: true` is an index signature of `any`, a schema is an index signature of that type
    let additional: Option<J> = match schema.get("additionalProperties") {
        Some(J::Bool(true)) => Some(J::Obj(vec![("type".to_string(), J::Str("any".to_string()))])),
        Some(o @ J::Obj(_)) => Some(o.clone()),
        _ => None,
    };
    if let Some(a) = additional {
        out.push_str(&format!("{indent}[key: string]: {}\n", ts_type(&a, &format!("{indent}  "))));
    }
    // `indent[: (indent|length - "  "|length)]`: the closing brace is two spaces to the left
    out.push_str(&indent[..indent.len().saturating_sub(2)]);
    out.push('}');
    out
}

/// A parameters (or return) schema that has a non-empty `properties` (`params and params.get("properties")`).
fn with_properties(p: Option<&J>) -> Option<&J> {
    p.filter(|p| matches!(p.get("properties"), Some(J::Obj(o)) if !o.is_empty()))
}

/// `render_tool_namespace('functions', tools) + "\n\n"`.
fn giga_namespace(tools: &[Tool]) -> String {
    let mut sections = vec!["namespace functions {".to_string()];
    for t in tools {
        let f = t.json.get("function").unwrap_or(&t.json);
        let name = f.get("name").and_then(J::as_str).unwrap_or("");
        let mut lines: Vec<String> = Vec::new();
        if let Some(J::Str(d)) = f.get("description") {
            for line in d.split('\n') {
                if !line.trim().is_empty() {
                    lines.push(format!("// {line}"));
                }
            }
        }
        let mut body = match with_properties(f.get("parameters")) {
            Some(p) => format!("type {name} = (_: {}) => ", ts_type(p, "  ")),
            None => format!("type {name} = () => "),
        };
        match with_properties(f.get("return_parameters")) {
            Some(r) => body.push_str(&ts_type(r, "  ")),
            None => body.push_str("any"),
        }
        body.push_str(";\n");
        lines.push(body);
        sections.push(lines.join("\n"));
    }
    sections.push("} // namespace functions".to_string());
    let mut s = sections.join("\n");
    s.push_str("\n\n");
    s
}

// ------------------------------------------------------------------ output side: validation shared by both formats

// the bit set of `XmlParam::kinds` (same layout as `xml.rs`; a test pins it through `schema_of`)
const STR: u8 = 1;
const NUM: u8 = 2;
const INT: u8 = 4;
const BOOL: u8 = 8;
const NULL: u8 = 16;
const OBJ: u8 = 32;
const ARR: u8 = 64;

fn json_kind_ok(j: &J, mask: u8) -> bool {
    match j {
        J::Obj(_) => mask & OBJ != 0,
        J::Arr(_) => mask & ARR != 0,
        J::Bool(_) => mask & BOOL != 0,
        J::Null => mask & NULL != 0,
        J::Num(n) => mask & NUM != 0 || (mask & INT != 0 && !n.contains(['.', 'e', 'E'])),
        J::Str(_) => mask & STR != 0,
    }
}

fn kinds_text(mask: u8) -> String {
    let names = [(STR, "string"), (NUM, "number"), (INT, "integer"), (BOOL, "boolean"), (NULL, "null"), (OBJ, "object"), (ARR, "array")];
    names.iter().filter(|(b, _)| mask & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(" or ")
}

/// The arguments against the schema of the offered tool: a repeated or undeclared parameter, a value of the wrong JSON type and a missing required parameter
/// are errors. A tool whose schema declares no parameter at all is taken as free-form (the schema alone cannot tell "no parameters" from "any parameters").
fn check_args(name: &str, items: &[(String, J)], schemas: &[XmlTool]) -> Result<(), String> {
    let Some(t) = schemas.iter().find(|t| t.name == name) else { return Ok(()) };
    for (i, (k, v)) in items.iter().enumerate() {
        if items[..i].iter().any(|(k2, _)| k2 == k) {
            return Err(format!("the parameter `{k}` is repeated"));
        }
        if t.params.is_empty() {
            continue;
        }
        let Some(p) = t.params.iter().find(|p| &p.name == k) else {
            if plant(71) {
                continue;
            }
            return Err(format!("the parameter `{k}` is not declared by `{name}`"));
        };
        if p.kinds != 0 && !json_kind_ok(v, p.kinds) && !plant(79) {
            return Err(format!("the value of `{k}` is not a valid {}", kinds_text(p.kinds)));
        }
    }
    if !plant(70) {
        if let Some(p) = t.params.iter().find(|p| p.required && !items.iter().any(|(k, _)| *k == p.name)) {
            return Err(format!("the required parameter `{}` of `{name}` is missing", p.name));
        }
    }
    Ok(())
}

fn make_call(name: &str, args: &J, schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<Call, String> {
    let J::Obj(items) = args else { return Err(format!("the arguments of `{name}` must be a JSON object")) };
    check_args(name, items, schemas)?;
    Ok(Call { id: new_id(), name: name.to_string(), arguments: args.render(Style::Compact) })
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

// ------------------------------------------------------------------ DeepSeek-R1-0528: output side

/// One call, after `<call_begin>`: `function<sep>NAME\n```json\nARGS\n```<call_end>`. Returns the call and the text after `<call_end>`.
fn r1_call<'a>(body: &'a str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    let s = body.strip_prefix("function").ok_or("the call does not start with `function`")?;
    let s = s.strip_prefix(SEP).ok_or("the function name does not follow the tool separator")?;
    let nl = s.find('\n').ok_or("the function name is not closed")?;
    let name = s[..nl].trim();
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let s = s[nl + 1..].strip_prefix("```json").ok_or("the arguments do not start with a ```json block")?;
    let s = s.strip_prefix('\n').unwrap_or(s);
    let close = format!("```{CALL_END}");
    let end = s.find(close.as_str()).ok_or("the call is cut off before its closing tag")?;
    let args = J::parse(s[..end].trim()).map_err(|e| format!("the arguments of `{name}` are not valid JSON ({e})"))?;
    let call = make_call(name, &args, schemas, new_id)?;
    Ok((call, &s[end + close.len()..]))
}

/// Reads the generated text as DeepSeek-R1-0528 calls. All or nothing: any call that does not validate returns the raw text with an error.
pub(super) fn parse_r1(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(false, text) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut rest = &text[first..];
    if let Some(r) = rest.strip_prefix(CALLS_BEGIN) {
        rest = r;
    }
    let mut calls: Vec<Call> = Vec::new();
    loop {
        rest = rest.trim_start();
        let Some(r) = rest.strip_prefix(CALL_BEGIN) else { break };
        match r1_call(r, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
                rest = after;
            }
            Err(e) => return Outcome::invalid(text, e),
        }
    }
    if calls.is_empty() {
        return Outcome::invalid(text, "the tool call block has no call (cut off?)".to_string());
    }
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(CALLS_END).unwrap_or(rest);
    push_text(&mut content, rest);
    Outcome { content: if content.is_empty() { None } else { Some(content) }, calls, error: None }
}

// ------------------------------------------------------------------ GigaChat: output side

fn giga_call(body: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<Call, String> {
    let j = J::parse(body.trim()).map_err(|e| format!("the call is not valid JSON ({e})"))?;
    if !matches!(j, J::Obj(_)) {
        return Err("the call is not a JSON object".to_string());
    }
    let name = j.get("name").and_then(J::as_str).ok_or("the call has no `name`")?;
    if !offered.iter().any(|o| o == name) && !plant(77) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let args = match j.get("arguments") {
        None | Some(J::Null) => J::Obj(vec![]),
        Some(a @ J::Obj(_)) => a.clone(),
        Some(J::Str(s)) => match J::parse(s) {
            Ok(a @ J::Obj(_)) => a,
            _ => return Err(format!("`arguments` of `{name}` is not a valid JSON object")),
        },
        Some(_) => return Err(format!("`arguments` of `{name}` must be a JSON object")),
    };
    make_call(name, &args, schemas, new_id)
}

/// Reads the generated text as a GigaChat call: `text<|function_call|>{"name": .., "arguments": {..}}<|message_sep|>`. One call per message (the template writes
/// no more); a second `<|function_call|>` is an error. The `<|message_sep|>` that ends the message (the token holds two newlines after it) is dropped.
pub(super) fn parse_giga(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(p) = text.find(FUNCTION_CALL) else { return Outcome::plain(text) };
    let mut content = text[..p].trim_end().to_string();
    let after = &text[p + FUNCTION_CALL.len()..];
    let (body, tail) = match after.find(GIGA_MESSAGE_SEP) {
        Some(e) => (&after[..e], &after[e + GIGA_MESSAGE_SEP.len()..]),
        None => (after, ""),
    };
    if body.contains(FUNCTION_CALL) || tail.contains(FUNCTION_CALL) {
        return Outcome::invalid(text, "only one function call per message is supported".to_string());
    }
    match giga_call(body, offered, schemas, new_id) {
        Ok(c) => {
            push_text(&mut content, tail);
            Outcome { content: if content.is_empty() { None } else { Some(content) }, calls: vec![c], error: None }
        }
        Err(e) => Outcome::invalid(text, e),
    }
}

// ------------------------------------------------------------------ streaming: where a call starts

fn openers(giga: bool) -> &'static [&'static str] {
    if giga {
        &[FUNCTION_CALL]
    } else {
        &[CALLS_BEGIN, CALL_BEGIN]
    }
}

/// Where the first call starts (the first special token of the call block).
pub(super) fn find_open(giga: bool, text: &str) -> Option<usize> {
    openers(giga).iter().filter_map(|o| text.find(*o)).min()
}

/// How many bytes at the end of `pending` could still turn into an opener (they are held back in a stream).
pub(super) fn partial_open_len(giga: bool, pending: &str) -> usize {
    let mut keep = 0;
    for o in openers(giga) {
        for n in (1..=(o.len() - 1).min(pending.len())).rev() {
            let from = pending.len() - n;
            if pending.is_char_boundary(from) && o.starts_with(&pending[from..]) {
                keep = keep.max(n);
                break;
            }
        }
    }
    if plant(75) {
        keep.saturating_sub(1)
    } else {
        keep
    }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
#[path = "deepseek_tests.rs"]
mod tests;
