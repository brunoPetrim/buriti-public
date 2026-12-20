//! XML tool calls of the Qwen3-Coder family (Qwen3-Coder-Next, Qwen3-Coder-30B-A3B): the second format of `tools.rs`.
//!
//! Prompt side (`render`): the tools go into the system message as `<tools><function><name>..` blocks and a call is written
//! `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`, exactly as the Jinja
//! template of the model writes it (read from the real files: `tools/fixtures/templates/`). Two template variants exist and
//! differ only in how argument values and the tool response turn are written (`next`: the Qwen3-Coder-Next template; not
//! `next`: the Qwen3-Coder-30B-A3B one).
//!
//! Output side (`parse`): the generated text is read back as `tool_calls` following llama.cpp b12606
//! (`common/parsers/qwen3-coder.cpp`): a value runs to `\n</parameter>\n`, and its type comes from the tool's JSON Schema
//! (string-only parameters stay text, the others must be JSON of an allowed type, mixed types try JSON first). Like the other
//! formats it is all-or-nothing: a call that does not validate (unknown function, undeclared or repeated parameter, a missing
//! required parameter, a value of the wrong type, a call cut by the token limit) leaves the raw text as `content` with an
//! error, and nothing is invented.

use crate::engine::ChatMsg;

use super::{msg, Call, Outcome, Style, Tool, J, M};

/// Default system text of the template when tools are offered and the client sent no system message.
const DEFAULT_SYSTEM: &str = "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
const TOOLS_HEAD: &str = "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>";
const INSTRUCTIONS: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const VALUE_END: &str = "\n</parameter>";

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_XML=<n>` makes the code wrong in one known way.
/// Compiled to `false` outside tests.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_XML").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ schemas (what the parser needs from `tools`)

pub(super) const STR: u8 = 1;
pub(super) const NUM: u8 = 2;
pub(super) const INT: u8 = 4;
pub(super) const BOOL: u8 = 8;
pub(super) const NULL: u8 = 16;
pub(super) const OBJ: u8 = 32;
pub(super) const ARR: u8 = 64;
const ALL: u8 = STR | NUM | INT | BOOL | NULL | OBJ | ARR;

/// One declared parameter. `kinds` is a bit set of the JSON Schema `type`s; 0 = no usable `type` (anything goes).
#[derive(Clone, Debug, PartialEq)]
pub struct XmlParam {
    pub name: String,
    pub kinds: u8,
    pub required: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XmlTool {
    pub name: String,
    pub params: Vec<XmlParam>,
}

fn kind_bit(t: &str) -> u8 {
    match t {
        "string" => STR,
        "number" => NUM,
        "integer" => INT,
        "boolean" => BOOL,
        "null" => NULL,
        "object" => OBJ,
        "array" => ARR,
        _ => 0,
    }
}

/// The parameter names, types and required flags of an offered tool.
pub fn schema_of(t: &Tool) -> XmlTool {
    let params = t.json.get("function").and_then(|f| f.get("parameters"));
    let required: Vec<&str> = match params.and_then(|p| p.get("required")) {
        Some(J::Arr(a)) => a.iter().filter_map(J::as_str).collect(),
        _ => vec![],
    };
    let mut out = Vec::new();
    if let Some(J::Obj(props)) = params.and_then(|p| p.get("properties")) {
        for (n, pf) in props {
            let kinds = match pf.get("type") {
                Some(J::Str(s)) => kind_bit(s),
                Some(J::Arr(a)) => a.iter().filter_map(J::as_str).fold(0, |m, s| m | kind_bit(s)),
                _ => 0,
            };
            out.push(XmlParam { name: n.clone(), kinds, required: required.contains(&n.as_str()) });
        }
    }
    XmlTool { name: t.name.clone(), params: out }
}

// ------------------------------------------------------------------ prompt side

/// Python `str()` of a JSON value, as the Qwen3-Coder-30B template writes it (`value | string`).
fn py_str(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        J::Bool(true) => "True".to_string(),
        J::Bool(false) => "False".to_string(),
        J::Null => "None".to_string(),
        J::Num(n) => n.clone(),
        J::Arr(_) | J::Obj(_) => v.render(Style::Spaced),
    }
}

/// `args_value` / extra-key text: the Next template writes strings as they are and everything else with `tojson`; the
/// 30B template writes lists and objects with `tojson` and everything else with `string`.
fn value_text(v: &J, next: bool) -> String {
    if next {
        match v {
            J::Str(s) => s.clone(),
            other => other.render(Style::Spaced),
        }
    } else {
        py_str(v)
    }
}

/// The macro `render_extra_keys`: every key of a mapping that is not in `handled`, one `<key>value</key>` per line.
fn extra_keys(out: &mut String, v: Option<&J>, handled: &[&str], next: bool) {
    if let Some(J::Obj(m)) = v {
        for (k, x) in m {
            if !handled.contains(&k.as_str()) {
                out.push_str(&format!("\n<{k}>{}</{k}>", value_text(x, next)));
            }
        }
    }
}

/// `x | string` for a `type` or a description that is not text (a list of types, for example).
fn plain_text(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        other => other.render(Style::Spaced),
    }
}

fn tool_block(out: &mut String, tool: &J, next: bool) {
    // `{% if tool.function is defined %}{% set tool = tool.function %}`
    let f = tool.get("function").unwrap_or(tool);
    out.push_str("\n<function>\n<name>");
    out.push_str(f.get("name").and_then(J::as_str).unwrap_or(""));
    out.push_str("</name>");
    if let Some(d) = f.get("description") {
        out.push_str(&format!("\n<description>{}</description>", plain_text(d).trim()));
    }
    out.push_str("\n<parameters>");
    let params = f.get("parameters");
    if let Some(J::Obj(props)) = params.and_then(|p| p.get("properties")) {
        if matches!(params, Some(J::Obj(_))) {
            for (pn, pf) in props {
                out.push_str("\n<parameter>");
                out.push_str(&format!("\n<name>{pn}</name>"));
                if let Some(t) = pf.get("type") {
                    out.push_str(&format!("\n<type>{}</type>", plain_text(t)));
                }
                if let Some(d) = pf.get("description") {
                    out.push_str(&format!("\n<description>{}</description>", plain_text(d).trim()));
                }
                extra_keys(out, Some(pf), &["name", "type", "description"], next);
                out.push_str("\n</parameter>");
            }
        }
    }
    extra_keys(out, params, &["type", "properties"], next);
    out.push_str("\n</parameters>");
    extra_keys(out, Some(f), &["type", "name", "description", "parameters"], next);
    out.push_str("\n</function>");
}

/// The text of one tool call of the history (`<function=NAME>` ... `</function>`), as the template writes it.
fn call_text(name: &str, args: &str, next: bool) -> Result<String, String> {
    let a = args.trim();
    let obj = if a.is_empty() { J::Obj(vec![]) } else { J::parse(a).map_err(|e| format!("`arguments` of the call `{name}` is not valid JSON: {e}"))? };
    let J::Obj(items) = obj else { return Err(format!("`arguments` of the call `{name}` must be a JSON object.")) };
    let mut s = format!("<tool_call>\n<function={name}>\n");
    for (k, v) in &items {
        s.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", value_text(v, next)));
    }
    s.push_str("</function>\n</tool_call>");
    Ok(s)
}

/// The Qwen4-35B-A3B prompt side (`Qwen4-35B-A3B.jinja`, read from the real file): the tools text is the one message with the role
/// `TOOLS_SYSTEM_ROLE` (the tokenizer writes it into the FIRST system block, after the reasoning-effort sentence); system messages stay separate blocks;
/// an assistant message is its content (trimmed at the end) followed by its calls with NOTHING between them; a tool result is a message of its own with
/// the role `tool`. The call text is the one of Qwen3-Coder-Next (values as they are when strings, else `tojson`).
pub(super) fn render_q4(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    if !tools.is_empty() {
        let mut s = String::from("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in tools {
            s.push_str(&q4_tool_json(&t.json));
            s.push('\n');
        }
        s.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
        out.push(msg(super::TOOLS_SYSTEM_ROLE, s));
    }
    for m in msgs {
        match m {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) => {
                let mut s = if calls.is_empty() { c.clone() } else { c.trim_end().to_string() };
                for call in calls {
                    s.push_str(&call_text(&call.name, &call.args, !plant(7))?);
                }
                out.push(msg("assistant", s));
            }
            M::Tool(c) => out.push(msg(if plant(8) { "user" } else { "tool" }, c.clone())),
        }
    }
    Ok(out)
}

/// `tool | tojson` of the Qwen4 template: a tool that already is `{"type": "function", "function": ...}` as it came, a bare `{"function": ...}` or a bare
/// function schema wrapped in it.
fn q4_tool_json(t: &J) -> String {
    let wrap = |f: &J| J::Obj(vec![("type".to_string(), J::Str("function".to_string())), ("function".to_string(), f.clone())]).render(Style::Spaced);
    match t.get("function") {
        Some(_) if t.get("type").and_then(J::as_str) == Some("function") => t.render(Style::Spaced),
        Some(f) => wrap(f),
        None => wrap(t),
    }
}

/// Messages -> the chat messages the tokenizer wraps in `<|im_start|>role\n...<|im_end|>\n` (what the template would write).
pub(super) fn render(msgs: &[M], tools: &[Tool], next: bool) -> Result<Vec<ChatMsg>, String> {
    let (sys, rest) = match msgs.first() {
        Some(M::Sys(s)) => (Some(s.as_str()), &msgs[1..]),
        _ => (None, msgs),
    };
    let mut out = Vec::new();
    if tools.is_empty() {
        // no tools: only a system message the client sent (the template adds no default one)
        if let Some(s) = sys {
            out.push(msg("system", s.to_string()));
        }
    } else {
        let mut s = String::from(sys.unwrap_or(DEFAULT_SYSTEM));
        s.push_str(TOOLS_HEAD);
        for t in tools {
            tool_block(&mut s, &t.json, next);
        }
        s.push_str("\n</tools>");
        s.push_str(INSTRUCTIONS);
        out.push(msg("system", s));
    }
    let mut i = 0;
    while i < rest.len() {
        match &rest[i] {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                // `<|im_start|>assistant` + ('\n' + content|trim + '\n')? + for each call ('\n' + call); the chat wrapper writes
                // the first "\n" after the role itself
                let mut s = String::new();
                if !c.trim().is_empty() {
                    s.push('\n');
                    s.push_str(c.trim());
                    if !plant(5) {
                        s.push('\n');
                    }
                }
                for call in calls {
                    s.push('\n');
                    s.push_str(&call_text(&call.name, &call.args, next)?);
                }
                out.push(msg("assistant", s[1..].to_string()));
            }
            M::Tool(_) => {
                if i == 0 {
                    // the template opens the user turn only when the previous message exists and is not a tool one
                    return Err("A `tool` message cannot be the first message of the conversation.".into());
                }
                // consecutive tool messages form ONE user turn
                let mut s = String::new();
                while let Some(M::Tool(c)) = rest.get(i) {
                    if !s.is_empty() {
                        s.push('\n');
                    }
                    s.push_str(&format!("<tool_response>\n{c}\n</tool_response>"));
                    i += 1;
                }
                if !next {
                    s.push('\n'); // the 30B template ends every response with a newline
                }
                out.push(msg("user", s));
                continue;
            }
        }
        i += 1;
    }
    Ok(out)
}

// ------------------------------------------------------------------ chat templates with their own layout (D270)

/// The XML-call chat templates whose prompt layout differs from the Qwen3-Coder ones above. Both write the calls exactly as the 30B-A3B
/// template does (`<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`, values with `| string` or `tojson`) and read
/// them with the same parser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Qwen3.5 (and the fine-tunes that keep its template: Ornith, Jan): the tools go FIRST in the system block, one `tool | tojson` per line, and the
    /// system text of the client comes AFTER the call instructions; no default system text; a tool turn is one user turn without a trailing newline.
    Qwen35,
    /// Granite 4.2: the system text first, then `# Tools` with one object per tool written by the `tool_to_json` macro of the template; an assistant
    /// message with calls is `<think></think>` + its text + one newline + the calls, each followed by a newline; a tool turn ends with a newline.
    Granite4,
    /// Liquid LFM3 (A24): the system text first, then `<tools>` with one object per tool (the `tool_to_json` macro of its template, no instructions text); calls
    /// written with nothing between the text and the first call and a blank line between calls; a tool result is a turn with the role `tool`.
    Lfm3,
}

const CHAT_TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

/// The macro `tool_to_json` of the Granite 4.2 template: `{"k": <tojson>, ...}` for every key of the function except `defer_loading` and `strict`.
fn granite_tool_json(tool: &J) -> Option<String> {
    let f = tool.get("function").unwrap_or(tool);
    let J::Obj(items) = f else { return None };
    if matches!(f.get("defer_loading"), Some(J::Bool(true))) {
        return None; // `tool.defer_loading is not defined or not tool.defer_loading`
    }
    let parts: Vec<String> = items.iter().filter(|(k, _)| k.as_str() != "defer_loading" && k.as_str() != "strict").map(|(k, v)| format!("\"{k}\": {}", v.render(Style::Spaced))).collect();
    Some(format!("{{{}}}", parts.join(", ")))
}

/// The macro `tool_to_json` of the LFM3 template: `{"k": <tojson>, ...}` for every key of the function except `defer_loading`; a tool with `defer_loading` (on the
/// function or on the tool) is not listed.
fn lfm3_tool_json(tool: &J) -> Option<String> {
    let f = tool.get("function").unwrap_or(tool);
    let J::Obj(items) = f else { return None };
    if matches!(f.get("defer_loading"), Some(J::Bool(true))) || matches!(tool.get("defer_loading"), Some(J::Bool(true))) {
        return None;
    }
    let parts: Vec<String> = items.iter().filter(|(k, _)| k.as_str() != "defer_loading" || super::lfm::plant(11)).map(|(k, v)| format!("\"{k}\": {}", v.render(Style::Spaced))).collect();
    Some(format!("{{{}}}", parts.join(", ")))
}

/// The LFM3 prompt side (the template of LiquidAI/LFM3-1.7B-GGUF, read from the file header; A24, never run): the system text, a blank line and
/// `<tools>\n` + one tool per line + `\n</tools>` in the FIRST system block; an assistant message is its text with the calls right after it (the tokenizer puts
/// `<think></think>` in front), the calls separated by a blank line and written as the Qwen3-Coder-Next template writes values (a string as it is, the rest with
/// `tojson`); a tool result is a message of its own with the role `tool` (the tokenizer writes the `<tool_response>` block; consecutive results with the same
/// `tool_call_id` are merged by the real template: not done here, the id is not kept).
fn render_lfm3(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let (sys, rest) = match msgs.first() {
        Some(M::Sys(s)) => (s.as_str(), &msgs[1..]),
        _ => ("", msgs),
    };
    let mut out = Vec::new();
    let lines: Vec<String> = tools.iter().filter_map(|t| lfm3_tool_json(&t.json)).collect();
    let mut s = sys.to_string();
    if !lines.is_empty() {
        if !s.is_empty() {
            s.push_str("\n\n");
        }
        s.push_str("<tools>\n");
        s.push_str(&lines.join(if super::lfm::plant(10) { ", " } else { "\n" })); // planted 10: the tools on one line
        s.push_str("\n</tools>");
    }
    if !s.is_empty() {
        out.push(msg("system", s));
    }
    for m in rest {
        match m {
            M::Sys(x) => out.push(msg("system", x.clone())),
            M::User(x) => out.push(msg("user", x.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                let mut text = c.clone();
                for (n, call) in calls.iter().enumerate() {
                    if n > 0 {
                        text.push_str(if super::lfm::plant(12) { "\n" } else { "\n\n" }); // planted 12: one newline between calls
                    }
                    text.push_str(&call_text(&call.name, &call.args, !super::lfm::plant(13))?); // planted 13: values written as the 30B template does (Python `str`)
                }
                out.push(msg("assistant", text));
            }
            // each result stays its own `tool` turn: the real template merges consecutive results with the same `tool_call_id`, the id is not kept here
            // (kept on purpose, ROADMAP item 28 (e), an open owner question; pinned by `lfm3_two_results_stay_two_turns`)
            M::Tool(c) => out.push(msg(if super::lfm::plant(14) { "user" } else { "tool" }, c.clone())), // planted 14: a result in a user turn
        }
    }
    Ok(out)
}

/// Messages -> the chat messages the tokenizer wraps in its turn tags, for the templates of `Kind`.
pub(super) fn render_chat(kind: Kind, msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    if kind == Kind::Lfm3 {
        return render_lfm3(msgs, tools);
    }
    let mut out = Vec::new();
    let mut first = 0usize; // messages consumed by the system block
    let mut sys = String::new();
    match kind {
        Kind::Qwen35 => {
            // `merged_system`: the first system message and one more right after it, each trimmed, joined by a newline; any later system message is skipped
            if let Some(M::Sys(a)) = msgs.first() {
                sys = a.trim().to_string();
                first = 1;
                if let Some(M::Sys(b)) = msgs.get(1) {
                    sys = format!("{sys}\n{}", b.trim());
                    first = 2;
                }
            }
        }
        Kind::Granite4 => {
            if let Some(M::Sys(a)) = msgs.first() {
                sys = a.clone();
                first = 1;
            }
        }
        Kind::Lfm3 => {} // handled above
    }
    if tools.is_empty() {
        if first > 0 {
            out.push(msg("system", sys));
        }
    } else {
        let mut s = String::new();
        if kind == Kind::Granite4 {
            s.push_str(&sys);
            if !sys.is_empty() {
                s.push_str("\n\n");
            }
        }
        s.push_str(CHAT_TOOLS_HEAD);
        for t in tools {
            match kind {
                Kind::Qwen35 => {
                    s.push('\n');
                    s.push_str(&q4_tool_json(&t.json));
                }
                Kind::Granite4 => {
                    if let Some(j) = granite_tool_json(&t.json) {
                        s.push('\n');
                        s.push_str(&j);
                    }
                }
                Kind::Lfm3 => {}
            }
        }
        s.push_str("\n</tools>");
        s.push_str(INSTRUCTIONS);
        if kind == Kind::Qwen35 && !sys.is_empty() && !plant(22) {
            s.push_str("\n\n");
            s.push_str(&sys);
        }
        out.push(msg("system", s));
    }
    let rest = &msgs[first..];
    let mut i = 0;
    while i < rest.len() {
        match &rest[i] {
            M::Sys(s) => {
                // Granite writes a later system message as a block of its own; Qwen3.5 skips it
                if kind == Kind::Granite4 {
                    out.push(msg("system", s.clone()));
                }
            }
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                let mut s = String::new();
                let text = c.trim();
                match kind {
                    Kind::Qwen35 => {
                        s.push_str(text);
                        for (n, call) in calls.iter().enumerate() {
                            if n == 0 {
                                if !text.is_empty() {
                                    s.push_str(if plant(20) { "\n" } else { "\n\n" });
                                }
                            } else {
                                s.push('\n');
                            }
                            s.push_str(&call_text(&call.name, &call.args, false)?);
                        }
                    }
                    Kind::Lfm3 => {}
                    Kind::Granite4 => {
                        // `<think></think>` is put in front by the tokenizer when the text has no think tag; the template then writes the text and
                        // a newline (also when the text is empty), then every call followed by a newline
                        s.push_str(text);
                        s.push('\n');
                        for call in calls {
                            s.push_str(&call_text(&call.name, &call.args, false)?);
                            if !plant(21) {
                                s.push('\n');
                            }
                        }
                    }
                }
                out.push(msg("assistant", s));
            }
            M::Tool(_) => {
                if i == 0 && first == 0 {
                    return Err("A `tool` message cannot be the first message of the conversation.".into());
                }
                // consecutive tool messages form ONE user turn
                let mut s = String::new();
                while let Some(M::Tool(c)) = rest.get(i) {
                    if !s.is_empty() {
                        s.push('\n');
                    }
                    s.push_str(&format!("<tool_response>\n{c}\n</tool_response>"));
                    i += 1;
                }
                if kind == Kind::Granite4 && !plant(23) {
                    s.push('\n');
                }
                out.push(msg("user", s));
                continue;
            }
        }
        i += 1;
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

fn openers(offered: &[String]) -> Vec<String> {
    let mut v = vec![OPEN.to_string()];
    // Qwen3-Coder sometimes omits `<tool_call>`: a complete `<function=NAME>` of an offered function opens a call too
    v.extend(offered.iter().map(|n| format!("<function={n}>")));
    v
}

/// Where the first call starts (a `<tool_call>` or a naked `<function=NAME>` of an offered function).
pub(super) fn find_open(text: &str, offered: &[String]) -> Option<usize> {
    // an opener inside the reasoning (before the last `</think>`) is not a call (`clients::answer_start`)
    let from = super::clients::answer_start(text);
    openers(offered).iter().filter_map(|o| text[from..].find(o.as_str())).min().map(|p| p + from)
}

/// How many bytes at the end of `pending` could still turn into an opener (they are held back in a stream).
pub(super) fn partial_open_len(pending: &str, offered: &[String]) -> usize {
    let mut keep = 0;
    for o in openers(offered) {
        for n in (1..=(o.len() - 1).min(pending.len())).rev() {
            let from = pending.len() - n;
            if pending.is_char_boundary(from) && o.starts_with(&pending[from..]) {
                keep = keep.max(n);
                break;
            }
        }
    }
    if plant(6) {
        keep.saturating_sub(1)
    } else {
        keep
    }
}

fn is_int(n: &str) -> bool {
    !n.contains(['.', 'e', 'E'])
}

pub(super) fn kind_ok(j: &J, mask: u8) -> bool {
    match j {
        J::Obj(_) => mask & OBJ != 0,
        J::Arr(_) => mask & ARR != 0,
        J::Bool(_) => mask & BOOL != 0,
        J::Null => mask & NULL != 0,
        J::Num(n) => mask & NUM != 0 || (mask & INT != 0 && is_int(n)),
        // a JSON string literal is never taken as JSON: the raw text (quotes included) stays a string, as in llama.cpp
        J::Str(_) => false,
    }
}

fn kinds_text(mask: u8) -> String {
    let names = [(STR, "string"), (NUM, "number"), (INT, "integer"), (BOOL, "boolean"), (NULL, "null"), (OBJ, "object"), (ARR, "array")];
    names.iter().filter(|(b, _)| mask & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(" or ")
}

/// The value of one parameter by the declared type: string-only = the text as written; mixed = JSON first, then text;
/// no string allowed = it must be JSON of an allowed type.
pub(super) fn typed(raw: &str, p: &XmlParam) -> Result<J, String> {
    if p.kinds == STR && !plant(4) {
        return Ok(J::Str(raw.to_string()));
    }
    let mask = if p.kinds == 0 || plant(4) { ALL } else { p.kinds };
    if let Ok(j) = J::parse(raw.trim()) {
        if kind_ok(&j, mask) {
            return Ok(j);
        }
    }
    if mask & STR != 0 {
        return Ok(J::Str(raw.to_string()));
    }
    Err(format!("the value of `{}` is not a valid {}", p.name, kinds_text(mask)))
}

/// Splits a value from what follows it: the value ends at the first `\n</parameter>` that is followed (after an optional
/// newline and spaces) by the next `<parameter=` or by `</function>`, so a value that contains the closing tag text on
/// its own does not end early. Returns the value and the text after the closing tag.
fn split_value(v: &str) -> Option<(&str, &str)> {
    let mut from = 0;
    while let Some(i) = v[from..].find(VALUE_END) {
        let at = from + i;
        let after = &v[at + VALUE_END.len()..];
        let after = after.strip_prefix('\n').unwrap_or(after);
        let t = after.trim_start();
        if plant(3) || t.starts_with("<parameter=") || t.starts_with("</function>") {
            // planted bug 1: the newline before the closing tag stays in the value
            let end = if plant(1) { at + 1 } else { at };
            return Some((&v[..end], after));
        }
        from = at + 1;
    }
    None
}

/// One call, from `<function=` on. Returns the call and the text after `</function>`.
fn one_call<'a>(body: &'a str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    let s = body.strip_prefix("<function=").ok_or("the call does not start with `<function=NAME>`")?;
    let gt = s.find('>').ok_or("the function name is not closed")?;
    let name = &s[..gt];
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let schema = schemas.iter().find(|t| t.name == name);
    let mut rest = &s[gt + 1..];
    let mut args: Vec<(String, J)> = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix("</function>") {
            rest = r;
            if plant(2) {
                // planted bug 2: a second call is merged into this one
                let t = rest.trim_start();
                let t = t.strip_prefix(CLOSE).unwrap_or(t).trim_start();
                if let Some(t) = t.strip_prefix(OPEN) {
                    if let Some(t) = t.trim_start().strip_prefix("<function=") {
                        if let Some(g) = t.find('>') {
                            rest = &t[g + 1..];
                            continue;
                        }
                    }
                }
            }
            break;
        }
        let Some(r) = rest.strip_prefix("<parameter=") else {
            return Err(if rest.is_empty() { "the call is cut off before `</function>`" } else { "unexpected text inside the call" }.into());
        };
        let gt = r.find('>').ok_or("the parameter name is not closed")?;
        let pname = &r[..gt];
        if pname.is_empty() || pname.contains(|c: char| c == '<' || c.is_whitespace()) {
            return Err("invalid parameter name".into());
        }
        let v = &r[gt + 1..];
        let v = v.strip_prefix('\n').unwrap_or(v);
        let (raw, next) = split_value(v).ok_or_else(|| format!("the parameter `{pname}` is not closed"))?;
        let Some(p) = schema.and_then(|t| t.params.iter().find(|p| p.name == pname)) else {
            return Err(format!("the parameter `{pname}` is not declared by `{name}`"));
        };
        if args.iter().any(|(k, _)| k == pname) {
            return Err(format!("the parameter `{pname}` is repeated"));
        }
        args.push((pname.to_string(), typed(raw, p)?));
        rest = next;
    }
    if let Some(t) = schema {
        if let Some(p) = t.params.iter().find(|p| p.required && !args.iter().any(|(k, _)| *k == p.name)) {
            return Err(format!("the required parameter `{}` of `{name}` is missing", p.name));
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

/// Reads the generated text as XML calls. All or nothing: any call that does not validate returns the raw text with an error.
pub(super) fn parse(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(text, offered) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    loop {
        let body = match rest.strip_prefix(OPEN) {
            Some(b) => b.trim_start(),
            None => rest,
        };
        match one_call(body, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
                // `</tool_call>` may be missing when the model stopped right after `</function>`
                let after = after.trim_start();
                let after = after.strip_prefix(CLOSE).unwrap_or(after);
                match after.find(OPEN) {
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
#[path = "xml_tests.rs"]
mod tests;
