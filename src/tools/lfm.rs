//! Tool calls of Liquid LFM2 / LFM2.5 / LFM2-MoE (round a24, agent x11, item 28): the "Pythonic" call format. (LFM3 writes XML calls and is `xml::Kind::Lfm3`.)
//!
//! The format, read from the model card of LiquidAI/LFM2.5-1.2B-Instruct, the Liquid tool-use documentation (docs.liquid.ai, 2026-12-18) and the chat templates
//! (`chat_template.jinja` of LFM2-1.2B, LFM2-8B-A1B and LFM2.5-1.2B-Instruct; the template embedded in the catalog's LFM2.5 GGUF, header dump of round a21):
//! * the tools are listed in the SYSTEM message: `system text`, a newline when there is one, `List of tools: [` + one `tool | tojson` per tool joined by `, ` + `]`
//!   (`Kind::Plain`, the LFM2.5 file) or `List of tools: <|tool_list_start|>[` ... `]<|tool_list_end|>` (`Kind::Wrapped`, the LFM2 and LFM2-MoE templates);
//! * the model writes `<|tool_call_start|>[name(arg=value, other="text"), second(x=1)]<|tool_call_end|>`: a Python list of calls with keyword arguments (strings
//!   in `'...'` or `"..."`, numbers, `True`/`False`/`None`, lists and dicts), optionally followed by free text (the card's example has "Checking the current
//!   status..." after the call). Asking for JSON in the system prompt gives `[{"name": ..., "arguments": {...}}]` instead: the parser reads that too;
//! * a call in the history is written the same way by the template of the Hub (`render_tool_calls`: the content, then `<|tool_call_start|>[...]<|tool_call_end|>`;
//!   a string argument as `'text'` with `\\`, `\'`, newline and carriage return escaped, a list or dict as `tojson`, others as Python `str`: `True`, `False`, `None`);
//!   the template EMBEDDED in the catalog's LFM2.5 file ignores `tool_calls` altogether, so a history written that way would lose the call: the layout of the Hub
//!   template (the one of the model card example) is followed instead;
//!   (ROADMAP item 28 (e): this choice is an open owner question; it is kept until the owner or a llama.cpp `/apply-template` run says otherwise);
//! * a result is the content of a `tool` turn (`Kind::Plain`) or `<|tool_response_start|>content<|tool_response_end|>` (`Kind::Wrapped`).
//!
//! The markers `<|tool_call_start|>`, `<|tool_call_end|>` (user-defined tokens in the LFM2.5 vocabulary), `<|tool_list_*|>` and `<|tool_response_*|>` (control
//! tokens) are written as tokens, never as text: the renderer hands the tokenizer three internal roles (never sent by a client; `parse_messages` lets only the
//! OpenAI roles through) and private-use characters that only mean something inside them. Text of the client never becomes a marker: the characters are removed
//! from every client string.
//!
//! NOT covered (round a24, nothing was run): no comparison with the C++ parser of llama.cpp, no real LFM2 file, no real call by a model; the JSON variant is
//! read but never asked for; `tool_choice` "required" or a named function is refused (no grammar for Python literals); a positional argument is refused;
//! nested calls, variables and triple-quoted strings are refused.

use serde_json::Value;

use super::{msg, xml, Call, Outcome, Style, Tool, J};
use crate::engine::ChatMsg;

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_A24_LFMT=<n>` makes the code wrong in one known way. Compiled to `false` outside tests.
#[cfg(test)]
pub(super) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A24_LFMT").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(super) fn plant(_: u8) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// the LFM2.5 template: `List of tools: [...]`, a result is the plain content of a `tool` turn
    Plain,
    /// the LFM2 / LFM2-MoE templates: `List of tools: <|tool_list_start|>[...]<|tool_list_end|>`, a result between `<|tool_response_start|>` and `_end|>`
    Wrapped,
}

/// Internal roles for the tokenizer (see the module text): an assistant message with calls, the system message with a wrapped tool list, a wrapped result.
/// They start with the public role so the context policy keeps treating them as such.
pub const CALLS_ROLE: &str = "assistant+lfm";
pub const SYSTEM_ROLE: &str = "system+lfm";
pub const RESULT_ROLE: &str = "tool+lfm";

/// Private-use characters standing for the six marker tokens inside the internal roles.
pub const CALL_START: char = '\u{E010}';
pub const CALL_END: char = '\u{E011}';
pub const LIST_START: char = '\u{E012}';
pub const LIST_END: char = '\u{E013}';
pub const RESP_START: char = '\u{E014}';
pub const RESP_END: char = '\u{E015}';

/// What the model writes around a call.
pub const OPEN: &str = "<|tool_call_start|>";
pub const CLOSE: &str = "<|tool_call_end|>";

/// The marker text a private-use character stands for (the tokenizer turns it into the token of that text).
pub fn marker_of(c: char) -> Option<&'static str> {
    if plant(8) {
        return None; // planted 8: the characters are written as text, not turned into tokens
    }
    Some(match c {
        CALL_START => OPEN,
        CALL_END => CLOSE,
        LIST_START => "<|tool_list_start|>",
        LIST_END => "<|tool_list_end|>",
        RESP_START => "<|tool_response_start|>",
        RESP_END => "<|tool_response_end|>",
        _ => return None,
    })
}

/// The marker texts the renderer needs as tokens for `kind` (the tokenizer refuses tools when the vocabulary lacks one: text would be a wrong prompt).
pub fn needed_markers(kind: Kind) -> Vec<&'static str> {
    let mut v = vec![OPEN, CLOSE];
    if kind == Kind::Wrapped {
        v.extend(["<|tool_list_start|>", "<|tool_list_end|>", "<|tool_response_start|>", "<|tool_response_end|>"]);
    }
    v
}

fn clean(s: &str) -> String {
    if plant(1) {
        return s.to_string(); // planted 1: a client string can carry a marker character
    }
    s.chars().filter(|c| !matches!(*c, CALL_START | CALL_END | LIST_START | LIST_END | RESP_START | RESP_END)).collect()
}

// ------------------------------------------------------------------ prompt side

/// `format_arg_value` of the template: a string as `'...'` (backslash, quote, newline and carriage return escaped), a list or dict as `tojson`, the rest as Python `str`.
fn py_value(v: &J) -> String {
    match v {
        J::Str(s) => {
            let mut out = String::from("'");
            for c in s.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\'' if !plant(2) => out.push_str("\\'"), // planted 2: a quote is not escaped
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    c => out.push(c),
                }
            }
            out.push('\'');
            out
        }
        J::Arr(_) | J::Obj(_) => v.render(Style::Spaced),
        J::Bool(true) => if plant(3) { "true".into() } else { "True".into() }, // planted 3: JSON booleans
        J::Bool(false) => if plant(3) { "false".into() } else { "False".into() },
        J::Null => "None".into(),
        J::Num(n) => n.clone(),
    }
}

/// One call of the history as the template writes it: `name(k=v, k2=v2)`.
fn call_text(name: &str, args: &str) -> Result<String, String> {
    let a = args.trim();
    let obj = if a.is_empty() { J::Obj(vec![]) } else { J::parse(a).map_err(|e| format!("`arguments` of the call `{name}` is not valid JSON: {e}"))? };
    let items = match obj {
        J::Obj(items) => items,
        J::Null => vec![],
        _ => return Err(format!("`arguments` of the call `{name}` must be a JSON object.")),
    };
    let parts: Vec<String> = items.iter().map(|(k, v)| format!("{k}={}", py_value(v))).collect();
    Ok(format!("{name}({})", parts.join(", ")))
}

/// The prompt side: the client's `messages` as messages for the tokenizer (see the module text for the internal roles).
pub(super) fn render(kind: Kind, messages: &Value, tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let arr = messages.as_array().ok_or("`messages` is missing.")?;
    let mut out: Vec<ChatMsg> = Vec::new();
    let mut start = 0usize;
    let mut sys = String::new();
    if let Some(m) = arr.first() {
        if matches!(m.get("role").and_then(Value::as_str), Some("system" | "developer")) {
            sys = clean(&crate::openai::content_text(m.get("content").unwrap_or(&Value::Null))?);
            start = 1;
        }
    }
    let mut wrapped_sys = false;
    if !tools.is_empty() {
        if !sys.is_empty() {
            sys.push('\n');
        }
        sys.push_str("List of tools: ");
        let wrapped = kind == Kind::Wrapped;
        if wrapped {
            sys.push(LIST_START);
        }
        sys.push('[');
        let list: Vec<String> = tools.iter().map(|t| clean(&t.json.render(Style::Spaced))).collect();
        sys.push_str(&list.join(if plant(4) { "," } else { ", " })); // planted 4: no space after the comma
        sys.push(']');
        if wrapped {
            sys.push(LIST_END);
        }
        wrapped_sys = wrapped;
    }
    if !sys.is_empty() {
        out.push(msg(if wrapped_sys { SYSTEM_ROLE } else { "system" }, sys));
    }
    for m in &arr[start..] {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        let content = crate::openai::content_text(m.get("content").unwrap_or(&Value::Null))?;
        match role {
            "system" | "developer" => out.push(msg("system", content)),
            "user" => out.push(msg("user", content)),
            "assistant" => {
                let calls = m.get("tool_calls").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
                if calls.is_empty() {
                    out.push(msg("assistant", content));
                    continue;
                }
                let mut body = String::new();
                if !content.is_empty() && content != "null" {
                    body.push_str(&clean(&content));
                }
                let mut texts = Vec::new();
                for c in calls {
                    let f = c.get("function").ok_or("`tool_calls[].function` is missing.")?;
                    let name = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or("`tool_calls[].function.name` is missing.")?;
                    let raw = match f.get("arguments") {
                        None | Some(Value::Null) => "{}".to_string(),
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                    };
                    texts.push(call_text(name, &raw)?);
                }
                body.push(CALL_START);
                body.push('[');
                body.push_str(&texts.join(", "));
                body.push(']');
                body.push(CALL_END);
                out.push(msg(CALLS_ROLE, body));
            }
            "tool" => match kind {
                Kind::Plain => out.push(msg("tool", content)),
                Kind::Wrapped => out.push(msg(RESULT_ROLE, format!("{RESP_START}{}{RESP_END}", clean(&content)))),
            },
            other => return Err(format!("role `{other}` is not supported (use system, user, assistant or tool).")),
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

/// Where the first call starts.
pub(super) fn find_open(text: &str) -> Option<usize> {
    // an opener inside the reasoning (before the last `</think>`) is not a call
    let from = super::clients::answer_start(text);
    text[from..].find(OPEN).map(|p| p + from)
}

/// Length of the longest end of `pending` that could still become `<|tool_call_start|>` (the stream holds it back).
pub(super) fn partial_open_len(pending: &str) -> usize {
    if plant(5) {
        return 0;
    }
    for n in (1..=(OPEN.len() - 1).min(pending.len())).rev() {
        let from = pending.len() - n;
        if pending.is_char_boundary(from) && OPEN.starts_with(&pending[from..]) {
            return n;
        }
    }
    0
}

const MAX_DEPTH: usize = 24;

/// A reader of the Python literal syntax the model writes: `name(k=v, ...)`, the values as JSON values.
struct Py<'a> {
    s: &'a str,
    i: usize,
}

impl Py<'_> {
    fn peek(&self) -> Option<char> {
        self.s[self.i..].chars().next()
    }
    fn ws(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_whitespace() {
                self.i += c.len_utf8();
            } else {
                break;
            }
        }
    }
    fn eat(&mut self, c: char) -> bool {
        self.ws();
        if self.peek() == Some(c) {
            self.i += c.len_utf8();
            true
        } else {
            false
        }
    }
    fn at_end(&mut self) -> bool {
        self.ws();
        self.i >= self.s.len()
    }
    fn word(&mut self) -> String {
        self.ws();
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || matches!(c, '_' | '.' | '-') {
                self.i += c.len_utf8();
            } else {
                break;
            }
        }
        self.s[start..self.i].to_string()
    }
    fn string(&mut self, quote: char) -> Result<String, String> {
        self.i += quote.len_utf8();
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else { return Err("a text is not closed".into()) };
            self.i += c.len_utf8();
            if c == quote {
                return Ok(out);
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let Some(e) = self.peek() else { return Err("a text is not closed".into()) };
            self.i += e.len_utf8();
            match e {
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '0' => out.push('\0'),
                'x' | 'u' | 'U' => {
                    let n = match e {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let hex = self.s.get(self.i..self.i + n).ok_or("a text has a cut escape")?;
                    let code = u32::from_str_radix(hex, 16).ok().and_then(char::from_u32).ok_or("a text has a bad escape")?;
                    out.push(code);
                    self.i += n;
                }
                '\n' => {} // a backslash at the end of a line continues it
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        }
    }
    fn number(&mut self) -> Result<J, String> {
        let start = self.i;
        if matches!(self.peek(), Some('-' | '+')) {
            self.i += 1;
        }
        let digits = |p: &mut Py| {
            let from = p.i;
            while matches!(p.peek(), Some(c) if c.is_ascii_digit()) {
                p.i += 1;
            }
            p.i > from
        };
        if !digits(self) {
            return Err("a number is malformed".into());
        }
        if self.peek() == Some('.') {
            self.i += 1;
            if !digits(self) {
                return Err("a number is malformed".into());
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.i += 1;
            if matches!(self.peek(), Some('-' | '+')) {
                self.i += 1;
            }
            if !digits(self) {
                return Err("a number is malformed".into());
            }
        }
        let text = self.s[start..self.i].trim_start_matches('+').to_string();
        Ok(J::Num(text))
    }
    fn value(&mut self, depth: usize) -> Result<J, String> {
        if depth > MAX_DEPTH {
            return Err("a value is nested too deep".into());
        }
        self.ws();
        match self.peek() {
            None => Err("a value is missing".into()),
            Some(q @ ('\'' | '"')) => {
                if self.s[self.i..].starts_with("'''") || self.s[self.i..].starts_with("\"\"\"") {
                    return Err("a triple-quoted text is not supported".into());
                }
                Ok(J::Str(self.string(q)?))
            }
            Some(c) if c.is_ascii_digit() || c == '-' || c == '+' => self.number(),
            Some(open @ ('[' | '(')) => {
                let close = if open == '[' { ']' } else { ')' };
                self.i += 1;
                let mut items = Vec::new();
                loop {
                    if self.eat(close) {
                        break;
                    }
                    items.push(self.value(depth + 1)?);
                    if self.eat(',') {
                        continue;
                    }
                    if self.eat(close) {
                        break;
                    }
                    return Err(format!("expected `,` or `{close}`"));
                }
                Ok(J::Arr(items))
            }
            Some('{') => {
                self.i += 1;
                let mut items: Vec<(String, J)> = Vec::new();
                loop {
                    if self.eat('}') {
                        break;
                    }
                    let k = match self.value(depth + 1)? {
                        J::Str(s) => s,
                        _ => return Err("a dictionary key must be a text".into()),
                    };
                    if !self.eat(':') {
                        return Err("expected `:` in a dictionary".into());
                    }
                    let v = self.value(depth + 1)?;
                    items.push((k, v));
                    if self.eat(',') {
                        continue;
                    }
                    if self.eat('}') {
                        break;
                    }
                    return Err("expected `,` or `}` in a dictionary".into());
                }
                Ok(J::Obj(items))
            }
            Some(_) => {
                let w = self.word();
                match w.as_str() {
                    "True" | "true" => Ok(J::Bool(true)),
                    "False" | "false" => Ok(J::Bool(false)),
                    "None" | "null" => Ok(J::Null),
                    "" => Err("an unexpected character".into()),
                    other => Err(format!("`{other}` is not a value (variables and nested calls are not supported)")),
                }
            }
        }
    }
    /// `name(k=v, ...)`: the function and its keyword arguments in the order written.
    fn call(&mut self) -> Result<(String, Vec<(String, J)>), String> {
        let name = self.word();
        if name.is_empty() {
            return Err("a call has no function name".into());
        }
        if !self.eat('(') {
            return Err(format!("`{name}` is not followed by `(`"));
        }
        let mut args: Vec<(String, J)> = Vec::new();
        loop {
            if self.eat(')') {
                break;
            }
            let key = self.word();
            if key.is_empty() || !self.eat('=') {
                return Err(format!("the call `{name}` has a positional argument (only `name=value` is supported)"));
            }
            let v = self.value(0)?;
            if args.iter().any(|(k, _)| *k == key) {
                return Err(format!("the argument `{key}` of `{name}` is repeated"));
            }
            args.push((key, v));
            if self.eat(',') {
                continue;
            }
            if self.eat(')') {
                break;
            }
            return Err(format!("expected `,` or `)` in the call `{name}`"));
        }
        Ok((name, args))
    }
}

/// The calls of one block (the text between the two markers): a Python list of calls, or (the JSON variant) a list of `{"name": ..., "arguments": ...}` objects.
fn block_calls(body: &str) -> Result<Vec<(String, Vec<(String, J)>)>, String> {
    let t = body.trim();
    if t.is_empty() {
        return Err("the call list is empty".into());
    }
    // the JSON variant: `[{"name": ...}]` (the model writes it when the system prompt asks for JSON)
    if let Some(rest) = t.strip_prefix('[') {
        if rest.trim_start().starts_with('{') {
            let J::Arr(items) = J::parse(t).map_err(|e| format!("the call list is not valid JSON ({e})"))? else { return Err("the call list is not a JSON list".into()) };
            let mut out = Vec::new();
            for item in items {
                let name = item.get("name").and_then(J::as_str).ok_or("a call has no `name`")?.to_string();
                let args = match item.get("arguments").or_else(|| item.get("parameters")) {
                    None | Some(J::Null) => vec![],
                    Some(J::Obj(a)) => a.clone(),
                    Some(_) => return Err(format!("`arguments` of `{name}` must be a JSON object")),
                };
                out.push((name, args));
            }
            return Ok(out);
        }
    }
    let mut p = Py { s: t, i: 0 };
    let bracket = p.eat('[');
    let mut calls = Vec::new();
    loop {
        if bracket && calls.is_empty() && p.eat(']') {
            return Err("the call list is empty".into());
        }
        calls.push(p.call()?);
        if p.eat(',') {
            if bracket && p.eat(']') {
                break; // a trailing comma
            }
            continue;
        }
        if bracket && !p.eat(']') {
            return Err("the call list is not closed".into());
        }
        break;
    }
    if !p.at_end() {
        return Err("there is text after the call list".into());
    }
    Ok(calls)
}

fn kind_of(j: &J) -> u8 {
    match j {
        J::Str(_) => xml::STR,
        J::Num(n) if n.contains(['.', 'e', 'E']) => xml::NUM,
        J::Num(_) => xml::NUM | xml::INT,
        J::Bool(_) => xml::BOOL,
        J::Null => xml::NULL,
        J::Obj(_) => xml::OBJ,
        J::Arr(_) => xml::ARR,
    }
}

/// The arguments against the declared parameters of the tool (none declared for the tool: nothing to check): no unknown parameter, every required one given,
/// and a value of an allowed JSON type.
fn check(name: &str, args: &[(String, J)], schemas: &[xml::XmlTool]) -> Result<(), String> {
    let Some(tool) = schemas.iter().find(|t| t.name == name) else { return Ok(()) };
    for (k, v) in args {
        let Some(p) = tool.params.iter().find(|p| p.name == *k) else { return Err(format!("`{name}` has no parameter `{k}`")) };
        if p.kinds != 0 && kind_of(v) & p.kinds == 0 && !plant(6) {
            return Err(format!("the value of `{k}` in `{name}` is not of the declared type"));
        }
    }
    for p in tool.params.iter().filter(|p| p.required) {
        if !args.iter().any(|(k, _)| *k == p.name) {
            return Err(format!("`{name}` is missing the required parameter `{}`", p.name));
        }
    }
    Ok(())
}

/// Reads the generated text. No `<|tool_call_start|>`: plain text. With it, EVERY call must be valid (offered name, keyword arguments of the declared types) or
/// the whole text comes back as `content` with the error; nothing is invented. The text outside the blocks is the `content`.
pub(super) fn parse(text: &str, offered: &[String], schemas: &[xml::XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(text) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls: Vec<Call> = Vec::new();
    let mut rest = &text[first..];
    while let Some(p) = rest.find(OPEN) {
        // the text between two blocks
        let between = rest[..p].trim();
        if !between.is_empty() && !calls.is_empty() {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(between);
        }
        let after = &rest[p + OPEN.len()..];
        let Some(end) = after.find(CLOSE) else { return Outcome::invalid(text, "the call is cut off: `<|tool_call_end|>` is missing".into()) };
        let parsed = match block_calls(&after[..end]) {
            Ok(c) => c,
            Err(e) => return Outcome::invalid(text, e),
        };
        for (name, args) in parsed {
            if !offered.iter().any(|o| *o == name) {
                return Outcome::invalid(text, format!("the function `{name}` is not in `tools`"));
            }
            if let Err(e) = check(&name, &args, schemas) {
                return Outcome::invalid(text, e);
            }
            calls.push(Call { id: new_id(), name, arguments: J::Obj(args).render(Style::Compact) });
        }
        rest = &after[end + CLOSE.len()..];
    }
    let tail = rest.trim();
    if !tail.is_empty() {
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str(tail);
    }
    if plant(7) {
        calls.truncate(1); // planted: a second call is lost
    }
    Outcome { content: if content.is_empty() { None } else { Some(content) }, calls, error: None }
}

#[cfg(test)]
#[path = "lfm_tests.rs"]
mod tests;
