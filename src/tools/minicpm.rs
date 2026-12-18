//! Tool calls of MiniCPM5 (chat family `Chat::MiniCpm5`, the 2.6B/2B template with `<tool_sep>`): the format
//! `<function name="NAME"><param name="KEY">VALUE</param></function>`.
//!
//! Prompt side (`render`): written from the real template (`tools/fixtures/templates/minicpm5.jinja`) and checked against the six
//! llama.cpp b12606 renderings in `tools/fixtures/tool-prompts/minicpm5.json`:
//! - tools on: ONE system block = the client system text + "\n\n" + the tool text, or the tool text alone; when the client system text contains
//!   `<tool_def_sep>` the tool text REPLACES that marker instead (no "\n\n" is added);
//! - an assistant turn with calls: the content up to the first `<tool_sep>` (the Jinja `set` inside its `for` loop does not leak out, so the
//!   calls are never spliced in at the markers and the text after the first marker is dropped), then every call, each preceded by "\n" except
//!   the first one when the content is empty; the think block of the turn is written by the tokenizer arm, as for any assistant turn;
//! - consecutive `tool` messages are ONE user turn of `<tool_response>` blocks joined by "\n".
//!
//! Values (`{{ param_value }}` of the template): a string containing `<`, `&` or a newline is wrapped in `<![CDATA[..]]>` (a `]]>` inside it is NOT
//! escaped by the template, so such a value does not round-trip unambiguously); any other string is written as it is; numbers as the text the client
//! sent; the other kinds as llama.cpp b12606 prints them (evidence: the `argument_types` case): `null` prints nothing, a list prints its elements
//! one after the other with no separator (`["A","B"]` -> `AB`), an object prints nothing. A bare boolean is printed `True`/`False` (Python style,
//! like the `string` filter of that engine): NOT covered by the fixture.
//!
//! Output side (`parse`): like `xml::parse` (all or nothing: unknown function, undeclared or repeated parameter, missing required parameter, wrong
//! value type or a call cut by the token limit return the raw text with an error; nothing is invented). A value is the text up to `</param>`; when
//! it starts with `<![CDATA[` it runs to the first `]]>` that is followed (after optional spaces) by `</param>`, and the wrapper is removed. Types come
//! from the schema of the offered tool: string-only = the text as written; otherwise JSON of an allowed type (arrays and objects are JSON); the
//! Python spellings `True`/`False`/`None` are accepted where the schema allows a boolean/null; an empty value is `null` where only null is allowed
//! besides non-strings; a Python-style list or dict (single quotes) is NOT accepted (an error unless the schema allows a string).

use crate::engine::ChatMsg;

use super::xml::{XmlParam, XmlTool};
use super::{msg, Call, Outcome, Style, Tool, J, M};

const SEP: &str = "<tool_def_sep>";
const OPEN: &str = "<function name=\"";
const PARAM_OPEN: &str = "<param name=\"";
const CDATA_OPEN: &str = "<![CDATA[";
const TOOLS_HEAD: &str = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>` makes the code wrong in one known way. Compiled to `false`
/// outside tests. 30: `<tool_def_sep>` ignored; 31: no newline between calls; 32: `&` does not trigger CDATA; 33: the parser keeps the CDATA
/// wrapper; 34: the streaming filter holds back one byte too few of a partial opener.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ prompt side

/// How the template prints `{{ param_value }}` for a value that is not a string (see the module text).
fn print_value(v: &J) -> String {
    match v {
        J::Str(s) => s.clone(),
        J::Num(n) => n.clone(),
        J::Bool(true) => "True".to_string(),
        J::Bool(false) => "False".to_string(),
        J::Null => String::new(),
        J::Arr(a) => a.iter().map(print_value).collect::<String>(),
        J::Obj(_) => String::new(),
    }
}

fn value_text(v: &J) -> String {
    match v {
        J::Str(s) if s.contains('<') || (s.contains('&') && !plant(32)) || s.contains('\n') => format!("{CDATA_OPEN}{s}]]>"),
        other => print_value(other),
    }
}

/// The text of one call of the history, as the template writes it.
fn call_text(name: &str, args: &str) -> Result<String, String> {
    let a = args.trim();
    let obj = if a.is_empty() { J::Obj(vec![]) } else { J::parse(a).map_err(|e| format!("`arguments` of the call `{name}` is not valid JSON: {e}"))? };
    let J::Obj(items) = obj else { return Err(format!("`arguments` of the call `{name}` must be a JSON object.")) };
    let mut s = format!("<function name=\"{name}\">");
    for (k, v) in &items {
        s.push_str(&format!("<param name=\"{k}\">{}</param>", value_text(v)));
    }
    s.push_str("</function>");
    Ok(s)
}

fn tool_definitions(tools: &[Tool]) -> String {
    let mut s = String::from(TOOLS_HEAD);
    for t in tools {
        s.push('\n');
        s.push_str(&t.json.render(Style::Spaced));
    }
    s.push_str(TOOLS_TAIL);
    s
}

/// Messages -> the chat messages the tokenizer wraps in its turn tags (`Chat::MiniCpm5` arm of `chat_prompt_think`).
pub(super) fn render(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    let mut first = 0usize; // messages consumed by the system block
    if !tools.is_empty() {
        let defs = tool_definitions(tools);
        let text = match msgs.first() {
            Some(M::Sys(s)) => {
                first = 1;
                if s.contains(SEP) && !plant(30) {
                    s.replace(SEP, &defs)
                } else {
                    format!("{s}\n\n{defs}")
                }
            }
            _ => defs,
        };
        out.push(msg("system", text));
    }
    let rest = &msgs[first..];
    let mut i = 0;
    while i < rest.len() {
        match &rest[i] {
            M::Sys(s) => out.push(msg("system", s.clone())),
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) if calls.is_empty() => out.push(msg("assistant", c.clone())),
            M::Asst(c, calls) => {
                // the template takes the think block off first (what follows the LAST `</think>`, leading newlines dropped), then cuts at `<tool_sep>`
                let (head, post) = match c.rfind("</think>") {
                    Some(e) => (&c[..e + "</think>".len()], c[e + "</think>".len()..].trim_start_matches('\n')),
                    None => ("", c.as_str()),
                };
                let cut = post.split("<tool_sep>").next().unwrap_or("");
                let mut s = format!("{head}{cut}");
                for (n, call) in calls.iter().enumerate() {
                    if (n > 0 || !cut.is_empty()) && !plant(31) {
                        s.push('\n');
                    }
                    s.push_str(&call_text(&call.name, &call.args)?);
                }
                out.push(msg("assistant", s));
            }
            M::Tool(_) => {
                // consecutive tool messages form ONE user turn
                let mut s = String::new();
                while let Some(M::Tool(c)) = rest.get(i) {
                    if !s.is_empty() {
                        s.push('\n');
                    }
                    s.push_str(&format!("<tool_response>\n{c}\n</tool_response>"));
                    i += 1;
                }
                out.push(msg("user", s));
                continue;
            }
        }
        i += 1;
    }
    Ok(out)
}

// ------------------------------------------------------------------ schemas (bit sets of `xml::XmlParam::kinds`, same meaning)

const STR: u8 = 1;
const NUM: u8 = 2;
const INT: u8 = 4;
const BOOL: u8 = 8;
const NULL: u8 = 16;
const OBJ: u8 = 32;
const ARR: u8 = 64;
const ALL: u8 = STR | NUM | INT | BOOL | NULL | OBJ | ARR;

fn is_int(n: &str) -> bool {
    !n.contains(['.', 'e', 'E'])
}

fn kind_ok(j: &J, mask: u8) -> bool {
    match j {
        J::Obj(_) => mask & OBJ != 0,
        J::Arr(_) => mask & ARR != 0,
        J::Bool(_) => mask & BOOL != 0,
        J::Null => mask & NULL != 0,
        J::Num(n) => mask & NUM != 0 || (mask & INT != 0 && is_int(n)),
        // a JSON string literal is never taken as JSON: the text (quotes included) stays a string
        J::Str(_) => false,
    }
}

fn kinds_text(mask: u8) -> String {
    let names = [(STR, "string"), (NUM, "number"), (INT, "integer"), (BOOL, "boolean"), (NULL, "null"), (OBJ, "object"), (ARR, "array")];
    names.iter().filter(|(b, _)| mask & b != 0).map(|(_, n)| *n).collect::<Vec<_>>().join(" or ")
}

/// The value of one parameter by its declared type (see the module text).
pub(super) fn typed(raw: &str, p: &XmlParam) -> Result<J, String> {
    if p.kinds == STR {
        return Ok(J::Str(raw.to_string()));
    }
    let mask = if p.kinds == 0 { ALL } else { p.kinds };
    let t = raw.trim();
    if t.is_empty() && mask & NULL != 0 && mask & STR == 0 {
        return Ok(J::Null);
    }
    match t {
        "True" if mask & BOOL != 0 => return Ok(J::Bool(true)),
        "False" if mask & BOOL != 0 => return Ok(J::Bool(false)),
        "None" if mask & NULL != 0 => return Ok(J::Null),
        _ => {}
    }
    if let Ok(j) = J::parse(t) {
        if kind_ok(&j, mask) {
            return Ok(j);
        }
    }
    if mask & STR != 0 {
        return Ok(J::Str(raw.to_string()));
    }
    Err(format!("the value of `{}` is not a valid {}", p.name, kinds_text(mask)))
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
    if plant(34) {
        keep.saturating_sub(1)
    } else {
        keep
    }
}

/// Splits a value from what follows it. Returns the value (CDATA wrapper removed) and the text after `</param>`.
fn split_value(v: &str) -> Option<(&str, &str)> {
    let t = v.trim_start();
    let cdata = if plant(33) { None } else { t.strip_prefix(CDATA_OPEN) };
    match cdata {
        Some(body) => {
            let mut from = 0;
            while let Some(i) = body[from..].find("]]>") {
                let at = from + i;
                if let Some(next) = body[at + 3..].trim_start().strip_prefix("</param>") {
                    return Some((&body[..at], next));
                }
                from = at + 1;
            }
            None
        }
        None => {
            let i = v.find("</param>")?;
            Some((&v[..i], &v[i + "</param>".len()..]))
        }
    }
}

/// One call, from `<function name="` on. Returns the call and the text after `</function>`.
fn one_call<'a>(body: &'a str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    let s = body.strip_prefix(OPEN).ok_or("the call does not start with `<function name=\"NAME\">`")?;
    let q = s.find('"').ok_or("the function name is not closed")?;
    let name = &s[..q];
    let mut rest = s[q + 1..].strip_prefix('>').ok_or("the function tag is not closed with `>`")?;
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let schema = schemas.iter().find(|t| t.name == name);
    let mut args: Vec<(String, J)> = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(r) = rest.strip_prefix("</function>") {
            rest = r;
            break;
        }
        let Some(r) = rest.strip_prefix(PARAM_OPEN) else {
            return Err(if rest.is_empty() { "the call is cut off before `</function>`" } else { "unexpected text inside the call" }.into());
        };
        let q = r.find('"').ok_or("the parameter name is not closed")?;
        let pname = &r[..q];
        if pname.is_empty() || pname.contains(|c: char| c == '<' || c == '>' || c.is_whitespace()) {
            return Err("invalid parameter name".into());
        }
        let v = r[q + 1..].strip_prefix('>').ok_or("the parameter tag is not closed with `>`")?;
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

/// Reads the generated text as MiniCPM5 calls. All or nothing: any call that does not validate returns the raw text with an error.
pub(super) fn parse(text: &str, offered: &[String], schemas: &[XmlTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(text) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    loop {
        match one_call(rest, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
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
#[path = "minicpm_tests.rs"]
mod tests;
