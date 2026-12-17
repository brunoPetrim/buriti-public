//! Tool calls of gpt-oss (Harmony): the prompt side, the output side and the checks of the call arguments.
//!
//! Prompt side (`render`): the tools are written in the developer message exactly as the chat template of the model file writes them
//! (`tools/fixtures/templates/gptoss.jinja`): a TypeScript-like `namespace functions { type NAME = (_: {...}) => any; }` block produced by
//! the macros `render_typescript_type` and `render_tool_namespace`, ported here line by line (including the whitespace the template leaves in
//! the nested object case). The history is turned into the internal roles below, which `native/gptoss/harmony.rs::render_prompt` writes with
//! the control tokens: `<|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>{args}<|call|>` for a call and
//! `<|start|>functions.NAME to=assistant<|channel|>commentary<|message|>"result"<|end|>` for a result (the content goes through `tojson`).
//! Two rules of the template are kept on purpose: only the FIRST call of an assistant message is written (the template says "we assume max 1
//! tool call per message") and the analysis of a message with a call is written only when no later assistant message answers.
//! A schema construct this port does not cover (`oneOf`, a `null` default, a number with an exponent in a default, an enum that is not a list of
//! texts, a function without `description`) is REFUSED with a clear error: it is never written differently from the template.
//!
//! Output side: the engine (`native/mod.rs::run`) hands a finished call to the caller as a marker inside the content text,
//! `U+E000 RECIPIENT \n BODY U+E001` (see `call_marker`; only when the prompt offers tools), because every API layer reads the model output as
//! text (`ToolStream`, `parse_output`). `parse` reads the markers: the recipient must be `functions.NAME` with NAME offered, the body a JSON
//! object that validates against the schema of that tool (types, `required`, `enum`, nested objects and arrays, no undeclared member).
//! All-or-nothing, like the other formats: a call that does not validate (or was cut off, a marker without its closing mark) leaves the text
//! as `content` with an error and nothing is invented.

use crate::engine::ChatMsg;

use super::{args_spaced, msg, Call, Outcome, Style, Tool, J, M};

/// Internal roles (never accepted from the API: `parse_messages` only lets the OpenAI roles through). The tokenizer arm of Harmony writes them.
/// The tools text (everything the developer message holds after the instructions); always the FIRST message when present.
pub const ROLE_TOOLS: &str = "harmony+tools";
/// An analysis message written before a call (`<|channel|>analysis`).
pub const ROLE_ANALYSIS: &str = "assistant+analysis";
/// A call of the history: `NAME\nARGS` (ARGS already written with `tojson` spacing).
pub const ROLE_CALL: &str = "assistant+call";
/// A tool result of the history: `NAME\nJSON` (JSON already the `tojson` of the content).
pub const ROLE_RESULT: &str = "functions+result";

/// Start and end of a call inside the content text the engine produces (private-use characters: the model does not write them).
pub const OPEN: char = '\u{E000}';
pub const CLOSE: char = '\u{E001}';

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>`, 80..89 are this file and the Harmony arms. Compiled to `false` outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ the schema the parser checks against

/// One offered tool: its name and the `parameters` object as the client sent it (`None` = no usable object).
#[derive(Clone, Debug, PartialEq)]
pub struct HTool {
    pub name: String,
    pub params: Option<J>,
}

pub fn schema_of(t: &Tool) -> HTool {
    let params = match t.json.get("function").and_then(|f| f.get("parameters")) {
        Some(p @ J::Obj(_)) => Some(p.clone()),
        _ => None,
    };
    HTool { name: t.name.clone(), params }
}

// ------------------------------------------------------------------ prompt side: the template macros

/// Jinja truthiness of a value (an absent key is falsy).
fn truthy(v: Option<&J>) -> bool {
    match v {
        None | Some(J::Null) => false,
        Some(J::Bool(b)) => *b,
        Some(J::Num(n)) => n.parse::<f64>().map(|x| x != 0.0).unwrap_or(true),
        Some(J::Str(s)) => !s.is_empty(),
        Some(J::Arr(a)) => !a.is_empty(),
        Some(J::Obj(m)) => !m.is_empty(),
    }
}

fn is_type(v: Option<&J>, name: &str) -> bool {
    matches!(v, Some(J::Str(s)) if s == name)
}

/// `x.required or []` as a list of names; anything but a list of texts is refused (the template would test a substring or a key).
fn required_list(v: Option<&J>) -> Result<Vec<&str>, String> {
    match v {
        None | Some(J::Null) => Ok(vec![]),
        Some(J::Arr(a)) => a.iter().map(|x| x.as_str().ok_or_else(|| "`required` must be a list of parameter names (the gpt-oss template cannot be followed otherwise).".to_string())).collect(),
        Some(other) if !truthy(Some(other)) => Ok(vec![]),
        Some(_) => Err("`required` must be a list of parameter names (the gpt-oss template cannot be followed otherwise).".into()),
    }
}

/// Whitespace the template leaves before the type of a member of a nested object: the newline and the 16 spaces between `{{- ": " }}` and
/// `{{ render_typescript_type(...) }}` (that line has no `-`).
const NESTED_GAP: &str = "\n                ";

/// The macro `render_typescript_type` of the template. `spec` is a schema; anything that is not an object reads as an object without keys (the
/// template then falls to `any`).
fn ts_type(spec: &J) -> Result<String, String> {
    let ty = spec.get("type");
    if is_type(ty, "array") {
        let mut out = match spec.get("items").filter(|i| truthy(Some(*i))) {
            Some(items) => match items.get("type") {
                Some(J::Str(t)) if t == "string" => "string[]".to_string(),
                Some(J::Str(t)) if t == "number" || t == "integer" => "number[]".to_string(),
                Some(J::Str(t)) if t == "boolean" => "boolean[]".to_string(),
                _ => {
                    let inner = ts_type(items)?;
                    // minja measures `|length` of a text in bytes
                    if inner == "object | object" || inner.len() > 50 {
                        "any[]".to_string()
                    } else {
                        format!("{inner}[]")
                    }
                }
            },
            None => "any[]".to_string(),
        };
        if truthy(spec.get("nullable")) {
            out.push_str(" | null");
        }
        return Ok(out);
    }
    if let Some(J::Arr(a)) = ty {
        if !a.is_empty() {
            // `Union[dict, list]`-style list of types: joined as they are
            let names: Result<Vec<&str>, String> = a.iter().map(|x| x.as_str().ok_or_else(|| "a `type` list must hold texts (the gpt-oss template cannot be followed otherwise).".to_string())).collect();
            return Ok(names?.join(" | "));
        }
    }
    if truthy(spec.get("oneOf")) {
        return Err("A parameter schema with `oneOf` cannot be written in the gpt-oss prompt yet (the template output depends on whitespace this port does not cover); use a plain type.".into());
    }
    if is_type(ty, "string") {
        match spec.get("enum") {
            Some(J::Arr(e)) if !e.is_empty() => {
                let names: Result<Vec<&str>, String> = e.iter().map(|x| x.as_str().ok_or_else(|| "An `enum` of a string parameter must hold texts (the gpt-oss template cannot be followed otherwise).".to_string())).collect();
                return Ok(format!("\"{}\"", names?.join("\" | \"")));
            }
            other if truthy(other) && !matches!(other, Some(J::Arr(_))) => return Err("`enum` must be a list (the gpt-oss template cannot be followed otherwise).".into()),
            _ => {}
        }
        return Ok(if truthy(spec.get("nullable")) { "string | null".to_string() } else { "string".to_string() });
    }
    if is_type(ty, "number") || is_type(ty, "integer") {
        // the template writes both as `number`
        let name = if plant(80) && is_type(ty, "integer") { "integer" } else { "number" };
        return Ok(name.to_string());
    }
    if is_type(ty, "boolean") {
        return Ok("boolean".to_string());
    }
    if is_type(ty, "object") {
        return match spec.get("properties") {
            Some(J::Obj(props)) if !props.is_empty() => {
                let required = required_list(spec.get("required"))?;
                let mut s = String::from("{\n");
                for (i, (name, ps)) in props.iter().enumerate() {
                    s.push_str(name);
                    if !required.contains(&name.as_str()) && !plant(81) {
                        s.push('?');
                    }
                    s.push_str(": ");
                    s.push_str(NESTED_GAP);
                    s.push_str(&ts_type(ps)?);
                    if i + 1 < props.len() {
                        s.push_str(", ");
                    }
                }
                s.push('}');
                Ok(s)
            }
            Some(other) if truthy(Some(other)) && !matches!(other, J::Obj(_)) => Err("`properties` must be an object (the gpt-oss template cannot be followed otherwise).".into()),
            _ => Ok("object".to_string()),
        };
    }
    Ok("any".to_string())
}

/// `x | tojson` of a default value: the number texts must be what nlohmann prints back (no exponent).
fn default_json(v: &J) -> Result<String, String> {
    fn plain(v: &J) -> bool {
        match v {
            J::Num(n) => !n.contains(|c: char| c == 'e' || c == 'E'),
            J::Arr(a) => a.iter().all(plain),
            J::Obj(m) => m.iter().all(|(_, x)| plain(x)),
            _ => true,
        }
    }
    if !plain(v) {
        return Err("A default value written with an exponent cannot be written in the gpt-oss prompt yet.".into());
    }
    Ok(v.render(Style::Spaced))
}

/// The macro `render_tool_namespace("functions", tools)` plus the `# Tools\n\n` heading the developer message adds.
pub fn tools_text(tools: &[Tool]) -> Result<String, String> {
    let mut s = String::from("# Tools\n\n## functions\n\nnamespace functions {\n\n");
    for t in tools {
        let f = t.json.get("function").ok_or_else(|| format!("tool `{}` has no `function` object.", t.name))?;
        // `"// " + tool.description`: a function without a description is refused (the template would write the text of a missing value)
        let Some(J::Str(desc)) = f.get("description") else {
            return Err(format!("The function `{}` needs a `description`: the gpt-oss chat template writes it into the prompt.", t.name));
        };
        s.push_str("// ");
        s.push_str(desc);
        s.push('\n');
        s.push_str("type ");
        s.push_str(&t.name);
        s.push_str(" = ");
        let params = f.get("parameters");
        match params.and_then(|p| p.get("properties")) {
            Some(J::Obj(props)) if !props.is_empty() => {
                let required = required_list(params.and_then(|p| p.get("required")))?;
                s.push_str("(_: {\n");
                for (name, ps) in props {
                    match ps.get("description") {
                        Some(J::Str(d)) if !d.is_empty() => {
                            s.push_str("// ");
                            s.push_str(d);
                            s.push('\n');
                        }
                        None | Some(J::Null) | Some(J::Str(_)) => {}
                        Some(_) => return Err(format!("The `description` of the parameter `{name}` of `{}` must be text.", t.name)),
                    }
                    s.push_str(name);
                    if !required.contains(&name.as_str()) && !plant(81) {
                        s.push('?');
                    }
                    s.push_str(": ");
                    s.push_str(&ts_type(ps)?);
                    match ps.get("default") {
                        None => {}
                        Some(J::Null) => return Err(format!("The parameter `{name}` of `{}` has a `null` default, which cannot be written in the gpt-oss prompt yet.", t.name)),
                        Some(d) => {
                            if truthy(ps.get("enum")) {
                                // `", // default: " + param_spec.default`: the default of an enum is text
                                let J::Str(d) = d else { return Err(format!("The default of the enum parameter `{name}` of `{}` must be text.", t.name)) };
                                s.push_str(", // default: ");
                                s.push_str(d);
                            } else {
                                s.push_str(", // default: ");
                                s.push_str(&default_json(d)?);
                            }
                        }
                    }
                    s.push_str(",\n");
                }
                s.push_str("}) => any;\n\n");
            }
            Some(other) if truthy(Some(other)) && !matches!(other, J::Obj(_)) => return Err(format!("`parameters.properties` of `{}` must be an object.", t.name)),
            _ => s.push_str("() => any;\n\n"),
        }
    }
    s.push_str("} // namespace functions");
    Ok(s)
}

/// `message.content | tojson` for a text.
fn json_text(c: &str) -> String {
    serde_json::to_string(c).unwrap_or_else(|_| "\"\"".into())
}

/// Messages -> the chat messages the Harmony arm of the tokenizer writes with control tokens (what the template would write).
pub(super) fn render(msgs: &[M], tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let mut out = Vec::new();
    if !tools.is_empty() {
        out.push(msg(ROLE_TOOLS, tools_text(tools)?));
    }
    // the template takes the FIRST message as the developer message when it is a system or developer one, and ignores later ones
    let rest = match msgs.first() {
        Some(M::Sys(s)) => {
            out.push(msg("system", s.clone()));
            &msgs[1..]
        }
        _ => msgs,
    };
    let mut last_call: Option<String> = None;
    for (i, m) in rest.iter().enumerate() {
        match m {
            M::Sys(_) => {}
            M::User(s) => out.push(msg("user", s.clone())),
            M::Asst(c, calls) => {
                if c.contains("<|channel|>analysis<|message|>") || c.contains("<|channel|>final<|message|>") {
                    return Err("An assistant message holds Harmony channel markers (`<|channel|>`) in its content; send the reasoning and the answer as plain text.".into());
                }
                let Some(call) = calls.first() else {
                    out.push(msg("assistant", c.clone()));
                    last_call = None;
                    continue;
                };
                // the analysis of a message with a call is kept only while no later assistant message without a call answers
                let future_final = !plant(82) && rest[i + 1..].iter().any(|x| matches!(x, M::Asst(_, cs) if cs.is_empty()));
                if !c.is_empty() && !future_final {
                    out.push(msg(ROLE_ANALYSIS, c.clone()));
                }
                // only the first call of a message is written (`message.tool_calls[0]`)
                out.push(msg(ROLE_CALL, format!("{}\n{}", call.name, args_spaced(&call.args, &call.name)?)));
                last_call = Some(call.name.clone());
            }
            M::Tool(c) => {
                let Some(name) = &last_call else {
                    return Err("A `tool` message needs an earlier assistant message with a tool call.".into());
                };
                let json = if plant(83) { c.clone() } else { json_text(c) };
                out.push(msg(ROLE_RESULT, format!("{name}\n{json}")));
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

/// The marker for a call the Harmony splitter finished: `header` is the channel header (`commentary to=functions.NAME <|constrain|>json`), `body`
/// the text after `<|message|>`. `None` when the header names no recipient.
pub fn call_marker(header: &str, body: &str) -> Option<String> {
    marker(header, body, true)
}

/// The same for a call the token limit cut off: no closing mark, so `parse` refuses it.
pub fn cut_marker(header: &str, body: &str) -> String {
    marker(header, body, false).unwrap_or_default()
}

fn marker(header: &str, body: &str, closed: bool) -> Option<String> {
    let rec = header.split_whitespace().find_map(|w| w.strip_prefix("to="))?;
    let rec = rec.split('<').next().unwrap_or(rec); // `to=functions.f<|constrain|>json` written without a space
    let mut s = format!("{OPEN}{rec}\n{body}");
    if closed {
        s.push(CLOSE);
    }
    Some(s)
}

/// The text with every marker written as plain words (`to=functions.f {"a":1}`): what `content` carries when a call is refused, and what the
/// streaming filter sends for the part that was held back.
pub fn readable(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(p) = rest.find(OPEN) {
        out.push_str(&rest[..p]);
        let after = &rest[p + OPEN.len_utf8()..];
        let (seg, next) = match after.find(CLOSE) {
            Some(e) => (&after[..e], &after[e + CLOSE.len_utf8()..]),
            None => (after, ""),
        };
        let (rec, body) = seg.split_once('\n').unwrap_or((seg, ""));
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!("to={rec} json {body}"));
        rest = next;
    }
    out.push_str(rest);
    out
}

fn is_kind(v: &J, kind: &str) -> bool {
    match (kind, v) {
        ("string", J::Str(_)) | ("boolean", J::Bool(_)) | ("null", J::Null) | ("object", J::Obj(_)) | ("array", J::Arr(_)) | ("number", J::Num(_)) => true,
        ("integer", J::Num(n)) => n.parse::<f64>().map(|x| x.is_finite() && x.fract() == 0.0).unwrap_or(false),
        _ => false,
    }
}

/// Checks a value against a (sub)schema: type, `enum`, `required`, members of objects with declared `properties` (an undeclared one is refused
/// unless `additionalProperties` is true or a schema), items of arrays. `anyOf` and friends are not checked (the prompt shows `any` for them).
fn check(v: &J, schema: &J, path: &str) -> Result<(), String> {
    let J::Obj(_) = schema else { return Ok(()) };
    if matches!(v, J::Null) && truthy(schema.get("nullable")) {
        return Ok(());
    }
    let kinds: Vec<&str> = match schema.get("type") {
        Some(J::Str(s)) => vec![s.as_str()],
        Some(J::Arr(a)) => a.iter().filter_map(J::as_str).collect(),
        _ => vec![],
    };
    let known = ["string", "number", "integer", "boolean", "null", "object", "array"];
    let typed: Vec<&str> = kinds.iter().copied().filter(|k| known.contains(k)).collect();
    if !typed.is_empty() && !typed.iter().any(|k| is_kind(v, k)) {
        return Err(format!("{path} must be of type {}", typed.join(" or ")));
    }
    if let Some(J::Arr(e)) = schema.get("enum") {
        if !e.is_empty() && !e.contains(v) {
            return Err(format!("{path} is not one of the allowed values"));
        }
    }
    match v {
        J::Obj(m) => {
            for (i, (k, _)) in m.iter().enumerate() {
                if m[..i].iter().any(|(k2, _)| k2 == k) {
                    return Err(format!("{path} repeats the member `{k}`"));
                }
            }
            if let Some(J::Arr(r)) = schema.get("required") {
                for n in r.iter().filter_map(J::as_str) {
                    if !m.iter().any(|(k, _)| k == n) {
                        return Err(format!("{path} lacks the required member `{n}`"));
                    }
                }
            }
            if let Some(J::Obj(props)) = schema.get("properties") {
                if !props.is_empty() {
                    let open = truthy(schema.get("additionalProperties"));
                    for (k, x) in m {
                        match props.iter().find(|(n, _)| n == k) {
                            Some((_, ps)) => check(x, ps, &format!("{path}.{k}"))?,
                            None if open => {}
                            None => return Err(format!("{path} has the undeclared member `{k}`")),
                        }
                    }
                }
            }
        }
        J::Arr(a) => {
            if let Some(items @ J::Obj(_)) = schema.get("items") {
                for (i, x) in a.iter().enumerate() {
                    check(x, items, &format!("{path}[{i}]"))?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// The arguments of a call against the tool's `parameters`: a tool the prompt showed as `() => any` (no declared properties) takes no members.
fn validate(name: &str, args: &J, tool: Option<&HTool>) -> Result<(), String> {
    let params = tool.and_then(|t| t.params.as_ref());
    let has_props = matches!(params.and_then(|p| p.get("properties")), Some(J::Obj(p)) if !p.is_empty());
    if !has_props {
        return match args {
            J::Obj(m) if m.is_empty() => Ok(()),
            _ => Err(format!("`{name}` takes no arguments")),
        };
    }
    match params {
        Some(p) => check(args, p, &format!("the arguments of `{name}`")),
        None => Ok(()), // unreachable: `has_props` implies a schema
    }
}

fn one_call(seg: &str, offered: &[String], schemas: &[HTool], new_id: &mut dyn FnMut() -> String) -> Result<Call, String> {
    let (rec, body) = seg.split_once('\n').ok_or("the call has no arguments")?;
    let rec = rec.trim();
    let Some(name) = rec.strip_prefix("functions.") else {
        return Err(format!("the model addressed `{rec}`, which is not a function of `tools`"));
    };
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{name}` is not in `tools`"));
    }
    let args = J::parse(body.trim()).map_err(|e| format!("the arguments of `{name}` are not valid JSON ({e})"))?;
    if !matches!(args, J::Obj(_)) {
        return Err(format!("the arguments of `{name}` must be a JSON object"));
    }
    if !plant(84) {
        validate(name, &args, schemas.iter().find(|t| t.name == name))?;
    }
    Ok(Call { id: new_id(), name: name.to_string(), arguments: args.render(Style::Compact) })
}

/// Reads the content text the engine produced for a gpt-oss answer as `tool_calls`. Only names of `offered` are accepted.
pub fn parse(text: &str, offered: &[String], schemas: &[HTool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = text.find(OPEN) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    while let Some(p) = rest.find(OPEN) {
        let between = rest[..p].trim();
        if !between.is_empty() {
            if !content.is_empty() {
                content.push('\n');
            }
            content.push_str(between);
        }
        let after = &rest[p + OPEN.len_utf8()..];
        let (seg, next) = match after.find(CLOSE) {
            Some(e) => (&after[..e], &after[e + CLOSE.len_utf8()..]),
            None if plant(85) => (after, ""),
            None => return Outcome::invalid(&readable(text), "the call was cut off before its end (token limit or stop text)".into()),
        };
        match one_call(seg, offered, schemas, new_id) {
            Ok(c) => calls.push(c),
            Err(e) => return Outcome::invalid(&readable(text), e),
        }
        rest = next;
    }
    let tail = rest.trim();
    if !tail.is_empty() {
        if !content.is_empty() {
            content.push('\n');
        }
        content.push_str(tail);
    }
    Outcome { content: if content.is_empty() { None } else { Some(content) }, calls, error: None }
}
