//! Gemma 4 tool calls (E2B, E4B, 12B; `Chat::Gemma4`): the declaration, call and result syntax of its chat template, and the reader of what the model writes.
//!
//! Prompt side (`render`, `build`): a port, byte for byte for the schema constructs it covers, of the macros `format_parameters`, `format_function_declaration`
//! and `format_argument` and of the message loop of the Jinja template of the file (`tools/fixtures/templates/gemma4.jinja`, the 12B template; recorded
//! prompts of llama.cpp b12606 in `tools/fixtures/tool-prompts/gemma4.json`). A tool whose schema uses anything the port does not cover is REFUSED, never
//! rendered in a different way than the template would (`build` returns the error and `plan` passes it to the client).
//!
//! The tokenizer has to turn the template's own markers (`<|tool>`, `<|"|>`, `<|tool_call>`, `<|turn>`, ...) into tokens while the texts of the client (a tool
//! description, an argument, a tool result) must stay plain text, so the messages of this format carry the markers as private-use placeholders (`MARKS`,
//! U+E000..U+E00A); every client text is checked to contain none of them (`plain`). Roles (internal, `parse_messages` never lets a client set them):
//! `TOOLS_SYSTEM_ROLE` = the whole text of the first system turn (the trimmed system message and the declarations); `FRAG_ROLE` = everything the template
//! writes for one assistant message of the history, turn markers included; `OPEN_ROLE` = the same for the LAST message when the prompt ends inside the
//! model turn (after a call or a result), where no generation prompt is added. User, system and developer messages stay ordinary messages.
//! Thinking (a77): the `<|think|>` line is written by the tokenizer; an earlier answer loses its stored `<think>...</think>` block here (`strip_thinking`).
//!
//! Output side (`parse`): `<|tool_call>call:NAME{key:value,...}<tool_call|>` (strings between `<|"|>` marks, bare numbers, `true`, `false`, `null`, nested
//! `{...}` and `[...]`), validated against the offered tool's schema; all-or-nothing as the other formats.

use serde_json::Value;

use crate::engine::ChatMsg;

use super::{msg, Call, Outcome, Style, Tool, J, TOOLS_SYSTEM_ROLE};

/// The first system turn is `TOOLS_SYSTEM_ROLE`; a model-turn fragment of the history is `FRAG_ROLE`; the last one, when the prompt must end right after it, `OPEN_ROLE`.
pub const FRAG_ROLE: &str = "gemma4+turn";
pub const OPEN_ROLE: &str = "gemma4+open";

const Q: char = '\u{E000}';
const TOOL: char = '\u{E001}';
const TOOL_END: char = '\u{E002}';
const CALL: char = '\u{E003}';
const CALL_END: char = '\u{E004}';
const RESP: char = '\u{E005}';
const RESP_END: char = '\u{E006}';
const TURN: char = '\u{E007}';
const TURN_END: char = '\u{E008}';
const CHAN: char = '\u{E009}';
const CHAN_END: char = '\u{E00A}';

/// The placeholders and the vocabulary tokens they stand for (the tokenizer looks the ids up by these texts).
pub const MARKS: [(char, &str); 11] = [
    (Q, "<|\"|>"),
    (TOOL, "<|tool>"),
    (TOOL_END, "<tool|>"),
    (CALL, "<|tool_call>"),
    (CALL_END, "<tool_call|>"),
    (RESP, "<|tool_response>"),
    (RESP_END, "<tool_response|>"),
    (TURN, "<|turn>"),
    (TURN_END, "<turn|>"),
    (CHAN, "<|channel>"),
    (CHAN_END, "<channel|>"),
];

/// The text the model writes for a string between its quote marks, and where a call starts.
const QUOTE: &str = "<|\"|>";
const OPEN: &str = "<|tool_call>";
const CLOSE: &str = "<tool_call|>";

const MAX_DEPTH: usize = 16;

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_TOOLS=<n>` (90..95) makes the code wrong in one known way. Compiled to `false` outside tests.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_TOOLS").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

/// The plants of the Gemma 4 thinking mode (`BURITI_PLANT_A77_G4T=<n>`, the family of `native/tokenizer.rs`); here only id 6: the `<think>` block of
/// an earlier assistant turn is sent back through this renderer. Compiled to `false` outside tests.
#[cfg(test)]
fn plant_a77_g4t(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A77_G4T").map(|v| v.trim() == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant_a77_g4t(_: u8) -> bool {
    false
}

// ------------------------------------------------------------------ the placeholders

/// A piece of a message with placeholders: plain text, or the token text of a marker.
pub enum Piece<'a> {
    Text(&'a str),
    Mark(&'static str),
}

/// Splits the content of a message of this format at its placeholders (the tokenizer writes the markers as tokens and the rest as text).
pub fn split_marks(s: &str) -> Vec<Piece<'_>> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in s.char_indices() {
        if let Some((_, name)) = MARKS.iter().find(|(m, _)| *m == c) {
            if i > start {
                out.push(Piece::Text(&s[start..i]));
            }
            out.push(Piece::Mark(*name));
            start = i + c.len_utf8();
        }
    }
    if start < s.len() {
        out.push(Piece::Text(&s[start..]));
    }
    out
}

/// Client text that goes into a message with placeholders: it must not contain a placeholder character.
fn plain<'a>(s: &'a str, what: &str) -> Result<&'a str, String> {
    if s.chars().any(|c| ('\u{E000}'..='\u{E00F}').contains(&c)) {
        return Err(format!("{what} contains a reserved private-use character (U+E000 to U+E00F), which the Gemma 4 tool format cannot carry."));
    }
    Ok(s)
}

/// What the file's chat template must contain for this port to apply (checked by the tokenizer; a template of another shape is refused, not guessed).
pub fn template_supported(tmpl: &str) -> bool {
    [
        "macro format_parameters(properties, required, filter_keys=false)",
        "macro format_function_declaration(tool_data)",
        "declaration:{{- tool_data['function']['name'] -}}{description:<|\"|>",
        "{{- '<|tool_call>call:' + function['name'] + '{' -}}",
        "{{- '}<tool_call|>' -}}",
        "{{- '<|tool_response>' -}}",
        "'{value:' + format_argument(response, escape_keys=False) + '}'",
        "{{- '<|tool>' -}}",
        "{{- '<tool|>' -}}",
        "continue_same_model_turn = (role == 'model' and ns.prev_non_tool_role == 'assistant')",
    ]
    .iter()
    .all(|f| tmpl.contains(f))
}

// ------------------------------------------------------------------ schemas

const STR: u8 = 1;
const NUM: u8 = 2;
const INT: u8 = 4;
const BOOL: u8 = 8;
const NULL: u8 = 16;
const OBJ: u8 = 32;
const ARR: u8 = 64;

fn kind_bit(t: &str) -> Option<u8> {
    match t.to_ascii_lowercase().as_str() {
        "string" => Some(STR),
        "number" => Some(NUM),
        "integer" => Some(INT),
        "boolean" => Some(BOOL),
        "null" => Some(NULL),
        "object" => Some(OBJ),
        "array" => Some(ARR),
        _ => None,
    }
}

/// What the parser needs of a JSON Schema node: the allowed types (bit set; 0 = anything, only for the items of a list with no `type`), the nullable flag,
/// the allowed strings, the schema of the list items and of the object members.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Sch {
    kinds: u8,
    nullable: bool,
    choices: Vec<String>,
    items: Option<Box<Sch>>,
    props: Vec<(String, Sch)>,
    required: Vec<String>,
}

/// An offered tool as the parser sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct G4Tool {
    pub name: String,
    params: Sch,
}

/// The schemas of the offered tools (fallible: a construct the declaration writer does not cover is an error).
pub fn schemas_of(tools: &[Tool]) -> Result<Vec<G4Tool>, String> {
    tools.iter().map(|t| build(&t.json).map(|(_, g)| g)).collect()
}

/// Keys the template never writes and that do not change what a valid call is (documentation and constraints this parser does not enforce).
const IGNORED_KEYS: &[&str] = &[
    "title", "default", "examples", "example", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "pattern", "minItems", "maxItems", "uniqueItems", "multipleOf",
    "$schema", "$comment", "deprecated", "readOnly", "writeOnly",
];
const PROP_KEYS: &[&str] = &["description", "type", "enum", "items", "nullable", "properties", "required"];

/// Every key of a schema node must be one the port covers or one that is ignored; `additionalProperties` only as `false` (the parser never accepts undeclared members).
fn check_keys(path: &str, m: &[(String, J)], allowed: &[&str]) -> Result<(), String> {
    for (k, v) in m {
        if allowed.contains(&k.as_str()) || IGNORED_KEYS.contains(&k.as_str()) {
            continue;
        }
        if k == "additionalProperties" && matches!(v, J::Bool(false)) {
            continue;
        }
        return Err(format!("`{path}` uses `{k}`, which the Gemma 4 tool format does not cover (the declaration would not be written as the template writes it)."));
    }
    Ok(())
}

/// A member name that the template writes bare: ASCII letters, digits, `_`, `-`, `.`.
fn check_key(k: &str) -> Result<(), String> {
    if k.is_empty() || !k.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
        return Err(format!("the name `{k}` is not usable in a Gemma 4 declaration (use ASCII letters, digits, `_`, `-` and `.`)."));
    }
    Ok(())
}

/// The members of a mapping in the order of the template's `dictsort` (case-insensitive by key, stable); a repeated key is an error.
fn sorted(m: &[(String, J)]) -> Result<Vec<&(String, J)>, String> {
    for (i, (k, _)) in m.iter().enumerate() {
        if m[..i].iter().any(|(o, _)| o == k) {
            return Err(format!("the key `{k}` is repeated."));
        }
    }
    let mut v: Vec<&(String, J)> = m.iter().collect();
    if !plant(90) {
        v.sort_by_key(|(k, _)| k.to_lowercase());
    }
    Ok(v)
}

fn strings(a: &[J], path: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for x in a {
        match x {
            J::Str(s) => out.push(plain(s, "a schema text")?.to_string()),
            _ => return Err(format!("`{path}`: a list that must hold text holds something else.")),
        }
    }
    Ok(out)
}

fn required_text(names: &[String]) -> String {
    let items: Vec<String> = names.iter().map(|n| format!("{Q}{n}{Q}")).collect();
    format!("required:[{}]", items.join(","))
}

/// A JSON number as the template prints it (`{{ argument }}`, a Python/nlohmann number): integers as written, simple decimals in the shortest form with `.0`
/// for a whole value; exponents and long numbers are refused (their printed form was not checked).
fn number_text(n: &str) -> Result<String, String> {
    let digits = n.bytes().filter(u8::is_ascii_digit).count();
    if n.contains(['e', 'E']) || digits > 15 {
        return Err(format!("the number `{n}` is written in a form the Gemma 4 port does not cover (an exponent or more than 15 digits)."));
    }
    if !n.contains('.') {
        return Ok(if n == "-0" { "0".to_string() } else { n.to_string() });
    }
    let f: f64 = n.parse().map_err(|_| format!("the number `{n}` is not valid."))?;
    if f != 0.0 && f.abs() < 1e-4 {
        return Err(format!("the number `{n}` is written in a form the Gemma 4 port does not cover (very small)."));
    }
    Ok(if f.fract() == 0.0 && !plant(95) { format!("{f:.1}") } else { format!("{f}") })
}

/// The macro `format_argument`: null, text between quote marks, booleans, mappings (keys sorted, quoted or bare), lists, numbers.
fn fmt_arg(out: &mut String, v: &J, escape_keys: bool, depth: usize) -> Result<(), String> {
    if depth > 24 {
        return Err("a value is nested too deep.".into());
    }
    match v {
        J::Null => out.push_str("null"),
        J::Str(s) => {
            out.push(Q);
            out.push_str(plain(s, "a text value")?);
            out.push(Q);
        }
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Num(n) => out.push_str(&number_text(n)?),
        J::Obj(m) => {
            out.push('{');
            for (n, item) in sorted(m)?.into_iter().enumerate() {
                let (k, x) = item;
                if n > 0 {
                    out.push(',');
                }
                if escape_keys {
                    out.push(Q);
                    out.push_str(plain(k, "a key")?);
                    out.push(Q);
                } else {
                    out.push_str(plain(k, "a key")?);
                }
                out.push(':');
                fmt_arg(out, x, escape_keys, depth + 1)?;
            }
            out.push('}');
        }
        J::Arr(a) => {
            out.push('[');
            for (n, x) in a.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                fmt_arg(out, x, escape_keys, depth + 1)?;
            }
            out.push(']');
        }
    }
    Ok(())
}

/// The macro `format_parameters` for a mapping of properties (writes `name:{...},name:{...}`); returns the schemas of the members.
fn format_parameters(out: &mut String, props: &[(String, J)], path: &str, depth: usize) -> Result<Vec<(String, Sch)>, String> {
    let mut res = Vec::new();
    for (n, item) in sorted(props)?.into_iter().enumerate() {
        let (k, v) = item;
        check_key(k)?;
        if n > 0 {
            out.push(',');
        }
        let (body, s) = prop(&format!("{path}.{k}"), v, depth)?;
        out.push_str(k);
        out.push_str(":{");
        out.push_str(&body);
        out.push('}');
        res.push((k.clone(), s));
    }
    Ok(res)
}

/// The inside of one property of `format_parameters` (the text between the braces) and its schema.
fn prop(path: &str, v: &J, depth: usize) -> Result<(String, Sch), String> {
    if depth > MAX_DEPTH {
        return Err(format!("`{path}` is nested too deep."));
    }
    let J::Obj(m) = v else { return Err(format!("`{path}` must be an object.")) };
    check_keys(path, m, PROP_KEYS)?;
    let mut parts: Vec<String> = Vec::new();
    let mut sch = Sch::default();
    match v.get("description") {
        None => {}
        Some(J::Str(d)) => {
            // `if value['description']`: an empty text writes nothing
            if !d.is_empty() {
                parts.push(format!("description:{Q}{}{Q}", plain(d, "a description")?));
            }
        }
        Some(_) => return Err(format!("`{path}`: `description` must be text.")),
    }
    // `value['type'] | upper`: a text is upper-cased; a list is printed as Python prints it, upper-cased (`['STRING', 'NULL']`)
    let (single, type_text): (Option<u8>, String) = match v.get("type") {
        Some(J::Str(t)) => {
            let k = kind_bit(t).ok_or_else(|| format!("`{path}`: the type `{t}` is not one of the JSON Schema types."))?;
            (Some(k), format!("{Q}{}{Q}", t.to_ascii_uppercase()))
        }
        Some(J::Arr(a)) if !a.is_empty() => {
            let mut names = Vec::new();
            for x in a {
                let J::Str(t) = x else { return Err(format!("`{path}`: `type` must be text or a list of text.")) };
                let b = kind_bit(t).ok_or_else(|| format!("`{path}`: the type `{t}` is not one of the JSON Schema types."))?;
                if b & (OBJ | ARR) != 0 {
                    return Err(format!("`{path}`: a list of types with `object` or `array` is not covered."));
                }
                sch.kinds |= b;
                names.push(format!("'{}'", t.to_ascii_uppercase()));
            }
            (None, format!("{Q}[{}]{Q}", names.join(", ")))
        }
        _ => return Err(format!("`{path}` needs a `type` (the Gemma 4 template reads it for every property).")),
    };
    if let Some(k) = single {
        sch.kinds = k;
    }
    let has = |k: &str| v.get(k).is_some();
    if single != Some(STR) && has("enum") {
        return Err(format!("`{path}`: `enum` is only covered on a string."));
    }
    if single != Some(ARR) && has("items") {
        return Err(format!("`{path}`: `items` is only covered on an array."));
    }
    if single != Some(OBJ) && (has("properties") || has("required")) {
        return Err(format!("`{path}`: `properties` and `required` are only covered on an object."));
    }
    if single == Some(STR) {
        if let Some(e) = v.get("enum") {
            match e {
                J::Arr(a) if a.is_empty() => {}
                J::Arr(a) => {
                    sch.choices = strings(a, path)?;
                    let mut t = String::from("enum:");
                    fmt_arg(&mut t, e, true, 0)?;
                    parts.push(t);
                }
                _ => return Err(format!("`{path}`: `enum` must be a list of text.")),
            }
        }
    }
    if single == Some(ARR) {
        match v.get("items") {
            None => {}
            Some(J::Obj(im)) if im.is_empty() => {}
            Some(J::Obj(im)) => {
                let (t, s) = items_body(path, im, depth + 1)?;
                parts.push(format!("items:{{{t}}}"));
                sch.items = Some(Box::new(s));
            }
            Some(_) => return Err(format!("`{path}`: `items` must be an object.")),
        }
    }
    match v.get("nullable") {
        None | Some(J::Bool(false)) => {}
        Some(J::Bool(true)) => {
            parts.push("nullable:true".to_string());
            sch.nullable = true;
        }
        Some(_) => return Err(format!("`{path}`: `nullable` must be true or false.")),
    }
    if single == Some(OBJ) {
        // the template reads an object WITHOUT `properties` by treating its other keys as properties: refused, not guessed
        let Some(J::Obj(pm)) = v.get("properties") else { return Err(format!("`{path}`: an object needs `properties` (the Gemma 4 template would read its other keys as properties).")) };
        let mut t = String::from("properties:{");
        sch.props = format_parameters(&mut t, pm, path, depth + 1)?;
        t.push('}');
        parts.push(t);
        match v.get("required") {
            None => {}
            Some(J::Arr(a)) if a.is_empty() => {}
            Some(J::Arr(a)) => {
                let names = strings(a, path)?;
                if let Some(n) = names.iter().find(|n| !sch.props.iter().any(|(k, _)| k == *n)) {
                    return Err(format!("`{path}`: the required member `{n}` is not declared."));
                }
                parts.push(required_text(&names));
                sch.required = names;
            }
            Some(_) => return Err(format!("`{path}`: `required` must be a list of text.")),
        }
    }
    parts.push(format!("type:{type_text}"));
    Ok((parts.join(","), sch))
}

/// The loop over the keys of `items` in the macro: every key written as its own kind (`properties`, `required`, `type`) or by `format_argument`.
fn items_body(path: &str, im: &[(String, J)], depth: usize) -> Result<(String, Sch), String> {
    let mut parts: Vec<String> = Vec::new();
    let mut sch = Sch::default();
    let ipath = format!("{path}.items");
    for item in sorted(im)? {
        let (k, val) = item;
        if matches!(val, J::Null) {
            return Err(format!("`{ipath}`: `{k}` is null."));
        }
        match k.as_str() {
            "properties" => {
                let J::Obj(pm) = val else { return Err(format!("`{ipath}`: `properties` must be an object.")) };
                let mut t = String::from("properties:{");
                sch.props = format_parameters(&mut t, pm, &ipath, depth + 1)?;
                t.push('}');
                parts.push(t);
            }
            "required" => {
                let J::Arr(a) = val else { return Err(format!("`{ipath}`: `required` must be a list of text.")) };
                let names = strings(a, &ipath)?;
                parts.push(required_text(&names));
                sch.required = names;
            }
            "type" => match val {
                J::Str(t) => {
                    sch.kinds = kind_bit(t).ok_or_else(|| format!("`{ipath}`: the type `{t}` is not one of the JSON Schema types."))?;
                    parts.push(format!("type:{Q}{}{Q}", t.to_ascii_uppercase()));
                }
                J::Arr(a) if !a.is_empty() => {
                    let mut names = Vec::new();
                    for x in a {
                        let J::Str(t) = x else { return Err(format!("`{ipath}`: `type` must be text or a list of text.")) };
                        let b = kind_bit(t).ok_or_else(|| format!("`{ipath}`: the type `{t}` is not one of the JSON Schema types."))?;
                        if b & (OBJ | ARR) != 0 {
                            return Err(format!("`{ipath}`: a list of types with `object` or `array` is not covered."));
                        }
                        sch.kinds |= b;
                        names.push(format!("{Q}{}{Q}", t.to_ascii_uppercase()));
                    }
                    parts.push(format!("type:[{}]", names.join(",")));
                }
                _ => return Err(format!("`{ipath}`: `type` must be text or a list of text.")),
            },
            "description" => {
                let J::Str(d) = val else { return Err(format!("`{ipath}`: `description` must be text.")) };
                parts.push(format!("description:{Q}{}{Q}", plain(d, "a description")?));
            }
            "enum" => {
                let J::Arr(a) = val else { return Err(format!("`{ipath}`: `enum` must be a list of text.")) };
                sch.choices = strings(a, &ipath)?;
                let mut t = String::from("enum:");
                fmt_arg(&mut t, val, true, 0)?;
                parts.push(t);
            }
            other => return Err(format!("`{ipath}` uses `{other}`, which the Gemma 4 tool format does not cover.")),
        }
    }
    if sch.kinds & OBJ != 0 && sch.props.is_empty() {
        return Err(format!("`{ipath}`: object items need `properties`."));
    }
    if let Some(n) = sch.required.iter().find(|n| !sch.props.iter().any(|(k, _)| k == *n)) {
        return Err(format!("`{ipath}`: the required member `{n}` is not declared."));
    }
    Ok((parts.join(","), sch))
}

/// The macro `format_function_declaration` for one tool (`{"type": "function", "function": {...}}`): the marked text of `<|tool>declaration:..<tool|>` and the schema.
pub(super) fn build(tool: &J) -> Result<(String, G4Tool), String> {
    let f = tool.get("function").ok_or("the tool has no `function` object.")?;
    let name = f.get("name").and_then(J::as_str).ok_or("the tool has no `function.name`.")?;
    check_key(name)?;
    let desc = match f.get("description") {
        Some(J::Str(d)) => d,
        _ => return Err(format!("the tool `{name}` needs a text `description`: the Gemma 4 template writes it into the declaration.")),
    };
    if let J::Obj(fm) = f {
        for (k, _) in fm {
            if !["name", "description", "parameters", "strict"].contains(&k.as_str()) {
                return Err(format!("the tool `{name}` has `{k}`, which the Gemma 4 declaration writer does not cover."));
            }
        }
    }
    let mut s = String::new();
    s.push(TOOL);
    s.push_str("declaration:");
    s.push_str(name);
    s.push_str("{description:");
    s.push(Q);
    s.push_str(plain(desc, "a tool description")?);
    s.push(Q);
    let mut params = Sch { kinds: OBJ, ..Sch::default() };
    match f.get("parameters") {
        None | Some(J::Null) => {}
        Some(p) => {
            let J::Obj(pm) = p else { return Err(format!("the tool `{name}`: `parameters` must be an object.")) };
            // an empty mapping is false in the template: no `parameters:` part
            if !pm.is_empty() {
                let path = format!("{name}.parameters");
                check_keys(&path, pm, &["type", "properties", "required", "description"])?;
                // the closing brace of `parameters:{` is written only when `type` is present
                match p.get("type") {
                    Some(J::Str(t)) if t.eq_ignore_ascii_case("object") => {}
                    _ => return Err(format!("the tool `{name}`: `parameters` needs `type: \"object\"`.")),
                }
                s.push_str(",parameters:{");
                match p.get("properties") {
                    None | Some(J::Null) => {}
                    Some(J::Obj(props)) if props.is_empty() => {}
                    Some(J::Obj(props)) => {
                        s.push_str("properties:{");
                        params.props = format_parameters(&mut s, props, &path, 0)?;
                        s.push_str("},");
                    }
                    Some(_) => return Err(format!("the tool `{name}`: `properties` must be an object.")),
                }
                match p.get("required") {
                    None | Some(J::Null) => {}
                    Some(J::Arr(a)) if a.is_empty() => {}
                    Some(J::Arr(a)) => {
                        let names = strings(a, &path)?;
                        if let Some(n) = names.iter().find(|n| !params.props.iter().any(|(k, _)| k == *n)) {
                            return Err(format!("the tool `{name}`: the required parameter `{n}` is not declared."));
                        }
                        s.push_str(&required_text(&names));
                        s.push(',');
                        params.required = names;
                    }
                    Some(_) => return Err(format!("the tool `{name}`: `required` must be a list of text.")),
                }
                s.push_str("type:");
                s.push(Q);
                s.push_str("OBJECT");
                s.push(Q);
                s.push('}');
            }
        }
    }
    s.push('}');
    s.push(TOOL_END);
    Ok((s, G4Tool { name: name.to_string(), params }))
}

// ------------------------------------------------------------------ prompt side: the message loop of the template

struct GCall {
    id: Option<String>,
    name: String,
    args: J,
}

struct GMsg {
    role: String,
    content: String,
    /// `content` is absent or null (a tool result then prints `null`, not an empty text)
    null_content: bool,
    calls: Vec<GCall>,
    call_id: Option<String>,
    name: Option<String>,
    /// `reasoning` / `reasoning_content` of an assistant message (the template writes it as a thought channel)
    thought: String,
}

fn read(messages: &Value) -> Result<Vec<GMsg>, String> {
    let arr = messages.as_array().ok_or("`messages` is missing.")?;
    let null = Value::Null;
    let mut out = Vec::new();
    for m in arr {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("").to_string();
        if !matches!(role.as_str(), "system" | "developer" | "user" | "assistant" | "tool") {
            return Err(format!("role `{role}` is not supported (use system, user, assistant or tool)."));
        }
        if m.get("tool_responses").is_some_and(|v| !v.is_null()) {
            return Err("`tool_responses` on a message is not supported (send the results as `tool` messages).".into());
        }
        let raw = m.get("content").unwrap_or(&null);
        let content = crate::openai::content_text(raw)?;
        let mut calls = Vec::new();
        if role == "assistant" {
            for c in m.get("tool_calls").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
                let f = c.get("function").ok_or("`tool_calls[].function` is missing.")?;
                let name = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or("`tool_calls[].function.name` is missing.")?;
                let bad = |e: String| format!("`arguments` of the call `{name}` must be a JSON object: {e}");
                let args = match f.get("arguments") {
                    None | Some(Value::Null) => J::Obj(vec![]),
                    Some(Value::String(s)) if s.is_empty() => J::Obj(vec![]),
                    Some(Value::String(s)) => match J::parse(s.trim()) {
                        Ok(j @ J::Obj(_)) => j,
                        Ok(_) => return Err(bad("it is another kind of value".into())),
                        Err(e) => return Err(bad(e)),
                    },
                    Some(other) => match J::parse(&other.to_string()) {
                        Ok(j @ J::Obj(_)) => j,
                        _ => return Err(bad("it is another kind of value".into())),
                    },
                };
                calls.push(GCall { id: c.get("id").and_then(Value::as_str).map(str::to_string), name: name.to_string(), args });
            }
        }
        let thought = ["reasoning", "reasoning_content"].iter().filter_map(|k| m.get(*k).and_then(Value::as_str)).find(|t| !t.is_empty()).unwrap_or("").to_string();
        out.push(GMsg {
            role,
            content,
            null_content: raw.is_null(),
            calls,
            call_id: m.get("tool_call_id").and_then(Value::as_str).map(str::to_string),
            name: m.get("name").and_then(Value::as_str).map(str::to_string),
            thought,
        });
    }
    if out.is_empty() {
        return Err("`messages` is empty.".into());
    }
    Ok(out)
}

/// The macro `strip_thinking`: every `<|channel>` up to the next `<channel|>` is dropped, then the text is trimmed (the same as `gemma4_strip_thinking` of the tokenizer).
/// a77: the program stores the reasoning of an answer inside its text as `<think>why</think>answer` (the text the tokenizer gives the two channel
/// marks in an answer), so that spelling is dropped by the same rule (`gemma4_history_answer` of the tokenizer): the template receives the reasoning
/// apart from the content and never writes it back from there. A block that never closed drops the rest. Planted 6 (`plant_a77_g4t`): it is sent back.
fn strip_thinking(text: &str) -> String {
    let spelled;
    let text = if (text.contains("<think>") || text.contains("</think>")) && !plant_a77_g4t(6) {
        spelled = text.replace("<think>", "<|channel>").replace("</think>", "<channel|>");
        spelled.as_str()
    } else {
        text
    };
    let mut result = String::new();
    for part in text.split("<channel|>") {
        match part.find("<|channel>") {
            Some(i) => result.push_str(&part[..i]),
            None => result.push_str(part),
        }
    }
    result.trim().to_string()
}

/// `key:value` of a call, the keys sorted and bare, the values by `format_argument(value, escape_keys=False)`.
fn call_args(s: &mut String, args: &J) -> Result<(), String> {
    let J::Obj(m) = args else { return Err("the arguments of a call must be an object.".into()) };
    for (n, item) in sorted(m)?.into_iter().enumerate() {
        let (k, v) = item;
        if n > 0 {
            s.push(',');
        }
        s.push_str(plain(k, "an argument name")?);
        s.push(':');
        fmt_arg(s, v, false, 0)?;
    }
    Ok(())
}

/// The macro `format_tool_response_block` for a text result (or a null one).
fn tool_response(name: &str, body: Option<&str>) -> Result<String, String> {
    let mut s = String::new();
    s.push(RESP);
    s.push_str("response:");
    s.push_str(plain(name, "a function name")?);
    s.push_str("{value:");
    match body {
        Some(b) => {
            s.push(Q);
            s.push_str(plain(b, "a tool result")?);
            s.push(Q);
        }
        None => s.push_str("null"),
    }
    s.push('}');
    s.push(RESP_END);
    Ok(s)
}

/// The history as the chat messages the tokenizer writes (see the module comment). The `<|think|>` line of a request with thinking on is not written
/// here: the tokenizer puts it at the start of the system turn (`TOOLS_SYSTEM_ROLE` included). NOT done: the open `<|channel>thought\n` the template
/// writes after a tool result when thinking is on (the prompt ends as with thinking off, and the model opens its own channel).
pub(super) fn render(messages: &Value, tools: &[Tool]) -> Result<Vec<ChatMsg>, String> {
    let msgs = read(messages)?;
    let mut decls = String::new();
    for t in tools {
        decls.push_str(&build(&t.json)?.0);
    }
    let first_sys = matches!(msgs[0].role.as_str(), "system" | "developer");
    let mut out: Vec<ChatMsg> = Vec::new();
    if !tools.is_empty() {
        // the template writes the trimmed system text and, right after it, the declarations
        let mut s = if first_sys { plain(msgs[0].content.trim(), "the system message")?.to_string() } else { String::new() };
        s.push_str(&decls);
        out.push(msg(TOOLS_SYSTEM_ROLE, s));
    } else if first_sys {
        out.push(msg(&msgs[0].role, msgs[0].content.clone()));
    }
    let rest = &msgs[if first_sys { 1 } else { 0 }..];
    let last_user = rest.iter().rposition(|m| m.role == "user");
    let mut prev_role: Option<&str> = None;
    let mut open = false;
    for (i, m) in rest.iter().enumerate() {
        match m.role.as_str() {
            // a tool message is written by the assistant message that made the call; any other one is dropped, as the template does
            "tool" => continue,
            "assistant" => {
                let mut s = String::new();
                if prev_role != Some("assistant") {
                    s.push(TURN);
                    s.push_str("model\n");
                }
                // the thought of a message after the last user message is written as a thought channel
                if !m.thought.is_empty() && last_user.map_or(true, |u| i > u) {
                    s.push(CHAN);
                    s.push_str("thought\n");
                    s.push_str(plain(&m.thought, "a reasoning text")?);
                    s.push('\n');
                    s.push(CHAN_END);
                }
                for c in &m.calls {
                    s.push(CALL);
                    s.push_str("call:");
                    s.push_str(plain(&c.name, "a function name")?);
                    s.push('{');
                    call_args(&mut s, &c.args)?;
                    s.push('}');
                    s.push(CALL_END);
                }
                let mut answered = false;
                if !m.calls.is_empty() {
                    for f in rest[i + 1..].iter().take_while(|f| f.role == "tool") {
                        // the name comes from the call with the same id (None == None counts, as in the template), else the `name` of the result, else `unknown`
                        let mut name = f.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| "unknown".to_string());
                        for c in &m.calls {
                            if c.id == f.call_id {
                                name = c.name.clone();
                            }
                        }
                        s.push_str(&tool_response(&name, if f.null_content { None } else { Some(f.content.as_str()) })?);
                        answered = true;
                    }
                }
                let captured = strip_thinking(&m.content);
                s.push_str(plain(&captured, "an assistant message")?);
                let has_content = !captured.is_empty();
                let next = rest[i + 1..].iter().find(|f| f.role != "tool").map(|f| f.role.as_str());
                let continues = !plant(91) && next == Some("assistant") && (m.calls.is_empty() || answered);
                if !m.calls.is_empty() && !answered {
                    s.push(RESP);
                } else if continues {
                } else if !(answered && !has_content && next.is_none()) {
                    s.push(TURN_END);
                    s.push('\n');
                }
                open = !m.calls.is_empty();
                out.push(msg(FRAG_ROLE, s));
            }
            _ => {
                out.push(msg(&m.role, m.content.clone()));
                open = false;
            }
        }
        prev_role = Some(m.role.as_str());
    }
    if open {
        // the prompt ends inside the model turn: no generation prompt; as llama.cpp does, a prompt that ends with the end of the turn gets `<|turn>model\n`
        if let Some(last) = out.last_mut() {
            last.role = OPEN_ROLE.to_string();
            if last.content.ends_with("\u{E008}\n") {
                last.content.push(TURN);
                last.content.push_str("model\n");
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------ output side

/// Where the first call starts.
pub(super) fn find_open(text: &str) -> Option<usize> {
    text.find(OPEN)
}

/// How many bytes at the end of `pending` could still turn into the opener (held back in a stream).
pub(super) fn partial_open_len(pending: &str) -> usize {
    let mut keep = 0;
    for n in (1..=(OPEN.len() - 1).min(pending.len())).rev() {
        let from = pending.len() - n;
        if pending.is_char_boundary(from) && OPEN.starts_with(&pending[from..]) {
            keep = n;
            break;
        }
    }
    if plant(94) {
        keep.saturating_sub(1)
    } else {
        keep
    }
}

/// Checks a parsed value against the schema of its parameter.
fn check(v: &J, s: &Sch, path: &str) -> Result<(), String> {
    if plant(92) || s.kinds == 0 {
        return Ok(());
    }
    let bad = |what: &str| -> Result<(), String> { Err(format!("`{path}` {what}")) };
    match v {
        J::Null => {
            if s.kinds & NULL != 0 || s.nullable {
                Ok(())
            } else {
                bad("must not be null")
            }
        }
        J::Str(x) => {
            if s.kinds & STR == 0 {
                return bad("must not be a string");
            }
            if !s.choices.is_empty() && !s.choices.contains(x) {
                return bad(&format!("must be one of {}", s.choices.join(", ")));
            }
            Ok(())
        }
        J::Bool(_) => {
            if s.kinds & BOOL != 0 {
                Ok(())
            } else {
                bad("must not be a boolean")
            }
        }
        J::Num(n) => {
            if s.kinds & NUM != 0 || (s.kinds & INT != 0 && !n.contains(['.', 'e', 'E'])) {
                Ok(())
            } else if s.kinds & INT != 0 {
                bad("must be an integer")
            } else {
                bad("must not be a number")
            }
        }
        J::Arr(a) => {
            if s.kinds & ARR == 0 {
                return bad("must not be a list");
            }
            if let Some(it) = &s.items {
                for (i, x) in a.iter().enumerate() {
                    check(x, it, &format!("{path}[{i}]"))?;
                }
            }
            Ok(())
        }
        J::Obj(m) => {
            if s.kinds & OBJ == 0 {
                return bad("must not be an object");
            }
            for (k, x) in m {
                match s.props.iter().find(|(n, _)| n == k) {
                    Some((_, ps)) => check(x, ps, &format!("{path}.{k}"))?,
                    None => return Err(format!("the parameter `{path}.{k}` is not declared")),
                }
            }
            if let Some(r) = s.required.iter().find(|r| !m.iter().any(|(k, _)| k == *r)) {
                return Err(format!("the required parameter `{path}.{r}` is missing"));
            }
            Ok(())
        }
    }
}

/// A cursor over the text of a call.
struct Cur<'a> {
    s: &'a str,
    i: usize,
}

impl<'a> Cur<'a> {
    fn rest(&self) -> &'a str {
        &self.s[self.i..]
    }
    fn ws(&mut self) {
        while self.rest().starts_with(|c: char| c.is_ascii_whitespace()) {
            self.i += 1;
        }
    }
    fn eat(&mut self, t: &str) -> bool {
        if self.rest().starts_with(t) {
            self.i += t.len();
            true
        } else {
            false
        }
    }
    fn cut(&self) -> &'static str {
        if self.rest().is_empty() {
            "the call is cut off"
        } else {
            "unexpected text in the call"
        }
    }
    /// A member name: bare (letters, digits, `_`, `-`, `.`) or between quote marks.
    fn key(&mut self) -> Result<String, String> {
        if self.eat(QUOTE) {
            let end = self.rest().find(QUOTE).ok_or("a key is not closed")?;
            let k = self.rest()[..end].to_string();
            self.i += end + QUOTE.len();
            if k.is_empty() {
                return Err("an empty key".into());
            }
            return Ok(k);
        }
        let r = self.rest();
        let n = r.bytes().take_while(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-' | b'.')).count();
        if n == 0 {
            return Err(self.cut().to_string());
        }
        self.i += n;
        Ok(r[..n].to_string())
    }
    fn value(&mut self, depth: usize) -> Result<J, String> {
        if depth > 24 {
            return Err("a value is nested too deep".into());
        }
        if self.eat(QUOTE) {
            let end = self.rest().find(QUOTE).ok_or("a string is not closed")?;
            let mut t = &self.rest()[..end];
            if plant(93) {
                t = t.trim();
            }
            let v = J::Str(t.to_string());
            self.i += end + QUOTE.len();
            return Ok(v);
        }
        if self.rest().starts_with('{') {
            return self.dict(depth);
        }
        if self.eat("[") {
            let mut items = Vec::new();
            self.ws();
            if self.eat("]") {
                return Ok(J::Arr(items));
            }
            loop {
                self.ws();
                items.push(self.value(depth + 1)?);
                self.ws();
                if self.eat(",") {
                    continue;
                }
                if self.eat("]") {
                    break;
                }
                return Err(self.cut().to_string());
            }
            return Ok(J::Arr(items));
        }
        let r = self.rest();
        let n = r.find(|c: char| c == ',' || c == '}' || c == ']' || c == '<' || c.is_ascii_whitespace()).unwrap_or(r.len());
        if n == 0 {
            return Err(self.cut().to_string());
        }
        let tok = &r[..n];
        self.i += n;
        match tok {
            "true" => Ok(J::Bool(true)),
            "false" => Ok(J::Bool(false)),
            "null" => Ok(J::Null),
            _ => match J::parse(tok) {
                Ok(j @ J::Num(_)) => Ok(j),
                _ => Err(format!("unexpected text `{}` where a value belongs (strings are written between <|\"|> marks)", tok.chars().take(40).collect::<String>())),
            },
        }
    }
    /// `{key:value,...}`
    fn dict(&mut self, depth: usize) -> Result<J, String> {
        if depth > 24 {
            return Err("a value is nested too deep".into());
        }
        if !self.eat("{") {
            return Err("expected `{`".into());
        }
        let mut items: Vec<(String, J)> = Vec::new();
        self.ws();
        if self.eat("}") {
            return Ok(J::Obj(items));
        }
        loop {
            self.ws();
            let k = self.key()?;
            self.ws();
            if !self.eat(":") {
                return Err(format!("expected `:` after the key `{k}`"));
            }
            self.ws();
            let v = self.value(depth + 1)?;
            if items.iter().any(|(x, _)| *x == k) {
                return Err(format!("the key `{k}` is repeated"));
            }
            items.push((k, v));
            self.ws();
            if self.eat(",") {
                continue;
            }
            if self.eat("}") {
                break;
            }
            return Err(self.cut().to_string());
        }
        Ok(J::Obj(items))
    }
}

/// One call, from `call:` on. Returns the call and the text after its closing brace.
fn one_call<'a>(body: &'a str, offered: &[String], schemas: &[G4Tool], new_id: &mut dyn FnMut() -> String) -> Result<(Call, &'a str), String> {
    let s = body.strip_prefix("call:").ok_or("the call does not start with `call:NAME{`")?;
    let br = s.find('{').ok_or("the function name is not followed by `{`")?;
    let name = &s[..br];
    if !offered.iter().any(|o| o == name) {
        return Err(format!("the function `{}` is not in `tools`", name.chars().take(80).collect::<String>()));
    }
    let tool = schemas.iter().find(|t| t.name == name).ok_or_else(|| format!("the function `{name}` has no schema"))?;
    let mut cur = Cur { s, i: br };
    let args = cur.dict(0)?;
    check(&args, &tool.params, name)?;
    Ok((Call { id: new_id(), name: name.to_string(), arguments: args.render(Style::Compact) }, &s[cur.i..]))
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

/// Reads the generated text as Gemma 4 calls. All or nothing: a call that does not validate returns the raw text with an error. A thought channel that
/// comes before the call stays in `content` as text (the thinking behaviour of the engine is not changed); a `<|tool_call>` counts wherever it stands, as
/// in llama.cpp, where a call ends an open thought.
pub(super) fn parse(text: &str, offered: &[String], schemas: &[G4Tool], new_id: &mut dyn FnMut() -> String) -> Outcome {
    let Some(first) = find_open(text) else { return Outcome::plain(text) };
    let mut content = text[..first].trim_end().to_string();
    let mut calls = Vec::new();
    let mut rest = &text[first..];
    loop {
        let body = rest.strip_prefix(OPEN).unwrap_or(rest);
        match one_call(body, offered, schemas, new_id) {
            Ok((c, after)) => {
                calls.push(c);
                // the closing marker may be missing when the model stopped right after the brace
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

// ------------------------------------------------------------------ incremental reading (A21, `incr_x.rs`)

/// Why the incremental reader cannot go on: `Need` = the text so far does not decide yet, `Fail` = this call cannot be streamed (the whole-call parser
/// then reads it at the end, or reports the error).
pub(super) enum IncErr {
    Need,
    Fail,
}

/// One step of the arguments of a call: the `{}` of an empty call (bytes used), or one finished member. `last`: the `}` of the call was read with it.
pub(super) enum IncMem {
    Close(usize),
    Member { key: String, value: J, used: usize, last: bool },
}

fn inc_tool<'a>(name: &str, schemas: &'a [G4Tool]) -> Option<&'a G4Tool> {
    schemas.iter().find(|t| t.name == name)
}

/// The head of a call after `<|tool_call>`: `call:NAME{`. Returns the name and the bytes used (the `{` included). `any_name` is a test plant.
pub(super) fn inc_head(body: &str, offered: &[String], schemas: &[G4Tool], any_name: bool) -> Result<(String, usize), IncErr> {
    let Some(s) = body.strip_prefix("call:") else {
        return Err(if "call:".starts_with(body) { IncErr::Need } else { IncErr::Fail });
    };
    let Some(br) = s.find('{') else {
        return Err(if s.len() > 128 { IncErr::Fail } else { IncErr::Need });
    };
    let name = &s[..br];
    if !any_name && !offered.iter().any(|o| o == name) {
        return Err(IncErr::Fail);
    }
    let tool = inc_tool(name, schemas).ok_or(IncErr::Fail)?;
    if tool.params.kinds != 0 && tool.params.kinds & OBJ == 0 {
        return Err(IncErr::Fail);
    }
    Ok((name.to_string(), 5 + br + 1))
}

/// The next member of the arguments (`s` starts after the `{` or after the `,` of the previous member). A member is returned only when its value is
/// complete AND the `,` or `}` after it has arrived (a bare number at the end of the text may still grow; `lenient` is a test plant that skips this),
/// and it is declared, not repeated (`allow_dup` is a test plant) and fits its schema.
pub(super) fn inc_member(s: &str, first: bool, name: &str, schemas: &[G4Tool], seen: &[String], lenient: bool, allow_dup: bool) -> Result<IncMem, IncErr> {
    let mut cur = Cur { s, i: 0 };
    cur.ws();
    if first && cur.eat("}") {
        return Ok(IncMem::Close(cur.i));
    }
    let key = cur.key().map_err(|_| IncErr::Need)?;
    cur.ws();
    if !cur.eat(":") {
        return Err(IncErr::Need);
    }
    cur.ws();
    let value = cur.value(1).map_err(|_| IncErr::Need)?;
    cur.ws();
    let last = if cur.eat(",") {
        false
    } else if cur.eat("}") {
        true
    } else if lenient && cur.rest().is_empty() {
        false
    } else {
        return Err(IncErr::Need);
    };
    if !allow_dup && seen.iter().any(|k| *k == key) {
        return Err(IncErr::Fail);
    }
    let tool = inc_tool(name, schemas).ok_or(IncErr::Fail)?;
    if tool.params.kinds != 0 {
        match tool.params.props.iter().find(|(n, _)| *n == key) {
            Some((_, ps)) => check(&value, ps, &format!("{name}.{key}")).map_err(|_| IncErr::Fail)?,
            None => return Err(IncErr::Fail),
        }
    }
    Ok(IncMem::Member { key, value, used: cur.i, last })
}

/// All the required members of the function are among `seen`.
pub(super) fn inc_required(name: &str, schemas: &[G4Tool], seen: &[String]) -> bool {
    match inc_tool(name, schemas) {
        Some(t) => t.params.kinds == 0 || t.params.required.iter().all(|r| seen.iter().any(|k| k == r)),
        None => false,
    }
}

// ------------------------------------------------------------------ tests

#[cfg(test)]
#[path = "gemma4_tests.rs"]
mod tests;
