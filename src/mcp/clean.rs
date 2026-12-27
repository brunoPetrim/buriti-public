//! What an MCP server says about itself is text written by a stranger. This file cleans it, cuts it to limits, refuses what cannot be shown honestly
//! and makes the fingerprint that notices a tool whose description or schema changed after the owner permitted it.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::plant;

/// The description of a tool, as the contract says.
pub const MAX_DESCRIPTION: usize = 1000;
/// A description inside the schema (one per parameter).
const MAX_PARAM_TEXT: usize = 300;
/// The schema of one tool, as JSON text.
pub const MAX_SCHEMA_BYTES: usize = 16 * 1024;
const MAX_SCHEMA_DEPTH: usize = 16;

/// Characters that a person does not see: controls, zero-width marks, direction overrides, variation selectors and the "tag" letters. They are used to
/// hide instructions for the model in a text that looks harmless.
fn is_hidden(c: char) -> bool {
    if c == '\n' || c == '\t' {
        return false;
    }
    c.is_control()
        || matches!(c as u32,
            0x00AD | 0x034F | 0x061C | 0x115F | 0x1160 | 0x17B4 | 0x17B5 | 0x180B..=0x180F | 0x200B..=0x200F | 0x2028..=0x202E | 0x2060..=0x206F | 0x3164
            | 0xFE00..=0xFE0F | 0xFEFF | 0xFFA0 | 0xFFF0..=0xFFFB | 0x1D173..=0x1D17A | 0xE0000..=0xE0FFF)
}

/// `s` without hidden characters and with at most `max` characters. The flag says whether something was cut off.
pub fn text(s: &str, max: usize) -> (String, bool) {
    if plant(1) {
        return (s.chars().take(max).collect(), s.chars().count() > max); // planted: hidden characters stay
    }
    let mut out = String::new();
    let mut n = 0usize;
    for c in s.chars().filter(|c| !is_hidden(*c)) {
        if n == max {
            return (out, true);
        }
        out.push(c);
        n += 1;
    }
    (out, false)
}

/// One line for a list or an error: cleaned, line breaks as spaces.
pub fn line(s: &str, max: usize) -> String {
    text(s, max).0.replace(['\n', '\t'], " ")
}

/// The name of a tool: only the characters the specification recommends, so two names never look the same and a name is safe everywhere.
pub fn good_tool_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 128 && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn clean_schema_value(v: &Value, depth: usize) -> Result<Value, &'static str> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err("schema_deep");
    }
    match v {
        Value::Object(m) => {
            let mut out = Map::new();
            for (k, x) in m {
                if k.chars().any(is_hidden) || k.len() > 256 {
                    return Err("schema_text");
                }
                // a schema that points outside itself is never fetched, so it cannot be shown or checked: the tool is left out
                if k == "$ref" && x.as_str().is_some_and(|r| !r.starts_with('#')) {
                    return Err("schema_ref");
                }
                let y = match x {
                    Value::String(s) if matches!(k.as_str(), "description" | "title" | "$comment") => Value::String(text(s, MAX_PARAM_TEXT).0),
                    other => clean_schema_value(other, depth + 1)?,
                };
                out.insert(k.clone(), y);
            }
            Ok(Value::Object(out))
        }
        Value::Array(a) => Ok(Value::Array(a.iter().map(|x| clean_schema_value(x, depth + 1)).collect::<Result<Vec<_>, _>>()?)),
        // the other strings are values the caller must send back exactly: they are kept as they are or the tool is refused
        Value::String(s) if s.chars().any(is_hidden) => Err("schema_text"),
        other => Ok(other.clone()),
    }
}

/// The input schema as it is shown and given to a model, or why the tool is left out.
pub fn schema(v: &Value) -> Result<Value, &'static str> {
    if !v.is_object() {
        return Err("schema_kind");
    }
    if serde_json::to_string(v).map(|s| s.len()).unwrap_or(usize::MAX) > MAX_SCHEMA_BYTES {
        return Err("schema_big");
    }
    clean_schema_value(v, 0)
}

/// JSON with the keys in order, so the same schema gives the same text whatever order the server wrote it in.
fn canonical(v: &Value, out: &mut String) {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&Value::String(k.clone()).to_string());
                out.push(':');
                canonical(&m[k], out);
            }
            out.push('}');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical(x, out);
            }
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of a list of parts, each with its length first, so that moving a character from one part to the next gives another hash.
pub fn hash_parts(parts: &[&[u8]]) -> String {
    let mut h = Sha256::new();
    for p in parts {
        if !plant(2) {
            h.update((p.len() as u64).to_le_bytes());
        }
        h.update(p);
    }
    hex(&h.finalize())
}

/// Fingerprint of a tool: its description and schema exactly as the server sent them (before any cut, so a change after the cut is noticed too).
pub fn fingerprint(description: &str, schema: &Value) -> String {
    let mut s = String::new();
    canonical(schema, &mut s);
    let d = if plant(3) { "" } else { description };
    hash_parts(&[d.as_bytes(), s.as_bytes()])
}

// ------------------------------------------------------------------------------------------------ x-mcp-header (Streamable HTTP, 2026-07-28)

/// The parameters that the server wants repeated in a header: the path of the value in the arguments and the name after `Mcp-Param-`.
/// `Err` = the annotation breaks a rule of the specification, which says that such a tool must be left out.
pub fn header_params(schema: &Value) -> Result<Vec<(Vec<String>, String)>, &'static str> {
    let mut out = Vec::new();
    walk(schema, &mut Vec::new(), true, &mut out)?;
    let mut seen: Vec<String> = out.iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
    seen.sort();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err("schema_header");
    }
    Ok(out)
}

fn is_token(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
}

fn walk(node: &Value, path: &mut Vec<String>, reachable: bool, out: &mut Vec<(Vec<String>, String)>) -> Result<(), &'static str> {
    match node {
        Value::Array(a) => {
            for x in a {
                walk(x, path, false, out)?;
            }
        }
        Value::Object(m) => {
            if let Some(h) = m.get("x-mcp-header") {
                let name = h.as_str().filter(|s| is_token(s)).ok_or("schema_header")?;
                let kind = m.get("type").and_then(Value::as_str).unwrap_or("");
                if !reachable || path.is_empty() || !matches!(kind, "string" | "integer" | "boolean") {
                    return Err("schema_header");
                }
                out.push((path.clone(), name.to_string()));
            }
            for (k, v) in m {
                match k.as_str() {
                    "x-mcp-header" | "enum" | "const" | "default" | "examples" => {}
                    "properties" => {
                        for (name, sub) in v.as_object().into_iter().flatten() {
                            path.push(name.clone());
                            let r = walk(sub, path, reachable, out);
                            path.pop();
                            r?;
                        }
                    }
                    _ => walk(v, path, false, out)?,
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// A value for a header: as it is when it is plain ASCII, else `=?base64?...?=` (the rule of the specification; it also stops a line break in a value
/// from adding a header).
pub fn header_value(s: &str) -> String {
    let plain = s.bytes().all(|b| (0x20..=0x7e).contains(&b) || b == b'\t') && s.trim() == s && !(s.starts_with("=?base64?") && s.ends_with("?="));
    if plain {
        s.to_string()
    } else {
        format!("=?base64?{}?=", crate::audio::b64_encode(s.as_bytes()))
    }
}

/// The `Mcp-Param-*` headers of one call.
pub fn param_headers(params: &[(Vec<String>, String)], args: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (path, name) in params {
        let mut v = Some(args);
        for p in path {
            v = v.and_then(|x| x.get(p));
        }
        let s = match v {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Bool(b)) => b.to_string(),
            Some(Value::Number(n)) => n.to_string(),
            _ => continue,
        };
        out.push((format!("Mcp-Param-{name}"), header_value(&s)));
    }
    out
}
