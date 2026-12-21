//! `tool_choice` "required" or a named function for the last four call formats that were refused (A24, item 14): Harmony (gpt-oss), Gemma 4,
//! MiniCPM5 and Laguna. The sibling of `forced_more.rs` and `xml_forced.rs`.
//!
//! The parser of each format is the oracle: every text a grammar here accepts is read back by the matching `parse` as the call it describes
//! (the tests walk the grammars and read the walks back).
//!
//! - **Harmony** (`Fmt::Harmony`): `<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>ARGS`, ONE call. The three control tokens
//!   are written as literals (the trie lets a grammar produce a token whose bytes are exactly one of `markers()`); the closing `<|call|>` is NOT in
//!   the grammar: it is a stop token of the model, and when the grammar is complete only the stop tokens are allowed (`Constraint::mask`), so the
//!   engine closes the call the way it does for a free call (`native/mod.rs`). `ARGS` is the JSON grammar of the schema (`Conv::arguments`). The
//!   parser (`harmony::parse`) accepts only `{}` for a function with no declared properties, so such a schema is written as "no arguments".
//! - **Gemma 4** (`Fmt::Gemma4`): `<|tool_call>call:NAME{key:VALUE,...}<tool_call|>`, calls one after the other. Strings are written between the
//!   quote marks `<|"|>`, numbers bare, `true`/`false`/`null`, `[..]` and `{key:value,..}` without spaces, members in the order of the template
//!   (`dictsort`: case-insensitive by name), a required member mandatory and an optional one omittable; the types, `enum`, `nullable`, `items`,
//!   nested `properties` and `required` of the schema as `gemma4::check` reads them; a node without `type` is "any value" (the parser checks nothing there).
//! - **MiniCPM5** (`Fmt::MiniCpm`): `<function name="NAME"><param name="KEY">VALUE</param>...</function>`, calls separated by a newline. A string
//!   is written as it is when it holds no `<`, `&` or newline (the template wraps those in CDATA) or as `<![CDATA[..]]>`; the other types are JSON.
//! - **Laguna** (`Fmt::Laguna`, `ToolFormat::GlmXml`): `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>`, calls with nothing
//!   between them. A string is the text up to `</arg_value>` (never inside it); the other types are JSON.
//!
//! In the two XML-like formats a JSON value (an array, an object, a number) is written with `<` forbidden raw inside its strings (`Conv::with_forbidden`),
//! so a string can never carry the closing tag of the value (it can still write `<`). Choices, none silent: a schema keyword that cannot be enforced
//! is REFUSED (`jsonschema::UNSUPPORTED` plus `$ref`, `anyOf`, `oneOf` as the schema of a parameter), an enum text the parser would read differently is
//! refused, a name that cannot be written is refused.
//!
//! NOT covered (no real model was run): that the model's tokenizer has the control tokens listed in `markers()` as tokens whose text is exactly those bytes
//! (a vocabulary that marks them "control" without text would make the grammar unusable: then the request would end empty, never invalid), and the quality of
//! the calls a real model writes under these grammars.

use serde_json::Value;

use crate::grammar::{Builder, ByteSet, Grammar, Sym};
use crate::jsonschema::{Conv, UNSUPPORTED};

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_A24_FORCEREST=<n>`. Compiled to `false` outside tests.
/// 1: free text may hold its terminator; 2: Harmony header without `<|constrain|>json`; 3: Harmony writes the name of the first function for every
/// alternative; 4: Gemma 4 ignores `required`; 5: Gemma 4 enum members without quote marks; 6: Gemma 4 integer accepts a fraction; 7: the XML-like formats
/// ignore `required`; 8: Laguna without `</tool_call>`; 9: MiniCPM CDATA body may hold `]]>`; 10: MiniCPM without `</function>`; 11: Gemma 4 ignores
/// `nullable`; 12: the JSON strings of the XML-like formats may hold `<`; 13: the marker list forgets `<|constrain|>`; 14: `max_calls` ignored (always the cap);
/// 15: Gemma 4 members in plain byte order instead of the template order.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A24_FORCEREST").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fmt {
    Harmony,
    Gemma4,
    MiniCpm,
    Laguna,
}

const H_CHANNEL: &str = "<|channel|>";
const H_CONSTRAIN: &str = "<|constrain|>";
const H_MESSAGE: &str = "<|message|>";
const G_OPEN: &str = "<|tool_call>";
const G_CLOSE: &str = "<tool_call|>";
const G_QUOTE: &str = "<|\"|>";
const L_KEY_OPEN: &str = "<arg_key>";
const L_KEY_CLOSE: &str = "</arg_key>";
const L_VAL_OPEN: &str = "<arg_value>";
const L_VAL_CLOSE: &str = "</arg_value>";
const M_FUNCTION_CLOSE: &str = "</function>";
const M_PARAM_CLOSE: &str = "</param>";

/// Every text of a token that the grammars of this file write and that may be a special token of the model (`native::Loaded::trie` lets the token whose
/// bytes are exactly one of these be produced inside a grammar).
pub(crate) fn markers() -> Vec<&'static str> {
    let mut v = vec![H_CHANNEL, H_MESSAGE, G_OPEN, G_CLOSE, G_QUOTE, L_KEY_OPEN, L_KEY_CLOSE, L_VAL_OPEN, L_VAL_CLOSE, M_FUNCTION_CLOSE, M_PARAM_CLOSE];
    if !plant(13) {
        v.push(H_CONSTRAIN);
    }
    v
}

/// True when `bytes` are exactly one of `markers()`.
pub(crate) fn is_marker(bytes: &[u8]) -> bool {
    markers().iter().any(|m| m.as_bytes() == bytes)
}

fn rule(r: u32) -> Sym {
    Sym::Rule(r)
}

/// Any text without NUL that does not contain `term`; the rule may also be empty. A deterministic automaton (KMP): the state is how many bytes of `term`
/// the text written so far ends with; the byte that would complete `term` is the only one that is not allowed.
pub(crate) fn free_text_until(b: &mut Builder, term: &[u8]) -> u32 {
    if plant(1) {
        return b.star(vec![vec![Sym::Set(ByteSet::range(1, 255))]]);
    }
    let n = term.len();
    let states: Vec<u32> = (0..n).map(|_| b.rule()).collect();
    for k in 0..n {
        let mut sets = vec![ByteSet::empty(); n];
        for c in 1..=255u8 {
            let mut s: Vec<u8> = term[..k].to_vec();
            s.push(c);
            let mut p = s.len().min(n);
            while p > 0 && !s.ends_with(&term[..p]) {
                p -= 1;
            }
            if p < n {
                sets[p].insert(c);
            }
        }
        for (p, set) in sets.iter().enumerate() {
            if !set.is_empty() {
                b.alt(states[k], vec![Sym::Set(*set), rule(states[p])]);
            }
        }
        b.alt(states[k], Vec::new());
    }
    states[0]
}

/// A function name the call formats can write (the same characters the other forced formats accept).
fn check_name(name: &str) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
        return Err(format!("function {name:?}: the name cannot be written in this call format"));
    }
    Ok(())
}

/// A parameter or member name written bare (letters, digits, `_`, `-`, `.`).
fn bare_name(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// What cannot be enforced by these grammars: refused, never relaxed.
fn refuse_keywords(m: &serde_json::Map<String, Value>, extra: &[&str]) -> Result<(), String> {
    if let Some(k) = m.keys().find(|k| UNSUPPORTED.contains(&k.as_str()) || extra.contains(&k.as_str())) {
        return Err(format!("the keyword '{k}' is not supported by constrained generation yet (it cannot be enforced)"));
    }
    Ok(())
}

/// `type` of a schema node as lowercase names (`None` = no `type`).
fn type_names(m: &serde_json::Map<String, Value>) -> Result<Option<Vec<String>>, String> {
    match m.get("type") {
        None => Ok(None),
        Some(Value::String(t)) => Ok(Some(vec![t.to_ascii_lowercase()])),
        Some(Value::Array(ts)) => {
            if ts.is_empty() {
                return Err("empty 'type'".into());
            }
            let v: Result<Vec<String>, &str> = ts.iter().map(|t| t.as_str().map(str::to_ascii_lowercase).ok_or("the items of 'type' must be strings")).collect();
            Ok(Some(v?))
        }
        Some(_) => Err("'type' must be a string or a list of strings".into()),
    }
}

/// The calls of a forced answer: one to `max_calls` calls of the given functions (`Value::Null` or a schema without properties = no arguments).
pub(crate) fn grammar_for_calls(fmt: Fmt, calls: &[(&str, &Value)], max_calls: usize) -> Result<Grammar, String> {
    if calls.is_empty() {
        return Err("there is no function to call".into());
    }
    let max_calls = if fmt == Fmt::Harmony {
        1 // the template of gpt-oss writes one call per message, and `<|call|>` ends the generation
    } else if plant(14) {
        crate::forced::MAX_CALLS
    } else {
        max_calls.clamp(1, crate::forced::MAX_CALLS)
    };
    match fmt {
        Fmt::Harmony => harmony(calls),
        Fmt::Gemma4 => gemma4(calls, max_calls),
        Fmt::MiniCpm | Fmt::Laguna => kv_xml(fmt, calls, max_calls),
    }
}

// ------------------------------------------------------------------ Harmony

fn harmony(calls: &[(&str, &Value)]) -> Result<Grammar, String> {
    let dummy = Value::Null;
    let mut c = Conv::new(&dummy);
    let mut alts = Vec::new();
    for &(name, schema) in calls {
        check_name(name)?;
        // the parser takes no member for a function whose prompt line is `() => any`: no declared (non-empty) `properties`
        let has_props = matches!(schema.get("properties"), Some(Value::Object(p)) if !p.is_empty());
        // the schema is checked as it is (a `parameters` that is not an object is refused); then the arguments are written
        let checked = c.arguments(schema).map_err(|e| format!("function `{name}`: {e}"))?;
        let args = if has_props { checked } else { c.arguments(&dummy).map_err(|e| format!("function `{name}`: {e}"))? };
        let written = if plant(3) { calls[0].0 } else { name };
        let mut seq = Builder::lit(&format!("{H_CHANNEL}commentary to=functions.{written} "));
        if !plant(2) {
            seq.extend(Builder::lit(&format!("{H_CONSTRAIN}json")));
        }
        seq.extend(Builder::lit(H_MESSAGE));
        seq.push(rule(args));
        alts.push(seq);
    }
    let root = c.b.rule_of(alts);
    c.b.build(root)
}

// ------------------------------------------------------------------ Gemma 4

struct G4 {
    b: Builder,
    strv: u32,
    num: u32,
    int: u32,
    boolv: u32,
    nullv: u32,
    any: u32,
}

impl G4 {
    fn new() -> G4 {
        let mut b = Builder::new();
        let text = free_text_until(&mut b, G_QUOTE.as_bytes());
        let mut s = Builder::lit(G_QUOTE);
        s.push(rule(text));
        s.extend(Builder::lit(G_QUOTE));
        let strv = b.rule_of(vec![s]);

        let digit = Sym::Set(ByteSet::range(b'0', b'9'));
        let digits = b.star(vec![vec![digit]]);
        let minus = b.opt(Builder::lit("-"));
        let body = b.rule_of(vec![vec![Sym::Set(ByteSet::single(b'0'))], vec![Sym::Set(ByteSet::range(b'1', b'9')), rule(digits)]]);
        let int_rule = b.rule_of(vec![vec![rule(minus), rule(body)]]);
        let frac = b.opt(vec![Sym::Set(ByteSet::single(b'.')), digit, rule(digits)]);
        let num = b.rule_of(vec![vec![rule(int_rule), rule(frac)]]);
        let int = if plant(6) { num } else { int_rule };
        let boolv = b.rule_of(vec![Builder::lit("true"), Builder::lit("false")]);
        let nullv = b.rule_of(vec![Builder::lit("null")]);

        // any value: what the parser reads where the schema says nothing
        let any = b.rule();
        let keychar = Sym::Set(ByteSet::range(b'a', b'z').union(ByteSet::range(b'A', b'Z')).union(ByteSet::range(b'0', b'9')).union(ByteSet::of(b"_-.")));
        let keystar = b.star(vec![vec![keychar]]);
        let key = b.rule_of(vec![vec![keychar, rule(keystar)]]);
        let mut kv = vec![rule(key)];
        kv.extend(Builder::lit(":"));
        kv.push(rule(any));
        let mut more_kv = Builder::lit(",");
        more_kv.extend(kv.clone());
        let more_kvs = b.star(vec![more_kv]);
        let mut members = kv;
        members.push(rule(more_kvs));
        let members_opt = b.opt(members);
        let mut obj = Builder::lit("{");
        obj.push(rule(members_opt));
        obj.extend(Builder::lit("}"));
        let obj_any = b.rule_of(vec![obj]);
        let mut more_item = Builder::lit(",");
        more_item.push(rule(any));
        let more_items = b.star(vec![more_item]);
        let items_opt = b.opt(vec![rule(any), rule(more_items)]);
        let mut arr = Builder::lit("[");
        arr.push(rule(items_opt));
        arr.extend(Builder::lit("]"));
        let arr_any = b.rule_of(vec![arr]);
        for alt in [strv, num, boolv, nullv, arr_any, obj_any] {
            b.alt(any, vec![rule(alt)]);
        }
        G4 { b, strv, num, int, boolv, nullv, any }
    }

    /// The rule of the value of a schema node (see the module text).
    fn node(&mut self, sch: &Value, depth: usize) -> Result<u32, String> {
        if depth > 16 {
            return Err("nesting is too deep".into());
        }
        let Value::Object(m) = sch else { return Err("each schema must be an object".into()) };
        refuse_keywords(m, &["$ref", "anyOf", "oneOf", "const", "minItems", "maxItems"])?;
        let Some(types) = type_names(m)? else { return Ok(self.any) };
        let has = |t: &str| types.iter().any(|x| x == t);
        if m.contains_key("enum") && types != ["string"] {
            return Err("an `enum` is only covered on a string".into());
        }
        let mut alts: Vec<Vec<Sym>> = Vec::new();
        let mut done: Vec<&str> = Vec::new();
        for t in &types {
            if done.contains(&t.as_str()) {
                continue;
            }
            done.push(t.as_str());
            match t.as_str() {
                "string" => match m.get("enum") {
                    Some(Value::Array(e)) if !e.is_empty() => {
                        for v in e {
                            let Value::String(s) = v else { return Err("an `enum` of a string must hold texts".into()) };
                            if s.contains('\0') || s.contains(G_QUOTE) {
                                return Err(format!("the enum text {s:?} holds NUL or the quote mark and cannot be written in the call"));
                            }
                            let mut seq = if plant(5) { Vec::new() } else { Builder::lit(G_QUOTE) };
                            seq.extend(Builder::lit(s));
                            if !plant(5) {
                                seq.extend(Builder::lit(G_QUOTE));
                            }
                            alts.push(seq);
                        }
                    }
                    Some(Value::Array(_)) | None => alts.push(vec![rule(self.strv)]),
                    Some(_) => return Err("'enum' must be a list".into()),
                },
                "number" => alts.push(vec![rule(self.num)]),
                "integer" => {
                    if !has("number") {
                        alts.push(vec![rule(self.int)]);
                    }
                }
                "boolean" => alts.push(vec![rule(self.boolv)]),
                "null" => alts.push(vec![rule(self.nullv)]),
                "object" => {
                    let o = self.object(m, depth)?;
                    alts.push(vec![rule(o)]);
                }
                "array" => {
                    let a = self.array(m, depth)?;
                    alts.push(vec![rule(a)]);
                }
                other => return Err(format!("unknown type '{other}'")),
            }
        }
        if m.get("nullable") == Some(&Value::Bool(true)) && !has("null") && !plant(11) {
            alts.push(vec![rule(self.nullv)]);
        }
        Ok(self.b.rule_of(alts))
    }

    /// `{key:value,...}` of an object node: members in the template order, required ones mandatory.
    fn object(&mut self, m: &serde_json::Map<String, Value>, depth: usize) -> Result<u32, String> {
        let mut props: Vec<(&String, &Value)> = match m.get("properties") {
            Some(Value::Object(p)) => p.iter().collect(),
            None | Some(Value::Null) => Vec::new(),
            Some(_) => return Err("'properties' must be an object".into()),
        };
        let required: Vec<&str> = match m.get("required") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a.iter().map(|v| v.as_str().ok_or("the items of 'required' must be strings")).collect::<Result<_, _>>()?,
            Some(_) => return Err("'required' must be a list".into()),
        };
        if let Some(missing) = required.iter().find(|r| !props.iter().any(|(k, _)| k.as_str() == **r)) {
            return Err(format!("the required property '{missing}' is not in 'properties'"));
        }
        if !plant(15) {
            props.sort_by_key(|(k, _)| k.to_lowercase());
        }
        let mut members: Vec<(Vec<Sym>, bool)> = Vec::new();
        for (name, sub) in props {
            if !bare_name(name) {
                return Err(format!("the name {name:?} cannot be written in the call (letters, digits, `_`, `-` and `.` only)"));
            }
            let v = self.node(sub, depth + 1).map_err(|e| format!("`{name}`: {e}"))?;
            let mut seq = Builder::lit(&format!("{name}:"));
            seq.push(rule(v));
            members.push((seq, required.contains(&name.as_str()) && !plant(4)));
        }
        let n = members.len();
        // rest[k]: members k.. after at least one member was written (each preceded by a comma); first[k]: nothing written yet
        let mut rest = vec![0u32; n + 1];
        let mut first = vec![0u32; n + 1];
        rest[n] = self.b.rule_of(vec![Vec::new()]);
        first[n] = self.b.rule_of(vec![Vec::new()]);
        for k in (0..n).rev() {
            let (seq, req) = (members[k].0.clone(), members[k].1);
            let mut with = Builder::lit(",");
            with.extend(seq.clone());
            with.push(rule(rest[k + 1]));
            rest[k] = if req { self.b.rule_of(vec![with]) } else { self.b.rule_of(vec![with, vec![rule(rest[k + 1])]]) };
            let mut w = seq;
            w.push(rule(rest[k + 1]));
            first[k] = if req { self.b.rule_of(vec![w]) } else { self.b.rule_of(vec![w, vec![rule(first[k + 1])]]) };
        }
        let mut obj = Builder::lit("{");
        obj.push(rule(first[0]));
        obj.extend(Builder::lit("}"));
        Ok(self.b.rule_of(vec![obj]))
    }

    fn array(&mut self, m: &serde_json::Map<String, Value>, depth: usize) -> Result<u32, String> {
        let item = match m.get("items") {
            Some(it @ Value::Object(im)) if !im.is_empty() => self.node(it, depth + 1).map_err(|e| format!("`items`: {e}"))?,
            None | Some(Value::Null) | Some(Value::Object(_)) => self.any,
            Some(_) => return Err("'items' must be an object".into()),
        };
        let mut more_item = Builder::lit(",");
        more_item.push(rule(item));
        let more = self.b.star(vec![more_item]);
        let items_opt = self.b.opt(vec![rule(item), rule(more)]);
        let mut arr = Builder::lit("[");
        arr.push(rule(items_opt));
        arr.extend(Builder::lit("]"));
        Ok(self.b.rule_of(vec![arr]))
    }

    /// The arguments of a function: its `parameters` schema.
    fn args(&mut self, schema: &Value) -> Result<u32, String> {
        match schema {
            Value::Null => self.object(&serde_json::Map::new(), 0),
            Value::Object(m) => {
                refuse_keywords(m, &["$ref", "anyOf", "oneOf", "const", "enum", "items", "minItems", "maxItems"])?;
                match m.get("type") {
                    None => {}
                    Some(Value::String(t)) if t.eq_ignore_ascii_case("object") => {}
                    Some(_) => return Err("`parameters` must have \"type\": \"object\"".into()),
                }
                self.object(m, 0)
            }
            _ => Err("`parameters` must be an object".into()),
        }
    }
}

fn gemma4(calls: &[(&str, &Value)], max_calls: usize) -> Result<Grammar, String> {
    let mut g = G4::new();
    let mut alts = Vec::new();
    for &(name, schema) in calls {
        check_name(name)?;
        let args = g.args(schema).map_err(|e| format!("function `{name}`: {e}"))?;
        let mut seq = Builder::lit(&format!("{G_OPEN}call:{name}"));
        seq.push(rule(args));
        seq.extend(Builder::lit(G_CLOSE));
        alts.push(seq);
    }
    let one = g.b.rule_of(alts);
    let mut root = vec![rule(one)];
    if max_calls > 1 {
        let more = g.b.up_to(vec![rule(one)], max_calls - 1);
        root.push(rule(more));
    }
    let root = g.b.rule_of(vec![root]);
    g.b.build(root)
}

// ------------------------------------------------------------------ MiniCPM5 and Laguna (named values between tags)

/// What differs between the two XML-like formats.
struct Dia {
    fmt: Fmt,
    /// the text that ends a value
    term: &'static str,
}

/// The bytes of a string member written bare. `json_check`: the parameter has no `type`, so the parser tries JSON first and a text that is valid JSON of
/// another kind (`5`, `null`, `true`, `[1]`) would be read back as that, not as the string.
fn bare_literal(s: &str, d: &Dia, json_check: bool) -> Result<Vec<Sym>, String> {
    if s.contains(d.term) || s.contains('\0') || (d.fmt == Fmt::MiniCpm && s.trim_start().starts_with("<![CDATA[")) {
        return Err(format!("the enum text {s:?} holds the end-of-value text, a CDATA start or NUL and cannot be written in the call"));
    }
    if json_check {
        if let Ok(j) = crate::tools::J::parse(s.trim()) {
            if !matches!(j, crate::tools::J::Str(_)) {
                return Err(format!("the enum text {s:?} would be read back as JSON, not as a string, in a parameter without `type`; declare \"type\": \"string\""));
            }
        }
    }
    Ok(Builder::lit(s))
}

/// The rule of the VALUE of one parameter (what stands between the opening and the closing tag of the value). The sibling of `xml_forced::value_rule`.
fn value_rule(c: &mut Conv<'_>, text: u32, sub: &Value, d: &Dia) -> Result<u32, String> {
    let Value::Object(m) = sub else { return Err("the schema of a parameter must be an object".into()) };
    refuse_keywords(m, &["$ref", "anyOf", "oneOf"])?;
    let members: Option<Vec<&Value>> = if let Some(v) = m.get("const") {
        Some(vec![v])
    } else if let Some(e) = m.get("enum") {
        Some(e.as_array().ok_or("'enum' must be a list")?.iter().collect())
    } else {
        None
    };
    if members.as_ref().is_some_and(Vec::is_empty) {
        return Err("an empty 'enum' accepts no value".into());
    }
    let types: Vec<String> = type_names(m)?.unwrap_or_default();
    let has_str = types.iter().any(|t| t == "string");
    let others: Vec<&str> = types.iter().map(String::as_str).filter(|t| *t != "string").collect();

    if types.is_empty() {
        let Some(ms) = members else {
            return Err("a parameter needs a `type` (or an `enum`): the parser reads the value by it, so it cannot be enforced".into());
        };
        let mut alts = Vec::new();
        for v in ms {
            match v {
                Value::String(s) => alts.push(bare_literal(s, d, true)?),
                other => {
                    let t = serde_json::to_string(other).map_err(|e| e.to_string())?;
                    if t.contains('<') {
                        return Err(format!("the enum value {t} holds '<' and cannot be written in the call"));
                    }
                    alts.push(Builder::lit(&t));
                }
            }
        }
        return Ok(c.b.rule_of(alts));
    }
    if has_str && others.is_empty() {
        let Some(ms) = members else { return Ok(text) };
        let mut alts = Vec::new();
        for v in ms {
            let Value::String(s) = v else { return Err("an enum of a string parameter has a value that is not a string".into()) };
            alts.push(bare_literal(s, d, false)?);
        }
        return Ok(c.b.rule_of(alts));
    }
    if has_str {
        if members.is_some() {
            return Err("an enum together with a type list that includes `string` cannot be enforced".into());
        }
        if let Some(t) = others.iter().find(|t| !matches!(**t, "number" | "integer" | "boolean" | "null")) {
            return Err(format!("the type list mixes `string` with '{t}', which cannot be enforced (the parser would take a text that looks like JSON for the {t})"));
        }
        let mut alts = vec![vec![rule(text)]];
        for t in others {
            let r = c.visit(&serde_json::json!({ "type": t }), 1)?;
            alts.push(vec![rule(r)]);
        }
        return Ok(c.b.rule_of(alts));
    }
    if members.is_some_and(|ms| ms.iter().any(|v| v.is_string())) {
        return Err("an enum with a string value in a parameter whose `type` is not string cannot be enforced".into());
    }
    c.visit(sub, 1)
}

/// The symbols of the parameters of one function (`schema` is its `parameters`; `Null` = none).
fn parameters<'a>(c: &mut Conv<'a>, text: u32, schema: &'a Value, d: &Dia) -> Result<Vec<Sym>, String> {
    let m = match schema {
        Value::Null => return Ok(Vec::new()),
        Value::Object(m) => m,
        _ => return Err("JSON Schema: `parameters` must be an object".into()),
    };
    match m.get("type") {
        None => {
            if let Some(k) = ["anyOf", "oneOf", "enum", "const", "$ref", "items"].iter().find(|k| m.contains_key(**k)) {
                return Err(format!("JSON Schema: `parameters` must be a schema with \"type\": \"object\", not '{k}'"));
            }
        }
        Some(Value::String(t)) if t == "object" => {}
        Some(_) => return Err("JSON Schema: `parameters` must have \"type\": \"object\"".into()),
    }
    refuse_keywords(m, &[])?;
    let props = m.get("properties").and_then(Value::as_object).filter(|p| !p.is_empty());
    let Some(props) = props else {
        if m.get("additionalProperties").is_some_and(Value::is_object) {
            return Err("JSON Schema: 'additionalProperties' with a schema cannot be enforced".into());
        }
        return Ok(Vec::new());
    };
    let required: std::collections::HashSet<&str> = match m.get("required") {
        None => Default::default(),
        Some(Value::Array(a)) => a.iter().map(|v| v.as_str().ok_or("JSON Schema: the items of 'required' must be strings")).collect::<Result<_, _>>()?,
        Some(_) => return Err("JSON Schema: 'required' must be a list".into()),
    };
    if let Some(missing) = required.iter().find(|n| !props.contains_key(**n)) {
        return Err(format!("JSON Schema: the required property '{missing}' is not in 'properties'"));
    }
    // `$ref` is relative to the parameters schema
    c.root = schema;
    c.refs.clear();
    let mut seq = Vec::new();
    for (name, sub) in props {
        if name.is_empty() || name.contains(|ch: char| ch == '<' || ch == '>' || ch == '"' || ch.is_whitespace()) {
            return Err(format!("the parameter name {name:?} cannot be written in the call"));
        }
        let v = value_rule(c, text, sub, d).map_err(|e| format!("parameter `{name}`: {e}"))?;
        let mut item = match d.fmt {
            Fmt::Laguna => Builder::lit(&format!("{L_KEY_OPEN}{name}{L_KEY_CLOSE}{L_VAL_OPEN}")),
            _ => Builder::lit(&format!("<param name=\"{name}\">")),
        };
        item.push(rule(v));
        item.extend(Builder::lit(d.term));
        if required.contains(name.as_str()) && !plant(7) {
            seq.extend(item);
        } else {
            seq.push(rule(c.b.opt(item)));
        }
    }
    Ok(seq)
}

fn kv_xml(fmt: Fmt, calls: &[(&str, &Value)], max_calls: usize) -> Result<Grammar, String> {
    let dummy = Value::Null;
    let mut c = Conv::with_forbidden(&dummy, if plant(12) { None } else { Some(b'<') });
    let d = Dia { fmt, term: if fmt == Fmt::Laguna { L_VAL_CLOSE } else { M_PARAM_CLOSE } };
    let text = if fmt == Fmt::Laguna {
        free_text_until(&mut c.b, L_VAL_CLOSE.as_bytes())
    } else {
        // plain text (no `<`, `&` or newline: the template wraps those) or a CDATA block
        let plain_set = ByteSet::of(&[0, b'<', b'&', b'\n']).negate();
        let plain = c.b.star(vec![vec![Sym::Set(plain_set)]]);
        let body = if plant(9) { c.b.star(vec![vec![Sym::Set(ByteSet::range(1, 255))]]) } else { free_text_until(&mut c.b, b"]]>") };
        let mut cd = Builder::lit("<![CDATA[");
        cd.push(rule(body));
        cd.extend(Builder::lit("]]>"));
        c.b.rule_of(vec![vec![rule(plain)], cd])
    };
    let mut alts = Vec::new();
    for &(name, schema) in calls {
        check_name(name)?;
        let params = parameters(&mut c, text, schema, &d).map_err(|e| format!("function `{name}`: {e}"))?;
        let mut seq = match fmt {
            Fmt::Laguna => Builder::lit(&format!("<tool_call>{name}")),
            _ => Builder::lit(&format!("<function name=\"{name}\">")),
        };
        seq.extend(params);
        match fmt {
            Fmt::Laguna => {
                if !plant(8) {
                    seq.extend(Builder::lit("</tool_call>"));
                }
            }
            _ => {
                if !plant(10) {
                    seq.extend(Builder::lit(M_FUNCTION_CLOSE));
                }
            }
        }
        alts.push(seq);
    }
    let one = c.b.rule_of(alts);
    let mut root = vec![rule(one)];
    if max_calls > 1 {
        let mut next = Builder::lit(if fmt == Fmt::Laguna { "" } else { "\n" });
        next.push(rule(one));
        let more = c.b.up_to(next, max_calls - 1);
        root.push(rule(more));
    }
    let root = c.b.rule_of(vec![root]);
    c.b.build(root)
}

#[cfg(test)]
#[path = "forced_rest_tests.rs"]
mod tests;
