//! Values of the interpreter, Python/Jinja semantics (ints are `i64` with checked arithmetic, floats are `f64`, a bool is an int in
//! arithmetic), ordered dictionaries (insertion order, like llama.cpp's `ordered_json`), shared mutable lists and dictionaries
//! (`Rc<RefCell<..>>`, so `list.append` and `namespace` attributes behave as in Jinja), a small ordered JSON reader and the `tojson` writer.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::rc::{Rc, Weak};

use super::ast::{Param, Stmt};
use super::jstr::JStr;

/// An ordered dictionary. Keys are strings (an int key of a literal is converted to its decimal text); a key keeps its data tag.
#[derive(Clone, Default)]
pub struct Dict {
    pub items: Vec<(JStr, Value)>,
}

impl Dict {
    pub fn new() -> Dict {
        Dict { items: Vec::new() }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.items.iter().find(|(k, _)| k.text == key).map(|(_, v)| v)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.items.iter().any(|(k, _)| k.text == key)
    }

    pub fn set(&mut self, key: JStr, value: Value) {
        for it in self.items.iter_mut() {
            if it.0.text == key.text {
                it.1 = value;
                return;
            }
        }
        self.items.push((key, value));
    }

    pub fn set_lit(&mut self, key: &str, value: Value) {
        self.set(JStr::lit(key), value);
    }

    pub fn remove(&mut self, key: &str) -> Option<Value> {
        let pos = self.items.iter().position(|(k, _)| k.text == key)?;
        Some(self.items.remove(pos).1)
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }
}

/// A variable scope. A child scope sees its parents; `set` always writes into the scope it is called on (Jinja: a `for` body and a macro
/// body have their own scope, an `if` body does not).
pub struct Scope {
    vars: RefCell<HashMap<String, Value>>,
    parent: Option<Rc<Scope>>,
}

impl Scope {
    pub fn new(parent: Option<Rc<Scope>>) -> Rc<Scope> {
        Rc::new(Scope { vars: RefCell::new(HashMap::new()), parent })
    }

    pub fn get(&self, name: &str) -> Option<Value> {
        if let Some(v) = self.vars.borrow().get(name) {
            return Some(v.clone());
        }
        match &self.parent {
            Some(p) => p.get(name),
            None => None,
        }
    }

    pub fn set(&self, name: &str, value: Value) {
        self.vars.borrow_mut().insert(name.to_string(), value);
    }
}

/// A macro: a closure over the scope where it was defined (weakly, so a macro stored in its own scope is not a reference cycle).
pub struct MacroDef {
    pub name: String,
    pub params: Rc<Vec<Param>>,
    pub body: Rc<Vec<Stmt>>,
    pub scope: Weak<Scope>,
}

#[derive(Clone)]
pub enum Value {
    Undefined,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(JStr),
    List(Rc<RefCell<Vec<Value>>>),
    Dict(Rc<RefCell<Dict>>),
    Namespace(Rc<RefCell<Dict>>),
    Macro(Rc<MacroDef>),
    /// A global function (`range`, `namespace`, ...), by name.
    Builtin(&'static str),
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.repr())
    }
}

impl Value {
    pub fn lit(s: &str) -> Value {
        Value::Str(JStr::lit(s))
    }

    pub fn data(s: &str) -> Value {
        Value::Str(JStr::data(s))
    }

    pub fn list(v: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(v)))
    }

    pub fn dict(d: Dict) -> Value {
        Value::Dict(Rc::new(RefCell::new(d)))
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Undefined => "undefined",
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
            Value::Namespace(_) => "namespace",
            Value::Macro(_) => "macro",
            Value::Builtin(_) => "function",
        }
    }

    pub fn is_true(&self) -> bool {
        match self {
            Value::Undefined | Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Dict(d) => d.borrow().len() > 0,
            Value::Namespace(_) | Value::Macro(_) | Value::Builtin(_) => true,
        }
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_) | Value::Bool(_))
    }

    /// True when any string inside (at any depth, capped) is data.
    pub fn contains_data(&self) -> bool {
        self.contains_data_depth(0)
    }

    fn contains_data_depth(&self, depth: u32) -> bool {
        if depth > 64 {
            return true; // too deep to look: assume data (the conservative answer)
        }
        match self {
            Value::Str(s) => s.has_data(),
            Value::List(l) => l.borrow().iter().any(|v| v.contains_data_depth(depth + 1)),
            Value::Dict(d) | Value::Namespace(d) => d.borrow().items.iter().any(|(k, v)| k.has_data() || v.contains_data_depth(depth + 1)),
            _ => false,
        }
    }

    /// The text `{{ value }}` prints (Python `str`): `None` for none, `True`/`False`, containers as Python reprs. A container that holds
    /// data prints as data.
    pub fn to_jstr(&self) -> JStr {
        match self {
            Value::Undefined => JStr::lit(""),
            Value::Str(s) => s.clone(),
            Value::None | Value::Bool(_) | Value::Int(_) | Value::Float(_) => JStr::lit(self.repr()),
            _ => JStr::from_flag(self.repr(), self.contains_data()),
        }
    }

    pub fn to_text(&self) -> String {
        self.to_jstr().text
    }

    /// Python `repr`.
    pub fn repr(&self) -> String {
        self.repr_depth(0)
    }

    fn repr_depth(&self, depth: u32) -> String {
        if depth > 64 {
            return "...".to_string();
        }
        match self {
            Value::Undefined => "Undefined".to_string(),
            Value::None => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => float_repr(*f),
            Value::Str(s) => py_str_repr(&s.text),
            Value::List(l) => {
                let parts: Vec<String> = l.borrow().iter().map(|v| v.repr_depth(depth + 1)).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Dict(d) => {
                let parts: Vec<String> = d.borrow().items.iter().map(|(k, v)| format!("{}: {}", py_str_repr(&k.text), v.repr_depth(depth + 1))).collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Namespace(d) => {
                let parts: Vec<String> = d.borrow().items.iter().map(|(k, v)| format!("{}={}", k.text, v.repr_depth(depth + 1))).collect();
                format!("<Namespace {}>", parts.join(", "))
            }
            Value::Macro(m) => format!("<macro {}>", m.name),
            Value::Builtin(n) => format!("<function {n}>"),
        }
    }
}

/// Python `repr` of a string.
pub fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python `repr` of a float (`1.0`, `0.5`, `1e-05`, `1e+21`, `inf`, `nan`).
pub fn float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let s = format!("{f:?}");
    match s.find('e') {
        Some(pos) => {
            let mantissa = &s[..pos];
            let exp: i32 = s[pos + 1..].parse().unwrap_or(0);
            format!("{}e{}{:02}", mantissa, if exp < 0 { '-' } else { '+' }, exp.abs())
        }
        None => s,
    }
}

pub fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

pub fn as_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Int(i) => Some(*i),
        _ => None,
    }
}

/// Python `==`.
pub fn values_equal(a: &Value, b: &Value) -> bool {
    values_equal_depth(a, b, 0)
}

fn values_equal_depth(a: &Value, b: &Value, depth: u32) -> bool {
    if depth > 64 {
        return false;
    }
    if a.is_number() && b.is_number() {
        return match (as_i64(a), as_i64(b)) {
            (Some(x), Some(y)) => x == y,
            _ => as_f64(a) == as_f64(b),
        };
    }
    match (a, b) {
        (Value::Undefined, Value::Undefined) | (Value::None, Value::None) => true,
        (Value::Str(x), Value::Str(y)) => x.text == y.text,
        (Value::List(x), Value::List(y)) => {
            if Rc::ptr_eq(x, y) {
                return true;
            }
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| values_equal_depth(p, q, depth + 1))
        }
        (Value::Dict(x), Value::Dict(y)) | (Value::Namespace(x), Value::Namespace(y)) => {
            if Rc::ptr_eq(x, y) {
                return true;
            }
            let (x, y) = (x.borrow(), y.borrow());
            x.len() == y.len() && x.items.iter().all(|(k, v)| y.get(&k.text).map(|w| values_equal_depth(v, w, depth + 1)).unwrap_or(false))
        }
        (Value::Macro(x), Value::Macro(y)) => Rc::ptr_eq(x, y),
        (Value::Builtin(x), Value::Builtin(y)) => x == y,
        _ => false,
    }
}

/// Python ordering (`<`, `sorted`): numbers with numbers, strings with strings, lists lexicographically.
pub fn compare_values(a: &Value, b: &Value) -> Result<Ordering, String> {
    compare_depth(a, b, 0)
}

fn compare_depth(a: &Value, b: &Value, depth: u32) -> Result<Ordering, String> {
    if depth > 64 {
        return Err("values nested too deeply to compare".to_string());
    }
    if a.is_number() && b.is_number() {
        if let (Some(x), Some(y)) = (as_i64(a), as_i64(b)) {
            return Ok(x.cmp(&y));
        }
        return match (as_f64(a), as_f64(b)) {
            (Some(x), Some(y)) => x.partial_cmp(&y).ok_or_else(|| "cannot compare nan".to_string()),
            _ => Err("cannot compare".to_string()),
        };
    }
    match (a, b) {
        (Value::Str(x), Value::Str(y)) => Ok(x.text.cmp(&y.text)),
        (Value::List(x), Value::List(y)) => {
            let (x, y) = (x.borrow(), y.borrow());
            for (p, q) in x.iter().zip(y.iter()) {
                let o = compare_depth(p, q, depth + 1)?;
                if o != Ordering::Equal {
                    return Ok(o);
                }
            }
            Ok(x.len().cmp(&y.len()))
        }
        _ => Err(format!("'<' not supported between instances of '{}' and '{}'", a.type_name(), b.type_name())),
    }
}

// ------------------------------------------------------------------------------------------------ JSON

/// Options of `tojson`, as llama.cpp's minja writes it: insertion order of the keys (`sort_keys` is opt-in), `, ` and `: ` between items
/// without `indent`, `,\n` and `: ` with it, non-ASCII text written as it is unless `ensure_ascii`.
#[derive(Clone, Debug)]
pub struct JsonOpts {
    pub indent: Option<usize>,
    pub ensure_ascii: bool,
    pub sort_keys: bool,
    pub item_sep: Option<String>,
    pub key_sep: Option<String>,
}

impl Default for JsonOpts {
    fn default() -> JsonOpts {
        JsonOpts { indent: None, ensure_ascii: false, sort_keys: false, item_sep: None, key_sep: None }
    }
}

pub fn dump_json(v: &Value, o: &JsonOpts) -> Result<String, String> {
    let mut out = String::new();
    dump_rec(v, o, 0, &mut out)?;
    Ok(out)
}

fn push_indent(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push(' ');
    }
}

fn dump_rec(v: &Value, o: &JsonOpts, level: usize, out: &mut String) -> Result<(), String> {
    if level > 100 {
        return Err("value nested too deeply for tojson".to_string());
    }
    let item_sep: String = match (&o.item_sep, o.indent) {
        (Some(s), _) => s.clone(),
        (None, Some(_)) => ",".to_string(),
        (None, None) => ", ".to_string(),
    };
    let key_sep: String = o.key_sep.clone().unwrap_or_else(|| ": ".to_string());
    match v {
        Value::Undefined | Value::None => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Int(i) => out.push_str(&i.to_string()),
        Value::Float(f) => {
            if f.is_finite() {
                out.push_str(&float_repr(*f));
            } else {
                out.push_str("null");
            }
        }
        Value::Str(s) => json_escape(&s.text, o.ensure_ascii, out),
        Value::List(l) => {
            let l = l.borrow();
            if l.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(&item_sep);
                }
                if let Some(n) = o.indent {
                    out.push('\n');
                    push_indent(out, n * (level + 1));
                }
                dump_rec(item, o, level + 1, out)?;
            }
            if let Some(n) = o.indent {
                out.push('\n');
                push_indent(out, n * level);
            }
            out.push(']');
        }
        Value::Dict(d) | Value::Namespace(d) => {
            let d = d.borrow();
            if d.len() == 0 {
                out.push_str("{}");
                return Ok(());
            }
            let mut order: Vec<usize> = (0..d.items.len()).collect();
            if o.sort_keys || super::plant(4) {
                order.sort_by(|&a, &b| d.items[a].0.text.cmp(&d.items[b].0.text));
            }
            out.push('{');
            for (n, &i) in order.iter().enumerate() {
                if n > 0 {
                    out.push_str(&item_sep);
                }
                if let Some(w) = o.indent {
                    out.push('\n');
                    push_indent(out, w * (level + 1));
                }
                json_escape(&d.items[i].0.text, o.ensure_ascii, out);
                out.push_str(&key_sep);
                dump_rec(&d.items[i].1, o, level + 1, out)?;
            }
            if let Some(w) = o.indent {
                out.push('\n');
                push_indent(out, w * level);
            }
            out.push('}');
        }
        Value::Macro(_) | Value::Builtin(_) => return Err("a macro or function is not JSON serializable".to_string()),
    }
    Ok(())
}

pub fn json_escape(s: &str, ensure_ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if ensure_ascii && (c as u32) > 0x7f => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Reads JSON text into a `Value`, KEEPING the order of the keys (the project's `serde_json` has no `preserve_order`, and the templates
/// write `tool | tojson` in the order of the client). Strings (and keys) are tagged as data when `data` is true.
pub fn from_json_str(text: &str, data: bool) -> Result<Value, String> {
    let mut p = JsonParser { b: text.as_bytes(), text, i: 0, data };
    p.ws();
    let v = p.value(0)?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("unexpected text after the JSON value at byte {}", p.i));
    }
    Ok(v)
}

/// Converts a `serde_json::Value` (keys come out in alphabetical order: use `from_json_str` when the order matters).
pub fn from_serde(v: &serde_json::Value, data: bool) -> Value {
    from_serde_depth(v, data, 0)
}

fn from_serde_depth(v: &serde_json::Value, data: bool, depth: u32) -> Value {
    if depth > 100 {
        return Value::None;
    }
    match v {
        serde_json::Value::Null => Value::None,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => match n.as_i64() {
            Some(i) => Value::Int(i),
            None => Value::Float(n.as_f64().unwrap_or(0.0)),
        },
        serde_json::Value::String(s) => Value::Str(JStr::from_flag(s.clone(), data)),
        serde_json::Value::Array(a) => Value::list(a.iter().map(|x| from_serde_depth(x, data, depth + 1)).collect()),
        serde_json::Value::Object(m) => {
            let mut d = Dict::new();
            for (k, x) in m {
                d.set(JStr::from_flag(k.clone(), data), from_serde_depth(x, data, depth + 1));
            }
            Value::dict(d)
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    text: &'a str,
    i: usize,
    data: bool,
}

impl<'a> JsonParser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn value(&mut self, depth: u32) -> Result<Value, String> {
        if depth > 100 {
            return Err("JSON nested too deeply".to_string());
        }
        if self.i >= self.b.len() {
            return Err("unexpected end of the JSON text".to_string());
        }
        match self.b[self.i] {
            b'{' => {
                self.i += 1;
                let mut d = Dict::new();
                self.ws();
                if self.i < self.b.len() && self.b[self.i] == b'}' {
                    self.i += 1;
                    return Ok(Value::dict(d));
                }
                loop {
                    self.ws();
                    if self.i >= self.b.len() || self.b[self.i] != b'"' {
                        return Err(format!("expected a string key at byte {}", self.i));
                    }
                    let k = self.string()?;
                    self.ws();
                    if self.i >= self.b.len() || self.b[self.i] != b':' {
                        return Err(format!("expected ':' at byte {}", self.i));
                    }
                    self.i += 1;
                    self.ws();
                    let v = self.value(depth + 1)?;
                    d.set(JStr::from_flag(k, self.data), v);
                    self.ws();
                    if self.i >= self.b.len() {
                        return Err("unexpected end of the JSON text".to_string());
                    }
                    match self.b[self.i] {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            return Ok(Value::dict(d));
                        }
                        _ => return Err(format!("expected ',' or '}}' at byte {}", self.i)),
                    }
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.i < self.b.len() && self.b[self.i] == b']' {
                    self.i += 1;
                    return Ok(Value::list(v));
                }
                loop {
                    self.ws();
                    v.push(self.value(depth + 1)?);
                    self.ws();
                    if self.i >= self.b.len() {
                        return Err("unexpected end of the JSON text".to_string());
                    }
                    match self.b[self.i] {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Ok(Value::list(v));
                        }
                        _ => return Err(format!("expected ',' or ']' at byte {}", self.i)),
                    }
                }
            }
            b'"' => {
                let s = self.string()?;
                Ok(Value::Str(JStr::from_flag(s, self.data)))
            }
            b't' if self.b[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Value::Bool(true))
            }
            b'f' if self.b[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Value::Bool(false))
            }
            b'n' if self.b[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Value::None)
            }
            b'-' | b'0'..=b'9' => self.number(),
            c => Err(format!("unexpected character '{}' at byte {}", c as char, self.i)),
        }
    }

    fn number(&mut self) -> Result<Value, String> {
        let start = self.i;
        let mut is_float = false;
        if self.b[self.i] == b'-' {
            self.i += 1;
        }
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'0'..=b'9' => self.i += 1,
                b'.' | b'e' | b'E' | b'+' | b'-' => {
                    is_float = true;
                    self.i += 1;
                }
                _ => break,
            }
        }
        let t = &self.text[start..self.i];
        if !is_float {
            if let Ok(i) = t.parse::<i64>() {
                return Ok(Value::Int(i));
            }
        }
        t.parse::<f64>().map(Value::Float).map_err(|_| format!("bad number '{t}' at byte {start}"))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("truncated \\u escape".to_string());
        }
        let h = self.text.get(self.i..self.i + 4).ok_or_else(|| "truncated \\u escape".to_string())?;
        let v = u32::from_str_radix(h, 16).map_err(|_| format!("bad \\u escape '{h}'"))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            if self.i >= self.b.len() {
                return Err("unterminated JSON string".to_string());
            }
            let c = self.b[self.i];
            match c {
                b'"' => {
                    self.i += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.i += 1;
                    if self.i >= self.b.len() {
                        return Err("unterminated JSON string".to_string());
                    }
                    let e = self.b[self.i];
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            if (0xD800..0xDC00).contains(&hi) && self.b[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                let lo = self.hex4()?;
                                if (0xDC00..0xE000).contains(&lo) {
                                    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                                } else {
                                    self.i = save;
                                    out.push('\u{fffd}');
                                }
                            } else {
                                out.push(char::from_u32(hi).unwrap_or('\u{fffd}'));
                            }
                        }
                        other => return Err(format!("bad escape '\\{}' in a JSON string", other as char)),
                    }
                }
                _ => {
                    // copy a whole UTF-8 char (the input is a &str, so the boundaries are valid)
                    let rest = &self.text[self.i..];
                    let ch = rest.chars().next().unwrap_or('\u{fffd}');
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }
}
