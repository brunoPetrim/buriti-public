//! Methods of strings, lists and dicts, the global functions (`range`, `namespace`, `dict`, `raise_exception`, `strftime_now`) and the
//! Python-style string formatting (`%` and `str.format`). All `impl Interp`.

use std::cell::RefCell;
use std::rc::Rc;

use super::ast::Expr;
use super::builtins::{a_int, a_str, split_lines};
use super::error::{JResult, JinjaError};
use super::eval::{expr_name, Args, Civil, Interp};
use super::jstr::JStr;
use super::value::*;

const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/// `strftime` for the fields a chat template uses. A `-` after the `%` drops the zero padding (`%-d`).
pub(super) fn strftime(fmt: &str, t: &Civil) -> String {
    let mut out = String::new();
    let mut it = fmt.chars().peekable();
    while let Some(c) = it.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut nopad = false;
        if it.peek() == Some(&'-') {
            nopad = true;
            it.next();
        }
        let spec = match it.next() {
            Some(s) => s,
            None => {
                out.push('%');
                break;
            }
        };
        let num = |v: u32, width: usize| -> String {
            if nopad {
                v.to_string()
            } else {
                format!("{v:0width$}")
            }
        };
        let hour12 = if t.hour % 12 == 0 { 12 } else { t.hour % 12 };
        match spec {
            'Y' => out.push_str(&t.year.to_string()),
            'y' => out.push_str(&num((t.year.rem_euclid(100)) as u32, 2)),
            'm' => out.push_str(&num(t.month, 2)),
            'd' => out.push_str(&num(t.day, 2)),
            'e' => out.push_str(&format!("{:>2}", t.day)),
            'H' => out.push_str(&num(t.hour, 2)),
            'I' => out.push_str(&num(hour12, 2)),
            'M' => out.push_str(&num(t.minute, 2)),
            'S' => out.push_str(&num(t.second, 2)),
            'j' => out.push_str(&num(t.day_of_year(), 3)),
            'p' => out.push_str(if t.hour < 12 { "AM" } else { "PM" }),
            'B' => out.push_str(MONTHS[(t.month.clamp(1, 12) - 1) as usize]),
            'b' | 'h' => out.push_str(&MONTHS[(t.month.clamp(1, 12) - 1) as usize][..3]),
            'A' => out.push_str(DAYS[t.weekday() as usize % 7]),
            'a' => out.push_str(&DAYS[t.weekday() as usize % 7][..3]),
            'w' => out.push_str(&t.weekday().to_string()),
            'Z' => out.push_str("UTC"),
            'z' => out.push_str("+0000"),
            'F' => out.push_str(&format!("{}-{:02}-{:02}", t.year, t.month, t.day)),
            'T' => out.push_str(&format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second)),
            '%' => out.push('%'),
            other => {
                out.push('%');
                if nopad {
                    out.push('-');
                }
                out.push(other);
            }
        }
    }
    out
}

fn is_ws(c: char) -> bool {
    c.is_whitespace()
}

fn char_index(t: &str, byte: usize) -> i64 {
    t[..byte].chars().count() as i64
}

impl Interp {
    pub(super) fn call_method(&mut self, ov: &Value, name: &str, args: Args, base: &Expr) -> JResult<Value> {
        self.tick()?;
        match ov {
            Value::Str(s) => self.str_method(s, name, args),
            Value::List(l) => self.list_method(l, name, args),
            Value::Dict(d) | Value::Namespace(d) => self.dict_method(d, name, args),
            Value::Undefined => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is undefined (calling '{name}')"),
                None => format!("cannot call '{name}' on an undefined value"),
            })),
            Value::None => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is none (calling '{name}')"),
                None => format!("cannot call '{name}' on none"),
            })),
            other => Err(JinjaError::runtime(format!("a value of type '{}' has no method '{name}'", other.type_name()))),
        }
    }

    /// Splits keeping the data tags of each piece. `sep = None` splits on runs of white space.
    fn split_str(&self, s: &JStr, sep: Option<&str>, maxsplit: i64, from_right: bool) -> JResult<Vec<JStr>> {
        let t = s.text.as_str();
        let mut parts: Vec<JStr> = Vec::new();
        match sep {
            Some("") => return Err(JinjaError::runtime("empty separator")),
            Some(sep) => {
                if !from_right {
                    let mut start = 0usize;
                    let mut count = 0i64;
                    while maxsplit < 0 || count < maxsplit {
                        match t[start..].find(sep) {
                            Some(p) => {
                                parts.push(s.slice_bytes(start, start + p));
                                start += p + sep.len();
                                count += 1;
                            }
                            None => break,
                        }
                    }
                    parts.push(s.slice_bytes(start, t.len()));
                } else {
                    let mut end = t.len();
                    let mut count = 0i64;
                    while maxsplit < 0 || count < maxsplit {
                        match t[..end].rfind(sep) {
                            Some(p) => {
                                parts.push(s.slice_bytes(p + sep.len(), end));
                                end = p;
                                count += 1;
                            }
                            None => break,
                        }
                    }
                    parts.push(s.slice_bytes(0, end));
                    parts.reverse();
                }
            }
            None => {
                if from_right && maxsplit >= 0 {
                    return Err(JinjaError::unsupported("rsplit() on white space with a maximum number of splits is not supported"));
                }
                let n = t.len();
                let mut i = 0usize;
                let mut count = 0i64;
                loop {
                    // skip white space
                    let rest = &t[i..];
                    let trimmed = rest.trim_start_matches(is_ws);
                    i += rest.len() - trimmed.len();
                    if i >= n {
                        break;
                    }
                    if maxsplit >= 0 && count >= maxsplit {
                        parts.push(s.slice_bytes(i, n));
                        break;
                    }
                    let j = match t[i..].find(is_ws) {
                        Some(p) => i + p,
                        None => n,
                    };
                    parts.push(s.slice_bytes(i, j));
                    count += 1;
                    i = j;
                }
            }
        }
        Ok(parts)
    }

    fn str_method(&mut self, s: &JStr, name: &str, args: Args) -> JResult<Value> {
        match name {
            "startswith" | "endswith" => {
                if args.pos.len() > 1 || !args.kw.is_empty() {
                    return Err(JinjaError::unsupported("startswith/endswith with start or end positions is not supported"));
                }
                let cands: Vec<String> = match args.pos.first() {
                    Some(Value::Str(p)) => vec![p.text.clone()],
                    Some(Value::List(l)) => l.borrow().iter().filter_map(|x| if let Value::Str(p) = x { Some(p.text.clone()) } else { None }).collect(),
                    _ => return Err(JinjaError::runtime(format!("'{name}' needs a string or a list of strings"))),
                };
                let r = if name == "startswith" { cands.iter().any(|c| s.text.starts_with(c.as_str())) } else { cands.iter().any(|c| s.text.ends_with(c.as_str())) };
                Ok(Value::Bool(r))
            }
            "split" | "rsplit" => {
                let sep: Option<JStr> = match args.get(0, "sep") {
                    Some(Value::Str(x)) => Some(x.clone()),
                    Some(Value::None) | None => None,
                    Some(other) => return Err(JinjaError::runtime(format!("'{name}' needs a string separator, got {}", other.type_name()))),
                };
                let max = a_int(&args, 1, "maxsplit").unwrap_or(-1);
                let parts = self.split_str(s, sep.as_ref().map(|x| x.text.as_str()), max, name == "rsplit")?;
                Ok(Value::list(parts.into_iter().map(Value::Str).collect()))
            }
            "splitlines" => {
                // keep the tags: find each line in the text by walking it again
                let mut out: Vec<Value> = Vec::new();
                let mut at = 0usize;
                for line in split_lines(&s.text) {
                    let start = at + s.text[at..].find(line).unwrap_or(0);
                    out.push(Value::Str(s.slice_bytes(start, start + line.len())));
                    at = start + line.len();
                }
                Ok(Value::list(out))
            }
            "strip" | "lstrip" | "rstrip" => {
                let chars = a_str(&args, 0, "chars").cloned();
                Ok(Value::Str(self.strip_with(s, chars.as_ref(), name != "rstrip", name != "lstrip")))
            }
            "replace" => self.apply_filter("replace", Value::Str(s.clone()), args),
            "upper" | "lower" | "title" | "capitalize" => self.apply_filter(name, Value::Str(s.clone()), args),
            "find" | "rfind" | "index" | "rindex" => {
                let sub = a_str(&args, 0, "sub").ok_or_else(|| JinjaError::runtime(format!("'{name}' needs a string")))?;
                if args.pos.len() > 1 {
                    return Err(JinjaError::unsupported("find/index with start or end positions is not supported"));
                }
                let pos = if name.starts_with('r') { s.text.rfind(sub.text.as_str()) } else { s.text.find(sub.text.as_str()) };
                match pos {
                    Some(p) => Ok(Value::Int(char_index(&s.text, p))),
                    None if name == "find" || name == "rfind" => Ok(Value::Int(-1)),
                    None => Err(JinjaError::runtime("substring not found")),
                }
            }
            "count" => {
                let sub = a_str(&args, 0, "sub").ok_or_else(|| JinjaError::runtime("'count' needs a string"))?;
                if sub.text.is_empty() {
                    return Ok(Value::Int(s.char_len() as i64 + 1));
                }
                Ok(Value::Int(s.text.matches(sub.text.as_str()).count() as i64))
            }
            "join" => {
                let items = match args.pos.first() {
                    Some(v) => self.iterate(v)?,
                    None => return Err(JinjaError::runtime("'join' needs an iterable")),
                };
                let mut out = JStr::default();
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(s);
                    }
                    out.push(&it.to_jstr());
                    self.check_size(out.len())?;
                }
                Ok(Value::Str(out))
            }
            "format" => Ok(Value::Str(self.str_format(s, &args)?)),
            "removeprefix" | "removesuffix" => {
                let p = a_str(&args, 0, "prefix").ok_or_else(|| JinjaError::runtime(format!("'{name}' needs a string")))?;
                if name == "removeprefix" && s.text.starts_with(p.text.as_str()) {
                    Ok(Value::Str(s.slice_bytes(p.len(), s.len())))
                } else if name == "removesuffix" && !p.text.is_empty() && s.text.ends_with(p.text.as_str()) {
                    Ok(Value::Str(s.slice_bytes(0, s.len() - p.len())))
                } else {
                    Ok(Value::Str(s.clone()))
                }
            }
            "isdigit" => Ok(Value::Bool(!s.is_empty() && s.text.chars().all(|c| c.is_ascii_digit()))),
            "isalpha" => Ok(Value::Bool(!s.is_empty() && s.text.chars().all(|c| c.is_alphabetic()))),
            "isalnum" => Ok(Value::Bool(!s.is_empty() && s.text.chars().all(|c| c.is_alphanumeric()))),
            "isspace" => Ok(Value::Bool(!s.is_empty() && s.text.chars().all(is_ws))),
            "isupper" => Ok(Value::Bool(s.text.chars().any(|c| c.is_uppercase()) && !s.text.chars().any(|c| c.is_lowercase()))),
            "islower" => Ok(Value::Bool(s.text.chars().any(|c| c.is_lowercase()) && !s.text.chars().any(|c| c.is_uppercase()))),
            other => Err(JinjaError::runtime(format!("a string has no method '{other}'"))),
        }
    }

    fn list_method(&mut self, l: &Rc<RefCell<Vec<Value>>>, name: &str, args: Args) -> JResult<Value> {
        match name {
            "append" => {
                let x = args.pos.first().cloned().ok_or_else(|| JinjaError::runtime("'append' needs a value"))?;
                if l.borrow().len() >= 1_000_000 {
                    return Err(JinjaError::limit("a list with more than 1000000 items"));
                }
                l.borrow_mut().push(x);
                Ok(Value::None)
            }
            "pop" => {
                let idx = a_int(&args, 0, "index").unwrap_or(-1);
                let mut v = l.borrow_mut();
                let n = v.len() as i64;
                let i = if idx < 0 { n + idx } else { idx };
                if i < 0 || i >= n {
                    return Err(JinjaError::runtime("pop from an empty list or index out of range"));
                }
                Ok(v.remove(i as usize))
            }
            "extend" => {
                let src = args.pos.first().cloned().ok_or_else(|| JinjaError::runtime("'extend' needs an iterable"))?;
                let items = self.iterate(&src)?;
                if l.borrow().len() + items.len() > 1_000_000 {
                    return Err(JinjaError::limit("a list with more than 1000000 items"));
                }
                l.borrow_mut().extend(items);
                Ok(Value::None)
            }
            "insert" => {
                let idx = a_int(&args, 0, "index").ok_or_else(|| JinjaError::runtime("'insert' needs an integer index"))?;
                let x = args.pos.get(1).cloned().ok_or_else(|| JinjaError::runtime("'insert' needs a value"))?;
                let mut v = l.borrow_mut();
                let n = v.len() as i64;
                let i = if idx < 0 { (n + idx).max(0) } else { idx.min(n) };
                v.insert(i as usize, x);
                Ok(Value::None)
            }
            "copy" => Ok(Value::list(l.borrow().clone())),
            "reverse" => {
                l.borrow_mut().reverse();
                Ok(Value::None)
            }
            "clear" => {
                l.borrow_mut().clear();
                Ok(Value::None)
            }
            "index" => {
                let x = args.pos.first().cloned().ok_or_else(|| JinjaError::runtime("'index' needs a value"))?;
                match l.borrow().iter().position(|y| values_equal(y, &x)) {
                    Some(p) => Ok(Value::Int(p as i64)),
                    None => Err(JinjaError::runtime("the value is not in the list")),
                }
            }
            "count" => {
                let x = args.pos.first().cloned().ok_or_else(|| JinjaError::runtime("'count' needs a value"))?;
                Ok(Value::Int(l.borrow().iter().filter(|y| values_equal(y, &x)).count() as i64))
            }
            other => Err(JinjaError::runtime(format!("a list has no method '{other}'"))),
        }
    }

    fn dict_method(&mut self, d: &Rc<RefCell<Dict>>, name: &str, args: Args) -> JResult<Value> {
        let key_of = |v: Option<&Value>| -> Option<String> {
            match v {
                Some(Value::Str(k)) => Some(k.text.clone()),
                Some(Value::Int(i)) => Some(i.to_string()),
                _ => None,
            }
        };
        match name {
            "get" => {
                let default = args.get(1, "default").cloned().unwrap_or(Value::None);
                let found = key_of(args.pos.first()).and_then(|k| d.borrow().get(&k).cloned());
                Ok(found.unwrap_or(default))
            }
            "items" => Ok(Value::list(d.borrow().items.iter().map(|(k, v)| Value::list(vec![Value::Str(k.clone()), v.clone()])).collect())),
            "keys" => Ok(Value::list(d.borrow().items.iter().map(|(k, _)| Value::Str(k.clone())).collect())),
            "values" => Ok(Value::list(d.borrow().items.iter().map(|(_, v)| v.clone()).collect())),
            "update" => {
                if let Some(Value::Dict(o) | Value::Namespace(o)) = args.pos.first() {
                    let items = o.borrow().items.clone();
                    for (k, v) in items {
                        d.borrow_mut().set(k, v);
                    }
                }
                for (k, v) in args.kw {
                    d.borrow_mut().set(JStr::lit(k), v);
                }
                Ok(Value::None)
            }
            "pop" => {
                let k = key_of(args.pos.first()).ok_or_else(|| JinjaError::runtime("'pop' needs a string key"))?;
                let removed = d.borrow_mut().remove(&k);
                match (removed, args.pos.get(1)) {
                    (Some(v), _) => Ok(v),
                    (None, Some(dflt)) => Ok(dflt.clone()),
                    (None, None) => Err(JinjaError::runtime(format!("the key '{k}' is not in the dict"))),
                }
            }
            "setdefault" => {
                let k = key_of(args.pos.first()).ok_or_else(|| JinjaError::runtime("'setdefault' needs a string key"))?;
                let existing = d.borrow().get(&k).cloned();
                match existing {
                    Some(v) => Ok(v),
                    None => {
                        let dflt = args.pos.get(1).cloned().unwrap_or(Value::None);
                        d.borrow_mut().set(JStr::lit(k), dflt.clone());
                        Ok(dflt)
                    }
                }
            }
            "copy" => Ok(Value::dict(d.borrow().clone())),
            "clear" => {
                d.borrow_mut().items.clear();
                Ok(Value::None)
            }
            other => {
                let stored = d.borrow().get(other).cloned();
                match stored {
                    Some(Value::Macro(m)) => self.call_macro(&m, args, None),
                    _ => Err(JinjaError::runtime(format!("a mapping has no method '{other}'"))),
                }
            }
        }
    }

    // ------------------------------------------------------------------ global functions

    pub(super) fn call_builtin(&mut self, name: &str, args: Args) -> JResult<Value> {
        self.tick()?;
        match name {
            "range" => {
                let ints: Vec<i64> = args.pos.iter().map(|v| as_i64(v).ok_or_else(|| JinjaError::runtime("'range' needs integers"))).collect::<JResult<Vec<i64>>>()?;
                let (start, stop, step) = match ints.len() {
                    1 => (0i64, ints[0], 1i64),
                    2 => (ints[0], ints[1], 1),
                    3 => (ints[0], ints[1], ints[2]),
                    _ => return Err(JinjaError::runtime("'range' takes 1 to 3 arguments")),
                };
                if step == 0 {
                    return Err(JinjaError::runtime("the step of 'range' cannot be zero"));
                }
                let (a, b, s) = (start as i128, stop as i128, step as i128);
                let count: i128 = if s > 0 {
                    if b <= a {
                        0
                    } else {
                        (b - a + s - 1) / s
                    }
                } else if a <= b {
                    0
                } else {
                    (a - b + (-s) - 1) / (-s)
                };
                if count > self.limits.max_range as i128 {
                    return Err(JinjaError::limit(format!("a range of more than {} items", self.limits.max_range)));
                }
                let mut v = Vec::with_capacity(count as usize);
                let mut cur = start;
                for _ in 0..count {
                    v.push(Value::Int(cur));
                    cur = cur.saturating_add(step);
                }
                Ok(Value::list(v))
            }
            "namespace" => {
                let mut d = Dict::new();
                if let Some(Value::Dict(src) | Value::Namespace(src)) = args.pos.first() {
                    for (k, v) in src.borrow().items.iter() {
                        d.set(k.clone(), v.clone());
                    }
                }
                for (k, v) in args.kw {
                    d.set(JStr::lit(k), v);
                }
                Ok(Value::Namespace(Rc::new(RefCell::new(d))))
            }
            "dict" => {
                let mut d = Dict::new();
                match args.pos.first() {
                    Some(Value::Dict(src) | Value::Namespace(src)) => {
                        for (k, v) in src.borrow().items.iter() {
                            d.set(k.clone(), v.clone());
                        }
                    }
                    Some(Value::List(l)) => {
                        for p in l.borrow().iter() {
                            match p {
                                Value::List(kv) if kv.borrow().len() == 2 => {
                                    let kv = kv.borrow();
                                    match &kv[0] {
                                        Value::Str(k) => d.set(k.clone(), kv[1].clone()),
                                        _ => return Err(JinjaError::runtime("'dict' keys must be strings")),
                                    }
                                }
                                _ => return Err(JinjaError::runtime("'dict' needs a list of pairs")),
                            }
                        }
                    }
                    Some(other) => return Err(JinjaError::runtime(format!("'dict' cannot be built from {}", other.type_name()))),
                    None => {}
                }
                for (k, v) in args.kw {
                    d.set(JStr::lit(k), v);
                }
                Ok(Value::dict(d))
            }
            "raise_exception" => {
                let msg = args.get(0, "message").map(|v| v.to_text()).unwrap_or_else(|| "the template raised an exception".to_string());
                if super::plant(10) {
                    return Ok(Value::Undefined); // planted defect: raise_exception is swallowed
                }
                Err(JinjaError::raised(msg))
            }
            "strftime_now" => {
                let f = a_str(&args, 0, "format").ok_or_else(|| JinjaError::runtime("'strftime_now' needs a format string"))?;
                Ok(Value::lit(&strftime(&f.text, &self.now)))
            }
            other => Err(JinjaError::runtime(format!("the function '{other}' does not exist"))),
        }
    }

    // ------------------------------------------------------------------ formatting

    /// `"%s %d" % args` (a list stands for a tuple). Only the plain conversions `%s %r %d %i %f %%` are supported.
    pub(super) fn percent_format(&mut self, fmt: &JStr, arg: &Value) -> JResult<JStr> {
        let args: Vec<Value> = match arg {
            Value::List(l) => l.borrow().clone(),
            other => vec![other.clone()],
        };
        let mut out = String::new();
        let mut used = 0usize;
        let mut it = fmt.text.chars();
        while let Some(c) = it.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            let spec = it.next().ok_or_else(|| JinjaError::runtime("incomplete format"))?;
            if spec == '%' {
                out.push('%');
                continue;
            }
            let v = args.get(used).ok_or_else(|| JinjaError::runtime("not enough arguments for the format string"))?;
            used += 1;
            match spec {
                's' => out.push_str(&v.to_text()),
                'r' => out.push_str(&v.repr()),
                'd' | 'i' => match v {
                    Value::Int(i) => out.push_str(&i.to_string()),
                    Value::Bool(b) => out.push_str(if *b { "1" } else { "0" }),
                    Value::Float(f) if f.is_finite() && f.abs() < 9.0e18 => out.push_str(&(f.trunc() as i64).to_string()),
                    other => return Err(JinjaError::runtime(format!("%{spec} needs a number, got {}", other.type_name()))),
                },
                'f' => match as_f64(v) {
                    Some(f) => out.push_str(&format!("{f:.6}")),
                    None => return Err(JinjaError::runtime(format!("%f needs a number, got {}", v.type_name()))),
                },
                other => return Err(JinjaError::unsupported(format!("the format conversion '%{other}' is not supported"))),
            }
            self.check_size(out.len())?;
        }
        if used < args.len() {
            return Err(JinjaError::runtime("not all arguments were converted during string formatting"));
        }
        let data = fmt.has_data() || args.iter().any(|v| v.contains_data());
        Ok(JStr::from_flag(out, data))
    }

    /// `"{} {0} {name}".format(...)`; a format spec after `:` is not supported.
    fn str_format(&mut self, fmt: &JStr, args: &Args) -> JResult<JStr> {
        let mut out = String::new();
        let chars: Vec<char> = fmt.text.chars().collect();
        let mut i = 0usize;
        let mut auto = 0usize;
        let mut data = fmt.has_data();
        while i < chars.len() {
            let c = chars[i];
            if c == '{' {
                if i + 1 < chars.len() && chars[i + 1] == '{' {
                    out.push('{');
                    i += 2;
                    continue;
                }
                let close = chars[i..].iter().position(|&x| x == '}').ok_or_else(|| JinjaError::runtime("a '{' in the format string is never closed"))? + i;
                let field: String = chars[i + 1..close].iter().collect();
                i = close + 1;
                if field.contains(':') || field.contains('!') {
                    return Err(JinjaError::unsupported("format specs and conversions inside '{}' are not supported"));
                }
                let (head, rest) = match field.find(&['.', '['][..]) {
                    Some(p) => (field[..p].to_string(), field[p..].to_string()),
                    None => (field.clone(), String::new()),
                };
                let mut v = if head.is_empty() {
                    let v = args.pos.get(auto).cloned().ok_or_else(|| JinjaError::runtime("not enough arguments for the format string"))?;
                    auto += 1;
                    v
                } else if let Ok(n) = head.parse::<usize>() {
                    args.pos.get(n).cloned().ok_or_else(|| JinjaError::runtime("the format string uses an argument that was not given"))?
                } else {
                    args.kw.iter().find(|(k, _)| *k == head).map(|(_, v)| v.clone()).ok_or_else(|| JinjaError::runtime(format!("the format string uses '{head}', which was not given")))?
                };
                let mut r = rest.as_str();
                while !r.is_empty() {
                    if let Some(after) = r.strip_prefix('.') {
                        let end = after.find(&['.', '['][..]).unwrap_or(after.len());
                        v = super::builtins::lookup_attr(&v, &after[..end]);
                        r = &after[end..];
                    } else if let Some(after) = r.strip_prefix('[') {
                        let end = after.find(']').ok_or_else(|| JinjaError::runtime("a '[' in the format field is never closed"))?;
                        v = super::builtins::lookup_attr(&v, &after[..end]);
                        r = &after[end + 1..];
                    } else {
                        return Err(JinjaError::runtime("bad format field"));
                    }
                }
                let t = v.to_jstr();
                data = data || t.has_data();
                out.push_str(&t.text);
            } else if c == '}' {
                if i + 1 < chars.len() && chars[i + 1] == '}' {
                    out.push('}');
                    i += 2;
                } else {
                    return Err(JinjaError::runtime("a single '}' in the format string"));
                }
            } else {
                out.push(c);
                i += 1;
            }
            self.check_size(out.len())?;
        }
        Ok(JStr::from_flag(out, data))
    }
}
