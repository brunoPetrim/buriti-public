//! Builtin filters and tests (`impl Interp`). Methods, global functions and the string formatting helpers are in `methods.rs`.
//!
//! A filter that only reorders or selects keeps the data tags exactly; a filter that rewrites text (`upper`, `replace`, `center`, ...)
//! marks its whole result as data when any input byte was data (see `jstr.rs`).

use std::cmp::Ordering;

use super::error::{JResult, JinjaError};
use super::eval::{merge_sort, Args, Interp};
use super::jstr::JStr;
use super::value::*;

pub(super) fn a_str<'a>(args: &'a Args, idx: usize, name: &str) -> Option<&'a JStr> {
    match args.get(idx, name)? {
        Value::Str(s) => Some(s),
        _ => None,
    }
}

pub(super) fn a_int(args: &Args, idx: usize, name: &str) -> Option<i64> {
    match args.get(idx, name)? {
        Value::Int(i) => Some(*i),
        Value::Bool(b) => Some(i64::from(*b)),
        _ => None,
    }
}

pub(super) fn a_bool(args: &Args, idx: usize, name: &str, default: bool) -> bool {
    args.get(idx, name).map(|v| v.is_true()).unwrap_or(default)
}

/// `obj.key` / `obj[0]` for a dotted path of a filter (`attribute='a.b'`); a missing piece is undefined, never an error.
pub(super) fn lookup_attr(v: &Value, key: &str) -> Value {
    match v {
        Value::Dict(d) | Value::Namespace(d) => d.borrow().get(key).cloned().unwrap_or(Value::Undefined),
        Value::List(l) => match key.parse::<i64>() {
            Ok(i) => {
                let l = l.borrow();
                let n = l.len() as i64;
                let idx = if i < 0 { n + i } else { i };
                if idx < 0 || idx >= n {
                    Value::Undefined
                } else {
                    l[idx as usize].clone()
                }
            }
            Err(_) => Value::Undefined,
        },
        _ => Value::Undefined,
    }
}

pub(super) fn attr_path(v: &Value, path: &str) -> Value {
    let mut cur = v.clone();
    for part in path.split('.') {
        cur = lookup_attr(&cur, part);
    }
    cur
}

fn pair(k: &JStr, v: &Value) -> Value {
    Value::list(vec![Value::Str(k.clone()), v.clone()])
}

fn fold_case(v: &Value, case_sensitive: bool) -> Value {
    match v {
        Value::Str(s) if !case_sensitive => Value::Str(JStr::lit(s.text.to_lowercase())),
        other => other.clone(),
    }
}

fn py_title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_alpha = false;
    for c in s.chars() {
        if c.is_alphabetic() {
            if prev_alpha {
                out.extend(c.to_lowercase());
            } else {
                out.extend(c.to_uppercase());
            }
            prev_alpha = true;
        } else {
            out.push(c);
            prev_alpha = false;
        }
    }
    out
}

fn py_capitalize(s: &str) -> String {
    let mut it = s.chars();
    match it.next() {
        None => String::new(),
        Some(f) => {
            let mut out: String = f.to_uppercase().collect();
            out.push_str(&it.as_str().to_lowercase());
            out
        }
    }
}

/// Python `str.splitlines()`.
pub(super) fn split_lines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'\n' {
            out.push(&s[start..i]);
            i += 1;
            start = i;
        } else if b[i] == b'\r' {
            out.push(&s[start..i]);
            i += 1;
            if i < b.len() && b[i] == b'\n' {
                i += 1;
            }
            start = i;
        } else {
            i += 1;
        }
    }
    if start < b.len() {
        out.push(&s[start..]);
    }
    out
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

fn escape_html(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&#34;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

impl Interp {
    pub(super) fn length_of(&self, v: &Value) -> JResult<usize> {
        match v {
            Value::Str(s) => Ok(s.char_len()),
            Value::List(l) => Ok(l.borrow().len()),
            Value::Dict(d) | Value::Namespace(d) => Ok(d.borrow().len()),
            Value::Undefined => Ok(0),
            other => Err(JinjaError::runtime(format!("a value of type '{}' has no length", other.type_name()))),
        }
    }

    /// Strip helper shared by the filter and the methods.
    pub(super) fn strip_with(&self, s: &JStr, chars: Option<&JStr>, left: bool, right: bool) -> JStr {
        match chars {
            Some(c) => {
                let set = c.text.clone();
                s.trim_matches(left, right, &move |ch: char| set.contains(ch))
            }
            None => s.trim_matches(left, right, &|ch: char| ch.is_whitespace()),
        }
    }

    pub(super) fn apply_filter(&mut self, name: &str, v: Value, args: Args) -> JResult<Value> {
        self.tick()?;
        match name {
            "length" | "count" => Ok(Value::Int(self.length_of(&v)? as i64)),
            "string" => Ok(Value::Str(v.to_jstr())),
            "trim" => {
                let s = v.to_jstr();
                let chars = a_str(&args, 0, "chars").cloned();
                Ok(Value::Str(self.strip_with(&s, chars.as_ref(), true, true)))
            }
            "lower" => {
                let s = v.to_jstr();
                Ok(Value::Str(s.transformed(s.text.to_lowercase())))
            }
            "upper" => {
                let s = v.to_jstr();
                Ok(Value::Str(s.transformed(s.text.to_uppercase())))
            }
            "title" => {
                let s = v.to_jstr();
                Ok(Value::Str(s.transformed(py_title(&s.text))))
            }
            "capitalize" => {
                let s = v.to_jstr();
                Ok(Value::Str(s.transformed(py_capitalize(&s.text))))
            }
            "replace" => {
                let s = v.to_jstr();
                let old = a_str(&args, 0, "old").map(|x| x.text.clone()).ok_or_else(|| JinjaError::runtime("replace needs the text to replace"))?;
                let new = a_str(&args, 1, "new").cloned().ok_or_else(|| JinjaError::runtime("replace needs the replacement text"))?;
                let count = a_int(&args, 2, "count").unwrap_or(-1);
                // refuse before building a result past the cap
                let hits = if old.is_empty() { s.char_len() + 1 } else { s.text.matches(old.as_str()).count() };
                let hits = if count >= 0 { hits.min(count as usize) } else { hits };
                self.check_size(s.len().saturating_add(hits.saturating_mul(new.len())))?;
                let text = if count < 0 { s.text.replace(old.as_str(), &new.text) } else { s.text.replacen(old.as_str(), &new.text, count as usize) };
                self.check_size(text.len())?;
                Ok(Value::Str(JStr::from_flag(text, s.has_data() || new.has_data())))
            }
            "join" => {
                let sep = a_str(&args, 0, "d").cloned().unwrap_or_default();
                let attr = a_str(&args, 1, "attribute").map(|s| s.text.clone());
                let items = self.iterate(&v)?;
                let mut out = JStr::default();
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(&sep);
                    }
                    let item = match &attr {
                        Some(a) => attr_path(it, a),
                        None => it.clone(),
                    };
                    out.push(&item.to_jstr());
                    self.check_size(out.len())?;
                }
                Ok(Value::Str(out))
            }
            "first" | "last" => {
                let first = name == "first";
                match &v {
                    Value::List(l) => {
                        let l = l.borrow();
                        let x = if first { l.first().cloned() } else { l.last().cloned() };
                        Ok(x.unwrap_or(Value::Undefined))
                    }
                    Value::Str(s) => {
                        let n = s.char_len();
                        if n == 0 {
                            return Ok(Value::Undefined);
                        }
                        let i = if first { 0 } else { n - 1 };
                        Ok(Value::Str(s.slice_chars(i, i + 1)))
                    }
                    Value::Undefined => Ok(Value::Undefined),
                    other => Err(JinjaError::runtime(format!("'{name}' needs a list or a string, got {}", other.type_name()))),
                }
            }
            "list" => Ok(Value::list(self.iterate(&v)?)),
            "default" | "d" => {
                if super::plant(12) {
                    return Ok(v);
                }
                let d = args.get(0, "default_value").cloned().unwrap_or_else(|| Value::lit(""));
                let boolean = a_bool(&args, 1, "boolean", false);
                if matches!(v, Value::Undefined) || (boolean && !v.is_true()) {
                    Ok(d)
                } else {
                    Ok(v)
                }
            }
            "tojson" => {
                let mut o = JsonOpts::default();
                match args.get(0, "indent") {
                    Some(Value::Int(i)) => o.indent = Some((*i).clamp(0, 16) as usize),
                    _ => {}
                }
                if let Some((_, x)) = args.kw.iter().find(|(k, _)| k == "ensure_ascii") {
                    o.ensure_ascii = x.is_true();
                }
                if let Some((_, x)) = args.kw.iter().find(|(k, _)| k == "sort_keys") {
                    o.sort_keys = x.is_true();
                }
                if let Some((_, Value::List(l))) = args.kw.iter().find(|(k, _)| k == "separators") {
                    let l = l.borrow();
                    if let (Some(Value::Str(a)), Some(Value::Str(b))) = (l.first(), l.get(1)) {
                        o.item_sep = Some(a.text.clone());
                        o.key_sep = Some(b.text.clone());
                    }
                }
                let text = dump_json(&v, &o).map_err(JinjaError::runtime)?;
                self.check_size(text.len())?;
                Ok(Value::Str(JStr::from_flag(text, v.contains_data())))
            }
            "items" => match &v {
                Value::Dict(d) | Value::Namespace(d) => Ok(Value::list(d.borrow().items.iter().map(|(k, x)| pair(k, x)).collect())),
                Value::Undefined => Ok(Value::list(Vec::new())),
                other => Err(JinjaError::runtime(format!("'items' needs a mapping, got {}", other.type_name()))),
            },
            "keys" => match &v {
                Value::Dict(d) | Value::Namespace(d) => Ok(Value::list(d.borrow().items.iter().map(|(k, _)| Value::Str(k.clone())).collect())),
                Value::Undefined => Ok(Value::list(Vec::new())),
                other => Err(JinjaError::runtime(format!("'keys' needs a mapping, got {}", other.type_name()))),
            },
            "values" => match &v {
                Value::Dict(d) | Value::Namespace(d) => Ok(Value::list(d.borrow().items.iter().map(|(_, x)| x.clone()).collect())),
                Value::Undefined => Ok(Value::list(Vec::new())),
                other => Err(JinjaError::runtime(format!("'values' needs a mapping, got {}", other.type_name()))),
            },
            "int" => {
                let default = args.get(0, "default").and_then(as_i64).unwrap_or(0);
                Ok(Value::Int(match &v {
                    Value::Int(i) => *i,
                    Value::Bool(b) => i64::from(*b),
                    Value::Float(f) if f.is_finite() && f.abs() < 9.0e18 => f.trunc() as i64,
                    Value::Str(s) => {
                        let t = s.text.trim();
                        match t.parse::<i64>() {
                            Ok(i) => i,
                            Err(_) => match t.parse::<f64>() {
                                Ok(f) if f.is_finite() && f.abs() < 9.0e18 => f.trunc() as i64,
                                _ => default,
                            },
                        }
                    }
                    _ => default,
                }))
            }
            "float" => {
                let default = args.get(0, "default").and_then(as_f64).unwrap_or(0.0);
                Ok(Value::Float(match &v {
                    Value::Int(_) | Value::Bool(_) | Value::Float(_) => as_f64(&v).unwrap_or(default),
                    Value::Str(s) => s.text.trim().parse::<f64>().unwrap_or(default),
                    _ => default,
                }))
            }
            "abs" => match &v {
                Value::Int(i) => i.checked_abs().map(Value::Int).ok_or_else(|| JinjaError::runtime("integer overflow")),
                Value::Bool(b) => Ok(Value::Int(i64::from(*b))),
                Value::Float(f) => Ok(Value::Float(f.abs())),
                other => Err(JinjaError::runtime(format!("'abs' needs a number, got {}", other.type_name()))),
            },
            "round" => {
                let precision = a_int(&args, 0, "precision").unwrap_or(0).clamp(-15, 15);
                let method = a_str(&args, 1, "method").map(|s| s.text.clone()).unwrap_or_else(|| "common".to_string());
                let x = as_f64(&v).ok_or_else(|| JinjaError::runtime(format!("'round' needs a number, got {}", v.type_name())))?;
                let f = 10f64.powi(precision as i32);
                let y = x * f;
                let r = match method.as_str() {
                    "ceil" => y.ceil(),
                    "floor" => y.floor(),
                    _ => round_half_even(y),
                };
                Ok(Value::Float(r / f))
            }
            "batch" => {
                let n = a_int(&args, 0, "linecount").unwrap_or(1).max(1) as usize;
                let fill = args.get(1, "fill_with").cloned();
                // With a fill value the last row grows to `n` items: bound `n` itself (a60 PARSE-01).
                if fill.is_some() && n > self.limits.max_range && !super::plant(19) {
                    return Err(JinjaError::limit(format!("a batch of more than {} items", self.limits.max_range)));
                }
                let items = self.iterate(&v)?;
                let mut out: Vec<Value> = Vec::new();
                let mut cur: Vec<Value> = Vec::new();
                for it in items {
                    cur.push(it);
                    if cur.len() == n {
                        out.push(Value::list(std::mem::take(&mut cur)));
                    }
                }
                if !cur.is_empty() {
                    if let Some(f) = fill {
                        while cur.len() < n {
                            cur.push(f.clone());
                        }
                    }
                    out.push(Value::list(cur));
                }
                Ok(Value::list(out))
            }
            "map" => {
                let items = self.iterate(&v)?;
                let mut out: Vec<Value> = Vec::new();
                if let Some((_, Value::Str(attr))) = args.kw.iter().find(|(k, _)| k == "attribute") {
                    let default = args.kw.iter().find(|(k, _)| k == "default").map(|(_, x)| x.clone());
                    for it in items {
                        let r = attr_path(&it, &attr.text);
                        out.push(match (&r, &default) {
                            (Value::Undefined, Some(d)) => d.clone(),
                            _ => r,
                        });
                    }
                } else {
                    let fname = match args.pos.first() {
                        Some(Value::Str(s)) => s.text.clone(),
                        _ => return Err(JinjaError::runtime("'map' needs the name of a filter or attribute=...")),
                    };
                    let rest = Args { pos: args.pos[1..].to_vec(), kw: args.kw.clone() };
                    for it in items {
                        out.push(self.apply_filter(&fname, it, rest.clone())?);
                    }
                }
                Ok(Value::list(out))
            }
            "select" | "reject" | "selectattr" | "rejectattr" => self.select_filter(name, v, args),
            "reverse" => match &v {
                Value::List(l) => {
                    let mut x = l.borrow().clone();
                    x.reverse();
                    Ok(Value::list(x))
                }
                Value::Str(s) => {
                    let rev: String = s.text.chars().rev().collect();
                    Ok(Value::Str(s.transformed(rev)))
                }
                Value::Undefined => Ok(Value::list(Vec::new())),
                other => Err(JinjaError::runtime(format!("'reverse' needs a list or a string, got {}", other.type_name()))),
            },
            "sort" => {
                let reverse = a_bool(&args, 0, "reverse", false);
                let case_sensitive = a_bool(&args, 1, "case_sensitive", false);
                let attr = a_str(&args, 2, "attribute").map(|s| s.text.clone());
                let items = self.iterate(&v)?;
                self.sort_items(items, attr.as_deref(), case_sensitive, reverse)
            }
            "unique" => {
                let case_sensitive = a_bool(&args, 0, "case_sensitive", false);
                let attr = a_str(&args, 1, "attribute").map(|s| s.text.clone());
                let items = self.iterate(&v)?;
                let mut seen: Vec<Value> = Vec::new();
                let mut out: Vec<Value> = Vec::new();
                for it in items {
                    let key = fold_case(&match &attr {
                        Some(a) => attr_path(&it, a),
                        None => it.clone(),
                    }, case_sensitive);
                    if !seen.iter().any(|s| values_equal(s, &key)) {
                        seen.push(key);
                        out.push(it);
                        if seen.len() > 20_000 {
                            return Err(JinjaError::limit("'unique' over too many items"));
                        }
                    }
                }
                Ok(Value::list(out))
            }
            "dictsort" => {
                let case_sensitive = a_bool(&args, 0, "case_sensitive", false);
                let by_value = matches!(a_str(&args, 1, "by"), Some(s) if s.text == "value");
                let reverse = a_bool(&args, 2, "reverse", false);
                let d = match &v {
                    Value::Dict(d) | Value::Namespace(d) => d.borrow().clone(),
                    Value::Undefined => Dict::new(),
                    other => return Err(JinjaError::runtime(format!("'dictsort' needs a mapping, got {}", other.type_name()))),
                };
                let pairs: Vec<Value> = d.items.iter().map(|(k, x)| pair(k, x)).collect();
                let mut cmp = |a: &Value, b: &Value| -> JResult<Ordering> {
                    let ka = fold_case(&lookup_attr(a, if by_value { "1" } else { "0" }), case_sensitive);
                    let kb = fold_case(&lookup_attr(b, if by_value { "1" } else { "0" }), case_sensitive);
                    let o = compare_values(&ka, &kb).map_err(JinjaError::runtime)?;
                    Ok(if reverse { o.reverse() } else { o })
                };
                Ok(Value::list(merge_sort(pairs, &mut cmp)?))
            }
            "min" | "max" => {
                let case_sensitive = a_bool(&args, 0, "case_sensitive", false);
                let attr = a_str(&args, 1, "attribute").map(|s| s.text.clone());
                let items = self.iterate(&v)?;
                let mut best: Option<(Value, Value)> = None;
                for it in items {
                    let key = fold_case(&match &attr {
                        Some(a) => attr_path(&it, a),
                        None => it.clone(),
                    }, case_sensitive);
                    best = match best {
                        None => Some((key, it)),
                        Some((bk, bv)) => {
                            let o = compare_values(&key, &bk).map_err(JinjaError::runtime)?;
                            let better = if name == "min" { o == Ordering::Less } else { o == Ordering::Greater };
                            if better {
                                Some((key, it))
                            } else {
                                Some((bk, bv))
                            }
                        }
                    };
                }
                Ok(best.map(|(_, x)| x).unwrap_or(Value::Undefined))
            }
            "sum" => {
                let attr = a_str(&args, 0, "attribute").map(|s| s.text.clone());
                let mut acc = args.get(1, "start").cloned().unwrap_or(Value::Int(0));
                for it in self.iterate(&v)? {
                    let x = match &attr {
                        Some(a) => attr_path(&it, a),
                        None => it,
                    };
                    acc = self.binop(super::ast::BinOp::Add, &acc, &x)?;
                }
                Ok(acc)
            }
            "center" => {
                let s = v.to_jstr();
                let width = a_int(&args, 0, "width").unwrap_or(80).clamp(0, 1_000_000) as usize;
                let n = s.char_len();
                if width <= n {
                    return Ok(Value::Str(s));
                }
                let pad = width - n;
                let left = pad / 2 + (pad & width & 1);
                let right = pad - left;
                let text = format!("{}{}{}", " ".repeat(left), s.text, " ".repeat(right));
                Ok(Value::Str(s.transformed(text)))
            }
            "indent" => {
                let s = v.to_jstr();
                let ind: String = match args.get(0, "width") {
                    Some(Value::Str(x)) => x.text.clone(),
                    Some(Value::Int(n)) => " ".repeat((*n).clamp(0, 1000) as usize),
                    _ => "    ".to_string(),
                };
                let first = a_bool(&args, 1, "first", false);
                let blank = a_bool(&args, 2, "blank", false);
                let lines = split_lines(&s.text);
                self.check_size(s.len().saturating_add(lines.len().saturating_mul(ind.len())))?;
                let mut rv = String::new();
                if blank {
                    rv = lines.join(&format!("\n{ind}"));
                } else if let Some((head, rest)) = lines.split_first() {
                    rv.push_str(head);
                    for l in rest {
                        rv.push('\n');
                        if !l.is_empty() {
                            rv.push_str(&ind);
                        }
                        rv.push_str(l);
                    }
                }
                if first {
                    rv = format!("{ind}{rv}");
                }
                self.check_size(rv.len())?;
                Ok(Value::Str(s.transformed(rv)))
            }
            "safe" => Ok(v),
            "escape" | "e" => {
                let s = v.to_jstr();
                Ok(Value::Str(s.transformed(escape_html(&s.text))))
            }
            "format" => {
                let fmt = v.to_jstr();
                let arg = Value::list(args.pos.clone());
                Ok(Value::Str(self.percent_format(&fmt, &arg)?))
            }
            "attr" => {
                let key = a_str(&args, 0, "name").map(|s| s.text.clone()).ok_or_else(|| JinjaError::runtime("'attr' needs a name"))?;
                Ok(lookup_attr(&v, &key))
            }
            other => Err(JinjaError::unsupported(format!("the filter '{other}' is not supported"))),
        }
    }

    fn select_filter(&mut self, name: &str, v: Value, args: Args) -> JResult<Value> {
        let with_attr = name == "selectattr" || name == "rejectattr";
        let want = name == "select" || name == "selectattr";
        let items = self.iterate(&v)?;
        let (attr, test_idx) = if with_attr {
            match args.pos.first() {
                Some(Value::Str(s)) => (Some(s.text.clone()), 1usize),
                _ => return Err(JinjaError::runtime(format!("'{name}' needs an attribute name"))),
            }
        } else {
            (None, 0usize)
        };
        let test_name: Option<String> = match args.pos.get(test_idx) {
            Some(Value::Str(s)) => Some(s.text.clone()),
            _ => None,
        };
        let test_args: Vec<Value> = if args.pos.len() > test_idx + 1 { args.pos[test_idx + 1..].to_vec() } else { Vec::new() };
        let mut out: Vec<Value> = Vec::new();
        for it in items {
            let subject = match &attr {
                Some(a) => attr_path(&it, a),
                None => it.clone(),
            };
            let res = match &test_name {
                Some(t) => self.run_test(t, &subject, &test_args)?,
                None => subject.is_true(),
            };
            let mut keep = res == want;
            if with_attr && super::plant(14) {
                keep = !keep; // planted defect: selectattr keeps what it should drop
            }
            if keep {
                out.push(it);
            }
        }
        Ok(Value::list(out))
    }

    fn sort_items(&mut self, items: Vec<Value>, attr: Option<&str>, case_sensitive: bool, reverse: bool) -> JResult<Value> {
        // pair every item with its key, sort the pairs, take the items back
        let keyed: Vec<Value> = items
            .into_iter()
            .map(|it| {
                let k = match attr {
                    Some(a) => attr_path(&it, a),
                    None => it.clone(),
                };
                Value::list(vec![fold_case(&k, case_sensitive), it])
            })
            .collect();
        let mut cmp = |a: &Value, b: &Value| -> JResult<Ordering> {
            let ka = lookup_attr(a, "0");
            let kb = lookup_attr(b, "0");
            let o = compare_values(&ka, &kb).map_err(JinjaError::runtime)?;
            Ok(if reverse { o.reverse() } else { o })
        };
        let sorted = merge_sort(keyed, &mut cmp)?;
        Ok(Value::list(sorted.iter().map(|p| lookup_attr(p, "1")).collect()))
    }

    // ------------------------------------------------------------------ tests

    pub(super) fn run_test(&mut self, name: &str, v: &Value, args: &[Value]) -> JResult<bool> {
        self.tick()?;
        let arg0 = || args.first().cloned().unwrap_or(Value::Undefined);
        Ok(match name {
            "defined" => !matches!(v, Value::Undefined),
            "undefined" => matches!(v, Value::Undefined),
            "none" => matches!(v, Value::None),
            "string" => matches!(v, Value::Str(_)),
            "number" => matches!(v, Value::Int(_) | Value::Float(_) | Value::Bool(_)),
            "integer" => matches!(v, Value::Int(_) | Value::Bool(_)),
            "float" => matches!(v, Value::Float(_)),
            "boolean" => matches!(v, Value::Bool(_)),
            "true" => matches!(v, Value::Bool(true)),
            "false" => matches!(v, Value::Bool(false)),
            "mapping" => matches!(v, Value::Dict(_) | Value::Namespace(_)),
            "iterable" => matches!(v, Value::List(_) | Value::Dict(_) | Value::Str(_) | Value::Namespace(_)),
            "sequence" => matches!(v, Value::List(_) | Value::Str(_) | Value::Dict(_)),
            "callable" => matches!(v, Value::Macro(_) | Value::Builtin(_)),
            "odd" | "even" => match v {
                Value::Int(i) => (i.rem_euclid(2) == 1) == (name == "odd"),
                Value::Bool(b) => (*b) == (name == "odd"),
                other => return Err(JinjaError::runtime(format!("the test '{name}' needs an integer, got {}", other.type_name()))),
            },
            "divisibleby" => match (v, arg0()) {
                (Value::Int(a), Value::Int(b)) => {
                    if b == 0 {
                        return Err(JinjaError::runtime("divisibleby by zero"));
                    }
                    a.checked_rem(b).map(|r| r == 0).unwrap_or(true)
                }
                _ => return Err(JinjaError::runtime("'divisibleby' needs two integers")),
            },
            "eq" | "equalto" => values_equal(v, &arg0()),
            "ne" => !values_equal(v, &arg0()),
            "lt" | "lessthan" => compare_values(v, &arg0()).map_err(JinjaError::runtime)? == Ordering::Less,
            "gt" | "greaterthan" => compare_values(v, &arg0()).map_err(JinjaError::runtime)? == Ordering::Greater,
            "le" => compare_values(v, &arg0()).map_err(JinjaError::runtime)? != Ordering::Greater,
            "ge" => compare_values(v, &arg0()).map_err(JinjaError::runtime)? != Ordering::Less,
            "in" => self.contains(v, &arg0())?,
            "lower" => matches!(v, Value::Str(s) if s.text.chars().any(|c| c.is_lowercase()) && !s.text.chars().any(|c| c.is_uppercase())),
            "upper" => matches!(v, Value::Str(s) if s.text.chars().any(|c| c.is_uppercase()) && !s.text.chars().any(|c| c.is_lowercase())),
            "sameas" => {
                let o = arg0();
                match (v, &o) {
                    (Value::None, Value::None) | (Value::Undefined, Value::Undefined) => true,
                    (Value::Bool(a), Value::Bool(b)) => a == b,
                    (Value::List(a), Value::List(b)) => std::rc::Rc::ptr_eq(a, b),
                    (Value::Dict(a), Value::Dict(b)) | (Value::Namespace(a), Value::Namespace(b)) => std::rc::Rc::ptr_eq(a, b),
                    _ => false,
                }
            }
            "escaped" => false,
            other => return Err(JinjaError::unsupported(format!("the test '{other}' is not supported"))),
        })
    }
}
