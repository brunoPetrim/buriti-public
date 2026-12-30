//! A table of facts where nothing is hidden: every key of the list is always there, with a value or with the short reason why there is none.
//! Pure (std and serde_json only).

use serde_json::{json, Map, Value};

/// This system has no such reading (for example the processor clock on Apple Silicon).
pub const NOT_HERE: &str = "not_on_this_system";
/// The system has it, this computer does not report it (a virtual machine, a disk without a counter).
pub const NOT_REPORTED: &str = "not_reported";
/// Only an administrator may read it; Buriti never asks for that.
pub const NEEDS_ADMIN: &str = "needs_admin";
/// It is the difference of two readings and there is only one so far.
pub const SECOND: &str = "needs_second_reading";
/// A slow source that has not answered yet.
pub const NOT_YET: &str = "not_read_yet";
/// It is only read while a model works on it.
pub const IDLE: &str = "only_while_working";
/// The system refused or gave something that cannot be read.
pub const FAILED: &str = "read_failed";
pub const REASONS: [&str; 7] = [NOT_HERE, NOT_REPORTED, NEEDS_ADMIN, SECOND, NOT_YET, IDLE, FAILED];

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Num(f64),
    Text(String),
    Flag(bool),
    No(&'static str),
}

impl Val {
    pub fn num(&self) -> Option<f64> {
        match self {
            Val::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn flag(&self) -> Option<bool> {
        match self {
            Val::Flag(b) => Some(*b),
            _ => None,
        }
    }
    pub fn text(&self) -> Option<&str> {
        match self {
            Val::Text(t) => Some(t),
            _ => None,
        }
    }
    /// A number rounded to one decimal, or `why` when there is none or it is not a number.
    pub fn of(n: Option<f64>, why: &'static str) -> Val {
        match n {
            Some(n) if n.is_finite() => Val::Num((n * 10.0).round() / 10.0),
            _ => Val::No(why),
        }
    }
    pub fn flag_of(b: Option<bool>, why: &'static str) -> Val {
        b.map_or(Val::No(why), Val::Flag)
    }
    /// One line of printable text of a sane length, or `why`.
    pub fn text_of(t: Option<&str>, why: &'static str) -> Val {
        let clean: String = t.unwrap_or("").chars().filter(|c| !c.is_control()).take(120).collect();
        let clean = clean.trim().to_string();
        if clean.is_empty() {
            Val::No(why)
        } else {
            Val::Text(clean)
        }
    }
    /// `{"v": value}` or `{"na": reason}`.
    pub fn json(&self) -> Value {
        match self {
            Val::Num(n) => json!({ "v": n }),
            Val::Text(t) => json!({ "v": t }),
            Val::Flag(b) => json!({ "v": b }),
            Val::No(why) => json!({ "na": why }),
        }
    }
    pub fn words(&self) -> String {
        match self {
            Val::Num(n) => format!("{n}"),
            Val::Text(t) => t.clone(),
            Val::Flag(b) => if *b { "yes" } else { "no" }.to_string(),
            Val::No(why) => format!("not available ({})", why.replace('_', " ")),
        }
    }
}

/// A fixed list of keys, each with its value. Built with every key "not on this system"; the readers fill in what they can.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    rows: Vec<(&'static str, Val)>,
}

impl Table {
    pub fn new(keys: &[&'static str]) -> Table {
        Table { rows: keys.iter().map(|k| (*k, Val::No(NOT_HERE))).collect() }
    }
    /// A key that is not in the list is a mistake of the program: refused in tests, ignored in the program.
    pub fn set(&mut self, key: &str, v: Val) {
        let row = self.rows.iter_mut().find(|(k, _)| *k == key);
        assert!(!cfg!(test) || row.is_some(), "unknown key {key}");
        if let Some(r) = row {
            r.1 = v;
        }
    }
    pub fn set_all(&mut self, vals: Vec<(&'static str, Val)>) {
        for (k, v) in vals {
            self.set(k, v);
        }
    }
    pub fn get(&self, key: &str) -> &Val {
        static NONE: Val = Val::No(NOT_HERE);
        self.rows.iter().find(|(k, _)| *k == key).map_or(&NONE, |(_, v)| v)
    }
    pub fn num(&self, key: &str) -> Option<f64> {
        self.get(key).num()
    }
    pub fn rows(&self) -> &[(&'static str, Val)] {
        &self.rows
    }
    /// Every key, in the order of the list: `[{"k": key, "v": ...}]` or `[{"k": key, "na": ...}]`.
    pub fn json(&self) -> Value {
        Value::Array(
            self.rows
                .iter()
                .map(|(k, v)| {
                    let mut o = v.json();
                    o["k"] = json!(k);
                    o
                })
                .collect(),
        )
    }
    /// Only the values, for the lines of the flight recorder: `{key: value}`.
    pub fn values(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in &self.rows {
            if !matches!(v, Val::No(_)) {
                m.insert((*k).to_string(), v.json()["v"].clone());
            }
        }
        Value::Object(m)
    }
}
