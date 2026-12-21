//! The query language of the spreadsheet questions (A24-SHEETS): a SAFE, READ-ONLY query written as JSON, checked against the table, and run by
//! this program over the typed table (`crate::sheets::table`). It has no way to write, no loops, no functions of the system, no file or network:
//! the checker refuses everything outside the language with a message in English (which is also what the model is shown when it must retry).
//!
//! ```text
//! { "select": [ {"expr": {"col": "Region"}}, {"agg": "sum", "expr": {"col": "Amount"}, "as": "total"} ],
//!   "where":  {"and": [ {"cmp": "ge", "l": {"col": "Date"}, "r": {"lit": "2024-01-01"}}, {"not": {"empty": {"col": "Amount"}}} ]},
//!   "group_by": [ {"col": "Region"} ],
//!   "order_by": [ {"by": "total", "desc": true} ],
//!   "limit": 5 }
//! ```
//!
//! - Expressions: `{"col": name}`, `{"lit": text | number | true | false}`, `{"fn": year|month|day|weekday|abs|round|lower|upper, "of": expr}`,
//!   `{"op": add|sub|mul|div, "l": expr, "r": expr}` (date minus date is the number of days).
//! - Conditions: `{"and": [..]}`, `{"or": [..]}`, `{"not": c}`, `{"cmp": eq|ne|lt|le|gt|ge, "l": e, "r": e}`, `{"contains": e, "text": s}`,
//!   `{"between": e, "lo": e, "hi": e}` (inclusive), `{"in": e, "values": [lit..]}`, `{"empty": e}`.
//! - Aggregates: count (of rows, or of the non-empty values of an expression), sum, avg, min, max, median. A query with an aggregate or a
//!   `group_by` gives one row per group (one row in all when there is no `group_by`); then every plain select item must be one of the group keys.
//! - Top-k is `order_by` plus `limit`.
//!
//! Semantics (all deliberate, all shown to the person in the plain-words description):
//! - Numbers are exact decimals (`crate::sheets::dec`): a sum of money has no float drift. The average is rounded to 4 decimals (at least 2 plus 2).
//! - Text compares and groups WITHOUT case and without edge spaces (`north` is `North`).
//! - An empty cell is "empty": a comparison with it is false, arithmetic with it is empty, the aggregates skip it, `not` of a false comparison is true.
//! - A literal text is read as a date or a number when the other side of the comparison is one (`"2024-03-01"` against a date column).
//! - Division by zero is empty (not an error). A number that does not fit (more than 28 digits) is an error.
//! - A literal number comes from the JSON text as written (integers exactly, others as the shortest decimal of the double, at most 15 digits).

use std::{cmp::Ordering, collections::HashMap};

use serde_json::{Map, Value as J};

use crate::{
    errcode::coded_owned,
    sheets::{
        dec::{self, Dec},
        plant,
        table::{parse_date_text, parse_number_text, ColType, DateOrder, NumMode, Table, Value},
    },
};

pub const MAX_DEPTH: usize = 8;
pub const MAX_SELECT: usize = 8;
pub const MAX_GROUP: usize = 4;
pub const MAX_ORDER: usize = 3;
pub const MAX_LIMIT: usize = 1000;
pub const DEFAULT_LIMIT: usize = 100;
pub const MAX_IN: usize = 50;
pub const MAX_NODES: usize = 96;
/// Rows a query may scan (the reader caps a table at 100 000 rows, so this is a second fence).
pub const MAX_SCAN: usize = 1_000_000;
/// Source rows that are returned as "the rows used".
pub const USED_ROWS: usize = 20;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Func {
    Year,
    Month,
    Day,
    Weekday,
    Abs,
    Round,
    Lower,
    Upper,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Add,
    Sub,
    Mul,
    Div,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Agg {
    Count,
    Sum,
    Avg,
    Min,
    Max,
    Median,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Col(usize),
    Lit(Value),
    Fn(Func, Box<Expr>),
    Bin(Op, Box<Expr>, Box<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Cond {
    And(Vec<Cond>),
    Or(Vec<Cond>),
    Not(Box<Cond>),
    Cmp(CmpOp, Expr, Expr),
    Contains(Expr, String),
    Between(Expr, Expr, Expr),
    In(Expr, Vec<Value>),
    Empty(Expr),
}

#[derive(Clone, Debug)]
pub struct Item {
    pub agg: Option<Agg>,
    pub expr: Option<Expr>,
    pub name: String,
    pub ty: ColType,
}

#[derive(Clone, Debug)]
pub struct Order {
    pub col: usize,
    pub desc: bool,
}

#[derive(Clone, Debug)]
pub struct Query {
    pub filter: Option<Cond>,
    pub group_by: Vec<Expr>,
    pub select: Vec<Item>,
    pub order_by: Vec<Order>,
    pub limit: usize,
}

impl Query {
    pub fn is_aggregate(&self) -> bool {
        !self.group_by.is_empty() || self.select.iter().any(|i| i.agg.is_some())
    }
}

// ------------------------------------------------------------------------------------------------ checker

type R<T> = Result<T, String>;

fn only_keys(m: &Map<String, J>, allowed: &[&str], what: &str) -> R<()> {
    if plant(8) {
        return Ok(());
    }
    for k in m.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{what}: unknown key \"{k}\"; the allowed keys are {}", allowed.join(", ")));
        }
    }
    Ok(())
}

fn family(t: ColType) -> u8 {
    match t {
        ColType::Int | ColType::Dec => 0,
        ColType::Date => 1,
        ColType::Text => 2,
        ColType::Bool => 3,
    }
}

struct Ctx<'a> {
    t: &'a Table,
    nodes: usize,
    /// The names the query gives to its own select items with "as" (so a refusal can say "that is an alias, not a column").
    aliases: Vec<String>,
}

impl<'a> Ctx<'a> {
    fn node(&mut self) -> R<()> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(format!("the query is too big (more than {MAX_NODES} parts)"));
        }
        Ok(())
    }

    fn column_names(&self) -> String {
        let names: Vec<String> = self.t.cols.iter().take(40).map(|c| format!("\"{}\" ({})", c.name, c.ty.name())).collect();
        names.join(", ")
    }

    fn number_column_names(&self) -> String {
        let names: Vec<String> = self.t.cols.iter().filter(|c| c.ty.is_num()).take(20).map(|c| format!("\"{}\"", c.name)).collect();
        if names.is_empty() {
            "(this table has no number column)".to_string()
        } else {
            names.join(", ")
        }
    }

    fn expr(&mut self, j: &J, depth: usize) -> R<(Expr, ColType)> {
        self.node()?;
        if depth > MAX_DEPTH {
            return Err(format!("expressions are nested more than {MAX_DEPTH} levels"));
        }
        let m = j.as_object().ok_or("an expression must be an object like {\"col\": \"Name\"}")?;
        if let Some(c) = m.get("col") {
            only_keys(m, &["col"], "column")?;
            let name = c.as_str().ok_or("\"col\" must be the name of a column (text)")?;
            return match self.t.find(name) {
                Some(i) => Ok((Expr::Col(i), self.t.cols[i].ty)),
                None => {
                    let alias = if self.aliases.iter().any(|a| a.trim().to_lowercase() == name.trim().to_lowercase()) {
                        format!(" (\"{name}\" is a name you gave a select item with \"as\", not a column of the table; use the real column inside the aggregate)")
                    } else {
                        String::new()
                    };
                    Err(format!("unknown column \"{name}\"{alias}; the columns are: {}", self.column_names()))
                }
            };
        }
        if let Some(l) = m.get("lit") {
            only_keys(m, &["lit"], "literal")?;
            return match l {
                J::String(s) => Ok((Expr::Lit(Value::Text(s.clone())), ColType::Text)),
                J::Bool(b) => Ok((Expr::Lit(Value::Bool(*b)), ColType::Bool)),
                J::Number(n) => {
                    let d = match n.as_i64() {
                        Some(i) => Some(Dec::int(i)),
                        None => Dec::parse_stored(&n.to_string()),
                    };
                    match d {
                        Some(d) => Ok((Expr::Lit(Value::Num(d)), if d.s == 0 { ColType::Int } else { ColType::Dec })),
                        None => Err("a number literal is too large or too small".to_string()),
                    }
                }
                _ => Err("a literal must be text, a number or true/false (use {\"empty\": ...} to test for an empty cell)".to_string()),
            };
        }
        if let Some(f) = m.get("fn") {
            only_keys(m, &["fn", "of"], "function")?;
            let name = f.as_str().ok_or("\"fn\" must be the name of a function")?;
            let func = match name {
                "year" => Func::Year,
                "month" => Func::Month,
                "day" => Func::Day,
                "weekday" => Func::Weekday,
                "abs" => Func::Abs,
                "round" => Func::Round,
                "lower" => Func::Lower,
                "upper" => Func::Upper,
                _ => return Err(format!("unknown function \"{name}\"; the functions are year, month, day, weekday, abs, round, lower, upper")),
            };
            let of = m.get("of").ok_or("a function needs \"of\" (the expression it is applied to)")?;
            let (e, ty) = self.expr(of, depth + 1)?;
            let out = match func {
                Func::Year | Func::Month | Func::Day | Func::Weekday => {
                    if ty != ColType::Date {
                        return Err(format!("\"{name}\" needs a date, but its argument is {}", ty.name()));
                    }
                    ColType::Int
                }
                Func::Abs => {
                    if !ty.is_num() {
                        return Err(format!("\"abs\" needs a number, but its argument is {}", ty.name()));
                    }
                    ty
                }
                Func::Round => {
                    if !ty.is_num() {
                        return Err(format!("\"round\" needs a number, but its argument is {}", ty.name()));
                    }
                    ColType::Int
                }
                Func::Lower | Func::Upper => {
                    if ty != ColType::Text {
                        return Err(format!("\"{name}\" needs text, but its argument is {}", ty.name()));
                    }
                    ColType::Text
                }
            };
            return Ok((Expr::Fn(func, Box::new(e)), out));
        }
        if let Some(o) = m.get("op") {
            only_keys(m, &["op", "l", "r"], "arithmetic")?;
            let name = o.as_str().ok_or("\"op\" must be add, sub, mul or div")?;
            let op = match name {
                "add" => Op::Add,
                "sub" => Op::Sub,
                "mul" => Op::Mul,
                "div" => Op::Div,
                _ => return Err(format!("unknown operation \"{name}\"; the operations are add, sub, mul, div")),
            };
            let (l, lt) = self.expr(m.get("l").ok_or("arithmetic needs \"l\" and \"r\"")?, depth + 1)?;
            let (r, rt) = self.expr(m.get("r").ok_or("arithmetic needs \"l\" and \"r\"")?, depth + 1)?;
            // date minus a literal text: the text is read as a date
            let (l, lt, r, rt) = if op == Op::Sub && ((lt == ColType::Date && matches!(r, Expr::Lit(Value::Text(_)))) || (rt == ColType::Date && matches!(l, Expr::Lit(Value::Text(_))))) {
                let (l2, r2) = self.coerce((l, lt), (r, rt))?;
                (l2, ColType::Date, r2, ColType::Date)
            } else {
                (l, lt, r, rt)
            };
            let out = if op == Op::Sub && lt == ColType::Date && rt == ColType::Date {
                ColType::Int
            } else if lt.is_num() && rt.is_num() {
                if op != Op::Div && lt == ColType::Int && rt == ColType::Int {
                    ColType::Int
                } else {
                    ColType::Dec
                }
            } else {
                return Err(format!("arithmetic needs numbers (or date minus date), but it got {} and {}", lt.name(), rt.name()));
            };
            return Ok((Expr::Bin(op, Box::new(l), Box::new(r)), out));
        }
        Err("an expression needs one of \"col\", \"lit\", \"fn\" or \"op\"".to_string())
    }

    /// Makes the two sides of a comparison the same kind: a literal text becomes a date, a number or a boolean when the other side is one,
    /// a literal number becomes text next to a text column. Two non-literals of different kinds are refused.
    fn coerce(&self, l: (Expr, ColType), r: (Expr, ColType)) -> R<(Expr, Expr)> {
        if family(l.1) == family(r.1) {
            return Ok((l.0, r.0));
        }
        let fix = |lit: &Expr, target: ColType| -> R<Option<Expr>> {
            let Expr::Lit(v) = lit else { return Ok(None) };
            Ok(match (v, target) {
                (Value::Text(s), ColType::Date) => {
                    let d = parse_date_text(s, DateOrder::DayFirst).ok_or_else(|| format!("\"{s}\" is not a date (write it as 2024-03-31)"))?;
                    Some(Expr::Lit(Value::Date(d)))
                }
                (Value::Text(s), ColType::Int | ColType::Dec) => {
                    let n = parse_number_text(s, NumMode::DotDecimal).ok_or_else(|| format!("\"{s}\" is not a number"))?;
                    Some(Expr::Lit(Value::Num(n)))
                }
                (Value::Text(s), ColType::Bool) => match s.trim().to_ascii_lowercase().as_str() {
                    "true" => Some(Expr::Lit(Value::Bool(true))),
                    "false" => Some(Expr::Lit(Value::Bool(false))),
                    _ => return Err(format!("\"{s}\" is not true or false")),
                },
                (Value::Num(n), ColType::Text) => Some(Expr::Lit(Value::Text(n.to_string()))),
                _ => None,
            })
        };
        if let Some(e) = fix(&r.0, l.1)? {
            return Ok((l.0, e));
        }
        if let Some(e) = fix(&l.0, r.1)? {
            return Ok((e, r.0));
        }
        Err(format!("cannot compare {} with {}", l.1.name(), r.1.name()))
    }

    fn cond(&mut self, j: &J, depth: usize) -> R<Cond> {
        self.node()?;
        if depth > MAX_DEPTH {
            return Err(format!("conditions are nested more than {MAX_DEPTH} levels"));
        }
        let m = j.as_object().ok_or("a condition must be an object like {\"cmp\": \"eq\", \"l\": ..., \"r\": ...}")?;
        for key in ["and", "or"] {
            if let Some(list) = m.get(key) {
                only_keys(m, &[key], key)?;
                let arr = list.as_array().ok_or_else(|| format!("\"{key}\" must be a list of conditions"))?;
                if arr.is_empty() || arr.len() > 8 {
                    return Err(format!("\"{key}\" needs 1 to 8 conditions"));
                }
                let mut v = Vec::new();
                for c in arr {
                    v.push(self.cond(c, depth + 1)?);
                }
                return Ok(if key == "and" { Cond::And(v) } else { Cond::Or(v) });
            }
        }
        if let Some(c) = m.get("not") {
            only_keys(m, &["not"], "not")?;
            return Ok(Cond::Not(Box::new(self.cond(c, depth + 1)?)));
        }
        if let Some(c) = m.get("cmp") {
            only_keys(m, &["cmp", "l", "r"], "comparison")?;
            let name = c.as_str().ok_or("\"cmp\" must be eq, ne, lt, le, gt or ge")?;
            let op = match name {
                "eq" => CmpOp::Eq,
                "ne" => CmpOp::Ne,
                "lt" => CmpOp::Lt,
                "le" => CmpOp::Le,
                "gt" => CmpOp::Gt,
                "ge" => CmpOp::Ge,
                _ => return Err(format!("unknown comparison \"{name}\"; the comparisons are eq, ne, lt, le, gt, ge")),
            };
            let l = self.expr(m.get("l").ok_or("a comparison needs \"l\" and \"r\"")?, depth + 1)?;
            let r = self.expr(m.get("r").ok_or("a comparison needs \"l\" and \"r\"")?, depth + 1)?;
            let (l, r) = self.coerce(l, r)?;
            return Ok(Cond::Cmp(op, l, r));
        }
        if let Some(c) = m.get("contains") {
            only_keys(m, &["contains", "text"], "contains")?;
            let (e, ty) = self.expr(c, depth + 1)?;
            if ty != ColType::Text {
                return Err(format!("\"contains\" needs a text column, but it got {}", ty.name()));
            }
            let text = m.get("text").and_then(J::as_str).ok_or("\"contains\" needs \"text\" (the words to look for)")?;
            if text.is_empty() || text.chars().count() > 200 {
                return Err("\"text\" must have 1 to 200 characters".to_string());
            }
            return Ok(Cond::Contains(e, text.to_string()));
        }
        if let Some(c) = m.get("between") {
            only_keys(m, &["between", "lo", "hi"], "between")?;
            let s = self.expr(c, depth + 1)?;
            let lo = self.expr(m.get("lo").ok_or("\"between\" needs \"lo\" and \"hi\"")?, depth + 1)?;
            let hi = self.expr(m.get("hi").ok_or("\"between\" needs \"lo\" and \"hi\"")?, depth + 1)?;
            let (s1, lo) = self.coerce(s.clone(), lo)?;
            let (_, hi) = self.coerce(s, hi)?;
            return Ok(Cond::Between(s1, lo, hi));
        }
        if let Some(c) = m.get("in") {
            only_keys(m, &["in", "values"], "in")?;
            let s = self.expr(c, depth + 1)?;
            let list = m.get("values").and_then(J::as_array).ok_or("\"in\" needs \"values\" (a list of literals)")?;
            if list.is_empty() || list.len() > MAX_IN {
                return Err(format!("\"values\" needs 1 to {MAX_IN} literals"));
            }
            let mut vals = Vec::new();
            for v in list {
                let lit = self.expr(&serde_json::json!({ "lit": v }), depth + 1)?;
                let (_, e) = self.coerce(s.clone(), lit)?;
                if let Expr::Lit(x) = e {
                    vals.push(x);
                }
            }
            return Ok(Cond::In(s.0, vals));
        }
        if let Some(c) = m.get("empty") {
            only_keys(m, &["empty"], "empty")?;
            return Ok(Cond::Empty(self.expr(c, depth + 1)?.0));
        }
        Err("a condition needs one of \"and\", \"or\", \"not\", \"cmp\", \"contains\", \"between\", \"in\", \"empty\"".to_string())
    }
}

fn agg_word(a: Agg) -> &'static str {
    match a {
        Agg::Count => "count",
        Agg::Sum => "sum",
        Agg::Avg => "average",
        Agg::Min => "min",
        Agg::Max => "max",
        Agg::Median => "median",
    }
}

/// Checks a query (already parsed from JSON) against the table and turns it into the typed form. Every refusal is a sentence in English.
pub fn check(j: &J, t: &Table) -> R<Query> {
    let m = j.as_object().ok_or("the query must be a JSON object with a \"select\" list")?;
    only_keys(m, &["select", "where", "group_by", "order_by", "limit"], "query")?;
    let sel = m.get("select").and_then(J::as_array).ok_or("the query needs a \"select\" list")?;
    let aliases: Vec<String> = sel.iter().filter_map(|it| it.get("as").and_then(J::as_str)).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let mut cx = Ctx { t, nodes: 0, aliases };
    if sel.is_empty() || sel.len() > MAX_SELECT {
        return Err(format!("\"select\" needs 1 to {MAX_SELECT} items"));
    }
    let filter = match m.get("where") {
        Some(c) => Some(cx.cond(c, 0)?),
        None => None,
    };
    let mut group_by = Vec::new();
    if let Some(g) = m.get("group_by") {
        let arr = g.as_array().ok_or("\"group_by\" must be a list of expressions")?;
        if arr.len() > MAX_GROUP {
            return Err(format!("\"group_by\" takes at most {MAX_GROUP} expressions"));
        }
        for e in arr {
            group_by.push(cx.expr(e, 0)?.0);
        }
    }
    let mut select: Vec<Item> = Vec::new();
    for (item_no, it) in sel.iter().enumerate() {
        let im = it.as_object().ok_or("a select item must be an object like {\"expr\": {\"col\": \"Name\"}}")?;
        only_keys(im, &["agg", "expr", "as"], "select item")?;
        let agg = match im.get("agg") {
            None => None,
            Some(a) => Some(match a.as_str().unwrap_or("") {
                "count" => Agg::Count,
                "sum" => Agg::Sum,
                "avg" => Agg::Avg,
                "min" => Agg::Min,
                "max" => Agg::Max,
                "median" => Agg::Median,
                other => return Err(format!("unknown aggregate \"{other}\"; the aggregates are count, sum, avg, min, max, median")),
            }),
        };
        let typed = match im.get("expr") {
            Some(e) => Some(cx.expr(e, 0)?),
            None => None,
        };
        if agg.is_none() && typed.is_none() {
            return Err("a select item needs \"expr\" (a value) or \"agg\" (an aggregate)".to_string());
        }
        if matches!(agg, Some(a) if a != Agg::Count) && typed.is_none() {
            return Err(format!(
                "this aggregate needs \"expr\"; only count can work without it (select item {}: write {{\"agg\":\"{}\",\"as\":\"name\",\"expr\":{{\"col\":\"Column\"}}}} with one of the number columns: {})",
                item_no + 1,
                im.get("agg").and_then(J::as_str).unwrap_or("sum"),
                cx.number_column_names()
            ));
        }
        let ty = match (agg, &typed) {
            (Some(Agg::Count), _) => ColType::Int,
            (Some(a), Some((_, ty))) => match a {
                Agg::Sum => {
                    if !ty.is_num() {
                        return Err(format!("\"sum\" needs a number column, but it got {}", ty.name()));
                    }
                    *ty
                }
                Agg::Avg | Agg::Median => {
                    if !ty.is_num() {
                        return Err(format!("\"{}\" needs a number column, but it got {}", if a == Agg::Avg { "avg" } else { "median" }, ty.name()));
                    }
                    ColType::Dec
                }
                _ => {
                    if *ty == ColType::Bool {
                        return Err("\"min\" and \"max\" need numbers, dates or text".to_string());
                    }
                    *ty
                }
            },
            (None, Some((_, ty))) => *ty,
            _ => ColType::Text,
        };
        let expr = typed.map(|(e, _)| e);
        let mut name = match im.get("as").and_then(J::as_str).map(str::trim) {
            Some(n) if !n.is_empty() => n.chars().take(60).collect::<String>(),
            _ => match (&agg, &expr) {
                (Some(Agg::Count), None) => "count of rows".to_string(),
                (Some(a), Some(e)) => format!("{} of {}", agg_word(*a), plain_name(e, t)),
                (None, Some(e)) => plain_name(e, t),
                _ => "value".to_string(),
            },
        };
        let base = name.clone();
        let mut k = 2;
        while select.iter().any(|s| s.name.to_lowercase() == name.to_lowercase()) {
            name = format!("{base} ({k})");
            k += 1;
        }
        select.push(Item { agg, expr, name, ty });
    }
    let aggregate = !group_by.is_empty() || select.iter().any(|i| i.agg.is_some());
    if aggregate {
        for it in &select {
            if it.agg.is_none() {
                let e = it.expr.as_ref().ok_or("a select item needs \"expr\" or \"agg\"")?;
                if !group_by.contains(e) {
                    return Err(format!("\"{}\" is not an aggregate and is not in \"group_by\"; add it to \"group_by\" or use an aggregate (for a total of a column write {{\"agg\":\"sum\",\"as\":\"total\",\"expr\":{{\"col\":\"Column\"}}}} instead of the bare column)", it.name));
                }
            }
        }
    }
    let mut order_by = Vec::new();
    if let Some(o) = m.get("order_by") {
        let arr = o.as_array().ok_or("\"order_by\" must be a list")?;
        if arr.len() > MAX_ORDER {
            return Err(format!("\"order_by\" takes at most {MAX_ORDER} items"));
        }
        for x in arr {
            let om = x.as_object().ok_or("an order_by item must be like {\"by\": \"name\", \"desc\": true}")?;
            only_keys(om, &["by", "desc"], "order_by item")?;
            let by = om.get("by").and_then(J::as_str).ok_or("an order_by item needs \"by\" (the name of a select item)")?;
            let want = by.trim().to_lowercase();
            let col = select.iter().position(|s| s.name.to_lowercase() == want).ok_or_else(|| {
                let names: Vec<String> = select.iter().map(|s| format!("\"{}\"", s.name)).collect();
                format!("\"order_by\" refers to \"{by}\", which is not a select item; the select items are: {} (write \"by\" exactly as one of these names; a name comes from \"as\")", names.join(", "))
            })?;
            order_by.push(Order { col, desc: om.get("desc").and_then(J::as_bool).unwrap_or(false) });
        }
    }
    let limit = match m.get("limit") {
        None => DEFAULT_LIMIT,
        Some(l) => {
            let f = l.as_f64().ok_or("\"limit\" must be a whole number")?;
            if f.fract() != 0.0 || f < 1.0 || f > MAX_LIMIT as f64 {
                return Err(format!("\"limit\" must be a whole number from 1 to {MAX_LIMIT}"));
            }
            f as usize
        }
    };
    Ok(Query { filter, group_by, select, order_by, limit })
}

/// Parses the text the model wrote: the first complete `{...}` object (the model may add words around it or a code fence).
pub fn extract_json(text: &str) -> R<J> {
    let b = text.as_bytes();
    let start = text.find('{').ok_or("the answer has no JSON object")?;
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &c) in b.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if c == b'\\' {
                esc = true;
            } else if c == b'"' {
                in_str = false;
            }
            continue;
        }
        match c {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&text[start..=i]).map_err(|e| format!("the query is not valid JSON ({e})"));
                }
            }
            _ => {}
        }
    }
    Err("the JSON object is cut short".to_string())
}

// ------------------------------------------------------------------------------------------------ plain words

fn quoted(s: &str) -> String {
    format!("\"{s}\"")
}

fn plain_name(e: &Expr, t: &Table) -> String {
    match e {
        Expr::Col(i) => t.cols[*i].name.clone(),
        _ => expr_words(e, t),
    }
}

fn lit_words(v: &Value) -> String {
    match v {
        Value::Text(s) => format!("'{s}'"),
        other => other.show(),
    }
}

pub fn expr_words(e: &Expr, t: &Table) -> String {
    match e {
        Expr::Col(i) => quoted(&t.cols[*i].name),
        Expr::Lit(v) => lit_words(v),
        Expr::Fn(f, x) => {
            let inner = expr_words(x, t);
            match f {
                Func::Year => format!("the year of {inner}"),
                Func::Month => format!("the month of {inner}"),
                Func::Day => format!("the day of the month of {inner}"),
                Func::Weekday => format!("the weekday number (1 = Monday) of {inner}"),
                Func::Abs => format!("the absolute value of {inner}"),
                Func::Round => format!("{inner} rounded to a whole number"),
                Func::Lower => format!("{inner} in lower case"),
                Func::Upper => format!("{inner} in upper case"),
            }
        }
        Expr::Bin(op, l, r) => {
            let w = match op {
                Op::Add => "plus",
                Op::Sub => "minus",
                Op::Mul => "times",
                Op::Div => "divided by",
            };
            format!("({} {w} {})", expr_words(l, t), expr_words(r, t))
        }
    }
}

pub fn cond_words(c: &Cond, t: &Table) -> String {
    match c {
        Cond::And(v) => v.iter().map(|x| cond_words(x, t)).collect::<Vec<_>>().join(" and "),
        Cond::Or(v) => format!("({})", v.iter().map(|x| cond_words(x, t)).collect::<Vec<_>>().join(" or ")),
        Cond::Not(x) => format!("not ({})", cond_words(x, t)),
        Cond::Cmp(op, l, r) => {
            let w = match op {
                CmpOp::Eq => "is",
                CmpOp::Ne => "is not",
                CmpOp::Lt => "is less than",
                CmpOp::Le => "is at most",
                CmpOp::Gt => "is greater than",
                CmpOp::Ge => "is at least",
            };
            format!("{} {w} {}", expr_words(l, t), expr_words(r, t))
        }
        Cond::Contains(e, s) => format!("{} contains '{s}'", expr_words(e, t)),
        Cond::Between(e, lo, hi) => format!("{} is between {} and {}", expr_words(e, t), expr_words(lo, t), expr_words(hi, t)),
        Cond::In(e, vals) => format!("{} is one of {}", expr_words(e, t), vals.iter().map(lit_words).collect::<Vec<_>>().join(", ")),
        Cond::Empty(e) => format!("{} is empty", expr_words(e, t)),
    }
}

fn item_words(it: &Item, t: &Table) -> String {
    match (&it.agg, &it.expr) {
        (Some(Agg::Count), None) => "the number of rows".to_string(),
        (Some(Agg::Count), Some(e)) => format!("the number of rows where {} is not empty", expr_words(e, t)),
        (Some(Agg::Sum), Some(e)) => format!("the sum of {}", expr_words(e, t)),
        (Some(Agg::Avg), Some(e)) => format!("the average of {}", expr_words(e, t)),
        (Some(Agg::Min), Some(e)) => format!("the smallest {}", expr_words(e, t)),
        (Some(Agg::Max), Some(e)) => format!("the largest {}", expr_words(e, t)),
        (Some(Agg::Median), Some(e)) => format!("the median of {}", expr_words(e, t)),
        (None, Some(e)) => expr_words(e, t),
        _ => it.name.clone(),
    }
}

/// The query in plain words, one line per part ("Show: ...", "Only rows where: ...", ...). This is what the person reads to check the question
/// was understood.
pub fn describe(qy: &Query, t: &Table) -> Vec<String> {
    let mut out = Vec::new();
    out.push(format!("Show: {}", qy.select.iter().map(|i| item_words(i, t)).collect::<Vec<_>>().join("; ")));
    if let Some(f) = &qy.filter {
        out.push(format!("Only rows where: {}", cond_words(f, t)));
    }
    if !qy.group_by.is_empty() {
        out.push(format!("One result per: {}", qy.group_by.iter().map(|e| expr_words(e, t)).collect::<Vec<_>>().join(", ")));
    }
    if !qy.order_by.is_empty() {
        let parts: Vec<String> = qy.order_by.iter().map(|o| format!("{} ({})", quoted(&qy.select[o.col].name), if o.desc { "largest first" } else { "smallest first" })).collect();
        out.push(format!("Sorted by: {}", parts.join(", ")));
    }
    out.push(format!("At most {} results are shown", qy.limit));
    out
}

// ------------------------------------------------------------------------------------------------ executor

#[derive(Clone, Debug)]
pub struct RunLimits {
    pub max_scan: usize,
}

impl Default for RunLimits {
    fn default() -> RunLimits {
        RunLimits { max_scan: MAX_SCAN }
    }
}

#[derive(Clone, Debug)]
pub struct OutCol {
    pub name: String,
    pub ty: ColType,
}

#[derive(Debug)]
pub struct Output {
    pub columns: Vec<OutCol>,
    pub rows: Vec<Vec<Value>>,
    /// Rows of the result before `limit` cut it.
    pub total_rows: usize,
    /// Source rows that passed the filter.
    pub matched: usize,
    pub scanned: usize,
    /// The first `USED_ROWS` source rows that passed the filter (indexes into the table).
    pub used: Vec<usize>,
}

fn run_err(why: &str) -> String {
    coded_owned("err_sheet_run", vec![why.to_string()], format!("The query could not run: {why}."))
}

fn overflow() -> String {
    run_err("a number is too large")
}

fn eval(e: &Expr, t: &Table, r: usize) -> R<Value> {
    Ok(match e {
        Expr::Col(c) => t.cell(*c, r).clone(),
        Expr::Lit(v) => v.clone(),
        Expr::Fn(f, x) => {
            let v = eval(x, t, r)?;
            if v.is_null() {
                return Ok(Value::Null);
            }
            match (*f, v) {
                (Func::Year, Value::Date(d)) => Value::Num(Dec::int(dec::civil_from_days(d).0 as i64)),
                (Func::Month, Value::Date(d)) => Value::Num(Dec::int(dec::civil_from_days(d).1 as i64)),
                (Func::Day, Value::Date(d)) => Value::Num(Dec::int(dec::civil_from_days(d).2 as i64)),
                (Func::Weekday, Value::Date(d)) => Value::Num(Dec::int(dec::weekday(d) as i64)),
                (Func::Abs, Value::Num(n)) => Value::Num(n.abs().ok_or_else(overflow)?),
                (Func::Round, Value::Num(n)) => Value::Num(n.round_to(0).ok_or_else(overflow)?),
                (Func::Lower, Value::Text(s)) => Value::Text(s.to_lowercase()),
                (Func::Upper, Value::Text(s)) => Value::Text(s.to_uppercase()),
                _ => Value::Null,
            }
        }
        Expr::Bin(op, l, rr) => {
            let (a, b) = (eval(l, t, r)?, eval(rr, t, r)?);
            match (a, b) {
                (Value::Num(x), Value::Num(y)) => match op {
                    Op::Add => Value::Num(x.add(y).ok_or_else(overflow)?),
                    Op::Sub => Value::Num(x.sub(y).ok_or_else(overflow)?),
                    Op::Mul => Value::Num(x.mul(y).ok_or_else(overflow)?),
                    Op::Div => {
                        if y.v == 0 {
                            Value::Null
                        } else {
                            Value::Num(x.div(y).ok_or_else(overflow)?)
                        }
                    }
                },
                (Value::Date(x), Value::Date(y)) if *op == Op::Sub => Value::Num(Dec::int(x as i64 - y as i64)),
                _ => Value::Null,
            }
        }
    })
}

fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    if plant(14) {
        if let (Value::Text(x), Value::Text(y)) = (a, b) {
            return Some(x.cmp(y));
        }
    }
    a.order(b)
}

fn test(c: &Cond, t: &Table, r: usize) -> R<bool> {
    Ok(match c {
        Cond::And(v) => {
            for x in v {
                if !test(x, t, r)? {
                    return Ok(false);
                }
            }
            true
        }
        Cond::Or(v) => {
            if plant(5) {
                // planted bug: an "or" that behaves like "and"
                for x in v {
                    if !test(x, t, r)? {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }
            for x in v {
                if test(x, t, r)? {
                    return Ok(true);
                }
            }
            false
        }
        Cond::Not(x) => !test(x, t, r)?,
        Cond::Cmp(op, l, rr) => {
            let (a, b) = (eval(l, t, r)?, eval(rr, t, r)?);
            if a.is_null() || b.is_null() {
                return Ok(false);
            }
            match compare(&a, &b) {
                None => false,
                Some(o) => match op {
                    CmpOp::Eq => o == Ordering::Equal,
                    CmpOp::Ne => o != Ordering::Equal,
                    CmpOp::Lt => o == Ordering::Less,
                    CmpOp::Le => o != Ordering::Greater,
                    CmpOp::Gt => o == Ordering::Greater,
                    CmpOp::Ge => o != Ordering::Less,
                },
            }
        }
        Cond::Contains(e, s) => match eval(e, t, r)? {
            Value::Text(x) => x.to_lowercase().contains(&s.to_lowercase()),
            _ => false,
        },
        Cond::Between(e, lo, hi) => {
            let (v, a, b) = (eval(e, t, r)?, eval(lo, t, r)?, eval(hi, t, r)?);
            if v.is_null() || a.is_null() || b.is_null() {
                return Ok(false);
            }
            // planted bug 15: the upper end is left out
            let over = if plant(15) { Ordering::Equal } else { Ordering::Greater };
            let ge_lo = matches!(compare(&v, &a), Some(o) if o != Ordering::Less);
            let le_hi = match compare(&v, &b) {
                Some(o) => o != over && o != Ordering::Greater,
                None => false,
            };
            ge_lo && le_hi
        }
        Cond::In(e, vals) => {
            let v = eval(e, t, r)?;
            if v.is_null() {
                return Ok(false);
            }
            vals.iter().any(|x| compare(&v, x) == Some(Ordering::Equal))
        }
        Cond::Empty(e) => eval(e, t, r)?.is_null(),
    })
}

fn aggregate(it: &Item, t: &Table, rows: &[usize]) -> R<Value> {
    let agg = it.agg.unwrap_or(Agg::Count);
    let Some(e) = &it.expr else { return Ok(Value::Num(Dec::int(rows.len() as i64))) };
    let mut vals: Vec<Value> = Vec::with_capacity(rows.len());
    for &r in rows {
        let v = eval(e, t, r)?;
        if !v.is_null() {
            vals.push(v);
        }
    }
    let nums = |vals: &[Value]| -> Vec<Dec> { vals.iter().filter_map(|v| if let Value::Num(d) = v { Some(*d) } else { None }).collect() };
    Ok(match agg {
        Agg::Count => Value::Num(Dec::int(vals.len() as i64)),
        Agg::Sum | Agg::Avg => {
            let ns = nums(&vals);
            if ns.is_empty() {
                return Ok(Value::Null);
            }
            let mut sum = Dec { v: 0, s: 0 };
            if plant(1) {
                // planted bug: the sum goes through a float (money drifts)
                let f: f64 = ns.iter().map(|d| d.to_f64()).sum();
                sum = Dec { v: (f * 1e17) as i128, s: 17 };
            } else {
                for n in &ns {
                    sum = sum.add(*n).ok_or_else(overflow)?;
                }
            }
            if agg == Agg::Sum {
                Value::Num(sum)
            } else {
                let s = ns.iter().map(|d| d.s).max().unwrap_or(0);
                let avg = sum.div(Dec::int(ns.len() as i64)).ok_or_else(overflow)?;
                // planted bug 2: the average is cut to the decimals of the data (2.5 becomes 3 for whole numbers)
                let digits = if plant(2) { s } else { s.max(2) + 2 };
                Value::Num(avg.round_to(digits.min(dec::MAX_SCALE)).ok_or_else(overflow)?.trim_to(s))
            }
        }
        Agg::Min | Agg::Max => {
            let mut best: Option<Value> = None;
            for v in vals {
                best = match best {
                    None => Some(v),
                    Some(b) => {
                        let o = v.order(&b).unwrap_or(Ordering::Equal);
                        if (agg == Agg::Min && o == Ordering::Less) || (agg == Agg::Max && o == Ordering::Greater) {
                            Some(v)
                        } else {
                            Some(b)
                        }
                    }
                };
            }
            best.unwrap_or(Value::Null)
        }
        Agg::Median => {
            let mut ns = nums(&vals);
            if ns.is_empty() {
                return Ok(Value::Null);
            }
            ns.sort_by(|a, b| a.cmp_dec(b));
            let n = ns.len();
            if n % 2 == 1 {
                Value::Num(ns[n / 2])
            } else if plant(6) {
                Value::Num(ns[n / 2 - 1])
            } else {
                let sum = ns[n / 2 - 1].add(ns[n / 2]).ok_or_else(overflow)?;
                let s = sum.s;
                Value::Num(sum.div(Dec::int(2)).ok_or_else(overflow)?.trim_to(s))
            }
        }
    })
}

/// Runs a checked query. Nothing is written anywhere; the table is only read.
pub fn run(qy: &Query, t: &Table, lim: &RunLimits) -> R<Output> {
    if t.rows > lim.max_scan && !plant(7) {
        return Err(coded_owned(
            "err_sheet_scan",
            vec![t.rows.to_string(), lim.max_scan.to_string()],
            format!("The table has {} rows, more than a query may scan ({}).", t.rows, lim.max_scan),
        ));
    }
    let mut matched: Vec<usize> = Vec::new();
    for r in 0..t.rows {
        let keep = match &qy.filter {
            Some(c) => test(c, t, r)?,
            None => true,
        };
        if keep {
            matched.push(r);
        }
    }
    let columns: Vec<OutCol> = qy.select.iter().map(|i| OutCol { name: i.name.clone(), ty: i.ty }).collect();
    let mut rows: Vec<Vec<Value>> = Vec::new();
    if qy.is_aggregate() {
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        if qy.group_by.is_empty() {
            groups.push(matched.clone());
        } else {
            for &r in &matched {
                let mut key = String::new();
                for g in &qy.group_by {
                    let v = eval(g, t, r)?;
                    // planted bug 3: groups are told apart by the raw text (North and north are two groups)
                    if plant(3) {
                        key.push_str(&v.show());
                    } else {
                        key.push_str(&v.key());
                    }
                    key.push('\u{1}');
                }
                match index.get(&key) {
                    Some(&gi) => groups[gi].push(r),
                    None => {
                        index.insert(key, groups.len());
                        groups.push(vec![r]);
                    }
                }
            }
        }
        for members in &groups {
            let mut out = Vec::with_capacity(qy.select.len());
            for it in &qy.select {
                if it.agg.is_some() {
                    out.push(aggregate(it, t, members)?);
                } else {
                    // a plain item is a group key: its value is the same in the whole group
                    let e = it.expr.as_ref().ok_or_else(|| run_err("a select item has no value"))?;
                    out.push(match members.first() {
                        Some(&r0) => eval(e, t, r0)?,
                        None => Value::Null,
                    });
                }
            }
            rows.push(out);
        }
    } else {
        for &r in &matched {
            let mut out = Vec::with_capacity(qy.select.len());
            for it in &qy.select {
                let e = it.expr.as_ref().ok_or_else(|| run_err("a select item has no value"))?;
                out.push(eval(e, t, r)?);
            }
            rows.push(out);
        }
    }
    if !qy.order_by.is_empty() {
        rows.sort_by(|a, b| {
            for o in &qy.order_by {
                let (x, y) = (&a[o.col], &b[o.col]);
                let c = match (x.is_null(), y.is_null()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => return Ordering::Greater,
                    (false, true) => return Ordering::Less,
                    _ => {
                        let c = x.order(y).unwrap_or(Ordering::Equal);
                        if o.desc && !plant(4) {
                            c.reverse()
                        } else {
                            c
                        }
                    }
                };
                if c != Ordering::Equal {
                    return c;
                }
            }
            Ordering::Equal
        });
    }
    let total_rows = rows.len();
    rows.truncate(qy.limit);
    let used: Vec<usize> = matched.iter().copied().take(USED_ROWS).collect();
    Ok(Output { columns, rows, total_rows, matched: matched.len(), scanned: t.rows, used })
}
