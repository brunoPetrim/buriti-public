//! The evaluator of the restricted language: values, the builtin functions and the tree walker with its limits. It never touches the file
//! system, the network, a process or the environment: the only things it can read are the program and the table it was given, the only thing it
//! can write is the text buffer `out`. Every limit of `Limits` is enforced HERE (the child process and its watchdogs are a second wall).
//! A program that passed `verify` cannot fail on a name or an arity; every other failure is a coded `err_interp_*` message.

use std::{cmp::Ordering, collections::HashMap, collections::HashSet, rc::Rc, time::Instant};

use super::{
    err_depth, err_memory, err_output, err_runtime, err_steps, err_time,
    parse::{BinOp, Expr, Program, Stmt, StmtKind, UnOp},
    plant,
    verify::builtin_arity,
    Limits, RunOutput, MAX_NEST,
};
use crate::sheets::{dec, Table, Value as Cell};

type R<T> = Result<T, String>;

/// A value of the language. Lists and maps are shared and copied on write (`Rc::make_mut`), so assigning one never copies it until it changes.
#[derive(Clone, Debug)]
pub enum V {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(Rc<Vec<V>>),
    Map(Rc<Vec<(Rc<str>, V)>>),
    /// One row of the table; its cells are read on demand (`row.price`, `row["price"]`).
    Row(Rc<Table>, usize),
}

pub fn type_name(v: &V) -> &'static str {
    match v {
        V::Null => "null",
        V::Bool(_) => "boolean",
        V::Int(_) => "integer",
        V::Float(_) => "float",
        V::Str(_) => "text",
        V::List(_) => "list",
        V::Map(_) => "map",
        V::Row(..) => "row",
    }
}

pub fn truthy(v: &V) -> bool {
    match v {
        V::Null => false,
        V::Bool(b) => *b,
        V::Int(n) => *n != 0,
        V::Float(f) => *f != 0.0,
        V::Str(s) => !s.is_empty(),
        V::List(l) => !l.is_empty(),
        V::Map(m) => !m.is_empty(),
        V::Row(..) => true,
    }
}

fn num(v: &V) -> Option<f64> {
    match v {
        V::Int(n) => Some(*n as f64),
        V::Float(f) => Some(*f),
        _ => None,
    }
}

/// Equality of two values (a whole number equals the same float).
pub fn veq(a: &V, b: &V) -> bool {
    match (a, b) {
        (V::Null, V::Null) => true,
        (V::Bool(x), V::Bool(y)) => x == y,
        (V::Int(x), V::Int(y)) => x == y,
        (V::Str(x), V::Str(y)) => x == y,
        (V::List(x), V::List(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| veq(p, q)),
        (V::Map(x), V::Map(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|((k1, p), (k2, q))| k1 == k2 && veq(p, q)),
        (V::Row(t1, r1), V::Row(t2, r2)) => Rc::ptr_eq(t1, t2) && r1 == r2,
        _ => match (num(a), num(b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

/// Order of two values of the same kind (numbers with numbers, texts with texts, booleans with booleans); `None` otherwise.
fn cmp_v(a: &V, b: &V) -> Option<Ordering> {
    match (a, b) {
        (V::Int(x), V::Int(y)) => Some(x.cmp(y)),
        (V::Str(x), V::Str(y)) => Some(x.cmp(y)),
        (V::Bool(x), V::Bool(y)) => Some(x.cmp(y)),
        _ => match (num(a), num(b)) {
            (Some(x), Some(y)) => Some(x.total_cmp(&y)),
            _ => None,
        },
    }
}

/// Estimated bytes held by a value (shared parts are counted every time they are reached: the estimate errs on the high side).
pub fn size(v: &V) -> usize {
    match v {
        V::Str(s) => 24 + s.len(),
        V::List(l) => 24 + l.iter().map(size).sum::<usize>(),
        V::Map(m) => 24 + m.iter().map(|(k, x)| 24 + k.len() + size(x)).sum::<usize>(),
        _ => 24,
    }
}

/// Nesting of lists and maps (a scalar is 0). Values are never built deeper than `MAX_NEST`, so this recursion is bounded.
pub fn depth(v: &V) -> usize {
    match v {
        V::List(l) => 1 + l.iter().map(depth).max().unwrap_or(0),
        V::Map(m) => 1 + m.iter().map(|(_, x)| depth(x)).max().unwrap_or(0),
        _ => 0,
    }
}

/// A float as text: at most 10 decimals, trailing zeros removed, always one decimal (`3.0`).
pub fn fmt_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".to_string() } else { "-inf".to_string() };
    }
    let mut s = format!("{f:.10}");
    while s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.push('0');
    }
    if s == "-0.0" {
        s = "0.0".to_string();
    }
    s
}

fn quote(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
    out.push('"');
}

/// A table cell as a value. Whole decimals are integers, other decimals floats; dates are ISO text.
pub fn cell_to_v(c: &Cell) -> V {
    match c {
        Cell::Null => V::Null,
        Cell::Bool(b) => V::Bool(*b),
        Cell::Text(s) => V::Str(Rc::from(s.as_str())),
        Cell::Date(d) => V::Str(Rc::from(dec::iso(*d))),
        Cell::Num(d) => {
            if d.is_integer() {
                match d.to_i64() {
                    Some(n) => V::Int(n),
                    None => V::Float(d.to_f64()),
                }
            } else {
                V::Float(d.to_f64())
            }
        }
    }
}

/// Writes `v` as text. `top`: a text is written raw, inside a list or map it is quoted. `false` when the text passed `cap` bytes (it is cut there).
pub fn show(v: &V, out: &mut String, cap: usize, top: bool) -> bool {
    if out.len() > cap {
        return false;
    }
    match v {
        V::Null => out.push_str("null"),
        V::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        V::Int(n) => out.push_str(&n.to_string()),
        V::Float(f) => out.push_str(&fmt_float(*f)),
        V::Str(s) => {
            if top {
                out.push_str(s)
            } else {
                quote(s, out)
            }
        }
        V::List(l) => {
            out.push('[');
            for (i, x) in l.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if !show(x, out, cap, false) {
                    return false;
                }
            }
            out.push(']');
        }
        V::Map(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                quote(k, out);
                out.push_str(": ");
                if !show(x, out, cap, false) {
                    return false;
                }
            }
            out.push('}');
        }
        V::Row(t, r) => {
            out.push('{');
            for (c, col) in t.cols.iter().enumerate() {
                if c > 0 {
                    out.push_str(", ");
                }
                quote(&col.name, out);
                out.push_str(": ");
                if !show(&cell_to_v(&t.data[c][*r]), out, cap, false) {
                    return false;
                }
            }
            out.push('}');
        }
    }
    out.len() <= cap
}

/// The key of a group or of a `distinct`: equal values (a whole float equals the integer) give equal keys.
fn key_of(v: &V) -> String {
    match v {
        V::Null => "z".to_string(),
        V::Bool(b) => format!("b{}", *b as u8),
        V::Int(n) => format!("n{n}"),
        V::Float(f) => {
            if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.0e15 {
                format!("n{}", *f as i64)
            } else {
                format!("n{f:?}")
            }
        }
        V::Str(s) => format!("s{s}"),
        other => {
            let mut s = String::from("x");
            show(other, &mut s, 1 << 20, false);
            s
        }
    }
}

fn short(s: &str) -> String {
    let t: String = s.chars().take(40).collect();
    if t.len() < s.len() {
        format!("{t}...")
    } else {
        t
    }
}

fn st(s: String) -> V {
    V::Str(Rc::from(s))
}

fn op_sym(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::IDiv => "//",
        BinOp::Mod => "%",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
    }
}

enum Flow {
    Normal,
    Break,
    Continue,
    Return(V),
}

pub struct Interp<'a> {
    prog: &'a Program,
    lim: Limits,
    table: Option<Rc<Table>>,
    fns: HashMap<&'a str, (&'a [String], &'a [Stmt])>,
    /// One entry per call; each holds the block scopes of that call (a function sees only its own).
    frames: Vec<Vec<HashMap<String, V>>>,
    steps: u64,
    since_wall: u64,
    since_mem: u64,
    since_alloc: usize,
    started: Instant,
    out: String,
    line: u32,
    last: Option<V>,
}

impl<'a> Interp<'a> {
    pub fn new(prog: &'a Program, table: Option<Rc<Table>>, lim: Limits) -> Interp<'a> {
        let mut fns: HashMap<&'a str, (&'a [String], &'a [Stmt])> = HashMap::new();
        for s in &prog.stmts {
            if let StmtKind::Fn(n, p, b) = &s.kind {
                fns.insert(n.as_str(), (p.as_slice(), b.as_slice()));
            }
        }
        Interp { prog, lim, table, fns, frames: vec![vec![HashMap::new()]], steps: 0, since_wall: 0, since_mem: 0, since_alloc: 0, started: Instant::now(), out: String::new(), line: 1, last: None }
    }

    /// Runs the program to its end (or to the first error / limit).
    pub fn run(mut self) -> R<RunOutput> {
        let prog = self.prog;
        for s in &prog.stmts {
            self.last = None;
            match self.exec(s)? {
                Flow::Normal => {}
                _ => break,
            }
        }
        let result = match self.last.take() {
            None | Some(V::Null) => None,
            Some(v) => {
                let mut s = String::new();
                if !show(&v, &mut s, self.lim.max_output_bytes, true) {
                    return Err(err_output(self.lim.max_output_bytes));
                }
                Some(s)
            }
        };
        Ok(RunOutput { output: self.out, result, steps: self.steps })
    }

    // ---------------------------------------------------------------------------------------- limits

    fn rt(&self, why: &str) -> String {
        err_runtime(self.line, why)
    }

    fn tick(&mut self, n: u64) -> R<()> {
        self.steps = self.steps.saturating_add(n);
        if self.steps > self.lim.max_steps && !plant(1) {
            return Err(err_steps(self.lim.max_steps));
        }
        self.since_wall = self.since_wall.saturating_add(n);
        if self.since_wall >= 1024 {
            self.since_wall = 0;
            if !plant(4) && self.started.elapsed().as_millis() >= u128::from(self.lim.max_wall_ms) {
                return Err(err_time(self.lim.max_wall_ms));
            }
        }
        self.since_mem = self.since_mem.saturating_add(n);
        if self.since_mem >= 4096 {
            self.since_mem = 0;
            self.check_live()?;
        }
        Ok(())
    }

    /// The estimated live memory of all variables against `max_mem_bytes`.
    fn check_live(&mut self) -> R<()> {
        if plant(3) {
            return Ok(()); // planted: the total is never checked
        }
        let mut total = 0usize;
        for fr in &self.frames {
            for sc in fr {
                for (k, v) in sc {
                    total = total.saturating_add(k.len() + 48 + size(v));
                }
            }
        }
        if total > self.lim.max_mem_bytes {
            return Err(err_memory("total", total));
        }
        Ok(())
    }

    /// Called whenever something is allocated; a full scan runs when a quarter of the budget was allocated since the last one.
    fn note_alloc(&mut self, bytes: usize) -> R<()> {
        self.since_alloc = self.since_alloc.saturating_add(bytes);
        if self.since_alloc >= (self.lim.max_mem_bytes / 4).max(1) {
            self.since_alloc = 0;
            self.check_live()?;
        }
        Ok(())
    }

    fn cap_value(&self, bytes: usize) -> R<()> {
        if bytes > self.lim.max_value_bytes && !plant(2) {
            return Err(err_memory("value", bytes));
        }
        Ok(())
    }

    fn mk_list(&mut self, v: Vec<V>) -> R<V> {
        self.cap_value(v.len().saturating_mul(24))?;
        if v.iter().any(|x| depth(x) >= MAX_NEST) && !plant(20) {
            return Err(self.rt("a list or map is nested too deeply"));
        }
        self.note_alloc(v.len().saturating_mul(24))?;
        Ok(V::List(Rc::new(v)))
    }

    fn mk_map(&mut self, entries: Vec<(Rc<str>, V)>) -> R<V> {
        if entries.iter().any(|(_, x)| depth(x) >= MAX_NEST) {
            return Err(self.rt("a list or map is nested too deeply"));
        }
        let bytes: usize = entries.iter().map(|(k, x)| 24 + k.len() + size(x)).sum();
        self.cap_value(bytes)?;
        self.note_alloc(bytes)?;
        Ok(V::Map(Rc::new(entries)))
    }

    fn mk_str(&mut self, s: String) -> R<V> {
        self.cap_value(s.len() + 24)?;
        self.note_alloc(s.len() + 24)?;
        Ok(st(s))
    }

    // ---------------------------------------------------------------------------------------- variables

    fn locate(&self, name: &str) -> R<(usize, usize)> {
        let fi = self.frames.len() - 1;
        match self.frames[fi].iter().rposition(|sc| sc.contains_key(name)) {
            Some(si) => Ok((fi, si)),
            None => Err(self.rt(&format!("the variable `{name}` is not declared"))),
        }
    }

    fn get_var(&self, name: &str) -> R<V> {
        let (fi, si) = self.locate(name)?;
        match self.frames[fi][si].get(name) {
            Some(v) => Ok(v.clone()),
            None => Err(self.rt(&format!("the variable `{name}` is not declared"))),
        }
    }

    fn top_scope(&mut self) -> &mut HashMap<String, V> {
        self.frames.last_mut().and_then(|f| f.last_mut()).expect("a scope exists")
    }

    // ---------------------------------------------------------------------------------------- statements

    fn exec_stmts(&mut self, body: &[Stmt]) -> R<Flow> {
        for s in body {
            match self.exec(s)? {
                Flow::Normal => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_block(&mut self, body: &[Stmt]) -> R<Flow> {
        self.frames.last_mut().expect("a frame exists").push(HashMap::new());
        let r = self.exec_stmts(body);
        self.frames.last_mut().expect("a frame exists").pop();
        r
    }

    fn iter_body(&mut self, var: &str, item: V, body: &[Stmt]) -> R<Flow> {
        self.tick(1)?;
        let mut sc = HashMap::new();
        sc.insert(var.to_string(), item);
        self.frames.last_mut().expect("a frame exists").push(sc);
        let r = self.exec_stmts(body);
        self.frames.last_mut().expect("a frame exists").pop();
        r
    }

    fn exec(&mut self, s: &Stmt) -> R<Flow> {
        self.tick(1)?;
        self.line = s.line;
        match &s.kind {
            StmtKind::Let(n, e) => {
                let v = self.eval(e)?;
                self.top_scope().insert(n.clone(), v);
                Ok(Flow::Normal)
            }
            StmtKind::Assign(n, e) => {
                let v = self.eval(e)?;
                let (fi, si) = self.locate(n)?;
                if let Some(slot) = self.frames[fi][si].get_mut(n.as_str()) {
                    *slot = v;
                }
                Ok(Flow::Normal)
            }
            StmtKind::IndexAssign(n, ie, ve) => {
                let idx = self.eval(ie)?;
                let val = self.eval(ve)?;
                self.index_assign(n, idx, val)?;
                Ok(Flow::Normal)
            }
            StmtKind::If(branches, other) => {
                for (c, b) in branches {
                    let cv = self.eval(c)?;
                    if truthy(&cv) {
                        return self.exec_block(b);
                    }
                }
                match other {
                    Some(b) => self.exec_block(b),
                    None => Ok(Flow::Normal),
                }
            }
            StmtKind::While(c, body) => {
                loop {
                    self.tick(1)?;
                    let cv = self.eval(c)?;
                    if !truthy(&cv) {
                        break;
                    }
                    match self.exec_block(body)? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        _ => {}
                    }
                }
                Ok(Flow::Normal)
            }
            StmtKind::For(var, it, body) => {
                if let Expr::Call(n, args) = it {
                    if n == "range" && !self.fns.contains_key("range") {
                        return self.for_range(var, args, body);
                    }
                }
                let seq = self.eval(it)?;
                match seq {
                    V::List(l) => {
                        for i in 0..l.len() {
                            let item = l[i].clone();
                            match self.iter_body(var, item, body)? {
                                Flow::Break => break,
                                Flow::Return(v) => return Ok(Flow::Return(v)),
                                _ => {}
                            }
                        }
                    }
                    V::Str(s) => {
                        for ch in s.chars() {
                            let item = st(ch.to_string());
                            match self.iter_body(var, item, body)? {
                                Flow::Break => break,
                                Flow::Return(v) => return Ok(Flow::Return(v)),
                                _ => {}
                            }
                        }
                    }
                    V::Map(m) => {
                        for i in 0..m.len() {
                            let item = V::Str(m[i].0.clone());
                            match self.iter_body(var, item, body)? {
                                Flow::Break => break,
                                Flow::Return(v) => return Ok(Flow::Return(v)),
                                _ => {}
                            }
                        }
                    }
                    o => return Err(self.rt(&format!("cannot loop over a {} (use a list, a text, a map or range(n))", type_name(&o)))),
                }
                Ok(Flow::Normal)
            }
            StmtKind::Fn(..) => Ok(Flow::Normal),
            StmtKind::Return(e) => {
                let v = match e {
                    Some(e) => self.eval(e)?,
                    None => V::Null,
                };
                Ok(Flow::Return(v))
            }
            StmtKind::Break => Ok(Flow::Break),
            StmtKind::Continue => Ok(Flow::Continue),
            StmtKind::Expr(e) => {
                let v = self.eval(e)?;
                if self.frames.len() == 1 && self.frames[0].len() == 1 {
                    self.last = Some(v);
                }
                Ok(Flow::Normal)
            }
        }
    }

    fn for_range(&mut self, var: &str, args: &[Expr], body: &[Stmt]) -> R<Flow> {
        let mut vals = Vec::new();
        for a in args {
            vals.push(self.eval(a)?);
        }
        let (lo, hi) = match vals.as_slice() {
            [V::Int(n)] => (0, *n),
            [V::Int(a), V::Int(b)] => (*a, *b),
            _ => return Err(self.rt("range needs one or two whole numbers")),
        };
        let mut i = lo;
        while i < hi {
            match self.iter_body(var, V::Int(i), body)? {
                Flow::Break => break,
                Flow::Return(v) => return Ok(Flow::Return(v)),
                _ => {}
            }
            i += 1;
        }
        Ok(Flow::Normal)
    }

    fn index_assign(&mut self, n: &str, idx: V, val: V) -> R<()> {
        if depth(&val) >= MAX_NEST {
            return Err(self.rt("a list or map is nested too deeply"));
        }
        let (fi, si) = self.locate(n)?;
        let line = self.line;
        let shared_cost = match self.frames[fi][si].get(n) {
            Some(V::List(l)) if Rc::strong_count(l) > 1 => l.len() * 24,
            Some(V::Map(m)) if Rc::strong_count(m) > 1 => m.len() * 48,
            _ => 0,
        };
        self.note_alloc(shared_cost + size(&val))?;
        let slot = match self.frames[fi][si].get_mut(n) {
            Some(s) => s,
            None => return Err(err_runtime(line, &format!("the variable `{n}` is not declared"))),
        };
        match (slot, &idx) {
            (V::List(rc), V::Int(k)) => {
                let list = Rc::make_mut(rc);
                let len = list.len() as i64;
                let kk = if *k < 0 { *k + len } else { *k };
                if kk < 0 || kk >= len {
                    return Err(err_runtime(line, &format!("the index {k} is outside the list (it has {len} items)")));
                }
                list[kk as usize] = val;
            }
            (V::Map(rc), V::Str(key)) => {
                let m = Rc::make_mut(rc);
                let pos = m.iter().position(|(k, _)| **k == **key);
                match pos {
                    Some(p) => m[p].1 = val,
                    None => {
                        if m.len() >= 1000 {
                            return Err(err_runtime(line, "a map can have at most 1000 fields"));
                        }
                        m.push((key.clone(), val));
                    }
                }
            }
            (o, _) => return Err(err_runtime(line, &format!("cannot assign by index to a {} with that index", type_name(o)))),
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------- expressions

    fn eval(&mut self, e: &Expr) -> R<V> {
        self.tick(1)?;
        match e {
            Expr::Null => Ok(V::Null),
            Expr::Bool(b) => Ok(V::Bool(*b)),
            Expr::Int(n) => Ok(V::Int(*n)),
            Expr::Float(f) => Ok(V::Float(*f)),
            Expr::Str(s) => Ok(V::Str(Rc::from(s.as_str()))),
            Expr::List(items) => {
                let mut v = Vec::with_capacity(items.len());
                for it in items {
                    v.push(self.eval(it)?);
                }
                self.mk_list(v)
            }
            Expr::Map(entries) => {
                let mut v: Vec<(Rc<str>, V)> = Vec::with_capacity(entries.len());
                for (k, x) in entries {
                    let val = self.eval(x)?;
                    v.push((Rc::from(k.as_str()), val));
                }
                self.mk_map(v)
            }
            Expr::Var(n) => self.get_var(n),
            Expr::Un(op, x) => {
                let v = self.eval(x)?;
                match op {
                    UnOp::Not => Ok(V::Bool(!truthy(&v))),
                    UnOp::Neg => match v {
                        V::Int(n) => match n.checked_neg() {
                            Some(m) => Ok(V::Int(m)),
                            None => Err(self.rt("integer overflow")),
                        },
                        V::Float(f) => Ok(V::Float(-f)),
                        o => Err(self.rt(&format!("cannot negate a {}", type_name(&o)))),
                    },
                }
            }
            Expr::Bin(op, a, b) => {
                let x = self.eval(a)?;
                let y = self.eval(b)?;
                self.binary(*op, x, y)
            }
            Expr::And(a, b) => {
                let x = self.eval(a)?;
                if !truthy(&x) && !plant(16) {
                    return Ok(V::Bool(false));
                }
                let y = self.eval(b)?;
                Ok(V::Bool(truthy(&x) && truthy(&y)))
            }
            Expr::Or(a, b) => {
                let x = self.eval(a)?;
                if truthy(&x) && !plant(16) {
                    return Ok(V::Bool(true));
                }
                let y = self.eval(b)?;
                Ok(V::Bool(truthy(&x) || truthy(&y)))
            }
            Expr::Index(b, i) => {
                let x = self.eval(b)?;
                let y = self.eval(i)?;
                self.index(x, y)
            }
            Expr::Field(b, f) => {
                let x = self.eval(b)?;
                if matches!(x, V::List(_)) && !plant(24) {
                    // a field of a list of rows is the list of that field
                    return self.builtin("pluck", vec![x, V::Str(Rc::from(f.as_str()))]);
                }
                self.field(&x, f)
            }
            Expr::Call(name, args) => self.call(name, args),
        }
    }

    fn field(&self, v: &V, name: &str) -> R<V> {
        match v {
            V::Map(m) => match m.iter().position(|(k, _)| &**k == name) {
                Some(p) => Ok(m[p].1.clone()),
                None => Err(self.rt(&format!("there is no field {:?}", short(name)))),
            },
            V::Row(t, r) => match t.find(name) {
                Some(c) => Ok(cell_to_v(&t.data[c][*r])),
                None => Err(self.rt(&format!("there is no column called {:?}", short(name)))),
            },
            o => Err(self.rt(&format!("a {} has no fields", type_name(o)))),
        }
    }

    /// `Some` when the map or row has the key.
    fn lookup(&self, v: &V, key: &str) -> Option<V> {
        match v {
            V::Map(m) => m.iter().position(|(k, _)| &**k == key).map(|p| m[p].1.clone()),
            V::Row(t, r) => t.find(key).map(|c| cell_to_v(&t.data[c][*r])),
            _ => None,
        }
    }

    fn index(&mut self, x: V, i: V) -> R<V> {
        match (&x, &i) {
            (V::List(l), V::Int(n)) => {
                let len = l.len() as i64;
                let k = if *n < 0 { *n + len } else { *n };
                if k < 0 || k >= len {
                    Err(self.rt(&format!("the index {n} is outside the list (it has {len} items)")))
                } else {
                    Ok(l[k as usize].clone())
                }
            }
            (V::Str(s), V::Int(n)) => {
                self.tick(s.len() as u64 / 64)?;
                let len = s.chars().count() as i64;
                let k = if *n < 0 { *n + len } else { *n };
                if k < 0 || k >= len {
                    Err(self.rt(&format!("the index {n} is outside the text (it has {len} characters)")))
                } else {
                    Ok(st(s.chars().nth(k as usize).map(|c| c.to_string()).unwrap_or_default()))
                }
            }
            (V::Map(_), V::Str(key)) | (V::Row(..), V::Str(key)) => self.field(&x, key),
            // a small model reads the cells of a row by position, as in a CSV file
            (V::Row(t, _), V::Int(n)) => {
                let len = t.cols.len() as i64;
                let k = if *n < 0 { *n + len } else { *n };
                if k < 0 || k >= len {
                    return Err(self.rt(&format!("the index {n} is outside the row (it has {len} cells)")));
                }
                let name = t.cols[k as usize].name.clone();
                self.field(&x, &name)
            }
            _ => Err(self.rt(&format!("cannot index a {} with a {}", type_name(&x), type_name(&i)))),
        }
    }

    fn compare(&self, x: &V, y: &V) -> R<Ordering> {
        match cmp_v(x, y) {
            Some(o) => Ok(o),
            None => Err(self.rt(&format!("cannot compare a {} with a {} (check for null first)", type_name(x), type_name(y)))),
        }
    }

    fn binary(&mut self, op: BinOp, x: V, y: V) -> R<V> {
        match op {
            BinOp::Eq => Ok(V::Bool(veq(&x, &y))),
            BinOp::Ne => Ok(V::Bool(!veq(&x, &y))),
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let o = self.compare(&x, &y)?;
                Ok(V::Bool(match op {
                    BinOp::Lt => o == Ordering::Less,
                    BinOp::Le => o != Ordering::Greater,
                    BinOp::Gt => o == Ordering::Greater,
                    _ => o != Ordering::Less,
                }))
            }
            BinOp::Add => match (&x, &y) {
                (V::Int(a), V::Int(b)) => match a.checked_add(*b) {
                    Some(s) => Ok(V::Int(s)),
                    None => Err(self.rt("integer overflow")),
                },
                (V::Str(a), V::Str(b)) => {
                    let n = a.len() + b.len();
                    self.cap_value(n + 24)?;
                    self.tick(n as u64 / 64)?;
                    let mut s = String::with_capacity(n);
                    s.push_str(a);
                    s.push_str(b);
                    self.mk_str(s)
                }
                (V::List(a), V::List(b)) => {
                    self.cap_value((a.len() + b.len()).saturating_mul(24))?;
                    self.tick((a.len() + b.len()) as u64)?;
                    let mut v: Vec<V> = Vec::with_capacity(a.len() + b.len());
                    v.extend(a.iter().cloned());
                    v.extend(b.iter().cloned());
                    self.mk_list(v)
                }
                _ => match (num(&x), num(&y)) {
                    (Some(a), Some(b)) => Ok(V::Float(a + b)),
                    _ => Err(self.rt(&format!("cannot add a {} and a {}", type_name(&x), type_name(&y)))),
                },
            },
            _ => self.arith(op, x, y),
        }
    }

    fn arith(&mut self, op: BinOp, x: V, y: V) -> R<V> {
        if op == BinOp::Mul {
            match (&x, &y) {
                (V::Str(s), V::Int(n)) | (V::Int(n), V::Str(s)) => {
                    if *n < 0 {
                        return Err(self.rt("a text cannot be repeated a negative number of times"));
                    }
                    let total = (s.len() as u64).saturating_mul(*n as u64);
                    self.cap_value(usize::try_from(total).unwrap_or(usize::MAX))?;
                    self.tick(total / 64)?;
                    let r = s.repeat(*n as usize);
                    return self.mk_str(r);
                }
                (V::List(l), V::Int(n)) | (V::Int(n), V::List(l)) => {
                    if *n < 0 {
                        return Err(self.rt("a list cannot be repeated a negative number of times"));
                    }
                    if l.is_empty() {
                        return self.mk_list(Vec::new());
                    }
                    let total = (l.len() as u64).saturating_mul(*n as u64);
                    self.cap_value(usize::try_from(total.saturating_mul(24)).unwrap_or(usize::MAX))?;
                    self.tick(total)?;
                    let mut v: Vec<V> = Vec::with_capacity(total.min(1 << 20) as usize);
                    for _ in 0..*n {
                        v.extend(l.iter().cloned());
                    }
                    return self.mk_list(v);
                }
                _ => {}
            }
        }
        match (&x, &y) {
            (V::Int(a), V::Int(b)) => {
                let (a, b) = (*a, *b);
                match op {
                    BinOp::Sub => match a.checked_sub(b) {
                        Some(r) => Ok(V::Int(r)),
                        None => Err(self.rt("integer overflow")),
                    },
                    BinOp::Mul => match a.checked_mul(b) {
                        Some(r) => Ok(V::Int(r)),
                        None => Err(self.rt("integer overflow")),
                    },
                    BinOp::Div => {
                        if b == 0 {
                            Err(self.rt("division by zero"))
                        } else {
                            Ok(V::Float(a as f64 / b as f64))
                        }
                    }
                    BinOp::IDiv => {
                        if b == 0 {
                            return Err(self.rt("division by zero"));
                        }
                        match a.checked_div(b) {
                            None => Err(self.rt("integer overflow")),
                            Some(q) => {
                                // floor division: round toward minus infinity
                                let q = if !plant(14) && a % b != 0 && ((a < 0) != (b < 0)) { q - 1 } else { q };
                                Ok(V::Int(q))
                            }
                        }
                    }
                    BinOp::Mod => {
                        if b == 0 {
                            return Err(self.rt("division by zero"));
                        }
                        match a.checked_rem(b) {
                            None => Err(self.rt("integer overflow")),
                            Some(r) => {
                                // the sign of the result follows the divisor
                                let r = if !plant(15) && r != 0 && ((r < 0) != (b < 0)) { r + b } else { r };
                                Ok(V::Int(r))
                            }
                        }
                    }
                    _ => Err(self.rt("internal: not an arithmetic operator")),
                }
            }
            _ => match (num(&x), num(&y)) {
                (Some(a), Some(b)) => match op {
                    BinOp::Sub => Ok(V::Float(a - b)),
                    BinOp::Mul => Ok(V::Float(a * b)),
                    BinOp::Div | BinOp::IDiv | BinOp::Mod if b == 0.0 => Err(self.rt("division by zero")),
                    BinOp::Div => Ok(V::Float(a / b)),
                    BinOp::IDiv => Ok(V::Float((a / b).floor())),
                    BinOp::Mod => Ok(V::Float(a - b * (a / b).floor())),
                    _ => Err(self.rt("internal: not an arithmetic operator")),
                },
                _ => Err(self.rt(&format!("cannot use `{}` on a {} and a {}", op_sym(op), type_name(&x), type_name(&y)))),
            },
        }
    }

    // ---------------------------------------------------------------------------------------- calls

    fn call(&mut self, name: &str, args: &[Expr]) -> R<V> {
        if name == "append" && !self.fns.contains_key("append") {
            return self.append_call(args);
        }
        let mut vals = Vec::with_capacity(args.len());
        for a in args {
            vals.push(self.eval(a)?);
        }
        if let Some((params, body)) = self.fns.get(name).copied() {
            return self.call_user(params, body, vals);
        }
        self.builtin(name, vals)
    }

    fn call_user(&mut self, params: &[String], body: &[Stmt], vals: Vec<V>) -> R<V> {
        let max = if plant(6) { self.lim.max_depth.saturating_mul(4) } else { self.lim.max_depth };
        if self.frames.len() > max {
            return Err(err_depth(self.frames.len() - 1));
        }
        if params.len() != vals.len() {
            return Err(self.rt("wrong number of arguments"));
        }
        let mut sc = HashMap::new();
        for (p, v) in params.iter().zip(vals) {
            sc.insert(p.clone(), v);
        }
        let line = self.line;
        self.frames.push(vec![sc]);
        let r = self.exec_stmts(body);
        self.frames.pop();
        self.line = line;
        match r? {
            Flow::Return(v) => Ok(v),
            _ => Ok(V::Null),
        }
    }

    fn append_call(&mut self, args: &[Expr]) -> R<V> {
        let (Some(Expr::Var(name)), Some(ve)) = (args.first(), args.get(1)) else {
            return Err(self.rt("append needs a variable and a value"));
        };
        let item = self.eval(ve)?;
        if depth(&item) >= MAX_NEST {
            return Err(self.rt("a list or map is nested too deeply"));
        }
        let (fi, si) = self.locate(name)?;
        let (len, shared) = match self.frames[fi][si].get(name.as_str()) {
            Some(V::List(l)) => (l.len(), Rc::strong_count(l) > 1),
            _ => return Err(self.rt(&format!("append needs a list, but `{name}` is not one"))),
        };
        self.cap_value((len + 1).saturating_mul(24))?;
        self.note_alloc(24 + size(&item) + if shared { len * 24 } else { 0 })?;
        if let Some(V::List(rc)) = self.frames[fi][si].get_mut(name.as_str()) {
            Rc::make_mut(rc).push(item);
        }
        Ok(V::Null)
    }

    fn table(&self) -> R<Rc<Table>> {
        match &self.table {
            Some(t) => Ok(t.clone()),
            None => Err(self.rt("this program has no table: open a sheet first")),
        }
    }

    fn s_of(&self, v: &V, what: &str) -> R<Rc<str>> {
        match v {
            V::Str(s) => Ok(s.clone()),
            o => Err(self.rt(&format!("{what} must be a text, not a {}", type_name(o)))),
        }
    }

    fn i_of(&self, v: &V, what: &str) -> R<i64> {
        match v {
            V::Int(n) => Ok(*n),
            o => Err(self.rt(&format!("{what} must be a whole number, not a {}", type_name(o)))),
        }
    }

    fn l_of(&self, v: &V, what: &str) -> R<Rc<Vec<V>>> {
        match v {
            V::List(l) => Ok(l.clone()),
            V::Map(_) => Err(self.rt(&format!("{what} must be a list, not a map: keys(m) and values(m) give lists"))),
            o => Err(self.rt(&format!("{what} must be a list, not a {}", type_name(o)))),
        }
    }

    /// The items of a list, or the values of a map (sum and mean of a map of totals can only mean its values).
    fn nums_of(&mut self, v: &V, what: &str) -> R<Rc<Vec<V>>> {
        match v {
            V::Map(m) => {
                self.cap_value(m.len().saturating_mul(24))?;
                self.tick(m.len() as u64)?;
                Ok(Rc::new(m.iter().map(|(_, x)| x.clone()).collect()))
            }
            o => self.l_of(o, what),
        }
    }

    /// A sort order of `keys` as a permutation (stable; null last in both directions).
    fn sort_perm(&mut self, keys: &[V], desc: bool) -> R<Vec<usize>> {
        self.tick((keys.len() as u64).saturating_mul(4))?;
        let mut kind = 0u8;
        let mut any_float = false;
        for k in keys {
            let c = match k {
                V::Null => continue,
                V::Int(_) => 1,
                V::Float(_) => {
                    any_float = true;
                    1
                }
                V::Str(_) => 2,
                V::Bool(_) => 3,
                o => return Err(self.rt(&format!("cannot sort a {}", type_name(o)))),
            };
            if kind == 0 {
                kind = c;
            } else if kind != c {
                return Err(self.rt("cannot sort numbers, texts and booleans together"));
            }
        }
        let mut idx: Vec<usize> = (0..keys.len()).collect();
        idx.sort_by(|&x, &y| {
            let (a, b) = (&keys[x], &keys[y]);
            match (a, b) {
                (V::Null, V::Null) => Ordering::Equal,
                (V::Null, _) => Ordering::Greater,
                (_, V::Null) => Ordering::Less,
                _ => {
                    let o = match (a, b) {
                        (V::Int(p), V::Int(q)) if !any_float => p.cmp(q),
                        (V::Str(p), V::Str(q)) => p.cmp(q),
                        (V::Bool(p), V::Bool(q)) => p.cmp(q),
                        _ => num(a).unwrap_or(0.0).total_cmp(&num(b).unwrap_or(0.0)),
                    };
                    if desc && !plant(17) {
                        o.reverse()
                    } else {
                        o
                    }
                }
            }
        });
        Ok(idx)
    }

    fn extreme(&mut self, l: &[V], want_max: bool) -> R<V> {
        self.tick(l.len() as u64)?;
        let mut best: Option<&V> = None;
        for x in l {
            if matches!(x, V::Null) {
                continue;
            }
            match best {
                None => best = Some(x),
                Some(b) => {
                    let o = self.compare(x, b)?;
                    if (want_max && o == Ordering::Greater) || (!want_max && o == Ordering::Less) {
                        best = Some(x);
                    }
                }
            }
        }
        Ok(best.cloned().unwrap_or(V::Null))
    }

    fn builtin(&mut self, name: &str, a: Vec<V>) -> R<V> {
        match builtin_arity(name) {
            Some((lo, hi)) => {
                if a.len() < lo || a.len() > hi {
                    return Err(self.rt(&format!("`{name}` was called with the wrong number of arguments")));
                }
            }
            None => return Err(self.rt(&format!("unknown function `{name}`"))),
        }
        match name {
            "print" => {
                let cap = self.lim.max_output_bytes;
                let mut line = String::new();
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        line.push(' ');
                    }
                    if !show(v, &mut line, cap, true) {
                        return Err(err_output(cap));
                    }
                }
                line.push('\n');
                if self.out.len() + line.len() > cap && !plant(5) {
                    return Err(err_output(cap));
                }
                self.out.push_str(&line);
                Ok(V::Null)
            }
            "len" => match &a[0] {
                V::Str(s) => {
                    self.tick(s.len() as u64 / 64)?;
                    Ok(V::Int(s.chars().count() as i64))
                }
                V::List(l) => Ok(V::Int(l.len() as i64)),
                V::Map(m) => Ok(V::Int(m.len() as i64)),
                V::Row(t, _) => Ok(V::Int(t.cols.len() as i64)),
                o => Err(self.rt(&format!("len needs a text, a list or a map, not a {}", type_name(o)))),
            },
            "str" => {
                let mut s = String::new();
                if !show(&a[0], &mut s, self.lim.max_value_bytes, true) {
                    return Err(err_memory("value", s.len()));
                }
                self.mk_str(s)
            }
            "type" => Ok(st(type_name(&a[0]).to_string())),
            "int" => match &a[0] {
                V::Int(n) => Ok(V::Int(*n)),
                V::Float(f) => {
                    if f.is_finite() && f.abs() < 9.2e18 {
                        Ok(V::Int(f.trunc() as i64))
                    } else {
                        Err(self.rt("this number does not fit in an integer"))
                    }
                }
                V::Bool(b) => Ok(V::Int(i64::from(*b))),
                V::Str(s) => match s.trim().parse::<i64>() {
                    Ok(n) => Ok(V::Int(n)),
                    Err(_) => Err(self.rt(&format!("cannot read {:?} as a whole number", short(s)))),
                },
                o => Err(self.rt(&format!("cannot turn a {} into a whole number", type_name(o)))),
            },
            "float" => match &a[0] {
                V::Int(n) => Ok(V::Float(*n as f64)),
                V::Float(f) => Ok(V::Float(*f)),
                V::Str(s) => match s.trim().parse::<f64>() {
                    Ok(f) if f.is_finite() => Ok(V::Float(f)),
                    _ => Err(self.rt(&format!("cannot read {:?} as a number", short(s)))),
                },
                o => Err(self.rt(&format!("cannot turn a {} into a number", type_name(o)))),
            },
            "abs" => match &a[0] {
                V::Int(n) => match n.checked_abs() {
                    Some(m) => Ok(V::Int(m)),
                    None => Err(self.rt("integer overflow")),
                },
                V::Float(f) => Ok(V::Float(f.abs())),
                o => Err(self.rt(&format!("abs needs a number, not a {}", type_name(o)))),
            },
            "round" => {
                let nd = if a.len() == 2 { self.i_of(&a[1], "the number of decimals")? } else { 0 };
                if !(0..=10).contains(&nd) {
                    return Err(self.rt("the number of decimals must be from 0 to 10"));
                }
                match &a[0] {
                    V::Int(n) => Ok(V::Int(*n)),
                    V::Float(f) => {
                        if !f.is_finite() {
                            Ok(V::Float(*f))
                        } else if nd == 0 {
                            let r = f.round();
                            if r.abs() < 9.2e18 {
                                Ok(V::Int(r as i64))
                            } else {
                                Ok(V::Float(r))
                            }
                        } else {
                            let m = 10f64.powi(nd as i32);
                            Ok(V::Float((f * m).round() / m))
                        }
                    }
                    o => Err(self.rt(&format!("round needs a number, not a {}", type_name(o)))),
                }
            }
            "floor" | "ceil" => match &a[0] {
                V::Int(n) => Ok(V::Int(*n)),
                V::Float(f) => {
                    let r = if name == "floor" { f.floor() } else { f.ceil() };
                    if r.is_finite() && r.abs() < 9.2e18 {
                        Ok(V::Int(r as i64))
                    } else {
                        Ok(V::Float(r))
                    }
                }
                o => Err(self.rt(&format!("{name} needs a number, not a {}", type_name(o)))),
            },
            "range" => {
                let (lo, hi) = if a.len() == 2 { (self.i_of(&a[0], "range")?, self.i_of(&a[1], "range")?) } else { (0, self.i_of(&a[0], "range")?) };
                let count = if hi > lo { hi.saturating_sub(lo) as u64 } else { 0 };
                self.cap_value(usize::try_from(count.saturating_mul(24)).unwrap_or(usize::MAX))?;
                self.tick(count)?;
                let v: Vec<V> = (lo..lo + count as i64).map(V::Int).collect();
                self.mk_list(v)
            }
            "contains" => match (&a[0], &a[1]) {
                (V::Str(h), V::Str(n)) => {
                    self.tick(h.len() as u64 / 64)?;
                    Ok(V::Bool(h.contains(&**n)))
                }
                (V::List(l), x) => {
                    self.tick(l.len() as u64)?;
                    Ok(V::Bool(l.iter().any(|y| veq(y, x))))
                }
                (V::Map(m), V::Str(k)) => Ok(V::Bool(m.iter().any(|(kk, _)| **kk == **k))),
                (h, _) => Err(self.rt(&format!("contains needs a text, a list or a map, not a {}", type_name(h)))),
            },
            "upper" | "lower" | "trim" => {
                let s = self.s_of(&a[0], &format!("the argument of {name}"))?;
                self.tick(s.len() as u64 / 64)?;
                let r = match name {
                    "upper" => s.to_uppercase(),
                    "lower" => s.to_lowercase(),
                    _ => s.trim().to_string(),
                };
                self.mk_str(r)
            }
            "split" => {
                let h = self.s_of(&a[0], "the first argument of split")?;
                let sep = self.s_of(&a[1], "the separator of split")?;
                if sep.is_empty() {
                    return Err(self.rt("the separator of split cannot be empty"));
                }
                self.tick(h.len() as u64 / 64)?;
                let cnt = h.matches(&*sep).count() + 1;
                self.cap_value(cnt.saturating_mul(48).saturating_add(h.len()))?;
                let parts: Vec<V> = h.split(&*sep).map(|p| V::Str(Rc::from(p))).collect();
                self.mk_list(parts)
            }
            "join" => {
                let l = self.l_of(&a[0], "the first argument of join")?;
                let sep = self.s_of(&a[1], "the separator of join")?;
                self.tick(l.len() as u64)?;
                let cap = self.lim.max_value_bytes;
                let mut out = String::new();
                for (i, x) in l.iter().enumerate() {
                    if i > 0 {
                        out.push_str(&sep);
                    }
                    if !show(x, &mut out, cap, true) {
                        return Err(err_memory("value", out.len()));
                    }
                }
                self.mk_str(out)
            }
            "slice" => {
                let (lo, hi) = (self.i_of(&a[1], "the start of slice")?, self.i_of(&a[2], "the end of slice")?);
                let span = |n: usize| -> (usize, usize) {
                    let n = n as i64;
                    let f = |i: i64| -> i64 { if i < 0 { (n + i).max(0) } else { i.min(n) } };
                    let (s, e) = (f(lo), f(hi));
                    if s < e {
                        (s as usize, e as usize)
                    } else {
                        (0, 0)
                    }
                };
                match &a[0] {
                    V::List(l) => {
                        let (s, e) = span(l.len());
                        self.tick((e - s) as u64)?;
                        let v: Vec<V> = l[s..e].to_vec();
                        self.mk_list(v)
                    }
                    V::Str(t) => {
                        let chars: Vec<char> = t.chars().collect();
                        let (s, e) = span(chars.len());
                        self.tick((e - s) as u64 / 8)?;
                        let r: String = chars[s..e].iter().collect();
                        self.mk_str(r)
                    }
                    o => Err(self.rt(&format!("slice needs a list or a text, not a {}", type_name(o)))),
                }
            }
            "keys" => match &a[0] {
                V::Map(m) => {
                    let v: Vec<V> = m.iter().map(|(k, _)| V::Str(k.clone())).collect();
                    self.mk_list(v)
                }
                V::Row(t, _) => {
                    let v: Vec<V> = t.cols.iter().map(|c| V::Str(Rc::from(c.name.as_str()))).collect();
                    self.mk_list(v)
                }
                o => Err(self.rt(&format!("keys needs a map or a row, not a {}", type_name(o)))),
            },
            "values" => match &a[0] {
                V::Map(_) => {
                    let l = self.nums_of(&a[0], "values")?;
                    self.mk_list(l.to_vec())
                }
                o => Err(self.rt(&format!("values needs a map, not a {}", type_name(o)))),
            },
            "has" => {
                let k = self.s_of(&a[1], "the key of has")?;
                match &a[0] {
                    V::Map(_) | V::Row(..) => Ok(V::Bool(self.lookup(&a[0], &k).is_some())),
                    o => Err(self.rt(&format!("has needs a map or a row, not a {}", type_name(o)))),
                }
            }
            "get" => {
                let k = self.s_of(&a[1], "the key of get")?;
                match &a[0] {
                    V::Map(_) | V::Row(..) => Ok(self.lookup(&a[0], &k).unwrap_or_else(|| a.get(2).cloned().unwrap_or(V::Null))),
                    o => Err(self.rt(&format!("get needs a map or a row, not a {}", type_name(o)))),
                }
            }
            "reverse" => match &a[0] {
                V::List(l) => {
                    self.tick(l.len() as u64)?;
                    let v: Vec<V> = l.iter().rev().cloned().collect();
                    self.mk_list(v)
                }
                V::Str(s) => {
                    self.tick(s.len() as u64 / 8)?;
                    let r: String = s.chars().rev().collect();
                    self.mk_str(r)
                }
                o => Err(self.rt(&format!("reverse needs a list or a text, not a {}", type_name(o)))),
            },
            "distinct" => {
                let l = self.l_of(&a[0], "the argument of distinct")?;
                self.tick(l.len() as u64)?;
                let mut seen: HashSet<String> = HashSet::new();
                let mut v: Vec<V> = Vec::new();
                for x in l.iter() {
                    if seen.insert(key_of(x)) {
                        v.push(x.clone());
                    }
                }
                self.mk_list(v)
            }
            "sum" => {
                let l = self.nums_of(&a[0], "the argument of sum")?;
                self.tick(l.len() as u64)?;
                let mut isum: i64 = 0;
                let mut fsum: f64 = 0.0;
                let mut any_f = false;
                for x in l.iter() {
                    match x {
                        V::Null => {}
                        V::Int(n) => {
                            if any_f {
                                fsum += *n as f64;
                            } else {
                                match isum.checked_add(*n) {
                                    Some(s) => isum = s,
                                    None => {
                                        any_f = true;
                                        fsum = isum as f64 + *n as f64;
                                    }
                                }
                            }
                        }
                        V::Float(f) => {
                            if !any_f {
                                any_f = true;
                                fsum = isum as f64;
                            }
                            fsum += *f;
                        }
                        o => return Err(self.rt(&format!("sum needs numbers, but the list has a {}", type_name(o)))),
                    }
                }
                Ok(if any_f { V::Float(fsum) } else { V::Int(isum) })
            }
            "mean" => {
                let l = self.nums_of(&a[0], "the argument of mean")?;
                self.tick(l.len() as u64)?;
                let mut total = 0.0f64;
                let mut n = 0usize;
                for x in l.iter() {
                    match x {
                        V::Null => {}
                        V::Int(_) | V::Float(_) => {
                            total += num(x).unwrap_or(0.0);
                            n += 1;
                        }
                        o => return Err(self.rt(&format!("mean needs numbers, but the list has a {}", type_name(o)))),
                    }
                }
                let divisor = if plant(18) { l.len() } else { n };
                if divisor == 0 || n == 0 {
                    Ok(V::Null)
                } else {
                    Ok(V::Float(total / divisor as f64))
                }
            }
            "min" | "max" => {
                let l = self.l_of(&a[0], &format!("the argument of {name}"))?;
                self.extreme(&l, name == "max")
            }
            "count" => {
                let l = self.l_of(&a[0], "the argument of count")?;
                self.tick(l.len() as u64)?;
                Ok(V::Int(l.iter().filter(|x| !matches!(x, V::Null)).count() as i64))
            }
            "sort" if a.len() == 2 => self.builtin("sort_by", a),
            "sort_desc" if a.len() == 2 => self.builtin(if plant(25) { "sort_by" } else { "sort_by_desc" }, a),
            "sort" | "sort_desc" => {
                let l = self.l_of(&a[0], &format!("the argument of {name}"))?;
                let perm = self.sort_perm(&l, name == "sort_desc")?;
                let v: Vec<V> = perm.into_iter().map(|i| l[i].clone()).collect();
                self.mk_list(v)
            }
            "rows" => {
                let t = self.table()?;
                let n = t.rows;
                self.cap_value(n.saturating_mul(24))?;
                self.tick(n as u64)?;
                self.note_alloc(n * 24)?;
                let v: Vec<V> = (0..n).map(|r| V::Row(t.clone(), r)).collect();
                Ok(V::List(Rc::new(v)))
            }
            "nrows" => Ok(V::Int(self.table()?.rows as i64)),
            "columns" => {
                let t = self.table()?;
                let v: Vec<V> = t.cols.iter().map(|c| V::Str(Rc::from(c.name.as_str()))).collect();
                self.mk_list(v)
            }
            "col" => {
                let t = self.table()?;
                let nm = self.s_of(&a[0], "the column name")?;
                let Some(c) = t.find(&nm) else {
                    let names: Vec<&str> = t.cols.iter().take(12).map(|c| c.name.as_str()).collect();
                    return Err(self.rt(&format!("there is no column called {:?} (columns: {})", short(&nm), names.join(", "))));
                };
                let n = t.rows;
                self.cap_value(n.saturating_mul(24))?;
                self.tick(n as u64)?;
                self.note_alloc(n * 32)?;
                let v: Vec<V> = t.data[c].iter().map(cell_to_v).collect();
                Ok(V::List(Rc::new(v)))
            }
            "pluck" | "sort_by" | "sort_by_desc" => {
                let l = self.l_of(&a[0], &format!("the first argument of {name}"))?;
                let nm = self.s_of(&a[1], "the column name")?;
                self.tick(l.len() as u64)?;
                let mut keys: Vec<V> = Vec::with_capacity(l.len());
                for item in l.iter() {
                    keys.push(self.field(item, &nm)?);
                }
                if name == "pluck" {
                    return self.mk_list(keys);
                }
                let perm = self.sort_perm(&keys, name == "sort_by_desc")?;
                let v: Vec<V> = perm.into_iter().map(|i| l[i].clone()).collect();
                self.mk_list(v)
            }
            "filter" => {
                let l = self.l_of(&a[0], "the first argument of filter")?;
                let nm = self.s_of(&a[1], "the column name")?;
                // without a comparison it is "=="; a comparison without a value is an error, not a search for the text ">="
                let ops = ["==", "!=", "<", "<=", ">", ">=", "contains"];
                let op = if a.len() == 3 { Rc::from("==") } else { self.s_of(&a[2], "the comparison of filter")? };
                if a.len() == 3 && matches!(&a[2], V::Str(s) if ops.contains(&&**s)) {
                    return Err(self.rt("filter needs a value after the comparison: filter(rows(), \"Column\", \"==\", value)"));
                }
                if !ops.contains(&&*op) {
                    return Err(self.rt("the comparison of filter must be one of == != < <= > >= contains"));
                }
                self.tick(l.len() as u64)?;
                let want = &a[a.len() - 1];
                let mut kept: Vec<V> = Vec::new();
                for item in l.iter() {
                    let fv = self.field(item, &nm)?;
                    let keep = match &*op {
                        "==" => veq(&fv, want),
                        "!=" => !veq(&fv, want),
                        "contains" => match (&fv, want) {
                            (V::Str(h), V::Str(n)) => h.contains(&**n),
                            _ => false,
                        },
                        o => match cmp_v(&fv, want) {
                            Some(ord) => match o {
                                "<" => ord == Ordering::Less,
                                "<=" => ord != Ordering::Greater,
                                ">" => ord == Ordering::Greater,
                                _ => ord != Ordering::Less,
                            },
                            None => false,
                        },
                    };
                    if keep {
                        kept.push(item.clone());
                    }
                }
                self.mk_list(kept)
            }
            "group_by" => {
                let l = self.l_of(&a[0], "the first argument of group_by")?;
                let nm = self.s_of(&a[1], "the column name")?;
                self.tick((l.len() as u64).saturating_mul(2))?;
                let mut index: HashMap<String, usize> = HashMap::new();
                let mut groups: Vec<(V, Vec<V>)> = Vec::new();
                for item in l.iter() {
                    let fv = self.field(item, &nm)?;
                    let k = key_of(&fv);
                    match index.get(&k) {
                        Some(&i) => groups[i].1.push(item.clone()),
                        None => {
                            index.insert(k, groups.len());
                            groups.push((fv, vec![item.clone()]));
                        }
                    }
                }
                if plant(19) {
                    groups.sort_by_key(|g| key_of(&g.0)); // planted: the groups lose their order of first appearance
                }
                self.note_alloc(l.len() * 24 + groups.len() * 160)?;
                let mut out: Vec<V> = Vec::with_capacity(groups.len());
                for (k, items) in groups {
                    let n = items.len() as i64;
                    let rows = self.mk_list(items)?;
                    out.push(self.mk_map(vec![(Rc::from("key"), k), (Rc::from("rows"), rows), (Rc::from("count"), V::Int(n))])?);
                }
                self.mk_list(out)
            }
            _ => Err(self.rt(&format!("unknown function `{name}`"))),
        }
    }
}
