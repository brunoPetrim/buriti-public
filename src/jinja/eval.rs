//! The interpreter: statements, expressions, scopes, macros, resource limits. Builtin filters, tests, methods and functions are in
//! `builtins.rs` (also `impl Interp`).
//!
//! Safety: the template text comes from a downloaded model file. The interpreter has no way to reach a file, the network, a process or the
//! environment; it counts every evaluation step, every loop iteration, the output size and the nesting depth and stops with a coded
//! error when a limit is hit; all integer arithmetic is checked; nothing in it panics on valid input of any shape.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::rc::Rc;

use super::ast::*;
use super::error::{JResult, JinjaError};
use super::jstr::JStr;
use super::parser::parse_template;
use super::plant;
use super::value::*;

/// Resource limits of one render.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Evaluation steps (one per expression node and per loop iteration).
    pub max_steps: u64,
    /// Bytes of output (one buffer; a macro result counts on its own).
    pub max_output: usize,
    /// Loop iterations over the whole render.
    pub max_iterations: u64,
    /// Nesting depth of expressions, blocks and macro calls together.
    pub max_depth: u32,
    /// Length of a `range(...)`.
    pub max_range: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_steps: 20_000_000, max_output: 16 << 20, max_iterations: 2_000_000, max_depth: 160, max_range: 1_000_000 }
    }
}

/// A calendar date and time (what `strftime_now` formats). The clock is injectable so the tests do not depend on today's date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Civil {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl Civil {
    /// From seconds since 1970-01-01 00:00:00 UTC.
    pub fn from_unix(secs: i64) -> Civil {
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        // civil_from_days (Howard Hinnant)
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = z.rem_euclid(146_097);
        let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
        let year = if m <= 2 { y + 1 } else { y };
        Civil { year, month: m, day: d, hour: (rem / 3600) as u32, minute: ((rem % 3600) / 60) as u32, second: (rem % 60) as u32 }
    }

    pub fn system_utc() -> Civil {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        Civil::from_unix(secs)
    }

    /// 0 = Sunday.
    pub fn weekday(&self) -> u32 {
        // days since the epoch, then 1970-01-01 was a Thursday
        let (y, m) = if self.month <= 2 { (self.year - 1, self.month as i64 + 9) } else { (self.year, self.month as i64 - 3) };
        let era = y.div_euclid(400);
        let yoe = y.rem_euclid(400);
        let doy = (153 * m + 2) / 5 + self.day as i64 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146_097 + doe - 719_468;
        ((days + 4).rem_euclid(7)) as u32
    }

    pub fn day_of_year(&self) -> u32 {
        const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
        let leap = (self.year % 4 == 0 && self.year % 100 != 0) || self.year % 400 == 0;
        let m = (self.month.clamp(1, 12) - 1) as usize;
        CUM[m] + self.day + if leap && self.month > 2 { 1 } else { 0 }
    }
}

#[derive(Clone, Debug)]
pub struct RenderOptions {
    pub limits: Limits,
    /// `strftime_now` reads this; `None` = the system clock in UTC.
    pub now: Option<Civil>,
    /// Print `{{ value }}` the way llama.cpp does (recorded from its `/apply-template`, b12606 and b13526): a list prints its items one after
    /// the other with no separator, an object and `none` print nothing. Jinja2 (the default here) prints their Python repr.
    pub llama_print: bool,
}

impl Default for RenderOptions {
    fn default() -> RenderOptions {
        RenderOptions { limits: Limits::default(), now: None, llama_print: false }
    }
}

/// Positional and keyword arguments of a call.
#[derive(Clone, Default)]
pub struct Args {
    pub pos: Vec<Value>,
    pub kw: Vec<(String, Value)>,
}

impl Args {
    pub fn positional(pos: Vec<Value>) -> Args {
        Args { pos, kw: Vec::new() }
    }

    /// The keyword `name` when present, else the positional argument at `idx`.
    pub fn get(&self, idx: usize, name: &str) -> Option<&Value> {
        match self.kw.iter().find(|(k, _)| k == name) {
            Some((_, v)) => Some(v),
            None => self.pos.get(idx),
        }
    }
}

pub(super) enum Flow {
    Next,
    Break,
    Continue,
}

pub struct Interp {
    pub(super) limits: Limits,
    pub(super) steps: u64,
    pub(super) iters: u64,
    pub(super) depth: u32,
    pub(super) now: Civil,
    pub(super) llama_print: bool,
}

/// A parsed template, ready to render any number of times.
pub struct Template {
    stmts: Vec<Stmt>,
}

impl Template {
    pub fn parse(src: &str) -> JResult<Template> {
        Ok(Template { stmts: parse_template(src)? })
    }

    /// Renders with the given top-level variables. The result keeps track of which bytes came from data strings.
    pub fn render(&self, vars: &[(String, Value)], opts: &RenderOptions) -> JResult<JStr> {
        self.render_counted(vars, opts).map(|(out, _)| out)
    }

    /// `render` plus the number of evaluation steps it took (the unit of `Limits::max_steps`); the speed tests of the generic chat path read it to prove a
    /// render grows in proportion to the conversation (a34).
    pub fn render_counted(&self, vars: &[(String, Value)], opts: &RenderOptions) -> JResult<(JStr, u64)> {
        let root = Scope::new(None);
        for (k, v) in vars {
            root.set(k, v.clone());
        }
        let mut it = Interp { limits: opts.limits.clone(), steps: 0, iters: 0, depth: 0, now: opts.now.unwrap_or_else(Civil::system_utc), llama_print: opts.llama_print };
        let mut out = JStr::default();
        it.exec_block(&self.stmts, &root, &mut out)?;
        Ok((out, it.steps))
    }
}

/// Parse and render in one call (tests and one-off uses).
/// What llama.cpp prints for `{{ value }}` (see `RenderOptions::llama_print`): `none` and an object print nothing, a list prints its items
/// joined without a separator, every other value prints as in Jinja2.
fn llama_print_text(v: &Value, depth: u32) -> JStr {
    match v {
        Value::None | Value::Dict(_) | Value::Namespace(_) => JStr::lit(""),
        Value::List(l) if depth < 16 && !plant(15) => {
            let mut out = JStr::lit("");
            for item in l.borrow().iter() {
                out.push(&llama_print_text(item, depth + 1));
            }
            out
        }
        _ => v.to_jstr(),
    }
}

pub fn render_str(src: &str, vars: &[(String, Value)], opts: &RenderOptions) -> JResult<JStr> {
    Template::parse(src)?.render(vars, opts)
}

const BUILTIN_FUNCS: [&str; 5] = ["range", "namespace", "dict", "raise_exception", "strftime_now"];

fn builtin_name(n: &str) -> Option<&'static str> {
    BUILTIN_FUNCS.iter().find(|b| **b == n).copied()
}

pub(super) fn expr_name(e: &Expr) -> Option<String> {
    match &e.kind {
        ExprKind::Name(n) => Some(n.clone()),
        ExprKind::GetAttr(o, a) => expr_name(o).map(|b| format!("{b}.{a}")),
        _ => None,
    }
}

impl Interp {
    // ------------------------------------------------------------------ limits

    pub(super) fn enter(&mut self) -> JResult<()> {
        self.depth += 1;
        if self.depth > self.limits.max_depth {
            return Err(JinjaError::limit(format!("nesting deeper than {} levels", self.limits.max_depth)));
        }
        Ok(())
    }

    pub(super) fn tick(&mut self) -> JResult<()> {
        self.steps += 1;
        if self.steps > self.limits.max_steps && !plant(9) {
            return Err(JinjaError::limit(format!("more than {} evaluation steps", self.limits.max_steps)));
        }
        Ok(())
    }

    pub(super) fn emit(&self, out: &mut JStr, s: &JStr) -> JResult<()> {
        if out.len() + s.len() > self.limits.max_output {
            return Err(JinjaError::limit(format!("the output is larger than {} bytes", self.limits.max_output)));
        }
        out.push(s);
        Ok(())
    }

    pub(super) fn check_size(&self, n: usize) -> JResult<()> {
        if n > self.limits.max_output {
            return Err(JinjaError::limit(format!("a string larger than {} bytes", self.limits.max_output)));
        }
        Ok(())
    }

    // ------------------------------------------------------------------ statements

    pub(super) fn exec_block(&mut self, stmts: &[Stmt], scope: &Rc<Scope>, out: &mut JStr) -> JResult<Flow> {
        self.enter()?;
        let r = self.exec_block_inner(stmts, scope, out);
        self.depth -= 1;
        r
    }

    fn exec_block_inner(&mut self, stmts: &[Stmt], scope: &Rc<Scope>, out: &mut JStr) -> JResult<Flow> {
        for s in stmts {
            self.tick()?;
            let f = self.exec_stmt(s, scope, out).map_err(|e| e.with_pos(s.line, s.col))?;
            match f {
                Flow::Next => {}
                other => return Ok(other),
            }
        }
        Ok(Flow::Next)
    }

    fn exec_stmt(&mut self, stmt: &Stmt, scope: &Rc<Scope>, out: &mut JStr) -> JResult<Flow> {
        match &stmt.kind {
            StmtKind::Text(t) => {
                let s = JStr::lit(t.as_str());
                self.emit(out, &s)?;
            }
            StmtKind::Print(e) => {
                let v = self.eval(e, scope)?;
                let s = if self.llama_print { llama_print_text(&v, 0) } else { v.to_jstr() };
                self.emit(out, &s)?;
            }
            StmtKind::If { branches, otherwise } => {
                for (cond, body) in branches {
                    if self.eval(cond, scope)?.is_true() {
                        return self.exec_block(body, scope, out);
                    }
                }
                return self.exec_block(otherwise, scope, out);
            }
            StmtKind::For { target, iter, cond, body, otherwise } => {
                return self.exec_for(target, iter, cond.as_ref(), body, otherwise, scope, out);
            }
            StmtKind::Set { target, value } => {
                let v = self.eval(value, scope)?;
                self.assign(target, v, scope)?;
            }
            StmtKind::SetBlock { target, filters, body } => {
                let mut buf = JStr::default();
                self.exec_block(body, scope, &mut buf)?;
                let mut v = Value::Str(buf);
                for f in filters {
                    v = self.apply_filter_call(f, v, scope)?;
                }
                self.assign(target, v, scope)?;
            }
            StmtKind::Macro { name, params, body } => {
                let m = MacroDef { name: name.clone(), params: params.clone(), body: body.clone(), scope: Rc::downgrade(scope) };
                scope.set(name, Value::Macro(Rc::new(m)));
            }
            StmtKind::CallBlock { call, params, body } => {
                if let ExprKind::Call { func, args, kwargs } = &call.kind {
                    let target = self.eval(func, scope)?;
                    let argv = self.eval_args(args, kwargs, scope)?;
                    match target {
                        Value::Macro(m) => {
                            let caller = MacroDef { name: "caller".to_string(), params: params.clone(), body: body.clone(), scope: Rc::downgrade(scope) };
                            let v = self.call_macro(&m, argv, Some(Value::Macro(Rc::new(caller))))?;
                            let s = v.to_jstr();
                            self.emit(out, &s)?;
                        }
                        other => return Err(JinjaError::runtime(format!("a 'call' block needs a macro, got {}", other.type_name()))),
                    }
                }
            }
            StmtKind::FilterBlock { filters, body } => {
                let mut buf = JStr::default();
                self.exec_block(body, scope, &mut buf)?;
                let mut v = Value::Str(buf);
                for f in filters {
                    v = self.apply_filter_call(f, v, scope)?;
                }
                let s = v.to_jstr();
                self.emit(out, &s)?;
            }
            StmtKind::Break => return Ok(Flow::Break),
            StmtKind::Continue => return Ok(Flow::Continue),
            StmtKind::Block(body) => return self.exec_block(body, scope, out),
            StmtKind::Do(e) => {
                self.eval(e, scope)?;
            }
        }
        Ok(Flow::Next)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_for(&mut self, target: &Target, iter: &Expr, cond: Option<&Expr>, body: &[Stmt], otherwise: &[Stmt], scope: &Rc<Scope>, out: &mut JStr) -> JResult<Flow> {
        let it = self.eval(iter, scope)?;
        let mut items = self.iterate(&it)?;
        if let Some(c) = cond {
            let mut kept: Vec<Value> = Vec::new();
            for item in items {
                self.tick()?;
                let s = Scope::new(Some(scope.clone()));
                self.assign(target, item.clone(), &s)?;
                if self.eval(c, &s)?.is_true() {
                    kept.push(item);
                }
            }
            items = kept;
        }
        if items.is_empty() {
            return self.exec_block(otherwise, scope, out);
        }
        self.iters += items.len() as u64;
        if self.iters > self.limits.max_iterations {
            return Err(JinjaError::limit(format!("more than {} loop iterations", self.limits.max_iterations)));
        }
        let n = items.len();
        for i in 0..n {
            self.tick()?;
            let s = Scope::new(Some(scope.clone()));
            self.assign(target, items[i].clone(), &s)?;
            let last = if plant(2) { i + 2 >= n } else { i + 1 == n };
            let mut lp = Dict::new();
            lp.set_lit("index", Value::Int(i as i64 + 1));
            lp.set_lit("index0", Value::Int(i as i64));
            lp.set_lit("first", Value::Bool(i == 0));
            lp.set_lit("last", Value::Bool(last));
            lp.set_lit("length", Value::Int(n as i64));
            lp.set_lit("revindex", Value::Int((n - i) as i64));
            lp.set_lit("revindex0", Value::Int((n - i) as i64 - 1));
            lp.set_lit("previtem", if i == 0 { Value::Undefined } else { items[i - 1].clone() });
            lp.set_lit("nextitem", if i + 1 >= n { Value::Undefined } else { items[i + 1].clone() });
            s.set("loop", Value::dict(lp));
            match self.exec_block(body, &s, out)? {
                Flow::Break => break,
                Flow::Continue | Flow::Next => {}
            }
        }
        Ok(Flow::Next)
    }

    pub(super) fn iterate(&mut self, v: &Value) -> JResult<Vec<Value>> {
        match v {
            Value::List(l) => Ok(l.borrow().clone()),
            Value::Dict(d) | Value::Namespace(d) => Ok(d.borrow().items.iter().map(|(k, _)| Value::Str(k.clone())).collect()),
            Value::Str(s) => {
                let bd = s.boundaries();
                Ok((0..bd.len() - 1).map(|i| Value::Str(s.slice_bytes(bd[i], bd[i + 1]))).collect())
            }
            Value::Undefined => Ok(Vec::new()),
            other => Err(JinjaError::runtime(format!("a value of type '{}' is not iterable", other.type_name()))),
        }
    }

    fn assign(&mut self, target: &Target, v: Value, scope: &Rc<Scope>) -> JResult<()> {
        match target {
            Target::Name(n) => {
                scope.set(n, v);
                Ok(())
            }
            Target::Tuple(ts) => {
                let items = self.iterate(&v)?;
                if items.len() != ts.len() {
                    return Err(JinjaError::runtime(format!("cannot unpack {} values into {} names", items.len(), ts.len())));
                }
                for (t, item) in ts.iter().zip(items) {
                    self.assign(t, item, scope)?;
                }
                Ok(())
            }
            Target::Attr(obj, attr) => {
                let o = self.eval(obj, scope)?;
                match o {
                    Value::Namespace(d) => {
                        if !plant(6) {
                            d.borrow_mut().set(JStr::lit(attr.as_str()), v);
                        }
                        Ok(())
                    }
                    other => Err(JinjaError::runtime(format!("cannot assign the attribute '{attr}' of a value of type '{}' (only a namespace allows it)", other.type_name()))),
                }
            }
        }
    }

    // ------------------------------------------------------------------ expressions

    pub(super) fn eval(&mut self, e: &Expr, scope: &Rc<Scope>) -> JResult<Value> {
        self.tick()?;
        self.enter()?;
        let r = self.eval_inner(e, scope).map_err(|x| x.with_pos(e.line, e.col));
        self.depth -= 1;
        r
    }

    fn eval_args(&mut self, args: &[Expr], kwargs: &[(String, Expr)], scope: &Rc<Scope>) -> JResult<Args> {
        let mut a = Args::default();
        for e in args {
            a.pos.push(self.eval(e, scope)?);
        }
        for (k, e) in kwargs {
            a.kw.push((k.clone(), self.eval(e, scope)?));
        }
        Ok(a)
    }

    fn eval_inner(&mut self, e: &Expr, scope: &Rc<Scope>) -> JResult<Value> {
        match &e.kind {
            ExprKind::Const(v) => Ok(v.clone()),
            ExprKind::Name(n) => match scope.get(n) {
                Some(v) => Ok(v),
                None => Ok(match builtin_name(n) {
                    Some(b) => Value::Builtin(b),
                    None => Value::Undefined,
                }),
            },
            ExprKind::List(items) | ExprKind::Tuple(items) => {
                let mut v = Vec::with_capacity(items.len());
                for i in items {
                    v.push(self.eval(i, scope)?);
                }
                Ok(Value::list(v))
            }
            ExprKind::Dict(items) => {
                let mut d = Dict::new();
                for (k, v) in items {
                    let kv = self.eval(k, scope)?;
                    let key = match kv {
                        Value::Str(s) => s,
                        Value::Int(i) => JStr::lit(i.to_string()),
                        other => return Err(JinjaError::runtime(format!("a dict key must be a string or an integer, got {}", other.type_name()))),
                    };
                    let val = self.eval(v, scope)?;
                    d.set(key, val);
                }
                Ok(Value::dict(d))
            }
            ExprKind::Neg(x) => match self.eval(x, scope)? {
                Value::Int(i) => i.checked_neg().map(Value::Int).ok_or_else(|| JinjaError::runtime("integer overflow")),
                Value::Bool(b) => Ok(Value::Int(-i64::from(b))),
                Value::Float(f) => Ok(Value::Float(-f)),
                other => Err(JinjaError::runtime(format!("bad operand type for unary -: '{}'", other.type_name()))),
            },
            ExprKind::Pos(x) => match self.eval(x, scope)? {
                v @ (Value::Int(_) | Value::Float(_)) => Ok(v),
                Value::Bool(b) => Ok(Value::Int(i64::from(b))),
                other => Err(JinjaError::runtime(format!("bad operand type for unary +: '{}'", other.type_name()))),
            },
            ExprKind::Not(x) => Ok(Value::Bool(!self.eval(x, scope)?.is_true())),
            ExprKind::Bin(op, l, r) => {
                let lv = self.eval(l, scope)?;
                let rv = self.eval(r, scope)?;
                self.binop(*op, &lv, &rv)
            }
            ExprKind::And(l, r) => {
                let lv = self.eval(l, scope)?;
                if !lv.is_true() {
                    Ok(lv)
                } else {
                    self.eval(r, scope)
                }
            }
            ExprKind::Or(l, r) => {
                let lv = self.eval(l, scope)?;
                if lv.is_true() {
                    Ok(lv)
                } else {
                    self.eval(r, scope)
                }
            }
            ExprKind::Compare(first, rest) => {
                let mut left = self.eval(first, scope)?;
                for (op, r) in rest {
                    let right = self.eval(r, scope)?;
                    if !self.compare(*op, &left, &right)? {
                        return Ok(Value::Bool(false));
                    }
                    left = right;
                }
                Ok(Value::Bool(true))
            }
            ExprKind::Cond { test, then, other } => {
                if self.eval(test, scope)?.is_true() {
                    self.eval(then, scope)
                } else {
                    match other {
                        Some(o) => self.eval(o, scope),
                        None => Ok(Value::Undefined),
                    }
                }
            }
            ExprKind::GetAttr(obj, name) => {
                let ov = self.eval(obj, scope)?;
                self.get_attr(&ov, name, obj)
            }
            ExprKind::GetItem(obj, idx) => {
                let ov = self.eval(obj, scope)?;
                let iv = self.eval(idx, scope)?;
                self.get_item(&ov, &iv, obj)
            }
            ExprKind::Slice { obj, start, stop, step } => {
                let ov = self.eval(obj, scope)?;
                let mut bounds: Vec<Option<i64>> = Vec::new();
                for part in [start, stop, step] {
                    match part {
                        None => bounds.push(None),
                        Some(p) => match self.eval(p, scope)? {
                            Value::Int(i) => bounds.push(Some(i)),
                            Value::Bool(b) => bounds.push(Some(i64::from(b))),
                            Value::None | Value::Undefined => bounds.push(None),
                            other => return Err(JinjaError::runtime(format!("slice indices must be integers, got {}", other.type_name()))),
                        },
                    }
                }
                self.slice_value(&ov, bounds[0], bounds[1], bounds[2])
            }
            ExprKind::Call { func, args, kwargs } => self.eval_call(func, args, kwargs, scope),
            ExprKind::Filter { obj, name, args, kwargs } => {
                let v = self.eval(obj, scope)?;
                let argv = self.eval_args(args, kwargs, scope)?;
                self.apply_filter(name, v, argv)
            }
            ExprKind::Test { obj, name, args, negated } => {
                let v = self.eval(obj, scope)?;
                let mut argv: Vec<Value> = Vec::new();
                for a in args {
                    argv.push(self.eval(a, scope)?);
                }
                let r = self.run_test(name, &v, &argv)?;
                Ok(Value::Bool(r != *negated))
            }
        }
    }

    pub(super) fn apply_filter_call(&mut self, f: &FilterCall, v: Value, scope: &Rc<Scope>) -> JResult<Value> {
        let argv = self.eval_args(&f.args, &f.kwargs, scope).map_err(|e| e.with_pos(f.line, f.col))?;
        self.apply_filter(&f.name, v, argv).map_err(|e| e.with_pos(f.line, f.col))
    }

    fn eval_call(&mut self, func: &Expr, args: &[Expr], kwargs: &[(String, Expr)], scope: &Rc<Scope>) -> JResult<Value> {
        match &func.kind {
            ExprKind::GetAttr(obj, name) => {
                let ov = self.eval(obj, scope)?;
                let argv = self.eval_args(args, kwargs, scope)?;
                self.call_method(&ov, name, argv, obj)
            }
            ExprKind::Name(n) => {
                let argv = self.eval_args(args, kwargs, scope)?;
                match scope.get(n) {
                    Some(Value::Macro(m)) => self.call_macro(&m, argv, None),
                    Some(other) => self.call_value(&other, argv, n),
                    None => match builtin_name(n) {
                        Some(b) => self.call_builtin(b, argv),
                        None => Err(JinjaError::runtime(format!("'{n}' is undefined, so it cannot be called"))),
                    },
                }
            }
            _ => {
                let f = self.eval(func, scope)?;
                let argv = self.eval_args(args, kwargs, scope)?;
                let label = expr_name(func).unwrap_or_else(|| "value".to_string());
                self.call_value(&f, argv, &label)
            }
        }
    }

    fn call_value(&mut self, f: &Value, argv: Args, label: &str) -> JResult<Value> {
        match f {
            Value::Macro(m) => self.call_macro(m, argv, None),
            Value::Builtin(b) => self.call_builtin(b, argv),
            Value::Undefined => Err(JinjaError::runtime(format!("'{label}' is undefined, so it cannot be called"))),
            other => Err(JinjaError::runtime(format!("'{label}' is a {} and cannot be called", other.type_name()))),
        }
    }

    pub(super) fn call_macro(&mut self, m: &Rc<MacroDef>, args: Args, caller: Option<Value>) -> JResult<Value> {
        self.enter()?;
        let r = self.call_macro_inner(m, args, caller);
        self.depth -= 1;
        r
    }

    fn call_macro_inner(&mut self, m: &Rc<MacroDef>, args: Args, caller: Option<Value>) -> JResult<Value> {
        let def_scope = m.scope.upgrade().ok_or_else(|| JinjaError::runtime(format!("the scope of the macro '{}' no longer exists", m.name)))?;
        let scope = Scope::new(Some(def_scope));
        let params = m.params.clone();
        if args.pos.len() > params.len() {
            return Err(JinjaError::runtime(format!("the macro '{}' takes at most {} arguments but {} were given", m.name, params.len(), args.pos.len())));
        }
        let mut kw = args.kw;
        for (i, p) in params.iter().enumerate() {
            let v = if i < args.pos.len() {
                if kw.iter().any(|(k, _)| *k == p.name) {
                    return Err(JinjaError::runtime(format!("the macro '{}' got more than one value for '{}'", m.name, p.name)));
                }
                args.pos[i].clone()
            } else if let Some(pos) = kw.iter().position(|(k, _)| *k == p.name) {
                kw.remove(pos).1
            } else if let Some(d) = &p.default {
                self.eval(d, &scope)?
            } else {
                Value::Undefined
            };
            scope.set(&p.name, v);
        }
        if let Some((k, _)) = kw.first() {
            return Err(JinjaError::runtime(format!("the macro '{}' got an unexpected argument '{k}'", m.name)));
        }
        if let Some(c) = caller {
            scope.set("caller", c);
        }
        let mut out = JStr::default();
        self.exec_block(&m.body, &scope, &mut out)?;
        Ok(Value::Str(out))
    }

    // ------------------------------------------------------------------ access

    fn get_attr(&mut self, ov: &Value, name: &str, base: &Expr) -> JResult<Value> {
        match ov {
            Value::Dict(d) | Value::Namespace(d) => Ok(d.borrow().get(name).cloned().unwrap_or(Value::Undefined)),
            Value::Undefined => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is undefined (reading the attribute '{name}')"),
                None => format!("cannot read the attribute '{name}' of an undefined value"),
            })),
            Value::None => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is none (reading the attribute '{name}')"),
                None => format!("cannot read the attribute '{name}' of none"),
            })),
            _ => Ok(Value::Undefined),
        }
    }

    fn get_item(&mut self, ov: &Value, iv: &Value, base: &Expr) -> JResult<Value> {
        match ov {
            Value::List(l) => {
                let l = l.borrow();
                match iv {
                    Value::Int(i) => {
                        let n = l.len() as i64;
                        let idx = if *i < 0 { n + *i } else { *i };
                        if idx < 0 || idx >= n {
                            Ok(Value::Undefined)
                        } else {
                            Ok(l[idx as usize].clone())
                        }
                    }
                    Value::Bool(b) => Ok(l.get(usize::from(*b)).cloned().unwrap_or(Value::Undefined)),
                    _ => Ok(Value::Undefined),
                }
            }
            Value::Str(s) => match iv {
                Value::Int(i) => {
                    let n = s.char_len() as i64;
                    let idx = if *i < 0 {
                        if plant(13) {
                            n + *i + 1
                        } else {
                            n + *i
                        }
                    } else {
                        *i
                    };
                    if idx < 0 || idx >= n {
                        Ok(Value::Undefined)
                    } else {
                        Ok(Value::Str(s.slice_chars(idx as usize, idx as usize + 1)))
                    }
                }
                _ => Ok(Value::Undefined),
            },
            Value::Dict(d) | Value::Namespace(d) => {
                let d = d.borrow();
                match iv {
                    Value::Str(k) => Ok(d.get(&k.text).cloned().unwrap_or(Value::Undefined)),
                    Value::Int(i) => Ok(d.get(&i.to_string()).cloned().unwrap_or(Value::Undefined)),
                    _ => Ok(Value::Undefined),
                }
            }
            Value::Undefined => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is undefined (it cannot be indexed)"),
                None => "an undefined value cannot be indexed".to_string(),
            })),
            Value::None => Err(JinjaError::runtime(match expr_name(base) {
                Some(n) => format!("'{n}' is none (it cannot be indexed)"),
                None => "none cannot be indexed".to_string(),
            })),
            _ => Ok(Value::Undefined),
        }
    }

    /// The indices selected by a Python slice.
    fn slice_indices(len: i64, start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<usize> {
        let (lower, upper) = if step < 0 { (-1, len - 1) } else { (0, len) };
        let norm = |s: i64| -> i64 {
            let s = if s < 0 { s + len } else { s };
            if s < lower {
                lower
            } else if s > upper {
                upper
            } else {
                s
            }
        };
        let a = match start {
            None => {
                if step < 0 {
                    upper
                } else {
                    lower
                }
            }
            Some(s) => norm(s),
        };
        let mut b = match stop {
            None => {
                if step < 0 {
                    lower
                } else {
                    upper
                }
            }
            Some(s) => norm(s),
        };
        if plant(1) && step > 0 {
            b = (b + 1).min(len); // planted defect: the stop index is off by one
        }
        let mut out = Vec::new();
        let mut i = a;
        if step > 0 {
            while i < b {
                out.push(i as usize);
                i += step;
            }
        } else {
            while i > b {
                out.push(i as usize);
                i += step;
            }
        }
        out
    }

    fn slice_value(&mut self, ov: &Value, start: Option<i64>, stop: Option<i64>, step: Option<i64>) -> JResult<Value> {
        let step = step.unwrap_or(1);
        if step == 0 {
            return Err(JinjaError::runtime("slice step cannot be zero"));
        }
        match ov {
            Value::List(l) => {
                let l = l.borrow();
                let idx = Interp::slice_indices(l.len() as i64, start, stop, step);
                Ok(Value::list(idx.into_iter().map(|i| l[i].clone()).collect()))
            }
            Value::Str(s) => {
                let bd = s.boundaries();
                let n = bd.len() as i64 - 1;
                let idx = Interp::slice_indices(n, start, stop, step);
                if step == 1 {
                    return Ok(Value::Str(match (idx.first(), idx.last()) {
                        (Some(&a), Some(&b)) => s.slice_bytes(bd[a], bd[b + 1]),
                        _ => JStr::default(),
                    }));
                }
                let mut out = JStr::default();
                for i in idx {
                    out.push(&s.slice_bytes(bd[i], bd[i + 1]));
                }
                Ok(Value::Str(out))
            }
            Value::Undefined => Err(JinjaError::runtime("an undefined value cannot be sliced")),
            Value::None => Err(JinjaError::runtime("none cannot be sliced")),
            other => Err(JinjaError::runtime(format!("a value of type '{}' cannot be sliced", other.type_name()))),
        }
    }

    // ------------------------------------------------------------------ operators

    fn compare(&mut self, op: CmpOp, l: &Value, r: &Value) -> JResult<bool> {
        match op {
            CmpOp::Eq => Ok(values_equal(l, r)),
            CmpOp::Ne => Ok(!values_equal(l, r)),
            CmpOp::Lt | CmpOp::Gt | CmpOp::Le | CmpOp::Ge => {
                let o = compare_values(l, r).map_err(JinjaError::runtime)?;
                Ok(match op {
                    CmpOp::Lt => o == Ordering::Less,
                    CmpOp::Gt => o == Ordering::Greater,
                    CmpOp::Le => o != Ordering::Greater,
                    _ => o != Ordering::Less,
                })
            }
            CmpOp::In => self.contains(l, r),
            CmpOp::NotIn => Ok(!self.contains(l, r)?),
        }
    }

    pub(super) fn contains(&self, needle: &Value, hay: &Value) -> JResult<bool> {
        match hay {
            Value::Str(h) => match needle {
                Value::Str(n) => Ok(h.text.contains(n.text.as_str())),
                other => Err(JinjaError::runtime(format!("'in <string>' needs a string on the left, got {}", other.type_name()))),
            },
            Value::List(l) => Ok(l.borrow().iter().any(|x| values_equal(x, needle))),
            Value::Dict(d) | Value::Namespace(d) => {
                let d = d.borrow();
                if plant(5) {
                    return Ok(d.items.iter().any(|(_, v)| values_equal(v, needle)));
                }
                Ok(match needle {
                    Value::Str(n) => d.contains(&n.text),
                    Value::Int(i) => d.contains(&i.to_string()),
                    _ => false,
                })
            }
            Value::Undefined => Ok(false),
            other => Err(JinjaError::runtime(format!("a value of type '{}' does not support 'in'", other.type_name()))),
        }
    }

    pub(super) fn binop(&mut self, op: BinOp, l: &Value, r: &Value) -> JResult<Value> {
        match op {
            BinOp::Concat => {
                let mut s = l.to_jstr();
                let rs = r.to_jstr();
                self.check_size(s.len() + rs.len())?;
                s.push(&rs);
                Ok(Value::Str(s))
            }
            BinOp::Add => match (l, r) {
                (Value::Str(a), Value::Str(b)) => {
                    self.check_size(a.len() + b.len())?;
                    let mut s = a.clone();
                    s.push(b);
                    Ok(Value::Str(s))
                }
                (Value::List(a), Value::List(b)) => {
                    self.check_size(a.borrow().len() + b.borrow().len())?;
                    let mut v = a.borrow().clone();
                    v.extend(b.borrow().iter().cloned());
                    Ok(Value::list(v))
                }
                _ => self.arith(op, l, r),
            },
            BinOp::Mul => match (l, r) {
                (Value::Str(s), Value::Int(n)) | (Value::Int(n), Value::Str(s)) => {
                    let n = (*n).max(0) as usize;
                    // A repeat count is bounded on its own: an empty operand makes the byte product 0 whatever n is (a60 PARSE-01).
                    if n > self.limits.max_range && !plant(18) {
                        return Err(JinjaError::limit(format!("a repeat count of more than {}", self.limits.max_range)));
                    }
                    self.check_size(s.len().saturating_mul(n))?;
                    let mut out = JStr::default();
                    for _ in 0..n {
                        out.push(s);
                    }
                    Ok(Value::Str(out))
                }
                (Value::List(a), Value::Int(n)) | (Value::Int(n), Value::List(a)) => {
                    let n = (*n).max(0) as usize;
                    if n > self.limits.max_range && !plant(18) {
                        return Err(JinjaError::limit(format!("a repeat count of more than {}", self.limits.max_range)));
                    }
                    // Elements, not bytes: a list of 16M items would take far more memory than a string of 16 MiB.
                    if a.borrow().len().saturating_mul(n) > self.limits.max_range {
                        return Err(JinjaError::limit(format!("a list of more than {} items", self.limits.max_range)));
                    }
                    let mut v = Vec::new();
                    for _ in 0..n {
                        v.extend(a.borrow().iter().cloned());
                    }
                    Ok(Value::list(v))
                }
                _ => self.arith(op, l, r),
            },
            BinOp::Mod => match l {
                Value::Str(fmt) => {
                    let s = self.percent_format(fmt, r)?;
                    Ok(Value::Str(s))
                }
                _ => self.arith(op, l, r),
            },
            _ => self.arith(op, l, r),
        }
    }

    pub(super) fn arith(&mut self, op: BinOp, l: &Value, r: &Value) -> JResult<Value> {
        let bad = || JinjaError::runtime(format!("unsupported operand types for the operator: '{}' and '{}'", l.type_name(), r.type_name()));
        if !l.is_number() || !r.is_number() {
            return Err(bad());
        }
        let overflow = || JinjaError::runtime("integer overflow");
        if let (Some(a), Some(b)) = (as_i64(l), as_i64(r)) {
            return match op {
                BinOp::Add => a.checked_add(b).map(Value::Int).ok_or_else(overflow),
                BinOp::Sub => a.checked_sub(b).map(Value::Int).ok_or_else(overflow),
                BinOp::Mul => a.checked_mul(b).map(Value::Int).ok_or_else(overflow),
                BinOp::Div => {
                    if b == 0 {
                        return Err(JinjaError::runtime("division by zero"));
                    }
                    Ok(Value::Float(a as f64 / b as f64))
                }
                BinOp::FloorDiv => {
                    if b == 0 {
                        return Err(JinjaError::runtime("integer division by zero"));
                    }
                    let q = a.checked_div(b).ok_or_else(overflow)?;
                    let rem = a.checked_rem(b).ok_or_else(overflow)?;
                    if rem != 0 && ((rem < 0) != (b < 0)) && !plant(7) {
                        Ok(Value::Int(q - 1))
                    } else {
                        Ok(Value::Int(q))
                    }
                }
                BinOp::Mod => {
                    if b == 0 {
                        return Err(JinjaError::runtime("integer modulo by zero"));
                    }
                    let rem = a.checked_rem(b).ok_or_else(overflow)?;
                    if rem != 0 && ((rem < 0) != (b < 0)) {
                        Ok(Value::Int(rem + b))
                    } else {
                        Ok(Value::Int(rem))
                    }
                }
                BinOp::Pow => {
                    if b >= 0 {
                        if b > u32::MAX as i64 {
                            return match a {
                                0 | 1 => Ok(Value::Int(a)),
                                -1 => Ok(Value::Int(if b % 2 == 0 { 1 } else { -1 })),
                                _ => Err(overflow()),
                            };
                        }
                        a.checked_pow(b as u32).map(Value::Int).ok_or_else(overflow)
                    } else {
                        if a == 0 {
                            return Err(JinjaError::runtime("0 cannot be raised to a negative power"));
                        }
                        Ok(Value::Float((a as f64).powf(b as f64)))
                    }
                }
                BinOp::Concat => Err(bad()),
            };
        }
        let (a, b) = match (as_f64(l), as_f64(r)) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(bad()),
        };
        match op {
            BinOp::Add => Ok(Value::Float(a + b)),
            BinOp::Sub => Ok(Value::Float(a - b)),
            BinOp::Mul => Ok(Value::Float(a * b)),
            BinOp::Div => {
                if b == 0.0 {
                    return Err(JinjaError::runtime("division by zero"));
                }
                Ok(Value::Float(a / b))
            }
            BinOp::FloorDiv => {
                if b == 0.0 {
                    return Err(JinjaError::runtime("float floor division by zero"));
                }
                Ok(Value::Float((a / b).floor()))
            }
            BinOp::Mod => {
                if b == 0.0 {
                    return Err(JinjaError::runtime("float modulo by zero"));
                }
                let rem = a % b;
                if rem != 0.0 && ((rem < 0.0) != (b < 0.0)) {
                    Ok(Value::Float(rem + b))
                } else {
                    Ok(Value::Float(rem))
                }
            }
            BinOp::Pow => Ok(Value::Float(a.powf(b))),
            BinOp::Concat => Err(bad()),
        }
    }
}

/// Stable merge sort with a fallible comparator (the standard `sort_by` may panic on an inconsistent order, and an order of mixed values
/// can fail halfway).
pub(super) fn merge_sort(v: Vec<Value>, cmp: &mut dyn FnMut(&Value, &Value) -> JResult<Ordering>) -> JResult<Vec<Value>> {
    if v.len() <= 1 {
        return Ok(v);
    }
    let mut left = v;
    let right = left.split_off(left.len() / 2);
    let left = merge_sort(left, cmp)?;
    let right = merge_sort(right, cmp)?;
    let mut out = Vec::with_capacity(left.len() + right.len());
    let mut li = left.into_iter().peekable();
    let mut ri = right.into_iter().peekable();
    loop {
        match (li.peek(), ri.peek()) {
            (Some(a), Some(b)) => {
                if cmp(b, a)? == Ordering::Less {
                    out.push(ri.next().unwrap_or(Value::Undefined));
                } else {
                    out.push(li.next().unwrap_or(Value::Undefined));
                }
            }
            (Some(_), None) => out.push(li.next().unwrap_or(Value::Undefined)),
            (None, Some(_)) => out.push(ri.next().unwrap_or(Value::Undefined)),
            (None, None) => break,
        }
    }
    Ok(out)
}

#[allow(dead_code)]
pub(super) fn new_list(v: Vec<Value>) -> Rc<RefCell<Vec<Value>>> {
    Rc::new(RefCell::new(v))
}
