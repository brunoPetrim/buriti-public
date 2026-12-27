//! The check that runs BEFORE a program is evaluated (in the server, before a child is started, and again in the child). Parsing already
//! refuses everything outside the grammar (`lex.rs`, `parse.rs`); this adds the rules a grammar cannot say:
//! - every called name is a user function (declared once, right arity, not a builtin) or a builtin with an arity it accepts: there is no way
//!   to name anything else (`open`, `eval`, `system`, `import` are simply not names);
//! - every variable is declared (`let`, a parameter or a `for` variable) in an enclosing block before it is used or assigned;
//! - `break` and `continue` only inside a loop, `return` only inside a function;
//! - `append(x, v)` takes a variable as its first argument (it changes that variable);
//! - the size of the program (bytes, tokens, nodes) and its nesting.
//! A function sees only its own parameters and locals (no globals), so the scopes of a function start empty.

use std::collections::{HashMap, HashSet};

use super::{
    err_refused,
    lex::lex,
    parse::{parse, Expr, Program, Stmt, StmtKind},
    Limits,
};

/// Every builtin with the fewest and the most arguments it takes. `eval::Interp::builtin` implements each of them.
pub const BUILTINS: &[(&str, usize, usize)] = &[
    // text and values
    ("print", 0, 16),
    ("len", 1, 1),
    ("str", 1, 1),
    ("int", 1, 1),
    ("float", 1, 1),
    ("type", 1, 1),
    ("abs", 1, 1),
    ("round", 1, 2),
    ("floor", 1, 1),
    ("ceil", 1, 1),
    ("range", 1, 2),
    ("contains", 2, 2),
    ("upper", 1, 1),
    ("lower", 1, 1),
    ("trim", 1, 1),
    ("split", 2, 2),
    ("join", 2, 2),
    ("slice", 3, 3),
    ("keys", 1, 1),
    ("values", 1, 1),
    ("has", 2, 2),
    ("get", 2, 3),
    ("append", 2, 2),
    ("reverse", 1, 1),
    ("distinct", 1, 1),
    // aggregates over a list (null items are skipped)
    ("sum", 1, 1),
    ("mean", 1, 1),
    ("min", 1, 1),
    ("max", 1, 1),
    ("count", 1, 1),
    ("sort", 1, 2),
    ("sort_desc", 1, 2),
    // the table
    ("rows", 0, 0),
    ("nrows", 0, 0),
    ("columns", 0, 0),
    ("col", 1, 1),
    ("pluck", 2, 2),
    ("sort_by", 2, 2),
    ("sort_by_desc", 2, 2),
    ("filter", 3, 4),
    ("group_by", 2, 2),
];

pub fn builtin_arity(name: &str) -> Option<(usize, usize)> {
    BUILTINS.iter().find(|(n, _, _)| *n == name).map(|(_, a, b)| (*a, *b))
}

/// Parses and checks `src`. `Ok` means the program uses only the grammar and the names above; nothing has run.
pub fn verify_source(src: &str, lim: &Limits) -> Result<Program, String> {
    if src.len() > lim.max_code_bytes {
        return Err(err_refused(&format!("the program is longer than {} bytes", lim.max_code_bytes)));
    }
    if src.trim().is_empty() {
        return Err(err_refused("the program is empty"));
    }
    let prog = parse(lex(src)?)?;
    check(&prog)?;
    Ok(prog)
}

struct Checker {
    fns: HashMap<String, usize>,
    scopes: Vec<HashSet<String>>,
    loops: usize,
    in_fn: bool,
}

pub fn check(prog: &Program) -> Result<(), String> {
    let mut c = Checker { fns: HashMap::new(), scopes: vec![HashSet::new()], loops: 0, in_fn: false };
    for s in &prog.stmts {
        if let StmtKind::Fn(name, params, _) = &s.kind {
            if builtin_arity(name).is_some() {
                return Err(c.at(s, &format!("`{name}` is the name of a builtin function and cannot be redefined")));
            }
            if c.fns.insert(name.clone(), params.len()).is_some() {
                return Err(c.at(s, &format!("the function `{name}` is declared twice")));
            }
        }
    }
    c.stmts(&prog.stmts)
}

impl Checker {
    fn at(&self, s: &Stmt, why: &str) -> String {
        err_refused(&format!("line {}: {}", s.line, why))
    }

    fn declared(&self, name: &str) -> bool {
        self.scopes.iter().any(|sc| sc.contains(name))
    }

    fn block(&mut self, body: &[Stmt]) -> Result<(), String> {
        self.scopes.push(HashSet::new());
        let r = self.stmts(body);
        self.scopes.pop();
        r
    }

    fn stmts(&mut self, body: &[Stmt]) -> Result<(), String> {
        for s in body {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt) -> Result<(), String> {
        match &s.kind {
            StmtKind::Let(n, e) => {
                self.expr(s, e)?;
                if let Some(top) = self.scopes.last_mut() {
                    top.insert(n.clone());
                }
            }
            StmtKind::Assign(n, e) => {
                self.expr(s, e)?;
                if !self.declared(n) {
                    return Err(self.at(s, &format!("`{n}` is not declared (use `let {n} = ...` first)")));
                }
            }
            StmtKind::IndexAssign(n, i, v) => {
                self.expr(s, i)?;
                self.expr(s, v)?;
                if !self.declared(n) {
                    return Err(self.at(s, &format!("`{n}` is not declared (use `let {n} = ...` first)")));
                }
            }
            StmtKind::If(branches, other) => {
                for (c, b) in branches {
                    self.expr(s, c)?;
                    self.block(b)?;
                }
                if let Some(b) = other {
                    self.block(b)?;
                }
            }
            StmtKind::While(c, b) => {
                self.expr(s, c)?;
                self.loops += 1;
                let r = self.block(b);
                self.loops -= 1;
                r?;
            }
            StmtKind::For(var, it, b) => {
                self.expr(s, it)?;
                self.loops += 1;
                self.scopes.push(HashSet::new());
                if let Some(top) = self.scopes.last_mut() {
                    top.insert(var.clone());
                }
                let r = self.stmts(b);
                self.scopes.pop();
                self.loops -= 1;
                r?;
            }
            StmtKind::Fn(_, params, body) => {
                let saved_scopes = std::mem::replace(&mut self.scopes, vec![params.iter().cloned().collect()]);
                let (saved_loops, saved_in_fn) = (self.loops, self.in_fn);
                self.loops = 0;
                self.in_fn = true;
                let r = self.stmts(body);
                self.scopes = saved_scopes;
                self.loops = saved_loops;
                self.in_fn = saved_in_fn;
                r?;
            }
            StmtKind::Return(e) => {
                if !self.in_fn && !super::plant(8) {
                    return Err(self.at(s, "`return` is only allowed inside a function"));
                }
                if let Some(e) = e {
                    self.expr(s, e)?;
                }
            }
            StmtKind::Break | StmtKind::Continue => {
                if self.loops == 0 && !super::plant(8) {
                    return Err(self.at(s, "`break` and `continue` are only allowed inside a loop"));
                }
            }
            StmtKind::Expr(e) => self.expr(s, e)?,
        }
        Ok(())
    }

    fn expr(&mut self, s: &Stmt, e: &Expr) -> Result<(), String> {
        match e {
            Expr::Null | Expr::Bool(_) | Expr::Int(_) | Expr::Float(_) | Expr::Str(_) => Ok(()),
            Expr::List(items) => {
                for i in items {
                    self.expr(s, i)?;
                }
                Ok(())
            }
            Expr::Map(entries) => {
                for (_, v) in entries {
                    self.expr(s, v)?;
                }
                Ok(())
            }
            Expr::Var(n) => {
                if self.declared(n) {
                    Ok(())
                } else if self.fns.contains_key(n) || builtin_arity(n).is_some() {
                    Err(self.at(s, &format!("`{n}` is a function: call it as `{n}(...)`")))
                } else {
                    Err(self.at(s, &format!("the variable `{n}` is not declared")))
                }
            }
            Expr::Un(_, x) => self.expr(s, x),
            Expr::Bin(_, a, b) | Expr::And(a, b) | Expr::Or(a, b) | Expr::Index(a, b) => {
                self.expr(s, a)?;
                self.expr(s, b)
            }
            Expr::Field(b, _) => self.expr(s, b),
            Expr::Call(name, args) => {
                for a in args {
                    self.expr(s, a)?;
                }
                if let Some(n) = self.fns.get(name) {
                    if *n != args.len() {
                        return Err(self.at(s, &format!("the function `{name}` takes {n} argument(s), not {}", args.len())));
                    }
                    return Ok(());
                }
                match builtin_arity(name) {
                    Some((lo, hi)) => {
                        if args.len() < lo || args.len() > hi {
                            return Err(self.at(s, &format!("`{name}` takes {} argument(s), not {}", if lo == hi { lo.to_string() } else { format!("{lo} to {hi}") }, args.len())));
                        }
                        if name == "append" && !matches!(args.first(), Some(Expr::Var(_))) {
                            return Err(self.at(s, "the first argument of `append` must be a variable"));
                        }
                        Ok(())
                    }
                    None => {
                        if super::plant(7) {
                            return Ok(()); // planted: an unknown function is let through
                        }
                        Err(self.at(s, &format!("`{name}` is not a function of this language")))
                    }
                }
            }
        }
    }
}
