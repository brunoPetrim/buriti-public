//! Parser of the restricted language: tokens to a syntax tree. The grammar is the only door into the evaluator: a program that does not parse is refused.
//!
//! ```text
//! program   = stmt*
//! stmt      = "let" IDENT "=" expr ";" | "fn" IDENT "(" [IDENT {"," IDENT}] ")" block   (top level only)
//!           | "if" expr block {"else" "if" expr block} ["else" block] | "while" expr block | "for" IDENT "in" expr block
//!           | "return" [expr] ";" | "break" ";" | "continue" ";"
//!           (`=` can also be `+=` or `-=`: `x += e` is read as `x = x + e`)
//!           | IDENT "=" expr ";" | IDENT "[" expr "]" "=" expr ";" | IDENT "." IDENT "=" expr ";" | expr ";"
//! block     = "{" stmt* "}"            (the `;` before a `}` or at the very end may be left out)
//! expr      = or ; or = and {"or" and} ; and = not {"and" not} ; not = "not" not | cmp
//! cmp       = add [("==" | "!=" | "<" | "<=" | ">" | ">=" | "in" | "not" "in") add]      (one comparison, no chains;
//!             `a in b` is read as `contains(b, a)`)
//! add       = mul {("+" | "-") mul} ; mul = unary {("*" | "/" | "//" | "%") unary} ; unary = "-" unary | postfix
//! postfix   = primary {"[" expr "]" | "." IDENT | "." IDENT "(" [expr {"," expr}] ")"}     (`x.f(y)` is read as `f(x, y)`)
//! primary   = INT | FLOAT | STRING | "true" | "false" | "null" | IDENT | IDENT "(" [expr {"," expr}] ")"
//!           | "(" expr ")" | "[" [expr {"," expr}] "]" | "{" [(IDENT | STRING) ":" expr {"," (IDENT | STRING) ":" expr}] "}"
//! ```
//!
//! The three forms "read as" add no power: small models write them out of habit (seen on real files, D524), and each has one meaning only. A list
//! method that changes the list in place in other languages (`x.sort();`) would do nothing here without a word, so as a statement it is refused.

use super::{
    err_syntax,
    lex::{describe, Tok, Token},
    MAX_NODES, MAX_PARSE_DEPTH,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    IDiv,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<Expr>),
    Map(Vec<(String, Expr)>),
    Var(String),
    Un(UnOp, Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Field(Box<Expr>, String),
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub line: u32,
    pub kind: StmtKind,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Let(String, Expr),
    Assign(String, Expr),
    /// `name[index] = value` (also `name.field = value`, with a text index)
    IndexAssign(String, Expr, Expr),
    If(Vec<(Expr, Vec<Stmt>)>, Option<Vec<Stmt>>),
    While(Expr, Vec<Stmt>),
    For(String, Expr, Vec<Stmt>),
    Fn(String, Vec<String>, Vec<Stmt>),
    Return(Option<Expr>),
    Break,
    Continue,
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub stmts: Vec<Stmt>,
}

struct P {
    t: Vec<Token>,
    i: usize,
    depth: usize,
    nodes: usize,
    /// The token after the last `x.f(...)`: tells a statement that is only such a call.
    method_end: usize,
}

pub fn parse(tokens: Vec<Token>) -> Result<Program, String> {
    let mut p = P { t: tokens, i: 0, depth: 0, nodes: 0, method_end: usize::MAX };
    let mut stmts = Vec::new();
    while *p.peek() != Tok::Eof {
        stmts.push(p.stmt(true)?);
    }
    Ok(Program { stmts })
}

impl P {
    fn peek(&self) -> &Tok {
        &self.t[self.i.min(self.t.len() - 1)].tok
    }
    fn line(&self) -> u32 {
        self.t[self.i.min(self.t.len() - 1)].line
    }
    fn adv(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.i < self.t.len() - 1 {
            self.i += 1;
        }
        t
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.adv();
            true
        } else {
            false
        }
    }
    fn err<T>(&self, why: &str) -> Result<T, String> {
        Err(err_syntax(self.line(), why))
    }
    fn expect(&mut self, t: &Tok) -> Result<(), String> {
        if self.eat(t) {
            Ok(())
        } else {
            let msg = format!("expected {} but found {}", describe(t), describe(self.peek()));
            self.err(&msg)
        }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.adv();
                Ok(s)
            }
            other => {
                let msg = format!("expected a name but found {}", describe(&other));
                self.err(&msg)
            }
        }
    }
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            return self.err("the program is nested too deeply");
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn node(&mut self) -> Result<(), String> {
        self.nodes += 1;
        if self.nodes > MAX_NODES && !super::plant(9) {
            return self.err(&format!("the program is too large (more than {MAX_NODES} parts)"));
        }
        Ok(())
    }
    fn end_simple(&mut self) -> Result<(), String> {
        if self.eat(&Tok::Semi) || matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            Ok(())
        } else {
            let msg = format!("expected `;` but found {}", describe(self.peek()));
            self.err(&msg)
        }
    }

    fn block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut v = Vec::new();
        loop {
            match self.peek().clone() {
                Tok::RBrace => {
                    self.adv();
                    return Ok(v);
                }
                Tok::Eof => return self.err("a block is not closed (missing `}`)"),
                _ => v.push(self.stmt(false)?),
            }
        }
    }

    fn stmt(&mut self, top: bool) -> Result<Stmt, String> {
        self.enter()?;
        self.node()?;
        let line = self.line();
        let kind = match self.peek().clone() {
            Tok::Let => {
                self.adv();
                let name = self.ident()?;
                self.expect(&Tok::Assign)?;
                let e = self.expr()?;
                self.end_simple()?;
                StmtKind::Let(name, e)
            }
            Tok::Fn => {
                if !top {
                    return self.err("a function can only be declared at the top level of the program");
                }
                self.adv();
                let name = self.ident()?;
                self.expect(&Tok::LParen)?;
                let mut params: Vec<String> = Vec::new();
                if !self.eat(&Tok::RParen) {
                    loop {
                        let p = self.ident()?;
                        if params.contains(&p) {
                            return self.err("two parameters have the same name");
                        }
                        params.push(p);
                        if self.eat(&Tok::RParen) {
                            break;
                        }
                        self.expect(&Tok::Comma)?;
                    }
                }
                if params.len() > 16 {
                    return self.err("a function can have at most 16 parameters");
                }
                let body = self.block()?;
                StmtKind::Fn(name, params, body)
            }
            Tok::If => {
                self.adv();
                let mut branches = Vec::new();
                let mut other = None;
                loop {
                    let c = self.expr()?;
                    let b = self.block()?;
                    branches.push((c, b));
                    if self.eat(&Tok::Else) {
                        if self.eat(&Tok::If) {
                            continue;
                        }
                        other = Some(self.block()?);
                    }
                    break;
                }
                StmtKind::If(branches, other)
            }
            Tok::While => {
                self.adv();
                let c = self.expr()?;
                let b = self.block()?;
                StmtKind::While(c, b)
            }
            Tok::For => {
                self.adv();
                let var = self.ident()?;
                self.expect(&Tok::In)?;
                let it = self.expr()?;
                let b = self.block()?;
                StmtKind::For(var, it, b)
            }
            Tok::Return => {
                self.adv();
                let e = if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) { None } else { Some(self.expr()?) };
                self.end_simple()?;
                StmtKind::Return(e)
            }
            Tok::Break => {
                self.adv();
                self.end_simple()?;
                StmtKind::Break
            }
            Tok::Continue => {
                self.adv();
                self.end_simple()?;
                StmtKind::Continue
            }
            _ => {
                let e = self.expr()?;
                let step = match self.peek() {
                    Tok::AddAssign => Some(BinOp::Add),
                    Tok::SubAssign if super::plant(21) => Some(BinOp::Add), // planted: `-=` adds
                    Tok::SubAssign => Some(BinOp::Sub),
                    _ => None,
                };
                if step.is_some() {
                    self.adv();
                }
                if step.is_some() || self.eat(&Tok::Assign) {
                    let mut v = self.expr()?;
                    if let Some(op) = step {
                        self.node()?;
                        v = Expr::Bin(op, Box::new(e.clone()), Box::new(v));
                    }
                    self.end_simple()?;
                    match e {
                        Expr::Var(n) => StmtKind::Assign(n, v),
                        Expr::Index(b, i) => match *b {
                            Expr::Var(n) => StmtKind::IndexAssign(n, *i, v),
                            _ => return Err(err_syntax(line, "only `name[index] = value` and `name.field = value` can be assigned to")),
                        },
                        Expr::Field(b, f) => match *b {
                            Expr::Var(n) => StmtKind::IndexAssign(n, Expr::Str(f), v),
                            _ => return Err(err_syntax(line, "only `name[index] = value` and `name.field = value` can be assigned to")),
                        },
                        _ => return Err(err_syntax(line, "the left side of `=` must be a variable, `name[index]` or `name.field`")),
                    }
                } else {
                    if let Expr::Call(n, _) = &e {
                        if self.method_end == self.i && matches!(n.as_str(), "sort" | "sort_desc" | "reverse") && !super::plant(23) {
                            return Err(err_syntax(line, &format!("`x.{n}()` does not change x, it gives a new list: write `x = {n}(x);`")));
                        }
                    }
                    self.end_simple()?;
                    StmtKind::Expr(e)
                }
            }
        };
        self.leave();
        Ok(Stmt { line, kind })
    }

    // ---------------------------------------------------------------------------------------- expressions

    fn expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let e = self.or()?;
        self.leave();
        Ok(e)
    }

    fn or(&mut self) -> Result<Expr, String> {
        let mut l = self.and()?;
        while self.eat(&Tok::Or) {
            let r = self.and()?;
            self.node()?;
            l = Expr::Or(Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn and(&mut self) -> Result<Expr, String> {
        let mut l = self.not()?;
        while self.eat(&Tok::And) {
            let r = self.not()?;
            self.node()?;
            l = Expr::And(Box::new(l), Box::new(r));
        }
        Ok(l)
    }

    fn not(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Not) {
            self.enter()?;
            let e = self.not()?;
            self.leave();
            self.node()?;
            Ok(Expr::Un(UnOp::Not, Box::new(e)))
        } else {
            self.cmp()
        }
    }

    fn cmp(&mut self) -> Result<Expr, String> {
        let l = self.add()?;
        let op = match self.peek() {
            Tok::EqEq => BinOp::Eq,
            Tok::NotEq => BinOp::Ne,
            Tok::Lt => BinOp::Lt,
            Tok::Le => BinOp::Le,
            Tok::Gt => BinOp::Gt,
            Tok::Ge => BinOp::Ge,
            Tok::In => {
                self.adv();
                let r = self.add()?;
                self.node()?;
                return Ok(Expr::Call("contains".to_string(), vec![r, l]));
            }
            Tok::Not if self.t.get(self.i + 1).is_some_and(|t| t.tok == Tok::In) => {
                self.adv();
                self.adv();
                let r = self.add()?;
                self.node()?;
                let has = Expr::Call("contains".to_string(), vec![r, l]);
                // planted 22: `not in` is read as `in`
                return Ok(if super::plant(22) { has } else { Expr::Un(UnOp::Not, Box::new(has)) });
            }
            _ => return Ok(l),
        };
        self.adv();
        let r = self.add()?;
        self.node()?;
        Ok(Expr::Bin(op, Box::new(l), Box::new(r)))
    }

    fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => return Ok(l),
            };
            self.adv();
            let r = self.mul()?;
            self.node()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
    }

    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::SlashSlash => BinOp::IDiv,
                Tok::Percent => BinOp::Mod,
                _ => return Ok(l),
            };
            self.adv();
            let r = self.unary()?;
            self.node()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
    }

    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            self.enter()?;
            let e = self.unary()?;
            self.leave();
            self.node()?;
            Ok(Expr::Un(UnOp::Neg, Box::new(e)))
        } else {
            self.postfix()
        }
    }

    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            match self.peek() {
                Tok::LBracket => {
                    self.adv();
                    let i = self.expr()?;
                    self.expect(&Tok::RBracket)?;
                    self.node()?;
                    e = Expr::Index(Box::new(e), Box::new(i));
                }
                Tok::Dot => {
                    self.adv();
                    let name = self.ident()?;
                    self.node()?;
                    if self.eat(&Tok::LParen) {
                        let mut args = vec![e];
                        args.extend(self.args()?);
                        e = Expr::Call(name, args);
                        self.method_end = self.i;
                    } else {
                        e = Expr::Field(Box::new(e), name);
                    }
                }
                Tok::LParen => return self.err("only a function name can be called"),
                _ => return Ok(e),
            }
        }
    }

    /// The arguments of a call, after its `(`, up to and with the `)`.
    fn args(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        if !self.eat(&Tok::RParen) {
            loop {
                args.push(self.expr()?);
                if self.eat(&Tok::RParen) {
                    break;
                }
                self.expect(&Tok::Comma)?;
            }
        }
        if args.len() > 16 {
            return self.err("a call can have at most 16 arguments");
        }
        Ok(args)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        self.node()?;
        let t = self.adv();
        match t {
            Tok::Int(n) => Ok(Expr::Int(n)),
            Tok::Float(f) => Ok(Expr::Float(f)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::True => Ok(Expr::Bool(true)),
            Tok::False => Ok(Expr::Bool(false)),
            Tok::Null => Ok(Expr::Null),
            Tok::Ident(name) => {
                if *self.peek() == Tok::LParen {
                    self.adv();
                    Ok(Expr::Call(name, self.args()?))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Tok::LParen => {
                let e = self.expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                let mut items = Vec::new();
                if !self.eat(&Tok::RBracket) {
                    loop {
                        items.push(self.expr()?);
                        if self.eat(&Tok::RBracket) {
                            break;
                        }
                        self.expect(&Tok::Comma)?;
                    }
                }
                Ok(Expr::List(items))
            }
            Tok::LBrace => {
                let mut entries: Vec<(String, Expr)> = Vec::new();
                if !self.eat(&Tok::RBrace) {
                    loop {
                        let key = match self.adv() {
                            Tok::Ident(s) | Tok::Str(s) => s,
                            other => {
                                let msg = format!("expected a name or a text before `:` but found {}", describe(&other));
                                return self.err(&msg);
                            }
                        };
                        self.expect(&Tok::Colon)?;
                        let v = self.expr()?;
                        if entries.iter().any(|(k, _)| *k == key) {
                            return self.err("a map has the same key twice");
                        }
                        entries.push((key, v));
                        if self.eat(&Tok::RBrace) {
                            break;
                        }
                        self.expect(&Tok::Comma)?;
                    }
                }
                Ok(Expr::Map(entries))
            }
            other => {
                // go back one token so the line of the message is the line of the offender
                let msg = format!("unexpected {}", describe(&other));
                self.err(&msg)
            }
        }
    }
}
