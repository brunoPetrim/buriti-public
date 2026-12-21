//! The parser: chunks -> statements, tokens -> expressions. Precedence follows Jinja (lowest first): `if/else`, `or`, `and`, `not`,
//! comparisons (`in`, `not in`), `+ -`, `~`, `* / // %`, `**`, unary `- +`, then the postfix chain (`.x`, `[i]`, `(args)`, `| filter`,
//! `is test`). Tags that read files or other templates (`include`, `import`, `extends`, `from`, `block`) are refused with a clear error.

use std::rc::Rc;

use super::ast::*;
use super::error::{JResult, JinjaError};
use super::jstr::JStr;
use super::lexer::{lex_expr, split_template, Chunk, ChunkKind, Tok, Token};
use super::value::Value;

const MAX_NEST: u32 = 100;

fn mk(kind: ExprKind, depth: u32, line: u32, col: u32) -> JResult<Expr> {
    if depth > MAX_EXPR_DEPTH {
        return Err(JinjaError::syntax("the expression is nested too deeply", line, col));
    }
    Ok(Expr { kind, line, col, depth })
}

fn first_word(body: &str) -> String {
    body.trim_start().chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect()
}

struct ExprParser {
    toks: Vec<Token>,
    pos: usize,
    nest: u32,
}

impl ExprParser {
    fn new(body: &str, line: u32, col: u32) -> JResult<ExprParser> {
        Ok(ExprParser { toks: lex_expr(body, line, col)?, pos: 0, nest: 0 })
    }

    fn cur(&self) -> &Token {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn here(&self) -> (u32, u32) {
        let t = self.cur();
        (t.line, t.col)
    }

    fn advance(&mut self) -> Token {
        let t = self.cur().clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn at_op(&self, op: &str) -> bool {
        matches!(&self.cur().tok, Tok::Op(o) if *o == op)
    }

    fn at_name(&self, name: &str) -> bool {
        matches!(&self.cur().tok, Tok::Name(n) if n == name)
    }

    fn peek_is_name(&self, name: &str) -> bool {
        match self.toks.get(self.pos + 1) {
            Some(t) => matches!(&t.tok, Tok::Name(n) if n == name),
            None => false,
        }
    }

    fn peek_is_op(&self, op: &str) -> bool {
        match self.toks.get(self.pos + 1) {
            Some(t) => matches!(&t.tok, Tok::Op(o) if *o == op),
            None => false,
        }
    }

    fn at_eof(&self) -> bool {
        matches!(self.cur().tok, Tok::Eof)
    }

    fn describe(&self) -> String {
        match &self.cur().tok {
            Tok::Name(n) => format!("'{n}'"),
            Tok::Int(i) => format!("'{i}'"),
            Tok::Float(f) => format!("'{f}'"),
            Tok::Str(_) => "a string".to_string(),
            Tok::Op(o) => format!("'{o}'"),
            Tok::Eof => "the end of the tag".to_string(),
        }
    }

    fn err_here(&self, msg: &str) -> JinjaError {
        let (l, c) = self.here();
        JinjaError::syntax(msg, l, c)
    }

    fn unexpected(&self) -> JinjaError {
        self.err_here(&format!("unexpected {}", self.describe()))
    }

    fn expect_op(&mut self, op: &str) -> JResult<()> {
        if self.at_op(op) {
            self.advance();
            Ok(())
        } else {
            Err(self.err_here(&format!("expected '{op}' but found {}", self.describe())))
        }
    }

    fn expect_eof(&self) -> JResult<()> {
        if self.at_eof() {
            Ok(())
        } else {
            Err(self.unexpected())
        }
    }

    fn expect_name(&mut self) -> JResult<String> {
        match self.cur().tok.clone() {
            Tok::Name(n) => {
                self.advance();
                Ok(n)
            }
            _ => Err(self.err_here(&format!("expected a name but found {}", self.describe()))),
        }
    }

    fn enter(&mut self) -> JResult<()> {
        self.nest += 1;
        if self.nest > MAX_NEST {
            return Err(self.err_here("the expression is nested too deeply"));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.nest = self.nest.saturating_sub(1);
    }

    // -------------------------------------------------------------------------------- expressions

    /// `a if c else b` (the lowest precedence).
    fn parse_expr(&mut self) -> JResult<Expr> {
        self.enter()?;
        let r = self.parse_expr_inner();
        self.leave();
        r
    }

    fn parse_expr_inner(&mut self) -> JResult<Expr> {
        let then = self.parse_or()?;
        if self.at_name("if") {
            let (line, col) = self.here();
            self.advance();
            let test = self.parse_or()?;
            let other = if self.at_name("else") {
                self.advance();
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            let d = 1 + then.depth.max(test.depth).max(other.as_ref().map(|o| o.depth).unwrap_or(0));
            return mk(ExprKind::Cond { test: Box::new(test), then: Box::new(then), other }, d, line, col);
        }
        Ok(then)
    }

    fn parse_or(&mut self) -> JResult<Expr> {
        let mut left = self.parse_and()?;
        while self.at_name("or") {
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_and()?;
            let d = 1 + left.depth.max(right.depth);
            left = mk(ExprKind::Or(Box::new(left), Box::new(right)), d, line, col)?;
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> JResult<Expr> {
        let mut left = self.parse_not()?;
        while self.at_name("and") {
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_not()?;
            let d = 1 + left.depth.max(right.depth);
            left = mk(ExprKind::And(Box::new(left), Box::new(right)), d, line, col)?;
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> JResult<Expr> {
        if self.at_name("not") {
            let (line, col) = self.here();
            self.advance();
            self.enter()?;
            let r = self.parse_not();
            self.leave();
            let operand = r?;
            let d = 1 + operand.depth;
            return mk(ExprKind::Not(Box::new(operand)), d, line, col);
        }
        self.parse_compare()
    }

    fn cmp_op(&self) -> Option<(CmpOp, usize)> {
        match &self.cur().tok {
            Tok::Op("==") => Some((CmpOp::Eq, 1)),
            Tok::Op("!=") => Some((CmpOp::Ne, 1)),
            Tok::Op("<") => Some((CmpOp::Lt, 1)),
            Tok::Op(">") => Some((CmpOp::Gt, 1)),
            Tok::Op("<=") => Some((CmpOp::Le, 1)),
            Tok::Op(">=") => Some((CmpOp::Ge, 1)),
            Tok::Name(n) if n == "in" => Some((CmpOp::In, 1)),
            Tok::Name(n) if n == "not" && self.peek_is_name("in") => Some((CmpOp::NotIn, 2)),
            _ => None,
        }
    }

    fn parse_compare(&mut self) -> JResult<Expr> {
        let left = self.parse_add()?;
        let (line, col) = self.here();
        let mut rest: Vec<(CmpOp, Expr)> = Vec::new();
        while let Some((op, n)) = self.cmp_op() {
            for _ in 0..n {
                self.advance();
            }
            let right = self.parse_add()?;
            rest.push((op, right));
            if rest.len() > 32 {
                return Err(self.err_here("too many chained comparisons"));
            }
        }
        if rest.is_empty() {
            return Ok(left);
        }
        let d = 1 + rest.iter().map(|(_, e)| e.depth).max().unwrap_or(0).max(left.depth);
        mk(ExprKind::Compare(Box::new(left), rest), d, line, col)
    }

    fn bin(&self, op: BinOp, left: Expr, right: Expr, line: u32, col: u32) -> JResult<Expr> {
        let d = 1 + left.depth.max(right.depth);
        mk(ExprKind::Bin(op, Box::new(left), Box::new(right)), d, line, col)
    }

    fn parse_add(&mut self) -> JResult<Expr> {
        let mut left = self.parse_concat()?;
        loop {
            let op = if self.at_op("+") {
                BinOp::Add
            } else if self.at_op("-") {
                BinOp::Sub
            } else {
                break;
            };
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_concat()?;
            left = self.bin(op, left, right, line, col)?;
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> JResult<Expr> {
        let mut left = self.parse_mul()?;
        while self.at_op("~") {
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_mul()?;
            left = self.bin(BinOp::Concat, left, right, line, col)?;
        }
        Ok(left)
    }

    fn parse_mul(&mut self) -> JResult<Expr> {
        let mut left = self.parse_pow()?;
        loop {
            let op = if self.at_op("*") {
                BinOp::Mul
            } else if self.at_op("/") {
                BinOp::Div
            } else if self.at_op("//") {
                BinOp::FloorDiv
            } else if self.at_op("%") {
                BinOp::Mod
            } else {
                break;
            };
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_pow()?;
            left = self.bin(op, left, right, line, col)?;
        }
        Ok(left)
    }

    fn parse_pow(&mut self) -> JResult<Expr> {
        let mut left = self.parse_unary()?;
        while self.at_op("**") {
            let (line, col) = self.here();
            self.advance();
            let right = self.parse_unary()?;
            left = self.bin(BinOp::Pow, left, right, line, col)?;
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> JResult<Expr> {
        if self.at_op("-") || self.at_op("+") {
            let neg = self.at_op("-");
            let (line, col) = self.here();
            self.advance();
            self.enter()?;
            let r = self.parse_unary();
            self.leave();
            let operand = r?;
            let d = 1 + operand.depth;
            return mk(if neg { ExprKind::Neg(Box::new(operand)) } else { ExprKind::Pos(Box::new(operand)) }, d, line, col);
        }
        self.parse_postfix(true)
    }

    fn starts_test_arg(&self) -> bool {
        match &self.cur().tok {
            Tok::Int(_) | Tok::Float(_) | Tok::Str(_) => true,
            Tok::Name(n) => !matches!(n.as_str(), "and" | "or" | "if" | "else" | "is" | "in" | "not" | "elif"),
            Tok::Op(o) => matches!(*o, "[" | "{"),
            Tok::Eof => false,
        }
    }

    /// The postfix chain. `allow_filters` is false for the bare argument of a test (`x is divisibleby 3 | foo` is not a filter of `3`).
    fn parse_postfix(&mut self, allow_filters: bool) -> JResult<Expr> {
        let mut e = self.parse_primary()?;
        loop {
            let (line, col) = self.here();
            if self.at_op(".") {
                self.advance();
                let t = self.advance();
                match t.tok {
                    Tok::Name(n) => {
                        let d = 1 + e.depth;
                        e = mk(ExprKind::GetAttr(Box::new(e), n), d, line, col)?;
                    }
                    Tok::Int(i) => {
                        let idx = mk(ExprKind::Const(Value::Int(i)), 1, line, col)?;
                        let d = 1 + e.depth;
                        e = mk(ExprKind::GetItem(Box::new(e), Box::new(idx)), d, line, col)?;
                    }
                    _ => return Err(JinjaError::syntax("expected an attribute name after '.'", t.line, t.col)),
                }
            } else if self.at_op("[") {
                self.advance();
                e = self.parse_subscript(e, line, col)?;
            } else if self.at_op("(") {
                let (args, kwargs) = self.parse_call_args()?;
                let d = 1 + e.depth.max(args.iter().map(|a| a.depth).max().unwrap_or(0)).max(kwargs.iter().map(|(_, a)| a.depth).max().unwrap_or(0));
                e = mk(ExprKind::Call { func: Box::new(e), args, kwargs }, d, line, col)?;
            } else if allow_filters && self.at_op("|") {
                self.advance();
                let name = self.expect_name()?;
                let (args, kwargs) = if self.at_op("(") { self.parse_call_args()? } else { (Vec::new(), Vec::new()) };
                let d = 1 + e.depth.max(args.iter().map(|a| a.depth).max().unwrap_or(0)).max(kwargs.iter().map(|(_, a)| a.depth).max().unwrap_or(0));
                e = mk(ExprKind::Filter { obj: Box::new(e), name, args, kwargs }, d, line, col)?;
            } else if allow_filters && self.at_name("is") {
                self.advance();
                let negated = if self.at_name("not") {
                    self.advance();
                    true
                } else {
                    false
                };
                let name = self.expect_name()?;
                let mut args: Vec<Expr> = Vec::new();
                if self.at_op("(") {
                    let (a, kw) = self.parse_call_args()?;
                    if !kw.is_empty() {
                        return Err(JinjaError::syntax("a test takes no keyword arguments", line, col));
                    }
                    args = a;
                } else if self.starts_test_arg() {
                    args.push(self.parse_postfix(false)?);
                }
                let d = 1 + e.depth.max(args.iter().map(|a| a.depth).max().unwrap_or(0));
                e = mk(ExprKind::Test { obj: Box::new(e), name, args, negated }, d, line, col)?;
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn parse_subscript(&mut self, obj: Expr, line: u32, col: u32) -> JResult<Expr> {
        let mut start: Option<Box<Expr>> = None;
        if !self.at_op(":") {
            let first = self.parse_expr()?;
            if self.at_op("]") {
                self.advance();
                let d = 1 + obj.depth.max(first.depth);
                return mk(ExprKind::GetItem(Box::new(obj), Box::new(first)), d, line, col);
            }
            start = Some(Box::new(first));
        }
        self.expect_op(":")?;
        let mut stop: Option<Box<Expr>> = None;
        let mut step: Option<Box<Expr>> = None;
        if !self.at_op(":") && !self.at_op("]") {
            stop = Some(Box::new(self.parse_expr()?));
        }
        if self.at_op(":") {
            self.advance();
            if !self.at_op("]") {
                step = Some(Box::new(self.parse_expr()?));
            }
        }
        self.expect_op("]")?;
        let d = 1 + obj.depth.max(start.as_ref().map(|e| e.depth).unwrap_or(0)).max(stop.as_ref().map(|e| e.depth).unwrap_or(0)).max(step.as_ref().map(|e| e.depth).unwrap_or(0));
        mk(ExprKind::Slice { obj: Box::new(obj), start, stop, step }, d, line, col)
    }

    #[allow(clippy::type_complexity)]
    fn parse_call_args(&mut self) -> JResult<(Vec<Expr>, Vec<(String, Expr)>)> {
        self.expect_op("(")?;
        let mut args: Vec<Expr> = Vec::new();
        let mut kwargs: Vec<(String, Expr)> = Vec::new();
        loop {
            if self.at_op(")") {
                self.advance();
                break;
            }
            let is_kw = matches!(&self.cur().tok, Tok::Name(_)) && self.peek_is_op("=");
            if is_kw {
                let name = self.expect_name()?;
                self.advance(); // '='
                let v = self.parse_expr()?;
                kwargs.push((name, v));
            } else {
                if !kwargs.is_empty() {
                    return Err(self.err_here("a positional argument follows a keyword argument"));
                }
                args.push(self.parse_expr()?);
            }
            if args.len() + kwargs.len() > 64 {
                return Err(self.err_here("too many arguments in a call"));
            }
            if self.at_op(",") {
                self.advance();
                continue;
            }
            self.expect_op(")")?;
            break;
        }
        Ok((args, kwargs))
    }

    fn parse_primary(&mut self) -> JResult<Expr> {
        let t = self.cur().clone();
        let (line, col) = (t.line, t.col);
        match t.tok {
            Tok::Name(n) => {
                if matches!(n.as_str(), "and" | "or" | "not" | "in" | "is" | "if" | "else" | "elif") {
                    return Err(self.unexpected());
                }
                self.advance();
                let kind = match n.as_str() {
                    "true" | "True" => ExprKind::Const(Value::Bool(true)),
                    "false" | "False" => ExprKind::Const(Value::Bool(false)),
                    "none" | "None" => ExprKind::Const(Value::None),
                    _ => ExprKind::Name(n),
                };
                mk(kind, 1, line, col)
            }
            Tok::Int(i) => {
                self.advance();
                mk(ExprKind::Const(Value::Int(i)), 1, line, col)
            }
            Tok::Float(f) => {
                self.advance();
                mk(ExprKind::Const(Value::Float(f)), 1, line, col)
            }
            Tok::Str(s) => {
                self.advance();
                let mut text = s;
                // adjacent string literals are one string ("a" "b")
                while let Tok::Str(next) = self.cur().tok.clone() {
                    text.push_str(&next);
                    self.advance();
                }
                mk(ExprKind::Const(Value::Str(JStr::lit(text))), 1, line, col)
            }
            Tok::Op("(") => {
                self.advance();
                self.enter()?;
                let r = self.parse_paren(line, col);
                self.leave();
                r
            }
            Tok::Op("[") => {
                self.advance();
                self.enter()?;
                let r = self.parse_list(line, col);
                self.leave();
                r
            }
            Tok::Op("{") => {
                self.advance();
                self.enter()?;
                let r = self.parse_dict(line, col);
                self.leave();
                r
            }
            _ => Err(self.unexpected()),
        }
    }

    fn parse_paren(&mut self, line: u32, col: u32) -> JResult<Expr> {
        if self.at_op(")") {
            self.advance();
            return mk(ExprKind::Tuple(Vec::new()), 1, line, col);
        }
        let first = self.parse_expr()?;
        if self.at_op(",") {
            let mut items = vec![first];
            while self.at_op(",") {
                self.advance();
                if self.at_op(")") {
                    break;
                }
                items.push(self.parse_expr()?);
                if items.len() > 10_000 {
                    return Err(self.err_here("too many items in a tuple"));
                }
            }
            self.expect_op(")")?;
            let d = 1 + items.iter().map(|e| e.depth).max().unwrap_or(0);
            return mk(ExprKind::Tuple(items), d, line, col);
        }
        self.expect_op(")")?;
        Ok(first)
    }

    fn parse_list(&mut self, line: u32, col: u32) -> JResult<Expr> {
        let mut items: Vec<Expr> = Vec::new();
        loop {
            if self.at_op("]") {
                self.advance();
                break;
            }
            items.push(self.parse_expr()?);
            if items.len() > 100_000 {
                return Err(self.err_here("too many items in a list"));
            }
            if self.at_op(",") {
                self.advance();
                continue;
            }
            self.expect_op("]")?;
            break;
        }
        let d = 1 + items.iter().map(|e| e.depth).max().unwrap_or(0);
        mk(ExprKind::List(items), d, line, col)
    }

    fn parse_dict(&mut self, line: u32, col: u32) -> JResult<Expr> {
        let mut items: Vec<(Expr, Expr)> = Vec::new();
        loop {
            if self.at_op("}") {
                self.advance();
                break;
            }
            let k = self.parse_expr()?;
            self.expect_op(":")?;
            let v = self.parse_expr()?;
            items.push((k, v));
            if items.len() > 100_000 {
                return Err(self.err_here("too many items in a dict"));
            }
            if self.at_op(",") {
                self.advance();
                continue;
            }
            self.expect_op("}")?;
            break;
        }
        let d = 1 + items.iter().map(|(k, v)| k.depth.max(v.depth)).max().unwrap_or(0);
        mk(ExprKind::Dict(items), d, line, col)
    }

    // -------------------------------------------------------------------------------- targets, params, filters

    fn parse_target_atom(&mut self) -> JResult<Target> {
        if self.at_op("(") {
            self.advance();
            let t = self.parse_target_list(true)?;
            self.expect_op(")")?;
            return Ok(t);
        }
        let name = self.expect_name()?;
        if self.at_op(".") {
            let (line, col) = self.here();
            self.advance();
            let attr = self.expect_name()?;
            let obj = mk(ExprKind::Name(name), 1, line, col)?;
            return Ok(Target::Attr(obj, attr));
        }
        Ok(Target::Name(name))
    }

    /// `a`, `a, b`, `(a, b), c`. A single name stays a plain name; commas make a tuple.
    fn parse_target_list(&mut self, in_parens: bool) -> JResult<Target> {
        let first = self.parse_target_atom()?;
        if !self.at_op(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.at_op(",") {
            self.advance();
            if in_parens && self.at_op(")") {
                break;
            }
            if self.at_name("in") || self.at_op("=") || self.at_eof() {
                break;
            }
            items.push(self.parse_target_atom()?);
            if items.len() > 64 {
                return Err(self.err_here("too many assignment targets"));
            }
        }
        Ok(Target::Tuple(items))
    }

    fn parse_params(&mut self) -> JResult<Vec<Param>> {
        let mut params: Vec<Param> = Vec::new();
        if !self.at_op("(") {
            return Ok(params);
        }
        self.advance();
        loop {
            if self.at_op(")") {
                self.advance();
                break;
            }
            let name = self.expect_name()?;
            let default = if self.at_op("=") {
                self.advance();
                Some(self.parse_expr()?)
            } else {
                None
            };
            params.push(Param { name, default });
            if params.len() > 64 {
                return Err(self.err_here("too many parameters"));
            }
            if self.at_op(",") {
                self.advance();
                continue;
            }
            self.expect_op(")")?;
            break;
        }
        Ok(params)
    }

    fn parse_filter_chain(&mut self) -> JResult<Vec<FilterCall>> {
        let mut out: Vec<FilterCall> = Vec::new();
        loop {
            let (line, col) = self.here();
            let name = self.expect_name()?;
            let (args, kwargs) = if self.at_op("(") { self.parse_call_args()? } else { (Vec::new(), Vec::new()) };
            out.push(FilterCall { name, args, kwargs, line, col });
            if self.at_op("|") {
                self.advance();
                continue;
            }
            break;
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------------------------------------ statements

struct TemplateParser {
    chunks: Vec<Chunk>,
    idx: usize,
    nest: u32,
}

/// Parses a template into statements.
pub fn parse_template(src: &str) -> JResult<Vec<Stmt>> {
    let chunks = split_template(src)?;
    let mut p = TemplateParser { chunks, idx: 0, nest: 0 };
    let (stmts, term) = p.parse_body(&[])?;
    if let Some(i) = term {
        // cannot happen with an empty terminator list, kept as a guard
        let (_, l, c) = p.tag_at(i);
        return Err(JinjaError::syntax("unexpected block terminator", l, c));
    }
    Ok(stmts)
}

impl TemplateParser {
    fn tag_at(&self, i: usize) -> (String, u32, u32) {
        let c = &self.chunks[i];
        match &c.kind {
            ChunkKind::Block(b) | ChunkKind::Var(b) => (b.clone(), c.line, c.col),
            ChunkKind::Text(t) => (t.clone(), c.line, c.col),
        }
    }

    fn parse_body(&mut self, end_tags: &[&str]) -> JResult<(Vec<Stmt>, Option<usize>)> {
        self.nest += 1;
        if self.nest > MAX_NEST {
            let (l, c) = if self.idx < self.chunks.len() { (self.chunks[self.idx].line, self.chunks[self.idx].col) } else { (0, 0) };
            return Err(JinjaError::syntax("blocks are nested too deeply", l, c));
        }
        let r = self.parse_body_inner(end_tags);
        self.nest -= 1;
        r
    }

    fn parse_body_inner(&mut self, end_tags: &[&str]) -> JResult<(Vec<Stmt>, Option<usize>)> {
        let mut stmts: Vec<Stmt> = Vec::new();
        while self.idx < self.chunks.len() {
            let i = self.idx;
            let line = self.chunks[i].line;
            let col = self.chunks[i].col;
            match self.chunks[i].kind.clone() {
                ChunkKind::Text(t) => {
                    self.idx += 1;
                    stmts.push(Stmt { kind: StmtKind::Text(t), line, col });
                }
                ChunkKind::Var(body) => {
                    self.idx += 1;
                    let mut p = ExprParser::new(&body, line, col)?;
                    if p.at_eof() {
                        return Err(JinjaError::syntax("empty '{{ }}'", line, col));
                    }
                    let e = p.parse_expr()?;
                    p.expect_eof()?;
                    stmts.push(Stmt { kind: StmtKind::Print(e), line, col });
                }
                ChunkKind::Block(body) => {
                    let kw = first_word(&body);
                    if end_tags.contains(&kw.as_str()) {
                        return Ok((stmts, Some(i)));
                    }
                    self.idx += 1;
                    let s = self.parse_block(&kw, &body, line, col)?;
                    stmts.push(s);
                }
            }
        }
        Ok((stmts, None))
    }

    /// An expression parser positioned after the keyword of the tag.
    fn tag_parser(&self, body: &str, line: u32, col: u32) -> JResult<ExprParser> {
        let mut p = ExprParser::new(body, line, col)?;
        if p.at_eof() {
            return Err(JinjaError::syntax("empty tag", line, col));
        }
        p.advance(); // the keyword
        Ok(p)
    }

    /// Consumes the closing tag found at the terminator index returned by `parse_body`; returns its keyword.
    fn expect_end(&mut self, term: Option<usize>, names: &[&str], open: &str, line: u32, col: u32) -> JResult<String> {
        match term {
            None => Err(JinjaError::syntax(format!("unexpected end of the template: the '{open}' block is never closed (expected '{}')", names.join("' or '")), line, col)),
            Some(i) => {
                let (body, l, c) = self.tag_at(i);
                let kw = first_word(&body);
                if !names.contains(&kw.as_str()) {
                    return Err(JinjaError::syntax(format!("unexpected '{kw}'"), l, c));
                }
                self.idx = i + 1;
                // the closing tag takes no expression
                let p = self.tag_parser(&body, l, c)?;
                p.expect_eof()?;
                Ok(kw)
            }
        }
    }

    fn parse_block(&mut self, kw: &str, body: &str, line: u32, col: u32) -> JResult<Stmt> {
        let kind = match kw {
            "if" => self.parse_if(body, line, col)?,
            "for" => {
                let mut p = self.tag_parser(body, line, col)?;
                let target = p.parse_target_list(false)?;
                if !p.at_name("in") {
                    return Err(p.err_here("expected 'in' in the 'for' tag"));
                }
                p.advance();
                let iter = p.parse_or()?;
                let cond = if p.at_name("if") {
                    p.advance();
                    Some(p.parse_or()?)
                } else {
                    None
                };
                if p.at_name("recursive") {
                    return Err(JinjaError::unsupported("'for ... recursive' loops are not supported").with_pos(line, col));
                }
                p.expect_eof()?;
                let (loop_body, term) = self.parse_body(&["else", "endfor"])?;
                let mut otherwise: Vec<Stmt> = Vec::new();
                let end = self.expect_end(term, &["else", "endfor"], "for", line, col)?;
                if end == "else" {
                    let (else_body, t2) = self.parse_body(&["endfor"])?;
                    otherwise = else_body;
                    self.expect_end(t2, &["endfor"], "for", line, col)?;
                }
                StmtKind::For { target, iter, cond, body: loop_body, otherwise }
            }
            "set" => {
                let mut p = self.tag_parser(body, line, col)?;
                let target = p.parse_target_list(false)?;
                if p.at_op("=") {
                    p.advance();
                    let first = p.parse_expr()?;
                    let value = if p.at_op(",") {
                        let mut items = vec![first];
                        while p.at_op(",") {
                            p.advance();
                            if p.at_eof() {
                                break;
                            }
                            items.push(p.parse_expr()?);
                        }
                        let d = 1 + items.iter().map(|e| e.depth).max().unwrap_or(0);
                        mk(ExprKind::Tuple(items), d, line, col)?
                    } else {
                        first
                    };
                    p.expect_eof()?;
                    StmtKind::Set { target, value }
                } else {
                    let mut filters: Vec<FilterCall> = Vec::new();
                    if p.at_op("|") {
                        p.advance();
                        filters = p.parse_filter_chain()?;
                    }
                    p.expect_eof()?;
                    let (set_body, term) = self.parse_body(&["endset"])?;
                    self.expect_end(term, &["endset"], "set", line, col)?;
                    StmtKind::SetBlock { target, filters, body: set_body }
                }
            }
            "macro" => {
                let mut p = self.tag_parser(body, line, col)?;
                let name = p.expect_name()?;
                let params = p.parse_params()?;
                p.expect_eof()?;
                let (mbody, term) = self.parse_body(&["endmacro"])?;
                self.expect_end(term, &["endmacro"], "macro", line, col)?;
                StmtKind::Macro { name, params: Rc::new(params), body: Rc::new(mbody) }
            }
            "call" => {
                let mut p = self.tag_parser(body, line, col)?;
                let params = p.parse_params()?;
                let call = p.parse_expr()?;
                p.expect_eof()?;
                if !matches!(call.kind, ExprKind::Call { .. }) {
                    return Err(JinjaError::syntax("'call' needs a macro call", line, col));
                }
                let (cbody, term) = self.parse_body(&["endcall"])?;
                self.expect_end(term, &["endcall"], "call", line, col)?;
                StmtKind::CallBlock { call, params: Rc::new(params), body: Rc::new(cbody) }
            }
            "filter" => {
                let mut p = self.tag_parser(body, line, col)?;
                let filters = p.parse_filter_chain()?;
                p.expect_eof()?;
                let (fbody, term) = self.parse_body(&["endfilter"])?;
                self.expect_end(term, &["endfilter"], "filter", line, col)?;
                StmtKind::FilterBlock { filters, body: fbody }
            }
            "generation" => {
                let p = self.tag_parser(body, line, col)?;
                p.expect_eof()?;
                let (gbody, term) = self.parse_body(&["endgeneration"])?;
                self.expect_end(term, &["endgeneration"], "generation", line, col)?;
                StmtKind::Block(gbody)
            }
            "break" | "continue" => {
                let p = self.tag_parser(body, line, col)?;
                p.expect_eof()?;
                if kw == "break" {
                    StmtKind::Break
                } else {
                    StmtKind::Continue
                }
            }
            "do" => {
                let mut p = self.tag_parser(body, line, col)?;
                let e = p.parse_expr()?;
                p.expect_eof()?;
                StmtKind::Do(e)
            }
            "include" | "import" | "from" | "extends" | "block" | "endblock" | "with" | "endwith" | "autoescape" | "trans" | "pluralize" | "endtrans" | "endautoescape" => {
                return Err(JinjaError::unsupported(format!("the tag '{kw}' is not supported (a chat template cannot read other templates or files)")).with_pos(line, col));
            }
            "" => return Err(JinjaError::syntax("empty tag", line, col)),
            k if k.starts_with("end") || k == "elif" || k == "else" => {
                return Err(JinjaError::syntax(format!("unexpected '{k}': there is no open block for it"), line, col));
            }
            other => return Err(JinjaError::syntax(format!("unknown tag '{other}'"), line, col)),
        };
        Ok(Stmt { kind, line, col })
    }

    fn parse_if(&mut self, body: &str, line: u32, col: u32) -> JResult<StmtKind> {
        let mut p = self.tag_parser(body, line, col)?;
        let cond = p.parse_expr()?;
        p.expect_eof()?;
        let (first, mut term) = self.parse_body(&["elif", "else", "endif"])?;
        let mut branches: Vec<(Expr, Vec<Stmt>)> = vec![(cond, first)];
        let mut otherwise: Vec<Stmt> = Vec::new();
        loop {
            let i = match term {
                None => return Err(JinjaError::syntax("unexpected end of the template: the 'if' block is never closed (expected 'endif')", line, col)),
                Some(i) => i,
            };
            let (tbody, l, c) = self.tag_at(i);
            let kw = first_word(&tbody);
            self.idx = i + 1;
            match kw.as_str() {
                "elif" => {
                    let mut p2 = self.tag_parser(&tbody, l, c)?;
                    let cnd = p2.parse_expr()?;
                    p2.expect_eof()?;
                    let (b2, t2) = self.parse_body(&["elif", "else", "endif"])?;
                    branches.push((cnd, b2));
                    term = t2;
                }
                "else" => {
                    let p2 = self.tag_parser(&tbody, l, c)?;
                    p2.expect_eof()?;
                    let (b2, t2) = self.parse_body(&["endif"])?;
                    otherwise = b2;
                    self.expect_end(t2, &["endif"], "if", line, col)?;
                    break;
                }
                _ => {
                    // endif
                    let p2 = self.tag_parser(&tbody, l, c)?;
                    p2.expect_eof()?;
                    break;
                }
            }
        }
        Ok(StmtKind::If { branches, otherwise })
    }
}
