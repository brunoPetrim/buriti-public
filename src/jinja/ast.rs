//! The syntax tree. Every node carries its line and column (1-based) for error messages. An expression also carries its `depth`, so a
//! pathological `a + a + a + ...` chain is refused at parse time instead of overflowing the stack when it is evaluated or dropped.

use std::rc::Rc;

use super::value::Value;

pub const MAX_EXPR_DEPTH: u32 = 200;

#[derive(Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub line: u32,
    pub col: u32,
    pub depth: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    In,
    NotIn,
}

#[derive(Debug)]
pub enum ExprKind {
    Const(Value),
    Name(String),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    Neg(Box<Expr>),
    Pos(Box<Expr>),
    Not(Box<Expr>),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Compare(Box<Expr>, Vec<(CmpOp, Expr)>),
    /// `then if test else other` (`other` absent = undefined)
    Cond { test: Box<Expr>, then: Box<Expr>, other: Option<Box<Expr>> },
    GetAttr(Box<Expr>, String),
    GetItem(Box<Expr>, Box<Expr>),
    Slice { obj: Box<Expr>, start: Option<Box<Expr>>, stop: Option<Box<Expr>>, step: Option<Box<Expr>> },
    Call { func: Box<Expr>, args: Vec<Expr>, kwargs: Vec<(String, Expr)> },
    Filter { obj: Box<Expr>, name: String, args: Vec<Expr>, kwargs: Vec<(String, Expr)> },
    Test { obj: Box<Expr>, name: String, args: Vec<Expr>, negated: bool },
}

#[derive(Debug)]
pub struct Param {
    pub name: String,
    pub default: Option<Expr>,
}

/// Assignment target of `set` and `for`.
#[derive(Debug)]
pub enum Target {
    Name(String),
    Tuple(Vec<Target>),
    /// `ns.attr`
    Attr(Expr, String),
}

#[derive(Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub line: u32,
    pub col: u32,
}

#[derive(Debug)]
pub struct FilterCall {
    pub name: String,
    pub args: Vec<Expr>,
    pub kwargs: Vec<(String, Expr)>,
    pub line: u32,
    pub col: u32,
}

#[derive(Debug)]
pub enum StmtKind {
    /// Text written by the template.
    Text(String),
    Print(Expr),
    If { branches: Vec<(Expr, Vec<Stmt>)>, otherwise: Vec<Stmt> },
    For { target: Target, iter: Expr, cond: Option<Expr>, body: Vec<Stmt>, otherwise: Vec<Stmt> },
    Set { target: Target, value: Expr },
    /// `{% set name %}...{% endset %}` (optionally with filters)
    SetBlock { target: Target, filters: Vec<FilterCall>, body: Vec<Stmt> },
    Macro { name: String, params: Rc<Vec<Param>>, body: Rc<Vec<Stmt>> },
    /// `{% call(params) macro(args) %}body{% endcall %}`
    CallBlock { call: Expr, params: Rc<Vec<Param>>, body: Rc<Vec<Stmt>> },
    FilterBlock { filters: Vec<FilterCall>, body: Vec<Stmt> },
    Break,
    Continue,
    /// `{% generation %}` (a training-mask marker of Hugging Face templates): its body is rendered as it is.
    Block(Vec<Stmt>),
    Do(Expr),
}
