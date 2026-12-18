//! Syntax tree for the .ray scene language.

use super::error::Span;

#[derive(Debug, Clone)]
pub enum Stmt {
    /// `let name = expr`
    Let { name: String, value: Expr, span: Span },
    /// `set name = expr`: change an existing variable.
    Set { name: String, value: Expr, span: Span },
    /// `fn name(a, b) = expr`
    Fn { name: String, params: Vec<String>, body: Expr, span: Span },
    /// `for x in a..b { ... }` or `for x in list { ... }`
    For { var: String, iter: ForIter, body: Vec<Stmt>, span: Span },
    /// `if cond { ... } else { ... }`
    If { cond: Expr, then: Vec<Stmt>, otherwise: Vec<Stmt>, span: Span },
    /// `key value` — a property of the enclosing block.
    Prop { key: String, value: Expr, span: Span },
    /// `name { ... }` — a nested block. `name` is either a block kind
    /// (`sphere`, `material`, ...) or a variable holding a block, which is
    /// copied and extended with the new items.
    Block { name: String, body: Vec<Stmt>, span: Span },
    /// `f(args)` as a statement: the resulting block (or list of blocks)
    /// is placed into the enclosing block.
    Emit { value: Expr, span: Span },
}

#[derive(Debug, Clone)]
pub enum ForIter {
    Range(Expr, Expr),
    Each(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Lt,
    Gt,
    Le,
    Ge,
    Eq,
    Ne,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone)]
pub enum ExprKind {
    Num(f64),
    Str(String),
    Hex([f64; 3]),
    Vec3(Box<Expr>, Box<Expr>, Box<Expr>),
    List(Vec<Expr>),
    Var(String),
    Call(String, Vec<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Block(String, Vec<Stmt>),
}

#[derive(Debug, Clone)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}
