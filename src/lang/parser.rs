//! Recursive-descent parser for the .ray scene language.
//!
//! Grammar sketch:
//! ```text
//! body   := stmt*
//! stmt   := "let" IDENT "=" expr
//!         | "set" IDENT "=" expr
//!         | "fn" IDENT "(" params ")" "=" expr
//!         | "for" IDENT "in" expr [".." expr] "{" body "}"
//!         | "if" expr "{" body "}" ["else" ("{" body "}" | if-stmt)]
//!         | IDENT "{" body "}"          // nested block
//!         | IDENT expr                  // property
//! expr   := or ; usual precedence ; primary includes <a, b, c>, [..],
//!           #hex, calls f(x), blocks  kind { body }, .member, [index]
//! ```

use super::ast::*;
use super::error::{Error, Span};
use super::lexer::{Tok, Token};

pub struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

const KEYWORDS: &[&str] = &["let", "set", "fn", "for", "in", "if", "else"];

pub fn parse(toks: Vec<Token>) -> Result<Vec<Stmt>, Error> {
    let mut p = Parser { toks, pos: 0 };
    let body = p.body()?;
    if p.peek() != &Tok::Eof {
        return Err(p.unexpected("a statement"));
    }
    Ok(body)
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }
    fn span(&self) -> Span {
        self.toks[self.pos].span
    }
    fn peek_next_adjacent_paren(&self, name: &str) -> bool {
        let (a, b) = (&self.toks[self.pos], &self.toks[(self.pos + 1).min(self.toks.len() - 1)]);
        b.tok == Tok::LParen && b.span.line == a.span.line && b.span.col == a.span.col + name.chars().count()
    }

    fn next(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        t
    }
    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, t: Tok, what: &str) -> Result<Token, Error> {
        if self.peek() == &t {
            Ok(self.next())
        } else {
            Err(self.unexpected(what))
        }
    }
    fn unexpected(&self, wanted: &str) -> Error {
        Error::new(
            self.span(),
            format!("expected {wanted}, found {}", self.peek().describe()),
        )
    }
    fn ident(&mut self, what: &str) -> Result<String, Error> {
        match self.peek().clone() {
            Tok::Ident(s) if !KEYWORDS.contains(&s.as_str()) => {
                self.next();
                Ok(s)
            }
            _ => Err(self.unexpected(what)),
        }
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == kw)
    }

    fn body(&mut self) -> Result<Vec<Stmt>, Error> {
        let mut out = Vec::new();
        while !matches!(self.peek(), Tok::RBrace | Tok::Eof) {
            out.push(self.stmt()?);
        }
        Ok(out)
    }

    fn braced_body(&mut self) -> Result<Vec<Stmt>, Error> {
        self.expect(Tok::LBrace, "`{`")?;
        let b = self.body()?;
        self.expect(Tok::RBrace, "`}`")?;
        Ok(b)
    }

    fn stmt(&mut self) -> Result<Stmt, Error> {
        let span = self.span();
        let name = match self.peek().clone() {
            Tok::Ident(s) => s,
            _ => {
                return Err(self.unexpected("a statement (a property like `radius 1`, a block like `sphere { ... }`, or let/fn/for/if)"))
            }
        };
        match name.as_str() {
            "let" => {
                self.next();
                let name = self.ident("a variable name after `let`")?;
                self.expect(Tok::Eq, "`=` after the variable name")?;
                let value = self.expr()?;
                Ok(Stmt::Let { name, value, span })
            }
            "set" => {
                self.next();
                let name = self.ident("a variable name after `set`")?;
                self.expect(Tok::Eq, "`=` after the variable name")?;
                let value = self.expr()?;
                Ok(Stmt::Set { name, value, span })
            }
            "fn" => {
                self.next();
                let name = self.ident("a function name after `fn`")?;
                self.expect(Tok::LParen, "`(`")?;
                let mut params = Vec::new();
                while !self.eat(&Tok::RParen) {
                    params.push(self.ident("a parameter name")?);
                    if !self.eat(&Tok::Comma) {
                        self.expect(Tok::RParen, "`,` or `)`")?;
                        break;
                    }
                }
                self.expect(Tok::Eq, "`=` before the function body, like `fn f(x) = sphere { radius x }`")?;
                let body = self.expr()?;
                Ok(Stmt::Fn { name, params, body, span })
            }
            "for" => {
                self.next();
                let var = self.ident("a loop variable after `for`")?;
                if !self.is_kw("in") {
                    return Err(self.unexpected("`in`"));
                }
                self.next();
                let first = self.expr_no_block()?;
                let iter = if self.eat(&Tok::DotDot) {
                    ForIter::Range(first, self.expr_no_block()?)
                } else {
                    ForIter::Each(first)
                };
                let body = self.braced_body()?;
                Ok(Stmt::For { var, iter, body, span })
            }
            "if" => self.if_stmt(),
            "else" | "in" => Err(Error::new(span, format!("unexpected `{name}`"))),
            _ => {
                // `f(x)` with no space before `(` is a call statement;
                // `key (expr)` with a space is a property.
                if self.peek_next_adjacent_paren(&name) {
                    let value = self.expr()?;
                    if self.peek() == &Tok::LBrace {
                        return Err(Error::new(self.span(), format!("can't add properties to a call of `{name}` directly"))
                            .hint(format!("name the result first: `let b = {name}(...)`, then `b {{ ... }}`")));
                    }
                    return Ok(Stmt::Emit { value, span });
                }
                self.next();
                match self.peek() {
                    Tok::LBrace => {
                        let body = self.braced_body()?;
                        Ok(Stmt::Block { name, body, span })
                    }
                    // A bare name before `}`: place a stored object as-is.
                    Tok::RBrace | Tok::Eof => Ok(Stmt::Block { name, body: vec![], span }),
                    Tok::Eq => Err(Error::new(self.span(), format!("unexpected `=` after `{name}`"))
                        .hint(format!("properties don't use `=`: write `{name} value`; to define a variable write `let {name} = value`"))),
                    _ => {
                        let value = self.expr()?;
                        Ok(Stmt::Prop { key: name, value, span })
                    }
                }
            }
        }
    }

    fn if_stmt(&mut self) -> Result<Stmt, Error> {
        let span = self.span();
        self.next(); // if
        let cond = self.expr_no_block()?;
        let then = self.braced_body()?;
        let otherwise = if self.is_kw("else") {
            self.next();
            if self.is_kw("if") {
                vec![self.if_stmt()?]
            } else {
                self.braced_body()?
            }
        } else {
            vec![]
        };
        Ok(Stmt::If { cond, then, otherwise, span })
    }

    // ---- expressions -------------------------------------------------

    pub fn expr(&mut self) -> Result<Expr, Error> {
        self.or(true)
    }

    fn expr_no_block(&mut self) -> Result<Expr, Error> {
        self.or(false)
    }

    fn bin(op: BinOp, a: Expr, b: Expr) -> Expr {
        let span = a.span;
        Expr { kind: ExprKind::Binary(op, Box::new(a), Box::new(b)), span }
    }

    fn or(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.and(blk)?;
        while self.eat(&Tok::OrOr) {
            let r = self.and(blk)?;
            e = Self::bin(BinOp::Or, e, r);
        }
        Ok(e)
    }

    fn and(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.cmp(blk)?;
        while self.eat(&Tok::AndAnd) {
            let r = self.cmp(blk)?;
            e = Self::bin(BinOp::And, e, r);
        }
        Ok(e)
    }

    fn cmp(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.add(blk)?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Gt => BinOp::Gt,
                Tok::Le => BinOp::Le,
                Tok::Ge => BinOp::Ge,
                Tok::EqEq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                _ => return Ok(e),
            };
            self.next();
            let r = self.add(blk)?;
            e = Self::bin(op, e, r);
        }
    }

    fn add(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.mul(blk)?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => return Ok(e),
            };
            self.next();
            let r = self.mul(blk)?;
            e = Self::bin(op, e, r);
        }
    }

    fn mul(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.unary(blk)?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Rem,
                _ => return Ok(e),
            };
            self.next();
            let r = self.unary(blk)?;
            e = Self::bin(op, e, r);
        }
    }

    fn unary(&mut self, blk: bool) -> Result<Expr, Error> {
        let span = self.span();
        let op = match self.peek() {
            Tok::Minus => UnOp::Neg,
            Tok::Bang => UnOp::Not,
            _ => return self.postfix(blk),
        };
        self.next();
        let e = self.unary(blk)?;
        Ok(Expr { kind: ExprKind::Unary(op, Box::new(e)), span })
    }

    fn postfix(&mut self, blk: bool) -> Result<Expr, Error> {
        let mut e = self.primary(blk)?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.next();
                    let field = self.ident("a field name after `.`")?;
                    let span = e.span;
                    e = Expr { kind: ExprKind::Member(Box::new(e), field), span };
                }
                Tok::LBracket => {
                    self.next();
                    let idx = self.expr()?;
                    self.expect(Tok::RBracket, "`]`")?;
                    let span = e.span;
                    e = Expr { kind: ExprKind::Index(Box::new(e), Box::new(idx)), span };
                }
                _ => return Ok(e),
            }
        }
    }

    fn primary(&mut self, blk: bool) -> Result<Expr, Error> {
        let span = self.span();
        let mk = |kind| Expr { kind, span };
        match self.peek().clone() {
            Tok::Num(n) => {
                self.next();
                Ok(mk(ExprKind::Num(n)))
            }
            Tok::Str(s) => {
                self.next();
                Ok(mk(ExprKind::Str(s)))
            }
            Tok::Hex(c) => {
                self.next();
                Ok(mk(ExprKind::Hex(c)))
            }
            Tok::LParen => {
                self.next();
                let e = self.expr()?;
                self.expect(Tok::RParen, "`)`")?;
                Ok(e)
            }
            Tok::Lt => {
                self.next();
                // Components are parsed above comparison level so the
                // closing `>` is not taken as "greater than".
                let vec_hint = "vectors have exactly 3 components, like <1, 0, 2>";
                let a = self.add(true)?;
                self.expect(Tok::Comma, "`,` in vector <x, y, z>").map_err(|e| e.hint(vec_hint))?;
                let b = self.add(true)?;
                self.expect(Tok::Comma, "`,` in vector <x, y, z>").map_err(|e| e.hint(vec_hint))?;
                let c = self.add(true)?;
                if !self.eat(&Tok::Gt) {
                    return Err(self.unexpected("`>` to close the vector <x, y, z>")
                        .hint("vectors have exactly 3 components; use parentheses for comparisons inside a vector"));
                }
                Ok(mk(ExprKind::Vec3(Box::new(a), Box::new(b), Box::new(c))))
            }
            Tok::LBracket => {
                self.next();
                let mut items = Vec::new();
                while !self.eat(&Tok::RBracket) {
                    items.push(self.expr()?);
                    if !self.eat(&Tok::Comma) {
                        self.expect(Tok::RBracket, "`,` or `]`")?;
                        break;
                    }
                }
                Ok(mk(ExprKind::List(items)))
            }
            Tok::Ident(name) if !KEYWORDS.contains(&name.as_str()) => {
                self.next();
                if self.peek() == &Tok::LParen {
                    self.next();
                    let mut args = Vec::new();
                    while !self.eat(&Tok::RParen) {
                        args.push(self.expr()?);
                        if !self.eat(&Tok::Comma) {
                            self.expect(Tok::RParen, "`,` or `)`")?;
                            break;
                        }
                    }
                    Ok(mk(ExprKind::Call(name, args)))
                } else if blk && self.peek() == &Tok::LBrace {
                    let body = self.braced_body()?;
                    Ok(mk(ExprKind::Block(name, body)))
                } else {
                    Ok(mk(ExprKind::Var(name)))
                }
            }
            _ => Err(self.unexpected("a value (number, <x, y, z>, #hex color, name, or block)")),
        }
    }
}
