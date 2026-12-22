//! Evaluates the syntax tree into a tree of plain values: blocks of
//! `key value` items. Variables, loops, functions and arithmetic are fully
//! resolved here; `lower.rs` then turns blocks into the scene IR.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use glam::DVec3;

use super::ast::*;
use super::error::{suggest, Error, Span};
use super::trace;

#[derive(Debug, Clone)]
pub enum Value {
    Num(f64),
    Bool(bool),
    Str(Rc<str>),
    Vec(DVec3),
    List(Rc<Vec<Value>>),
    Block(Rc<Block>),
    Func(Rc<Func>),
    /// A smooth curve through points, from `spline(...)`.
    Spline(Rc<crate::spline::Spline>),
    /// A number that depends on the point, while tracing a runtime
    /// function: an instruction index (see `trace`).
    Sym(u32),
    /// A vector with components that depend on the point.
    SymVec([u32; 3]),
    /// A comparison that depends on the point: 1 or 0 at runtime, but a
    /// bool to the language, as at compile time.
    SymBool(u32),
}

#[derive(Debug, Clone)]
pub struct Block {
    pub kind: String,
    pub items: Items,
    pub span: Span,
}

/// A block's items. A copy (`name { ... }`) shares the original's items
/// and owns only what it adds, so placing a big block (a mesh of a
/// thousand blades) many times costs only the new properties each time.
#[derive(Debug, Clone, Default)]
pub struct Items {
    shared: Rc<Vec<Item>>,
    own: Vec<Item>,
}

impl Items {
    pub fn new(items: Vec<Item>) -> Items {
        Items { shared: Rc::new(items), own: Vec::new() }
    }

    pub fn iter(&self) -> std::iter::Chain<std::slice::Iter<'_, Item>, std::slice::Iter<'_, Item>> {
        self.shared.iter().chain(self.own.iter())
    }

    pub fn len(&self) -> usize {
        self.shared.len() + self.own.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// These items followed by `more`, sharing these.
    fn extended(&self, more: Vec<Item>) -> Items {
        if self.own.is_empty() {
            return Items { shared: self.shared.clone(), own: more };
        }
        let mut own = self.own.clone();
        own.extend(more);
        Items { shared: self.shared.clone(), own }
    }
}

impl<'a> IntoIterator for &'a Items {
    type Item = &'a Item;
    type IntoIter = std::iter::Chain<std::slice::Iter<'a, Item>, std::slice::Iter<'a, Item>>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[derive(Debug, Clone)]
pub struct Item {
    pub key: String,
    pub value: Value,
    pub span: Span,
}

#[derive(Debug)]
pub struct Func {
    pub name: String,
    pub params: Vec<String>,
    pub body: Expr,
    pub env: Env,
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Num(_) => "number",
            Value::Bool(_) => "bool",
            Value::Str(_) => "string",
            Value::Vec(_) => "vector",
            Value::List(_) => "list",
            Value::Block(_) => "block",
            Value::Func(_) => "function",
            Value::Spline(_) => "spline",
            Value::Sym(_) => "number that depends on the point",
            Value::SymVec(_) => "vector that depends on the point",
            Value::SymBool(_) => "bool that depends on the point",
        }
    }
}

/// Every block kind the language knows. Lowering validates their contents.
pub const BLOCK_KINDS: &[&str] = &[
    "camera", "sky", "settings", "point_light", "sun", "sphere_light", "rect_light", "disk_light", "material", "sphere", "box",
    "cylinder", "cone", "plane", "torus", "blob", "isosurface", "mesh", "sweep", "revolve", "loft", "patch", "height_field", "union", "intersection", "difference", "checker", "params",
];

pub const BUILTIN_FUNCS: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "abs", "floor", "ceil", "round",
    "min", "max", "pow", "exp", "ln", "clamp", "mix", "smoothstep", "radians", "degrees", "length",
    "normalize", "dot", "cross", "vec", "rgb", "hsv", "rand", "len", "checker", "noise", "fbm", "cell", "worley", "worley_edge", "worley_id", "image", "image_alpha", "select", "step", "trace",
    "spline", "at", "tangent",
];

/// Lexically scoped variables: a stack of frames shared with child scopes,
/// so `set` in a loop body changes the variable where it was declared.
/// Functions capture their defining scope by reference.
#[derive(Debug, Clone, Default)]
pub struct Env {
    frames: Vec<Rc<RefCell<HashMap<String, Value>>>>,
    /// Frames below this belong outside the function being called: `set`
    /// can't change them, so functions have no side effects.
    fence: usize,
}

/// Why `set` failed.
pub enum SetError {
    Missing,
    OutsideFunction,
}

impl Env {
    fn get(&self, name: &str) -> Option<Value> {
        self.frames.iter().rev().find_map(|f| f.borrow().get(name).cloned())
    }
    /// Declare (or redeclare) in the innermost scope.
    fn set(&mut self, name: String, v: Value) {
        if self.frames.is_empty() {
            self.frames.push(Rc::default());
        }
        self.frames.last().unwrap().borrow_mut().insert(name, v);
    }
    /// Change an existing variable where it was declared.
    fn assign(&self, name: &str, v: Value) -> Result<(), SetError> {
        for (i, f) in self.frames.iter().enumerate().rev() {
            if let Some(slot) = f.borrow_mut().get_mut(name) {
                if i < self.fence {
                    return Err(SetError::OutsideFunction);
                }
                *slot = v;
                return Ok(());
            }
        }
        Err(SetError::Missing)
    }
    fn child(&self) -> Env {
        let mut frames = self.frames.clone();
        frames.push(Rc::default());
        Env { frames, fence: self.fence }
    }
    fn names(&self) -> Vec<String> {
        self.frames.iter().flat_map(|f| f.borrow().keys().cloned().collect::<Vec<_>>()).collect()
    }
}

pub struct Evaluator {
    depth: usize,
    /// Shapes already prepared for `trace`, by identity.
    traced: HashMap<*const Block, (Rc<Block>, crate::render::world::World)>,
    /// Frames that hold `fn` declarations (which reference their own frame);
    /// cleared once lowering finishes so `Rc` cycles don't leak.
    fn_frames: Vec<Rc<RefCell<HashMap<String, Value>>>>,
}

/// Drops `Rc<RefCell<...>>` cycles created by `fn` declarations once lowering
/// is done using any runtime functions in the evaluated `Block`.
pub struct ScopeCleanup(Vec<Rc<RefCell<HashMap<String, Value>>>>);

impl Drop for ScopeCleanup {
    fn drop(&mut self) {
        for f in &self.0 {
            f.borrow_mut().clear();
        }
    }
}

impl Default for Evaluator {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluate a whole file into the top-level `scene` block, returning a guard
/// that breaks closure `Rc` cycles when dropped (drop after lowering).
pub fn eval_program_scoped(stmts: &[Stmt], prelude: Env) -> Result<(Block, ScopeCleanup), Error> {
    let mut ev = Evaluator::new();
    let mut env = prelude.child();
    let mut items = Vec::new();
    let res = ev.body(stmts, &mut env, &mut items);
    let cleanup = ScopeCleanup(ev.fn_frames);
    res?;
    Ok((Block { kind: "scene".into(), items: Items::new(items), span: Span { line: 1, col: 1 } }, cleanup))
}

/// Evaluate a whole file into the top-level `scene` block.
pub fn eval_program(stmts: &[Stmt], prelude: Env) -> Result<Block, Error> {
    let (block, cleanup) = eval_program_scoped(stmts, prelude)?;
    std::mem::forget(cleanup);
    Ok(block)
}

/// The built-in environment: constants and material presets, themselves
/// written in the language.
pub fn prelude() -> Env {
    let src = include_str!("prelude.ray");
    let toks = super::lexer::lex(src).expect("prelude lexes");
    let stmts = super::parser::parse(toks).expect("prelude parses");
    let mut env = Env::default();
    env.set("pi".into(), Value::Num(std::f64::consts::PI));
    env.set("true".into(), Value::Bool(true));
    env.set("false".into(), Value::Bool(false));
    let mut ev = Evaluator::new();
    let mut items = Vec::new();
    ev.body(&stmts, &mut env, &mut items).expect("prelude evaluates");
    env
}

fn num(v: &Value, span: Span, what: &str) -> Result<f64, Error> {
    match v {
        Value::Num(n) => Ok(*n),
        other => Err(Error::new(span, format!("{what} must be a number, got a {}", other.type_name()))),
    }
}

fn vec3(v: &Value, span: Span, what: &str) -> Result<DVec3, Error> {
    match v {
        Value::Vec(v) => Ok(*v),
        Value::Num(n) => Ok(DVec3::splat(*n)),
        other => Err(Error::new(span, format!("{what} must be a vector <x, y, z>, got a {}", other.type_name()))),
    }
}

impl Evaluator {
    pub fn new() -> Evaluator {
        Evaluator { depth: 0, traced: HashMap::new(), fn_frames: Vec::new() }
    }

    /// `trace(shape, from, direction)`: the first place a ray hits `shape`,
    /// as a `hit` block with `hit`, `point`, `normal` and `distance`.
    fn trace(&mut self, a: &[Value], span: Span) -> Result<Value, Error> {
        if a.len() != 3 {
            return Err(Error::new(span, format!("`trace` takes 3 arguments (shape, from, direction), got {}", a.len()))
                .hint("e.g. `trace(ground, <x, 10, z>, <0, -1, 0>)`"));
        }
        if a.iter().any(trace::is_sym) {
            return Err(Error::new(span, "`trace` can't take a value that depends on the point"));
        }
        let shape = match &a[0] {
            Value::Block(b) => b.clone(),
            other => {
                return Err(Error::new(span, format!("the first argument of `trace` must be a shape, got a {}", other.type_name()))
                    .hint("name the shape with `let`, e.g. `let ground = plane {}`, and pass the name"))
            }
        };
        let from = vec3(&a[1], span, "the start of the ray (argument 2 of `trace`)")?;
        let dir = vec3(&a[2], span, "the direction (argument 3 of `trace`)")?;
        if dir.length() == 0.0 || !from.is_finite() || !dir.is_finite() {
            return Err(Error::new(span, "`trace` needs a non-zero, finite direction and start"));
        }
        let key = Rc::as_ptr(&shape);
        if let std::collections::hash_map::Entry::Vacant(slot) = self.traced.entry(key) {
            let scene = super::lower::shape_scene(&shape)?;
            slot.insert((shape.clone(), crate::render::world::World::new(&scene)));
        }
        let world = &self.traced[&key].1;
        let d = dir.normalize();
        let ray = crate::render::geometry::Ray { o: from, d };
        let item = |key: &str, value: Value| Item { key: key.into(), value, span };
        let items = match world.intersect(&ray, 0.0, f64::INFINITY) {
            Some(h) => vec![
                item("hit", Value::Bool(true)),
                item("point", Value::Vec(h.p)),
                item("normal", Value::Vec(h.n)),
                item("distance", Value::Num(h.t)),
            ],
            None => vec![item("hit", Value::Bool(false))],
        };
        Ok(Value::Block(Rc::new(Block { kind: "hit".into(), items: Items::new(items), span })))
    }

    fn body(&mut self, stmts: &[Stmt], env: &mut Env, out: &mut Vec<Item>) -> Result<(), Error> {
        for s in stmts {
            self.stmt(s, env, out)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Stmt, env: &mut Env, out: &mut Vec<Item>) -> Result<(), Error> {
        match s {
            Stmt::Let { name, value, .. } => {
                let v = self.expr(value, env)?;
                env.set(name.clone(), v);
            }
            Stmt::Set { name, value, span } => {
                let v = self.expr(value, env)?;
                match env.assign(name, v) {
                    Ok(()) => {}
                    Err(SetError::Missing) => {
                        let mut e = Error::new(*span, format!("there is no variable `{name}` to set"));
                        let names = env.names();
                        e = match suggest(name, names.iter().map(|s| s.as_str())) {
                            Some(s) => e.hint(format!("did you mean `{s}`? To make a new variable, declare it first: `let {name} = ...`")),
                            None => e.hint(format!("declare it first: `let {name} = ...`")),
                        };
                        return Err(e);
                    }
                    Err(SetError::OutsideFunction) => {
                        return Err(Error::new(*span, format!("a function can't change `{name}`, which belongs outside it"))
                            .hint("functions have no side effects: return a value instead, or declare a new variable with `let`"))
                    }
                }
            }
            Stmt::Fn { name, params, body, .. } => {
                // `call` re-binds the function's own name, so recursion works.
                let f = Rc::new(Func {
                    name: name.clone(),
                    params: params.clone(),
                    body: body.clone(),
                    env: env.child(),
                });
                if let Some(frame) = env.frames.last() {
                    self.fn_frames.push(frame.clone());
                }
                env.set(name.clone(), Value::Func(f));
            }
            Stmt::For { var, iter, body, span } => {
                let values: Vec<Value> = match iter {
                    ForIter::Range(a, b) => {
                        let a = num(&self.expr(a, env)?, *span, "range start")?;
                        let b = num(&self.expr(b, env)?, *span, "range end")?;
                        if !a.is_finite() || !b.is_finite() {
                            return Err(Error::new(*span, "range bounds must be finite numbers"));
                        }
                        let (ar, br) = (a.round(), b.round());
                        if br - ar > 1_000_000.0 {
                            return Err(Error::new(*span, "loop has more than a million iterations"));
                        }
                        if ar < i64::MIN as f64 || br > i64::MAX as f64 {
                            return Err(Error::new(*span, "range bounds are out of integer range"));
                        }
                        let (a, b) = (ar as i64, br as i64);
                        (a..b).map(|i| Value::Num(i as f64)).collect()
                    }
                    ForIter::Each(e) => match self.expr(e, env)? {
                        Value::List(l) => l.as_ref().clone(),
                        other => {
                            return Err(Error::new(e.span, format!("can only loop over a list or a range `a..b`, got a {}", other.type_name())))
                        }
                    },
                };
                for v in values {
                    let mut inner = env.child();
                    inner.set(var.clone(), v);
                    self.body(body, &mut inner, out)?;
                }
            }
            Stmt::If { cond, then, otherwise, .. } => {
                let c = self.truthy(cond, env)?;
                let mut inner = env.child();
                self.body(if c { then } else { otherwise }, &mut inner, out)?;
            }
            Stmt::Prop { key, value, span } => {
                let v = self.expr(value, env)?;
                out.push(Item { key: key.clone(), value: v, span: *span });
            }
            Stmt::Emit { value, span } => {
                let v = self.expr(value, env)?;
                emit(v, *span, out)?;
            }
            Stmt::Block { name, body, span } => {
                let b = self.block(name, body, *span, env)?;
                out.push(Item { key: b.kind.clone(), value: Value::Block(b), span: *span });
            }
        }
        Ok(())
    }

    fn block(&mut self, name: &str, body: &[Stmt], span: Span, env: &Env) -> Result<Rc<Block>, Error> {
        let (kind, base) = match env.get(name) {
            Some(Value::Block(b)) => (b.kind.clone(), Some(b)),
            Some(other) => {
                return Err(Error::new(span, format!("`{name}` is a {}, not a block, so `{name} {{ ... }}` makes no sense", other.type_name())))
            }
            None if BLOCK_KINDS.contains(&name) => (name.to_string(), None),
            None => {
                let names = env.names();
                let candidates = BLOCK_KINDS.iter().copied().chain(names.iter().map(|s| s.as_str()));
                let mut e = Error::new(span, format!("unknown block `{name}`"));
                if let Some(s) = suggest(name, candidates) {
                    e = e.hint(format!("did you mean `{s}`?"));
                } else if body.is_empty() {
                    // `sphere { radius }` parses as placing a block named `radius`
                    e = e.hint(format!("if `{name}` is a property, it needs a value: `{name} 1`"));
                } else {
                    e = e.hint(format!("block kinds are: {}", BLOCK_KINDS.join(", ")));
                }
                return Err(e);
            }
        };
        let mut inner = env.child();
        let mut more = Vec::new();
        self.body(body, &mut inner, &mut more)?;
        let items = match base {
            Some(b) => b.items.extended(more),
            None => Items::new(more),
        };
        Ok(Rc::new(Block { kind, items, span }))
    }

    fn truthy(&mut self, e: &Expr, env: &Env) -> Result<bool, Error> {
        let v = self.expr(e, env)?;
        truthy(&v, e.span)
    }

    pub fn expr(&mut self, e: &Expr, env: &Env) -> Result<Value, Error> {
        let span = e.span;
        Ok(match &e.kind {
            ExprKind::Num(n) => Value::Num(*n),
            ExprKind::Str(s) => Value::Str(s.as_str().into()),
            ExprKind::Hex(c) => Value::Vec(DVec3::from_array(*c)),
            ExprKind::Vec3(a, b, c) => {
                let (x, y, z) = (self.expr(a, env)?, self.expr(b, env)?, self.expr(c, env)?);
                if [&x, &y, &z].iter().any(|v| trace::is_sym(v)) {
                    trace::vec3([&x, &y, &z], [a.span, b.span, c.span])?
                } else {
                    Value::Vec(DVec3::new(
                        num(&x, a.span, "vector component")?,
                        num(&y, b.span, "vector component")?,
                        num(&z, c.span, "vector component")?,
                    ))
                }
            }
            ExprKind::List(items) => {
                let mut v = Vec::with_capacity(items.len());
                for i in items {
                    v.push(self.expr(i, env)?);
                }
                Value::List(Rc::new(v))
            }
            ExprKind::Var(name) => match env.get(name) {
                Some(v) => v,
                None => {
                    let mut err = Error::new(span, format!("unknown name `{name}`"));
                    let names = env.names();
                    if let Some(s) = suggest(name, names.iter().map(|s| s.as_str())) {
                        err = err.hint(format!("did you mean `{s}`?"));
                    } else if BLOCK_KINDS.contains(&name.as_str()) {
                        err = err.hint(format!("`{name}` is a block kind; write `{name} {{ ... }}`"));
                    }
                    return Err(err);
                }
            },
            ExprKind::Block(name, body) => Value::Block(self.block(name, body, span, env)?),
            ExprKind::Member(base, field) => {
                let b = self.expr(base, env)?;
                match (&b, field.as_str()) {
                    (Value::Vec(v), "x" | "r") => Value::Num(v.x),
                    (Value::Vec(v), "y" | "g") => Value::Num(v.y),
                    (Value::Vec(v), "z" | "b") => Value::Num(v.z),
                    (Value::SymVec(_), "x" | "r") => trace::component(&b, 0).unwrap(),
                    (Value::SymVec(_), "y" | "g") => trace::component(&b, 1).unwrap(),
                    (Value::SymVec(_), "z" | "b") => trace::component(&b, 2).unwrap(),
                    (Value::Block(bl), _) => match bl.items.iter().rev().find(|i| &i.key == field) {
                        Some(it) => it.value.clone(),
                        None => {
                            let mut e = Error::new(span, format!("this `{}` block has no `{field}`", bl.kind));
                            if bl.kind == "hit" && bl.items.iter().any(|i| i.key == "hit" && matches!(i.value, Value::Bool(false))) {
                                e = e.hint("the ray missed, so there is no hit point: check `.hit` first, like `if h.hit { ... }`");
                            } else {
                                let mut keys: Vec<&str> = bl.items.iter().map(|i| i.key.as_str()).collect();
                                keys.dedup();
                                e = e.hint(if keys.is_empty() { "it has no properties".to_string() } else { format!("it has: {}", keys.join(", ")) });
                            }
                            return Err(e);
                        }
                    },
                    _ => return Err(Error::new(span, format!("a {} has no field `.{field}`", b.type_name()))),
                }
            }
            ExprKind::Index(base, idx) => {
                let b = self.expr(base, env)?;
                let raw = num(&self.expr(idx, env)?, idx.span, "index")?;
                if !raw.is_finite() || raw.fract() != 0.0 || raw < i64::MIN as f64 || raw > i64::MAX as f64 {
                    return Err(Error::new(idx.span, format!("index must be a whole number, got {raw}")));
                }
                let i = raw as i64;
                match &b {
                    Value::List(l) => {
                        let n = l.len() as i64;
                        let j = if i < 0 { n + i } else { i };
                        l.get(j as usize).cloned().ok_or_else(|| {
                            Error::new(span, format!("index {i} out of range for a list of length {n}"))
                        })?
                    }
                    Value::Vec(v) if (0..3).contains(&i) => Value::Num(v[i as usize]),
                    Value::SymVec(_) if (0..3).contains(&i) => trace::component(&b, i as usize).unwrap(),
                    _ => return Err(Error::new(span, format!("cannot index a {} with {i}", b.type_name()))),
                }
            }
            ExprKind::Unary(op, a) => {
                let v = self.expr(a, env)?;
                match (op, v) {
                    (UnOp::Neg, Value::Num(n)) => Value::Num(-n),
                    (UnOp::Neg, Value::Vec(v)) => Value::Vec(-v),
                    (UnOp::Not, Value::Bool(b)) => Value::Bool(!b),
                    (UnOp::Neg, v @ (Value::Sym(_) | Value::SymVec(_))) => trace::neg(&v, span)?,
                    (UnOp::Not, v @ Value::SymBool(_)) => trace::not(&v, span)?,
                    (_, v) => return Err(Error::new(span, format!("cannot apply this operator to a {}", v.type_name()))),
                }
            }
            ExprKind::Binary(op, a, b) => {
                if matches!(op, BinOp::And | BinOp::Or) {
                    let x = self.expr(a, env)?;
                    if trace::is_sym(&x) {
                        let y = self.expr(b, env)?;
                        return trace::binary(*op, &x, &y, span);
                    }
                    // short-circuit, unless the right side depends on the point
                    let first = truthy(&x, a.span)?;
                    if first == (*op == BinOp::Or) {
                        return Ok(Value::Bool(first));
                    }
                    let y = self.expr(b, env)?;
                    if trace::is_sym(&y) {
                        return trace::binary(*op, &x, &y, span);
                    }
                    return Ok(Value::Bool(truthy(&y, b.span)?));
                }
                let x = self.expr(a, env)?;
                let y = self.expr(b, env)?;
                binary(*op, x, y, span)?
            }
            ExprKind::Call(name, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.expr(a, env)?);
                }
                match env.get(name) {
                    Some(Value::Func(f)) => self.call(&f, vals, span)?,
                    None if name == "trace" => self.trace(&vals, span)?,
                    Some(other) => {
                        return Err(Error::new(span, format!("`{name}` is a {}, not a function", other.type_name())))
                    }
                    None => builtin(name, &vals, span)?,
                }
            }
        })
    }

    pub fn call(&mut self, f: &Func, args: Vec<Value>, span: Span) -> Result<Value, Error> {
        if args.len() != f.params.len() {
            return Err(Error::new(
                span,
                format!("`{}` takes {} argument(s) ({}), got {}", f.name, f.params.len(), f.params.join(", "), args.len()),
            ));
        }
        if self.depth > 256 {
            return Err(Error::new(span, "function calls nested too deeply (infinite recursion?)"));
        }
        let mut env = f.env.child();
        env.fence = env.frames.len() - 1;
        // allow recursion: the function can see itself
        env.set(
            f.name.clone(),
            Value::Func(Rc::new(Func {
                name: f.name.clone(),
                params: f.params.clone(),
                body: f.body.clone(),
                env: f.env.clone(),
            })),
        );
        for (p, a) in f.params.iter().zip(args) {
            env.set(p.clone(), a);
        }
        self.depth += 1;
        let r = self.expr(&f.body, &env);
        self.depth -= 1;
        r
    }
}

/// Place a block (or a list of blocks) into the enclosing block.
fn emit(v: Value, span: Span, out: &mut Vec<Item>) -> Result<(), Error> {
    match v {
        Value::Block(b) => {
            out.push(Item { key: b.kind.clone(), value: Value::Block(b), span });
            Ok(())
        }
        Value::List(l) => {
            for x in l.iter() {
                emit(x.clone(), span, out)?;
            }
            Ok(())
        }
        other => Err(Error::new(span, format!("a function call used as a statement must return a block or a list of blocks, got a {}", other.type_name()))
            .hint("to set a property from a function, write `key f(x)`")),
    }
}

fn truthy(v: &Value, span: Span) -> Result<bool, Error> {
    match v {
        Value::Bool(b) => Ok(*b),
        Value::Num(n) => Ok(*n != 0.0),
        Value::Sym(_) | Value::SymVec(_) | Value::SymBool(_) => Err(Error::new(span, "`if` can't depend on the point in a runtime function")
            .hint("pick between values with select(condition, a, b), or use min, max, step or smoothstep")),
        other => Err(Error::new(span, format!("condition must be a bool or number, got a {}", other.type_name()))),
    }
}

fn binary(op: BinOp, x: Value, y: Value, span: Span) -> Result<Value, Error> {
    use Value::*;
    if trace::is_sym(&x) || trace::is_sym(&y) {
        return trace::binary(op, &x, &y, span);
    }
    let arith = |a: f64, b: f64| match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => a / b,
        BinOp::Rem => a.rem_euclid(b),
        _ => unreachable!(),
    };
    let is_arith = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem);
    Ok(match (x, y) {
        (Num(a), Num(b)) if is_arith => Num(arith(a, b)),
        (Num(a), Num(b)) => Bool(match op {
            BinOp::Lt => a < b,
            BinOp::Gt => a > b,
            BinOp::Le => a <= b,
            BinOp::Ge => a >= b,
            BinOp::Eq => a == b,
            BinOp::Ne => a != b,
            _ => unreachable!(),
        }),
        (Vec(a), Vec(b)) if is_arith => Vec(DVec3::new(arith(a.x, b.x), arith(a.y, b.y), arith(a.z, b.z))),
        (Vec(a), Num(b)) if is_arith => Vec(DVec3::new(arith(a.x, b), arith(a.y, b), arith(a.z, b))),
        (Num(a), Vec(b)) if is_arith => Vec(DVec3::new(arith(a, b.x), arith(a, b.y), arith(a, b.z))),
        (Vec(a), Vec(b)) if op == BinOp::Eq => Bool(a == b),
        (Vec(a), Vec(b)) if op == BinOp::Ne => Bool(a != b),
        (Bool(a), Bool(b)) if op == BinOp::Eq => Bool(a == b),
        (Bool(a), Bool(b)) if op == BinOp::Ne => Bool(a != b),
        (Str(a), Str(b)) if op == BinOp::Add => Str(format!("{a}{b}").into()),
        (Str(a), Str(b)) if op == BinOp::Eq => Bool(a == b),
        (Str(a), Str(b)) if op == BinOp::Ne => Bool(a != b),
        (List(a), List(b)) if op == BinOp::Add => {
            let mut v = a.as_ref().clone();
            v.extend(b.iter().cloned());
            List(Rc::new(v))
        }
        (x, y) => {
            return Err(Error::new(span, format!("cannot apply {op:?} to a {} and a {}", x.type_name(), y.type_name())))
        }
    })
}

/// Deterministic hash → [0, 1).
fn hash01(a: f64, b: f64) -> f64 {
    let mut h = a.to_bits() ^ b.to_bits().rotate_left(29) ^ 0x9E37_79B9_7F4A_7C15;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> DVec3 {
    let h = h.rem_euclid(1.0) * 6.0;
    let c = v * s;
    let x = c * (1.0 - ((h % 2.0) - 1.0).abs());
    let (r, g, b) = match h as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    DVec3::new(r, g, b) + DVec3::splat(v - c)
}

/// A spline through a list of points (repeats dropped).
pub fn spline_from(l: &[Value], closed: bool, span: Span) -> Result<crate::spline::Spline, Error> {
    let mut pts: Vec<DVec3> = Vec::with_capacity(l.len());
    for (i, p) in l.iter().enumerate() {
        match p {
            Value::Vec(v) if v.is_finite() => {
                // repeated points add nothing and would stall the curve
                if pts.last() != Some(v) {
                    pts.push(*v)
                }
            }
            Value::Vec(_) => return Err(Error::new(span, format!("point {i} of the spline is infinite or not a number"))),
            v => return Err(Error::new(span, format!("a spline needs points <x, y, z>, but item {i} is a {}", v.type_name()))),
        }
    }
    if closed && pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    let need = if closed { 3 } else { 2 };
    if pts.len() < need {
        let kind = if closed { "a closed" } else { "an open" };
        return Err(Error::new(span, format!("{kind} spline needs at least {need} different points, got {}", pts.len())));
    }
    Ok(crate::spline::Spline::new(pts, closed))
}

fn builtin(name: &str, a: &[Value], span: Span) -> Result<Value, Error> {
    if a.iter().any(trace::is_sym) {
        return trace::builtin(name, a, span);
    }
    let arity = |n: usize| -> Result<(), Error> {
        if a.len() == n {
            Ok(())
        } else {
            Err(Error::new(span, format!("`{name}` takes {n} argument(s), got {}", a.len())))
        }
    };
    let n = |i: usize| num(&a[i], span, &format!("argument {} of `{name}`", i + 1));
    let v = |i: usize| vec3(&a[i], span, &format!("argument {} of `{name}`", i + 1));
    let f1 = |f: fn(f64) -> f64| -> Result<Value, Error> {
        arity(1)?;
        match &a[0] {
            Value::Vec(x) => Ok(Value::Vec(DVec3::new(f(x.x), f(x.y), f(x.z)))),
            _ => Ok(Value::Num(f(n(0)?))),
        }
    };
    Ok(match name {
        "sin" => f1(f64::sin)?,
        "cos" => f1(f64::cos)?,
        "tan" => f1(f64::tan)?,
        "asin" => f1(f64::asin)?,
        "acos" => f1(f64::acos)?,
        "atan" => f1(f64::atan)?,
        "sqrt" => f1(f64::sqrt)?,
        "abs" => f1(f64::abs)?,
        "floor" => f1(f64::floor)?,
        "ceil" => f1(f64::ceil)?,
        "round" => f1(f64::round)?,
        "exp" => f1(f64::exp)?,
        "ln" => f1(f64::ln)?,
        "radians" => f1(f64::to_radians)?,
        "degrees" => f1(f64::to_degrees)?,
        "atan2" => {
            arity(2)?;
            Value::Num(n(0)?.atan2(n(1)?))
        }
        "pow" => {
            arity(2)?;
            Value::Num(n(0)?.powf(n(1)?))
        }
        "min" | "max" => {
            if a.is_empty() {
                return Err(Error::new(span, format!("`{name}` needs at least one argument")));
            }
            let mut best = n(0)?;
            for i in 1..a.len() {
                let x = n(i)?;
                best = if name == "min" { best.min(x) } else { best.max(x) };
            }
            Value::Num(best)
        }
        "clamp" => {
            arity(3)?;
            let (x, lo, hi) = (n(0)?, n(1)?, n(2)?);
            if lo > hi || lo.is_nan() || hi.is_nan() {
                return Err(Error::new(span, format!("`clamp` needs its low limit below its high limit, got {lo} and {hi}"))
                    .hint("the order is clamp(x, low, high)"));
            }
            Value::Num(x.clamp(lo, hi))
        }
        "mix" => {
            arity(3)?;
            let t = n(2)?;
            match (&a[0], &a[1]) {
                (Value::Num(x), Value::Num(y)) => Value::Num(x + (y - x) * t),
                _ => Value::Vec(v(0)?.lerp(v(1)?, t)),
            }
        }
        "smoothstep" => {
            arity(3)?;
            let t = ((n(2)? - n(0)?) / (n(1)? - n(0)?)).clamp(0.0, 1.0);
            Value::Num(t * t * (3.0 - 2.0 * t))
        }
        "length" => {
            arity(1)?;
            match &a[0] {
                Value::Spline(s) => Value::Num(s.length()),
                _ => Value::Num(v(0)?.length()),
            }
        }
        "spline" => {
            if a.is_empty() || a.len() > 2 {
                return Err(Error::new(span, format!("`spline` takes a list of points and optionally `true` for a closed loop, got {} arguments", a.len()))
                    .hint("`spline([<0, 0, 0>, <1, 1, 0>, <2, 0, 0>])`, or `spline(points, true)` for a loop"));
            }
            let closed = match a.get(1) {
                None => false,
                Some(Value::Bool(b)) => *b,
                Some(v) => return Err(Error::new(span, format!("the second argument of `spline` says whether it is a closed loop: true or false, got a {}", v.type_name()))),
            };
            let Value::List(l) = &a[0] else {
                return Err(Error::new(span, format!("`spline` needs a list of points, got a {}", a[0].type_name()))
                    .hint("`spline([<0, 0, 0>, <1, 1, 0>, <2, 0, 0>])`"));
            };
            Value::Spline(Rc::new(spline_from(l, closed, span)?))
        }
        "at" | "tangent" => {
            arity(2)?;
            let Value::Spline(s) = &a[0] else {
                return Err(Error::new(span, format!("`{name}` needs a spline first, got a {}", a[0].type_name()))
                    .hint(format!("`{name}(path, 0.5)`, where `let path = spline([...])`")));
            };
            let t = n(1)?;
            Value::Vec(if name == "at" { s.at(t) } else { s.tangent(t) })
        }
        "normalize" => {
            arity(1)?;
            Value::Vec(v(0)?.normalize_or_zero())
        }
        "dot" => {
            arity(2)?;
            Value::Num(v(0)?.dot(v(1)?))
        }
        "cross" => {
            arity(2)?;
            Value::Vec(v(0)?.cross(v(1)?))
        }
        "vec" | "rgb" => {
            arity(3)?;
            Value::Vec(DVec3::new(n(0)?, n(1)?, n(2)?))
        }
        "hsv" => {
            arity(3)?;
            Value::Vec(hsv_to_rgb(n(0)?, n(1)?, n(2)?))
        }
        "rand" => {
            let seed = if a.is_empty() { 0.0 } else { n(0)? };
            let salt = if a.len() > 1 { n(1)? } else { 0.0 };
            if a.len() > 2 {
                return Err(Error::new(span, "`rand` takes up to 2 arguments: rand(seed, salt)"));
            }
            Value::Num(hash01(seed, salt))
        }
        "noise" => {
            arity(1)?;
            match &a[0] {
                Value::Vec(p) => Value::Num(crate::func::noise(*p).0),
                _ => return Err(Error::new(span, "`noise` takes a point <x, y, z>").hint("e.g. `noise(p * 4)`")),
            }
        }
        "image" | "image_alpha" => {
            arity(3)?;
            let Value::Str(file) = &a[0] else {
                return Err(Error::new(span, format!("`{name}` takes a file name first")).hint(format!("e.g. `{name}(\"wood.png\", p.x, p.z)`")));
            };
            let t = super::lower::load_texture(file, span)?;
            let (u, v) = match (&a[1], &a[2]) {
                (Value::Num(u), Value::Num(v)) => (*u, *v),
                _ => return Err(Error::new(span, format!("`{name}` takes a file name and two numbers u, v")).hint(format!("e.g. `{name}(\"wood.png\", p.x, p.z)`"))),
            };
            if name == "image_alpha" {
                Value::Num(t.0.sample(3, u, v).0)
            } else {
                Value::Vec(DVec3::new(t.0.sample(0, u, v).0, t.0.sample(1, u, v).0, t.0.sample(2, u, v).0))
            }
        }
        "cell" | "worley" | "worley_edge" | "worley_id" => {
            arity(1)?;
            match &a[0] {
                Value::Vec(p) => Value::Num(crate::func::cellular(trace::cellular_kind(name), *p).0),
                _ => return Err(Error::new(span, format!("`{name}` takes a point <x, y, z>")).hint(format!("e.g. `{name}(p * 4)`"))),
            }
        }
        "fbm" => {
            arity(2)?;
            match &a[0] {
                Value::Vec(p) => Value::Num(trace::fbm_const(*p, trace::octaves(&a[1], span)?)),
                _ => return Err(Error::new(span, "`fbm` takes a point <x, y, z> and a number of octaves").hint("e.g. `fbm(p * 2, 5)`")),
            }
        }
        "select" => {
            arity(3)?;
            if truthy(&a[0], span)? { a[1].clone() } else { a[2].clone() }
        }
        "step" => {
            arity(2)?;
            let (edge, x) = (&a[0], &a[1]);
            match (edge, x) {
                (Value::Num(e), Value::Num(x)) => Value::Num((e <= x) as u8 as f64),
                _ => {
                    let (e, x) = (v(0)?, v(1)?);
                    Value::Vec(DVec3::new((e.x <= x.x) as u8 as f64, (e.y <= x.y) as u8 as f64, (e.z <= x.z) as u8 as f64))
                }
            }
        }
        "len" => {
            arity(1)?;
            match &a[0] {
                Value::List(l) => Value::Num(l.len() as f64),
                Value::Str(s) => Value::Num(s.chars().count() as f64),
                other => return Err(Error::new(span, format!("`len` needs a list, got a {}", other.type_name()))),
            }
        }
        "checker" => {
            if a.len() != 2 && a.len() != 3 {
                return Err(Error::new(span, "`checker` takes (color_a, color_b) or (color_a, color_b, size)"));
            }
            let size = if a.len() == 3 { n(2)? } else { 1.0 };
            let mk = |key: &str, value: Value| Item { key: key.into(), value, span };
            Value::Block(Rc::new(Block {
                kind: "checker".into(),
                items: Items::new(vec![mk("a", Value::Vec(v(0)?)), mk("b", Value::Vec(v(1)?)), mk("size", Value::Num(size))]),
                span,
            }))
        }
        _ => {
            let mut e = Error::new(span, format!("unknown function `{name}`"));
            if let Some(s) = suggest(name, BUILTIN_FUNCS.iter().copied()) {
                e = e.hint(format!("did you mean `{s}`?"));
            }
            return Err(e);
        }
    })
}
