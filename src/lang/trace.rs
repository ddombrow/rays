//! Turning ordinary `fn`s into runtime functions, Zig-comptime style.
//!
//! To compile `fn f(p) = ...` for the renderer, the evaluator calls it with
//! a *symbolic* point: `p` is `Value::SymVec` (or `x, y, z` are `Value::Sym`).
//! Arithmetic and built-ins on symbolic values append instructions to a
//! tape instead of computing; everything else (constants, captured
//! variables, other calls, `rand`, lists) runs at compile time as usual and
//! is folded in. The result is a `func::Func` over (x, y, z).

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use super::ast::BinOp;
use super::error::{Error, Span};
use super::eval::{Evaluator, Func, Value};
use crate::func::{self, Op};

#[derive(Default)]
struct Tape {
    ops: Vec<Op>,
    /// The images `Op::Image` reads.
    textures: Vec<crate::texture::TexRef>,
    /// Hash-consing: identical instructions are shared.
    memo: HashMap<String, u32>,
}

thread_local! {
    static TAPE: RefCell<Option<Tape>> = const { RefCell::new(None) };
}

/// Append `op`, folding it to a constant when all its arguments are.
fn push(op: Op) -> u32 {
    TAPE.with(|t| {
        let mut t = t.borrow_mut();
        let t = t.as_mut().expect("symbolic values only exist while tracing");
        let args = op.args();
        let mut op = op;
        if !matches!(op, Op::X | Op::Y | Op::Z | Op::Const(_)) {
            let consts: Option<Vec<f64>> = args
                .iter()
                .map(|&a| match t.ops[a as usize] {
                    Op::Const(c) => Some(c),
                    _ => None,
                })
                .collect();
            if let Some(vals) = consts {
                let local = op.map_args(|a| args.iter().position(|&x| x == a).unwrap() as u32);
                op = Op::Const(func::apply(&local, &vals, [0.0; 3], &t.textures));
            }
        }
        let key = format!("{op:?}");
        if let Some(&i) = t.memo.get(&key) {
            return i;
        }
        t.ops.push(op);
        let i = t.ops.len() as u32 - 1;
        t.memo.insert(key, i);
        i
    })
}

fn konst(c: f64) -> u32 {
    push(Op::Const(c))
}

fn as_const(i: u32) -> Option<f64> {
    TAPE.with(|t| match t.borrow().as_ref()?.ops[i as usize] {
        Op::Const(c) => Some(c),
        _ => None,
    })
}

pub fn is_sym(v: &Value) -> bool {
    matches!(v, Value::Sym(_) | Value::SymVec(_) | Value::SymBool(_))
}

/// A condition as one instruction (nonzero = true).
fn cond(v: &Value, span: Span, what: &str) -> Result<u32, Error> {
    match v {
        Value::Bool(b) => Ok(konst(*b as u8 as f64)),
        Value::SymBool(c) | Value::Sym(c) => Ok(*c),
        // like `if` at compile time: a number counts as true when nonzero
        Value::Num(n) => Ok(konst(*n)),
        other => Err(Error::new(span, format!("{what} must be a bool, got a {}", other.type_name()))
            .hint("compare something: `p.y > 0`")),
    }
}

/// A 0/1 instruction as a bool value.
fn boolean(c: u32) -> Value {
    match as_const(c) {
        Some(v) => Value::Bool(v != 0.0),
        None => Value::SymBool(c),
    }
}

/// A value as scalar instructions: 1 for a number, 3 for a vector.
fn comps(v: &Value, span: Span, what: &str) -> Result<Vec<u32>, Error> {
    Ok(match v {
        Value::Num(n) => vec![konst(*n)],
        Value::Vec(v) => vec![konst(v.x), konst(v.y), konst(v.z)],
        Value::Sym(s) => vec![*s],
        Value::SymVec(s) => s.to_vec(),
        other => {
            return Err(Error::new(span, format!("{what} must be a number or vector, got a {}", other.type_name()))
                .hint("inside a runtime function (one that depends on the point), only numbers and vectors can mix with the point"))
        }
    })
}

/// Back to a value, as a plain number/vector when it folded to constants.
fn value(c: &[u32]) -> Value {
    let consts: Option<Vec<f64>> = c.iter().map(|&i| as_const(i)).collect();
    match (c.len(), consts) {
        (1, Some(v)) => Value::Num(v[0]),
        (1, None) => Value::Sym(c[0]),
        (_, Some(v)) => Value::Vec(glam::DVec3::new(v[0], v[1], v[2])),
        (_, None) => Value::SymVec([c[0], c[1], c[2]]),
    }
}

/// Apply `f` component-wise, broadcasting numbers over vectors.
fn zip(args: &[Vec<u32>], span: Span, name: &str, f: impl Fn(&[u32]) -> u32) -> Result<Vec<u32>, Error> {
    let n = args.iter().map(|a| a.len()).max().unwrap_or(1);
    if args.iter().any(|a| a.len() != 1 && a.len() != n) {
        return Err(Error::new(span, format!("`{name}` got vectors of different sizes")));
    }
    Ok((0..n)
        .map(|i| {
            let picked: Vec<u32> = args.iter().map(|a| if a.len() == 1 { a[0] } else { a[i] }).collect();
            f(&picked)
        })
        .collect())
}

fn scalar(v: &Value, span: Span, what: &str) -> Result<u32, Error> {
    let c = comps(v, span, what)?;
    if c.len() != 1 {
        return Err(Error::new(span, format!("{what} must be a number, got a vector")));
    }
    Ok(c[0])
}

fn add(a: u32, b: u32) -> u32 {
    push(Op::Add(a, b))
}
fn sub(a: u32, b: u32) -> u32 {
    push(Op::Sub(a, b))
}
fn mul(a: u32, b: u32) -> u32 {
    push(Op::Mul(a, b))
}

fn dot(a: &[u32], b: &[u32]) -> u32 {
    let mut s = mul(a[0], b[0]);
    for i in 1..a.len().min(b.len()) {
        s = add(s, mul(a[i], b[i]));
    }
    s
}

pub fn binary(op: BinOp, x: &Value, y: &Value, span: Span) -> Result<Value, Error> {
    let what = "an operand";
    if let BinOp::And | BinOp::Or = op {
        let (p, q) = (cond(x, span, "each side of `&&` and `||`")?, cond(y, span, "each side of `&&` and `||`")?);
        let (one, zero) = (konst(1.0), konst(0.0));
        let q01 = push(Op::Select(q, one, zero));
        return Ok(boolean(if op == BinOp::And { push(Op::Select(p, q01, zero)) } else { push(Op::Select(p, one, q01)) }));
    }
    let is_bool = |v: &Value| matches!(v, Value::Bool(_) | Value::SymBool(_));
    if is_bool(x) || is_bool(y) {
        if matches!(op, BinOp::Eq | BinOp::Ne) && is_bool(x) && is_bool(y) {
            let e = push(Op::Eq(cond(x, span, what)?, cond(y, span, what)?));
            return Ok(boolean(if op == BinOp::Eq { e } else { push(Op::Select(e, konst(0.0), konst(1.0))) }));
        }
        return Err(Error::new(span, format!("cannot apply {op:?} to a {} and a {}", x.type_name(), y.type_name()))
            .hint("to turn a comparison into a number, use select(condition, 1, 0) or step(edge, x)"));
    }
    let (a, b) = (comps(x, span, what)?, comps(y, span, what)?);
    let arith = |f: fn(u32, u32) -> Op| zip(&[a.clone(), b.clone()], span, "this operator", |v| push(f(v[0], v[1])));
    let compare = |f: fn(u32, u32) -> Op, swap: bool| -> Result<Vec<u32>, Error> {
        if a.len() != 1 || b.len() != 1 {
            return Err(Error::new(span, "only numbers can be compared, not vectors"));
        }
        let (p, q) = if swap { (b[0], a[0]) } else { (a[0], b[0]) };
        Ok(vec![push(f(p, q))])
    };
    let compared = matches!(op, BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge | BinOp::Eq | BinOp::Ne);
    let out = match op {
        BinOp::Add => arith(Op::Add)?,
        BinOp::Sub => arith(Op::Sub)?,
        BinOp::Mul => arith(Op::Mul)?,
        BinOp::Div => arith(Op::Div)?,
        BinOp::Rem => arith(Op::Rem)?,
        BinOp::Lt => compare(Op::Lt, false)?,
        BinOp::Gt => compare(Op::Lt, true)?,
        BinOp::Le => compare(Op::Le, false)?,
        BinOp::Ge => compare(Op::Le, true)?,
        BinOp::Eq => compare(Op::Eq, false)?,
        BinOp::Ne => {
            let e = compare(Op::Eq, false)?[0];
            vec![push(Op::Select(e, konst(0.0), konst(1.0)))]
        }
        BinOp::And | BinOp::Or => unreachable!(),
    };
    Ok(if compared { boolean(out[0]) } else { value(&out) })
}

pub fn neg(x: &Value, span: Span) -> Result<Value, Error> {
    let c = comps(x, span, "the operand of `-`")?;
    Ok(value(&c.iter().map(|&i| push(Op::Neg(i))).collect::<Vec<_>>()))
}

pub fn not(x: &Value, span: Span) -> Result<Value, Error> {
    let c = cond(x, span, "the operand of `!`")?;
    Ok(boolean(push(Op::Select(c, konst(0.0), konst(1.0)))))
}

pub fn component(x: &Value, i: usize) -> Option<Value> {
    match x {
        Value::SymVec(c) => Some(value(&[c[i]])),
        _ => None,
    }
}

pub fn vec3(parts: [&Value; 3], spans: [Span; 3]) -> Result<Value, Error> {
    let mut c = Vec::with_capacity(3);
    for (v, s) in parts.iter().zip(spans) {
        c.push(scalar(v, s, "a vector component")?);
    }
    Ok(value(&c))
}

/// Octave offsets so that fbm's layers don't all vanish at the origin.
const FBM_SHIFT: [f64; 3] = [17.31, 5.97, 9.13];

/// `fbm(p, octaves)` at compile time, matching the traced version.
pub fn fbm_const(p: glam::DVec3, octaves: u32) -> f64 {
    let (mut sum, mut norm, mut amp, mut freq) = (0.0, 0.0, 1.0, 1.0);
    for i in 0..octaves {
        let shift = glam::DVec3::from_array(FBM_SHIFT) * i as f64;
        sum += amp * func::noise(p * freq + shift).0;
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    sum / norm
}

pub fn octaves(v: &Value, span: Span) -> Result<u32, Error> {
    match v {
        Value::Num(n) if (1.0..=12.0).contains(n) && n.fract() == 0.0 => Ok(*n as u32),
        Value::Num(n) => Err(Error::new(span, format!("`fbm` octaves must be a whole number from 1 to 12, got {n}"))),
        other => Err(Error::new(span, format!("`fbm` octaves must be a fixed number, got a {}", other.type_name()))
            .hint("the number of octaves can't depend on the point")),
    }
}

/// Built-in functions with at least one symbolic argument.
pub fn builtin(name: &str, a: &[Value], span: Span) -> Result<Value, Error> {
    let arity = |n: usize| -> Result<(), Error> {
        if a.len() == n { Ok(()) } else { Err(Error::new(span, format!("`{name}` takes {n} argument(s), got {}", a.len()))) }
    };
    let arg = |i: usize| comps(&a[i], span, &format!("argument {} of `{name}`", i + 1));
    let vec_arg = |i: usize| -> Result<Vec<u32>, Error> {
        let c = arg(i)?;
        Ok(if c.len() == 1 { vec![c[0]; 3] } else { c })
    };
    let map1 = |f: fn(u32) -> Op| -> Result<Vec<u32>, Error> {
        arity(1)?;
        Ok(arg(0)?.iter().map(|&i| push(f(i))).collect())
    };
    let map2 = |f: fn(u32, u32) -> Op| -> Result<Vec<u32>, Error> {
        arity(2)?;
        zip(&[arg(0)?, arg(1)?], span, name, |v| push(f(v[0], v[1])))
    };
    let out: Vec<u32> = match name {
        "sin" => map1(Op::Sin)?,
        "cos" => map1(Op::Cos)?,
        "tan" => map1(Op::Tan)?,
        "asin" => map1(Op::Asin)?,
        "acos" => map1(Op::Acos)?,
        "atan" => map1(Op::Atan)?,
        "sqrt" => map1(Op::Sqrt)?,
        "abs" => map1(Op::Abs)?,
        "floor" => map1(Op::Floor)?,
        "ceil" => map1(Op::Ceil)?,
        "round" => map1(Op::Round)?,
        "exp" => map1(Op::Exp)?,
        "ln" => map1(Op::Ln)?,
        "radians" | "degrees" => {
            arity(1)?;
            let k = konst(if name == "radians" { std::f64::consts::PI / 180.0 } else { 180.0 / std::f64::consts::PI });
            arg(0)?.iter().map(|&i| mul(i, k)).collect()
        }
        "atan2" => map2(Op::Atan2)?,
        "pow" => {
            arity(2)?;
            let (base, e) = (arg(0)?, arg(1)?);
            zip(&[base, e], span, name, |v| match as_const(v[1]) {
                Some(n) if n.fract() == 0.0 && n.abs() <= 64.0 => push(Op::Powi(v[0], n as i32)),
                _ => push(Op::Pow(v[0], v[1])),
            })?
        }
        "min" | "max" => {
            if a.is_empty() {
                return Err(Error::new(span, format!("`{name}` needs at least one argument")));
            }
            let all: Vec<Vec<u32>> = (0..a.len()).map(arg).collect::<Result<_, _>>()?;
            let f = if name == "min" { Op::Min } else { Op::Max };
            zip(&all, span, name, |v| v[1..].iter().fold(v[0], |acc, &x| push(f(acc, x))))?
        }
        "clamp" => {
            arity(3)?;
            if let (Some(lo), Some(hi)) = (as_scalar_const(&a[1]), as_scalar_const(&a[2]))
                && lo > hi
            {
                return Err(Error::new(span, format!("`clamp` needs its low limit below its high limit, got {lo} and {hi}"))
                    .hint("the order is clamp(x, low, high)"));
            }
            zip(&[arg(0)?, arg(1)?, arg(2)?], span, name, |v| push(Op::Min(push(Op::Max(v[0], v[1])), v[2])))?
        }
        "mix" => {
            arity(3)?;
            zip(&[arg(0)?, arg(1)?, arg(2)?], span, name, |v| add(v[0], mul(sub(v[1], v[0]), v[2])))?
        }
        "smoothstep" => {
            arity(3)?;
            zip(&[arg(0)?, arg(1)?, arg(2)?], span, name, |v| {
                let t = push(Op::Div(sub(v[2], v[0]), sub(v[1], v[0])));
                let t = push(Op::Min(push(Op::Max(t, konst(0.0))), konst(1.0)));
                mul(mul(t, t), sub(konst(3.0), mul(konst(2.0), t)))
            })?
        }
        "step" => {
            arity(2)?;
            zip(&[arg(0)?, arg(1)?], span, name, |v| push(Op::Le(v[0], v[1])))?
        }
        "select" => {
            arity(3)?;
            let c = cond(&a[0], span, "the condition of `select`")?;
            zip(&[arg(1)?, arg(2)?], span, name, |v| push(Op::Select(c, v[0], v[1])))?
        }
        "length" => {
            arity(1)?;
            let v = vec_arg(0)?;
            vec![push(Op::Sqrt(dot(&v, &v)))]
        }
        "normalize" => {
            arity(1)?;
            let v = vec_arg(0)?;
            let len = push(Op::Sqrt(dot(&v, &v)));
            v.iter().map(|&c| push(Op::Div(c, len))).collect()
        }
        "dot" => {
            arity(2)?;
            vec![dot(&vec_arg(0)?, &vec_arg(1)?)]
        }
        "cross" => {
            arity(2)?;
            let (u, v) = (vec_arg(0)?, vec_arg(1)?);
            let c = |i: usize, j: usize| sub(mul(u[i], v[j]), mul(u[j], v[i]));
            vec![c(1, 2), c(2, 0), c(0, 1)]
        }
        "vec" | "rgb" => {
            arity(3)?;
            vec![scalar(&a[0], span, "x")?, scalar(&a[1], span, "y")?, scalar(&a[2], span, "z")?]
        }
        "noise" => {
            arity(1)?;
            let p = point_arg(&a[0], span, name)?;
            vec![push(Op::Noise(p[0], p[1], p[2]))]
        }
        "image" | "image_alpha" => {
            arity(3)?;
            let Value::Str(file) = &a[0] else {
                return Err(Error::new(span, format!("`{name}` takes a file name first: {name}(\"wood.png\", u, v)")));
            };
            let t = texture_index(super::lower::load_texture(file, span)?, span)?;
            let (u, v) = (scalar(&a[1], span, "u")?, scalar(&a[2], span, "v")?);
            if name == "image" {
                return Ok(value(&[0u8, 1, 2].map(|ch| push(Op::Image(t, ch, u, v)))));
            }
            vec![push(Op::Image(t, 3, u, v))]
        }
        "cell" | "worley" | "worley_edge" | "worley_id" => {
            arity(1)?;
            let p = point_arg(&a[0], span, name)?;
            vec![push(Op::Cellular(cellular_kind(name), p[0], p[1], p[2]))]
        }
        "fbm" => {
            arity(2)?;
            let p = point_arg(&a[0], span, name)?;
            let n = octaves(&a[1], span)?;
            let (mut sum, mut norm, mut amp, mut freq) = (konst(0.0), 0.0, 1.0, 1.0);
            for i in 0..n {
                let q: Vec<u32> = (0..3).map(|k| add(mul(p[k], konst(freq)), konst(FBM_SHIFT[k] * i as f64))).collect();
                sum = add(sum, mul(konst(amp), push(Op::Noise(q[0], q[1], q[2]))));
                norm += amp;
                amp *= 0.5;
                freq *= 2.0;
            }
            vec![mul(sum, konst(1.0 / norm))]
        }
        _ => {
            return Err(Error::new(span, format!("`{name}` can't take a value that depends on the point"))
                .hint("runtime functions can use arithmetic, comparisons, the math functions, mix, clamp, smoothstep, step, select, noise, fbm, the cell patterns and image"))
        }
    };
    Ok(value(&out))
}

/// The cell pattern a built-in's name stands for.
pub fn cellular_kind(name: &str) -> crate::func::Cellular {
    use crate::func::Cellular::*;
    match name {
        "cell" => Cell,
        "worley" => Worley,
        "worley_edge" => WorleyEdge,
        _ => WorleyId,
    }
}

fn as_scalar_const(v: &Value) -> Option<f64> {
    match v {
        Value::Num(n) => Some(*n),
        _ => None,
    }
}

fn point_arg(v: &Value, span: Span, name: &str) -> Result<Vec<u32>, Error> {
    let c = comps(v, span, &format!("the argument of `{name}`"))?;
    if c.len() != 3 {
        return Err(Error::new(span, format!("`{name}` takes a point <x, y, z>, got a number")).hint(format!("e.g. `{name}(p * 4)`")));
    }
    Ok(c)
}

/// What a runtime function must return.
#[derive(Clone, Copy, PartialEq)]
pub enum Returns {
    Number,
    Color,
}

/// Compile `f` into a runtime function of the point.
pub fn compile(f: &Rc<Func>, span: Span, returns: Returns, what: &str) -> Result<func::Func, Error> {
    struct Reset(Option<Tape>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TAPE.with(|t| *t.borrow_mut() = self.0.take());
        }
    }
    let prev = TAPE.with(|t| t.borrow_mut().replace(Tape::default()));
    let _reset = Reset(prev);

    let (x, y, z) = (push(Op::X), push(Op::Y), push(Op::Z));
    let args = match f.params.len() {
        1 => vec![Value::SymVec([x, y, z])],
        3 => vec![Value::Sym(x), Value::Sym(y), Value::Sym(z)],
        n => {
            return Err(Error::new(span, format!("`{}` takes {n} argument(s), but {what} needs a function of the point", f.name))
                .hint(format!("write it as `fn {}(p) = ...` (p is a vector) or `fn {}(x, y, z) = ...`", f.name, f.name)))
        }
    };
    let result = Evaluator::new().call(f, args, span)?;
    let outputs = match (returns, &result) {
        (Returns::Number, Value::Num(_) | Value::Sym(_)) => comps(&result, span, what)?,
        (Returns::Color, Value::Vec(_) | Value::SymVec(_)) => comps(&result, span, what)?,
        (Returns::Color, Value::Num(_) | Value::Sym(_)) => vec![comps(&result, span, what)?[0]; 3],
        (Returns::Number, _) => {
            return Err(Error::new(span, format!("{what} must return a number, but `{}` returns a {}", f.name, result.type_name())))
        }
        (Returns::Color, _) => {
            return Err(Error::new(span, format!("{what} must return a color, but `{}` returns a {}", f.name, result.type_name())))
        }
    };
    let (ops, textures) = TAPE.with(|t| {
        let t = t.borrow();
        let t = t.as_ref().unwrap();
        (t.ops.clone(), t.textures.clone())
    });
    let mut f = compact(&ops, &outputs);
    f.textures = textures;
    Ok(f)
}

/// The tape's index for texture `t`, adding it if it's new.
fn texture_index(t: crate::texture::TexRef, span: Span) -> Result<u16, Error> {
    TAPE.with(|tape| {
        let mut tape = tape.borrow_mut();
        let tape = tape.as_mut().expect("tracing");
        if let Some(i) = tape.textures.iter().position(|x| *x == t) {
            return Ok(i as u16);
        }
        if tape.textures.len() >= 255 {
            return Err(Error::new(span, "a function can read at most 255 different images"));
        }
        tape.textures.push(t);
        Ok(tape.textures.len() as u16 - 1)
    })
}

/// Drop instructions the outputs don't use, and renumber.
fn compact(ops: &[Op], outputs: &[u32]) -> func::Func {
    let mut live = vec![false; ops.len()];
    for &o in outputs {
        live[o as usize] = true;
    }
    for i in (0..ops.len()).rev() {
        if live[i] {
            for a in ops[i].args() {
                live[a as usize] = true;
            }
        }
    }
    let mut new_index = vec![u32::MAX; ops.len()];
    let mut out = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if live[i] {
            new_index[i] = out.len() as u32;
            out.push(op.map_args(|a| new_index[a as usize]));
        }
    }
    func::Func { ops: out, outputs: outputs.iter().map(|&o| new_index[o as usize]).collect(), textures: Vec::new() }
}
