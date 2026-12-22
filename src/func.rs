//! Runtime functions: small programs over a point `(x, y, z)` that the
//! renderer evaluates per sample — isosurface fields and procedural colors.
//!
//! A `Func` is a straight-line tape of `Op`s (SSA: each op's result is its
//! index). The language builds tapes by tracing an ordinary `fn` with a
//! symbolic point (see `lang::eval`): everything that doesn't depend on the
//! point is folded away at compile time, the rest ends up here.
//!
//! The same tape is evaluated over three number types:
//! - `f64` for values,
//! - `Dual` (value + gradient) for exact surface normals,
//! - `Interval` for guaranteed bounds over a box, which is what lets the
//!   ray tracer skip empty space without missing thin features.

// `!(a < b)` is used on purpose: unlike `a >= b` it is true for NaN, which
// for intervals is the safe answer ("can't rule it out").
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::texture::{TexRef, Texture};
use smallvec::SmallVec;

/// One instruction. Arguments are indices of earlier instructions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    Const(f64),
    X,
    Y,
    Z,
    Add(u32, u32),
    Sub(u32, u32),
    Mul(u32, u32),
    Div(u32, u32),
    /// Euclidean remainder (always ≥ 0 for a positive divisor).
    Rem(u32, u32),
    Pow(u32, u32),
    Powi(u32, i32),
    Atan2(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    /// 1 if a < b, else 0.
    Lt(u32, u32),
    /// 1 if a <= b, else 0.
    Le(u32, u32),
    /// 1 if a == b, else 0.
    Eq(u32, u32),
    /// b if a != 0, else c.
    Select(u32, u32, u32),
    Neg(u32),
    Sin(u32),
    Cos(u32),
    Tan(u32),
    Asin(u32),
    Acos(u32),
    Atan(u32),
    Sqrt(u32),
    Abs(u32),
    Floor(u32),
    Ceil(u32),
    Round(u32),
    Exp(u32),
    Ln(u32),
    /// Cycles' signed Perlin noise (about [-1, 1]) at (a, b, c).
    Noise(u32, u32, u32),
    /// A cell pattern at (a, b, c): Cycles' White Noise on the unit cell, or
    /// its Voronoi texture.
    Cellular(Cellular, u32, u32, u32),
    /// Channel `ch` (0..4: r, g, b, a) of texture `tex` (an index into
    /// `Func::textures`) at (u, v): Cycles' Image Texture, Linear, Repeat.
    Image(u16, u8, u32, u32),
}

/// The cell patterns, each a port of a Cycles texture so exports match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Cellular {
    /// A random number in [0, 1] per unit cube (`floor` of the point):
    /// White Noise of the floored point.
    Cell,
    /// Distance to the nearest of points scattered one per unit cube:
    /// Voronoi F1, Euclidean, randomness 1.
    Worley,
    /// Distance to the nearest border between those points' cells:
    /// Voronoi "distance to edge".
    WorleyEdge,
    /// A random number in [0, 1] per Voronoi cell: the red of its color.
    WorleyId,
}

impl Op {
    /// Argument indices.
    pub fn args(&self) -> SmallVec<[u32; 3]> {
        use Op::*;
        match *self {
            Const(_) | X | Y | Z => SmallVec::new(),
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Rem(a, b) | Pow(a, b) | Atan2(a, b) | Min(a, b)
            | Max(a, b) | Lt(a, b) | Le(a, b) | Eq(a, b) => SmallVec::from_slice(&[a, b]),
            Select(a, b, c) | Noise(a, b, c) | Cellular(_, a, b, c) => SmallVec::from_slice(&[a, b, c]),
            Image(_, _, a, b) => SmallVec::from_slice(&[a, b]),
            Powi(a, _) | Neg(a) | Sin(a) | Cos(a) | Tan(a) | Asin(a) | Acos(a) | Atan(a) | Sqrt(a) | Abs(a)
            | Floor(a) | Ceil(a) | Round(a) | Exp(a) | Ln(a) => SmallVec::from_slice(&[a]),
        }
    }

    /// The same op with its arguments renumbered.
    pub fn map_args(&self, f: impl Fn(u32) -> u32) -> Op {
        use Op::*;
        match *self {
            Const(_) | X | Y | Z => *self,
            Add(a, b) => Add(f(a), f(b)),
            Sub(a, b) => Sub(f(a), f(b)),
            Mul(a, b) => Mul(f(a), f(b)),
            Div(a, b) => Div(f(a), f(b)),
            Rem(a, b) => Rem(f(a), f(b)),
            Pow(a, b) => Pow(f(a), f(b)),
            Atan2(a, b) => Atan2(f(a), f(b)),
            Min(a, b) => Min(f(a), f(b)),
            Max(a, b) => Max(f(a), f(b)),
            Lt(a, b) => Lt(f(a), f(b)),
            Le(a, b) => Le(f(a), f(b)),
            Eq(a, b) => Eq(f(a), f(b)),
            Select(a, b, c) => Select(f(a), f(b), f(c)),
            Noise(a, b, c) => Noise(f(a), f(b), f(c)),
            Cellular(k, a, b, c) => Cellular(k, f(a), f(b), f(c)),
            Image(t, ch, a, b) => Image(t, ch, f(a), f(b)),
            Powi(a, n) => Powi(f(a), n),
            Neg(a) => Neg(f(a)),
            Sin(a) => Sin(f(a)),
            Cos(a) => Cos(f(a)),
            Tan(a) => Tan(f(a)),
            Asin(a) => Asin(f(a)),
            Acos(a) => Acos(f(a)),
            Atan(a) => Atan(f(a)),
            Sqrt(a) => Sqrt(f(a)),
            Abs(a) => Abs(f(a)),
            Floor(a) => Floor(f(a)),
            Ceil(a) => Ceil(f(a)),
            Round(a) => Round(f(a)),
            Exp(a) => Exp(f(a)),
            Ln(a) => Ln(f(a)),
        }
    }
}

/// A compiled runtime function with one or more outputs (1 for a field,
/// 3 for a color).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Func {
    pub ops: Vec<Op>,
    pub outputs: Vec<u32>,
    /// The images `Op::Image` reads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub textures: Vec<TexRef>,
}

/// Numbers a tape can be evaluated over.
pub trait Arith: Copy {
    fn konst(c: f64) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn div(self, o: Self) -> Self;
    fn rem(self, o: Self) -> Self;
    fn pow(self, o: Self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn min(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    fn lt(self, o: Self) -> Self;
    fn le(self, o: Self) -> Self;
    fn eq(self, o: Self) -> Self;
    fn select(self, a: Self, b: Self) -> Self;
    fn neg(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn noise(x: Self, y: Self, z: Self) -> Self;
    fn cellular(kind: Cellular, x: Self, y: Self, z: Self) -> Self;
    fn image(t: &Texture, ch: usize, u: Self, v: Self) -> Self;
}

/// Apply one op to already-computed registers.
#[inline]
pub fn apply<T: Arith>(op: &Op, r: &[T], p: [T; 3], textures: &[TexRef]) -> T {
    use Op::*;
    let g = |i: u32| r[i as usize];
    match *op {
        Const(c) => T::konst(c),
        X => p[0],
        Y => p[1],
        Z => p[2],
        Add(a, b) => g(a).add(g(b)),
        Sub(a, b) => g(a).sub(g(b)),
        Mul(a, b) => g(a).mul(g(b)),
        Div(a, b) => g(a).div(g(b)),
        Rem(a, b) => g(a).rem(g(b)),
        Pow(a, b) => g(a).pow(g(b)),
        Powi(a, n) => g(a).powi(n),
        Atan2(a, b) => g(a).atan2(g(b)),
        Min(a, b) => g(a).min(g(b)),
        Max(a, b) => g(a).max(g(b)),
        Lt(a, b) => g(a).lt(g(b)),
        Le(a, b) => g(a).le(g(b)),
        Eq(a, b) => g(a).eq(g(b)),
        Select(c, a, b) => g(c).select(g(a), g(b)),
        Neg(a) => g(a).neg(),
        Sin(a) => g(a).sin(),
        Cos(a) => g(a).cos(),
        Tan(a) => g(a).tan(),
        Asin(a) => g(a).asin(),
        Acos(a) => g(a).acos(),
        Atan(a) => g(a).atan(),
        Sqrt(a) => g(a).sqrt(),
        Abs(a) => g(a).abs(),
        Floor(a) => g(a).floor(),
        Ceil(a) => g(a).ceil(),
        Round(a) => g(a).round(),
        Exp(a) => g(a).exp(),
        Ln(a) => g(a).ln(),
        Noise(a, b, c) => T::noise(g(a), g(b), g(c)),
        Cellular(k, a, b, c) => T::cellular(k, g(a), g(b), g(c)),
        Image(t, ch, u, v) => match textures.get(t as usize) {
            Some(tex) => T::image(&tex.0, ch as usize, g(u), g(v)),
            None => T::konst(0.0),
        },
    }
}

impl Func {
    /// Evaluate every output at `p`.
    pub fn eval_all<T: Arith>(&self, p: [T; 3], out: &mut [T]) {
        let mut r: SmallVec<[T; 256]> = SmallVec::with_capacity(self.ops.len());
        for op in &self.ops {
            let v = apply(op, &r, p, &self.textures);
            r.push(v);
        }
        for (o, &i) in out.iter_mut().zip(&self.outputs) {
            *o = r[i as usize];
        }
    }

    /// The first output.
    pub fn eval<T: Arith>(&self, p: [T; 3]) -> T {
        let mut out = [p[0]];
        self.eval_all(p, &mut out);
        out[0]
    }

    pub fn value(&self, p: DVec3) -> f64 {
        self.eval([p.x, p.y, p.z])
    }

    /// Value and gradient.
    pub fn grad(&self, p: DVec3) -> (f64, DVec3) {
        let d = self.eval([Dual::var(p.x, 0), Dual::var(p.y, 1), Dual::var(p.z, 2)]);
        (d.v, d.g)
    }

    /// Bounds of the first output over the box [lo, hi].
    pub fn bounds(&self, lo: DVec3, hi: DVec3) -> Interval {
        self.eval([Interval::new(lo.x, hi.x), Interval::new(lo.y, hi.y), Interval::new(lo.z, hi.z)])
    }

    pub fn color(&self, p: DVec3) -> DVec3 {
        let mut out = [0.0; 3];
        self.eval_all([p.x, p.y, p.z], &mut out);
        DVec3::from_array(out)
    }
}

// ---------------------------------------------------------------- f64

impl Arith for f64 {
    fn konst(c: f64) -> Self {
        c
    }
    fn add(self, o: Self) -> Self {
        self + o
    }
    fn sub(self, o: Self) -> Self {
        self - o
    }
    fn mul(self, o: Self) -> Self {
        self * o
    }
    fn div(self, o: Self) -> Self {
        self / o
    }
    fn rem(self, o: Self) -> Self {
        self.rem_euclid(o)
    }
    fn pow(self, o: Self) -> Self {
        self.powf(o)
    }
    fn powi(self, n: i32) -> Self {
        f64::powi(self, n)
    }
    fn atan2(self, x: Self) -> Self {
        f64::atan2(self, x)
    }
    fn min(self, o: Self) -> Self {
        f64::min(self, o)
    }
    fn max(self, o: Self) -> Self {
        f64::max(self, o)
    }
    fn lt(self, o: Self) -> Self {
        (self < o) as u8 as f64
    }
    fn le(self, o: Self) -> Self {
        (self <= o) as u8 as f64
    }
    fn eq(self, o: Self) -> Self {
        (self == o) as u8 as f64
    }
    fn select(self, a: Self, b: Self) -> Self {
        if self != 0.0 { a } else { b }
    }
    fn neg(self) -> Self {
        -self
    }
    fn sin(self) -> Self {
        f64::sin(self)
    }
    fn cos(self) -> Self {
        f64::cos(self)
    }
    fn tan(self) -> Self {
        f64::tan(self)
    }
    fn asin(self) -> Self {
        f64::asin(self)
    }
    fn acos(self) -> Self {
        f64::acos(self)
    }
    fn atan(self) -> Self {
        f64::atan(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn floor(self) -> Self {
        f64::floor(self)
    }
    fn ceil(self) -> Self {
        f64::ceil(self)
    }
    fn round(self) -> Self {
        f64::round(self)
    }
    fn exp(self) -> Self {
        f64::exp(self)
    }
    fn ln(self) -> Self {
        f64::ln(self)
    }
    fn noise(x: Self, y: Self, z: Self) -> Self {
        noise(DVec3::new(x, y, z)).0
    }
    fn cellular(kind: Cellular, x: Self, y: Self, z: Self) -> Self {
        cellular(kind, DVec3::new(x, y, z)).0
    }
    fn image(t: &Texture, ch: usize, u: Self, v: Self) -> Self {
        t.sample(ch, u, v).0
    }
}

// ---------------------------------------------------------------- Dual

/// A value with its gradient (forward-mode automatic differentiation).
#[derive(Debug, Clone, Copy)]
pub struct Dual {
    pub v: f64,
    pub g: DVec3,
}

impl Dual {
    pub fn var(v: f64, axis: usize) -> Dual {
        let mut g = DVec3::ZERO;
        g[axis] = 1.0;
        Dual { v, g }
    }
    fn scale(g: DVec3, dv: f64) -> DVec3 {
        DVec3::new(
            if g.x == 0.0 { 0.0 } else { g.x * dv },
            if g.y == 0.0 { 0.0 } else { g.y * dv },
            if g.z == 0.0 { 0.0 } else { g.z * dv },
        )
    }
    fn chain(self, v: f64, dv: f64) -> Dual {
        Dual { v, g: Self::scale(self.g, dv) }
    }
    fn flat(v: f64) -> Dual {
        Dual { v, g: DVec3::ZERO }
    }
}

impl Arith for Dual {
    fn konst(c: f64) -> Self {
        Dual::flat(c)
    }
    fn add(self, o: Self) -> Self {
        Dual { v: self.v + o.v, g: self.g + o.g }
    }
    fn sub(self, o: Self) -> Self {
        Dual { v: self.v - o.v, g: self.g - o.g }
    }
    fn mul(self, o: Self) -> Self {
        Dual { v: self.v * o.v, g: self.g * o.v + o.g * self.v }
    }
    fn div(self, o: Self) -> Self {
        Dual { v: self.v / o.v, g: (self.g * o.v - o.g * self.v) / (o.v * o.v) }
    }
    fn rem(self, o: Self) -> Self {
        let k = (self.v / o.v.abs()).floor();
        Dual { v: self.v.rem_euclid(o.v), g: self.g - Self::scale(o.g, k * o.v.signum()) }
    }
    fn pow(self, o: Self) -> Self {
        let v = self.v.powf(o.v);
        let da = if o.v == 0.0 { 0.0 } else { o.v * self.v.powf(o.v - 1.0) };
        let db = if self.v > 0.0 { v * self.v.ln() } else { 0.0 };
        Dual { v, g: Self::scale(self.g, da) + Self::scale(o.g, db) }
    }
    fn powi(self, n: i32) -> Self {
        let d = if n == 0 {
            0.0
        } else if n == i32::MIN {
            (n as f64) * self.v.powf(n as f64 - 1.0)
        } else {
            n as f64 * self.v.powi(n - 1)
        };
        self.chain(self.v.powi(n), d)
    }
    fn atan2(self, x: Self) -> Self {
        let r2 = self.v * self.v + x.v * x.v;
        let g = if r2 > 0.0 { (x.g * self.v * -1.0 + self.g * x.v) / r2 } else { DVec3::ZERO };
        Dual { v: self.v.atan2(x.v), g }
    }
    fn min(self, o: Self) -> Self {
        if self.v <= o.v || o.v.is_nan() { self } else { o }
    }
    fn max(self, o: Self) -> Self {
        if self.v >= o.v || o.v.is_nan() { self } else { o }
    }
    fn lt(self, o: Self) -> Self {
        Dual::flat(self.v.lt(o.v))
    }
    fn le(self, o: Self) -> Self {
        Dual::flat(self.v.le(o.v))
    }
    fn eq(self, o: Self) -> Self {
        Dual::flat(Arith::eq(self.v, o.v))
    }
    fn select(self, a: Self, b: Self) -> Self {
        if self.v != 0.0 { a } else { b }
    }
    fn neg(self) -> Self {
        Dual { v: -self.v, g: -self.g }
    }
    fn sin(self) -> Self {
        self.chain(self.v.sin(), self.v.cos())
    }
    fn cos(self) -> Self {
        self.chain(self.v.cos(), -self.v.sin())
    }
    fn tan(self) -> Self {
        let c = self.v.cos();
        self.chain(self.v.tan(), 1.0 / (c * c))
    }
    fn asin(self) -> Self {
        self.chain(self.v.asin(), 1.0 / (1.0 - self.v * self.v).sqrt())
    }
    fn acos(self) -> Self {
        self.chain(self.v.acos(), -1.0 / (1.0 - self.v * self.v).sqrt())
    }
    fn atan(self) -> Self {
        self.chain(self.v.atan(), 1.0 / (1.0 + self.v * self.v))
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.chain(s, if s > 0.0 { 0.5 / s } else { 0.0 })
    }
    fn abs(self) -> Self {
        self.chain(self.v.abs(), if self.v < 0.0 { -1.0 } else { 1.0 })
    }
    fn floor(self) -> Self {
        Dual::flat(self.v.floor())
    }
    fn ceil(self) -> Self {
        Dual::flat(self.v.ceil())
    }
    fn round(self) -> Self {
        Dual::flat(self.v.round())
    }
    fn exp(self) -> Self {
        let e = self.v.exp();
        self.chain(e, e)
    }
    fn ln(self) -> Self {
        self.chain(self.v.ln(), 1.0 / self.v)
    }
    fn noise(x: Self, y: Self, z: Self) -> Self {
        let (v, d) = noise(DVec3::new(x.v, y.v, z.v));
        Dual { v, g: x.g * d.x + y.g * d.y + z.g * d.z }
    }
    fn cellular(kind: Cellular, x: Self, y: Self, z: Self) -> Self {
        let (v, d) = cellular(kind, DVec3::new(x.v, y.v, z.v));
        Dual { v, g: x.g * d.x + y.g * d.y + z.g * d.z }
    }
    fn image(t: &Texture, ch: usize, u: Self, v: Self) -> Self {
        let (val, du, dv) = t.sample(ch, u.v, v.v);
        Dual { v: val, g: Self::scale(u.g, du) + Self::scale(v.g, dv) }
    }
}

// ---------------------------------------------------------------- Interval

/// A closed range [lo, hi] guaranteed to contain the true value (up to
/// floating-point rounding). NaN bounds mean "anything".
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

const ENTIRE: Interval = Interval { lo: f64::NEG_INFINITY, hi: f64::INFINITY };

impl Interval {
    pub fn new(a: f64, b: f64) -> Interval {
        Interval { lo: a.min(b), hi: a.max(b) }
    }
    fn point(v: f64) -> Interval {
        Interval { lo: v, hi: v }
    }
    /// Could the value be zero (or is it unknown)?
    pub fn may_be_zero(&self) -> bool {
        !(self.lo > 0.0) && !(self.hi < 0.0)
    }
    fn contains(&self, v: f64) -> bool {
        self.lo <= v && v <= self.hi
    }
    fn hull(self, o: Interval) -> Interval {
        if self.lo.is_nan() || self.hi.is_nan() || o.lo.is_nan() || o.hi.is_nan() {
            return ENTIRE;
        }
        Interval { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi) }
    }
    /// Apply a non-decreasing function.
    fn up(self, f: impl Fn(f64) -> f64) -> Interval {
        Interval { lo: f(self.lo), hi: f(self.hi) }
    }
    fn width(&self) -> f64 {
        self.hi - self.lo
    }
    /// Fix up NaN bounds to "anything".
    fn sane(self) -> Interval {
        if self.lo.is_nan() || self.hi.is_nan() { ENTIRE } else { self }
    }
}

/// sin over [lo, hi] (cos is sin shifted).
fn sin_range(x: Interval) -> Interval {
    use std::f64::consts::{FRAC_PI_2, TAU};
    if !(x.width() < TAU) {
        return Interval { lo: -1.0, hi: 1.0 };
    }
    let (a, b) = (x.lo.sin(), x.hi.sin());
    let mut r = Interval::new(a, b);
    // a peak at π/2 + 2kπ, a trough at -π/2 + 2kπ inside the range?
    let hits = |c: f64| {
        let k = ((x.lo - c) / TAU).ceil();
        c + k * TAU <= x.hi
    };
    if hits(FRAC_PI_2) {
        r.hi = 1.0;
    }
    if hits(-FRAC_PI_2) {
        r.lo = -1.0;
    }
    r
}

/// Bound on each partial derivative of `noise`, whatever the lattice
/// hashes to: the worst case is 3.75 (2 × the fade curve's steepest slope;
/// see `noise_slope_bound_covers_every_lattice`), plus a margin.
pub const NOISE_SLOPE: f64 = 4.0;
/// A bound on |noise|: Perlin noise peaks a little past 1 (see
/// `noise_bound_covers_every_lattice`).
pub const NOISE_MAX: f64 = 1.1;

impl Arith for Interval {
    fn konst(c: f64) -> Self {
        if c.is_nan() { ENTIRE } else { Interval::point(c) }
    }
    fn add(self, o: Self) -> Self {
        Interval { lo: self.lo + o.lo, hi: self.hi + o.hi }.sane()
    }
    fn sub(self, o: Self) -> Self {
        Interval { lo: self.lo - o.hi, hi: self.hi - o.lo }.sane()
    }
    fn mul(self, o: Self) -> Self {
        let p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi];
        if p.iter().any(|v| v.is_nan()) {
            return ENTIRE; // 0 × ∞
        }
        Interval { lo: p.iter().copied().fold(f64::INFINITY, f64::min), hi: p.iter().copied().fold(f64::NEG_INFINITY, f64::max) }
    }
    fn div(self, o: Self) -> Self {
        if o.contains(0.0) {
            return ENTIRE;
        }
        self.mul(Interval::new(1.0 / o.lo, 1.0 / o.hi))
    }
    fn rem(self, o: Self) -> Self {
        if o.lo == o.hi && o.lo > 0.0 && o.lo.is_finite() {
            let c = o.lo;
            if self.lo.is_finite() && self.hi.is_finite() && (self.hi - self.lo) < c * (1.0 - 1e-12) {
                let (r0, r1) = (self.lo.rem_euclid(c), self.hi.rem_euclid(c));
                if r0 <= r1 {
                    return Interval { lo: r0, hi: r1 };
                }
            }
            return Interval { lo: 0.0, hi: c };
        }
        if o.lo > 0.0 && o.hi.is_finite() { Interval { lo: 0.0, hi: o.hi } } else { ENTIRE }
    }
    fn pow(self, o: Self) -> Self {
        if self.lo > 0.0 {
            o.mul(self.ln()).exp()
        } else if self.lo >= 0.0 && o.lo > 0.0 {
            // 0^y = 0 for y > 0
            let pos = Interval { lo: self.lo.max(f64::MIN_POSITIVE), hi: self.hi.max(f64::MIN_POSITIVE) };
            let r = o.mul(pos.ln()).exp();
            Interval { lo: 0.0, hi: r.hi }
        } else {
            ENTIRE
        }
    }
    fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Interval::point(1.0);
        }
        if n < 0 {
            if n == i32::MIN {
                return ENTIRE;
            }
            return Interval::point(1.0).div(self.powi(-n));
        }
        let (a, b) = (self.lo.powi(n), self.hi.powi(n));
        if n % 2 == 1 {
            Interval { lo: a, hi: b }
        } else if self.contains(0.0) {
            Interval { lo: 0.0, hi: a.max(b) }
        } else {
            Interval::new(a, b)
        }
        .sane()
    }
    fn atan2(self, x: Self) -> Self {
        use std::f64::consts::PI;
        if x.lo > 0.0 {
            return self.div(x).atan();
        }
        Interval { lo: -PI, hi: PI }
    }
    fn min(self, o: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || o.lo.is_nan() || o.hi.is_nan() {
            return ENTIRE;
        }
        Interval { lo: self.lo.min(o.lo), hi: self.hi.min(o.hi) }
    }
    fn max(self, o: Self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() || o.lo.is_nan() || o.hi.is_nan() {
            return ENTIRE;
        }
        Interval { lo: self.lo.max(o.lo), hi: self.hi.max(o.hi) }
    }
    fn lt(self, o: Self) -> Self {
        if self.hi < o.lo {
            Interval::point(1.0)
        } else if self.lo >= o.hi {
            Interval::point(0.0)
        } else {
            Interval { lo: 0.0, hi: 1.0 }
        }
    }
    fn le(self, o: Self) -> Self {
        if self.hi <= o.lo {
            Interval::point(1.0)
        } else if self.lo > o.hi {
            Interval::point(0.0)
        } else {
            Interval { lo: 0.0, hi: 1.0 }
        }
    }
    fn eq(self, o: Self) -> Self {
        if self.lo == self.hi && o.lo == o.hi && self.lo == o.lo {
            Interval::point(1.0)
        } else if self.hi < o.lo || o.hi < self.lo {
            Interval::point(0.0)
        } else {
            Interval { lo: 0.0, hi: 1.0 }
        }
    }
    fn select(self, a: Self, b: Self) -> Self {
        if !self.contains(0.0) && !self.lo.is_nan() && !self.hi.is_nan() {
            a
        } else if self.lo == 0.0 && self.hi == 0.0 {
            b
        } else {
            a.hull(b)
        }
    }
    fn neg(self) -> Self {
        Interval { lo: -self.hi, hi: -self.lo }
    }
    fn sin(self) -> Self {
        sin_range(self)
    }
    fn cos(self) -> Self {
        sin_range(self.add(Interval::point(std::f64::consts::FRAC_PI_2)))
    }
    fn tan(self) -> Self {
        if !(self.width() < std::f64::consts::PI) {
            return ENTIRE;
        }
        let (a, b) = (self.lo.tan(), self.hi.tan());
        if !(a <= b) { ENTIRE } else { Interval { lo: a, hi: b } }
    }
    fn asin(self) -> Self {
        if !(self.lo >= -1.0 && self.hi <= 1.0) {
            return ENTIRE;
        }
        self.up(f64::asin)
    }
    fn acos(self) -> Self {
        if !(self.lo >= -1.0 && self.hi <= 1.0) {
            return ENTIRE;
        }
        Interval { lo: self.hi.acos(), hi: self.lo.acos() }
    }
    fn atan(self) -> Self {
        self.up(f64::atan)
    }
    fn sqrt(self) -> Self {
        if !(self.lo >= 0.0) {
            return ENTIRE;
        }
        self.up(f64::sqrt)
    }
    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Interval { lo: 0.0, hi: (-self.lo).max(self.hi) }
        }
    }
    fn floor(self) -> Self {
        self.up(f64::floor)
    }
    fn ceil(self) -> Self {
        self.up(f64::ceil)
    }
    fn round(self) -> Self {
        self.up(f64::round)
    }
    fn exp(self) -> Self {
        self.up(f64::exp)
    }
    fn ln(self) -> Self {
        if !(self.lo > 0.0) {
            return ENTIRE;
        }
        self.up(f64::ln)
    }
    fn noise(x: Self, y: Self, z: Self) -> Self {
        let lo = DVec3::new(x.lo, y.lo, z.lo);
        let hi = DVec3::new(x.hi, y.hi, z.hi);
        if !(lo.is_finite() && hi.is_finite()) {
            return Interval { lo: -NOISE_MAX, hi: NOISE_MAX };
        }
        // `noise` has a correction jump at |p_i| = 1e6
        for a in 0..3 {
            if (lo[a] < 1e6 && hi[a] >= 1e6) || (lo[a] <= -1e6 && hi[a] > -1e6) {
                return Interval { lo: -NOISE_MAX, hi: NOISE_MAX };
            }
        }
        let r = 0.5 * (hi - lo).element_sum() * NOISE_SLOPE;
        if r >= NOISE_MAX {
            return Interval { lo: -NOISE_MAX, hi: NOISE_MAX };
        }
        let v = noise(0.5 * lo + 0.5 * hi).0;
        Interval { lo: (v - r).max(-NOISE_MAX), hi: (v + r).min(NOISE_MAX) }
    }
    fn image(t: &Texture, ch: usize, _u: Self, _v: Self) -> Self {
        // bilinear blends stay within the channel's range
        let (lo, hi) = t.range[ch.min(3)];
        Interval { lo: (lo as f64).min(0.0), hi: (hi as f64).max(0.0) }
    }
    fn cellular(kind: Cellular, x: Self, y: Self, z: Self) -> Self {
        let lo = DVec3::new(x.lo, y.lo, z.lo);
        let hi = DVec3::new(x.hi, y.hi, z.hi);
        if !(lo.is_finite() && hi.is_finite()) {
            return Interval { lo: 0.0, hi: if kind == Cellular::Worley { 3.0 } else { 1.0 } };
        }
        let mid = 0.5 * (lo + hi);
        match kind {
            // constant inside a cell (as Cycles sees it, in f32)
            Cellular::Cell => {
                let cell = |v: DVec3| (v.as_vec3().floor()).as_dvec3();
                if cell(lo) == cell(hi) {
                    Interval::point(cellular(kind, mid).0)
                } else {
                    Interval { lo: 0.0, hi: 1.0 }
                }
            }
            Cellular::WorleyId => Interval { lo: 0.0, hi: 1.0 },
            // distances to a set of points, or to cell borders, change no
            // faster than the point moves (slope ≤ 1; 1.5 for slack)
            Cellular::Worley | Cellular::WorleyEdge => {
                let r = 0.5 * (hi - lo).length() * 1.5;
                let v = cellular(kind, mid).0;
                Interval { lo: (v - r).max(0.0), hi: v + r }
            }
        }
    }
}

// ---------------------------------------------------------------- noise

// Cycles' Perlin noise (`kernel/svm/noise.h`, BSD-3-Clause, adapted from
// Open Shading Language; hash from `util/hash.h`, Bob Jenkins' lookup3), so
// a function exported to Cycles' Noise Texture gives the same pattern.

/// Bob Jenkins' `final` mix of three words, as Cycles' `hash_uint3`.
fn hash3(kx: u32, ky: u32, kz: u32) -> u32 {
    let init = 0xdeadbeef_u32.wrapping_add((3 << 2) + 13);
    let (mut a, mut b, mut c) = (init.wrapping_add(kx), init.wrapping_add(ky), init.wrapping_add(kz));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(14));
    a ^= c;
    a = a.wrapping_sub(c.rotate_left(11));
    b ^= a;
    b = b.wrapping_sub(a.rotate_left(25));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(16));
    a ^= c;
    a = a.wrapping_sub(c.rotate_left(4));
    b ^= a;
    b = b.wrapping_sub(a.rotate_left(14));
    c ^= b;
    c = c.wrapping_sub(b.rotate_left(24));
    c
}

/// Perlin's 16 gradients (the 12 cube edges, four repeated), as `grad3`
/// picks them: `±u ± v` for axes chosen by the hash.
fn grad_dir(h: u32) -> DVec3 {
    let h = h & 15;
    let axis = |i: usize| DVec3::AXES[i];
    let u = if h < 8 { axis(0) } else { axis(1) };
    let v = if h < 4 {
        axis(1)
    } else if h == 12 || h == 14 {
        axis(0)
    } else {
        axis(2)
    };
    (if h & 1 != 0 { -u } else { u }) + (if h & 2 != 0 { -v } else { v })
}

/// Cycles' `noise_scale3`: brings 3D Perlin noise to about [-1, 1].
const NOISE_SCALE: f64 = 0.9820;

/// Gradient noise in [-1, 1] with its gradient: Cycles' signed Perlin noise
/// (`snoise_3d`, a Noise Texture with detail 0, unnormalized). Smooth (C²),
/// zero at lattice points.
pub fn noise(p: DVec3) -> (f64, DVec3) {
    // Cycles repeats the noise every 100000 units for float precision
    let correction = DVec3::select(p.abs().cmpge(DVec3::splat(1e6)), DVec3::splat(0.5), DVec3::ZERO);
    let p = DVec3::new(p.x % 1e5, p.y % 1e5, p.z % 1e5) + correction;
    let cell = p.floor();
    let f = p - cell;
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let dfade = |t: f64| 30.0 * t * t * (t * (t - 2.0) + 1.0);
    let s = DVec3::new(fade(f.x), fade(f.y), fade(f.z));
    let ds = DVec3::new(dfade(f.x), dfade(f.y), dfade(f.z));
    let (ix, iy, iz) = (cell.x as i32, cell.y as i32, cell.z as i32);
    let mut v = 0.0;
    let mut g = DVec3::ZERO;
    for corner in 0..8 {
        let c = DVec3::new((corner & 1) as f64, ((corner >> 1) & 1) as f64, ((corner >> 2) & 1) as f64);
        let dir = grad_dir(hash3(
            ix.wrapping_add(corner & 1) as u32,
            iy.wrapping_add((corner >> 1) & 1) as u32,
            iz.wrapping_add((corner >> 2) & 1) as u32,
        ));
        let d = f - c;
        let dot = dir.dot(d);
        // weights: s for the far corner on an axis, 1 - s for the near one
        let w = DVec3::new(
            if c.x > 0.0 { s.x } else { 1.0 - s.x },
            if c.y > 0.0 { s.y } else { 1.0 - s.y },
            if c.z > 0.0 { s.z } else { 1.0 - s.z },
        );
        let dw = DVec3::new(
            if c.x > 0.0 { ds.x } else { -ds.x },
            if c.y > 0.0 { ds.y } else { -ds.y },
            if c.z > 0.0 { ds.z } else { -ds.z },
        );
        let weight = w.x * w.y * w.z;
        v += weight * dot;
        g += dir * weight + DVec3::new(dw.x * w.y * w.z, w.x * dw.y * w.z, w.x * w.y * dw.z) * dot;
    }
    (v * NOISE_SCALE, g * NOISE_SCALE)
}

// ------------------------------------------------------------ cellular
// Ports of Cycles' White Noise and Voronoi textures (`kernel/svm/voronoi.h`,
// Apache-2.0, Blender Foundation; distance to edge after Inigo Quilez, MIT;
// hashes from `util/hash.h`), in f32 like Cycles, so exports match.

/// `hash_pcg3d_i` → `hash_int3_to_float3`: three numbers in [0, 1].
fn hash_int3_to_float3(k: [i32; 3]) -> DVec3 {
    let m = |v: i32| v.wrapping_mul(1664525).wrapping_add(1013904223);
    let [mut x, mut y, mut z] = k.map(m);
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    x ^= x >> 16;
    y ^= y >> 16;
    z ^= z >> 16;
    x = x.wrapping_add(y.wrapping_mul(z));
    y = y.wrapping_add(z.wrapping_mul(x));
    z = z.wrapping_add(x.wrapping_mul(y));
    let f = |v: i32| ((v & 0x7FFF_FFFF) as f32 * (1.0 / 0x7FFF_FFFF as f32)) as f64;
    DVec3::new(f(x), f(y), f(z))
}

/// A cell pattern's value at `p`, with its gradient.
pub fn cellular(kind: Cellular, p: DVec3) -> (f64, DVec3) {
    let p32 = p.as_vec3();
    let cell_f = p32.floor();
    if kind == Cellular::Cell {
        // White Noise (`hash_float3_to_float`) of the floored point
        let h = hash3(cell_f.x.to_bits(), cell_f.y.to_bits(), cell_f.z.to_bits());
        return ((h as f32 * (1.0 / u32::MAX as f32)) as f64, DVec3::ZERO);
    }
    let local = (p32 - cell_f).as_dvec3();
    let cell = [cell_f.x as i32, cell_f.y as i32, cell_f.z as i32];
    // the 27 nearby feature points, relative to `local`'s cell
    let point = |i: i32, j: i32, k: i32| {
        let h = hash_int3_to_float3([cell[0].wrapping_add(i), cell[1].wrapping_add(j), cell[2].wrapping_add(k)]);
        DVec3::new(i as f64, j as f64, k as f64) + h
    };
    let offsets = (-1..=1).flat_map(|k| (-1..=1).flat_map(move |j| (-1..=1).map(move |i| (i, j, k))));
    let (mut best, mut target, mut target_off) = (f64::MAX, DVec3::ZERO, (0, 0, 0));
    for (i, j, k) in offsets.clone() {
        let q = point(i, j, k);
        let d2 = (q - local).length_squared();
        if d2 < best {
            (best, target, target_off) = (d2, q, (i, j, k));
        }
    }
    match kind {
        Cellular::Worley => {
            let d = target - local;
            let len = d.length();
            (len, if len > 0.0 { -d / len } else { DVec3::ZERO })
        }
        Cellular::WorleyId => {
            let (i, j, k) = target_off;
            (hash_int3_to_float3([cell[0].wrapping_add(i), cell[1].wrapping_add(j), cell[2].wrapping_add(k)]).x, DVec3::ZERO)
        }
        Cellular::WorleyEdge => {
            let closest = target - local;
            let (mut min, mut grad) = (f64::MAX, DVec3::ZERO);
            for (i, j, k) in offsets {
                let v = point(i, j, k) - local;
                let perp = v - closest;
                if perp.length_squared() > 0.0001 {
                    let n = perp.normalize();
                    let d = ((closest + v) * 0.5).dot(n);
                    if d < min {
                        (min, grad) = (d, -n);
                    }
                }
            }
            (min, grad)
        }
        Cellular::Cell => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// x² + sin(y) − z, written as a tape.
    fn sample() -> Func {
        use Op::*;
        Func { ops: vec![X, Y, Z, Mul(0, 0), Sin(1), Add(3, 4), Sub(5, 2)], outputs: vec![6], textures: vec![] }
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let f = sample();
        let p = DVec3::new(0.3, 1.1, -0.4);
        let (v, g) = f.grad(p);
        assert!((v - (0.09 + 1.1f64.sin() + 0.4)).abs() < 1e-12);
        let h = 1e-6;
        for axis in 0..3 {
            let mut e = DVec3::ZERO;
            e[axis] = h;
            let fd = (f.value(p + e) - f.value(p - e)) / (2.0 * h);
            assert!((fd - g[axis]).abs() < 1e-6, "axis {axis}: {fd} vs {}", g[axis]);
        }
    }

    /// Every op's interval must contain the values at points inside it.
    #[test]
    fn intervals_contain_samples() {
        use Op::*;
        let unary = [Neg(0), Sin(0), Cos(0), Tan(0), Asin(0), Acos(0), Atan(0), Sqrt(0), Abs(0), Floor(0), Ceil(0), Round(0), Exp(0), Ln(0), Powi(0, 2), Powi(0, 3), Powi(0, -2)];
        let binary = [Add(0, 1), Sub(0, 1), Mul(0, 1), Div(0, 1), Rem(0, 1), Pow(0, 1), Atan2(0, 1), Min(0, 1), Max(0, 1), Lt(0, 1), Le(0, 1), Eq(0, 1), Select(0, 1, 2), Noise(0, 1, 2), Cellular(self::Cellular::Cell, 0, 1, 2), Cellular(self::Cellular::Worley, 0, 1, 2), Cellular(self::Cellular::WorleyEdge, 0, 1, 2), Cellular(self::Cellular::WorleyId, 0, 1, 2), Image(0, 0, 0, 1), Image(0, 3, 1, 2)];
        let mut rng = 1u64;
        let mut rand = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        // a 3×2 texture with alpha
        let texels = vec![[0.1, 0.9, 0.3, 1.0], [0.7, 0.2, 0.5, 0.0], [0.4, 0.4, 0.8, 0.5], [0.0, 1.0, 0.2, 0.3], [0.9, 0.6, 0.1, 0.8], [0.3, 0.0, 1.0, 0.6]];
        let mut range = [(f32::MAX, f32::MIN); 4];
        for t in &texels {
            for (r, &c) in range.iter_mut().zip(t.iter()) {
                *r = (r.0.min(c), r.1.max(c));
            }
        }
        let tex = [TexRef(std::sync::Arc::new(Texture { path: Default::default(), width: 3, height: 2, texels, range }))];
        for op in unary.iter().chain(&binary) {
            for _ in 0..300 {
                let mut ivs = [Interval::point(0.0); 3];
                for iv in &mut ivs {
                    let c = (rand() - 0.5) * 8.0;
                    let w = rand() * rand() * 4.0;
                    *iv = Interval::new(c - w, c + w);
                }
                let regs: Vec<Interval> = ivs.to_vec();
                let r = apply(op, &regs, ivs, &tex);
                for _ in 0..30 {
                    let pts: Vec<f64> = ivs.iter().map(|iv| iv.lo + rand() * iv.width()).collect();
                    let v = apply(op, &pts, [pts[0], pts[1], pts[2]], &tex);
                    if v.is_nan() {
                        continue;
                    }
                    let slack = 1e-9 * (1.0 + v.abs());
                    assert!(r.lo - slack <= v && v <= r.hi + slack, "{op:?} on {ivs:?}: {v} not in {r:?}");
                }
            }
        }
    }

    /// The worst slope over *every* possible hash outcome: each corner's
    /// gradient enters the x-derivative linearly, so the worst case is a
    /// sum of per-corner maxima, searched over a grid of cell positions.
    /// (By symmetry the y and z derivatives have the same bound.)
    #[test]
    fn noise_slope_bound_covers_every_lattice() {
        let n = 96;
        let mut sup: f64 = 0.0;
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let dfade = |t: f64| 30.0 * t * t * (t * (t - 2.0) + 1.0);
        for i in 0..=n {
            for j in 0..=n {
                for k in 0..=n {
                    let f = DVec3::new(i as f64, j as f64, k as f64) / n as f64;
                    for sign in [1.0, -1.0] {
                        let mut total = 0.0;
                        for corner in 0..8 {
                            let c = DVec3::new((corner & 1) as f64, ((corner >> 1) & 1) as f64, ((corner >> 2) & 1) as f64);
                            let d = f - c;
                            let w = |a: usize| if c[a] > 0.0 { fade(f[a]) } else { 1.0 - fade(f[a]) };
                            let dw = if c.x > 0.0 { dfade(f.x) } else { -dfade(f.x) };
                            total += (0..16)
                                .map(|h| {
                                    let g = grad_dir(h) * NOISE_SCALE;
                                    sign * w(1) * w(2) * (w(0) * g.x + dw * g.dot(d))
                                })
                                .fold(f64::NEG_INFINITY, f64::max);
                        }
                        sup = sup.max(total);
                    }
                }
            }
        }
        eprintln!("noise slope bound over all lattices: {sup}");
        assert!(sup * 1.05 < NOISE_SLOPE, "{sup}");
    }

    /// The largest |noise| over every possible hash outcome (each corner's
    /// gradient picked to push the sum up), on a grid of cell positions.
    #[test]
    fn noise_bound_covers_every_lattice() {
        let n = 64;
        let mut sup: f64 = 0.0;
        let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        for i in 0..=n {
            for j in 0..=n {
                for k in 0..=n {
                    let f = DVec3::new(i as f64, j as f64, k as f64) / n as f64;
                    let mut total = 0.0;
                    for corner in 0..8 {
                        let c = DVec3::new((corner & 1) as f64, ((corner >> 1) & 1) as f64, ((corner >> 2) & 1) as f64);
                        let w = |a: usize| if c[a] > 0.0 { fade(f[a]) } else { 1.0 - fade(f[a]) };
                        let best = (0..16).map(|h| grad_dir(h).dot(f - c)).fold(f64::NEG_INFINITY, f64::max);
                        total += w(0) * w(1) * w(2) * best * NOISE_SCALE;
                    }
                    sup = sup.max(total);
                }
            }
        }
        eprintln!("noise bound over all lattices: {sup}");
        assert!(sup * 1.01 < NOISE_MAX, "{sup}");
    }

    /// Cell patterns: `cell` is constant in a unit cube and differs between
    /// cubes; Worley distances have the gradients their values change by.
    #[test]
    fn cellular_patterns() {
        let c = |p: DVec3| cellular(Cellular::Cell, p).0;
        assert_eq!(c(DVec3::new(0.1, 0.2, 0.3)), c(DVec3::new(0.9, 0.7, 0.05)));
        assert_ne!(c(DVec3::new(0.1, 0.2, 0.3)), c(DVec3::new(1.1, 0.2, 0.3)));
        let mut seen = [false; 10];
        for i in 0..2000 {
            let p = DVec3::new((i as f64 * 0.37) % 20.0, (i % 7) as f64 * 1.3, (i % 11) as f64 * -0.9);
            for kind in [Cellular::Cell, Cellular::WorleyId] {
                let v = cellular(kind, p).0;
                assert!((0.0..=1.0).contains(&v));
                seen[((v * 10.0) as usize).min(9)] = true;
            }
            let (f1, edge) = (cellular(Cellular::Worley, p).0, cellular(Cellular::WorleyEdge, p).0);
            assert!((0.0..1.8).contains(&f1) && (-1e-9..1.0).contains(&edge), "{f1} {edge}");
            // gradients, where the nearest point doesn't change nearby (the
            // patterns work in f32, like Cycles: steps far above its precision)
            let h = 1e-3;
            // (min of distances: the slope may kink, so one side must match)
            for kind in [Cellular::Worley, Cellular::WorleyEdge] {
                let (v, g) = cellular(kind, p);
                for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                    let fwd = (cellular(kind, p + axis * h).0 - v) / h;
                    let bwd = (v - cellular(kind, p - axis * h).0) / h;
                    let want = g.dot(axis);
                    let ok = (fwd - want).abs() < 0.02 || (bwd - want).abs() < 0.02 || fwd.abs().max(bwd.abs()) > 3.0;
                    assert!(ok, "{kind:?} at {p} along {axis}: {want} vs {fwd} / {bwd}");
                }
            }
        }
        assert!(seen.iter().all(|&s| s), "cell values should spread over [0, 1]");
    }

    #[test]
    fn noise_is_bounded_and_lipschitz() {
        let mut worst = DVec3::ZERO;
        for i in 0..200_000 {
            let a = i as f64;
            let p = DVec3::new((a * 0.7548776662).fract() * 20.0 - 10.0, (a * 0.5698402910).fract() * 20.0 - 10.0, (a * 0.1234567).fract() * 20.0 - 10.0);
            let (v, g) = noise(p);
            assert!(v.abs() <= NOISE_MAX);
            worst = worst.max(g.abs());
        }
        assert!(worst.max_element() < NOISE_SLOPE, "measured slopes {worst}");
        assert!(worst.min_element() > 1.0, "noise should not be flat: {worst}");
    }

    #[test]
    fn interval_and_dual_edge_cases() {
        // out-of-domain sqrt/ln/asin/acos return ENTIRE (never clamp to valid values)
        let neg = Interval { lo: -2.0, hi: -1.0 };
        assert!(neg.sqrt().may_be_zero() && neg.sqrt().hi.is_infinite());
        assert!(neg.ln().hi.is_infinite());
        assert!(Interval { lo: -2.0, hi: 2.0 }.asin().hi.is_infinite());
        assert!(Interval { lo: -2.0, hi: 2.0 }.acos().hi.is_infinite());

        // rem near exact multiple of 0.1 must contain rem_euclid(2.0, 0.1) ≈ 0.1
        let r = Interval { lo: 2.0, hi: 2.0001 }.rem(Interval::point(0.1));
        assert!(r.contains(2.0_f64.rem_euclid(0.1)), "rem interval {r:?} missed 2.0 % 0.1");
        assert!(r.contains(2.0001_f64.rem_euclid(0.1)));

        // tan across pole at k = -19 must not return inverted lo > hi
        let t = Interval { lo: -58.11946409141118, hi: -58.119464091411174 }.tan();
        assert!(t.lo <= t.hi, "inverted tan interval: {t:?}");

        // noise across |p| = 1e6 jump stays sound
        let n = Interval::noise(Interval { lo: 1e6 - 0.01, hi: 1e6 + 0.01 }, Interval::point(0.3), Interval::point(0.4));
        assert!(n.contains(noise(DVec3::new(1e6 - 0.005, 0.3, 0.4)).0));
        assert!(n.contains(noise(DVec3::new(1e6 + 0.005, 0.3, 0.4)).0));

        // Dual::rem with negative divisor matches finite difference
        let f = |a: f64, b: f64| a.rem_euclid(b);
        let d = Dual::var(1.0, 0).rem(Dual::var(-3.0, 1));
        let h = 1e-6;
        let db = (f(1.0, -3.0 + h) - f(1.0, -3.0 - h)) / (2.0 * h);
        assert!((d.g.y - db).abs() < 1e-6, "Dual::rem grad y = {}, want {db}", d.g.y);

        // Dual::pow at x = 0 doesn't create NaN in unrelated gradient axes
        let dp = Dual::var(0.0, 0).pow(Dual::konst(0.5));
        assert!(!dp.g.y.is_nan() && !dp.g.z.is_nan(), "got {:?}", dp.g);
    }
}
