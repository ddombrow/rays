//! Compile runtime functions (tapes, see `func.rs`) to WGSL, so procedural
//! colors run exactly on the GPU: one straight-line WGSL function per
//! tape, `let` per op, plus a `color_fn(k, p)` dispatcher.
//!
//! The helpers below match the `f64` implementations in `func.rs`
//! (Euclidean remainder, round half away from zero, `powf` on negative
//! bases, the hashed-lattice noise with 64-bit hashing emulated in u32s).

use std::fmt::Write;

use crate::func::{Func, Op};

/// A WGSL float literal (non-finite constants are clamped).
fn lit(c: f64) -> String {
    let c = if c.is_nan() { 0.0 } else { c.clamp(-3.0e38, 3.0e38) } as f32;
    let s = format!("{c:e}");
    if c < 0.0 { format!("({s}f)") } else { format!("{s}f") }
}

fn op_expr(op: &Op) -> String {
    use Op::*;
    let r = |i: u32| format!("r{i}");
    match *op {
        Const(c) => lit(c),
        X => "p.x".into(),
        Y => "p.y".into(),
        Z => "p.z".into(),
        Add(a, b) => format!("{} + {}", r(a), r(b)),
        Sub(a, b) => format!("{} - {}", r(a), r(b)),
        Mul(a, b) => format!("{} * {}", r(a), r(b)),
        Div(a, b) => format!("{} / {}", r(a), r(b)),
        Rem(a, b) => format!("f_rem({}, {})", r(a), r(b)),
        Pow(a, b) => format!("f_pow({}, {})", r(a), r(b)),
        Powi(a, n) => format!("f_powi({}, {n})", r(a)),
        Atan2(a, b) => format!("atan2({}, {})", r(a), r(b)),
        Min(a, b) => format!("min({}, {})", r(a), r(b)),
        Max(a, b) => format!("max({}, {})", r(a), r(b)),
        Lt(a, b) => format!("select(0.0, 1.0, {} < {})", r(a), r(b)),
        Le(a, b) => format!("select(0.0, 1.0, {} <= {})", r(a), r(b)),
        Eq(a, b) => format!("select(0.0, 1.0, {} == {})", r(a), r(b)),
        Select(c, a, b) => format!("select({}, {}, {} != 0.0)", r(b), r(a), r(c)),
        Neg(a) => format!("-{}", r(a)),
        Sin(a) => format!("sin({})", r(a)),
        Cos(a) => format!("cos({})", r(a)),
        Tan(a) => format!("tan({})", r(a)),
        Asin(a) => format!("asin({})", r(a)),
        Acos(a) => format!("acos({})", r(a)),
        Atan(a) => format!("atan({})", r(a)),
        Sqrt(a) => format!("sqrt({})", r(a)),
        Abs(a) => format!("abs({})", r(a)),
        Floor(a) => format!("floor({})", r(a)),
        Ceil(a) => format!("ceil({})", r(a)),
        Round(a) => format!("f_round({})", r(a)),
        Exp(a) => format!("exp({})", r(a)),
        Ln(a) => format!("log({})", r(a)),
        Noise(a, b, c) => format!("f_noise(vec3f({}, {}, {}))", r(a), r(b), r(c)),
    }
}

/// WGSL for `color_fn`, dispatching on the index into `funcs`; each
/// returns its tape's first three outputs (missing ones are 0).
pub fn color_fns(funcs: &[&Func]) -> String {
    let mut s = String::from(HELPERS);
    for (k, f) in funcs.iter().enumerate() {
        writeln!(s, "fn color_fn_{k}(p: vec3f) -> vec3f {{").unwrap();
        for (i, op) in f.ops.iter().enumerate() {
            writeln!(s, "    let r{i}: f32 = {};", op_expr(op)).unwrap();
        }
        let out = |j: usize| f.outputs.get(j).map_or("0.0".to_string(), |i| format!("r{i}"));
        writeln!(s, "    return vec3f({}, {}, {});\n}}", out(0), out(1), out(2)).unwrap();
    }
    s.push_str("fn color_fn(k: u32, p: vec3f) -> vec3f {\n    switch k {\n");
    for k in 0..funcs.len() {
        writeln!(s, "        case {k}u: {{ return color_fn_{k}(p); }}").unwrap();
    }
    s.push_str("        default: { return vec3f(0.0); }\n    }\n}\n");
    s
}

const HELPERS: &str = r#"
fn f_rem(a: f32, b: f32) -> f32 {
    let r = a - b * trunc(a / b);
    return select(r, r + abs(b), r < 0.0);
}

fn f_round(a: f32) -> f32 {
    return sign(a) * floor(abs(a) + 0.5);
}

fn f_pow(a: f32, b: f32) -> f32 {
    if a == 0.0 {
        return select(select(1.0, 1e30, b < 0.0), 0.0, b > 0.0);
    }
    if a < 0.0 {
        if b != floor(b) {
            return bitcast<f32>(0x7fc00000u); // NaN, as powf
        }
        let m = pow(-a, b);
        return select(m, -m, f_rem(b, 2.0) == 1.0);
    }
    return pow(a, b);
}

fn f_powi(a: f32, n: i32) -> f32 {
    var x = a;
    var k = abs(n);
    var r = 1.0;
    loop {
        if k == 0 { break; }
        if (k & 1) == 1 { r *= x; }
        x *= x;
        k = k >> 1u;
    }
    return select(r, 1.0 / r, n < 0);
}

// 64-bit integers as (lo, hi) for the noise hash.
fn mul32(a: u32, b: u32) -> vec2u {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
    let lo = (ll & 0xffffu) | (mid << 16u);
    let hi = hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
    return vec2u(lo, hi);
}

fn mul64(a: vec2u, b: vec2u) -> vec2u {
    let p = mul32(a.x, b.x);
    return vec2u(p.x, p.y + a.x * b.y + a.y * b.x);
}

fn shr64(a: vec2u, s: u32) -> vec2u {
    return vec2u((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn i64_of(x: i32) -> vec2u {
    return vec2u(bitcast<u32>(x), select(0u, 0xffffffffu, x < 0));
}

fn hash3(x: i32, y: i32, z: i32) -> u32 {
    var h = mul64(i64_of(x), vec2u(0x7F4A7C15u, 0x9E3779B9u))
        ^ mul64(i64_of(y), vec2u(0x27D4EB4Fu, 0xC2B2AE3Du))
        ^ mul64(i64_of(z), vec2u(0x9E3779F9u, 0x165667B1u));
    h = h ^ shr64(h, 31u);
    h = mul64(h, vec2u(0x1CE4E5B9u, 0xBF58476Du));
    h = h ^ shr64(h, 29u);
    return h.y;
}

fn grad_dir(h: u32) -> vec3f {
    switch h % 12u {
        case 0u: { return vec3f(1.0, 1.0, 0.0); }
        case 1u: { return vec3f(-1.0, 1.0, 0.0); }
        case 2u: { return vec3f(1.0, -1.0, 0.0); }
        case 3u: { return vec3f(-1.0, -1.0, 0.0); }
        case 4u: { return vec3f(1.0, 0.0, 1.0); }
        case 5u: { return vec3f(-1.0, 0.0, 1.0); }
        case 6u: { return vec3f(1.0, 0.0, -1.0); }
        case 7u: { return vec3f(-1.0, 0.0, -1.0); }
        case 8u: { return vec3f(0.0, 1.0, 1.0); }
        case 9u: { return vec3f(0.0, -1.0, 1.0); }
        case 10u: { return vec3f(0.0, 1.0, -1.0); }
        default: { return vec3f(0.0, -1.0, -1.0); }
    }
}

fn f_noise(p: vec3f) -> f32 {
    let cell = floor(p);
    let f = p - cell;
    let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let ic = vec3i(cell);
    var v = 0.0;
    for (var corner = 0u; corner < 8u; corner++) {
        let c = vec3u(corner & 1u, (corner >> 1u) & 1u, (corner >> 2u) & 1u);
        let dir = grad_dir(hash3(ic.x + i32(c.x), ic.y + i32(c.y), ic.z + i32(c.z)));
        let cf = vec3f(c);
        let w = select(vec3f(1.0) - s, s, c > vec3u(0u));
        v += w.x * w.y * w.z * dot(dir, f - cf);
    }
    return clamp(v, -1.0, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literals_are_wgsl() {
        assert_eq!(lit(1.0), "1e0f");
        assert_eq!(lit(-0.5), "(-5e-1f)");
        assert_eq!(lit(f64::INFINITY), "3e38f");
    }
}
