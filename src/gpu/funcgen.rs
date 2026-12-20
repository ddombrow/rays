//! Compile runtime functions (tapes, see `func.rs`) to WGSL, so procedural
//! colors run exactly on the GPU: one straight-line WGSL function per
//! tape, `let` per op, plus a `color_fn(k, p)` dispatcher.
//!
//! The helpers below match the `f64` implementations in `func.rs`
//! (Euclidean remainder, round half away from zero, `powf` on negative
//! bases, and Cycles' Perlin noise).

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
        Cellular(k, a, b, c) => {
            let k = match k {
                crate::func::Cellular::Cell => 0,
                crate::func::Cellular::Worley => 1,
                crate::func::Cellular::WorleyEdge => 2,
                crate::func::Cellular::WorleyId => 3,
            };
            format!("f_cellular({k}u, vec3f({}, {}, {}))", r(a), r(b), r(c))
        }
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

// Cycles' Perlin noise, as `func::noise` (Jenkins hash, `grad3`, 0.982).
fn rot(x: u32, k: u32) -> u32 {
    return (x << k) | (x >> (32u - k));
}

fn hash3(kx: u32, ky: u32, kz: u32) -> u32 {
    let init = 0xdeadbeefu + 25u;
    var a = init + kx;
    var b = init + ky;
    var c = init + kz;
    c ^= b; c -= rot(b, 14u);
    a ^= c; a -= rot(c, 11u);
    b ^= a; b -= rot(a, 25u);
    c ^= b; c -= rot(b, 16u);
    a ^= c; a -= rot(c, 4u);
    b ^= a; b -= rot(a, 14u);
    c ^= b; c -= rot(b, 24u);
    return c;
}

fn grad_dot(hash: u32, d: vec3f) -> f32 {
    let h = hash & 15u;
    let u = select(d.y, d.x, h < 8u);
    let v = select(select(d.z, d.x, h == 12u || h == 14u), d.y, h < 4u);
    return select(u, -u, (h & 1u) != 0u) + select(v, -v, (h & 2u) != 0u);
}

// Cycles' White Noise and Voronoi, as `func::cellular` (kind 0 cell,
// 1 F1 distance, 2 distance to edge, 3 cell id). i32 arithmetic wraps.
fn hash_int3_to_float3(k: vec3i) -> vec3f {
    var v = k * 1664525 + 1013904223;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3u(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return vec3f(v & vec3i(0x7FFFFFFF)) * (1.0 / 2147483647.0);
}

fn f_cellular(kind: u32, p: vec3f) -> f32 {
    let cell_f = floor(p);
    if kind == 0u {
        let b = bitcast<vec3u>(cell_f);
        return f32(hash3(b.x, b.y, b.z)) * (1.0 / 4294967295.0);
    }
    let local = p - cell_f;
    let cell = vec3i(cell_f);
    var best = 3.0e38;
    var nearest = vec3f(0.0);
    var nearest_off = vec3i(0);
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let o = vec3i(i, j, k);
                let q = vec3f(o) + hash_int3_to_float3(cell + o);
                let d = q - local;
                let d2 = dot(d, d);
                if d2 < best {
                    best = d2;
                    nearest = q;
                    nearest_off = o;
                }
            }
        }
    }
    if kind == 1u {
        return length(nearest - local);
    }
    if kind == 3u {
        return hash_int3_to_float3(cell + nearest_off).x;
    }
    let closest = nearest - local;
    var edge = 3.0e38;
    for (var k = -1; k <= 1; k++) {
        for (var j = -1; j <= 1; j++) {
            for (var i = -1; i <= 1; i++) {
                let o = vec3i(i, j, k);
                let v = vec3f(o) + hash_int3_to_float3(cell + o) - local;
                let perp = v - closest;
                if dot(perp, perp) > 0.0001 {
                    edge = min(edge, dot((closest + v) * 0.5, normalize(perp)));
                }
            }
        }
    }
    return edge;
}

fn f_noise(p_in: vec3f) -> f32 {
    let correction = select(vec3f(0.0), vec3f(0.5), abs(p_in) >= vec3f(1e6));
    let p = p_in % vec3f(1e5) + correction;
    let cell = floor(p);
    let f = p - cell;
    let s = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let ic = vec3i(cell);
    var v = 0.0;
    for (var corner = 0u; corner < 8u; corner++) {
        let c = vec3u(corner & 1u, (corner >> 1u) & 1u, (corner >> 2u) & 1u);
        let k = bitcast<vec3u>(ic + vec3i(c));
        let w = select(vec3f(1.0) - s, s, c > vec3u(0u));
        v += w.x * w.y * w.z * grad_dot(hash3(k.x, k.y, k.z), f - vec3f(c));
    }
    return 0.982 * v;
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
