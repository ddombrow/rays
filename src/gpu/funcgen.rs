//! Runtime functions (tapes, see `func.rs`) on the GPU, the way Cycles
//! runs its shader nodes (SVM): the tapes become one program in a storage
//! buffer, and one small interpreter (`color_fn(k, p)`) runs it. The
//! shader is the same whatever the scene holds, so it compiles quickly:
//! compiling each tape to WGSL instead made the driver inline every
//! function at every call site, and big materials took minutes to compile
//! or crashed the compiler.
//!
//! The program: a header with each function's start, then instructions of
//! three words: `op | dst << 8 | z << 16 | kind << 24`, `x`, `y`, where
//! x, y, z are registers (or raw bits for constants and `powi`'s power).
//! Registers are assigned by liveness, so a tape of a thousand ops needs
//! a few dozen of the interpreter's `REGS`.
//!
//! The helpers below match the `f64` implementations in `func.rs`
//! (Euclidean remainder, round half away from zero, `powf` on negative
//! bases, Cycles' Perlin noise, White Noise and Voronoi).

use crate::func::{self, Func, Op};
use crate::texture::TexRef;

/// Registers in the interpreter.
const REGS: usize = 128;

/// Opcodes, and the WGSL that computes each from the inputs `x`, `y`, `z`
/// (register values) and the raw words `wx`, `wy`, `kind`.
const OPS: &[(&str, &str)] = &[
    ("ret", ""),
    ("const", "bitcast<f32>(wx)"),
    ("x", "p.x"),
    ("y", "p.y"),
    ("z", "p.z"),
    ("add", "x + y"),
    ("sub", "x - y"),
    ("mul", "x * y"),
    ("div", "x / y"),
    ("rem", "f_rem(x, y)"),
    ("pow", "f_pow(x, y)"),
    ("powi", "f_powi(x, bitcast<i32>(wy))"),
    ("atan2", "atan2(x, y)"),
    ("min", "min(x, y)"),
    ("max", "max(x, y)"),
    ("lt", "select(0.0, 1.0, x < y)"),
    ("le", "select(0.0, 1.0, x <= y)"),
    ("eq", "select(0.0, 1.0, x == y)"),
    ("select", "select(z, y, x != 0.0)"),
    ("neg", "-x"),
    ("sin", "sin(x)"),
    ("cos", "cos(x)"),
    ("tan", "tan(x)"),
    ("asin", "asin(x)"),
    ("acos", "acos(x)"),
    ("atan", "atan(x)"),
    ("sqrt", "sqrt(x)"),
    ("abs", "abs(x)"),
    ("floor", "floor(x)"),
    ("ceil", "ceil(x)"),
    ("round", "f_round(x)"),
    ("exp", "exp(x)"),
    ("ln", "log(x)"),
    ("noise", "f_noise(vec3f(x, y, z))"),
    ("cellular", "f_cellular(kind, vec3f(x, y, z))"),
    ("image", "f_image((w >> 16u) & 0xffu, kind, x, y)"),
];

fn opcode(name: &str) -> u32 {
    OPS.iter().position(|(n, _)| *n == name).expect("known opcode") as u32
}

/// An op's opcode name and raw words (for ops that don't take registers).
fn encode(op: &Op) -> (&'static str, Option<u32>, Option<u32>, u32) {
    use Op::*;
    let (name, wx, wy, kind) = match *op {
        Const(c) => {
            let c = if c.is_nan() { 0.0 } else { c.clamp(-3.0e38, 3.0e38) } as f32;
            ("const", Some(c.to_bits()), None, 0)
        }
        X => ("x", None, None, 0),
        Y => ("y", None, None, 0),
        Z => ("z", None, None, 0),
        Add(..) => ("add", None, None, 0),
        Sub(..) => ("sub", None, None, 0),
        Mul(..) => ("mul", None, None, 0),
        Div(..) => ("div", None, None, 0),
        Rem(..) => ("rem", None, None, 0),
        Pow(..) => ("pow", None, None, 0),
        Powi(_, n) => ("powi", None, Some(n as u32), 0),
        Atan2(..) => ("atan2", None, None, 0),
        Min(..) => ("min", None, None, 0),
        Max(..) => ("max", None, None, 0),
        Lt(..) => ("lt", None, None, 0),
        Le(..) => ("le", None, None, 0),
        Eq(..) => ("eq", None, None, 0),
        Select(..) => ("select", None, None, 0),
        Neg(_) => ("neg", None, None, 0),
        Sin(_) => ("sin", None, None, 0),
        Cos(_) => ("cos", None, None, 0),
        Tan(_) => ("tan", None, None, 0),
        Asin(_) => ("asin", None, None, 0),
        Acos(_) => ("acos", None, None, 0),
        Atan(_) => ("atan", None, None, 0),
        Sqrt(_) => ("sqrt", None, None, 0),
        Abs(_) => ("abs", None, None, 0),
        Floor(_) => ("floor", None, None, 0),
        Ceil(_) => ("ceil", None, None, 0),
        Round(_) => ("round", None, None, 0),
        Exp(_) => ("exp", None, None, 0),
        Ln(_) => ("ln", None, None, 0),
        Noise(..) => ("noise", None, None, 0),
        Image(_, ch, ..) => ("image", None, None, ch as u32),
        Cellular(k, ..) => (
            "cellular",
            None,
            None,
            match k {
                func::Cellular::Cell => 0,
                func::Cellular::Worley => 1,
                func::Cellular::WorleyEdge => 2,
                func::Cellular::WorleyId => 3,
            },
        ),
    };
    (name, wx, wy, kind)
}

/// The program for `funcs`: function k returns its tape's first three
/// outputs (missing ones are 0). Fails if a tape needs more live values
/// at once than the interpreter has registers.
/// Also returns where the texture table starts: three words per texture
/// (start, width, height), each texel two words of 16-bit RGBA
/// (`r | g << 16`, `b | a << 16`), rows from the bottom up.
pub fn program(funcs: &[&Func]) -> Result<(Vec<u32>, u32), String> {
    let mut prog = vec![0u32; funcs.len().max(1)];
    // every function's textures, shared by identity
    let mut textures: Vec<&TexRef> = Vec::new();
    for (k, f) in funcs.iter().enumerate() {
        let global: Vec<u32> = f
            .textures
            .iter()
            .map(|t| match textures.iter().position(|x| *x == t) {
                Some(i) => i as u32,
                None => {
                    textures.push(t);
                    textures.len() as u32 - 1
                }
            })
            .collect();
        if textures.len() > 256 {
            return Err("the scene reads more than 256 images, more than the GPU interpreter holds".into());
        }
        prog[k] = prog.len() as u32;
        let n = f.ops.len();
        // the last op that reads each value (outputs: the end)
        let mut last: Vec<Option<usize>> = vec![None; n];
        for (i, op) in f.ops.iter().enumerate() {
            for a in op.args() {
                last[a as usize] = Some(i);
            }
        }
        for &o in &f.outputs {
            last[o as usize] = Some(n);
        }
        let mut free: Vec<u32> = (0..REGS as u32).rev().collect();
        let mut slot = vec![0u32; n];
        let alloc = |free: &mut Vec<u32>| {
            free.pop().ok_or_else(|| format!("a function needs more than {REGS} values at once, more than the GPU interpreter holds"))
        };
        // constants take no register: each read loads one just before
        let constant = |v: u32| match f.ops[v as usize] {
            Op::Const(_) => Some(encode(&f.ops[v as usize]).1.unwrap()),
            _ => None,
        };
        let load = |prog: &mut Vec<u32>, free: &mut Vec<u32>, bits: u32| -> Result<u32, String> {
            let r = alloc(free)?;
            prog.extend([opcode("const") | r << 8, bits, 0]);
            Ok(r)
        };
        for (i, op) in f.ops.iter().enumerate() {
            if matches!(op, Op::Const(_)) {
                continue;
            }
            let args = op.args();
            let mut temps = Vec::new();
            let mut regs = Vec::with_capacity(3);
            for &a in &args {
                match constant(a) {
                    Some(bits) => {
                        let r = load(&mut prog, &mut free, bits)?;
                        temps.push(r);
                        regs.push(r);
                    }
                    None => regs.push(slot[a as usize]),
                }
            }
            // inputs read for the last time free their registers, which
            // the result may take (the interpreter reads before it writes)
            let mut done: Vec<u32> = args.iter().copied().filter(|&a| constant(a).is_none() && last[a as usize] == Some(i)).collect();
            done.sort_unstable();
            done.dedup();
            free.extend(done.iter().map(|&a| slot[a as usize]));
            free.extend(&temps);
            let d = alloc(&mut free)?;
            slot[i] = d;
            let (name, wx, wy, kind) = encode(op);
            let reg = |j: usize| regs.get(j).copied().unwrap_or(0);
            // an image's third field is the texture, not a register
            let z = match op {
                Op::Image(t, ..) => global[*t as usize],
                _ => reg(2),
            };
            prog.push(opcode(name) | d << 8 | z << 16 | kind << 24);
            prog.push(wx.unwrap_or(reg(0)));
            prog.push(wy.unwrap_or(reg(1)));
            if last[i].is_none() {
                free.push(d);
            }
        }
        // outputs (constants loaded now; missing ones read a zero)
        let mut out = [0u32; 3];
        for (j, o) in out.iter_mut().enumerate() {
            *o = match f.outputs.get(j) {
                Some(&v) => match constant(v) {
                    Some(bits) => load(&mut prog, &mut free, bits)?,
                    None => slot[v as usize],
                },
                None => load(&mut prog, &mut free, 0)?,
            };
        }
        prog.extend([opcode("ret") | out[2] << 16, out[0], out[1]]);
    }
    let table = prog.len() as u32;
    let mut start = table as u64 + 3 * textures.len() as u64;
    for t in &textures {
        prog.extend([start as u32, t.0.width, t.0.height]);
        start += 2 * t.0.texels.len() as u64;
    }
    if start > u32::MAX as u64 / 4 {
        return Err("the scene's images are too big for the GPU".into());
    }
    let q = |c: f32| (c.clamp(0.0, 1.0) * 65535.0).round() as u32;
    for t in &textures {
        for c in &t.0.texels {
            prog.extend([q(c[0]) | q(c[1]) << 16, q(c[2]) | q(c[3]) << 16]);
        }
    }
    Ok((prog, table))
}

/// The interpreter and its helpers, appended to `trace.wgsl`.
pub fn interpreter() -> String {
    let mut cases = String::new();
    for (i, (name, expr)) in OPS.iter().enumerate().skip(1) {
        cases.push_str(&format!("            case {i}u: {{ v = {expr}; }} // {name}\n"));
    }
    format!(
        r#"{HELPERS}
// Runs function `k` of the program (see `gpu::funcgen`) at `p`.
fn color_fn(k: u32, p: vec3f) -> vec3f {{
    var r: array<f32, {REGS}>;
    let end = arrayLength(&prog);
    var pc = prog[min(k, end - 1u)];
    while pc + 3u <= end {{
        let w = prog[pc];
        let wx = prog[pc + 1u];
        let wy = prog[pc + 2u];
        pc += 3u;
        let op = w & 0xffu;
        let d = (w >> 8u) & {mask}u;
        let x = r[wx & {mask}u];
        let y = r[wy & {mask}u];
        let z = r[(w >> 16u) & {mask}u];
        let kind = w >> 24u;
        if op == 0u {{
            return vec3f(x, y, z);
        }}
        var v = 0.0;
        switch op {{
{cases}            default: {{}}
        }}
        r[d] = v;
    }}
    return vec3f(0.0);
}}
"#,
        mask = REGS - 1
    )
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
    var k: u32 = select(u32(n), 0u - u32(n), n < 0);
    var r = 1.0;
    loop {
        if k == 0u { break; }
        if (k & 1u) == 1u { r *= x; }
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

// Cycles' Image Texture (Linear, Repeat), as `texture::Texture::sample`:
// texture `t` of the table at `u.tex_table`, channel `ch`.
fn texel(start: u32, w: u32, x: u32, y: u32, ch: u32) -> f32 {
    let word = prog[start + 2u * (y * w + x) + (ch >> 1u)];
    let bits = select(word & 0xffffu, word >> 16u, (ch & 1u) == 1u);
    return f32(bits) * (1.0 / 65535.0);
}

fn wrap(i: f32, n: u32) -> u32 {
    let nf = f32(n);
    return min(u32(i - nf * floor(i / nf)), n - 1u);
}

fn f_image(t: u32, ch: u32, u_in: f32, v_in: f32) -> f32 {
    if !(abs(u_in) <= 3.0e38 && abs(v_in) <= 3.0e38) {
        return 0.0;
    }
    let e = u.tex_table + 3u * t;
    let start = prog[e];
    let w = prog[e + 1u];
    let h = prog[e + 2u];
    let x = u_in * f32(w) - 0.5;
    let y = v_in * f32(h) - 0.5;
    let fx = floor(x);
    let fy = floor(y);
    let tx = x - fx;
    let ty = y - fy;
    let ix = wrap(fx, w);
    let iy = wrap(fy, h);
    let nix = (ix + 1u) % w;
    let niy = (iy + 1u) % h;
    return (1.0 - ty) * (1.0 - tx) * texel(start, w, ix, iy, ch) + (1.0 - ty) * tx * texel(start, w, nix, iy, ch)
        + ty * (1.0 - tx) * texel(start, w, ix, niy, ch) + ty * tx * texel(start, w, nix, niy, ch);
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

    /// Run a program the way the interpreter does, in f32 (helpers by way
    /// of `func`'s f64 ops), to check the encoding and register reuse.
    fn run(prog: &[u32], k: usize, p: [f32; 3]) -> [f32; 3] {
        let mut r = [0f32; REGS];
        let mut pc = prog[k] as usize;
        loop {
            let (w, wx, wy) = (prog[pc], prog[pc + 1], prog[pc + 2]);
            pc += 3;
            let (op, d, wz) = (w & 0xff, ((w >> 8) & 0x7f) as usize, ((w >> 16) & 0x7f) as usize);
            let (x, y, z) = (r[(wx & 0x7f) as usize], r[(wy & 0x7f) as usize], r[wz]);
            let name = OPS[op as usize].0;
            let v = match name {
                "ret" => return [x, y, z],
                "const" => f32::from_bits(wx),
                "x" => p[0],
                "y" => p[1],
                "z" => p[2],
                "add" => x + y,
                "sub" => x - y,
                "mul" => x * y,
                "sin" => x.sin(),
                "min" => x.min(y),
                "select" => if x != 0.0 { y } else { z },
                "powi" => x.powi(wy as i32),
                "noise" => crate::func::noise(glam::DVec3::new(x as f64, y as f64, z as f64)).0 as f32,
                other => panic!("the test interpreter lacks {other}"),
            };
            r[d] = v;
        }
    }

    #[test]
    fn programs_match_the_tapes() {
        let src = "fn a(p) = sin(p.x * 3) * p.y + min(p.z, 0.5)
            fn b(p) = rgb(noise(p * 2), select(p.x, p.y * p.y, 7), pow(p.z, 3) + 1)
            sphere { material { color b  roughness a } }";
        let scene = crate::lang::compile(src).unwrap();
        let m = scene.materials.iter().find(|m| m.roughness_fn.is_some()).unwrap();
        let crate::scene::ColorSource::Function { func: b } = &m.color else { panic!() };
        let a = m.roughness_fn.as_ref().unwrap();
        let (prog, _) = program(&[a, b]).unwrap();
        for p in [[0.3f32, -1.2, 0.7], [2.0, 0.5, -0.25], [0.0, 0.0, 0.0]] {
            let pd = p.map(|v| v as f64);
            let ga = run(&prog, 0, p);
            assert!((ga[0] as f64 - a.eval(pd)).abs() < 1e-5);
            assert_eq!((ga[1], ga[2]), (0.0, 0.0), "missing outputs are 0");
            let gb = run(&prog, 1, p);
            let mut outs = vec![0.0; b.outputs.len()];
            b.eval_all(pd, &mut outs);
            for (j, &o) in b.outputs.iter().enumerate() {
                let want = outs[j];
                assert!((gb[j] as f64 - want).abs() < 1e-4 * (1.0 + want.abs()), "output {j} ({o}) at {p:?}: {} vs {want}", gb[j]);
            }
        }
    }

    /// A long chain of noise needs only a few registers.
    #[test]
    fn registers_are_reused() {
        let src = "fn f(p) = fbm(p, 12) + fbm(p * 3, 12) + fbm(p * 9, 12)\nsphere { material { roughness f } }";
        let scene = crate::lang::compile(src).unwrap();
        let f = scene.materials.iter().find_map(|m| m.roughness_fn.as_ref()).unwrap();
        assert!(f.ops.len() > 3 * REGS);
        let (prog, _) = program(&[f]).unwrap();
        let max = prog[1..].chunks(3).map(|w| (w[0] >> 8) & 0x7f).max().unwrap();
        assert!(max < 16, "{max} registers for {} ops", f.ops.len());
    }
}
