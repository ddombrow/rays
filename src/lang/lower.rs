//! Lowers evaluated blocks into the scene IR, validating every property.

use std::collections::HashMap;
use std::rc::Rc;
use std::mem::{discriminant, Discriminant};

use glam::{DMat4, DQuat, DVec3};

use super::error::{suggest, Error, Span};
use super::eval::{Block, Item, Value};
use super::trace::{self, Returns};
use crate::func::{Func, Op};
use crate::scene::*;

const GEOMETRY: &[&str] = &["sphere", "box", "cylinder", "cone", "plane", "torus", "blob", "isosurface", "mesh", "sweep", "revolve", "loft", "patch", "height_field", "union", "intersection", "difference"];
const TRANSFORMS: &[&str] = &["translate", "rotate", "scale", "orient"];

pub fn srgb_to_linear(c: DVec3) -> DVec3 {
    let f = |v: f64| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    DVec3::new(f(c.x), f(c.y), f(c.z))
}

struct Lowerer {
    scene: Scene,
    /// Finds an existing identical material in constant time.
    material_index: HashMap<MaterialKey, usize>,
    meshes: MeshCache,
}

/// Makes every copy of the same mesh geometry share one `Scene::meshes`
/// entry: a mesh's geometry gets an id from its content (its vertices,
/// triangles, `smooth`, and the ids of the meshes inside it), so copies
/// (`blade { translate ... }`) and repeated calls of a function with the
/// same arguments are found without rebuilding anything.
#[derive(Default)]
struct MeshCache {
    /// Content key → geometry id.
    ids: HashMap<Vec<u64>, u32>,
    /// Child mesh blocks already keyed. The blocks live as long as the
    /// lowering (the root holds them), so their addresses are stable.
    by_block: HashMap<*const Block, u32>,
    /// Geometry id (without the block's own transforms) → scene mesh.
    scene_mesh: HashMap<u32, usize>,
}

/// Properties that define a mesh's geometry.
const MESH_PARAMS: &[&str] = &["vertex", "vertices", "triangle", "triangles", "smooth", "mesh", "sweep", "revolve", "loft", "patch", "height_field"];
/// Properties that define a sweep's geometry.
const SWEEP_PARAMS: &[&str] = &["path", "radius", "profile", "sides", "segments", "taper", "twist", "caps"];
/// Properties that define a revolve's geometry.
const REVOLVE_PARAMS: &[&str] = &["profile", "angle", "sides", "segments", "caps"];
/// Properties that define a loft's geometry.
const LOFT_PARAMS: &[&str] = &["path", "profiles", "positions", "sides", "segments", "caps"];
/// Properties that define a Bézier patch.
const PATCH_PARAMS: &[&str] = &["points", "steps"];
/// Properties that define a height field.
const HEIGHT_FIELD_PARAMS: &[&str] = &["image", "function", "size", "resolution", "smooth"];

thread_local! {
    /// The scene file's folder, where relative image paths start.
    static SCENE_DIR: std::cell::RefCell<std::path::PathBuf> = std::cell::RefCell::new(std::path::PathBuf::from("."));
    /// Optional sandbox root: when set, relative image paths must resolve inside it.
    static SCENE_ROOT: std::cell::RefCell<Option<std::path::PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Run `f` with relative paths read from `dir`.
pub fn with_scene_dir<R>(dir: &std::path::Path, f: impl FnOnce() -> R) -> R {
    struct Reset(std::path::PathBuf);
    impl Drop for Reset {
        fn drop(&mut self) {
            SCENE_DIR.with(|d| *d.borrow_mut() = std::mem::take(&mut self.0));
        }
    }
    let old = SCENE_DIR.with(|d| d.replace(dir.to_path_buf()));
    let _reset = Reset(old);
    f()
}

/// Run `f` restricting relative image paths to remain inside `root`.
pub fn with_scene_root<R>(root: &std::path::Path, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<std::path::PathBuf>);
    impl Drop for Reset {
        fn drop(&mut self) {
            SCENE_ROOT.with(|r| *r.borrow_mut() = self.0.take());
        }
    }
    let old = SCENE_ROOT.with(|r| r.replace(Some(root.to_path_buf())));
    let _reset = Reset(old);
    f()
}

/// Blocks that become triangle meshes.
fn is_mesh_kind(kind: &str) -> bool {
    matches!(kind, "mesh" | "sweep" | "revolve" | "loft" | "patch" | "height_field")
}

/// The properties that define a mesh-like block's geometry.
fn mesh_params(kind: &str) -> &'static [&'static str] {
    match kind {
        "sweep" => SWEEP_PARAMS,
        "revolve" => REVOLVE_PARAMS,
        "loft" => LOFT_PARAMS,
        "patch" => PATCH_PARAMS,
        "height_field" => HEIGHT_FIELD_PARAMS,
        _ => MESH_PARAMS,
    }
}

/// A mesh being built, in its own space.
#[derive(Default)]
struct Geom {
    positions: Vec<DVec3>,
    /// Empty, or one per position.
    normals: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
}

impl Geom {
    /// Append `g` moved by `m`. When one side is smooth and the other flat,
    /// the flat one's vertices are split per triangle and given its face
    /// normals, so both keep their look.
    fn append(&mut self, mut g: Geom, m: &DMat4) {
        let lin = glam::DMat3::from_mat4(*m);
        let nm = lin.inverse().transpose();
        for p in &mut g.positions {
            *p = m.transform_point3(*p);
        }
        for n in &mut g.normals {
            *n = (nm * *n).normalize_or_zero();
        }
        if lin.determinant() < 0.0 {
            for t in &mut g.tris {
                t.swap(1, 2);
            }
        }
        if self.normals.is_empty() != g.normals.is_empty() && !(self.tris.is_empty() && self.positions.is_empty()) {
            if self.normals.is_empty() {
                self.split_flat();
            } else {
                g.split_flat();
            }
        }
        let base = self.positions.len() as u32;
        self.positions.extend(g.positions);
        self.normals.extend(g.normals);
        self.tris.extend(g.tris.iter().map(|t| t.map(|i| i + base)));
    }

    fn split_flat(&mut self) {
        let mut out = Geom::default();
        for t in &self.tris {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            let base = out.positions.len() as u32;
            out.positions.extend([a, b, c]);
            out.normals.extend([n, n, n]);
            out.tris.push([base, base + 1, base + 2]);
        }
        *self = out;
    }

    /// Vertex normals: face normals weighted by the corner angle at the
    /// vertex, so how quads are split into triangles doesn't matter.
    fn smooth(&mut self) {
        let mut n = vec![DVec3::ZERO; self.positions.len()];
        for t in &self.tris {
            let p = t.map(|i| self.positions[i as usize]);
            let face = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
            if face == DVec3::ZERO {
                continue; // no area, no direction (e.g. where a taper ends in a point)
            }
            for k in 0..3 {
                let (e1, e2) = (p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]);
                n[t[k] as usize] += face * e1.angle_between(e2);
            }
        }
        self.normals = n.into_iter().map(|v| v.normalize_or_zero()).collect();
    }
}

/// Key words for `MeshCache` content keys.
fn key_value(k: &mut Vec<u64>, v: &Value, cache: &mut MeshCache) {
    let bits = |x: f64| (x + 0.0).to_bits();
    match v {
        Value::Num(n) => k.extend([1, bits(*n)]),
        Value::Vec(v) => k.extend([2, bits(v.x), bits(v.y), bits(v.z)]),
        Value::Bool(b) => k.extend([3, *b as u64]),
        Value::List(l) => {
            k.extend([4, l.len() as u64]);
            for x in l.iter() {
                key_value(k, x, cache);
            }
        }
        Value::Block(b) if is_mesh_kind(&b.kind) => k.extend([5, mesh_id(b, true, cache) as u64]),
        Value::Spline(s) => {
            k.extend([7, s.closed as u64, s.points.len() as u64]);
            k.extend(s.points.iter().flat_map(|p| p.to_array()).map(bits));
        }
        Value::Str(s) => {
            k.extend([8, s.len() as u64]);
            k.extend(s.bytes().map(|b| b as u64));
        }
        Value::Func(f) => k.extend([9, Rc::as_ptr(f) as usize as u64]),
        // anything else fails when the mesh is built, which ends lowering
        _ => k.push(6),
    }
}

/// The geometry id of a mesh block, with or without its own transforms
/// (a mesh inside another is moved by its transforms; a placed one is an
/// instance, and its transforms aren't part of its geometry).
fn mesh_id(b: &Rc<Block>, with_transforms: bool, cache: &mut MeshCache) -> u32 {
    if with_transforms && let Some(&id) = cache.by_block.get(&Rc::as_ptr(b)) {
        return id;
    }
    let id = mesh_id_of(b, with_transforms, cache);
    if with_transforms {
        cache.by_block.insert(Rc::as_ptr(b), id);
    }
    id
}

fn mesh_id_of(b: &Block, with_transforms: bool, cache: &mut MeshCache) -> u32 {
    let params = mesh_params(&b.kind);
    let mut k = vec![1000 + ["mesh", "sweep", "revolve", "loft", "patch", "height_field"].iter().position(|m| *m == b.kind).unwrap_or(0) as u64];
    for it in &b.items {
        let tag = match params.iter().position(|p| *p == it.key) {
            Some(i) => i as u64,
            None if with_transforms && TRANSFORMS.contains(&it.key.as_str()) => 100 + TRANSFORMS.iter().position(|p| *p == it.key).unwrap() as u64,
            // Top-level placements share geometry across different materials and transforms;
            // any other (invalid) key is hashed so it cannot hit a valid cache entry and skip validation.
            None if !with_transforms && (it.key == "material" || TRANSFORMS.contains(&it.key.as_str())) => continue,
            None => {
                k.extend([200, it.key.len() as u64]);
                k.extend(it.key.bytes().map(|b| b as u64));
                continue;
            }
        };
        k.push(tag);
        key_value(&mut k, &it.value, cache);
    }
    let next = cache.ids.len() as u32;
    *cache.ids.entry(k).or_insert(next)
}

/// A vertex index: a whole number from 0 up.
fn index(it: &Item, x: f64) -> Result<u32, Error> {
    if x >= 0.0 && x.fract() == 0.0 && x < u32::MAX as f64 {
        Ok(x as u32)
    } else {
        Err(Error::new(it.span, format!("vertex indices must be whole numbers from 0 up, got {x}")))
    }
}

/// `<a, b, c>` or `[a, b, c]`.
fn triangle(it: &Item, v: &Value) -> Result<[u32; 3], Error> {
    match v {
        Value::Vec(v) => Ok([index(it, v.x)?, index(it, v.y)?, index(it, v.z)?]),
        Value::List(l) if l.len() == 3 => {
            let mut t = [0; 3];
            for (i, x) in l.iter().enumerate() {
                match x {
                    Value::Num(n) => t[i] = index(it, *n)?,
                    v => return Err(Error::new(it.span, format!("vertex indices must be numbers, got a {}", v.type_name()))),
                }
            }
            Ok(t)
        }
        v => Err(Error::new(it.span, format!("a triangle is three vertex indices <a, b, c>, got a {}", v.type_name()))),
    }
}

/// The geometry of a `mesh` or `sweep` block, in its own space.
fn geometry_of(b: &Block) -> Result<Geom, Error> {
    match b.kind.as_str() {
        "sweep" => sweep_geometry(b),
        "revolve" => revolve_geometry(b),
        "loft" => loft_geometry(b),
        "patch" => patch_geometry(b),
        "height_field" => height_field_geometry(b),
        _ => mesh_geometry(b),
    }
}

/// A positive whole number.
fn count(it: &Item, min: f64, max: f64) -> Result<usize, Error> {
    let n = as_num(it)?;
    if n.fract() != 0.0 || n < min || n > max {
        return Err(Error::new(it.span, format!("`{}` must be a whole number from {min} to {max}, got {n}", it.key)));
    }
    Ok(n as usize)
}

/// A 2D outline for `sweep`, `revolve` and `loft`.
struct Outline {
    pts: Vec<(f64, f64)>,
    /// A loop (the last point joins the first).
    closed: bool,
    /// Corners stay sharp (each edge gets its own vertices).
    sharp: bool,
}

/// How a plain list of points is read as an outline.
#[derive(Clone, Copy, PartialEq)]
enum Lists {
    /// Always a closed outline (`sweep`, `loft`).
    Closed,
    /// An open line, unless the last point repeats the first (`revolve`).
    OpenUnlessRepeated,
}

/// Read an outline from `v` (a list of corners or a spline), given in the
/// property `key` at `span`. Splines are cut into `n` pieces.
fn outline(span: Span, key: &str, v: &Value, n: usize, lists: Lists) -> Result<Outline, Error> {
    match v {
        Value::List(l) => {
            let mut pts = Vec::new();
            for (i, v) in l.iter().enumerate() {
                match v {
                    Value::Vec(v) if v.is_finite() => pts.push((v.x, v.y)),
                    v => return Err(Error::new(span, format!("`{key}` needs corners <x, y, 0>, but item {i} is a {}", v.type_name()))),
                }
            }
            let closed = match lists {
                Lists::Closed => true,
                Lists::OpenUnlessRepeated => {
                    let repeated = pts.len() > 1 && pts[0] == pts[pts.len() - 1];
                    if repeated {
                        pts.pop();
                    }
                    repeated
                }
            };
            pts.dedup();
            if closed && pts.len() < 3 {
                let mut e = Error::new(span, format!("a closed `{key}` outline needs at least 3 corners, got {}", pts.len()));
                if lists == Lists::Closed {
                    e = Error::new(span, format!("a `{key}` list is a closed outline and needs at least 3 corners, got {}", pts.len()))
                        .hint(format!("for a flat strip, use an open spline: `{key} spline([<-0.1, 0, 0>, <0.1, 0, 0>])`"));
                }
                return Err(e);
            }
            if pts.len() < 2 {
                return Err(Error::new(span, format!("`{key}` needs at least 2 different points, got {}", pts.len())));
            }
            Ok(Outline { pts, closed, sharp: true })
        }
        Value::Spline(s) => {
            let m = if s.closed { n } else { n + 1 };
            let pts = (0..m).map(|i| {
                let q = s.at(i as f64 / n as f64);
                (q.x, q.y)
            });
            Ok(Outline { pts: pts.collect(), closed: s.closed, sharp: false })
        }
        v => Err(Error::new(span, format!("`{key}` must be a list of corners or a spline, got a {}", v.type_name()))),
    }
}

/// Turn a closed outline counter-clockwise (keeping its first point
/// first), so surfaces built from it face out. Errors if it has no area.
fn counter_clockwise(o: &mut Outline, span: Span) -> Result<(), Error> {
    let area = crate::spline::signed_area(&o.pts);
    if area.abs() < 1e-18 {
        return Err(Error::new(span, "the profile has no area: its points are all on one line")
            .hint("give corners as <x, y, 0>: x across the path, y up from it"));
    }
    if area < 0.0 {
        o.pts[1..].reverse();
    }
    Ok(())
}

/// A sheet of quads over a grid: `steps` steps of rows (plus one more row
/// unless `wrap_rows`, where the last step joins the first row), each row
/// holding the columns `cols`; column ends join if `wrap_cols`. `pos` places
/// (row, column). Columns where `weld` is true are one vertex shared by every
/// row (a point on an axis). Quads face along d(column) × d(row), or the
/// other way if `flip`.
#[allow(clippy::too_many_arguments)]
fn grid(
    g: &mut Geom,
    steps: usize,
    wrap_rows: bool,
    cols: &[usize],
    wrap_cols: bool,
    flip: bool,
    pos: impl Fn(usize, usize) -> DVec3,
    weld: impl Fn(usize) -> bool,
) {
    let rows = if wrap_rows { steps } else { steps + 1 };
    let w = cols.len();
    let mut idx = Vec::with_capacity(rows * w);
    let mut welded: Vec<Option<u32>> = vec![None; w];
    for i in 0..rows {
        for (k, &c) in cols.iter().enumerate() {
            let shared = if weld(c) { welded[k] } else { None };
            let id = shared.unwrap_or_else(|| {
                g.positions.push(pos(i, c));
                g.positions.len() as u32 - 1
            });
            if weld(c) {
                welded[k] = Some(id);
            }
            idx.push(id);
        }
    }
    for i in 0..steps {
        let (r0, r1) = (i, (i + 1) % rows);
        for k in 0..w {
            let k1 = if k + 1 < w { k + 1 } else if wrap_cols { 0 } else { continue };
            let (a, b) = (idx[r0 * w + k], idx[r0 * w + k1]);
            let (c, d) = (idx[r1 * w + k1], idx[r1 * w + k]);
            for t in [[a, b, c], [a, c, d]] {
                if t[0] != t[1] && t[1] != t[2] && t[0] != t[2] {
                    g.tris.push(if flip { [t[0], t[2], t[1]] } else { t });
                }
            }
        }
    }
}

/// A grid over an outline: one sheet for a smooth outline, or one per edge
/// for a sharp one, so its corners stay crisp.
fn outline_grid(g: &mut Geom, o: &Outline, steps: usize, wrap_rows: bool, flip: bool, pos: impl Fn(usize, usize) -> DVec3, weld: impl Fn(usize) -> bool) {
    let np = o.pts.len();
    if o.sharp {
        let edges = if o.closed { np } else { np - 1 };
        for e in 0..edges {
            grid(g, steps, wrap_rows, &[e, (e + 1) % np], false, flip, &pos, &weld);
        }
    } else {
        grid(g, steps, wrap_rows, &(0..np).collect::<Vec<_>>(), o.closed, flip, &pos, &weld);
    }
}

/// Flat caps: the polygon `pts`, placed by `place`, at each of `ends`
/// (where, flipped?). Appended with their own face normals.
fn caps(g: &mut Geom, pts: &[(f64, f64)], ends: &[(usize, bool)], place: impl Fn(usize, (f64, f64)) -> DVec3) {
    let tri = crate::spline::triangulate(pts);
    let mut cap = Geom::default();
    for &(i, flip) in ends {
        let base = cap.positions.len() as u32;
        cap.positions.extend(pts.iter().map(|&p| place(i, p)));
        cap.tris.extend(tri.iter().map(|t| {
            let t = t.map(|k| k + base);
            if flip { [t[0], t[2], t[1]] } else { t }
        }));
    }
    cap.smooth(); // each cap is flat, so this is its face normal
    g.append(cap, &DMat4::IDENTITY);
}

/// A `path` property: a spline, or a list of points made into one.
fn path_of(b: &Block, kind: &str) -> Result<crate::spline::Spline, Error> {
    let Some(pit) = b.items.iter().rev().find(|i| i.key == "path") else {
        return Err(Error::new(b.span, format!("`{kind}` needs a `path`")).hint("`path spline([<0, 0, 0>, <0, 1, 0>, <1, 2, 0>])`"));
    };
    match &pit.value {
        Value::Spline(s) => Ok((**s).clone()),
        Value::List(l) => super::eval::spline_from(l, false, pit.span),
        v => Err(Error::new(pit.span, format!("`path` must be a spline, got a {}", v.type_name()))
            .hint("`path spline([<0, 0, 0>, <0, 1, 0>, <1, 2, 0>])`")),
    }
}

/// `caps true|false`, default true.
fn caps_flag(b: &Block) -> Result<bool, Error> {
    match b.items.iter().rev().find(|i| i.key == "caps") {
        Some(it) => match &it.value {
            Value::Bool(v) => Ok(*v),
            v => Err(Error::new(it.span, format!("`caps` must be true or false, got a {}", v.type_name()))),
        },
        None => Ok(true),
    }
}

/// Default steps along a path: 12 per span between its points.
fn path_segments(path: &crate::spline::Spline, min: usize) -> usize {
    let spans = if path.closed { path.points.len() } else { path.points.len() - 1 };
    (12 * spans).clamp(min, 2000)
}

/// `sweep`: a profile moved along a path, as a mesh.
fn sweep_geometry(b: &Block) -> Result<Geom, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let path = path_of(b, "sweep")?;
    let sides = get("sides").map(|it| count(it, 3.0, 1024.0)).transpose()?;
    let segments = match get("segments") {
        Some(it) => count(it, 1.0, 100_000.0)?,
        None => path_segments(&path, 16),
    };
    let taper = match get("taper") {
        Some(it) => {
            let t = as_num(it)?;
            if t < 0.0 {
                return Err(Error::new(it.span, format!("`taper` is the size at the end of the path (1 = no change), and can't be negative, got {t}")));
            }
            t
        }
        None => 1.0,
    };
    let twist = get("twist").map(as_num).transpose()?.unwrap_or(0.0).to_radians();
    let caps_on = caps_flag(b)?;

    let mut prof = match (get("radius"), get("profile")) {
        (Some(_), Some(p)) => return Err(Error::new(p.span, "give a sweep either `radius` (a round tube) or `profile`, not both")),
        (None, None) => {
            return Err(Error::new(b.span, "`sweep` needs a `radius` (a round tube) or a `profile`")
                .hint("`radius 0.05`, or `profile [<-0.1, 0, 0>, <0.1, 0, 0>, <0, 0.15, 0>]` (x and y of each corner)"))
        }
        (Some(r), None) => {
            let r = positive(r, as_num(r)?)?;
            let n = sides.unwrap_or(16);
            let pts = (0..n).map(|i| {
                let a = i as f64 / n as f64 * std::f64::consts::TAU;
                (r * a.cos(), r * a.sin())
            });
            Outline { pts: pts.collect(), closed: true, sharp: false }
        }
        (None, Some(p)) => {
            let n = sides.unwrap_or(if matches!(&p.value, Value::Spline(s) if s.closed) { 24 } else { 8 });
            outline(p.span, "profile", &p.value, n, Lists::Closed)?
        }
    };
    if prof.closed {
        counter_clockwise(&mut prof, get("profile").map(|i| i.span).unwrap_or(b.span))?;
    }

    let frames = path.frames(segments);
    let ring = |i: usize, (x, y): (f64, f64)| -> DVec3 {
        let f = &frames[i];
        let u = i as f64 / segments as f64;
        let (sn, cs) = (twist * u).sin_cos();
        let k = 1.0 + (taper - 1.0) * u;
        f.p + (f.r * (x * cs - y * sn) + f.s * (x * sn + y * cs)) * k
    };
    let mut g = Geom::default();
    outline_grid(&mut g, &prof, segments, path.closed, false, |i, c| ring(i, prof.pts[c]), |_| false);
    g.smooth();
    if caps_on && prof.closed && !path.closed {
        caps(&mut g, &prof.pts, &[(0, true), (segments, false)], ring);
    }
    Ok(g)
}

/// `revolve`: an outline spun around the Y axis (a lathe).
fn revolve_geometry(b: &Block) -> Result<Geom, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let Some(p) = get("profile") else {
        return Err(Error::new(b.span, "`revolve` needs a `profile`: the outline to spin around the Y axis")
            .hint("`profile [<0, 0, 0>, <0.3, 0, 0>, <0.25, 0.5, 0>, <0.1, 0.8, 0>]` (x = distance from the axis, y = height)"));
    };
    let angle = match get("angle") {
        Some(it) => {
            let a = as_num(it)?;
            if !(a > 0.0 && a <= 360.0) {
                return Err(Error::new(it.span, format!("`angle` must be more than 0 and at most 360 degrees, got {a}")));
            }
            a
        }
        None => 360.0,
    };
    let full = angle == 360.0;
    let segments = match get("segments") {
        Some(it) => count(it, if full { 3.0 } else { 1.0 }, 100_000.0)?,
        None => ((angle / 7.5).ceil() as usize).max(2),
    };
    let sides = get("sides").map(|it| count(it, 2.0, 1024.0)).transpose()?;
    let caps_on = caps_flag(b)?;

    // control points must stay on the +x side of the axis
    let corners: Vec<DVec3> = match &p.value {
        Value::List(l) => l.iter().filter_map(|v| if let Value::Vec(v) = v { Some(*v) } else { None }).collect(),
        Value::Spline(s) => s.points.clone(),
        _ => Vec::new(),
    };
    if let Some(bad) = corners.iter().find(|v| v.x < 0.0) {
        return Err(Error::new(p.span, format!("the profile crosses the Y axis: the point <{}, {}, {}> has x = {}", bad.x, bad.y, bad.z, bad.x))
            .hint("a revolve spins the outline around the Y axis, and x is the distance from it: keep x at 0 or more"));
    }
    let n = sides.unwrap_or(if matches!(&p.value, Value::Spline(s) if s.closed) { 32 } else { 24 });
    // an open spline ending on the axis meets it square (as if mirrored
    // across it), so the pole is smooth rather than a point
    let mut value = p.value.clone();
    if let Value::Spline(s) = &p.value
        && !s.closed
    {
        let pts = &s.points;
        let mirror = |a: DVec3, b: DVec3| (a.x == 0.0).then_some(DVec3::new(-b.x, b.y, b.z));
        let (before, after) = (mirror(pts[0], pts[1]), mirror(pts[pts.len() - 1], pts[pts.len() - 2]));
        if before.is_some() || after.is_some() {
            value = Value::Spline(Rc::new(crate::spline::Spline::with_ends(pts.clone(), false, before, after)));
        }
    }
    let mut prof = outline(p.span, "profile", &value, n, Lists::OpenUnlessRepeated)?;
    for q in &mut prof.pts {
        q.0 = q.0.max(0.0); // a spline may dip a hair past the axis
    }
    let extent = prof.pts.iter().fold(0.0f64, |m, q| m.max(q.0.abs()).max(q.1.abs()));
    let eps = 1e-9 * extent.max(1.0);
    let on_axis = |q: (f64, f64)| q.0 <= eps;
    if prof.pts.iter().all(|&q| on_axis(q)) {
        return Err(Error::new(p.span, "the profile lies on the Y axis, so spinning it makes nothing")
            .hint("x is the distance from the axis: give some points an x above 0"));
    }
    // an open outline from the axis back to the axis bounds a solid, so
    // orient it like a closed one
    let solid = prof.closed || (on_axis(prof.pts[0]) && on_axis(prof.pts[prof.pts.len() - 1]));
    if prof.closed {
        counter_clockwise(&mut prof, p.span)?;
    } else if solid && crate::spline::signed_area(&prof.pts) < 0.0 {
        prof.pts.reverse();
    }

    let step = angle.to_radians() / segments as f64;
    // `rotate <0, a, 0>` turns +x toward -z: so does this
    let place = |i: usize, (x, y): (f64, f64)| -> DVec3 {
        let (sn, cs) = (step * i as f64).sin_cos();
        DVec3::new(x * cs, y, -x * sn)
    };
    let mut g = Geom::default();
    outline_grid(&mut g, &prof, segments, full, true, |i, c| place(i, prof.pts[c]), |c| on_axis(prof.pts[c]));
    g.smooth();
    if caps_on && solid && !full {
        let mut pts = prof.pts.clone();
        if !prof.closed {
            pts.dedup_by(|a, b| on_axis(*a) && on_axis(*b));
        }
        if pts.len() >= 3 && crate::spline::signed_area(&pts).abs() > 1e-18 {
            caps(&mut g, &pts, &[(0, false), (segments, true)], place);
        }
    }
    Ok(g)
}

/// Points evenly spaced by distance along a polyline (or loop).
fn resample(pts: &[(f64, f64)], closed: bool, n: usize) -> Vec<(f64, f64)> {
    let mut ring: Vec<DVec3> = pts.iter().map(|&(x, y)| DVec3::new(x, y, 0.0)).collect();
    if closed {
        ring.push(ring[0]);
    }
    let mut acc = vec![0.0];
    for w in ring.windows(2) {
        acc.push(acc[acc.len() - 1] + (w[1] - w[0]).length());
    }
    let total = acc[acc.len() - 1];
    let m = if closed { n } else { n + 1 };
    let mut out = Vec::with_capacity(m);
    let mut j = 0;
    for i in 0..m {
        let d = total * i as f64 / n as f64;
        while j + 2 < acc.len() && acc[j + 1] < d {
            j += 1;
        }
        let span = acc[j + 1] - acc[j];
        let t = if span > 0.0 { ((d - acc[j]) / span).clamp(0.0, 1.0) } else { 0.0 };
        let q = ring[j].lerp(ring[j + 1], t);
        out.push((q.x, q.y));
    }
    out
}

/// `loft`: a skin through several outlines placed along a path.
fn loft_geometry(b: &Block) -> Result<Geom, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let path = path_of(b, "loft")?;
    if path.closed {
        return Err(Error::new(get("path").unwrap().span, "a loft's `path` must be open: it runs from the first profile to the last")
            .hint("for a ring with the same outline all round, use `sweep` with a closed path"));
    }
    let Some(pit) = get("profiles") else {
        return Err(Error::new(b.span, "`loft` needs `profiles`: the outlines it passes through, in order along the path")
            .hint("`profiles [[<-1, -1, 0>, <1, -1, 0>, <1, 1, 0>, <-1, 1, 0>], spline([<1, 0, 0>, <0, 1, 0>, <-1, 0, 0>, <0, -1, 0>], true)]`"));
    };
    let Value::List(list) = &pit.value else {
        return Err(Error::new(pit.span, format!("`profiles` must be a list of outlines, got a {}", pit.value.type_name())));
    };
    if list.len() < 2 {
        return Err(Error::new(pit.span, format!("a loft needs at least 2 profiles, got {}", list.len()))
            .hint("with one outline all the way along, use `sweep`"));
    }
    let sides = get("sides").map(|it| count(it, 2.0, 1024.0)).transpose()?;
    let segments = match get("segments") {
        Some(it) => count(it, 1.0, 100_000.0)?,
        None => path_segments(&path, 16).max(12 * (list.len() - 1)).min(2000),
    };
    let caps_on = caps_flag(b)?;

    // where along the path each profile sits
    let at: Vec<f64> = match get("positions") {
        Some(it) => {
            let Value::List(l) = &it.value else {
                return Err(Error::new(it.span, format!("`positions` must be a list of numbers from 0 to 1, got a {}", it.value.type_name())));
            };
            if l.len() != list.len() {
                return Err(Error::new(it.span, format!("`positions` has {} numbers but there are {} profiles: give one per profile", l.len(), list.len())));
            }
            let mut at = Vec::new();
            for v in l.iter() {
                match v {
                    Value::Num(u) if (0.0..=1.0).contains(u) && at.last().is_none_or(|&prev| *u > prev) => at.push(*u),
                    _ => return Err(Error::new(it.span, "`positions` must be numbers from 0 to 1 that go up, one per profile")
                        .hint("0 is the start of the path and 1 its end, e.g. `positions [0, 0.7, 1]`")),
                }
            }
            at
        }
        None => (0..list.len()).map(|k| k as f64 / (list.len() - 1) as f64).collect(),
    };

    let key = |k: usize| format!("profiles[{k}]");
    let n = sides.unwrap_or(32);
    let mut profs = Vec::new();
    for (k, v) in list.iter().enumerate() {
        let mut o = outline(pit.span, &key(k), v, n, Lists::Closed)?;
        if o.closed {
            counter_clockwise(&mut o, pit.span)?;
        }
        profs.push(o);
    }
    if profs.iter().any(|o| o.closed != profs[0].closed) {
        return Err(Error::new(pit.span, "a loft's profiles must all be closed outlines or all open strips")
            .hint("lists are closed outlines; `spline([...], true)` is closed, `spline([...])` open"));
    }
    let closed = profs[0].closed;
    // the same corners everywhere keep them sharp; otherwise even points
    let sharp = profs.iter().all(|o| o.sharp && o.pts.len() == profs[0].pts.len());
    if !sharp {
        for o in &mut profs {
            if o.sharp || o.pts.len() != n + !closed as usize {
                o.pts = resample(&o.pts, closed, n);
            }
            o.sharp = false;
        }
    }
    let np = profs[0].pts.len();
    // start each loop at the point nearest the previous loop's start (by
    // the best cyclic shift), so the skin doesn't twist
    if closed {
        for k in 1..profs.len() {
            let (prev, cur) = (&profs[k - 1].pts, &profs[k].pts);
            let cost = |s: usize| -> f64 {
                (0..np).map(|i| {
                    let (a, b) = (prev[i], cur[(i + s) % np]);
                    (a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)
                }).sum()
            };
            let best = (0..np).min_by(|&a, &b| cost(a).total_cmp(&cost(b))).unwrap_or(0);
            profs[k].pts.rotate_left(best);
        }
    }

    // each corner follows a smooth curve from profile to profile
    // (Catmull–Rom with uneven spacing), held steady outside the positions
    let blend = |u: f64, c: usize| -> (f64, f64) {
        let u = u.clamp(at[0], at[at.len() - 1]);
        let k = at.windows(2).position(|w| u <= w[1]).unwrap_or(at.len() - 2);
        let p = |k: usize| DVec3::new(profs[k].pts[c].0, profs[k].pts[c].1, 0.0);
        let slope = |k: usize| {
            let (a, z) = (k.saturating_sub(1), (k + 1).min(at.len() - 1));
            (p(z) - p(a)) / (at[z] - at[a])
        };
        let h = at[k + 1] - at[k];
        let t = (u - at[k]) / h;
        let (t2, t3) = (t * t, t * t * t);
        let q = p(k) * (2.0 * t3 - 3.0 * t2 + 1.0)
            + slope(k) * h * (t3 - 2.0 * t2 + t)
            + p(k + 1) * (-2.0 * t3 + 3.0 * t2)
            + slope(k + 1) * h * (t3 - t2);
        (q.x, q.y)
    };
    let frames = path.frames(segments);
    let place = |i: usize, (x, y): (f64, f64)| -> DVec3 { frames[i].p + frames[i].r * x + frames[i].s * y };
    let rows: Vec<Vec<(f64, f64)>> = (0..=segments).map(|i| (0..np).map(|c| blend(i as f64 / segments as f64, c)).collect()).collect();
    let shape = Outline { pts: profs[0].pts.clone(), closed, sharp };
    let mut g = Geom::default();
    outline_grid(&mut g, &shape, segments, false, false, |i, c| place(i, rows[i][c]), |_| false);
    g.smooth();
    if caps_on && closed {
        for (i, flip) in [(0, true), (segments, false)] {
            caps(&mut g, &rows[i], &[(i, flip)], place);
        }
    }
    Ok(g)
}

/// `patch`: a bicubic Bézier patch (16 control points, 4 rows of 4), cut
/// into a grid of `steps` × `steps` quads with exact normals.
fn patch_geometry(b: &Block) -> Result<Geom, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let Some(pit) = get("points") else {
        return Err(Error::new(b.span, "`patch` needs `points`: 16 control points, 4 rows of 4")
            .hint("`points [<0, 0, 0>, <1, 0, 0>, <2, 0, 0>, <3, 0, 0>,  <0, 0, 1>, ...]` (row by row)"));
    };
    let Value::List(l) = &pit.value else {
        return Err(Error::new(pit.span, format!("`points` must be a list of 16 vectors, got a {}", pit.value.type_name())));
    };
    if l.len() != 16 {
        return Err(Error::new(pit.span, format!("`points` needs 16 control points (4 rows of 4), got {}", l.len())));
    }
    let mut c = [DVec3::ZERO; 16];
    for (i, v) in l.iter().enumerate() {
        match v {
            Value::Vec(p) if p.is_finite() => c[i] = *p,
            v => return Err(Error::new(pit.span, format!("`points` must hold vectors <x, y, z>, but item {i} is a {}", v.type_name()))),
        }
    }
    let steps = get("steps").map(|it| count(it, 1.0, 256.0)).transpose()?.unwrap_or(8);

    // Bernstein weights and their derivatives
    let basis = |t: f64| {
        let s = 1.0 - t;
        ([s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t], [-3.0 * s * s, 3.0 * s * (s - 2.0 * t), 3.0 * t * (2.0 * s - t), 3.0 * t * t])
    };
    // point, d/du, d/dv; u runs along a row, v from row to row
    let eval = |u: f64, v: f64| {
        let ((bu, du), (bv, dv)) = (basis(u), basis(v));
        let (mut p, mut pu, mut pv) = (DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
        for r in 0..4 {
            for k in 0..4 {
                let q = c[r * 4 + k];
                p += q * bu[k] * bv[r];
                pu += q * du[k] * bv[r];
                pv += q * bu[k] * dv[r];
            }
        }
        (p, pu, pv)
    };
    let size = c.iter().fold(0.0f64, |m, q| m.max(q.abs().max_element())).max(1e-300);
    let mut g = Geom::default();
    for j in 0..=steps {
        for i in 0..=steps {
            let (u, v) = (i as f64 / steps as f64, j as f64 / steps as f64);
            let (p, pu, pv) = eval(u, v);
            let mut n = pu.cross(pv);
            if n.length() < 1e-10 * size * size {
                // a collapsed edge (all of a row at one point): take the
                // normal from just inside the patch
                let e = 1e-4;
                let (_, pu, pv) = eval(u + if u < 0.5 { e } else { -e }, v + if v < 0.5 { e } else { -e });
                n = pu.cross(pv);
            }
            g.positions.push(p);
            g.normals.push(n.normalize_or_zero());
        }
    }
    let w = steps as u32 + 1;
    for j in 0..steps as u32 {
        for i in 0..steps as u32 {
            let (a, bb, cc, d) = (j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i);
            for t in [[a, bb, cc], [a, cc, d]] {
                let [p0, p1, p2] = t.map(|k| g.positions[k as usize]);
                if (p1 - p0).cross(p2 - p0).length() > 1e-14 * size * size {
                    g.tris.push(t);
                }
            }
        }
    }
    if g.tris.is_empty() {
        return Err(Error::new(pit.span, "the patch is flat to nothing: its control points don't span an area"));
    }
    Ok(g)
}

/// Heights on a grid, from 0 (low) to 1 (high), row by row: `nx` columns
/// along x, `nz` rows along z.
struct Heights {
    nx: usize,
    nz: usize,
    h: Vec<f64>,
    /// Exact slopes (d/dx, d/dz, per unit of `h`, in the field's meters),
    /// when a function gives them; otherwise normals come from neighbors.
    slopes: Option<Vec<(f64, f64)>>,
}

/// Most vertices along a side: 2049 × 2049 is 8 million triangles.
const MAX_FIELD_SIDE: usize = 2049;

/// A greyscale image's brightness, 0 to 1 (16-bit PNGs keep their
/// precision). Values are read as they are stored: no sRGB decoding,
/// as height maps hold heights, not colors.
/// Where the image `name` (relative to the scene file) is, checked to stay
/// inside the sandbox root when there is one.
pub fn image_path(name: &str, span: Span) -> Result<std::path::PathBuf, Error> {
    let path = SCENE_DIR.with(|d| d.borrow().join(name));
    let sandbox_root = SCENE_ROOT.with(|r| r.borrow().clone());
    if let Some(root) = sandbox_root {
        let p = std::path::Path::new(name);
        if p.is_absolute() || !p.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) {
            return Err(Error::new(span, format!("image path `{name}` must stay inside the workspace")));
        }
        let canon = std::fs::canonicalize(&path).map_err(|_| Error::new(span, format!("can't find the image `{name}`")))?;
        let canon_root = std::fs::canonicalize(&root).unwrap_or(root);
        if !canon.starts_with(&canon_root) || !canon.is_file() {
            return Err(Error::new(span, format!("image path `{name}` is outside the workspace")));
        }
    }
    Ok(path)
}

thread_local! {
    /// Textures read during this compile, by path: each file is read once.
    static TEXTURES: std::cell::RefCell<HashMap<std::path::PathBuf, crate::texture::TexRef>> = std::cell::RefCell::new(HashMap::new());
}

/// Forget the textures read so far (a new compile reads files afresh).
pub fn clear_textures() {
    TEXTURES.with(|t| t.borrow_mut().clear());
}

/// The image `name` for `image(...)`, read once per compile.
pub fn load_texture(name: &str, span: Span) -> Result<crate::texture::TexRef, Error> {
    let path = image_path(name, span)?;
    if let Some(t) = TEXTURES.with(|t| t.borrow().get(&path).cloned()) {
        return Ok(t);
    }
    let tex = crate::texture::Texture::load(&path)
        .map_err(|e| Error::new(span, e).hint("image paths are relative to the scene file; PNG (8 or 16 bits, grey, color, with or without alpha)"))?;
    let t = crate::texture::TexRef(std::sync::Arc::new(tex));
    TEXTURES.with(|m| m.borrow_mut().insert(path, t.clone()));
    Ok(t)
}

fn image_heights(it: &Item) -> Result<Heights, Error> {
    let name = as_str(it)?;
    let path = image_path(&name, it.span)?;
    let img = image::open(&path).map_err(|e| {
        let msg = match &e {
            image::ImageError::IoError(io) if io.kind() == std::io::ErrorKind::NotFound => format!("can't find the image `{}`", path.display()),
            e => format!("can't read the image `{}`: {e}", path.display()),
        };
        Error::new(it.span, msg).hint("image paths are relative to the scene file; height fields read PNG (8 or 16 bits, grey or color)")
    })?;
    let (nx, nz) = (img.width() as usize, img.height() as usize);
    if nx < 2 || nz < 2 {
        return Err(Error::new(it.span, format!("`{name}` is {nx}×{nz} pixels; a height field needs at least 2×2")));
    }
    if nx > MAX_FIELD_SIDE || nz > MAX_FIELD_SIDE {
        return Err(Error::new(it.span, format!("`{name}` is {nx}×{nz} pixels, more than a height field takes ({MAX_FIELD_SIDE} on a side)"))
            .hint("scale the image down; a vertex per pixel makes two triangles per pixel"));
    }
    let h = img.to_luma16().into_raw().into_iter().map(|v| v as f64 / 65535.0).collect();
    Ok(Heights { nx, nz, h, slopes: None })
}

/// Heights from a function of the point <x, 0, z> (in the field's own
/// meters), clamped to 0..1 like an image's brightness.
fn function_heights(it: &Item, size: DVec3, res: usize) -> Result<Heights, Error> {
    let f = match &it.value {
        Value::Func(f) => trace::compile(f, it.span, Returns::Number, "a height field function")?,
        v => {
            return Err(Error::new(it.span, format!("`function` needs a function, got a {}", v.type_name()))
                .hint("`fn hills(p) = 0.5 + 0.5 * fbm(p * 0.1, 5)` then `function hills`"))
        }
    };
    // `res` cells along the longer side, as square as the size allows
    let long = size.x.max(size.z);
    let nx = ((res as f64 * size.x / long).round() as usize).max(1) + 1;
    let nz = ((res as f64 * size.z / long).round() as usize).max(1) + 1;
    use crate::func::Dual;
    use rayon::prelude::*;
    let vals: Vec<(f64, (f64, f64))> = (0..nx * nz)
        .into_par_iter()
        .map(|i| {
            let (x, z) = field_xz(i % nx, i / nx, nx, nz, size);
            let d = f.eval([Dual::var(x, 0), Dual { v: 0.0, g: DVec3::ZERO }, Dual::var(z, 2)]);
            if !d.v.is_finite() {
                (0.0, (0.0, 0.0))
            } else if d.v <= 0.0 || d.v >= 1.0 {
                (d.v.clamp(0.0, 1.0), (0.0, 0.0))
            } else {
                (d.v, (d.g.x, d.g.z))
            }
        })
        .collect();
    let (h, slopes) = vals.into_iter().unzip();
    Ok(Heights { nx, nz, h, slopes: Some(slopes) })
}

/// Where grid point (i, k) lies: x from -size.x/2 to size.x/2 left to right,
/// z from -size.z/2 to size.z/2 top row to bottom row.
fn field_xz(i: usize, k: usize, nx: usize, nz: usize, size: DVec3) -> (f64, f64) {
    ((i as f64 / (nx - 1) as f64 - 0.5) * size.x, (k as f64 / (nz - 1) as f64 - 0.5) * size.z)
}

/// A height field: a grid of heights (from an image or a function) as a
/// surface of triangles over `size.x` × `size.z`, centered on the origin,
/// from y = 0 (black, 0) to y = size.y (white, 1).
fn height_field_geometry(b: &Block) -> Result<Geom, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let size = match get("size") {
        Some(it) => {
            let s = as_vec(it)?;
            if s.x <= 0.0 || s.z <= 0.0 || s.y < 0.0 {
                return Err(Error::new(it.span, format!("`size` must be positive across (x and z) and not negative in height (y), got <{}, {}, {}>", s.x, s.y, s.z)));
            }
            s
        }
        None => {
            return Err(Error::new(b.span, "`height_field` needs a `size`: <width, height, depth> in meters")
                .hint("`size <100, 12, 100>`: 100 m square, white is 12 m high"))
        }
    };
    let smooth = match get("smooth") {
        Some(it) => match &it.value {
            Value::Bool(v) => *v,
            v => return Err(Error::new(it.span, format!("`smooth` must be true or false, got a {}", v.type_name()))),
        },
        None => true,
    };
    let field = match (get("image"), get("function")) {
        (Some(_), Some(f)) => {
            return Err(Error::new(f.span, "a height field takes its heights from an `image` or a `function`, not both"))
        }
        (Some(img), None) => {
            if let Some(r) = get("resolution") {
                return Err(Error::new(r.span, "`resolution` is for function height fields; an image has a vertex per pixel")
                    .hint("scale the image itself to change the detail"));
            }
            image_heights(img)?
        }
        (None, Some(f)) => {
            let res = get("resolution").map(|it| count(it, 1.0, (MAX_FIELD_SIDE - 1) as f64)).transpose()?.unwrap_or(256);
            function_heights(f, size, res)?
        }
        (None, None) => {
            return Err(Error::new(b.span, "`height_field` needs its heights: an `image` or a `function`")
                .hint("`image \"terrain.png\"` (a greyscale PNG), or `function hills` with `fn hills(p) = ...` returning 0 to 1"))
        }
    };
    let Heights { nx, nz, h, slopes } = field;
    let mut g = Geom::default();
    let (dx, dz) = (size.x / (nx - 1) as f64, size.z / (nz - 1) as f64);
    for k in 0..nz {
        for i in 0..nx {
            let (x, z) = field_xz(i, k, nx, nz, size);
            g.positions.push(DVec3::new(x, h[k * nx + i] * size.y, z));
            if smooth {
                let (sx, sz) = match &slopes {
                    Some(s) => s[k * nx + i],
                    None => {
                        // central differences (one-sided at the borders)
                        let at = |i: usize, k: usize| h[k * nx + i];
                        let (i0, i1) = (i.saturating_sub(1), (i + 1).min(nx - 1));
                        let (k0, k1) = (k.saturating_sub(1), (k + 1).min(nz - 1));
                        ((at(i1, k) - at(i0, k)) / ((i1 - i0) as f64 * dx), (at(i, k1) - at(i, k0)) / ((k1 - k0) as f64 * dz))
                    }
                };
                g.normals.push(DVec3::new(-sx * size.y, 1.0, -sz * size.y).normalize());
            }
        }
    }
    let w = nx as u32;
    for k in 0..nz as u32 - 1 {
        for i in 0..w - 1 {
            let (a, bb, c, d) = (k * w + i, k * w + i + 1, (k + 1) * w + i + 1, (k + 1) * w + i);
            // counter-clockwise seen from above (+y): a → d → c, a → c → b;
            // split along the diagonal that follows the surface better
            let (ha, hb, hc, hd) = (h[a as usize], h[bb as usize], h[c as usize], h[d as usize]);
            if (ha - hc).abs() <= (hb - hd).abs() {
                g.tris.push([a, d, c]);
                g.tris.push([a, c, bb]);
            } else {
                g.tris.push([a, d, bb]);
                g.tris.push([bb, d, c]);
            }
        }
    }
    Ok(g)
}

/// Build a mesh block's geometry in its own space (its transforms not
/// applied), with the meshes inside it merged in.
fn mesh_geometry(b: &Block) -> Result<Geom, Error> {
    let mut g = Geom::default();
    let mut tris: Vec<(&Item, [u32; 3])> = Vec::new();
    let mut smooth = false;
    let mut children = Vec::new();
    for it in &b.items {
        match it.key.as_str() {
            "vertex" => g.positions.push(as_vec(it)?),
            "vertices" => match &it.value {
                Value::List(l) => {
                    for (i, v) in l.iter().enumerate() {
                        match v {
                            Value::Vec(p) if p.is_finite() => g.positions.push(*p),
                            Value::Vec(_) => return Err(Error::new(it.span, format!("vertex {i} of `vertices` is infinite or not a number"))),
                            v => return Err(Error::new(it.span, format!("`vertices` must hold vectors <x, y, z>, but item {i} is a {}", v.type_name()))),
                        }
                    }
                }
                v => return Err(Error::new(it.span, format!("`vertices` must be a list of vectors, got a {}", v.type_name()))
                    .hint("`vertices [<0, 0, 0>, <1, 0, 0>, <0, 1, 0>]`, or one at a time: `vertex <0, 0, 0>`")),
            },
            "triangle" => tris.push((it, triangle(it, &it.value)?)),
            "triangles" => match &it.value {
                Value::List(l) => {
                    for v in l.iter() {
                        tris.push((it, triangle(it, v)?));
                    }
                }
                v => return Err(Error::new(it.span, format!("`triangles` must be a list of <a, b, c> index triples, got a {}", v.type_name()))),
            },
            "smooth" => {
                smooth = match &it.value {
                    Value::Bool(v) => *v,
                    v => return Err(Error::new(it.span, format!("`smooth` must be true or false, got a {}", v.type_name()))),
                }
            }
            "mesh" | "sweep" | "revolve" | "loft" | "patch" | "height_field" => match &it.value {
                Value::Block(c) if is_mesh_kind(&c.kind) => children.push(c.clone()),
                _ => return Err(Error::new(it.span, format!("`{}` inside `mesh` must be a block", it.key))),
            },
            _ => {}
        }
    }
    let n = g.positions.len();
    for (it, t) in &tris {
        if let Some(&bad) = t.iter().find(|&&i| i as usize >= n) {
            let msg = match n {
                0 => format!("a triangle uses vertex {bad}, but this mesh has no vertices"),
                1 => format!("a triangle uses vertex {bad}, but this mesh has 1 vertex (number 0)"),
                n => format!("a triangle uses vertex {bad}, but this mesh has {n} vertices (0 to {})", n - 1),
            };
            return Err(Error::new(it.span, msg).hint("vertices are numbered from 0, in the order they are given"));
        }
        g.tris.push(*t);
    }
    if smooth {
        g.smooth();
    }
    for c in children {
        if let Some(m) = c.items.iter().find(|i| i.key == "material") {
            return Err(Error::new(m.span, "a mesh inside another mesh can't have its own material")
                .hint("the whole mesh shares one: move `material` up to the outer `mesh`, or put the meshes in a `union`"));
        }
        let params = mesh_params(&c.kind);
        check_keys(&c, &[params, TRANSFORMS].concat(), false)?;
        let child = geometry_of(&c)?;
        g.append(child, &transforms(&c)?);
    }
    if g.tris.is_empty() {
        return Err(Error::new(b.span, "`mesh` has no triangles")
            .hint("add `vertex <x, y, z>` lines and `triangle <a, b, c>` lines (indices into the vertices, from 0), or put other meshes inside it"));
    }
    Ok(g)
}

#[derive(PartialEq, Eq, Hash)]
enum KeyPart {
    Bits(u64),
    Op(Discriminant<crate::func::Op>),
}

/// Everything that makes a material distinct, as hashable parts: numbers
/// by their bits (lowering rejects NaN and -0.0 is folded into 0.0, so bits
/// compare like `==`), and a
/// color function by its ops. Two materials get the same key exactly when
/// they are equal.
#[derive(PartialEq, Eq, Hash)]
struct MaterialKey(Vec<KeyPart>);

impl MaterialKey {
    fn of(m: &Material) -> MaterialKey {
        let mut k = Vec::with_capacity(16);
        // `+ 0.0` turns -0.0 into 0.0, which `==` treats as equal
        let num = |k: &mut Vec<KeyPart>, x: f64| k.push(KeyPart::Bits((x + 0.0).to_bits()));
        let tape = |k: &mut Vec<KeyPart>, func: &crate::func::Func| {
            k.push(KeyPart::Bits(func.ops.len() as u64));
            for op in &func.ops {
                k.push(KeyPart::Op(discriminant(op)));
                match op {
                    crate::func::Op::Const(c) => num(k, *c),
                    crate::func::Op::Powi(_, n) => k.push(KeyPart::Bits(*n as u64)),
                    crate::func::Op::Cellular(kind, ..) => k.push(KeyPart::Bits(*kind as u64)),
                    crate::func::Op::Image(t, ch, ..) => k.push(KeyPart::Bits((*t as u64) << 8 | *ch as u64)),
                    _ => {}
                }
                k.extend(op.args().iter().map(|&a| KeyPart::Bits(a as u64)));
            }
            k.extend(func.outputs.iter().map(|&o| KeyPart::Bits(o as u64)));
            for t in &func.textures {
                k.push(KeyPart::Bits(std::sync::Arc::as_ptr(&t.0) as usize as u64));
            }
        };
        let vec = |k: &mut Vec<KeyPart>, v: DVec3| {
            for x in v.to_array() {
                num(k, x);
            }
        };
        match &m.color {
            ColorSource::Solid { color } => {
                k.push(KeyPart::Bits(0));
                vec(&mut k, *color);
            }
            ColorSource::Checker { a, b, size } => {
                k.push(KeyPart::Bits(1));
                vec(&mut k, *a);
                vec(&mut k, *b);
                num(&mut k, *size);
            }
            ColorSource::Function { func } => {
                k.push(KeyPart::Bits(2));
                tape(&mut k, func);
            }
        }
        for x in [m.metallic, m.roughness, m.transmission, m.ior] {
            num(&mut k, x);
        }
        vec(&mut k, m.emission);
        if let Some(f) = &m.bump {
            k.push(KeyPart::Bits(3));
            tape(&mut k, f);
        }
        if let Some(f) = &m.displace {
            k.push(KeyPart::Bits(9));
            tape(&mut k, f);
        }
        for (tag, f) in [(4, &m.roughness_fn), (5, &m.metallic_fn), (6, &m.transmission_fn), (7, &m.emission_fn)] {
            if let Some(f) = f {
                k.push(KeyPart::Bits(tag));
                tape(&mut k, f);
            }
        }
        if let Some(l) = &m.layer {
            k.extend([KeyPart::Bits(8), KeyPart::Bits(l.base as u64), KeyPart::Bits(l.top as u64)]);
            num(&mut k, l.amount);
            if let Some(f) = &l.amount_fn {
                tape(&mut k, f);
            }
        }
        MaterialKey(k)
    }
}

/// A material property in [0, 1]: a number, or a function of the point
/// (clamped per point when rendered; `plain` keeps its default, for
/// previews). A function that doesn't depend on the point becomes a plain
/// number.
fn unit_or_fn(it: &Item, what: &str, plain: &mut f64, func: &mut Option<Func>) -> Result<(), Error> {
    *func = None;
    match &it.value {
        Value::Func(f) => {
            let f = trace::compile(f, it.span, Returns::Number, what)?;
            match f.ops[f.outputs[0] as usize] {
                Op::Const(c) if c.is_finite() => *plain = c.clamp(0.0, 1.0),
                Op::Const(_) => return Err(Error::new(it.span, format!("`{what}` evaluated to a non-finite number"))),
                _ => *func = Some(f),
            }
        }
        _ => *plain = unit(it, as_num(it)?)?,
    }
    Ok(())
}

pub fn lower(root: &Block) -> Result<Scene, Error> {
    let mut l = Lowerer {
        scene: Scene {
            settings: Settings::default(),
            camera: Camera::default(),
            sky: Sky::default(),
            lights: vec![],
            materials: vec![],
            meshes: vec![],
            objects: vec![],
        },
        material_index: HashMap::new(),
        meshes: MeshCache::default(),
    };
    let mut saw_camera = false;
    let default_mat = l.intern(Material::default());
    for item in &root.items {
        let b = match &item.value {
            Value::Block(b) => b,
            v => {
                return Err(Error::new(item.span, format!("unexpected property `{}` at the top level", item.key))
                    .hint(format!("top-level statements are blocks like `sphere {{ ... }}`, `camera {{ ... }}`; `{}` holds a {}", item.key, v.type_name())))
            }
        };
        match b.kind.as_str() {
            "camera" => {
                if saw_camera {
                    return Err(Error::new(item.span, "a scene can only have one camera"));
                }
                saw_camera = true;
                l.camera(b)?
            }
            "settings" => l.settings(b)?,
            "sky" => l.sky(b)?,
            "point_light" | "sun" | "sphere_light" | "rect_light" | "disk_light" => l.light(b)?,
            k if GEOMETRY.contains(&k) => {
                let node = l.geometry(b, DMat4::IDENTITY, default_mat)?;
                l.scene.objects.push(node);
            }
            "material" => {
                return Err(Error::new(item.span, "a material on its own does nothing")
                    .hint("put it inside an object: `sphere { radius 1 material { color #f00 } }`, or name it: `let red = material { ... }`"))
            }
            "params" => {
                return Err(Error::new(item.span, "a `params` block holds values to read, it isn't drawn")
                    .hint("name it and read it with a dot: `let oak = params { height 12 }`, then `oak.height`"))
            }
            other => return Err(Error::new(item.span, format!("`{other}` can't be used at the top level"))),
        }
    }
    Ok(l.scene)
}

/// Lower one shape on its own, for `trace`.
pub fn shape_scene(b: &Block) -> Result<Scene, Error> {
    if !GEOMETRY.contains(&b.kind.as_str()) {
        return Err(Error::new(b.span, format!("`trace` needs a shape, but this is a `{}` block", b.kind))
            .hint(format!("shapes are: {}", GEOMETRY.join(", "))));
    }
    let mut l = Lowerer {
        scene: Scene {
            settings: Settings::default(),
            camera: Camera::default(),
            sky: Sky::default(),
            lights: vec![],
            materials: vec![],
            meshes: vec![],
            objects: vec![],
        },
        material_index: HashMap::new(),
        meshes: MeshCache::default(),
    };
    let default_mat = l.intern(Material::default());
    let node = l.geometry(b, DMat4::IDENTITY, default_mat)?;
    l.scene.objects.push(node);
    Ok(l.scene)
}

/// Check that every item key in `b` is one of `allowed` (blocks of
/// geometry kinds are allowed separately when `children` is set).
fn check_keys(b: &Block, allowed: &[&str], children: bool) -> Result<(), Error> {
    for it in &b.items {
        if allowed.contains(&it.key.as_str()) {
            continue;
        }
        if children && GEOMETRY.contains(&it.key.as_str()) {
            continue;
        }
        let mut e = Error::new(it.span, format!("`{}` is not a property of `{}`", it.key, b.kind));
        if let Some(s) = suggest(&it.key, allowed.iter().copied()) {
            e = e.hint(format!("did you mean `{s}`? `{}` accepts: {}", b.kind, allowed.join(", ")));
        } else {
            e = e.hint(format!("`{}` accepts: {}", b.kind, allowed.join(", ")));
        }
        return Err(e);
    }
    Ok(())
}

/// Catches the results of 1/0, sqrt(-1) and the like.
fn finite(it: &Item, v: DVec3) -> Result<DVec3, Error> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(Error::new(it.span, format!("`{}` is infinite or not a number", it.key))
            .hint("check for division by zero, or the square root or logarithm of a negative number"))
    }
}

fn as_num(it: &Item) -> Result<f64, Error> {
    match &it.value {
        Value::Num(n) => finite(it, DVec3::splat(*n)).map(|v| v.x),
        v => Err(Error::new(it.span, format!("`{}` must be a number, got a {}", it.key, v.type_name()))),
    }
}

fn as_vec(it: &Item) -> Result<DVec3, Error> {
    match &it.value {
        Value::Vec(v) => finite(it, *v),
        v => Err(Error::new(it.span, format!("`{}` must be a vector <x, y, z>, got a {}", it.key, v.type_name()))),
    }
}

/// A vector, or a number meaning the same value on all three axes.
fn as_vec_or_num(it: &Item) -> Result<DVec3, Error> {
    match &it.value {
        Value::Num(n) => finite(it, DVec3::splat(*n)),
        _ => as_vec(it),
    }
}

fn as_color(it: &Item) -> Result<DVec3, Error> {
    match &it.value {
        Value::Vec(v) => finite(it, *v).map(srgb_to_linear),
        Value::Num(n) => finite(it, DVec3::splat(*n)).map(srgb_to_linear),
        v => Err(Error::new(it.span, format!("`{}` must be a color (#rrggbb, rgb(r, g, b) or <r, g, b>), got a {}", it.key, v.type_name()))),
    }
}

fn as_str(it: &Item) -> Result<String, Error> {
    match &it.value {
        Value::Str(s) => Ok(s.to_string()),
        v => Err(Error::new(it.span, format!("`{}` must be a string, got a {}", it.key, v.type_name()))),
    }
}

fn positive(it: &Item, v: f64) -> Result<f64, Error> {
    if v > 0.0 {
        Ok(v)
    } else {
        Err(Error::new(it.span, format!("`{}` must be greater than 0, got {v}", it.key)))
    }
}

fn unit(it: &Item, v: f64) -> Result<f64, Error> {
    if (0.0..=1.0).contains(&v) {
        Ok(v)
    } else {
        Err(Error::new(it.span, format!("`{}` must be between 0 and 1, got {v}", it.key)))
    }
}

/// Rotation taking +Y to `dir` (normalized).
fn rot_y_to(dir: DVec3) -> DQuat {
    DQuat::from_rotation_arc(DVec3::Y, dir.normalize())
}

/// The block's transforms, applied in the order written.
fn transforms(b: &Block) -> Result<DMat4, Error> {
    let mut m = DMat4::IDENTITY;
    for it in &b.items {
        let step = match it.key.as_str() {
            "translate" => DMat4::from_translation(as_vec(it)?),
            "rotate" => {
                let r = as_vec(it)?;
                DMat4::from_quat(
                    DQuat::from_rotation_z(r.z.to_radians())
                        * DQuat::from_rotation_y(r.y.to_radians())
                        * DQuat::from_rotation_x(r.x.to_radians()),
                )
            }
            "orient" => {
                let d = as_vec(it)?;
                if d.length() < 1e-12 {
                    return Err(Error::new(it.span, "`orient` needs a direction, got <0, 0, 0>"));
                }
                DMat4::from_quat(rot_y_to(d))
            }
            "scale" => {
                let s = as_vec_or_num(it)?;
                if s.x == 0.0 || s.y == 0.0 || s.z == 0.0 {
                    return Err(Error::new(it.span, "scale can't be zero on any axis"));
                }
                DMat4::from_scale(s)
            }
            _ => continue,
        };
        m = step * m;
    }
    Ok(m)
}

/// Metaballs: `sphere` and `cylinder` children become soft parts.
fn blob(b: &Block, world: DMat4, material: usize) -> Result<Node, Error> {
    let mut reach = 2.0;
    let mut parts = Vec::new();
    for it in &b.items {
        match (it.key.as_str(), &it.value) {
            ("reach", _) => {
                reach = as_num(it)?;
                if !(1.1..=10.0).contains(&reach) {
                    return Err(Error::new(it.span, format!("`reach` must be between 1.1 and 10, got {reach}"))
                        .hint("it is how far each shape pulls on others, in multiples of its radius: 1.3 = tight joints, 2 = smooth, 4 = very gooey"));
                }
            }
            ("sphere" | "cylinder", Value::Block(c)) => parts.push(blob_part(c, world)?),
            ("sphere" | "cylinder", _) => {
                return Err(Error::new(it.span, format!("`{}` inside `blob` must be a block", it.key)));
            }
            _ => {}
        }
    }
    if parts.iter().all(|p| p.negative) {
        let msg = if parts.is_empty() { "`blob` has no shapes inside it" } else { "every shape in this `blob` is negative, so nothing is left" };
        return Err(Error::new(b.span, msg).hint("add a shape: `blob { sphere { radius 0.5 } }`"));
    }
    Ok(Node::Blob { reach, parts, material })
}

/// `isosurface { function f  threshold 0  min <..> max <..> }`
fn isosurface(b: &Block, world: DMat4, material: usize) -> Result<Node, Error> {
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let Some(fit) = get("function") else {
        return Err(Error::new(b.span, "`isosurface` needs a `function`")
            .hint("define one and pass it by name: `fn ball(p) = length(p) - 1` then `isosurface { function ball }`"));
    };
    let func = match &fit.value {
        Value::Func(f) => trace::compile(f, fit.span, Returns::Number, "an isosurface function")?,
        v => {
            return Err(Error::new(fit.span, format!("`function` must be a function, got a {}", v.type_name()))
                .hint("pass a function by name, without calling it: `function ball`, not `function ball(p)`"))
        }
    };
    let threshold = get("threshold").map(as_num).transpose()?.unwrap_or(0.0);
    let (min, max) = match (get("min"), get("max"), get("center"), get("size")) {
        (Some(a), Some(c), None, None) => (as_vec(a)?, as_vec(c)?),
        (None, None, center, size) => {
            let c = center.map(as_vec).transpose()?.unwrap_or(DVec3::ZERO);
            let s = size.map(as_vec_or_num).transpose()?.unwrap_or(DVec3::splat(2.0));
            (c - s / 2.0, c + s / 2.0)
        }
        (Some(_), None, ..) | (None, Some(_), ..) => {
            return Err(Error::new(b.span, "an isosurface's box needs both `min` and `max`").hint("or use `center` and `size`"))
        }
        _ => return Err(Error::new(b.span, "give the isosurface's box either `min`/`max` or `center`/`size`, not both")),
    };
    let (lo, hi) = (min.min(max), min.max(max));
    if (hi - lo).min_element() <= 0.0 {
        return Err(Error::new(b.span, "the isosurface's box is flat: min and max must differ on every axis"));
    }
    Ok(Node::Isosurface { func, threshold, min: lo, max: hi, transform: world, material })
}

fn blob_part(b: &Block, world: DMat4) -> Result<BlobPart, Error> {
    if let Some(it) = b.items.iter().find(|i| i.key == "material") {
        return Err(Error::new(it.span, "shapes inside a blob can't have their own material")
            .hint("the whole blob shares one: move `material` up into the `blob` block"));
    }
    let sphere = b.kind == "sphere";
    let mut allowed = if sphere { vec!["center", "radius"] } else { vec!["from", "to", "radius"] };
    allowed.push("negative");
    allowed.extend(TRANSFORMS);
    check_keys(b, &allowed, false)?;

    let (mut center, mut from, mut to) = (DVec3::ZERO, DVec3::ZERO, DVec3::Y);
    let mut radius = if sphere { 1.0 } else { 0.5 };
    let mut negative = false;
    for it in &b.items {
        match it.key.as_str() {
            "center" => center = as_vec(it)?,
            "from" => from = as_vec(it)?,
            "to" => to = as_vec(it)?,
            "radius" => radius = positive(it, as_num(it)?)?,
            "negative" => {
                negative = match &it.value {
                    Value::Bool(v) => *v,
                    v => return Err(Error::new(it.span, format!("`negative` must be true or false, got a {}", v.type_name()))),
                }
            }
            _ => {}
        }
    }
    let (base, length) = if sphere {
        (DMat4::from_translation(center), 0.0)
    } else {
        let axis = to - from;
        if axis.length() < 1e-12 {
            return Err(Error::new(b.span, "`cylinder` has the same `from` and `to`"));
        }
        (DMat4::from_translation(from) * DMat4::from_quat(rot_y_to(axis)), axis.length() / radius)
    };
    let transform = world * transforms(b)? * base * DMat4::from_scale(DVec3::splat(radius));
    Ok(BlobPart { length, transform, negative })
}

impl Lowerer {
    /// A placement of a mesh; its geometry is stored once per distinct mesh.
    fn mesh(&mut self, b: &Block, world: DMat4, material: usize) -> Result<Node, Error> {
        let id = mesh_id_of(b, false, &mut self.meshes);
        let mesh = match self.meshes.scene_mesh.get(&id) {
            Some(&i) => i,
            None => {
                let g = geometry_of(b)?;
                let f = |v: &DVec3| [v.x as f32, v.y as f32, v.z as f32];
                self.scene.meshes.push(Mesh {
                    positions: g.positions.iter().map(f).collect(),
                    normals: g.normals.iter().map(f).collect(),
                    triangles: g.tris,
                });
                let i = self.scene.meshes.len() - 1;
                self.meshes.scene_mesh.insert(id, i);
                i
            }
        };
        Ok(Node::Mesh { mesh, transform: world, material })
    }

    fn intern(&mut self, m: Material) -> usize {
        let key = MaterialKey::of(&m);
        if let Some(&i) = self.material_index.get(&key) {
            return i;
        }
        self.scene.materials.push(m);
        let i = self.scene.materials.len() - 1;
        self.material_index.insert(key, i);
        i
    }

    /// `material { base a  top b  amount f }`: `b` over `a`, by `f`.
    fn layered_material(&mut self, b: &Block) -> Result<usize, Error> {
        if let Some(it) = b.items.iter().find(|it| !["base", "top", "amount", "displace"].contains(&it.key.as_str())) {
            return Err(Error::new(it.span, format!("a layered material (with `base` and `top`) can't also set `{}`", it.key))
                .hint("set it inside the `base` or `top` material instead"));
        }
        let mut layer = Layer { base: usize::MAX, top: usize::MAX, amount: 0.5, amount_fn: None };
        for it in &b.items {
            match it.key.as_str() {
                "base" | "top" => {
                    let i = match &it.value {
                        Value::Block(m) if m.kind == "material" => self.material(m)?,
                        v => {
                            return Err(Error::new(it.span, format!("`{}` needs a material, got a {}", it.key, v.type_name()))
                                .hint("give it a preset (`rubber`), a material variable, or `material { ... }`"))
                        }
                    };
                    if self.scene.materials[i].displace.is_some() {
                        return Err(Error::new(it.span, "a layer can't displace the surface: only the layered material as a whole can")
                            .hint("move `displace` from this layer to the layered material: `material { base ...  top ...  amount ...  displace f }`"));
                    }
                    if it.key == "base" { layer.base = i } else { layer.top = i }
                }
                "amount" => unit_or_fn(it, "an amount function", &mut layer.amount, &mut layer.amount_fn)?,
                "displace" => {}
                _ => unreachable!(),
            }
        }
        for (key, i) in [("base", layer.base), ("top", layer.top)] {
            if i == usize::MAX {
                return Err(Error::new(b.span, format!("this layered material has no `{key}`"))
                    .hint("a layered material needs both: `material { base painted  top rusty  amount rust }`"));
            }
        }
        // a fixed amount of 0 or 1 is just one of the two
        if layer.amount_fn.is_none() && (layer.amount == 0.0 || layer.amount == 1.0) {
            return Ok(if layer.amount == 0.0 { layer.base } else { layer.top });
        }
        let depth = 1 + self.layer_depth(layer.base).max(self.layer_depth(layer.top));
        if depth > MAX_LAYER_DEPTH {
            return Err(Error::new(b.span, format!("layered materials can be nested at most {MAX_LAYER_DEPTH} levels deep")));
        }
        Ok(self.intern(Material { layer: Some(layer), ..Material::default() }))
    }

    fn layer_depth(&self, i: usize) -> usize {
        match &self.scene.materials[i].layer {
            Some(l) => 1 + self.layer_depth(l.base).max(self.layer_depth(l.top)),
            None => 0,
        }
    }

    fn camera(&mut self, b: &Block) -> Result<(), Error> {
        check_keys(b, &["position", "look_at", "up", "fov", "aperture", "focus_distance"], false)?;
        let c = &mut self.scene.camera;
        let mut focus_set = false;
        for it in &b.items {
            match it.key.as_str() {
                "position" => c.position = as_vec(it)?,
                "look_at" => c.look_at = as_vec(it)?,
                "up" => c.up = as_vec(it)?,
                "fov" => {
                    let f = as_num(it)?;
                    if !(0.0..180.0).contains(&f) || f == 0.0 {
                        return Err(Error::new(it.span, format!("fov is the vertical angle in degrees and must be between 0 and 180, got {f}")));
                    }
                    c.fov = f;
                }
                "aperture" => c.aperture = as_num(it)?.max(0.0),
                "focus_distance" => {
                    c.focus_distance = positive(it, as_num(it)?)?;
                    focus_set = true;
                }
                _ => unreachable!(),
            }
        }
        if (c.position - c.look_at).length() < 1e-9 {
            return Err(Error::new(b.span, "camera position and look_at are the same point"));
        }
        if c.up.length() < 1e-12 {
            return Err(Error::new(b.span, "camera `up` can't be <0, 0, 0>"));
        }
        if c.up.normalize().cross((c.look_at - c.position).normalize()).length() < 1e-6 {
            return Err(Error::new(b.span, "camera looks straight along its `up` vector")
                .hint("set `up` to something else, e.g. `up <0, 0, -1>` when looking straight down"));
        }
        if !focus_set {
            c.focus_distance = (c.look_at - c.position).length();
        }
        Ok(())
    }

    fn settings(&mut self, b: &Block) -> Result<(), Error> {
        check_keys(b, &["width", "height", "samples", "bounces", "exposure", "clamp", "seed", "noise_threshold", "denoise", "dicing"], false)?;
        let s = &mut self.scene.settings;
        for it in &b.items {
            if it.key == "denoise" {
                s.denoise = match &it.value {
                    Value::Bool(v) => *v,
                    v => return Err(Error::new(it.span, format!("`denoise` must be true or false, got a {}", v.type_name()))),
                };
                continue;
            }
            let n = as_num(it)?;
            let count = |it: &Item, max: f64| -> Result<u32, Error> {
                if n < 1.0 || n > max {
                    return Err(Error::new(it.span, format!("`{}` must be between 1 and {max}, got {n}", it.key)));
                }
                Ok(n as u32)
            };
            match it.key.as_str() {
                "width" => s.width = count(it, 16384.0)?,
                "height" => s.height = count(it, 16384.0)?,
                "samples" => s.samples = count(it, 1e6)?,
                "bounces" => s.bounces = if n == 0.0 { 0 } else { count(it, 1024.0)? },
                "exposure" => s.exposure = n,
                "clamp" => s.clamp = n.max(0.0),
                "seed" => s.seed = n as u32,
                "noise_threshold" => s.noise_threshold = n.max(0.0),
                "dicing" => {
                    if !(0.25..=64.0).contains(&n) {
                        return Err(Error::new(it.span, format!("`dicing` is the size of displaced triangles in pixels, between 0.25 and 64, got {n}"))
                            .hint("1 is as fine as a pixel; 2 (the default) is plenty with denoising"));
                    }
                    s.dicing = n;
                }
                _ => unreachable!(),
            }
        }
        Ok(())
    }

    fn sky(&mut self, b: &Block) -> Result<(), Error> {
        check_keys(b, &["color", "zenith", "horizon", "ground", "hdri", "strength", "rotation"], false)?;
        let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
        if let Some(h) = get("hdri") {
            let strength = get("strength").map(as_num).transpose()?.unwrap_or(1.0);
            let rotation = get("rotation").map(as_num).transpose()?.unwrap_or(0.0);
            self.scene.sky = Sky::Hdri { path: as_str(h)?, strength, rotation };
        } else if let Some(c) = get("color") {
            let s = get("strength").map(as_num).transpose()?.unwrap_or(1.0);
            self.scene.sky = Sky::Color { color: as_color(c)? * s };
        } else {
            let Sky::Gradient { mut zenith, mut horizon, mut ground } = Sky::default() else { unreachable!() };
            if let Some(i) = get("zenith") {
                zenith = as_color(i)?;
            }
            if let Some(i) = get("horizon") {
                horizon = as_color(i)?;
            }
            if let Some(i) = get("ground") {
                ground = as_color(i)?;
            }
            let s = get("strength").map(as_num).transpose()?.unwrap_or(1.0);
            self.scene.sky = Sky::Gradient { zenith: zenith * s, horizon: horizon * s, ground: ground * s };
        }
        Ok(())
    }

    fn light(&mut self, b: &Block) -> Result<(), Error> {
        let mut color = DVec3::ONE;
        match b.kind.as_str() {
            "point_light" => {
                check_keys(b, &["position", "color", "power"], false)?;
                let mut position = DVec3::new(0.0, 5.0, 0.0);
                let mut power = 1000.0;
                for it in &b.items {
                    match it.key.as_str() {
                        "position" => position = as_vec(it)?,
                        "color" => color = as_color(it)?,
                        "power" => power = as_num(it)?,
                        _ => unreachable!(),
                    }
                }
                self.scene.lights.push(Light::Point { position, color, power });
            }
            "sun" => {
                check_keys(b, &["direction", "elevation", "azimuth", "color", "strength", "angle"], false)?;
                let mut direction = None;
                let (mut el, mut az) = (None, None);
                let mut strength = 3.0;
                let mut angle = 0.5;
                for it in &b.items {
                    match it.key.as_str() {
                        "direction" => {
                            let d = as_vec(it)?;
                            if d.length() < 1e-12 {
                                return Err(Error::new(it.span, "sun direction can't be <0, 0, 0>"));
                            }
                            direction = Some(d.normalize());
                        }
                        "elevation" => el = Some(as_num(it)?),
                        "azimuth" => az = Some(as_num(it)?),
                        "color" => color = as_color(it)?,
                        "strength" => strength = as_num(it)?,
                        "angle" => angle = as_num(it)?.clamp(0.0, 90.0),
                        _ => unreachable!(),
                    }
                }
                let direction = match (direction, el, az) {
                    (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
                        return Err(Error::new(b.span, "give the sun either `direction` or `elevation`/`azimuth`, not both"))
                    }
                    (Some(d), _, _) => d,
                    (None, el, az) => {
                        let (el, az) = (el.unwrap_or(45.0).to_radians(), az.unwrap_or(30.0).to_radians());
                        DVec3::new(az.sin() * el.cos(), el.sin(), az.cos() * el.cos())
                    }
                };
                self.scene.lights.push(Light::Sun { direction, color, strength, angle });
            }
            "sphere_light" => {
                check_keys(b, &["center", "radius", "color", "power"], false)?;
                let mut center = DVec3::new(0.0, 5.0, 0.0);
                let mut radius = 0.25;
                let mut power = 1000.0;
                for it in &b.items {
                    match it.key.as_str() {
                        "center" => center = as_vec(it)?,
                        "radius" => radius = positive(it, as_num(it)?)?,
                        "color" => color = as_color(it)?,
                        "power" => power = as_num(it)?,
                        _ => unreachable!(),
                    }
                }
                self.light_body(
                    Light::Sphere { center, radius, color, power },
                    Shape::Sphere,
                    DMat4::from_translation(center) * DMat4::from_scale(DVec3::splat(radius)),
                );
            }
            "rect_light" | "disk_light" => {
                let rect = b.kind == "rect_light";
                let size_keys: &[&str] = if rect { &["width", "height"] } else { &["radius"] };
                check_keys(b, &[&["center", "normal", "look_at", "color", "power"], size_keys].concat(), false)?;
                let mut center = DVec3::new(0.0, 3.0, 0.0);
                let (mut width, mut height, mut radius) = (1.0, 1.0, 0.5);
                let mut power = 1000.0;
                let (mut normal, mut look_at) = (None, None);
                for it in &b.items {
                    match it.key.as_str() {
                        "center" => center = as_vec(it)?,
                        "width" => width = positive(it, as_num(it)?)?,
                        "height" => height = positive(it, as_num(it)?)?,
                        "radius" => radius = positive(it, as_num(it)?)?,
                        "normal" => normal = Some((it, as_vec(it)?)),
                        "look_at" => look_at = Some((it, as_vec(it)?)),
                        "color" => color = as_color(it)?,
                        "power" => power = as_num(it)?,
                        _ => unreachable!(),
                    }
                }
                // the side that shines
                let n = match (normal, look_at) {
                    (Some(_), Some((it, _))) => {
                        return Err(Error::new(it.span, format!("give a `{}` either `normal` or `look_at`, not both", b.kind)))
                    }
                    (Some((it, n)), None) => {
                        if n.length() < 1e-12 {
                            return Err(Error::new(it.span, "`normal` can't be <0, 0, 0>: it is the direction the light shines"));
                        }
                        n.normalize()
                    }
                    (None, Some((it, p))) => {
                        if (p - center).length() < 1e-12 {
                            return Err(Error::new(it.span, "`look_at` is the light's own center, so it points nowhere")
                                .hint("look at a point the light should shine on, such as the middle of a table"));
                        }
                        (p - center).normalize()
                    }
                    (None, None) => DVec3::NEG_Y, // a ceiling light
                };
                // a thin body just behind the lit face, which sits at `center`
                let t = 1e-4 * if rect { width.max(height) } else { radius };
                if rect {
                    // Upright basis with u horizontal, v pointing up (for side walls), and u × v = n.
                    let (u_dir, v_dir) = if n.y.abs() < 0.999 {
                        let u_dir = DVec3::Y.cross(n).normalize();
                        (u_dir, n.cross(u_dir))
                    } else {
                        let q = rot_y_to(n);
                        (q * DVec3::X, q * DVec3::NEG_Z)
                    };
                    let rot = DMat4::from_cols(u_dir.extend(0.0), n.extend(0.0), (-v_dir).extend(0.0), DVec3::ZERO.extend(1.0));
                    let (u, v) = (u_dir * (width / 2.0), v_dir * (height / 2.0));
                    self.light_body(
                        Light::Rect { center, u, v, color, power },
                        Shape::Cube,
                        DMat4::from_translation(center - n * (t / 2.0)) * rot * DMat4::from_scale(DVec3::new(width / 2.0, t / 2.0, height / 2.0)),
                    );
                } else {
                    let q = rot_y_to(n);
                    self.light_body(
                        Light::Disk { center, normal: n, radius, color, power },
                        Shape::Cylinder,
                        DMat4::from_translation(center - n * t) * DMat4::from_quat(q) * DMat4::from_scale(DVec3::new(radius, t, radius)),
                    );
                }
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Add a light and its visible body: black, glowing with the light's
    /// radiance on its lit side.
    fn light_body(&mut self, light: Light, shape: Shape, transform: DMat4) {
        let index = self.scene.lights.len();
        let emission = light.radiance();
        self.scene.lights.push(light);
        let mat = self.intern(Material {
            color: ColorSource::Solid { color: DVec3::ZERO },
            roughness: 1.0,
            emission,
            ..Material::default()
        });
        self.scene.objects.push(Node::Primitive { shape, transform, material: mat, light: Some(index) });
    }

    fn material(&mut self, b: &Block) -> Result<usize, Error> {
        const LAYER: [&str; 3] = ["base", "top", "amount"];
        check_keys(
            b,
            &["color", "metallic", "roughness", "transmission", "ior", "emission", "emission_strength", "bump", "bump_strength", "displace", "base", "top", "amount"],
            false,
        )?;
        let displace = match b.items.iter().rev().find(|it| it.key == "displace") {
            Some(it) => Some(match &it.value {
                Value::Func(f) => trace::compile(f, it.span, Returns::Number, "a displacement function")?,
                v => {
                    return Err(Error::new(it.span, format!("`displace` needs a function of the point, got a {}", v.type_name()))
                        .hint("give it the name of a height function in meters, e.g. `fn relief(p) = 0.01 * worley_edge(p * 8)` then `displace relief`"))
                }
            }),
            None => None,
        };
        let i = if b.items.iter().any(|it| LAYER.contains(&it.key.as_str())) { self.layered_material(b)? } else { self.plain_material(b)? };
        match displace {
            Some(f) => {
                let mut m = self.scene.materials[i].clone();
                m.displace = Some(f);
                Ok(self.intern(m))
            }
            None => Ok(i),
        }
    }

    fn plain_material(&mut self, b: &Block) -> Result<usize, Error> {
        let mut m = Material::default();
        let mut emission = DVec3::ZERO;
        let mut strength = 1.0;
        let mut bump_strength = None;
        for it in &b.items {
            match it.key.as_str() {
                "color" => {
                    m.color = match &it.value {
                        Value::Block(p) if p.kind == "checker" => {
                            check_keys(p, &["a", "b", "size"], false)?;
                            let mut a = srgb_to_linear(DVec3::splat(0.9));
                            let mut bb = srgb_to_linear(DVec3::splat(0.1));
                            let mut size = 1.0;
                            for pi in &p.items {
                                match pi.key.as_str() {
                                    "a" => a = as_color(pi)?,
                                    "b" => bb = as_color(pi)?,
                                    "size" => size = positive(pi, as_num(pi)?)?,
                                    _ => unreachable!(),
                                }
                            }
                            ColorSource::Checker { a, b: bb, size }
                        }
                        Value::Func(f) => ColorSource::Function { func: trace::compile(f, it.span, Returns::Color, "a color function")? },
                        _ => ColorSource::Solid { color: as_color(it)? },
                    }
                }
                "metallic" => unit_or_fn(it, "a metallic function", &mut m.metallic, &mut m.metallic_fn)?,
                "roughness" => unit_or_fn(it, "a roughness function", &mut m.roughness, &mut m.roughness_fn)?,
                "transmission" => unit_or_fn(it, "a transmission function", &mut m.transmission, &mut m.transmission_fn)?,
                "ior" => {
                    let v = as_num(it)?;
                    if !(1.0..=4.0).contains(&v) {
                        return Err(Error::new(it.span, format!("ior must be between 1 and 4 (glass is 1.5), got {v}")));
                    }
                    m.ior = v;
                }
                "emission" => match &it.value {
                    Value::Func(f) => {
                        let f = trace::compile(f, it.span, Returns::Color, "an emission function")?;
                        match f.outputs.iter().map(|&o| f.ops[o as usize]).collect::<Vec<_>>()[..] {
                            // doesn't depend on the point: a plain color
                            [Op::Const(r), Op::Const(g), Op::Const(b)] => {
                                m.emission_fn = None;
                                emission = srgb_to_linear(DVec3::new(r, g, b).clamp(DVec3::ZERO, DVec3::ONE));
                            }
                            _ => {
                                m.emission_fn = Some(f);
                                emission = DVec3::ONE;
                            }
                        }
                    }
                    _ => {
                        m.emission_fn = None;
                        emission = as_color(it)?;
                    }
                },
                "emission_strength" => strength = as_num(it)?.max(0.0),
                "bump" => {
                    m.bump = match &it.value {
                        Value::Func(f) => Some(trace::compile(f, it.span, Returns::Number, "a bump function")?),
                        v => {
                            return Err(Error::new(it.span, format!("`bump` needs a function of the point, got a {}", v.type_name()))
                                .hint("give it the name of a height function in meters, e.g. `fn grain(p) = 0.0005 * noise(p * 400)` then `bump grain`"))
                        }
                    }
                }
                "bump_strength" => bump_strength = Some((it.span, as_num(it)?)),
                "displace" => {} // read by `material`
                _ => unreachable!(),
            }
        }
        m.emission = emission * strength;
        match (&mut m.bump, bump_strength) {
            (Some(f), Some((_, s))) => {
                if s == 0.0 {
                    m.bump = None;
                } else if s != 1.0 {
                    let out = f.outputs[0];
                    f.ops.push(crate::func::Op::Const(s));
                    f.ops.push(crate::func::Op::Mul(out, f.ops.len() as u32 - 1));
                    f.outputs = vec![f.ops.len() as u32 - 1];
                }
            }
            (None, Some((span, _))) => {
                return Err(Error::new(span, "`bump_strength` scales a bump, but this material has no `bump`")
                    .hint("add `bump f` with a height function of the point, e.g. `bump grain`"))
            }
            _ => {}
        }
        Ok(self.intern(m))
    }

    fn geometry(&mut self, b: &Block, parent: DMat4, parent_mat: usize) -> Result<Node, Error> {
        let csg = matches!(b.kind.as_str(), "union" | "intersection" | "difference");
        let params: &[&str] = match b.kind.as_str() {
            "sphere" => &["center", "radius"],
            "box" => &["min", "max", "center", "size"],
            "cylinder" => &["from", "to", "radius"],
            "cone" => &["from", "to", "radius", "top_radius"],
            "plane" => &["normal", "offset"],
            "torus" => &["center", "normal", "major", "minor"],
            "blob" => &["reach", "sphere", "cylinder"],
            "isosurface" => &["function", "threshold", "min", "max", "center", "size"],
            "mesh" | "sweep" | "revolve" | "loft" | "patch" | "height_field" => mesh_params(&b.kind),
            _ => &[],
        };
        let mut allowed: Vec<&str> = params.to_vec();
        allowed.extend(TRANSFORMS);
        allowed.push("material");
        if b.kind == "blob"
            && let Some(it) = b.items.iter().find(|i| GEOMETRY.contains(&i.key.as_str()) && !params.contains(&i.key.as_str()))
        {
            return Err(Error::new(it.span, format!("a blob can't contain a `{}`", it.key))
                .hint("blobs are made of `sphere` and `cylinder` blocks; use `union` to combine a blob with other shapes"));
        }
        if b.kind == "mesh"
            && let Some(it) = b.items.iter().find(|i| GEOMETRY.contains(&i.key.as_str()) && !params.contains(&i.key.as_str()))
        {
            return Err(Error::new(it.span, format!("a mesh can't contain a `{}`", it.key))
                .hint("a mesh holds triangles and other meshes; use `union` to combine a mesh with other shapes"));
        }
        check_keys(b, &allowed, csg)?;

        let user = transforms(b)?;
        let mut mat = parent_mat;
        for it in &b.items {
            if it.key == "material" {
                mat = match &it.value {
                    Value::Block(m) if m.kind == "material" => self.material(m)?,
                    v => {
                        let what = match v {
                            Value::Block(o) => format!("a `{}` block", o.kind),
                            v => format!("a {}", v.type_name()),
                        };
                        return Err(Error::new(it.span, format!("`material` needs a material, got {what}"))
                            .hint("use a preset like `material gold`, or `material { color #ff0000 roughness 0.3 }`"));
                    }
                }
            }
        }
        let world = parent * user;

        if b.kind == "blob" {
            return blob(b, world, mat);
        }
        if b.kind == "isosurface" {
            return isosurface(b, world, mat);
        }
        if is_mesh_kind(&b.kind) {
            return self.mesh(b, world, mat);
        }

        if csg {
            let op = match b.kind.as_str() {
                "union" => CsgOp::Union,
                "intersection" => CsgOp::Intersection,
                _ => CsgOp::Difference,
            };
            let mut children = Vec::new();
            for it in &b.items {
                if let Value::Block(c) = &it.value {
                    if GEOMETRY.contains(&c.kind.as_str()) {
                        children.push(self.geometry(c, world, mat)?);
                    }
                } else if GEOMETRY.contains(&it.key.as_str()) {
                    return Err(Error::new(it.span, format!("`{}` inside `{}` must be a block", it.key, b.kind)));
                }
            }
            if children.is_empty() {
                return Err(Error::new(b.span, format!("`{}` has no shapes inside it", b.kind)));
            }
            return Ok(Node::Csg { op, children });
        }

        let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
        let num_or = |k: &str, d: f64| -> Result<f64, Error> { get(k).map(as_num).transpose().map(|v| v.unwrap_or(d)) };
        let vec_or = |k: &str, d: DVec3| -> Result<DVec3, Error> { get(k).map(as_vec).transpose().map(|v| v.unwrap_or(d)) };
        let pos = |k: &str, d: f64| -> Result<f64, Error> {
            match get(k) {
                Some(it) => positive(it, as_num(it)?),
                None => Ok(d),
            }
        };
        // Map the canonical y∈[0,1] radius-1 shape onto the segment from→to.
        let along = |from: DVec3, to: DVec3, radius: f64, span: Span| -> Result<DMat4, Error> {
            let axis = to - from;
            if axis.length() < 1e-12 {
                return Err(Error::new(span, format!("`{}` has the same `from` and `to`", b.kind)));
            }
            Ok(DMat4::from_translation(from)
                * DMat4::from_quat(rot_y_to(axis))
                * DMat4::from_scale(DVec3::new(radius, axis.length(), radius)))
        };

        let (shape, local) = match b.kind.as_str() {
            "sphere" => {
                let r = pos("radius", 1.0)?;
                (Shape::Sphere, DMat4::from_translation(vec_or("center", DVec3::ZERO)?) * DMat4::from_scale(DVec3::splat(r)))
            }
            "box" => {
                let (min, max) = match (get("min"), get("max"), get("center"), get("size")) {
                    (Some(a), Some(c), None, None) => (as_vec(a)?, as_vec(c)?),
                    (None, None, center, size) => {
                        let c = center.map(as_vec).transpose()?.unwrap_or(DVec3::ZERO);
                        let s = size.map(as_vec_or_num).transpose()?.unwrap_or(DVec3::ONE);
                        (c - s / 2.0, c + s / 2.0)
                    }
                    (Some(_), None, ..) | (None, Some(_), ..) => {
                        return Err(Error::new(b.span, "a box needs both `min` and `max`").hint("or use `center` and `size`"))
                    }
                    _ => return Err(Error::new(b.span, "give a box either `min`/`max` or `center`/`size`, not both")),
                };
                let (lo, hi) = (min.min(max), min.max(max));
                let half = (hi - lo) / 2.0;
                if half.min_element() <= 0.0 {
                    return Err(Error::new(b.span, "box is flat: min and max must differ on every axis"));
                }
                (Shape::Cube, DMat4::from_translation((lo + hi) / 2.0) * DMat4::from_scale(half))
            }
            "cylinder" => {
                let r = pos("radius", 0.5)?;
                (Shape::Cylinder, along(vec_or("from", DVec3::ZERO)?, vec_or("to", DVec3::Y)?, r, b.span)?)
            }
            "cone" => {
                let r = pos("radius", 0.5)?;
                let top = num_or("top_radius", 0.0)?.max(0.0);
                (Shape::Cone { top: top / r }, along(vec_or("from", DVec3::ZERO)?, vec_or("to", DVec3::Y)?, r, b.span)?)
            }
            "plane" => {
                let n = vec_or("normal", DVec3::Y)?;
                if n.length() < 1e-12 {
                    return Err(Error::new(b.span, "plane normal can't be <0, 0, 0>"));
                }
                let n = n.normalize();
                (Shape::Plane, DMat4::from_translation(n * num_or("offset", 0.0)?) * DMat4::from_quat(rot_y_to(n)))
            }
            "torus" => {
                let major = pos("major", 1.0)?;
                let minor = pos("minor", 0.25)?;
                let n = vec_or("normal", DVec3::Y)?;
                if n.length() < 1e-12 {
                    return Err(Error::new(b.span, "torus normal can't be <0, 0, 0>"));
                }
                (
                    Shape::Torus { minor: minor / major },
                    DMat4::from_translation(vec_or("center", DVec3::ZERO)?)
                        * DMat4::from_quat(rot_y_to(n))
                        * DMat4::from_scale(DVec3::splat(major)),
                )
            }
            _ => unreachable!(),
        };
        Ok(Node::Primitive { shape, transform: world * local, material: mat, light: None })
    }
}
