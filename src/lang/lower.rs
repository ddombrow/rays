//! Lowers evaluated blocks into the scene IR, validating every property.

use std::collections::HashMap;
use std::rc::Rc;
use std::mem::{discriminant, Discriminant};

use glam::{DMat4, DQuat, DVec3};

use super::error::{suggest, Error, Span};
use super::eval::{Block, Item, Value};
use super::trace::{self, Returns};
use crate::scene::*;

const GEOMETRY: &[&str] = &["sphere", "box", "cylinder", "cone", "plane", "torus", "blob", "isosurface", "mesh", "sweep", "union", "intersection", "difference"];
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
const MESH_PARAMS: &[&str] = &["vertex", "vertices", "triangle", "triangles", "smooth", "mesh", "sweep"];
/// Properties that define a sweep's geometry.
const SWEEP_PARAMS: &[&str] = &["path", "radius", "profile", "sides", "segments", "taper", "twist", "caps"];

/// Blocks that become triangle meshes.
fn is_mesh_kind(kind: &str) -> bool {
    kind == "mesh" || kind == "sweep"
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
        let nm = glam::DMat3::from_mat4(*m).inverse().transpose();
        for p in &mut g.positions {
            *p = m.transform_point3(*p);
        }
        for n in &mut g.normals {
            *n = (nm * *n).normalize_or_zero();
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
    let params = if b.kind == "sweep" { SWEEP_PARAMS } else { MESH_PARAMS };
    let mut k = vec![if b.kind == "sweep" { 1000 } else { 1001 }];
    for it in &b.items {
        let tag = match params.iter().position(|p| *p == it.key) {
            Some(i) => i as u64,
            None if with_transforms && TRANSFORMS.contains(&it.key.as_str()) => 100 + TRANSFORMS.iter().position(|p| *p == it.key).unwrap() as u64,
            None => continue,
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
    if b.kind == "sweep" {
        sweep_geometry(b)
    } else {
        mesh_geometry(b)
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

/// `sweep`: a profile moved along a path, as a mesh.
fn sweep_geometry(b: &Block) -> Result<Geom, Error> {
    use crate::spline::{signed_area, triangulate, Spline};
    let get = |k: &str| b.items.iter().rev().find(|i| i.key == k);
    let Some(pit) = get("path") else {
        return Err(Error::new(b.span, "`sweep` needs a `path`").hint("`path spline([<0, 0, 0>, <0, 1, 0>, <1, 2, 0>])`"));
    };
    let owned;
    let path: &Spline = match &pit.value {
        Value::Spline(s) => s,
        Value::List(l) => {
            owned = super::eval::spline_from(l, false, pit.span)?;
            &owned
        }
        v => return Err(Error::new(pit.span, format!("`path` must be a spline, got a {}", v.type_name()))
            .hint("`path spline([<0, 0, 0>, <0, 1, 0>, <1, 2, 0>])`")),
    };
    let sides = get("sides").map(|it| count(it, 3.0, 1024.0)).transpose()?;
    let spans = if path.closed { path.points.len() } else { path.points.len() - 1 };
    let segments = match get("segments") {
        Some(it) => count(it, 1.0, 100_000.0)?,
        None => (12 * spans).clamp(16, 2000),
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
    let caps = match get("caps") {
        Some(it) => match &it.value {
            Value::Bool(v) => *v,
            v => return Err(Error::new(it.span, format!("`caps` must be true or false, got a {}", v.type_name()))),
        },
        None => true,
    };

    // the profile: 2D points, whether it is a closed loop, sharp corners?
    let (mut prof, closed, sharp): (Vec<(f64, f64)>, bool, bool) = match (get("radius"), get("profile")) {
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
            (pts.collect(), true, false)
        }
        (None, Some(p)) => match &p.value {
            Value::List(l) => {
                let mut pts = Vec::new();
                for (i, v) in l.iter().enumerate() {
                    match v {
                        Value::Vec(v) if v.is_finite() => pts.push((v.x, v.y)),
                        v => return Err(Error::new(p.span, format!("`profile` needs corners <x, y, 0>, but item {i} is a {}", v.type_name()))),
                    }
                }
                if pts.len() < 3 {
                    return Err(Error::new(p.span, format!("a `profile` list is a closed outline and needs at least 3 corners, got {}", pts.len()))
                        .hint("for a flat strip, use an open spline: `profile spline([<-0.1, 0, 0>, <0.1, 0, 0>])`"));
                }
                (pts, true, true)
            }
            Value::Spline(s) => {
                let n = sides.unwrap_or(if s.closed { 24 } else { 8 });
                let m = if s.closed { n } else { n + 1 };
                let pts = (0..m).map(|i| {
                    let q = s.at(i as f64 / n as f64);
                    (q.x, q.y)
                });
                (pts.collect(), s.closed, false)
            }
            v => return Err(Error::new(p.span, format!("`profile` must be a list of corners or a spline, got a {}", v.type_name()))),
        },
    };
    if closed {
        let area = signed_area(&prof);
        if area.abs() < 1e-18 {
            return Err(Error::new(get("profile").map(|i| i.span).unwrap_or(b.span), "the profile has no area: its points are all on one line")
                .hint("give corners as <x, y, 0>: x across the path, y up from it"));
        }
        if area < 0.0 {
            prof.reverse(); // counter-clockwise, so the surface faces out
        }
    }

    let frames = path.frames(segments);
    let rings = if path.closed { segments } else { segments + 1 };
    let ring = |i: usize, (x, y): (f64, f64)| -> DVec3 {
        let f = &frames[i];
        let u = i as f64 / segments as f64;
        let (sn, cs) = (twist * u).sin_cos();
        let k = 1.0 + (taper - 1.0) * u;
        f.p + (f.r * (x * cs - y * sn) + f.s * (x * sn + y * cs)) * k
    };
    let mut g = Geom::default();
    let np = prof.len();
    let edges = if closed { np } else { np - 1 };
    // a strip of quads between profile points a and b, along the path
    let strip = |g: &mut Geom, cols: &[usize]| {
        let base = g.positions.len() as u32;
        let w = cols.len() as u32;
        for i in 0..rings {
            for &c in cols {
                g.positions.push(ring(i, prof[c]));
            }
        }
        let steps = segments as u32;
        for i in 0..steps {
            let (r0, r1) = (i % rings as u32, (i + 1) % rings as u32);
            for c in 0..w {
                let c1 = if c + 1 < w { c + 1 } else if closed && !sharp { 0 } else { continue };
                let (a, bb) = (base + r0 * w + c, base + r0 * w + c1);
                let (cc, d) = (base + r1 * w + c1, base + r1 * w + c);
                g.tris.push([a, bb, cc]);
                g.tris.push([a, cc, d]);
            }
        }
    };
    if sharp {
        for e in 0..edges {
            strip(&mut g, &[e, (e + 1) % np]);
        }
    } else {
        strip(&mut g, &(0..np).collect::<Vec<_>>());
    }
    g.smooth();
    if caps && closed && !path.closed {
        let tri = triangulate(&prof);
        let mut cap = Geom::default();
        for (i, flip) in [(0, true), (segments, false)] {
            let base = cap.positions.len() as u32;
            cap.positions.extend(prof.iter().map(|&p| ring(i, p)));
            cap.tris.extend(tri.iter().map(|t| {
                let t = t.map(|k| k + base);
                if flip { [t[0], t[2], t[1]] } else { t }
            }));
        }
        cap.smooth(); // each cap is flat, so this is its face normal
        g.append(cap, &DMat4::IDENTITY);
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
            "mesh" | "sweep" => match &it.value {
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
        let params = if c.kind == "sweep" { SWEEP_PARAMS } else { MESH_PARAMS };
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
                for op in &func.ops {
                    k.push(KeyPart::Op(discriminant(op)));
                    match op {
                        crate::func::Op::Const(c) => num(&mut k, *c),
                        crate::func::Op::Powi(_, n) => k.push(KeyPart::Bits(*n as u64)),
                        _ => {}
                    }
                    k.extend(op.args().iter().map(|&a| KeyPart::Bits(a as u64)));
                }
                k.extend(func.outputs.iter().map(|&o| KeyPart::Bits(o as u64)));
            }
        }
        for x in [m.metallic, m.roughness, m.transmission, m.ior] {
            num(&mut k, x);
        }
        vec(&mut k, m.emission);
        MaterialKey(k)
    }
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
            "point_light" | "sun" | "sphere_light" => l.light(b)?,
            k if GEOMETRY.contains(&k) => {
                let node = l.geometry(b, DMat4::IDENTITY, default_mat)?;
                l.scene.objects.push(node);
            }
            "material" => {
                return Err(Error::new(item.span, "a material on its own does nothing")
                    .hint("put it inside an object: `sphere { radius 1 material { color #f00 } }`, or name it: `let red = material { ... }`"))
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
        check_keys(b, &["width", "height", "samples", "bounces", "exposure", "clamp", "seed", "noise_threshold", "denoise"], false)?;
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
                let index = self.scene.lights.len();
                self.scene.lights.push(Light::Sphere { center, radius, color, power });
                let emission = color * power / (4.0 * std::f64::consts::PI.powi(2) * radius * radius);
                let mat = self.intern(Material {
                    color: ColorSource::Solid { color: DVec3::ZERO },
                    roughness: 1.0,
                    emission,
                    ..Material::default()
                });
                self.scene.objects.push(Node::Primitive {
                    shape: Shape::Sphere,
                    transform: DMat4::from_translation(center) * DMat4::from_scale(DVec3::splat(radius)),
                    material: mat,
                    light: Some(index),
                });
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn material(&mut self, b: &Block) -> Result<usize, Error> {
        check_keys(b, &["color", "metallic", "roughness", "transmission", "ior", "emission", "emission_strength"], false)?;
        let mut m = Material::default();
        let mut emission = DVec3::ZERO;
        let mut strength = 1.0;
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
                "metallic" => m.metallic = unit(it, as_num(it)?)?,
                "roughness" => m.roughness = unit(it, as_num(it)?)?,
                "transmission" => m.transmission = unit(it, as_num(it)?)?,
                "ior" => {
                    let v = as_num(it)?;
                    if !(1.0..=4.0).contains(&v) {
                        return Err(Error::new(it.span, format!("ior must be between 1 and 4 (glass is 1.5), got {v}")));
                    }
                    m.ior = v;
                }
                "emission" => emission = as_color(it)?,
                "emission_strength" => strength = as_num(it)?.max(0.0),
                _ => unreachable!(),
            }
        }
        m.emission = emission * strength;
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
            "mesh" => MESH_PARAMS,
            "sweep" => SWEEP_PARAMS,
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
