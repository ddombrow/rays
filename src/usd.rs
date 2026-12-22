//! USD export (`rays export scene.ray -o scene.usda`): the scene IR, meshed
//! by `mesh::mesh_scene` (as for the GPU), written as a USD layer with the
//! pure-Rust `openusd` crate. `.usda` is text, `.usdc`/`.usd` binary.
//!
//! What goes where:
//! - each top-level object → an `Xform` under `/World` with one `Mesh` per
//!   material; meshes placed many times → `/Prototypes` (a `class`, not
//!   drawn) referenced by `instanceable` prims;
//! - lights → UsdLux, with intensities chosen so Cycles' Hydra delegate
//!   (`~/cycles/src/hydra/light.cpp`) gives the power the CPU tracer does
//!   (area lights: `intensity` = surface radiance; point: W/sr, as a
//!   `treatAsPoint` sphere; sun: `normalize`d, so `intensity` = irradiance).
//!   Light bodies are left out: UsdLux lights draw themselves;
//! - materials → a `UsdPreviewSurface` for every USD reader, plus a native
//!   Cycles graph on the `cycles:surface` output (exact checkers, glass,
//!   bump functions as math nodes feeding a Bump node),
//!   which HdCycles prefers. Checker and function colors also go on the
//!   meshes as `displayColor` primvars (per face / per vertex);
//! - a gradient sky is baked to a lat-long `.hdr` next to the output and
//!   lit by a `DomeLight`; an HDRI sky points at its file.
//!
//! Checked by rendering with Cycles' standalone binary (`cycles --background
//! --width W --height H --output x.exr scene.usdc`; pass the size, and write
//! EXR: its PNGs skip the sRGB transform). Its USD reader leaves out
//! UsdImaging's instancing scene indices, so instances collapse onto their
//! prototype: `scripts/cycles-usd-instancing.patch` fixes that. HdCycles
//! ignores per-instance primvars, hence the materials' fallback colors.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DMat4, DVec3};
use openusd::gf;
use openusd::sdf::{self, ChildrenKey, FieldKey, LayerOffset, ListOp, Reference, SpecType, Specifier, Variability};
use openusd::vt::{self, Value};

use crate::func::{Func, Op};
use crate::mesh::{mesh_scene, Detail, MeshPart};
use crate::scene::{ColorSource, Light, Node, Scene, Shape, Sky};

/// Export `scene` to `out` (format by extension). `base` is where the scene
/// file is, for HDRI paths. Returns notes on what could not be carried over.
pub fn export(scene: &Scene, base: &Path, out: &Path) -> Result<Vec<String>, String> {
    crate::displace::require_baked(scene)?;
    let mut notes = Vec::new();
    let data = build(scene, base, out, &mut notes)?;
    let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("");
    match ext {
        "usda" => openusd::usda::TextWriter::write_to_file(&data, out),
        "usdc" | "usd" => openusd::usdc::CrateWriter::write_to_file(&data, out),
        _ => return Err(format!("{}: use .usda (text), .usdc or .usd (binary)", out.display())),
    }
    .map_err(|e| format!("can't write {}: {e}", out.display()))?;
    Ok(notes)
}

/// Segments around a full circle when meshing (the GPU uses the same).
pub(crate) const DETAIL: Detail = Detail { segments: 128, plane_extent: 5000.0 };

thread_local! {
    /// The file being written, so image paths can be made relative to it.
    static OUT: std::cell::RefCell<std::path::PathBuf> = std::cell::RefCell::new(std::path::PathBuf::from("scene.usda"));
}

fn build(scene: &Scene, base: &Path, out: &Path, notes: &mut Vec<String>) -> Result<sdf::Data, String> {
    OUT.with(|o| *o.borrow_mut() = out.to_path_buf());
    let mut l = Layer::new();
    l.root_meta("upAxis", Value::Token("Y".into()));
    l.root_meta("metersPerUnit", Value::Double(1.0));
    l.root_meta(FieldKey::DefaultPrim.as_str(), Value::Token("World".into()));
    l.root_meta(FieldKey::Documentation.as_str(), Value::String("Exported by rays".into()));

    l.prim("/World", "Xform", Specifier::Def);
    camera(&mut l, scene);
    render_settings(&mut l, scene);

    l.prim("/World/Looks", "Scope", Specifier::Def);
    l.prim("/World/Lights", "Scope", Specifier::Def);
    for (i, light) in scene.lights.iter().enumerate() {
        self::light(&mut l, &format!("/World/Lights/light_{i}"), light);
    }
    sky(&mut l, scene, base, out, notes)?;

    // ---- geometry
    let parts = mesh_scene(scene, &DETAIL);
    let mut names: HashMap<usize, String> = HashMap::new();
    let mut part_count: HashMap<usize, usize> = HashMap::new();
    let mut protos = 0;
    let mut proto_color = false;
    // mean of the patterned colors written per material: the fallback for
    // readers that can't see them (HdCycles ignores per-instance primvars)
    let mut mean: HashMap<usize, (DVec3, f64)> = HashMap::new();
    for part in &parts {
        let obj = &scene.objects[part.object];
        if matches!(obj, Node::Primitive { light: Some(_), .. }) {
            continue; // the UsdLux light draws itself
        }
        let mat = scene.preview_material(part.material);
        if part.instances.len() <= 1 {
            // drawn once: a plain object (a lone mesh placement keeps its
            // transform, and its colors are taken in world space)
            let placed = part.instances.first().copied();
            let xf = names.entry(part.object).or_insert_with(|| {
                let p = format!("/World/{}", object_name(obj, part.object));
                l.prim(&p, "Xform", Specifier::Def);
                p
            });
            let n = part_count.entry(part.object).or_insert(0);
            let path = format!("{xf}/part_{n}");
            *n += 1;
            if let Some(m) = mesh(&mut l, &path, part, Some(&mat.color), placed.unwrap_or(DMat4::IDENTITY)) {
                let e = mean.entry(part.material).or_default();
                *e = (e.0 + m, e.1 + 1.0);
            }
            if let Some(t) = placed {
                transform(&mut l, &path, t);
            }
            bind(&mut l, &path, part.material);
        } else {
            if protos == 0 {
                l.prim("/Prototypes", "Scope", Specifier::Class);
            }
            let proto = format!("/Prototypes/proto_{protos}");
            protos += 1;
            l.prim(&proto, "Xform", Specifier::Def);
            let geo = format!("{proto}/geo");
            mesh(&mut l, &geo, part, None, DMat4::IDENTITY);
            bind(&mut l, &geo, part.material);
            let group = format!("/World/instances_{}", protos - 1);
            l.prim(&group, "Scope", Specifier::Def);
            for (k, t) in part.instances.iter().enumerate() {
                let p = format!("{group}/i{k}");
                l.prim(&p, "Xform", Specifier::Def);
                l.meta(&p, FieldKey::Instanceable.as_str(), Value::Bool(true));
                let r = Reference {
                    asset_path: String::new(),
                    prim_path: sdf::path(&proto).unwrap(),
                    layer_offset: LayerOffset::IDENTITY,
                    custom_data: vt::Dictionary::new(),
                };
                l.meta(&p, FieldKey::References.as_str(), Value::ReferenceListOp(ListOp::prepended(vec![r])));
                transform(&mut l, &p, *t);
                if !matches!(mat.color, ColorSource::Solid { .. }) {
                    // one color per placement: its mean over the placed mesh
                    let c = placement_color(&mat.color, part, *t);
                    let e = mean.entry(part.material).or_default();
                    *e = (e.0 + c, e.1 + 1.0);
                    let a = l.attr(&p, "primvars:displayColor", "color3f[]", Value::Vec3fVec(vec![v3f(c)]));
                    l.meta(&a, "interpolation", Value::Token("constant".into()));
                    proto_color = true;
                }
            }
        }
    }
    if proto_color {
        notes.push("USD previews show patterned colors on instanced meshes as one color per placement (Cycles computes them)".into());
    }
    for i in 0..scene.materials.len() {
        let fallback = mean.get(&i).map(|(sum, n)| *sum / *n).unwrap_or(DVec3::splat(0.5));
        material(&mut l, &format!("/World/Looks/mat_{i}"), scene, i, fallback);
    }
    Ok(l.finish())
}

/// A readable prim name for a top-level object.
fn object_name(obj: &Node, i: usize) -> String {
    let kind = match obj {
        Node::Primitive { shape, .. } => match shape {
            Shape::Sphere => "sphere",
            Shape::Cube => "cube",
            Shape::Cylinder => "cylinder",
            Shape::Cone { .. } => "cone",
            Shape::Plane => "plane",
            Shape::Torus { .. } => "torus",
        },
        Node::Csg { .. } => "csg",
        Node::Blob { .. } => "blob",
        Node::Isosurface { .. } => "isosurface",
        Node::Mesh { .. } => "mesh",
    };
    format!("{kind}_{i}")
}

fn v3f(c: DVec3) -> gf::Vec3f {
    gf::vec3f(c.x as f32, c.y as f32, c.z as f32)
}

fn mat4(m: DMat4) -> gf::Mat4d {
    // USD multiplies row vectors: its rows are glam's columns.
    gf::Mat4d::from(m.to_cols_array_2d())
}

fn transform(l: &mut Layer, prim: &str, m: DMat4) {
    l.attr(prim, "xformOp:transform", "matrix4d", Value::Matrix4d(mat4(m)));
    let a = l.attr(prim, "xformOpOrder", "token[]", Value::TokenVec(vec!["xformOp:transform".into()]));
    l.uniform(&a);
}

/// A frame whose -Z is `forward` (cameras and lights look down -Z).
fn frame(position: DVec3, forward: DVec3, up_hint: DVec3) -> DMat4 {
    let z = -forward.normalize();
    let up = if up_hint.cross(z).length_squared() < 1e-12 { DVec3::X } else { up_hint };
    let x = up.cross(z).normalize();
    let y = z.cross(x);
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), position.extend(1.0))
}

/// `to_world` places the points, for evaluating patterned colors.
/// Returns the mean of the patterned colors it wrote, if any.
fn mesh(l: &mut Layer, path: &str, part: &MeshPart, color: Option<&ColorSource>, to_world: DMat4) -> Option<DVec3> {
    l.prim(path, "Mesh", Specifier::Def);
    let points: Vec<gf::Vec3f> = part.positions.iter().map(|p| gf::vec3f(p[0], p[1], p[2])).collect();
    let (mut lo, mut hi) = (gf::vec3f(f32::MAX, f32::MAX, f32::MAX), gf::vec3f(f32::MIN, f32::MIN, f32::MIN));
    for p in &part.positions {
        lo = gf::vec3f(lo.x.min(p[0]), lo.y.min(p[1]), lo.z.min(p[2]));
        hi = gf::vec3f(hi.x.max(p[0]), hi.y.max(p[1]), hi.z.max(p[2]));
    }
    let ntri = part.indices.len() / 3;
    let a = l.attr(path, "subdivisionScheme", "token", Value::Token("none".into()));
    l.uniform(&a);
    let a = l.attr(path, "doubleSided", "bool", Value::Bool(true));
    l.uniform(&a);
    l.attr(path, "extent", "float3[]", Value::Vec3fVec(vec![lo, hi]));
    l.attr(path, "faceVertexCounts", "int[]", Value::IntVec(vec![3; ntri]));
    l.attr(path, "faceVertexIndices", "int[]", Value::IntVec(part.indices.iter().map(|&i| i as i32).collect()));
    l.attr(path, "points", "point3f[]", Value::Vec3fVec(points));
    if part.normals.len() == part.positions.len() && part.normals.iter().any(|n| n != &[0.0; 3]) {
        let n: Vec<gf::Vec3f> = part.normals.iter().map(|n| gf::vec3f(n[0], n[1], n[2])).collect();
        let a = l.attr(path, "normals", "normal3f[]", Value::Vec3fVec(n));
        l.meta(&a, "interpolation", Value::Token("vertex".into()));
    }
    let at = |i: usize| to_world.transform_point3(DVec3::from_array(part.positions[i].map(|x| x as f64)));
    match color {
        Some(c @ ColorSource::Checker { .. }) => {
            // per face, from its centroid: cells stay sharp
            let cols: Vec<gf::Vec3f> = part.indices.chunks(3).map(|t| v3f(c.at((at(t[0] as usize) + at(t[1] as usize) + at(t[2] as usize)) / 3.0))).collect();
            let m = mean3(&cols);
            let a = l.attr(path, "primvars:displayColor", "color3f[]", Value::Vec3fVec(cols));
            l.meta(&a, "interpolation", Value::Token("uniform".into()));
            m
        }
        Some(c @ ColorSource::Function { .. }) => {
            let cols: Vec<gf::Vec3f> = (0..part.positions.len()).map(|i| v3f(c.at(at(i)))).collect();
            let m = mean3(&cols);
            let a = l.attr(path, "primvars:displayColor", "color3f[]", Value::Vec3fVec(cols));
            l.meta(&a, "interpolation", Value::Token("vertex".into()));
            m
        }
        _ => None,
    }
}

/// The mean of a patterned color over (up to 64 of) a placed mesh's points.
fn placement_color(color: &ColorSource, part: &MeshPart, t: DMat4) -> DVec3 {
    let step = part.positions.len().div_ceil(64).max(1);
    let (mut sum, mut n) = (DVec3::ZERO, 0.0);
    for p in part.positions.iter().step_by(step) {
        sum += color.at(t.transform_point3(DVec3::from_array(p.map(|x| x as f64))));
        n += 1.0;
    }
    if n > 0.0 { sum / n } else { color.at(t.transform_point3(DVec3::ZERO)) }
}

fn mean3(cols: &[gf::Vec3f]) -> Option<DVec3> {
    let sum = cols.iter().fold(DVec3::ZERO, |s, c| s + DVec3::new(c.x as f64, c.y as f64, c.z as f64));
    (!cols.is_empty()).then(|| sum / cols.len() as f64)
}

fn bind(l: &mut Layer, path: &str, material: usize) {
    l.meta(path, FieldKey::ApiSchemas.as_str(), Value::TokenListOp(ListOp::prepended(vec!["MaterialBindingAPI".into()])));
    l.rel(path, "material:binding", &format!("/World/Looks/mat_{material}"));
}

/// `fallback`: the color where a patterned color's primvar can't be read.
fn material(l: &mut Layer, path: &str, scene: &Scene, i: usize, fallback: DVec3) {
    l.prim(path, "Material", Specifier::Def);
    // a layered material previews as one of its layers
    let m = scene.preview_material(i);
    let patterned = !matches!(m.color, ColorSource::Solid { .. });

    // UsdPreviewSurface: what every USD reader understands
    let ps = format!("{path}/PreviewSurface");
    shader(l, &ps, "UsdPreviewSurface");
    if patterned {
        let rd = format!("{path}/DisplayColor");
        shader(l, &rd, "UsdPrimvarReader_float3");
        l.attr(&rd, "inputs:varname", "token", Value::Token("displayColor".into()));
        l.attr(&rd, "inputs:fallback", "float3", Value::Vec3f(v3f(fallback)));
        l.attr(&rd, "outputs:result", "float3", Value::None);
        l.connect(&ps, "inputs:diffuseColor", "color3f", &format!("{rd}.outputs:result"));
    } else {
        l.attr(&ps, "inputs:diffuseColor", "color3f", Value::Vec3f(v3f(m.color.at(DVec3::ZERO))));
    }
    l.attr(&ps, "inputs:metallic", "float", Value::Float(m.metallic as f32));
    l.attr(&ps, "inputs:roughness", "float", Value::Float(m.roughness as f32));
    l.attr(&ps, "inputs:ior", "float", Value::Float(m.ior as f32));
    if m.transmission > 0.0 {
        // the nearest it has to glass: see-through in previews
        l.attr(&ps, "inputs:opacity", "float", Value::Float((1.0 - m.transmission).max(0.1) as f32));
    }
    if m.emission != DVec3::ZERO && m.emission_fn.is_none() {
        l.attr(&ps, "inputs:emissiveColor", "color3f", Value::Vec3f(v3f(m.emission)));
    }
    l.attr(&ps, "outputs:surface", "token", Value::None);
    l.connect(path, "outputs:surface", "token", &format!("{ps}.outputs:surface"));

    // Cycles' own nodes, for HdCycles (the `cycles` render context)
    let out = cycles_surface(l, &format!("{path}/"), scene, i, 0);
    l.connect(path, "outputs:cycles:surface", "token", &out);
}

/// Material `i` as a Cycles closure, its nodes named `{p}Cycles…`; returns
/// the closure output's path. A layered material mixes its two layers'
/// closures with a Mix Shader (`p` grows by `Base`/`Top` for each).
fn cycles_surface(l: &mut Layer, p: &str, scene: &Scene, i: usize, depth: usize) -> String {
    let m = &scene.materials[i];
    if let Some(layer) = &m.layer
        && depth < crate::scene::MAX_LAYER_DEPTH
    {
        let base = cycles_surface(l, &format!("{p}Base"), scene, layer.base, depth + 1);
        let top = cycles_surface(l, &format!("{p}Top"), scene, layer.top, depth + 1);
        let fac = match &layer.amount_fn {
            Some(f) => cycles_func(l, &format!("{p}CyclesAmount"), f).into_iter().next().unwrap_or(In::Value(0.0)),
            None => In::Value(layer.amount),
        };
        // (1 - fac) · closure1 + fac · closure2; Cycles clamps fac to [0, 1]
        let mix = format!("{p}CyclesMix");
        shader(l, &mix, "cycles_mix_closure");
        input(l, &mix, "inputs:fac", fac);
        l.connect(&mix, "inputs:closure1", "token", &base);
        l.connect(&mix, "inputs:closure2", "token", &top);
        l.attr(&mix, "outputs:closure", "token", Value::None);
        return format!("{mix}.outputs:closure");
    }
    let bsdf = format!("{p}CyclesBsdf");
    shader(l, &bsdf, "cycles_principled_bsdf");
    match &m.color {
        ColorSource::Solid { color } => {
            l.attr(&bsdf, "inputs:base_color", "color3f", Value::Vec3f(v3f(*color)));
        }
        ColorSource::Checker { a, b, size } => {
            let geo = format!("{p}CyclesGeometry");
            shader(l, &geo, "cycles_geometry");
            l.attr(&geo, "outputs:position", "point3f", Value::None);
            let ck = format!("{p}CyclesChecker");
            shader(l, &ck, "cycles_checker_texture");
            l.connect(&ck, "inputs:vector", "point3f", &format!("{geo}.outputs:position"));
            // Cycles' color1 is where floor(x)+floor(y)+floor(z) is odd
            l.attr(&ck, "inputs:color1", "color3f", Value::Vec3f(v3f(*b)));
            l.attr(&ck, "inputs:color2", "color3f", Value::Vec3f(v3f(*a)));
            l.attr(&ck, "inputs:scale", "float", Value::Float((1.0 / size) as f32));
            l.attr(&ck, "outputs:color", "color3f", Value::None);
            l.connect(&bsdf, "inputs:base_color", "color3f", &format!("{ck}.outputs:color"));
        }
        ColorSource::Function { func } => {
            let c = cycles_color(l, &format!("{p}CyclesColor"), func);
            l.connect(&bsdf, "inputs:base_color", "color3f", &c);
        }
    }
    // Cycles clamps these to [0, 1] itself, as rays does
    for (name, plain, func) in [
        ("metallic", m.metallic, &m.metallic_fn),
        ("roughness", m.roughness, &m.roughness_fn),
        ("transmission_weight", m.transmission, &m.transmission_fn),
    ] {
        let v = match func {
            Some(f) => cycles_func(l, &format!("{p}Cycles_{name}"), f).remove(0),
            None => In::Value(plain),
        };
        input(l, &bsdf, &format!("inputs:{name}"), v);
    }
    l.attr(&bsdf, "inputs:ior", "float", Value::Float(m.ior as f32));
    match &m.emission_fn {
        Some(f) => {
            // `emission` holds the strength
            let c = cycles_color(l, &format!("{p}CyclesEmission"), f);
            l.connect(&bsdf, "inputs:emission_color", "color3f", &c);
            l.attr(&bsdf, "inputs:emission_strength", "float", Value::Float(m.emission.x as f32));
        }
        None if m.emission != DVec3::ZERO => {
            l.attr(&bsdf, "inputs:emission_color", "color3f", Value::Vec3f(v3f(m.emission)));
            l.attr(&bsdf, "inputs:emission_strength", "float", Value::Float(1.0));
        }
        None => {}
    }
    if let Some(f) = &m.bump
        && let h @ In::Link(_) = cycles_func(l, &format!("{p}CyclesBump"), f).remove(0)
    {
        // Distance 1: the height is in scene units, as rays reads it
        let bump = format!("{p}CyclesBumpNormal");
        shader(l, &bump, "cycles_bump");
        l.attr(&bump, "inputs:distance", "float", Value::Float(1.0));
        l.attr(&bump, "inputs:strength", "float", Value::Float(1.0));
        input(l, &bump, "inputs:height", h);
        l.attr(&bump, "outputs:normal", "normal3f", Value::None);
        l.connect(&bsdf, "inputs:normal", "normal3f", &format!("{bump}.outputs:normal"));
    }
    l.attr(&bsdf, "outputs:bsdf", "token", Value::None);
    format!("{bsdf}.outputs:bsdf")
}

/// A float input of a Cycles node: a value or a connection.
#[derive(Clone)]
enum In {
    Value(f64),
    Link(String),
}

fn input(l: &mut Layer, node: &str, name: &str, v: In) {
    match v {
        In::Value(c) => {
            l.attr(node, name, "float", Value::Float(c as f32));
        }
        In::Link(src) => l.connect(node, name, "float", &src),
    }
}

/// A runtime function as a graph of native Cycles nodes (math, Geometry
/// position, Noise Texture: `func::noise` is Cycles' own Perlin), under
/// prims named `{prefix}_{i}`; one input per output of the function. Cycles
/// evaluates it in the shader, as rays does (and re-evaluates it at offset
/// points for its Bump node).
fn cycles_func(l: &mut Layer, prefix: &str, f: &Func) -> Vec<In> {
    let mut regs: Vec<In> = Vec::with_capacity(f.ops.len());
    let mut xyz: Option<String> = None;
    let mut n = 0;
    for op in &f.ops {
        use Op::*;
        let r = |i: u32| regs[i as usize].clone();
        let v = match *op {
            Const(c) => In::Value(c),
            X | Y | Z => {
                let sep = xyz.get_or_insert_with(|| {
                    let geo = node(l, prefix, &mut n, "cycles_geometry");
                    l.attr(&geo, "outputs:position", "point3f", Value::None);
                    let sep = node(l, prefix, &mut n, "cycles_separate_xyz");
                    l.connect(&sep, "inputs:vector", "point3f", &format!("{geo}.outputs:position"));
                    for c in ["x", "y", "z"] {
                        l.attr(&sep, &format!("outputs:{c}"), "float", Value::None);
                    }
                    sep
                });
                let c = match op { X => "x", Y => "y", _ => "z" };
                In::Link(format!("{sep}.outputs:{c}"))
            }
            Add(a, b) => math(l, prefix, &mut n, "add", &[r(a), r(b)]),
            Sub(a, b) => math(l, prefix, &mut n, "subtract", &[r(a), r(b)]),
            Mul(a, b) => math(l, prefix, &mut n, "multiply", &[r(a), r(b)]),
            Div(a, b) => math(l, prefix, &mut n, "divide", &[r(a), r(b)]),
            // rays' remainder is Euclidean: floored for positive divisors
            Rem(a, b) => math(l, prefix, &mut n, "floored_modulo", &[r(a), r(b)]),
            Pow(a, b) => math(l, prefix, &mut n, "power", &[r(a), r(b)]),
            Powi(a, k) => math(l, prefix, &mut n, "power", &[r(a), In::Value(k as f64)]),
            Atan2(a, b) => math(l, prefix, &mut n, "arctan2", &[r(a), r(b)]),
            Min(a, b) => math(l, prefix, &mut n, "minimum", &[r(a), r(b)]),
            Max(a, b) => math(l, prefix, &mut n, "maximum", &[r(a), r(b)]),
            Lt(a, b) => math(l, prefix, &mut n, "less_than", &[r(a), r(b)]),
            Le(a, b) => {
                let gt = math(l, prefix, &mut n, "greater_than", &[r(a), r(b)]);
                math(l, prefix, &mut n, "subtract", &[In::Value(1.0), gt])
            }
            Eq(a, b) => {
                // Exact equality: Cycles' `compare` enforces a minimum 1e-5 epsilon.
                let diff = math(l, prefix, &mut n, "subtract", &[r(a), r(b)]);
                let ad = math(l, prefix, &mut n, "absolute", &[diff]);
                let ne = math(l, prefix, &mut n, "greater_than", &[ad, In::Value(0.0)]);
                math(l, prefix, &mut n, "subtract", &[In::Value(1.0), ne])
            }
            Select(c, a, b) => {
                let p = node(l, prefix, &mut n, "cycles_mix_float");
                l.attr(&p, "inputs:use_clamp", "bool", Value::Bool(false));
                let ac = math(l, prefix, &mut n, "absolute", &[r(c)]);
                let nz = math(l, prefix, &mut n, "greater_than", &[ac, In::Value(0.0)]);
                input(l, &p, "inputs:fac", nz);
                input(l, &p, "inputs:a", r(b));
                input(l, &p, "inputs:b", r(a));
                l.attr(&p, "outputs:result", "float", Value::None);
                In::Link(format!("{p}.outputs:result"))
            }
            Neg(a) => math(l, prefix, &mut n, "multiply", &[r(a), In::Value(-1.0)]),
            Sin(a) => math(l, prefix, &mut n, "sine", &[r(a)]),
            Cos(a) => math(l, prefix, &mut n, "cosine", &[r(a)]),
            Tan(a) => math(l, prefix, &mut n, "tangent", &[r(a)]),
            Asin(a) => math(l, prefix, &mut n, "arcsine", &[r(a)]),
            Acos(a) => math(l, prefix, &mut n, "arccosine", &[r(a)]),
            Atan(a) => math(l, prefix, &mut n, "arctangent", &[r(a)]),
            Sqrt(a) => math(l, prefix, &mut n, "sqrt", &[r(a)]),
            Abs(a) => math(l, prefix, &mut n, "absolute", &[r(a)]),
            Floor(a) => math(l, prefix, &mut n, "floor", &[r(a)]),
            Ceil(a) => math(l, prefix, &mut n, "ceil", &[r(a)]),
            Round(a) => math(l, prefix, &mut n, "round", &[r(a)]),
            Exp(a) => math(l, prefix, &mut n, "exponent", &[r(a)]),
            Ln(a) => math(l, prefix, &mut n, "logarithm", &[r(a), In::Value(std::f64::consts::E)]),
            Noise(a, b, c) => {
                let v = node(l, prefix, &mut n, "cycles_combine_xyz");
                input(l, &v, "inputs:x", r(a));
                input(l, &v, "inputs:y", r(b));
                input(l, &v, "inputs:z", r(c));
                l.attr(&v, "outputs:vector", "vector3f", Value::None);
                // one octave of signed Perlin noise, like rays' `noise`
                let p = node(l, prefix, &mut n, "cycles_noise_texture");
                l.connect(&p, "inputs:vector", "vector3f", &format!("{v}.outputs:vector"));
                l.attr(&p, "inputs:detail", "float", Value::Float(0.0));
                l.attr(&p, "inputs:use_normalize", "bool", Value::Bool(false));
                l.attr(&p, "outputs:fac", "float", Value::None);
                In::Link(format!("{p}.outputs:fac"))
            }
            Image(t, ch, a, b) => {
                let Some(tex) = f.textures.get(t as usize) else {
                    regs.push(In::Value(0.0));
                    continue;
                };
                let v = node(l, prefix, &mut n, "cycles_combine_xyz");
                input(l, &v, "inputs:x", r(a));
                input(l, &v, "inputs:y", r(b));
                l.attr(&v, "inputs:z", "float", Value::Float(0.0));
                l.attr(&v, "outputs:vector", "vector3f", Value::None);
                // the stored numbers, interpolated as they are: `data` (Non-Color),
                // alpha kept apart, Linear, Repeat (see `texture`)
                let file = OUT.with(|o| asset_path(&tex.0.path, &o.borrow()));
                let img = node(l, prefix, &mut n, "cycles_image_texture");
                l.connect(&img, "inputs:vector", "vector3f", &format!("{v}.outputs:vector"));
                l.attr(&img, "inputs:filename", "asset", Value::AssetPath(sdf::AssetPath::new(file)));
                for (k, val) in [("colorspace", "data"), ("alpha_type", "channel_packed"), ("interpolation", "linear"), ("extension", "periodic"), ("projection", "flat")] {
                    l.attr(&img, &format!("inputs:{k}"), "token", Value::Token(val.into()));
                }
                if ch == 3 {
                    l.attr(&img, "outputs:alpha", "float", Value::None);
                    In::Link(format!("{img}.outputs:alpha"))
                } else {
                    l.attr(&img, "outputs:color", "color3f", Value::None);
                    let sep = node(l, prefix, &mut n, "cycles_separate_color");
                    l.connect(&sep, "inputs:color", "color3f", &format!("{img}.outputs:color"));
                    let out = ["r", "g", "b"][ch as usize];
                    l.attr(&sep, &format!("outputs:{out}"), "float", Value::None);
                    In::Link(format!("{sep}.outputs:{out}"))
                }
            }
            Cellular(kind, a, b, c) => {
                use crate::func::Cellular as C;
                let mut args = [r(a), r(b), r(c)];
                if kind == C::Cell {
                    // White Noise of the floored point
                    for v in &mut args {
                        *v = math(l, prefix, &mut n, "floor", std::slice::from_ref(v));
                    }
                }
                let v = node(l, prefix, &mut n, "cycles_combine_xyz");
                for (name, a) in ["x", "y", "z"].iter().zip(args) {
                    input(l, &v, &format!("inputs:{name}"), a);
                }
                l.attr(&v, "outputs:vector", "vector3f", Value::None);
                let vector = format!("{v}.outputs:vector");
                if kind == C::Cell {
                    let w = node(l, prefix, &mut n, "cycles_white_noise_texture");
                    l.connect(&w, "inputs:vector", "vector3f", &vector);
                    l.attr(&w, "outputs:value", "float", Value::None);
                    In::Link(format!("{w}.outputs:value"))
                } else {
                    // Voronoi at scale 1, as rays' cells are unit cubes
                    let vo = node(l, prefix, &mut n, "cycles_voronoi_texture");
                    l.connect(&vo, "inputs:vector", "vector3f", &vector);
                    l.attr(&vo, "inputs:scale", "float", Value::Float(1.0));
                    l.attr(&vo, "inputs:detail", "float", Value::Float(0.0));
                    l.attr(&vo, "inputs:randomness", "float", Value::Float(1.0));
                    let feature = if kind == C::WorleyEdge { "distance_to_edge" } else { "f1" };
                    l.attr(&vo, "inputs:feature", "token", Value::Token(feature.into()));
                    l.attr(&vo, "inputs:metric", "token", Value::Token("euclidean".into()));
                    if kind == C::WorleyId {
                        l.attr(&vo, "outputs:color", "color3f", Value::None);
                        let sep = node(l, prefix, &mut n, "cycles_separate_color");
                        l.connect(&sep, "inputs:color", "color3f", &format!("{vo}.outputs:color"));
                        l.attr(&sep, "outputs:r", "float", Value::None);
                        In::Link(format!("{sep}.outputs:r"))
                    } else {
                        l.attr(&vo, "outputs:distance", "float", Value::None);
                        In::Link(format!("{vo}.outputs:distance"))
                    }
                }
            }
        };
        regs.push(v);
    }
    f.outputs.iter().map(|&o| regs[o as usize].clone()).collect()
}

/// A color function as Cycles nodes ending in a Combine Color; returns its
/// output's path.
fn cycles_color(l: &mut Layer, prefix: &str, f: &Func) -> String {
    let rgb = cycles_func(l, prefix, &linear_color(f));
    let cc = format!("{prefix}Combine");
    shader(l, &cc, "cycles_combine_color");
    for (name, c) in ["r", "g", "b"].iter().zip(rgb) {
        input(l, &cc, &format!("inputs:{name}"), c);
    }
    l.attr(&cc, "outputs:color", "color3f", Value::None);
    format!("{cc}.outputs:color")
}

/// `f`'s color outputs as `ColorSource::at` reads them: clamped to [0, 1]
/// (non-finite → 0) and taken from sRGB to linear, appended as ops.
fn linear_color(f: &Func) -> Func {
    use Op::*;
    let mut ops = f.ops.clone();
    let push = |ops: &mut Vec<Op>, op: Op| {
        ops.push(op);
        (ops.len() - 1) as u32
    };
    let outputs = f
        .outputs
        .iter()
        .map(|&c| {
            let zero = push(&mut ops, Const(0.0));
            let one = push(&mut ops, Const(1.0));
            let lo = push(&mut ops, Max(c, zero));
            let c = push(&mut ops, Min(lo, one));
            let knee = push(&mut ops, Const(0.04045));
            let low = push(&mut ops, Le(c, knee));
            let k = push(&mut ops, Const(12.92));
            let lin = push(&mut ops, Div(c, k));
            let a = push(&mut ops, Const(0.055));
            let ca = push(&mut ops, Add(c, a));
            let d = push(&mut ops, Const(1.055));
            let q = push(&mut ops, Div(ca, d));
            let g = push(&mut ops, Const(2.4));
            let pw = push(&mut ops, Pow(q, g));
            push(&mut ops, Select(low, lin, pw))
        })
        .collect();
    Func { ops, outputs, textures: f.textures.clone() }
}

fn node(l: &mut Layer, prefix: &str, n: &mut usize, id: &str) -> String {
    *n += 1;
    let p = format!("{prefix}_{n}");
    shader(l, &p, id);
    p
}

fn math(l: &mut Layer, prefix: &str, n: &mut usize, ty: &str, args: &[In]) -> In {
    let p = node(l, prefix, n, "cycles_math");
    l.attr(&p, "inputs:math_type", "token", Value::Token(ty.into()));
    for (k, a) in args.iter().enumerate() {
        input(l, &p, &format!("inputs:value{}", k + 1), a.clone());
    }
    l.attr(&p, "outputs:value", "float", Value::None);
    In::Link(format!("{p}.outputs:value"))
}


fn shader(l: &mut Layer, path: &str, id: &str) {
    l.prim(path, "Shader", Specifier::Def);
    let a = l.attr(path, "info:id", "token", Value::Token(id.into()));
    l.uniform(&a);
}

fn camera(l: &mut Layer, scene: &Scene) {
    let c = &scene.camera;
    let s = &scene.settings;
    let p = "/World/Camera";
    l.prim(p, "Camera", Specifier::Def);
    transform(l, p, frame(c.position, c.look_at - c.position, c.up));
    // Only the ratios matter; lens units are tenths of a scene unit.
    let vertical = 24.0;
    let focal = vertical * 0.5 / (c.fov.to_radians() * 0.5).tan();
    l.attr(p, "focalLength", "float", Value::Float(focal as f32));
    l.attr(p, "verticalAperture", "float", Value::Float(vertical as f32));
    l.attr(p, "horizontalAperture", "float", Value::Float((vertical * s.width as f64 / s.height as f64) as f32));
    l.attr(p, "clippingRange", "float2", Value::Vec2f(gf::vec2f(0.001, 1e6)));
    if c.aperture > 0.0 {
        // HdCycles: lens radius = focalLength · 0.1 / (2 · fStop)
        l.attr(p, "fStop", "float", Value::Float((focal * 0.1 / (2.0 * c.aperture)) as f32));
        l.attr(p, "focusDistance", "float", Value::Float(c.focus_distance as f32));
    }
    if s.exposure != 0.0 {
        l.attr(p, "exposure", "float", Value::Float(s.exposure as f32));
    }
}

fn render_settings(l: &mut Layer, scene: &Scene) {
    let s = &scene.settings;
    l.prim("/Render", "Scope", Specifier::Def);
    let p = "/Render/Settings";
    l.prim(p, "RenderSettings", Specifier::Def);
    let a = l.attr(p, "resolution", "int2", Value::Vec2i(gf::Vec2i { x: s.width as i32, y: s.height as i32 }));
    l.uniform(&a);
    l.rel(p, "camera", "/World/Camera");
}

fn light(l: &mut Layer, p: &str, light: &Light) {
    use std::f64::consts::PI;
    let (ty, color) = match light {
        Light::Point { color, .. } => ("SphereLight", color),
        Light::Sun { color, .. } => ("DistantLight", color),
        Light::Sphere { color, .. } => ("SphereLight", color),
        Light::Rect { color, .. } => ("RectLight", color),
        Light::Disk { color, .. } => ("DiskLight", color),
    };
    l.prim(p, ty, Specifier::Def);
    l.attr(p, "inputs:color", "color3f", Value::Vec3f(v3f(*color)));
    if matches!(light, Light::Sphere { .. } | Light::Rect { .. } | Light::Disk { .. }) {
        // rays draws these lights' bodies; HdCycles reads this to do the same
        l.attr(p, "visibleInPrimaryRay", "bool", Value::Bool(true));
    }
    let f = |x: f64| Value::Float(x as f32);
    // Area lights: intensity = radiance without the color (Light::radiance).
    let radiance = |power: f64, area: f64| power / (PI * area);
    match *light {
        Light::Point { position, power, .. } => {
            transform(l, p, DMat4::from_translation(position));
            l.attr(p, "inputs:radius", "float", f(0.0));
            l.attr(p, "treatAsPoint", "bool", Value::Bool(true));
            // radiant intensity, W/sr
            l.attr(p, "inputs:intensity", "float", f(power / (4.0 * PI)));
        }
        Light::Sun { direction, strength, angle, .. } => {
            // light travels along -direction, i.e. down the frame's -Z
            transform(l, p, frame(DVec3::ZERO, -direction, DVec3::Y));
            l.attr(p, "inputs:angle", "float", f(angle));
            l.attr(p, "inputs:normalize", "bool", Value::Bool(true));
            l.attr(p, "inputs:intensity", "float", f(strength));
        }
        Light::Sphere { center, radius, power, .. } => {
            transform(l, p, DMat4::from_translation(center));
            l.attr(p, "inputs:radius", "float", f(radius));
            l.attr(p, "inputs:intensity", "float", f(radiance(power, 4.0 * PI * radius * radius)));
        }
        Light::Rect { center, u, v, power, .. } => {
            // RectLight: width along X, height along Y, emits down -Z = u × v
            let (x, y) = (u.normalize(), -v.normalize());
            let z = x.cross(y);
            let m = DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), center.extend(1.0));
            transform(l, p, m);
            l.attr(p, "inputs:width", "float", f(2.0 * u.length()));
            l.attr(p, "inputs:height", "float", f(2.0 * v.length()));
            l.attr(p, "inputs:intensity", "float", f(radiance(power, 4.0 * u.cross(v).length())));
        }
        Light::Disk { center, normal, radius, power, .. } => {
            transform(l, p, frame(center, normal, DVec3::Y));
            l.attr(p, "inputs:radius", "float", f(radius));
            l.attr(p, "inputs:intensity", "float", f(radiance(power, PI * radius * radius)));
        }
    }
}

fn sky(l: &mut Layer, scene: &Scene, base: &Path, out: &Path, notes: &mut Vec<String>) -> Result<(), String> {
    let p = "/World/Lights/sky";
    match &scene.sky {
        Sky::Color { color } => {
            l.prim(p, "DomeLight", Specifier::Def);
            l.attr(p, "inputs:color", "color3f", Value::Vec3f(v3f(*color)));
        }
        Sky::Gradient { .. } => {
            let file = bake_gradient(scene, base, out)?;
            notes.push(format!("the gradient sky is baked to {}, which the layer refers to", file.display()));
            l.prim(p, "DomeLight", Specifier::Def);
            let name = file.file_name().unwrap().to_string_lossy().into_owned();
            l.attr(p, "inputs:texture:file", "asset", Value::AssetPath(sdf::AssetPath::new(format!("./{name}"))));
            l.attr(p, "inputs:texture:format", "token", Value::Token("latlong".into()));
        }
        Sky::Hdri { path, strength, rotation } => {
            let file = asset_path(&base.join(path), out);
            if file.contains("@@@") || file.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
                return Err(format!("invalid HDRI asset path: {path:?}"));
            }
            l.prim(p, "DomeLight", Specifier::Def);
            l.attr(p, "inputs:texture:file", "asset", Value::AssetPath(sdf::AssetPath::new(file)));
            l.attr(p, "inputs:texture:format", "token", Value::Token("latlong".into()));
            l.attr(p, "inputs:intensity", "float", Value::Float(*strength as f32));
            if *rotation != 0.0 {
                transform(l, p, DMat4::from_rotation_y(rotation.to_radians()));
            }
            notes.push("HDRI orientation follows the USD lat-long convention and may differ from rays' by a rotation".into());
        }
    }
    Ok(())
}

/// Bakes a gradient sky to a lat-long `.hdr` next to `out`
/// (`scene.usda` → `scene.sky.hdr`). It only depends on height, so the
/// lat-long convention's orientation is moot.
pub(crate) fn bake_gradient(scene: &Scene, base: &Path, out: &Path) -> Result<PathBuf, String> {
    let env = crate::render::sky::Env::new(&scene.sky, base)?;
    let (w, h) = (256u32, 128u32);
    let mut img = image::Rgb32FImage::new(w, h);
    for y in 0..h {
        let theta = (y as f64 + 0.5) / h as f64 * std::f64::consts::PI;
        let c = env.eval(DVec3::new(theta.sin(), theta.cos(), 0.0));
        for x in 0..w {
            img.put_pixel(x, y, image::Rgb([c.x as f32, c.y as f32, c.z as f32]));
        }
    }
    let file = sibling(out, "sky.hdr");
    img.save(&file).map_err(|e| format!("can't write {}: {e}", file.display()))?;
    Ok(file)
}

/// `file` as an asset path from the layer `out`: relative when it is in the
/// layer's directory or below, else absolute.
fn asset_path(file: &Path, out: &Path) -> String {
    let abs = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let file = abs(file);
    let dir = abs(out.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")));
    match file.strip_prefix(&dir) {
        Ok(rel) => format!("./{}", rel.to_string_lossy()),
        Err(_) => file.to_string_lossy().into_owned(),
    }
}

/// `scene.usda` + "sky.hdr" → `scene.sky.hdr`, in the same directory.
fn sibling(out: &Path, suffix: &str) -> PathBuf {
    let stem = out.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "scene".into());
    out.with_file_name(format!("{stem}.{suffix}"))
}

/// Builds the layer's specs, keeping the children lists in creation order.
struct Layer {
    data: sdf::Data,
    prim_children: HashMap<String, Vec<String>>,
    props: HashMap<String, Vec<String>>,
    order: Vec<String>,
}

impl Layer {
    fn new() -> Layer {
        let mut data = sdf::Data::new();
        data.create_spec(sdf::Path::abs_root(), SpecType::PseudoRoot);
        Layer { data, prim_children: HashMap::new(), props: HashMap::new(), order: Vec::new() }
    }

    fn spec(&mut self, path: &str) -> &mut sdf::SpecData {
        self.data.spec_mut(&sdf::path(path).unwrap()).unwrap_or_else(|| panic!("no spec at {path}"))
    }

    fn root_meta(&mut self, key: &str, v: Value) {
        self.data.spec_mut(&sdf::Path::abs_root()).unwrap().add(key, v);
    }

    fn prim(&mut self, path: &str, ty: &str, specifier: Specifier) {
        let (parent, name) = path.rsplit_once('/').unwrap();
        let parent = if parent.is_empty() { "/" } else { parent };
        self.prim_children.entry(parent.to_string()).or_default().push(name.to_string());
        self.order.push(path.to_string());
        let spec = self.data.create_spec(sdf::path(path).unwrap(), SpecType::Prim);
        spec.add(FieldKey::Specifier, Value::Specifier(specifier));
        spec.add(FieldKey::TypeName, Value::Token(ty.into()));
    }

    fn meta(&mut self, path: &str, key: &str, v: Value) {
        self.spec(path).add(key, v);
    }

    /// An attribute; `Value::None` declares it without a value. Returns its path.
    fn attr(&mut self, prim: &str, name: &str, ty: &str, v: Value) -> String {
        self.props.entry(prim.to_string()).or_default().push(name.to_string());
        let path = format!("{prim}.{name}");
        let spec = self.data.create_spec(sdf::path(&path).unwrap(), SpecType::Attribute);
        spec.add(FieldKey::TypeName, Value::Token(ty.into()));
        if !matches!(v, Value::None) {
            spec.add(FieldKey::Default, v);
        }
        path
    }

    fn uniform(&mut self, attr: &str) {
        self.spec(attr).add(FieldKey::Variability, Value::Variability(Variability::Uniform));
    }

    fn connect(&mut self, prim: &str, name: &str, ty: &str, source: &str) {
        let a = self.attr(prim, name, ty, Value::None);
        let op = ListOp::explicit(vec![sdf::path(source).unwrap()]);
        self.spec(&a).add(FieldKey::ConnectionPaths, Value::PathListOp(op));
    }

    fn rel(&mut self, prim: &str, name: &str, target: &str) {
        self.props.entry(prim.to_string()).or_default().push(name.to_string());
        let path = format!("{prim}.{name}");
        let spec = self.data.create_spec(sdf::path(&path).unwrap(), SpecType::Relationship);
        spec.add(FieldKey::TargetPaths, Value::PathListOp(ListOp::explicit(vec![sdf::path(target).unwrap()])));
        spec.add(FieldKey::Variability, Value::Variability(Variability::Uniform));
    }

    fn finish(mut self) -> sdf::Data {
        for (parent, kids) in std::mem::take(&mut self.prim_children) {
            let toks = kids.into_iter().map(Into::into).collect();
            self.spec(&parent).add(ChildrenKey::PrimChildren, Value::TokenVec(toks));
        }
        for (prim, props) in std::mem::take(&mut self.props) {
            let toks = props.into_iter().map(Into::into).collect();
            self.spec(&prim).add(ChildrenKey::PropertyChildren, Value::TokenVec(toks));
        }
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn export_to(src: &str, ext: &str) -> PathBuf {
        let scene = crate::lang::compile(src).unwrap();
        let dir = std::env::temp_dir().join(format!("rays-usd-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join(format!("t{}.{ext}", src.len()));
        export(&scene, Path::new("."), &out).unwrap();
        out
    }

    fn export_text(src: &str) -> String {
        std::fs::read_to_string(export_to(src, "usda")).unwrap()
    }

    #[test]
    fn images_are_cycles_image_textures() {
        let dir = std::env::temp_dir().join(format!("rays-usd-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        image::RgbImage::from_pixel(4, 4, image::Rgb([200, 100, 50])).save(dir.join("wood.png")).unwrap();
        let src = r#"camera { position <0,1,-3>  look_at <0,0,0> }
            fn c(p) = image("wood.png", p.x, p.z)
            fn h(p) = 0.001 * image_alpha("wood.png", p.x, p.z)
            plane { material { color c  bump h } }"#;
        let scene = crate::lang::compile_in(src, &dir).unwrap();
        let out = dir.join("scene.usda");
        export(&scene, &dir, &out).unwrap();
        let text = std::fs::read_to_string(&out).unwrap();
        for want in ["cycles_image_texture", "asset inputs:filename = @./wood.png@", "inputs:colorspace = \"data\"", "\"channel_packed\"", "\"periodic\"", "outputs:alpha", "cycles_separate_color"] {
            assert!(text.contains(want), "no {want} in the layer");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn binary_layer_composes_with_instances_and_bindings() {
        let out = export_to(
            r#"
            let blade = mesh { vertices [<0,0,0>, <0.1,0,0>, <0,1,0>]  triangles [<0,1,2>] }
            for i in 0..3 { blade { translate <i, 0, 0>  material { color #3a6 } } }
            sphere { radius 0.5 }
            "#,
            "usdc",
        );
        let stage = openusd::usd::Stage::open(out.to_str().unwrap()).unwrap();
        assert!(stage.composition_errors().is_empty(), "{:?}", stage.composition_errors());
        let inst = stage.prim("/World/instances_0/i2").unwrap();
        assert_eq!(inst.is_instance().unwrap(), true);
        assert!(inst.prototype().unwrap().is_some());
        let sphere = stage.prim("/World/sphere_3/part_0").unwrap(); // objects 0–2 are the blades
        assert_eq!(sphere.type_name().unwrap().unwrap().as_str(), "Mesh");
        let targets = sphere.relationship("material:binding").targets().unwrap();
        assert_eq!(targets.len(), 1);
        assert!(stage.prim(targets[0].clone()).unwrap().is_defined().unwrap());
    }

    #[test]
    fn writes_a_readable_stage() {
        let text = export_text(
            r#"
            camera { position <0, 1, 5>  look_at <0, 0.5, 0> }
            sphere_light { center <2, 2, 1>  radius 0.2  power 200 }
            sun { elevation 40  azimuth 30  strength 3 }
            plane { material { color checker(#fff, #000, 1) } }
            sphere { center <0, 0.5, 0>  radius 0.5  material glass }
            "#,
        );
        for want in [
            "upAxis = \"Y\"",
            "def Camera \"Camera\"",
            "def SphereLight \"light_0\"",
            "def DistantLight \"light_1\"",
            // UsdLux's name; Cycles' own nodes say `use_normalize`
            "bool inputs:normalize = 1",
            "def Mesh \"part_0\"",
            "uniform token subdivisionScheme = \"none\"",
            "rel material:binding = </World/Looks/mat_",
            "token outputs:cycles:surface.connect",
            "cycles_checker_texture",
            "inputs:transmission_weight = 1",
        ] {
            assert!(text.contains(want), "missing `{want}` in:\n{text}");
        }
        // the sphere light's glowing body is the UsdLux light itself
        assert_eq!(text.matches("def Mesh").count(), 2, "{text}");
        // and the stage reads back
        let data = openusd::usda::parser::Parser::new(&text).parse().unwrap();
        assert!(data.len() > 10);
    }

    #[test]
    fn bump_becomes_cycles_math_nodes() {
        let text = export_text(
            "camera { position <0,1,-3>  look_at <0,0,0> }
            fn ripples(p) = 0.004 * sin(p.x * 30) + 0.001 * noise(p * 12)
            plane { material { bump ripples } }",
        );
        for want in ["cycles_bump", "cycles_geometry", "cycles_noise_texture", "\"sine\"", "inputs:math_type"] {
            assert!(text.contains(want), "no {want} in the layer");
        }
        assert!(text.contains("inputs:normal.connect"));
        openusd::usda::parser::Parser::new(&text).parse().unwrap();
    }

    #[test]
    fn roughness_function_feeds_the_bsdf() {
        let text = export_text(
            "camera { position <0,1,-3>  look_at <0,0,0> }
            fn wet(p) = 0.2 + 0.3 * noise(p * 4)
            plane { material { roughness wet } }",
        );
        assert!(text.contains("Cycles_roughness_"));
        assert!(text.contains("inputs:roughness.connect"));
    }

    #[test]
    fn property_functions_feed_the_bsdf() {
        let text = export_text(
            "camera { position <0,1,-3>  look_at <0,0,0> }
            fn rust(p) = smoothstep(0.2, 0.5, noise(p * 3))
            fn glow(p) = mix(#000000, #ffcc66, step(0.5, p.x % 1))
            plane { material { metallic rust  transmission rust  emission glow  emission_strength 4 } }",
        );
        for want in ["inputs:metallic.connect", "inputs:transmission_weight.connect", "inputs:emission_color.connect", "float inputs:emission_strength = 4"] {
            assert!(text.contains(want), "no {want} in the layer");
        }
    }

    #[test]
    fn layered_materials_mix_closures() {
        let text = export_text(
            "camera { position <0,1,-3>  look_at <0,0,0> }
            fn peel(p) = step(0, p.y)
            sphere { material { base gold  top material { base rubber  top glass  amount 0.3 }  amount peel } }",
        );
        // the inner layer is also a material of its own (mat_4), and is
        // inlined into the outer one
        assert_eq!(text.matches("cycles_mix_closure").count(), 3);
        for want in ["TopCyclesMix", "BaseCyclesBsdf", "TopTopCyclesBsdf", "inputs:closure2.connect", "inputs:fac.connect", "outputs:cycles:surface.connect = </World/Looks/mat_"] {
            assert!(text.contains(want), "no {want} in the layer");
        }
    }

    #[test]
    fn cell_patterns_are_cycles_textures() {
        let text = export_text(
            "camera { position <0,1,-3>  look_at <0,0,0> }
            fn c(p) = rgb(cell(p * 4), worley(p * 3), worley_id(p))
            fn h(p) = 0.002 * worley_edge(p * 8)
            plane { material { color c  bump h } }",
        );
        for want in ["cycles_white_noise_texture", "cycles_voronoi_texture", "\"distance_to_edge\"", "\"f1\"", "cycles_separate_color", "inputs:scale = 1"] {
            assert!(text.contains(want), "no {want} in the layer");
        }
    }

    #[test]
    fn instances_reference_one_prototype() {
        let text = export_text(
            r#"
            let blade = mesh { vertices [<0,0,0>, <0.1,0,0>, <0,1,0>]  triangles [<0,1,2>] }
            for i in 0..5 { blade { translate <i, 0, 0> } }
            "#,
        );
        assert_eq!(text.matches("def Mesh").count(), 1, "{text}");
        assert_eq!(text.matches("instanceable = true").count(), 5, "{text}");
        assert!(text.contains("prepend references = </Prototypes/proto_0>"), "{text}");
    }

    #[test]
    fn a_mesh_placed_once_is_a_plain_object() {
        let text = export_text(
            r#"
            let tri = mesh { vertices [<0,0,0>, <1,0,0>, <0,1,0>]  triangles [<0,1,2>] }
            fn c(p) = mix(#000, #fff, p.x)
            tri { rotate <0, 90, 0>  translate <5, 0, 0>  material { color c } }
            "#,
        );
        assert!(!text.contains("instanceable"), "{text}");
        assert!(text.contains("def Xform \"mesh_0\""), "{text}");
        assert!(text.contains("(0, 1, 0, 0), (1, 0, 2.22"), "rotation kept: {text}");
        assert!(text.contains("(5, 0, 0, 1) )"), "translation kept: {text}");
        assert!(text.contains("interpolation = \"vertex\""), "per-vertex colors: {text}");
    }

    #[test]
    fn area_light_intensity_is_its_radiance() {
        let scene = crate::lang::compile("rect_light { center <0, 2, 0>  width 2  height 1  power 100 }").unwrap();
        let mut l = Layer::new();
        light(&mut l, "/L", &scene.lights[0]);
        let data = l.finish();
        let spec = data.spec(&sdf::path("/L.inputs:intensity").unwrap()).unwrap();
        let Some(Value::Float(i)) = spec.get(FieldKey::Default.as_str()) else { panic!("no intensity") };
        let want = 100.0 / (std::f64::consts::PI * 2.0); // power / (π · area)
        assert!((*i as f64 - want).abs() < 1e-4, "{i} vs {want}");
    }

    #[test]
    fn rejects_usda_asset_path_injection() {
        let scene = crate::lang::compile(r#"sky { hdri "evil@@@\n def Xform \"pwn\" {}" }"#).unwrap();
        let out = std::env::temp_dir().join("rays_usd_inject_test.usda");
        let err = export(&scene, Path::new("."), &out).unwrap_err();
        assert!(err.contains("invalid HDRI asset path"), "{err}");
    }
}
