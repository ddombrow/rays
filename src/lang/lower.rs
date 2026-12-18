//! Lowers evaluated blocks into the scene IR, validating every property.

use std::collections::HashMap;
use std::mem::{discriminant, Discriminant};

use glam::{DMat4, DQuat, DVec3};

use super::error::{suggest, Error, Span};
use super::eval::{Block, Item, Value};
use super::trace::{self, Returns};
use crate::scene::*;

const GEOMETRY: &[&str] = &["sphere", "box", "cylinder", "cone", "plane", "torus", "blob", "isosurface", "union", "intersection", "difference"];
const TRANSFORMS: &[&str] = &["translate", "rotate", "scale"];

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
            objects: vec![],
        },
        material_index: HashMap::new(),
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
            objects: vec![],
        },
        material_index: HashMap::new(),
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
