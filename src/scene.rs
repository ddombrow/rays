//! The scene IR: a plain, renderer-independent description of a scene,
//! serializable to JSON. The language compiles to this; renderers and
//! exporters consume it.
//!
//! Conventions: right-handed, +Y up, meters. Colors are *linear* RGB here
//! (the language converts from sRGB). Transforms are object-to-world
//! matrices applied to canonical unit shapes.

use glam::{DMat4, DVec3};
use serde::{Deserialize, Serialize};

pub use crate::func::Func;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scene {
    pub settings: Settings,
    pub camera: Camera,
    pub sky: Sky,
    pub lights: Vec<Light>,
    pub materials: Vec<Material>,
    /// Triangle meshes, each stored once however many times it is placed
    /// (`Node::Mesh` refers to them by index).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub meshes: Vec<Mesh>,
    pub objects: Vec<Node>,
}

/// Maximum nesting depth for layered materials, shared across CPU, GPU, and USD.
pub const MAX_LAYER_DEPTH: usize = 16;

impl Scene {
    /// The material to shade with at `p` for material `i`: a layered
    /// material picks its top with probability `amount` (so on average the
    /// two blend, like Cycles' Mix Shader), recursively. `u` is a uniform
    /// random number in [0, 1); it is reused, rescaled, at each level.
    pub fn shading_material(&self, mut i: usize, p: DVec3, mut u: f64) -> &Material {
        for _ in 0..MAX_LAYER_DEPTH {
            let m = &self.materials[i];
            let Some(l) = &m.layer else { return m };
            let a = l.amount_at(p);
            if a <= 0.0 {
                i = l.base;
            } else if a >= 1.0 {
                i = l.top;
            } else if u < a {
                i = l.top;
                u = (u / a).min(1.0 - f64::EPSILON);
            } else {
                i = l.base;
                u = ((u - a) / (1.0 - a)).min(1.0 - f64::EPSILON);
            }
        }
        &self.materials[i]
    }

    /// A single material standing for material `i` in previews: a layered
    /// material shows its base, or its top when the amount is a number
    /// above one half.
    pub fn preview_material(&self, mut i: usize) -> &Material {
        for _ in 0..MAX_LAYER_DEPTH {
            let m = &self.materials[i];
            let Some(l) = &m.layer else { return m };
            i = if l.amount_fn.is_none() && l.amount > 0.5 { l.top } else { l.base };
        }
        &self.materials[i]
    }
}

/// A layered material: `top` over `base`, blended by `amount` (0 = all
/// base, 1 = all top; clamped per point, as Cycles' Mix Shader does).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Layer {
    pub base: usize,
    pub top: usize,
    pub amount: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount_fn: Option<Func>,
}

impl Layer {
    pub fn amount_at(&self, p: DVec3) -> f64 {
        self.amount_fn.as_ref().map_or(self.amount, |f| saturate(f.value(p)))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub bounces: u32,
    /// Exposure in stops.
    pub exposure: f64,
    /// Clamp for indirect sample radiance, 0 = off. Tames fireflies.
    pub clamp: f64,
    pub seed: u32,
    /// Adaptive sampling: a pixel stops once its noise (standard error in
    /// display units, 0..1) is below this. 0 = always take all samples.
    #[serde(default = "default_noise")]
    pub noise_threshold: f64,
    /// Run the AI denoiser (Open Image Denoise) on the final image.
    #[serde(default = "default_true")]
    pub denoise: bool,
    /// Displacement dicing: the longest a displaced triangle's edge may
    /// look on screen, in pixels (see `displace`).
    #[serde(default = "default_dicing")]
    pub dicing: f64,
}

fn default_dicing() -> f64 {
    2.0
}

fn default_true() -> bool {
    true
}

fn default_noise() -> f64 {
    0.004
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            width: 640,
            height: 480,
            samples: 64,
            bounces: 8,
            exposure: 0.0,
            clamp: 10.0,
            seed: 0,
            noise_threshold: default_noise(),
            denoise: true,
            dicing: default_dicing(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Camera {
    pub position: DVec3,
    pub look_at: DVec3,
    pub up: DVec3,
    /// Vertical field of view in degrees.
    pub fov: f64,
    /// Lens radius in meters; 0 = pinhole.
    pub aperture: f64,
    pub focus_distance: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            position: DVec3::new(0.0, 1.5, 5.0),
            look_at: DVec3::new(0.0, 0.5, 0.0),
            up: DVec3::Y,
            fov: 40.0,
            aperture: 0.0,
            focus_distance: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Sky {
    Color { color: DVec3 },
    Gradient { zenith: DVec3, horizon: DVec3, ground: DVec3 },
    Hdri { path: String, strength: f64, rotation: f64 },
}

impl Default for Sky {
    fn default() -> Self {
        Sky::Gradient {
            zenith: DVec3::new(0.25, 0.4, 0.75),
            horizon: DVec3::new(0.85, 0.9, 1.0),
            ground: DVec3::new(0.2, 0.18, 0.16),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Light {
    /// Power in watts, Blender-style.
    Point { position: DVec3, color: DVec3, power: f64 },
    /// `direction` points from the scene toward the sun. Strength is
    /// irradiance in W/m², angle is the sun disc's angular diameter (deg).
    Sun { direction: DVec3, color: DVec3, strength: f64, angle: f64 },
    /// A visible glowing sphere. Power in watts.
    Sphere { center: DVec3, radius: f64, color: DVec3, power: f64 },
    /// A glowing rectangle, lit on one side: the side `u × v` points to.
    /// `u` and `v` are half its edges (at right angles). Power in watts.
    Rect { center: DVec3, u: DVec3, v: DVec3, color: DVec3, power: f64 },
    /// A glowing disk, lit on the side `normal` points to. Power in watts.
    Disk { center: DVec3, normal: DVec3, radius: f64, color: DVec3, power: f64 },
}

impl Light {
    /// Where a light is, for hints and approximate previews (the sun has no place).
    pub fn position(&self) -> Option<DVec3> {
        match *self {
            Light::Point { position, .. } => Some(position),
            Light::Sphere { center, .. } | Light::Rect { center, .. } | Light::Disk { center, .. } => Some(center),
            Light::Sun { .. } => None,
        }
    }

    /// The radiance of an area light's surface: Cycles' convention, power
    /// spread over its area and out into the hemisphere (P / πA).
    pub fn radiance(&self) -> DVec3 {
        use std::f64::consts::PI;
        match *self {
            Light::Sphere { radius, color, power, .. } => color * power / (PI * 4.0 * PI * radius * radius),
            Light::Rect { u, v, color, power, .. } => color * power / (PI * 4.0 * u.cross(v).length()),
            Light::Disk { radius, color, power, .. } => color * power / (PI * PI * radius * radius),
            Light::Point { .. } | Light::Sun { .. } => DVec3::ZERO,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ColorSource {
    Solid { color: DVec3 },
    Checker { a: DVec3, b: DVec3, size: f64 },
    /// A runtime function of the world-space point returning an *sRGB*
    /// color (converted to linear when evaluated).
    Function { func: Func },
}

impl ColorSource {
    /// Linear color at world point `p`.
    pub fn at(&self, p: DVec3) -> DVec3 {
        match self {
            ColorSource::Solid { color } => *color,
            ColorSource::Checker { a, b, size } => {
                let q = (p / *size).floor();
                if (q.x + q.y + q.z).rem_euclid(2.0) < 0.5 { *a } else { *b }
            }
            ColorSource::Function { func } => function_color(func, p),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Material {
    pub color: ColorSource,
    pub metallic: f64,
    pub roughness: f64,
    pub transmission: f64,
    pub ior: f64,
    /// Emitted radiance (linear color × strength). With `emission_fn`, the
    /// strength alone (all three channels), applied to the function's color.
    pub emission: DVec3,
    /// Bump: a height in meters (world space, along the normal) whose
    /// gradient tilts the shading normal; `bump_strength` is folded in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump: Option<Func>,
    /// Displacement: a height in meters (world space, along the surface
    /// normal) that moves the surface itself. Renderers and exporters don't
    /// read it: `displace::bake` first turns what uses it into finely diced,
    /// displaced meshes and clears it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displace: Option<Func>,
    /// Roughness as a function of the point, clamped to [0, 1] (as Cycles
    /// does); `roughness` then only serves previews.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_fn: Option<Func>,
    /// Metallic as a function of the point, clamped to [0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_fn: Option<Func>,
    /// Transmission as a function of the point, clamped to [0, 1].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transmission_fn: Option<Func>,
    /// Emission color as a function of the point (sRGB, read like a color
    /// function), times `emission`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission_fn: Option<Func>,
    /// When set, this material is a blend of two others (indices into
    /// `Scene::materials`) and its own properties are unused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<Layer>,
}

/// A color function's linear color at `p`: its sRGB output clamped to
/// [0, 1] (non-finite → black).
pub fn function_color(func: &Func, p: DVec3) -> DVec3 {
    let c = func.color(p);
    let c = if c.is_finite() { c.clamp(DVec3::ZERO, DVec3::ONE) } else { DVec3::ZERO };
    crate::lang::lower::srgb_to_linear(c)
}

/// A number in [0, 1] from a function: NaN → 0 and ∞ → 1, as Cycles'
/// `saturatef`.
#[allow(clippy::manual_clamp)] // `clamp` would keep NaN
fn saturate(v: f64) -> f64 {
    v.max(0.0).min(1.0)
}

impl Material {
    /// Roughness at world point `p`.
    pub fn roughness_at(&self, p: DVec3) -> f64 {
        self.roughness_fn.as_ref().map_or(self.roughness, |f| saturate(f.value(p)))
    }

    pub fn metallic_at(&self, p: DVec3) -> f64 {
        self.metallic_fn.as_ref().map_or(self.metallic, |f| saturate(f.value(p)))
    }

    pub fn transmission_at(&self, p: DVec3) -> f64 {
        self.transmission_fn.as_ref().map_or(self.transmission, |f| saturate(f.value(p)))
    }

    /// Emitted radiance at `p`.
    pub fn emission_at(&self, p: DVec3) -> DVec3 {
        match &self.emission_fn {
            Some(func) => self.emission * function_color(func, p),
            None => self.emission,
        }
    }

    /// Whether the material may be partly transparent somewhere.
    /// (A layered material says yes: it would take the scene to tell.)
    pub fn may_transmit(&self) -> bool {
        self.transmission > 0.0 || self.transmission_fn.is_some() || self.layer.is_some()
    }
}

impl Default for Material {
    fn default() -> Self {
        Material {
            color: ColorSource::Solid { color: DVec3::splat(0.8) },
            metallic: 0.0,
            roughness: 0.5,
            transmission: 0.0,
            ior: 1.5,
            emission: DVec3::ZERO,
            bump: None,
            displace: None,
            roughness_fn: None,
            metallic_fn: None,
            transmission_fn: None,
            emission_fn: None,
            layer: None,
        }
    }
}

/// One soft shape in a blob: everything within radius 1 of the segment
/// from the origin to (0, `length`, 0), before `transform`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlobPart {
    /// 0 for a sphere.
    pub length: f64,
    pub transform: DMat4,
    /// Pushes the surface away instead of adding to it.
    #[serde(default)]
    pub negative: bool,
}

/// A triangle mesh in its own space. Triangles are counter-clockwise seen
/// from outside; they render from both sides.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    /// One per position, for smooth shading; empty = flat triangles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Canonical shapes, all in their own local space:
/// - `Sphere`: unit sphere at the origin
/// - `Cube`: the cube [-1, 1]³
/// - `Cylinder`: radius 1, y from 0 to 1, capped
/// - `Cone`: y from 0 (radius 1) to 1 (radius `top`), capped
/// - `Plane`: the half-space y ≤ 0 (surface y = 0, normal +Y)
/// - `Torus`: in the XZ plane, major radius 1, minor radius `minor`
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Shape {
    Sphere,
    Cube,
    Cylinder,
    Cone { top: f64 },
    Plane,
    Torus { minor: f64 },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum CsgOp {
    Union,
    Intersection,
    Difference,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "node", rename_all = "snake_case")]
pub enum Node {
    Primitive {
        shape: Shape,
        transform: DMat4,
        material: usize,
        /// Index into `Scene::lights` if this is a light's visible body.
        #[serde(skip_serializing_if = "Option::is_none", default)]
        light: Option<usize>,
    },
    Csg { op: CsgOp, children: Vec<Node> },
    /// Metaballs; see `render::blob` for the field. `reach` (> 1) is how far
    /// each part's influence extends, in multiples of its radius.
    Blob { reach: f64, parts: Vec<BlobPart>, material: usize },
    /// The region where `func(p) < threshold`, inside the box [min, max];
    /// `p` is in the shape's own space, `transform` places it in the world.
    Isosurface { func: Func, threshold: f64, min: DVec3, max: DVec3, transform: DMat4, material: usize },
    /// One placement of `Scene::meshes[mesh]`.
    Mesh { mesh: usize, transform: DMat4, material: usize },
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Picking a layer per hit blends them in the right proportions, down
    /// nested layers too.
    #[test]
    fn layers_are_picked_in_proportion() {
        let plain = |c: f64| Material { color: ColorSource::Solid { color: DVec3::splat(c) }, ..Material::default() };
        let layer = |base, top, amount| Material { layer: Some(Layer { base, top, amount, amount_fn: None }), ..Material::default() };
        let mut scene: Scene = serde_json::from_str(&serde_json::to_string(&crate::lang::compile("").unwrap()).unwrap()).unwrap();
        scene.materials = vec![plain(0.0), plain(1.0), plain(2.0), layer(0, 1, 0.25), layer(3, 2, 0.5)];
        // material 4: half 2, half (3/4 of 0, 1/4 of 1)
        let n = 100_000;
        let mut counts = [0.0; 3];
        for k in 0..n {
            let u = (k as f64 + 0.5) / n as f64;
            let m = scene.shading_material(4, DVec3::ZERO, u);
            counts[m.color.at(DVec3::ZERO).x as usize] += 1.0 / n as f64;
        }
        for (got, want) in counts.iter().zip([0.375, 0.125, 0.5]) {
            assert!((got - want).abs() < 1e-3, "{counts:?}");
        }
        // Nested layer with u very close to 1.0 and inner a == 1.0 must pick top (never base/NaN)
        let inner = layer(0, 1, 1.0);
        scene.materials.push(inner); // index 5
        scene.materials.push(layer(5, 2, 0.3)); // index 6
        let m = scene.shading_material(6, DVec3::ZERO, f64::from_bits(1.0_f64.to_bits() - 1));
        assert_eq!(m.color.at(DVec3::ZERO), DVec3::splat(1.0));
    }
}
