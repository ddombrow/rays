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
}

fn default_true() -> bool {
    true
}

fn default_noise() -> f64 {
    0.004
}

impl Default for Settings {
    fn default() -> Self {
        Settings { width: 640, height: 480, samples: 64, bounces: 8, exposure: 0.0, clamp: 10.0, seed: 0, noise_threshold: default_noise(), denoise: true }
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
            ColorSource::Function { func } => {
                let c = func.color(p);
                let c = if c.is_finite() { c.clamp(DVec3::ZERO, DVec3::ONE) } else { DVec3::ZERO };
                crate::lang::lower::srgb_to_linear(c)
            }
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
    /// Emitted radiance (linear color × strength).
    pub emission: DVec3,
    /// Bump: a height in meters (world space, along the normal) whose
    /// gradient tilts the shading normal; `bump_strength` is folded in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bump: Option<Func>,
    /// Roughness as a function of the point, clamped to [0, 1] (as Cycles
    /// does); `roughness` then only serves previews.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roughness_fn: Option<Func>,
}

impl Material {
    /// Roughness at world point `p`.
    pub fn roughness_at(&self, p: DVec3) -> f64 {
        match &self.roughness_fn {
            // NaN → 0 and ∞ → 1, as Cycles' saturatef
            Some(f) => f.value(p).max(0.0).min(1.0),
            None => self.roughness,
        }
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
            roughness_fn: None,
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
