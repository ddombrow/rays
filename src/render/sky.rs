//! Environment lighting: solid color, a three-color gradient, or an
//! equirectangular HDRI.

use glam::DVec3;
use std::f64::consts::PI;
use std::path::Path;

use crate::scene::Sky;

pub enum Env {
    Color(DVec3),
    Gradient { zenith: DVec3, horizon: DVec3, ground: DVec3 },
    Hdri { data: Vec<f32>, w: usize, h: usize, strength: f64, rotation: f64 },
}

impl Env {
    /// `base` is the directory relative paths (HDRI files) resolve against.
    pub fn new(sky: &Sky, base: &Path) -> Result<Env, String> {
        Ok(match sky {
            Sky::Color { color } => Env::Color(*color),
            Sky::Gradient { zenith, horizon, ground } => Env::Gradient { zenith: *zenith, horizon: *horizon, ground: *ground },
            Sky::Hdri { path, strength, rotation } => {
                let full = base.join(path);
                let img = image::open(&full).map_err(|e| format!("can't load HDRI {}: {e}", full.display()))?;
                let rgb = img.to_rgb32f();
                let (w, h) = (rgb.width() as usize, rgb.height() as usize);
                Env::Hdri { data: rgb.into_raw(), w, h, strength: *strength, rotation: rotation.to_radians() }
            }
        })
    }

    pub fn eval(&self, d: DVec3) -> DVec3 {
        match self {
            Env::Color(c) => *c,
            Env::Gradient { zenith, horizon, ground } => {
                if d.y >= 0.0 {
                    horizon.lerp(*zenith, d.y.powf(0.6))
                } else {
                    horizon.lerp(*ground, (-d.y * 6.0).min(1.0))
                }
            }
            Env::Hdri { data, w, h, strength, rotation } => {
                // -Z is the image center, +X to the right (Blender-like)
                let phi = d.x.atan2(-d.z) + rotation;
                let u = (phi / (2.0 * PI) + 0.5).rem_euclid(1.0);
                let v = d.y.clamp(-1.0, 1.0).acos() / PI;
                let x = ((u * *w as f64) as usize).min(w - 1);
                let y = ((v * *h as f64) as usize).min(h - 1);
                let i = (y * w + x) * 3;
                DVec3::new(data[i] as f64, data[i + 1] as f64, data[i + 2] as f64) * *strength
            }
        }
    }
}
