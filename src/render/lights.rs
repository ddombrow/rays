//! Light sampling for next-event estimation.
//! Conventions follow Cycles: a point light of power P (W) has intensity
//! P / 4π; a sphere light has radiance P / (4π² r²); sun strength is
//! irradiance (W/m²).

use glam::DVec3;
use std::f64::consts::PI;

use super::sampling::{to_world, uniform_cone, Rng};
use crate::scene::Light;

pub struct LightSample {
    pub wi: DVec3,
    /// Radiance / pdf (for delta lights: the incident irradiance term).
    pub li: DVec3,
    /// Solid-angle pdf; 0 for delta lights (no MIS).
    pub pdf: f64,
    pub dist: f64,
}

/// Cosine of the half-angle of a sphere seen from distance `d`, and
/// 1 - cos computed stably.
fn sphere_cone(radius: f64, d: f64) -> Option<(f64, f64)> {
    if d <= radius * 1.0001 {
        return None;
    }
    let sin2 = (radius / d).powi(2);
    let cos_max = (1.0 - sin2).sqrt();
    Some((cos_max, sin2 / (1.0 + cos_max)))
}

fn sun_half_angle(angle_deg: f64) -> f64 {
    (angle_deg * 0.5).to_radians()
}

pub fn sample(light: &Light, p: DVec3, rng: &mut Rng) -> Option<LightSample> {
    match *light {
        Light::Point { position, color, power } => {
            let v = position - p;
            let d2 = v.length_squared();
            let d = d2.sqrt();
            Some(LightSample { wi: v / d, li: color * (power / (4.0 * PI) / d2), pdf: 0.0, dist: d })
        }
        Light::Sun { direction, color, strength, angle } => {
            let half = sun_half_angle(angle);
            if half < 1e-6 {
                return Some(LightSample { wi: direction, li: color * strength, pdf: 0.0, dist: f64::INFINITY });
            }
            let cos_max = half.cos();
            let wi = to_world(uniform_cone(rng.f2(), cos_max), direction);
            let pdf = 1.0 / (2.0 * PI * (1.0 - cos_max));
            // radiance = E / solid angle, so radiance / pdf = E
            Some(LightSample { wi, li: color * strength, pdf, dist: f64::INFINITY })
        }
        Light::Sphere { center, radius, color, power } => {
            let v = center - p;
            let d = v.length();
            let (cos_max, one_minus) = sphere_cone(radius, d)?;
            let axis = v / d;
            let wi = to_world(uniform_cone(rng.f2(), cos_max), axis);
            // distance to the sphere's near surface along wi
            let b = wi.dot(v);
            let disc = (b * b - (d * d - radius * radius)).max(0.0);
            let dist = b - disc.sqrt();
            let pdf = 1.0 / (2.0 * PI * one_minus);
            let radiance = color * (power / (4.0 * PI * PI * radius * radius));
            Some(LightSample { wi, li: radiance / pdf, pdf, dist })
        }
    }
}

/// Solid-angle pdf that `sample` would have produced direction toward a
/// sphere light seen from `p` (for MIS when a BSDF ray hits it).
pub fn sphere_pdf(light: &Light, p: DVec3) -> f64 {
    match *light {
        Light::Sphere { center, radius, .. } => match sphere_cone(radius, (center - p).length()) {
            Some((_, one_minus)) => 1.0 / (2.0 * PI * one_minus),
            None => 0.0,
        },
        _ => 0.0,
    }
}

/// If direction `d` looks into a sun's disc: (radiance, pdf).
pub fn sun_hit(light: &Light, d: DVec3) -> Option<(DVec3, f64)> {
    if let Light::Sun { direction, color, strength, angle } = *light {
        let half = sun_half_angle(angle);
        if half < 1e-6 {
            return None;
        }
        let cos_max = half.cos();
        if d.dot(direction) >= cos_max {
            let pdf = 1.0 / (2.0 * PI * (1.0 - cos_max));
            return Some((color * strength * pdf, pdf));
        }
    }
    None
}
