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
        Light::Rect { center, u, v, .. } => {
            let (a, b) = rng.f2();
            let q = center + u * (2.0 * a - 1.0) + v * (2.0 * b - 1.0);
            area_sample(light, p, q, u.cross(v), 4.0 * u.cross(v).length())
        }
        Light::Disk { center, normal, radius, .. } => {
            let (a, b) = rng.f2();
            let (t, s) = normal.any_orthonormal_pair();
            let (r, phi) = (radius * a.sqrt(), 2.0 * PI * b);
            let q = center + (t * phi.cos() + s * phi.sin()) * r;
            area_sample(light, p, q, normal, PI * radius * radius)
        }
    }
}

/// A sample at point `q` of a flat light facing `n`, with area `area`,
/// seen from `p`: chosen uniformly by area, so the solid-angle pdf is
/// d² / (area · cos).
fn area_sample(light: &Light, p: DVec3, q: DVec3, n: DVec3, area: f64) -> Option<LightSample> {
    let v = q - p;
    let d = v.length();
    let wi = v / d;
    let cos = -wi.dot(n.normalize());
    if cos <= 1e-8 || d <= 0.0 {
        return None; // behind the light, or edge on
    }
    let pdf = d * d / (area * cos);
    Some(LightSample { wi, li: light.radiance() / pdf, pdf, dist: d })
}

/// Whether a ray going in direction `d` that hit a light's body (with
/// surface normal `n` there) sees its lit side.
pub fn lit_side(light: &Light, n: DVec3, d: DVec3) -> bool {
    match *light {
        Light::Rect { u, v, .. } => u.cross(v).dot(d) < 0.0,
        Light::Disk { normal, .. } => normal.dot(d) < 0.0,
        _ => n.dot(d) < 0.0,
    }
}

/// Solid-angle pdf with which `sample`, from `p`, would have picked the
/// direction toward point `q` on a light's body (for MIS when a BSDF ray
/// hits it there).
pub fn pdf(light: &Light, p: DVec3, q: DVec3) -> f64 {
    let flat = |n: DVec3, area: f64| {
        let v = q - p;
        let d2 = v.length_squared();
        let cos = (v.normalize_or_zero().dot(n.normalize())).abs();
        if cos <= 1e-8 { 0.0 } else { d2 / (area * cos) }
    };
    match *light {
        Light::Sphere { center, radius, .. } => match sphere_cone(radius, (center - p).length()) {
            Some((_, one_minus)) => 1.0 / (2.0 * PI * one_minus),
            None => 0.0,
        },
        Light::Rect { u, v, .. } => flat(u.cross(v), 4.0 * u.cross(v).length()),
        Light::Disk { normal, radius, .. } => flat(normal, PI * radius * radius),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// What `sample` reports as its pdf must be what `pdf` computes for
    /// the same direction, or MIS weights don't sum to one; and the light
    /// must only shine from its lit side.
    #[test]
    fn area_light_pdfs_agree() {
        let lights = [
            Light::Rect { center: DVec3::new(0.0, 2.0, 0.0), u: DVec3::new(0.3, 0.0, 0.0), v: DVec3::new(0.0, 0.0, 0.2), color: DVec3::ONE, power: 100.0 },
            Light::Disk { center: DVec3::new(0.0, 2.0, 0.0), normal: DVec3::NEG_Y, radius: 0.4, color: DVec3::ONE, power: 100.0 },
        ];
        // the rect's u × v points down (-y), like the disk's normal
        assert!(lights.iter().all(|l| lit_side(l, DVec3::ZERO, DVec3::Y)));
        let mut rng = Rng::new(7, 0);
        for light in &lights {
            for k in 0..200 {
                let p = DVec3::new((k % 7) as f64 * 0.3 - 1.0, (k % 3) as f64 * 0.4 - 0.5, (k % 5) as f64 * 0.3 - 0.6);
                let s = sample(light, p, &mut rng).expect("below the light, it is visible");
                let q = p + s.wi * s.dist;
                assert!((q.y - 2.0).abs() < 1e-9, "the sample is on the light");
                let back = pdf(light, p, q);
                assert!((back / s.pdf - 1.0).abs() < 1e-9, "{back} vs {}", s.pdf);
            }
            // above it, the light is dark
            assert!(sample(light, DVec3::new(0.0, 3.0, 0.0), &mut rng).is_none());
        }
    }

    /// Far away, an area light delivers what a point light of the same
    /// power would straight below a Lambertian emitter: E = P / (π d²).
    #[test]
    fn area_light_power() {
        let light = Light::Disk { center: DVec3::new(0.0, 50.0, 0.0), normal: DVec3::NEG_Y, radius: 0.1, color: DVec3::ONE, power: 100.0 };
        let mut rng = Rng::new(1, 0);
        let s = sample(&light, DVec3::ZERO, &mut rng).unwrap();
        let e = s.li.x * s.wi.y; // radiance / pdf × cos at the receiver
        let want = 100.0 / (PI * 2500.0);
        assert!((e / want - 1.0).abs() < 1e-4, "{e} vs {want}");
    }
}
