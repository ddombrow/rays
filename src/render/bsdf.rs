//! A compact principled-style BSDF: Lambert diffuse + GGX specular
//! (dielectric or metal) + smooth/rough dielectric transmission.
//!
//! Directions are world space. `wo` points away from the surface toward the
//! viewer; `wi` points away from the surface toward the light.

use glam::DVec3;
use std::f64::consts::PI;

use super::sampling::{basis, cosine_hemisphere, luminance, to_world, Rng};
use crate::scene::Material;

pub struct Bsdf {
    /// Shading normal, on the same side as `wo`.
    n: DVec3,
    /// The surface's own normal, on the same side as `wo`: light can't
    /// reflect through it, however a bump tilts `n`.
    ng: DVec3,
    albedo: DVec3,
    metallic: f64,
    alpha: f64,
    transmission: f64,
    /// Relative IOR across the surface along the transmitted direction (n2/n1).
    eta: f64,
    /// Lobe selection probabilities.
    p_trans: f64,
    p_spec: f64,
}

pub struct Sample {
    pub wi: DVec3,
    /// f · cos / pdf
    pub weight: DVec3,
    pub pdf: f64,
    /// Sampled from a lobe that light sampling cannot reach (mirror/glass);
    /// the next emitter hit gets full weight, no MIS.
    pub delta: bool,
}

const DELTA_ALPHA: f64 = 1e-3;

pub fn base_color(m: &Material, p: DVec3) -> DVec3 {
    m.color.at(p)
}

/// Tilt normal `n` by the gradient `g` of a height field (bump mapping):
/// the surface is pushed out along `n` by the height, so its normal leans
/// away from where the height grows. The result is kept facing `wo`.
pub fn bump_normal(n: DVec3, g: DVec3, wo: DVec3) -> DVec3 {
    if !g.is_finite() {
        return n;
    }
    let ns = (n - (g - n * g.dot(n))).normalize();
    // Too steep a bump would face away from the viewer: lean it back.
    let min_cos = 0.05;
    let c = ns.dot(wo);
    if c >= min_cos {
        return ns;
    }
    (ns + wo * (min_cos - c)).normalize()
}

fn schlick(f0: DVec3, cos: f64) -> DVec3 {
    let m = (1.0 - cos).clamp(0.0, 1.0);
    let m5 = m * m * m * m * m;
    f0 + (DVec3::ONE - f0) * m5
}

/// Exact Fresnel reflectance for a dielectric; `eta` = n2/n1.
fn fresnel_dielectric(cos_i: f64, eta: f64) -> f64 {
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    let rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    0.5 * (rs * rs + rp * rp)
}

fn ggx_d(n_h: f64, a2: f64) -> f64 {
    let d = n_h * n_h * (a2 - 1.0) + 1.0;
    a2 / (PI * d * d)
}

fn ggx_g1(n_v: f64, a2: f64) -> f64 {
    2.0 * n_v / (n_v + (a2 + (1.0 - a2) * n_v * n_v).sqrt())
}

/// Sample a GGX visible microfacet normal around `n` for viewer `wo`
/// (Heitz 2018, "Sampling the GGX Distribution of Visible Normals"),
/// with pdf G1(wo)·max(0, wo·h)·D(h) / (n·wo).
fn sample_ggx_vndf(n: DVec3, wo: DVec3, alpha: f64, u: (f64, f64)) -> DVec3 {
    let (t, b) = basis(n);
    let v = DVec3::new(wo.dot(t), wo.dot(b), wo.dot(n).max(1e-6));
    let vh = DVec3::new(alpha * v.x, alpha * v.y, v.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 { DVec3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { DVec3::X };
    let t2 = vh.cross(t1);
    let r = u.0.sqrt();
    let phi = 2.0 * PI * u.1;
    let p1 = r * phi.cos();
    let s = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
    let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let ne = DVec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize();
    (t * ne.x + b * ne.y + n * ne.z).normalize()
}

fn reflect(v: DVec3, n: DVec3) -> DVec3 {
    2.0 * v.dot(n) * n - v
}

impl Bsdf {
    /// `ng` is the solid's outward normal; `wo` the direction to the viewer.
    pub fn new(m: &Material, p: DVec3, ng: DVec3, wo: DVec3) -> Bsdf {
        let front = ng.dot(wo) >= 0.0;
        let ng = if front { ng } else { -ng };
        let n = match &m.bump {
            Some(f) => bump_normal(ng, f.grad(p).1, wo),
            None => ng,
        };
        let albedo = base_color(m, p);
        let r = m.roughness_at(p);
        let alpha = (r * r).max(1e-4);
        let (metallic, transmission) = (m.metallic_at(p), m.transmission_at(p));
        let p_trans = (1.0 - metallic) * transmission;
        let n_v = n.dot(wo).max(1e-6);
        let spec_f = schlick(DVec3::splat(0.04).lerp(albedo, metallic), n_v);
        let w_spec = luminance(spec_f).max(0.15);
        let w_diff = (1.0 - metallic) * (1.0 - transmission) * luminance(albedo);
        let p_spec = if w_spec + w_diff > 0.0 { w_spec / (w_spec + w_diff) } else { 1.0 };
        Bsdf {
            n,
            ng,
            albedo,
            metallic,
            alpha,
            transmission,
            eta: if front { m.ior } else { 1.0 / m.ior },
            p_trans,
            p_spec,
        }
    }

    /// Mirrors and clear glass show other surfaces: the denoiser guides
    /// should describe what is seen through them (roughness < 0.1 ⇔
    /// alpha < 0.01).
    pub fn see_through(&self) -> bool {
        self.alpha < 0.01 && ((1.0 - self.metallic) * self.transmission >= 0.5 || self.metallic >= 0.5)
    }

    pub fn normal(&self) -> DVec3 {
        self.n
    }

    /// Whether any part of this BSDF can be usefully light-sampled.
    pub fn has_smooth_lobes(&self) -> bool {
        self.p_trans < 1.0 && (!self.spec_is_delta() || (1.0 - self.metallic) * (1.0 - self.transmission) > 0.0)
    }

    fn spec_is_delta(&self) -> bool {
        self.alpha < DELTA_ALPHA
    }

    /// Evaluate the non-delta lobes: returns (f · cos, pdf).
    pub fn eval(&self, wo: DVec3, wi: DVec3) -> (DVec3, f64) {
        let n_v = self.n.dot(wo);
        let n_l = self.n.dot(wi);
        if n_l <= 0.0 || n_v <= 0.0 || self.ng.dot(wi) <= 0.0 {
            return (DVec3::ZERO, 0.0);
        }
        let p_opaque = 1.0 - self.p_trans;
        let w_opaque = 1.0 - (1.0 - self.metallic) * self.transmission;
        let w_diff = (1.0 - self.metallic) * (1.0 - self.transmission);

        let mut f = DVec3::ZERO;
        let mut pdf = 0.0;

        // diffuse, reduced by the energy the specular coat reflects
        let fd = schlick(DVec3::splat(0.04), n_v).x;
        f += self.albedo * (w_diff * (1.0 - fd) / PI * n_l);
        pdf += p_opaque * (1.0 - self.p_spec) * n_l / PI;

        if !self.spec_is_delta() {
            let h = (wo + wi).normalize();
            let n_h = self.n.dot(h).max(0.0);
            let v_h = wo.dot(h).max(1e-9);
            let a2 = self.alpha * self.alpha;
            let d = ggx_d(n_h, a2);
            let g1_v = ggx_g1(n_v, a2);
            let g = g1_v * ggx_g1(n_l, a2);
            let fr = schlick(DVec3::splat(0.04).lerp(self.albedo, self.metallic), v_h);
            f += fr * (w_opaque * d * g / (4.0 * n_v));
            pdf += p_opaque * self.p_spec * g1_v * d / (4.0 * n_v);
        }
        (f, pdf)
    }

    pub fn sample(&self, wo: DVec3, rng: &mut Rng) -> Option<Sample> {
        let u = rng.f();
        if u < self.p_trans {
            return self.sample_dielectric(wo, rng);
        }
        let p_opaque = 1.0 - self.p_trans;
        let w_opaque = 1.0 - (1.0 - self.metallic) * self.transmission;
        let u = (u - self.p_trans) / p_opaque;
        let wi = if u < self.p_spec {
            if self.spec_is_delta() {
                let wi = reflect(wo, self.n);
                let n_l = self.n.dot(wi);
                if n_l <= 0.0 || self.ng.dot(wi) <= 0.0 {
                    return None;
                }
                let fr = schlick(DVec3::splat(0.04).lerp(self.albedo, self.metallic), wo.dot(self.n).max(0.0));
                return Some(Sample { wi, weight: fr * (w_opaque / (p_opaque * self.p_spec)), pdf: 0.0, delta: true });
            }
            let h = sample_ggx_vndf(self.n, wo, self.alpha, rng.f2());
            reflect(wo, h)
        } else {
            to_world(cosine_hemisphere(rng.f2()), self.n)
        };
        let (f, pdf) = self.eval(wo, wi);
        if pdf <= 0.0 {
            return None;
        }
        Some(Sample { wi, weight: f / pdf, pdf, delta: false })
    }

    /// Glass: Fresnel-weighted choice of reflection or refraction about a
    /// (possibly rough) microfacet normal. Treated as a delta lobe.
    fn sample_dielectric(&self, wo: DVec3, rng: &mut Rng) -> Option<Sample> {
        let h = if self.alpha < DELTA_ALPHA { self.n } else { sample_ggx_vndf(self.n, wo, self.alpha, rng.f2()) };
        let cos_i = wo.dot(h);
        if cos_i <= 0.0 {
            return None;
        }
        let fr = fresnel_dielectric(cos_i, self.eta);
        let a2 = self.alpha * self.alpha;
        let reflected = rng.f() < fr;
        let (wi, tint) = if reflected {
            (reflect(wo, h), DVec3::ONE)
        } else {
            let sin2_t = (1.0 - cos_i * cos_i) / (self.eta * self.eta);
            let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
            (-wo / self.eta + (cos_i / self.eta - cos_t) * h, self.albedo)
        };
        // reflections stay outside the surface, refractions go in
        if (self.ng.dot(wi) > 0.0) != reflected || (self.n.dot(wi) > 0.0) != reflected {
            return None;
        }
        let mut weight = tint;
        if self.alpha >= DELTA_ALPHA {
            // VNDF sampling cancels G1(wo)·D(h)·|wo·h|/(n·wo), leaving G1(wi)
            let n_l = self.n.dot(wi).abs();
            weight *= ggx_g1(n_l.max(1e-6), a2);
        }
        Some(Sample { wi: wi.normalize(), weight, pdf: 0.0, delta: true })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bump_normals_lean_downhill_and_face_the_viewer() {
        let n = DVec3::Y;
        let wo = DVec3::new(0.0, 1.0, 1.0).normalize();
        assert_eq!(bump_normal(n, DVec3::ZERO, wo), n);
        // height grows toward +x: the surface faces -x a little
        let b = bump_normal(n, DVec3::new(0.5, 0.0, 0.0), wo);
        assert!(b.x < 0.0 && b.y > 0.0 && (b.length() - 1.0).abs() < 1e-12);
        // the gradient's part along the normal doesn't count
        assert!((bump_normal(n, DVec3::new(0.5, 7.0, 0.0), wo) - b).length() < 1e-12);
        // a cliff facing away from the viewer is leaned back toward it
        let steep = bump_normal(n, DVec3::new(0.0, 0.0, 100.0), wo);
        assert!(steep.dot(wo) > 0.04);
        assert_eq!(bump_normal(n, DVec3::NAN, wo), n);
    }

    #[test]
    fn rough_metal_and_glass_conserve_energy() {
        let mut rng = Rng::new(42, 1);
        let n = DVec3::Y;
        for &theta in &[0.1_f64, 0.7, 1.35] {
            let wo = DVec3::new(theta.sin(), theta.cos(), 0.0);
            // Rough white metal: single-scatter directional albedo stays in (0, 1]
            let metal = Material {
                color: crate::scene::ColorSource::Solid { color: DVec3::ONE },
                metallic: 1.0,
                roughness: 0.5,
                ..Material::default()
            };
            let bm = Bsdf::new(&metal, DVec3::ZERO, n, wo);
            let mut sum = 0.0;
            let samples = 20_000;
            for _ in 0..samples {
                if let Some(s) = bm.sample(wo, &mut rng) {
                    assert!(s.weight.x.is_finite() && s.weight.x >= 0.0);
                    sum += s.weight.x;
                }
            }
            let mean = sum / samples as f64;
            assert!(mean > 0.5 && mean <= 1.02, "metal theta={theta} mean={mean}");

            // Rough clear glass: VNDF sampling weight stays unbiased (<= 1, never drops to 0 at grazing)
            let glass = Material {
                color: crate::scene::ColorSource::Solid { color: DVec3::ONE },
                metallic: 0.0,
                roughness: 0.4,
                transmission: 1.0,
                ior: 1.5,
                ..Material::default()
            };
            let bg = Bsdf::new(&glass, DVec3::ZERO, n, wo);
            let mut gsum = 0.0;
            for _ in 0..samples {
                if let Some(s) = bg.sample(wo, &mut rng) {
                    assert!(s.weight.x.is_finite() && s.weight.x >= 0.0 && s.weight.x <= 1.0 + 1e-9);
                    gsum += s.weight.x;
                }
            }
            let gmean = gsum / samples as f64;
            assert!(gmean > 0.65 && gmean <= 1.02, "glass theta={theta} gmean={gmean}");
        }
    }
}
