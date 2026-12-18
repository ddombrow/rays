//! CPU path tracer: unidirectional, next-event estimation with multiple
//! importance sampling, Russian roulette.

pub mod blob;
pub mod bsdf;
pub mod bvh;
pub mod denoise;
pub mod geometry;
pub mod iso;
pub mod lights;
pub mod output;
pub mod sampling;
pub mod sky;
pub mod trimesh;
pub mod world;

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use glam::DVec3;
use rayon::prelude::*;

use bsdf::Bsdf;
use geometry::{Ray, NO_LIGHT};
use sampling::{concentric_disk, luminance, power_heuristic, Rng};
use sky::Env;
use world::World;

use crate::scene::{Camera, Light, Scene};

/// A linear-light HDR image.
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<DVec3>,
    /// Average samples actually taken per pixel (adaptive sampling).
    pub avg_samples: f64,
    /// Denoiser guides: average first-visible-surface albedo and normal.
    pub albedo: Vec<DVec3>,
    pub normal: Vec<DVec3>,
}

/// Per-sample denoiser guides.
#[derive(Default, Clone, Copy)]
struct Aux {
    albedo: DVec3,
    normal: DVec3,
}

/// Mirrors and clear glass show other surfaces; the denoiser guides should
/// describe what is seen through them, not the mirror itself.
fn see_through(m: &crate::scene::Material) -> bool {
    m.roughness < 0.1 && ((1.0 - m.metallic) * m.transmission >= 0.5 || m.metallic >= 0.5)
}

/// Map a linear luminance to a rough display value in [0, 1] (highlight
/// compression + gamma 2), so noise is judged as the eye would see it.
fn perceptual(lum: f64) -> f64 {
    let l = lum.max(0.0);
    (l / (1.0 + l)).sqrt()
}

struct CameraRig {
    pos: DVec3,
    u: DVec3,
    v: DVec3,
    w: DVec3,
    half_h: f64,
    half_w: f64,
    aperture: f64,
    focus: f64,
}

impl CameraRig {
    fn new(c: &Camera, width: u32, height: u32) -> CameraRig {
        let w = (c.position - c.look_at).normalize();
        let u = c.up.cross(w).normalize();
        let v = w.cross(u);
        let half_h = (c.fov.to_radians() * 0.5).tan();
        CameraRig {
            pos: c.position,
            u,
            v,
            w,
            half_h,
            half_w: half_h * width as f64 / height as f64,
            aperture: c.aperture,
            focus: c.focus_distance,
        }
    }

    /// `sx`, `sy` in [-1, 1], +y up.
    fn ray(&self, sx: f64, sy: f64, rng: &mut Rng) -> Ray {
        let d = (self.u * (sx * self.half_w) + self.v * (sy * self.half_h) - self.w).normalize();
        if self.aperture <= 0.0 {
            return Ray { o: self.pos, d };
        }
        let focus_point = self.pos + d * (self.focus / d.dot(-self.w));
        let (lx, ly) = concentric_disk(rng.f2());
        let o = self.pos + self.u * (lx * self.aperture) + self.v * (ly * self.aperture);
        Ray { o, d: (focus_point - o).normalize() }
    }
}

pub struct Renderer<'a> {
    scene: &'a Scene,
    world: World,
    env: Env,
}

/// Offset a ray origin off the surface, to the side `dir` points to.
fn offset(p: DVec3, n: DVec3, dir: DVec3) -> DVec3 {
    let eps = 1e-7 * (1.0 + p.abs().max_element()) + 1e-6;
    p + n * if dir.dot(n) > 0.0 { eps } else { -eps }
}

impl<'a> Renderer<'a> {
    pub fn new(scene: &'a Scene, base_dir: &Path) -> Result<Renderer<'a>, String> {
        Ok(Renderer { scene, world: World::new(scene), env: Env::new(&scene.sky, base_dir)? })
    }

    pub fn render(&self, progress: impl Fn(usize, usize) + Sync) -> Image {
        let total = self.scene.settings.height as usize;
        let done = AtomicUsize::new(0);
        let on_row = |_: u32, _: &[DVec3]| progress(done.fetch_add(1, Ordering::Relaxed) + 1, total);
        self.render_live(on_row, &AtomicBool::new(false)).expect("not cancelled")
    }

    /// Render, handing each finished row (y, linear pixels) to `on_row` as
    /// it completes, in no particular order. Returns None if `cancel` was
    /// set before the end.
    pub fn render_live(&self, on_row: impl Fn(u32, &[DVec3]) + Sync, cancel: &AtomicBool) -> Option<Image> {
        let s = &self.scene.settings;
        let (w, h) = (s.width, s.height);
        let cam = CameraRig::new(&self.scene.camera, w, h);
        let taken = AtomicUsize::new(0);
        let exposure = 2f64.powf(s.exposure);
        // Adaptive sampling: after `min_spp`, stop a pixel once the standard
        // error of its display value drops below the threshold.
        let min_spp = (s.samples / 16).clamp(16, 64).min(s.samples);
        const BATCH: u32 = 8;
        let rows: Vec<Vec<(DVec3, Aux)>> = (0..h)
            .into_par_iter()
            .map(|y| {
                if cancel.load(Ordering::Relaxed) {
                    return Vec::new();
                }
                let mut row = Vec::with_capacity(w as usize);
                for x in 0..w {
                    let mut rng = Rng::new(
                        (y as u64) << 32 | x as u64,
                        s.seed as u64 * 0x9E37_79B9 + 1,
                    );
                    let mut sum = DVec3::ZERO;
                    let mut aux_sum = Aux::default();
                    let (mut pv, mut pv2) = (0.0, 0.0);
                    let mut n = 0;
                    while n < s.samples {
                        let k = if n < min_spp { min_spp } else { BATCH.min(s.samples - n) };
                        for _ in 0..k {
                            let (jx, jy) = rng.f2();
                            let sx = 2.0 * (x as f64 + jx) / w as f64 - 1.0;
                            let sy = 1.0 - 2.0 * (y as f64 + jy) / h as f64;
                            let ray = cam.ray(sx, sy, &mut rng);
                            let (l, aux) = self.radiance(ray, &mut rng);
                            aux_sum.albedo += aux.albedo;
                            aux_sum.normal += aux.normal;
                            if l.is_finite() {
                                sum += l;
                                let v = perceptual(luminance(l) * exposure);
                                pv += v;
                                pv2 += v * v;
                            }
                        }
                        n += k;
                        if s.noise_threshold > 0.0 {
                            let nf = n as f64;
                            let mean = pv / nf;
                            let var = (pv2 / nf - mean * mean).max(0.0) / (nf - 1.0).max(1.0);
                            if var.sqrt() < s.noise_threshold {
                                break;
                            }
                        }
                    }
                    taken.fetch_add(n as usize, Ordering::Relaxed);
                    let nf = n as f64;
                    row.push((sum / nf, Aux { albedo: aux_sum.albedo / nf, normal: aux_sum.normal / nf }));
                }
                let colors: Vec<DVec3> = row.iter().map(|p| p.0).collect();
                on_row(y, &colors);
                row
            })
            .collect();
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let avg_samples = taken.into_inner() as f64 / (w as f64 * h as f64);
        let flat: Vec<(DVec3, Aux)> = rows.into_iter().flatten().collect();
        Some(Image {
            width: w,
            height: h,
            pixels: flat.iter().map(|p| p.0).collect(),
            avg_samples,
            albedo: flat.iter().map(|p| p.1.albedo).collect(),
            normal: flat.iter().map(|p| p.1.normal).collect(),
        })
    }

    fn radiance(&self, mut ray: Ray, rng: &mut Rng) -> (DVec3, Aux) {
        // Guides are recorded at the first surface that isn't a mirror or
        // clear glass, tinted by any such surfaces passed through.
        let mut aux: Option<Aux> = None;
        let mut aux_tint = DVec3::ONE;
        let s = &self.scene.settings;
        let lights = &self.scene.lights;
        let mut l = DVec3::ZERO;
        let mut beta = DVec3::ONE;
        // state of the previous bounce, for MIS on emitter hits
        let mut prev_pdf = 0.0;
        let mut prev_delta = true;
        let mut prev_p = ray.o;

        let clamp = |c: DVec3, depth: u32| -> DVec3 {
            if depth == 0 || s.clamp <= 0.0 {
                return c;
            }
            let m = c.max_element();
            if m > s.clamp {
                c * (s.clamp / m)
            } else {
                c
            }
        };

        for depth in 0..=s.bounces {
            let Some(hit) = self.world.intersect(&ray, 0.0, f64::INFINITY) else {
                let mut e = self.env.eval(ray.d);
                for light in lights {
                    if let Some((radiance, pdf)) = lights::sun_hit(light, ray.d) {
                        let w = if prev_delta { 1.0 } else { power_heuristic(prev_pdf, pdf) };
                        e += radiance * w;
                    }
                }
                l += clamp(beta * e, depth);
                aux.get_or_insert(Aux { albedo: (aux_tint * e).clamp(DVec3::ZERO, DVec3::ONE), normal: DVec3::ZERO });
                break;
            };

            let mat = &self.scene.materials[hit.mat as usize];

            // Emission. Light bodies are MIS-weighted against light sampling.
            if hit.light != NO_LIGHT {
                aux.get_or_insert(Aux { albedo: aux_tint.min(DVec3::ONE), normal: -ray.d });
                if hit.n.dot(ray.d) < 0.0 {
                    let w = if prev_delta {
                        1.0
                    } else {
                        power_heuristic(prev_pdf, lights::sphere_pdf(&lights[hit.light as usize], prev_p))
                    };
                    l += clamp(beta * mat.emission * w, depth);
                }
                break;
            }
            if mat.emission != DVec3::ZERO {
                l += clamp(beta * mat.emission, depth);
            }
            if depth == s.bounces {
                break;
            }

            let wo = -ray.d;
            let bsdf = Bsdf::new(mat, hit.p, hit.n, wo);
            if aux.is_none() {
                let base = bsdf::base_color(mat, hit.p);
                if see_through(mat) && depth < 4 {
                    aux_tint *= base;
                } else {
                    let albedo = if mat.emission != DVec3::ZERO { mat.emission.min(DVec3::ONE) } else { base };
                    aux = Some(Aux { albedo: aux_tint * albedo, normal: bsdf.normal() });
                }
            }

            // Next-event estimation: one sample per light.
            if bsdf.has_smooth_lobes() {
                for light in lights {
                    let Some(ls) = lights::sample(light, hit.p, rng) else { continue };
                    let (f, bsdf_pdf) = bsdf.eval(wo, ls.wi);
                    if f == DVec3::ZERO {
                        continue;
                    }
                    let o = offset(hit.p, hit.n, ls.wi);
                    let tmax = if ls.dist.is_finite() { ls.dist * (1.0 - 1e-5) } else { f64::INFINITY };
                    if self.world.occluded(&Ray { o, d: ls.wi }, 0.0, tmax) {
                        continue;
                    }
                    let w = if ls.pdf == 0.0 { 1.0 } else { power_heuristic(ls.pdf, bsdf_pdf) };
                    l += clamp(beta * f * ls.li * w, depth);
                }
            }

            let Some(smp) = bsdf.sample(wo, rng) else { break };
            beta *= smp.weight;
            prev_pdf = smp.pdf;
            prev_delta = smp.delta;
            prev_p = hit.p;
            ray = Ray { o: offset(hit.p, hit.n, smp.wi), d: smp.wi };

            if depth >= 3 {
                let q = luminance(beta).clamp(0.05, 0.95);
                if rng.f() > q {
                    break;
                }
                beta /= q;
            }
        }
        (l, aux.unwrap_or(Aux { albedo: aux_tint.min(DVec3::ONE), normal: DVec3::ZERO }))
    }
}

/// Basic sanity hints about a scene, for the CLI to print.
pub fn warnings(scene: &Scene) -> Vec<String> {
    let mut w = Vec::new();
    if scene.objects.is_empty() {
        w.push("scene has no objects".into());
    }
    let dark_sky = matches!(scene.sky, crate::scene::Sky::Color { color } if color == DVec3::ZERO);
    let emissive = scene.materials.iter().any(|m| m.emission != DVec3::ZERO);
    if scene.lights.is_empty() && dark_sky && !emissive {
        w.push("scene has no lights, a black sky and nothing emissive: the image will be black".into());
    }
    for l in &scene.lights {
        if let Light::Point { position, .. } | Light::Sphere { center: position, .. } = l {
            if (*position - scene.camera.position).length() < 1e-3 {
                w.push("a light sits exactly at the camera position".into());
            }
        }
    }
    w
}
