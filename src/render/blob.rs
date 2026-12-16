//! Metaballs ("blobs"): soft shapes whose fields add up and merge.
//!
//! Each part contributes `w (1 - q/R²)²` where `q` is the squared distance
//! to the part's center (or axis) and `R` its reach; the surface is where
//! the sum equals 1. `w` is chosen so that a part on its own has exactly its
//! stated radius. Along a ray `q` is piecewise quadratic, so the field is
//! piecewise quartic and its roots are found exactly, like the torus.

use glam::{DMat3, DMat4, DVec3};
use smallvec::SmallVec;

use super::geometry::{poly, poly_roots, Aabb, Ray, Seg, Segs, Surf, NO_LIGHT};
use crate::scene::BlobPart;

struct Part {
    to_local: DMat4,
    /// Takes local gradients to world space.
    normal_mat: DMat3,
    /// Length of the core segment along +Y; 0 for a sphere.
    length: f64,
    /// Signed field strength.
    weight: f64,
}

pub struct Field {
    parts: Vec<Part>,
    /// Squared reach, in units of the part's radius.
    r2: f64,
    pub bounds: Aabb,
}

/// A stretch of the ray where one part is active: 1 - q/R² = e0 + e1 t + e2 t².
struct Span {
    t0: f64,
    t1: f64,
    e: [f64; 3],
    weight: f64,
}

impl Field {
    pub fn new(reach: f64, parts: &[BlobPart]) -> Field {
        let r2 = reach * reach;
        let strength = (1.0 - 1.0 / r2).powi(-2);
        let mut bounds = Aabb::EMPTY;
        let parts = parts
            .iter()
            .map(|p| {
                if !p.negative {
                    let r = DVec3::splat(reach);
                    let local = Aabb { min: -r, max: r + DVec3::Y * p.length };
                    bounds = bounds.union(local.transformed(&p.transform));
                }
                let to_local = p.transform.inverse();
                Part {
                    to_local,
                    normal_mat: DMat3::from_mat4(to_local).transpose(),
                    length: p.length,
                    weight: if p.negative { -strength } else { strength },
                }
            })
            .collect();
        Field { parts, r2, bounds }
    }

    /// Field value minus the threshold (positive inside), and its gradient.
    pub fn eval(&self, p: DVec3) -> (f64, DVec3) {
        let (mut f, mut g) = (-1.0, DVec3::ZERO);
        for part in &self.parts {
            let mut l = part.to_local.transform_point3(p);
            l.y -= l.y.clamp(0.0, part.length);
            let e = 1.0 - l.length_squared() / self.r2;
            if e > 0.0 {
                f += part.weight * e * e;
                g += part.normal_mat * l * (-4.0 * part.weight * e / self.r2);
            }
        }
        (f, g)
    }

    fn surf(&self, ray: &Ray, t: f64, mat: u32) -> Surf {
        let n = (-self.eval(ray.at(t)).1).try_normalize().unwrap_or(DVec3::Y);
        Surf { t, n, mat, light: NO_LIGHT }
    }

    fn spans(&self, ray: &Ray) -> SmallVec<[Span; 16]> {
        let mut out = SmallVec::new();
        for part in &self.parts {
            let o = part.to_local.transform_point3(ray.o);
            let d = part.to_local.transform_vector3(ray.d);
            // Add the stretch of [lo, hi] where |o + d t|² < R².
            let mut add = |o: DVec3, d: DVec3, lo: f64, hi: f64| {
                let (a, b, c) = (d.dot(d), o.dot(d), o.dot(o) - self.r2);
                let (mut t0, mut t1) = (lo, hi);
                if a > 0.0 {
                    let disc = b * b - a * c;
                    if disc <= 0.0 {
                        return;
                    }
                    let s = disc.sqrt();
                    t0 = t0.max((-b - s) / a);
                    t1 = t1.min((-b + s) / a);
                } else if c >= 0.0 {
                    return;
                }
                if t0 < t1 {
                    let e = [-c / self.r2, -2.0 * b / self.r2, -a / self.r2];
                    out.push(Span { t0, t1, e, weight: part.weight });
                }
            };
            let inf = f64::INFINITY;
            if part.length == 0.0 {
                add(o, d, -inf, inf);
                continue;
            }
            let top = DVec3::Y * part.length;
            let flat = DVec3::new(1.0, 0.0, 1.0);
            if d.y == 0.0 {
                let core = DVec3::Y * o.y.clamp(0.0, part.length);
                add(o - core, d, -inf, inf);
                continue;
            }
            // below the segment, beside it, above it
            let (ta, tb) = (-o.y / d.y, (part.length - o.y) / d.y);
            if d.y > 0.0 {
                add(o, d, -inf, ta);
                add(o * flat, d * flat, ta, tb);
                add(o - top, d, tb, inf);
            } else {
                add(o - top, d, -inf, tb);
                add(o * flat, d * flat, tb, ta);
                add(o, d, ta, inf);
            }
        }
        out
    }

    /// Segments of the ray inside the blob; only [tmin, tmax] is accurate.
    pub fn segs(&self, ray: &Ray, tmin: f64, tmax: f64, mat: u32, out: &mut Segs) {
        let spans = self.spans(ray);
        let mut events: SmallVec<[f64; 32]> = spans.iter().flat_map(|s| [s.t0, s.t1]).collect();
        events.sort_unstable_by(f64::total_cmp);
        events.dedup();
        let mut open: Option<f64> = None;
        let mut close = |open: &mut Option<f64>, t: f64| {
            if let Some(s) = open.take() {
                out.push(Seg { enter: self.surf(ray, s, mat), exit: self.surf(ray, t, mat) });
            }
        };
        for w in events.windows(2) {
            let (u, v) = (w[0], w[1]);
            if v < tmin {
                continue;
            }
            if u > tmax {
                close(&mut open, u);
                return;
            }
            // Sum the active quartics around the interval's midpoint, which
            // keeps them well-conditioned far from the ray origin.
            let m = 0.5 * (u + v);
            let mut c = [-1.0, 0.0, 0.0, 0.0, 0.0];
            let mut positive = false;
            for s in spans.iter().filter(|s| s.t0 <= u && s.t1 >= v) {
                let [e0, e1, e2] = [s.e[0] + m * (s.e[1] + m * s.e[2]), s.e[1] + 2.0 * m * s.e[2], s.e[2]];
                positive |= s.weight > 0.0;
                c[0] += s.weight * e0 * e0;
                c[1] += s.weight * 2.0 * e0 * e1;
                c[2] += s.weight * (e1 * e1 + 2.0 * e0 * e2);
                c[3] += s.weight * 2.0 * e1 * e2;
                c[4] += s.weight * e2 * e2;
            }
            if !positive {
                close(&mut open, u);
                continue;
            }
            let mut a = u - m;
            for b in poly_roots(&c, u - m, v - m).into_iter().chain([v - m]) {
                if b <= a {
                    continue;
                }
                if poly(&c, 0.5 * (a + b)) > 0.0 {
                    open.get_or_insert(m + a);
                } else {
                    close(&mut open, m + a);
                }
                a = b;
            }
        }
        if let Some(&last) = events.last() {
            close(&mut open, last);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ball(x: f64, r: f64, negative: bool) -> BlobPart {
        let transform = DMat4::from_translation(DVec3::X * x) * DMat4::from_scale(DVec3::splat(r));
        BlobPart { length: 0.0, transform, negative }
    }

    fn cast(f: &Field, o: DVec3, d: DVec3) -> Segs {
        let mut s = Segs::new();
        f.segs(&Ray { o, d }, 0.0, f64::INFINITY, 0, &mut s);
        s
    }

    #[test]
    fn lone_ball_has_its_stated_radius() {
        for reach in [1.2, 2.0, 4.0] {
            let s = cast(&Field::new(reach, &[ball(0.0, 0.5, false)]), DVec3::X * -5.0, DVec3::X);
            assert_eq!(s.len(), 1);
            assert!((s[0].enter.t - 4.5).abs() < 1e-9 && (s[0].exit.t - 5.5).abs() < 1e-9);
            assert!((s[0].enter.n - DVec3::NEG_X).length() < 1e-9);
        }
    }

    #[test]
    fn balls_merge_when_near_and_separate_when_far() {
        let count = |x: f64| cast(&Field::new(2.0, &[ball(-x, 0.5, false), ball(x, 0.5, false)]), DVec3::X * -9.0, DVec3::X).len();
        assert_eq!(count(0.6), 1); // a gap of 0.2 is bridged
        assert_eq!(count(1.2), 2);
    }

    #[test]
    fn negative_ball_dents() {
        let s = cast(&Field::new(2.0, &[ball(0.0, 1.0, false), ball(-1.0, 0.5, true)]), DVec3::X * -5.0, DVec3::X);
        assert!(s[0].enter.t > 4.01, "{}", s[0].enter.t);
    }

    #[test]
    fn rod_is_a_capsule() {
        let rod = BlobPart { length: 4.0, transform: DMat4::from_scale(DVec3::splat(0.5)), negative: false };
        let f = Field::new(2.0, &[rod]);
        // lengthwise, down the axis: rounded ends add a radius to each side
        let s = cast(&f, DVec3::Y * 9.0, DVec3::NEG_Y);
        assert_eq!(s.len(), 1);
        assert!((s[0].enter.t - 6.5).abs() < 1e-9 && (s[0].exit.t - 9.5).abs() < 1e-9);
        // across the middle
        let s = cast(&f, DVec3::new(-5.0, 1.0, 0.0), DVec3::X);
        assert!((s[0].enter.t - 4.5).abs() < 1e-9 && (s[0].exit.t - 5.5).abs() < 1e-9);
    }

    /// Cross-check the ray solver against densely sampling the field.
    #[test]
    fn segments_agree_with_the_field() {
        let mut parts = vec![ball(-0.7, 0.5, false), ball(0.6, 0.4, false), ball(0.0, 0.3, true)];
        parts.push(BlobPart {
            length: 5.0,
            transform: DMat4::from_rotation_z(0.8) * DMat4::from_scale(DVec3::new(0.2, 0.25, 0.3)),
            negative: false,
        });
        let f = Field::new(2.0, &parts);
        let mut hits = 0;
        for i in 0..400 {
            let a = i as f64 * 2.399963;
            let o = DVec3::new(a.cos() * 4.0, (i as f64 / 200.0 - 1.0) * 3.0, a.sin() * 4.0);
            let target = DVec3::new((i % 7) as f64 * 0.3 - 0.9, (i % 5) as f64 * 0.3 - 0.4, (i % 3) as f64 * 0.2 - 0.2);
            let ray = Ray { o, d: (target - o).normalize() };
            let segs = cast(&f, o, ray.d);
            hits += usize::from(!segs.is_empty());
            for k in 0..1000 {
                let t = k as f64 * 0.01;
                let v = f.eval(ray.at(t)).0;
                if v.abs() > 1e-6 {
                    let inside = segs.iter().any(|s| s.enter.t < t && t < s.exit.t);
                    assert_eq!(inside, v > 0.0, "ray {i}, t {t}, field {v}");
                }
            }
            for s in &segs {
                assert!(f.eval(ray.at(s.enter.t)).0.abs() < 1e-8);
                assert!(s.enter.n.dot(ray.d) < 1e-6 && s.exit.n.dot(ray.d) > -1e-6);
            }
        }
        assert!(hits > 100, "only {hits} rays hit");
    }
}
