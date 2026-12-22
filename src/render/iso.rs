//! Isosurfaces: the region where a runtime function is below a threshold,
//! clipped to a box.
//!
//! There is no closed form for the roots of an arbitrary function, so the
//! ray is searched with interval arithmetic: over a stretch of the ray the
//! function's *guaranteed* bounds are computed; if they exclude zero the
//! stretch is skipped (all inside or all outside), otherwise it is split.
//! Small stretches whose ends differ in sign are then solved to full
//! precision. Unlike POV-Ray's `max_gradient` there is no setting to get
//! wrong; the only blind spot is features thinner than ~1/10000 of the box.

use glam::{DMat3, DMat4, DVec3};
use smallvec::SmallVec;

use super::geometry::{Aabb, Ray, Seg, Segs, Surf, NO_LIGHT};
use crate::func::Func;

pub struct Iso {
    func: Func,
    threshold: f64,
    lo: DVec3,
    hi: DVec3,
    to_local: DMat4,
    normal_mat: DMat3,
    mat: u32,
    pub bounds: Aabb,
}

/// Smallest stretch searched, as a fraction of the box diagonal.
const RESOLUTION: f64 = 1e-4;

impl Iso {
    pub fn new(func: &Func, threshold: f64, lo: DVec3, hi: DVec3, transform: &DMat4, mat: u32) -> Iso {
        let to_local = transform.inverse();
        Iso {
            func: func.clone(),
            threshold,
            lo,
            hi,
            to_local,
            normal_mat: DMat3::from_mat4(to_local).transpose(),
            mat,
            bounds: Aabb { min: lo, max: hi }.transformed(transform),
        }
    }

    /// Field minus threshold at a local point: negative inside.
    fn g(&self, p: DVec3) -> f64 {
        self.func.value(p) - self.threshold
    }

    fn surf(&self, t: f64, local_n: DVec3) -> Surf {
        let n = (self.normal_mat * local_n).try_normalize().unwrap_or(DVec3::Y);
        Surf { t, n, mat: self.mat, light: NO_LIGHT }
    }

    /// Where the surface meets the ray at `t` (local point `p`).
    fn surface_at(&self, t: f64, p: DVec3, d: DVec3) -> Surf {
        let g = self.func.grad(p).1;
        // a flat spot in the field has no normal; face the ray instead
        self.surf(t, if g.length_squared() > 0.0 { g } else { -d })
    }

    /// Segments of the ray inside the isosurface; only [tmin, tmax] is
    /// accurate.
    pub fn segs(&self, ray: &Ray, tmin: f64, tmax: f64, out: &mut Segs) {
        let mut open: Option<Surf> = None;
        self.search(ray, tmin, tmax, |inside, s| {
            match (inside, open) {
                (true, None) => open = Some(s),
                (false, Some(e)) => {
                    out.push(Seg { enter: e, exit: s });
                    open = None;
                }
                _ => {}
            }
            true
        });
    }

    /// The first surface crossing in (tmin, tmax): stops searching there.
    pub fn first_hit(&self, ray: &Ray, tmin: f64, tmax: f64) -> Option<Surf> {
        let mut state = None;
        let mut hit = None;
        self.search(ray, tmin, tmax, |inside, s| {
            let changed = state.is_some_and(|was| was != inside) || (state.is_none() && inside);
            state = Some(inside);
            if changed && s.t > tmin && s.t < tmax {
                hit = Some(s);
                return false;
            }
            true
        });
        hit
    }

    /// Walk the ray through the box from left to right, reporting whether
    /// it is inside at each point where that is decided, with the surface
    /// there (real at crossings and box faces). Reports `false` once at the
    /// far end. `event` returns false to stop.
    fn search(&self, ray: &Ray, tmin: f64, tmax: f64, mut event: impl FnMut(bool, Surf) -> bool) {
        let o = self.to_local.transform_point3(ray.o);
        let d = self.to_local.transform_vector3(ray.d);
        // clip to the box (NaN-safe, handles axis-aligned rays on box faces)
        let bb = Aabb { min: self.lo, max: self.hi };
        let Some((enter, exit)) = bb.slab(o, d.recip(), -f64::INFINITY, f64::INFINITY) else {
            return;
        };
        let (a, b) = (enter.max(tmin), exit.min(tmax));
        if a.partial_cmp(&b) != Some(std::cmp::Ordering::Less) {
            return;
        }
        // the box face the ray crosses, for normals where the box clips
        let face = |t: f64| -> DVec3 {
            let p = o + d * t;
            let size = self.hi - self.lo;
            let mut n = DVec3::ZERO;
            let mut best = f64::INFINITY;
            for axis in 0..3 {
                for (plane, sign) in [(self.lo[axis], -1.0), (self.hi[axis], 1.0)] {
                    let dist = (p[axis] - plane).abs() / size[axis];
                    if dist < best {
                        best = dist;
                        n = DVec3::ZERO;
                        n[axis] = sign;
                    }
                }
            }
            n
        };
        let start = self.surf(a, if enter >= tmin { face(a) } else { -d });
        let end = self.surf(b, if exit <= tmax { face(b) } else { d });

        let eps = (RESOLUTION * (self.hi - self.lo).length() / d.length()).max(f64::MIN_POSITIVE);
        let mut first = true;
        let mut at = |u: f64| {
            let s = if first { start } else { self.surf(u, -d) };
            first = false;
            s
        };
        // depth-first, left to right
        let mut stack: SmallVec<[(f64, f64); 64]> = SmallVec::new();
        stack.push((a, b));
        while let Some((u, v)) = stack.pop() {
            let (pu, pv) = (o + d * u, o + d * v);
            let bound = self.func.bounds(pu.min(pv), pu.max(pv));
            let (lo, hi) = (bound.lo - self.threshold, bound.hi - self.threshold);
            if hi < 0.0 || lo > 0.0 {
                if !event(hi < 0.0, at(u)) {
                    return;
                }
                continue;
            }
            if v - u > eps {
                let m = 0.5 * (u + v);
                if m > u && m < v {
                    stack.push((m, v));
                    stack.push((u, m));
                    continue;
                }
            }
            // a small stretch that may hold the surface
            let (gu, gv) = (self.g(pu), self.g(pv));
            let inside = gu < 0.0;
            if !event(inside, at(u)) {
                return;
            }
            if inside != (gv < 0.0) {
                let t = self.root(o, d, u, v, gu, gv);
                if !event(!inside, self.surface_at(t, o + d * t, d)) {
                    return;
                }
            }
        }
        event(false, end);
    }

    /// The crossing between u and v (where g changes sign), by the
    /// Illinois variant of false position.
    fn root(&self, o: DVec3, d: DVec3, mut u: f64, mut v: f64, mut gu: f64, mut gv: f64) -> f64 {
        let tol = 1e-12 * (1.0 + u.abs().max(v.abs()));
        let mut side = 0;
        for _ in 0..80 {
            let t = if gu != gv { (u * gv - v * gu) / (gv - gu) } else { 0.5 * (u + v) };
            let t = if t > u && t < v { t } else { 0.5 * (u + v) };
            let gt = self.g(o + d * t);
            if gt == 0.0 || v - u < tol {
                return t;
            }
            if (gt < 0.0) == (gu < 0.0) {
                u = t;
                gu = gt;
                if side == -1 {
                    gv *= 0.5;
                }
                side = -1;
            } else {
                v = t;
                gv = gt;
                if side == 1 {
                    gu *= 0.5;
                }
                side = 1;
            }
        }
        0.5 * (u + v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::func::Op::*;

    /// |p| − 1: a unit sphere.
    fn sphere_func() -> Func {
        Func { ops: vec![X, Y, Z, Mul(0, 0), Mul(1, 1), Mul(2, 2), Add(3, 4), Add(6, 5), Sqrt(7), Const(1.0), Sub(8, 9)], outputs: vec![10], textures: vec![] }
    }

    fn cast(iso: &Iso, o: DVec3, d: DVec3) -> Segs {
        let mut s = Segs::new();
        iso.segs(&Ray { o, d }, 0.0, f64::INFINITY, &mut s);
        s
    }

    #[test]
    fn sphere_matches_exactly() {
        let iso = Iso::new(&sphere_func(), 0.0, DVec3::splat(-2.0), DVec3::splat(2.0), &DMat4::IDENTITY, 0);
        let s = cast(&iso, DVec3::new(-5.0, 0.0, 0.0), DVec3::X);
        assert_eq!(s.len(), 1);
        assert!((s[0].enter.t - 4.0).abs() < 1e-9 && (s[0].exit.t - 6.0).abs() < 1e-9);
        assert!((s[0].enter.n - DVec3::NEG_X).length() < 1e-9);
        // off-centre and transformed
        let m = DMat4::from_translation(DVec3::Y) * DMat4::from_scale(DVec3::splat(0.5));
        let iso = Iso::new(&sphere_func(), 0.0, DVec3::splat(-2.0), DVec3::splat(2.0), &m, 0);
        let s = cast(&iso, DVec3::new(0.0, 5.0, 0.0), DVec3::NEG_Y);
        assert!((s[0].enter.t - 3.5).abs() < 1e-9 && (s[0].exit.t - 4.5).abs() < 1e-9);
    }

    #[test]
    fn box_clips_and_closes_the_surface() {
        // the sphere is bigger than the box: we get the box
        let iso = Iso::new(&sphere_func(), 0.0, DVec3::splat(-0.5), DVec3::splat(0.5), &DMat4::IDENTITY, 0);
        let s = cast(&iso, DVec3::new(-5.0, 0.0, 0.0), DVec3::X);
        assert_eq!(s.len(), 1);
        assert!((s[0].enter.t - 4.5).abs() < 1e-12 && (s[0].exit.t - 5.5).abs() < 1e-12);
        assert_eq!(s[0].enter.n, DVec3::NEG_X);
        assert_eq!(s[0].exit.n, DVec3::X);
    }

    #[test]
    fn ray_starting_inside() {
        let iso = Iso::new(&sphere_func(), 0.0, DVec3::splat(-2.0), DVec3::splat(2.0), &DMat4::IDENTITY, 0);
        let mut s = Segs::new();
        iso.segs(&Ray { o: DVec3::ZERO, d: DVec3::X }, 1e-6, f64::INFINITY, &mut s);
        assert_eq!(s.len(), 1);
        assert!((s[0].exit.t - 1.0).abs() < 1e-9);
    }
}
