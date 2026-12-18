//! Ray intersection with primitives and CSG, POV-Ray style: every solid
//! reports the full list of `Seg`ments of the ray that lie inside it, so
//! CSG is just set operations on those lists. Surfaces are exact (no
//! tessellation).

use std::sync::Arc;

use glam::{DMat3, DMat4, DVec3};
use smallvec::SmallVec;

use super::blob::Field;
use super::iso::Iso;
use super::trimesh::TriMesh;
use crate::scene::{CsgOp, Node, Shape};

#[derive(Debug, Clone, Copy)]
pub struct Ray {
    pub o: DVec3,
    pub d: DVec3,
}

impl Ray {
    pub fn at(&self, t: f64) -> DVec3 {
        self.o + self.d * t
    }
}

pub const NO_LIGHT: u32 = u32::MAX;

/// A point where the ray crosses a surface. `n` is the solid's outward
/// normal (world space, normalized), not flipped toward the ray.
#[derive(Debug, Clone, Copy)]
pub struct Surf {
    pub t: f64,
    pub n: DVec3,
    pub mat: u32,
    pub light: u32,
}

/// A stretch of the ray inside a solid.
#[derive(Debug, Clone, Copy)]
pub struct Seg {
    pub enter: Surf,
    pub exit: Surf,
}

#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb { min: DVec3::splat(f64::INFINITY), max: DVec3::splat(f64::NEG_INFINITY) };

    pub fn union(self, o: Aabb) -> Aabb {
        Aabb { min: self.min.min(o.min), max: self.max.max(o.max) }
    }
    pub fn intersect(self, o: Aabb) -> Aabb {
        Aabb { min: self.min.max(o.min), max: self.max.min(o.max) }
    }
    pub fn centroid(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }
    pub fn transformed(&self, m: &DMat4) -> Aabb {
        let mut out = Aabb::EMPTY;
        for i in 0..8 {
            let c = DVec3::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            let p = m.transform_point3(c);
            out.min = out.min.min(p);
            out.max = out.max.max(p);
        }
        out
    }
    /// Slab test; returns entry distance if the ray hits within [tmin, tmax].
    pub fn hit(&self, o: DVec3, inv_d: DVec3, tmin: f64, tmax: f64) -> Option<f64> {
        let t0 = (self.min - o) * inv_d;
        let t1 = (self.max - o) * inv_d;
        let near = t0.min(t1).max_element().max(tmin);
        let far = t0.max(t1).min_element().min(tmax);
        (near <= far).then_some(near)
    }
}

pub struct Prim {
    shape: Shape,
    to_local: DMat4,
    normal_mat: DMat3,
    mat: u32,
    light: u32,
}

pub enum Solid {
    Prim(Prim),
    Csg(Box<Csg>),
    Blob { field: Box<Field>, mat: u32 },
    Iso(Box<Iso>),
    Mesh(Box<MeshInst>),
}

/// One placement of a shared mesh.
pub struct MeshInst {
    mesh: Arc<TriMesh>,
    to_local: DMat4,
    normal_mat: DMat3,
    bounds: Aabb,
    mat: u32,
}

impl MeshInst {
    #[inline]
    fn first_hit(&self, ray: &Ray, tmin: f64, tmax: f64) -> Option<Surf> {
        let o = self.to_local.transform_point3(ray.o);
        let d = self.to_local.transform_vector3(ray.d);
        let (t, n) = self.mesh.first_hit(o, d, tmin, tmax)?;
        Some(self.surf(t, n))
    }

    #[inline]
    fn surf(&self, t: f64, n: DVec3) -> Surf {
        Surf { t, n: (self.normal_mat * n).normalize_or(DVec3::Y), mat: self.mat, light: NO_LIGHT }
    }

    /// Pairs up the crossings: right for closed meshes, which are the only
    /// ones CSG makes sense for.
    fn segs(&self, ray: &Ray, out: &mut Segs) {
        let o = self.to_local.transform_point3(ray.o);
        let d = self.to_local.transform_vector3(ray.d);
        let hits = self.mesh.line_hits(o, d);
        for [(t0, n0), (t1, n1)] in hits.as_chunks::<2>().0 {
            if t1 > t0 {
                out.push(Seg { enter: self.surf(*t0, *n0), exit: self.surf(*t1, *n1) });
            }
        }
    }
}

pub struct Csg {
    op: CsgOp,
    kids: Vec<Solid>,
    /// Per-child world bounds (None = unbounded), for culling.
    kid_bounds: Vec<Option<Aabb>>,
}

/// Segment list; stays on the stack in the common case.
pub type Segs = SmallVec<[Seg; 8]>;

const INF: f64 = f64::INFINITY;

/// Local-space segment: (t_enter, n_enter, t_exit, n_exit).
type LSeg = (f64, DVec3, f64, DVec3);

fn ls(t0: f64, n0: DVec3, t1: f64, n1: DVec3) -> LSeg {
    (t0, n0, t1, n1)
}

impl Solid {
    /// `meshes` are the scene's meshes, built (once) for rendering.
    pub fn build(node: &Node, meshes: &[Arc<TriMesh>]) -> Solid {
        match node {
            Node::Primitive { shape, transform, material, light } => {
                let to_local = transform.inverse();
                Solid::Prim(Prim {
                    shape: *shape,
                    to_local,
                    normal_mat: DMat3::from_mat4(to_local).transpose(),
                    mat: *material as u32,
                    light: light.map(|l| l as u32).unwrap_or(NO_LIGHT),
                })
            }
            Node::Csg { op, children } => {
                let kids: Vec<Solid> = children.iter().map(|c| Solid::build(c, meshes)).collect();
                let kid_bounds = kids.iter().map(|k| k.bounds()).collect();
                Solid::Csg(Box::new(Csg { op: *op, kids, kid_bounds }))
            }
            Node::Blob { reach, parts, material } => {
                Solid::Blob { field: Box::new(Field::new(*reach, parts)), mat: *material as u32 }
            }
            Node::Isosurface { func, threshold, min, max, transform, material } => {
                Solid::Iso(Box::new(Iso::new(func, *threshold, *min, *max, transform, *material as u32)))
            }
            Node::Mesh { mesh, transform, material } => {
                let mesh = meshes[*mesh].clone();
                let to_local = transform.inverse();
                Solid::Mesh(Box::new(MeshInst {
                    bounds: mesh.bounds.transformed(transform),
                    mesh,
                    to_local,
                    normal_mat: DMat3::from_mat4(to_local).transpose(),
                    mat: *material as u32,
                }))
            }
        }
    }

    /// World-space bounds, or None if unbounded (e.g. a plane).
    pub fn bounds(&self) -> Option<Aabb> {
        match self {
            Solid::Prim(p) => {
                let local = match p.shape {
                    Shape::Sphere | Shape::Cube => Aabb { min: DVec3::splat(-1.0), max: DVec3::ONE },
                    Shape::Cylinder => Aabb { min: DVec3::new(-1.0, 0.0, -1.0), max: DVec3::ONE },
                    Shape::Cone { top } => {
                        let r = top.max(1.0);
                        Aabb { min: DVec3::new(-r, 0.0, -r), max: DVec3::new(r, 1.0, r) }
                    }
                    Shape::Torus { minor } => {
                        let r = 1.0 + minor;
                        Aabb { min: DVec3::new(-r, -minor, -r), max: DVec3::new(r, minor, r) }
                    }
                    Shape::Plane => return None,
                };
                Some(local.transformed(&p.to_local.inverse()))
            }
            Solid::Blob { field, .. } => Some(field.bounds),
            Solid::Iso(iso) => Some(iso.bounds),
            Solid::Mesh(m) => Some(m.bounds),
            Solid::Csg(c) => {
                let bs = &c.kid_bounds;
                match c.op {
                    CsgOp::Union => bs.iter().try_fold(Aabb::EMPTY, |acc, b| b.map(|b| acc.union(b))),
                    CsgOp::Intersection => {
                        let bounded: Vec<Aabb> = bs.iter().flatten().copied().collect();
                        if bounded.is_empty() {
                            None
                        } else {
                            Some(bounded.iter().fold(
                                Aabb { min: DVec3::splat(-INF), max: DVec3::splat(INF) },
                                |a, b| a.intersect(*b),
                            ))
                        }
                    }
                    CsgOp::Difference => bs[0],
                }
            }
        }
    }

    /// Segments of the ray inside this solid, sorted. Only the part of
    /// the ray within [tmin, tmax] is guaranteed to be correct: children
    /// whose bounds miss that range are skipped.
    pub fn segs(&self, ray: &Ray, inv_d: DVec3, tmin: f64, tmax: f64, out: &mut Segs) {
        match self {
            Solid::Prim(p) => {
                let mut local = [ls(0.0, DVec3::ZERO, 0.0, DVec3::ZERO); 2];
                let n = p.local_segs(ray, &mut local);
                for l in &local[..n] {
                    out.push(p.to_world(l));
                }
            }
            Solid::Blob { field, mat } => field.segs(ray, tmin, tmax, *mat, out),
            Solid::Iso(iso) => iso.segs(ray, tmin, tmax, out),
            Solid::Mesh(m) => m.segs(ray, out),
            Solid::Csg(c) => {
                let misses = |i: usize| matches!(c.kid_bounds[i], Some(b) if b.hit(ray.o, inv_d, tmin, tmax).is_none());
                let mut acc = Segs::new();
                if !misses(0) {
                    c.kids[0].segs(ray, inv_d, tmin, tmax, &mut acc);
                }
                let mut other = Segs::new();
                for (i, k) in c.kids.iter().enumerate().skip(1) {
                    if acc.is_empty() && c.op != CsgOp::Union {
                        return; // nothing left to intersect or subtract from
                    }
                    if misses(i) {
                        if c.op == CsgOp::Intersection {
                            return;
                        }
                        continue;
                    }
                    other.clear();
                    k.segs(ray, inv_d, tmin, tmax, &mut other);
                    if other.is_empty() {
                        if c.op == CsgOp::Intersection {
                            return;
                        }
                        continue;
                    }
                    acc = combine(c.op, &acc, &other);
                }
                out.extend(acc);
            }
        }
    }

    /// Nearest surface crossing with tmin < t < tmax.
    pub fn first_hit(&self, ray: &Ray, inv_d: DVec3, tmin: f64, tmax: f64) -> Option<Surf> {
        if let Solid::Prim(p) = self {
            // fast path: no segment list at all
            let mut local = [ls(0.0, DVec3::ZERO, 0.0, DVec3::ZERO); 2];
            let n = p.local_segs(ray, &mut local);
            for &(t0, n0, t1, n1) in &local[..n] {
                if t0 > tmin && t0 < tmax {
                    return Some(p.surf(t0, n0));
                }
                if t1 > tmin && t1 < tmax {
                    return Some(p.surf(t1, n1));
                }
            }
            return None;
        }
        if let Solid::Iso(iso) = self {
            return iso.first_hit(ray, tmin, tmax);
        }
        if let Solid::Mesh(m) = self {
            return m.first_hit(ray, tmin, tmax);
        }
        let mut segs = Segs::new();
        self.segs(ray, inv_d, tmin, tmax, &mut segs);
        for s in &segs {
            if s.enter.t > tmin && s.enter.t < tmax {
                return Some(s.enter);
            }
            if s.exit.t > tmin && s.exit.t < tmax {
                return Some(s.exit);
            }
            if s.enter.t >= tmax {
                break;
            }
        }
        None
    }
}

impl Prim {
    /// Segments in local space (t is shared with world space because the
    /// direction is transformed without normalizing).
    #[inline]
    fn local_segs(&self, ray: &Ray, out: &mut [LSeg; 2]) -> usize {
        let o = self.to_local.transform_point3(ray.o);
        let d = self.to_local.transform_vector3(ray.d);
        match self.shape {
            Shape::Sphere => sphere(o, d, out),
            Shape::Cube => cube(o, d, out),
            Shape::Cylinder => cone(o, d, 1.0, out),
            Shape::Cone { top } => cone(o, d, top, out),
            Shape::Plane => plane(o, d, out),
            Shape::Torus { minor } => torus(o, d, minor, out),
        }
    }

    #[inline]
    fn surf(&self, t: f64, n: DVec3) -> Surf {
        Surf {
            t,
            n: if t.is_finite() { (self.normal_mat * n).normalize() } else { DVec3::Y },
            mat: self.mat,
            light: self.light,
        }
    }

    #[inline]
    fn to_world(&self, &(t0, n0, t1, n1): &LSeg) -> Seg {
        Seg { enter: self.surf(t0, n0), exit: self.surf(t1, n1) }
    }
}

fn sphere(o: DVec3, d: DVec3, out: &mut [LSeg; 2]) -> usize {
    let a = d.dot(d);
    let b = o.dot(d);
    let c = o.dot(o) - 1.0;
    let disc = b * b - a * c;
    if disc < 0.0 {
        return 0;
    }
    let s = disc.sqrt();
    // numerically stable quadratic roots
    let q = -(b + s.copysign(b));
    let (mut t0, mut t1) = (q / a, c / q);
    if q == 0.0 {
        (t0, t1) = (-s / a, s / a);
    }
    if t0 > t1 {
        std::mem::swap(&mut t0, &mut t1);
    }
    out[0] = ls(t0, o + d * t0, t1, o + d * t1);
    1
}

fn cube(o: DVec3, d: DVec3, out: &mut [LSeg; 2]) -> usize {
    let (mut near, mut far) = (-INF, INF);
    let (mut n_near, mut n_far) = (DVec3::ZERO, DVec3::ZERO);
    for i in 0..3 {
        if d[i] == 0.0 {
            if o[i].abs() > 1.0 {
                return 0;
            }
            continue;
        }
        let ta = (-1.0 - o[i]) / d[i];
        let tb = (1.0 - o[i]) / d[i];
        let (lo, hi) = if ta < tb { (ta, tb) } else { (tb, ta) };
        let mut axis = DVec3::ZERO;
        axis[i] = 1.0;
        if lo > near {
            near = lo;
            n_near = -axis * d[i].signum();
        }
        if hi < far {
            far = hi;
            n_far = axis * d[i].signum();
        }
    }
    if near > far {
        return 0;
    }
    out[0] = ls(near, n_near, far, n_far);
    1
}

fn plane(o: DVec3, d: DVec3, out: &mut [LSeg; 2]) -> usize {
    if d.y == 0.0 {
        if o.y <= 0.0 {
            out[0] = ls(-INF, DVec3::Y, INF, DVec3::Y);
            return 1;
        }
        return 0;
    }
    let t = -o.y / d.y;
    out[0] = if d.y > 0.0 { ls(-INF, DVec3::Y, t, DVec3::Y) } else { ls(t, DVec3::Y, INF, DVec3::Y) };
    1
}

/// Truncated cone y ∈ [0, 1], radius 1 at the bottom and `top` at the top.
/// A cylinder is `top = 1`.
fn cone(o: DVec3, d: DVec3, top: f64, out: &mut [LSeg; 2]) -> usize {
    // slab 0 ≤ y ≤ 1
    let (s0, s1, sn0, sn1);
    if d.y == 0.0 {
        if o.y < 0.0 || o.y > 1.0 {
            return 0;
        }
        (s0, s1, sn0, sn1) = (-INF, INF, DVec3::Y, DVec3::Y);
    } else {
        let ta = -o.y / d.y;
        let tb = (1.0 - o.y) / d.y;
        if d.y > 0.0 {
            (s0, s1, sn0, sn1) = (ta, tb, -DVec3::Y, DVec3::Y);
        } else {
            (s0, s1, sn0, sn1) = (tb, ta, DVec3::Y, -DVec3::Y);
        }
    }
    // side: x² + z² - (1 + k y)² < 0
    let k = top - 1.0;
    let ry = 1.0 + k * o.y;
    let a = d.x * d.x + d.z * d.z - k * k * d.y * d.y;
    let b = 2.0 * (o.x * d.x + o.z * d.z - k * ry * d.y);
    let c = o.x * o.x + o.z * o.z - ry * ry;
    let grad = |t: f64| {
        let p = o + d * t;
        DVec3::new(p.x, -k * (1.0 + k * p.y), p.z)
    };
    // inside intervals of the quadric
    let mut q: [(f64, f64); 2] = [(0.0, 0.0); 2];
    let nq;
    if a.abs() < 1e-12 {
        if b.abs() < 1e-12 {
            if c >= 0.0 {
                return 0;
            }
            q[0] = (-INF, INF);
        } else {
            let r = -c / b;
            q[0] = if b > 0.0 { (-INF, r) } else { (r, INF) };
        }
        nq = 1;
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            if a > 0.0 {
                return 0;
            }
            q[0] = (-INF, INF);
            nq = 1;
        } else {
            let s = disc.sqrt();
            let qq = -0.5 * (b + s.copysign(b));
            let (mut r0, mut r1) = if qq == 0.0 { (0.0, 0.0) } else { (qq / a, c / qq) };
            if r0 > r1 {
                std::mem::swap(&mut r0, &mut r1);
            }
            if a > 0.0 {
                q[0] = (r0, r1);
                nq = 1;
            } else {
                q[0] = (-INF, r0);
                q[1] = (r1, INF);
                nq = 2;
            }
        }
    }
    let mut n = 0;
    for &(q0, q1) in &q[..nq] {
        let (t0, n0) = if q0 > s0 { (q0, grad(q0)) } else { (s0, sn0) };
        let (t1, n1) = if q1 < s1 { (q1, grad(q1)) } else { (s1, sn1) };
        if t0 < t1 {
            out[n] = ls(t0, n0, t1, n1);
            n += 1;
        }
    }
    n
}

/// Torus in the XZ plane, major radius 1, minor radius `r`.
fn torus(o: DVec3, d: DVec3, r: f64, out: &mut [LSeg; 2]) -> usize {
    // Clip to the bounding box first: keeps the polynomial well-conditioned.
    let bb = Aabb { min: DVec3::new(-1.0 - r, -r, -1.0 - r), max: DVec3::new(1.0 + r, r, 1.0 + r) };
    let inv = DVec3::ONE / d;
    let t0 = (bb.min - o) * inv;
    let t1 = (bb.max - o) * inv;
    let (lo, hi) = (t0.min(t1).max_element(), t0.max(t1).min_element());
    if lo > hi {
        return 0;
    }
    let a = d.dot(d);
    let b = 2.0 * o.dot(d);
    let c = o.dot(o) + 1.0 - r * r;
    let dxz = d.x * d.x + d.z * d.z;
    let oxz = o.x * d.x + o.z * d.z;
    let pxz = o.x * o.x + o.z * o.z;
    // ascending coefficients
    let coeffs = [
        c * c - 4.0 * pxz,
        2.0 * b * c - 8.0 * oxz,
        b * b + 2.0 * a * c - 4.0 * dxz,
        2.0 * a * b,
        a * a,
    ];
    let f = |t: f64| poly(&coeffs, t);
    let roots = poly_roots(&coeffs, lo, hi);
    let grad = |t: f64| {
        let p = o + d * t;
        let s = p.dot(p) + 1.0 - r * r;
        DVec3::new(p.x * (s - 2.0), p.y * s, p.z * (s - 2.0))
    };
    let mut pts: SmallVec<[f64; 8]> = SmallVec::new();
    pts.push(lo);
    pts.extend(roots);
    pts.push(hi);
    let mut n = 0;
    let mut start: Option<f64> = None;
    for w in pts.windows(2) {
        let inside = f(0.5 * (w[0] + w[1])) < 0.0;
        match (inside, start) {
            (true, None) => start = Some(w[0]),
            (false, Some(s)) => {
                if n < 2 {
                    out[n] = ls(s, grad(s), w[0], grad(w[0]));
                    n += 1;
                }
                start = None;
            }
            _ => {}
        }
    }
    if let (Some(s), true) = (start, n < 2) {
        out[n] = ls(s, grad(s), hi, grad(hi));
        n += 1;
    }
    n
}

/// Evaluate a polynomial with ascending coefficients.
pub fn poly(c: &[f64], t: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &k| acc * t + k)
}

/// Root list; never spills to the heap for degree ≤ 8.
pub type Roots = SmallVec<[f64; 8]>;

/// All real roots of a polynomial (ascending coefficients) in [lo, hi],
/// sorted. Roots are isolated between the roots of the derivative, then
/// refined with safeguarded Newton iteration, so this is robust for any
/// degree and allocation-free for the degrees we use.
pub fn poly_roots(c: &[f64], lo: f64, hi: f64) -> Roots {
    let mut n = c.len();
    while n > 1 && c[n - 1] == 0.0 {
        n -= 1;
    }
    let c = &c[..n];
    let mut roots = Roots::new();
    match n {
        0 | 1 => {}
        2 => {
            let r = -c[0] / c[1];
            if (lo..=hi).contains(&r) {
                roots.push(r);
            }
        }
        3 => {
            // stable closed-form quadratic
            let (a, b, cc) = (c[2], c[1], c[0]);
            let disc = b * b - 4.0 * a * cc;
            if disc >= 0.0 {
                let q = -0.5 * (b + disc.sqrt().copysign(b));
                let (mut r0, mut r1) = if q == 0.0 { (0.0, 0.0) } else { (q / a, cc / q) };
                if r0 > r1 {
                    std::mem::swap(&mut r0, &mut r1);
                }
                for r in [r0, r1] {
                    if (lo..=hi).contains(&r) && roots.last() != Some(&r) {
                        roots.push(r);
                    }
                }
            }
        }
        _ => {
            let mut deriv: SmallVec<[f64; 8]> = SmallVec::new();
            for (i, k) in c.iter().enumerate().skip(1) {
                deriv.push(k * i as f64);
            }
            let crit = poly_roots(&deriv, lo, hi);
            let mut a = lo;
            for &b in crit.iter().chain(std::iter::once(&hi)) {
                if let Some(r) = refine(c, &deriv, a, b) {
                    if roots.last().is_none_or(|&l| r > l) {
                        roots.push(r);
                    }
                }
                a = b;
            }
        }
    }
    roots
}

/// Find the root of `c` in [a, b] where `c` is monotone, if it changes sign.
fn refine(c: &[f64], dc: &[f64], mut a: f64, mut b: f64) -> Option<f64> {
    let fa = poly(c, a);
    let fb = poly(c, b);
    if fa == 0.0 {
        return Some(a);
    }
    if fb == 0.0 {
        return Some(b);
    }
    if fa.signum() == fb.signum() {
        return None;
    }
    let sa = fa.signum();
    let mut x = 0.5 * (a + b);
    for _ in 0..64 {
        let f = poly(c, x);
        if f == 0.0 {
            return Some(x);
        }
        if f.signum() == sa {
            a = x;
        } else {
            b = x;
        }
        let d = poly(dc, x);
        let newton = x - f / d;
        let next = if d != 0.0 && newton > a && newton < b { newton } else { 0.5 * (a + b) };
        if (next - x).abs() <= 1e-13 * (1.0 + x.abs()) || b - a <= 1e-13 * (1.0 + a.abs()) {
            return Some(next);
        }
        x = next;
    }
    Some(x)
}

/// Boolean combination of two sorted, disjoint segment lists: a linear
/// merge of their enter/exit events.
pub fn combine(op: CsgOp, a: &[Seg], b: &[Seg]) -> Segs {
    let inside = |ia: bool, ib: bool| match op {
        CsgOp::Union => ia || ib,
        CsgOp::Intersection => ia && ib,
        CsgOp::Difference => ia && !ib,
    };
    // events of a list: enter0, exit0, enter1, exit1, ... already sorted
    let ev = |l: &[Seg], i: usize| -> Surf {
        let s = &l[i / 2];
        if i % 2 == 0 {
            s.enter
        } else {
            s.exit
        }
    };
    let (na, nb) = (a.len() * 2, b.len() * 2);
    let (mut i, mut j) = (0, 0);
    let (mut ia, mut ib) = (false, false);
    let mut out = Segs::new();
    let mut open: Option<Surf> = None;
    while i < na || j < nb {
        let take_a = j >= nb || (i < na && ev(a, i).t <= ev(b, j).t);
        let before = inside(ia, ib);
        let surf = if take_a {
            ia = i % 2 == 0;
            i += 1;
            ev(a, i - 1)
        } else {
            ib = j % 2 == 0;
            j += 1;
            let mut x = ev(b, j - 1);
            if op == CsgOp::Difference {
                x.n = -x.n;
            }
            x
        };
        let after = inside(ia, ib);
        if !before && after {
            open = Some(surf);
        } else if before && !after {
            if let Some(e) = open.take() {
                // drop zero-length slivers from coincident surfaces
                if surf.t > e.t {
                    out.push(Seg { enter: e, exit: surf });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quartic_roots() {
        // (t-1)(t-2)(t-3)(t-4) = t^4 - 10t^3 + 35t^2 - 50t + 24
        let r = poly_roots(&[24.0, -50.0, 35.0, -10.0, 1.0], -10.0, 10.0);
        assert_eq!(r.len(), 4);
        for (x, e) in r.iter().zip([1.0, 2.0, 3.0, 4.0]) {
            assert!((x - e).abs() < 1e-9, "{r:?}");
        }
    }

    #[test]
    fn torus_hit_through_hole() {
        let mut out = [ls(0.0, DVec3::ZERO, 0.0, DVec3::ZERO); 2];
        // along x axis through the tube twice
        let n = torus(DVec3::new(-5.0, 0.0, 0.0), DVec3::X, 0.25, &mut out);
        assert_eq!(n, 2);
        assert!((out[0].0 - 3.75).abs() < 1e-9);
        assert!((out[1].2 - 6.25).abs() < 1e-9);
        // straight down the hole misses
        assert_eq!(torus(DVec3::new(0.0, 5.0, 0.0), -DVec3::Y, 0.25, &mut out), 0);
    }

    #[test]
    fn difference_carves() {
        let mk = |t0: f64, t1: f64| Seg {
            enter: Surf { t: t0, n: DVec3::NEG_X, mat: 0, light: NO_LIGHT },
            exit: Surf { t: t1, n: DVec3::X, mat: 0, light: NO_LIGHT },
        };
        let r = combine(CsgOp::Difference, &[mk(0.0, 10.0)], &[mk(2.0, 3.0)]);
        assert_eq!(r.len(), 2);
        assert_eq!(r[0].exit.t, 2.0);
        assert_eq!(r[0].exit.n, DVec3::X); // flipped -X of B's entry
        assert_eq!(r[1].enter.t, 3.0);
    }
}
