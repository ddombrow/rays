//! Ray intersection with triangle meshes. A `TriMesh` is built once per
//! mesh and shared by every placement of it; rays are moved into the
//! mesh's own space (see `geometry::MeshInst`).

use glam::DVec3;
use smallvec::SmallVec;

use super::bvh::Bvh;
use super::geometry::Aabb;
use crate::scene::Mesh;

pub struct TriMesh {
    positions: Vec<DVec3>,
    /// Per vertex; empty = flat shading.
    normals: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    bvh: Bvh,
    /// True when the mesh's signed volume is negative (clockwise / inside-out winding).
    inside_out: bool,
    pub bounds: Aabb,
}

/// Hits along a whole line, for CSG.
pub type LineHits = SmallVec<[(f64, DVec3); 8]>;

impl TriMesh {
    pub fn new(m: &Mesh) -> TriMesh {
        let v3 = |p: &[f32; 3]| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
        let positions: Vec<DVec3> = m.positions.iter().map(v3).collect();
        let normals: Vec<DVec3> = m.normals.iter().map(v3).collect();
        let mut signed_vol = 0.0;
        let mut items: Vec<(u32, Aabb)> = m
            .triangles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let [a, b, c] = t.map(|k| positions[k as usize]);
                signed_vol += a.dot(b.cross(c));
                (i as u32, Aabb { min: a.min(b).min(c), max: a.max(b).max(c) })
            })
            .collect();
        let bvh = Bvh::new(&mut items);
        TriMesh { bounds: bvh.bounds(), positions, normals, tris: m.triangles.clone(), bvh, inside_out: signed_vol < 0.0 }
    }

    /// Möller–Trumbore; two-sided. Returns `(t, u, v, enter)`, where `enter`
    /// is true when crossing from outside to inside (CCW outward winding).
    #[inline]
    fn hit_tri(&self, i: u32, o: DVec3, d: DVec3, tmin: f64, tmax: f64) -> Option<(f64, f64, f64, bool)> {
        let [a, b, c] = self.tris[i as usize];
        let v0 = self.positions[a as usize];
        let e1 = self.positions[b as usize] - v0;
        let e2 = self.positions[c as usize] - v0;
        let pv = d.cross(e2);
        let det = e1.dot(pv);
        if det == 0.0 {
            return None;
        }
        let inv = 1.0 / det;
        let tv = o - v0;
        let u = tv.dot(pv) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let qv = tv.cross(e1);
        let v = d.dot(qv) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(qv) * inv;
        (t > tmin && t < tmax).then_some((t, u, v, det > 0.0))
    }

    /// Outward normal in mesh space (not normalized).
    fn normal(&self, i: u32, u: f64, v: f64) -> DVec3 {
        let [a, b, c] = self.tris[i as usize];
        let flat = || {
            let v0 = self.positions[a as usize];
            (self.positions[b as usize] - v0).cross(self.positions[c as usize] - v0)
        };
        if self.normals.is_empty() {
            return flat();
        }
        let n = self.normals[a as usize] * (1.0 - u - v) + self.normals[b as usize] * u + self.normals[c as usize] * v;
        if n.length_squared() > 0.0 {
            n
        } else {
            flat()
        }
    }

    /// Nearest crossing with tmin < t < tmax, in mesh space: (t, normal).
    /// `d` need not be normalized; t is in its units.
    pub fn first_hit(&self, o: DVec3, d: DVec3, tmin: f64, tmax: f64) -> Option<(f64, DVec3)> {
        let mut best: Option<(f64, u32, f64, f64)> = None;
        self.bvh.traverse(o, DVec3::ONE / d, tmin, tmax, |i, tmax| {
            if let Some((t, u, v, _)) = self.hit_tri(i, o, d, tmin, *tmax) {
                *tmax = t;
                best = Some((t, i, u, v));
            }
            false
        });
        best.map(|(t, i, u, v)| (t, self.normal(i, u, v)))
    }

    /// Every crossing along the whole line, sorted: `(t, normal, enter)`.
    pub fn line_crossings(&self, o: DVec3, d: DVec3) -> SmallVec<[(f64, DVec3, bool); 8]> {
        let mut out: SmallVec<[(f64, DVec3, bool); 8]> = SmallVec::new();
        let inf = f64::INFINITY;
        self.bvh.traverse(o, DVec3::ONE / d, -inf, inf, |i, _| {
            if let Some((t, u, v, enter)) = self.hit_tri(i, o, d, -inf, inf) {
                out.push((t, self.normal(i, u, v), enter ^ self.inside_out));
            }
            false
        });
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// Every crossing along the whole line, sorted.
    pub fn line_hits(&self, o: DVec3, d: DVec3) -> LineHits {
        self.line_crossings(o, d).into_iter().map(|(t, n, _)| (t, n)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cube [-1, 1]³ as 12 triangles.
    fn cube() -> Mesh {
        let mut positions = Vec::new();
        for i in 0..8 {
            positions.push([if i & 1 == 0 { -1.0 } else { 1.0 }, if i & 2 == 0 { -1.0 } else { 1.0 }, if i & 4 == 0 { -1.0 } else { 1.0 }]);
        }
        // counter-clockwise from outside
        let quads = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
        let mut triangles = Vec::new();
        for [a, b, c, d] in quads {
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }
        Mesh { positions, normals: vec![], triangles }
    }

    #[test]
    fn cube_hits_and_outward_normals() {
        let m = TriMesh::new(&cube());
        let (t, n) = m.first_hit(DVec3::new(0.3, 0.2, 5.0), -DVec3::Z, 0.0, f64::INFINITY).unwrap();
        assert!((t - 4.0).abs() < 1e-12);
        assert!(n.normalize().abs_diff_eq(DVec3::Z, 1e-12), "{n}");
        // from inside, the exit face; the normal still points out
        let (t, n) = m.first_hit(DVec3::ZERO, DVec3::X * 2.0, 0.0, f64::INFINITY).unwrap();
        assert!((t - 0.5).abs() < 1e-12, "t is in units of the unnormalized direction");
        assert!(n.normalize().abs_diff_eq(DVec3::X, 1e-12));
        assert!(m.first_hit(DVec3::new(3.0, 0.0, 5.0), -DVec3::Z, 0.0, f64::INFINITY).is_none());
        let hits = m.line_hits(DVec3::new(0.1, 0.0, 0.2), DVec3::Y);
        assert_eq!(hits.iter().map(|h| h.0).collect::<Vec<_>>(), vec![-1.0, 1.0]);
    }
}
