//! The renderable world: solids in a BVH, plus unbounded solids (planes)
//! tested separately.

use std::sync::Arc;

use glam::DVec3;

use super::bvh::Bvh;
use super::geometry::{Ray, Solid, Surf};
use super::trimesh::TriMesh;
use crate::scene::{CsgOp, Node, Scene};

pub struct Hit {
    pub t: f64,
    pub p: DVec3,
    pub n: DVec3,
    pub mat: u32,
    pub light: u32,
}

pub struct World {
    solids: Vec<Solid>,
    bvh: Bvh,
    unbounded: Vec<u32>,
}

impl World {
    pub fn new(scene: &Scene) -> World {
        // Split opaque top-level unions into separate objects: their inner
        // surfaces are invisible anyway, and the parts get their own BVH
        // entries instead of one big CSG every ray must evaluate.
        let mut flat = Vec::new();
        for o in &scene.objects {
            flatten(o, scene, &mut flat);
        }
        // each mesh is built once and shared by all of its instances
        let meshes: Vec<Arc<TriMesh>> = scene.meshes.iter().map(|m| Arc::new(TriMesh::new(m))).collect();
        let solids: Vec<Solid> = flat.iter().map(|n| Solid::build(n, &meshes)).collect();
        let mut bounded = Vec::new();
        let mut unbounded = Vec::new();
        for (i, s) in solids.iter().enumerate() {
            match s.bounds() {
                Some(b) if b.min.is_finite() && b.max.is_finite() => bounded.push((i as u32, b)),
                _ => unbounded.push(i as u32),
            }
        }
        let bvh = Bvh::new(&mut bounded);
        World { solids, bvh, unbounded }
    }

    /// Visit candidate solids along the ray, shrinking `tmax` as hits are found.
    fn traverse(&self, ray: &Ray, tmin: f64, mut tmax: f64, any: bool) -> Option<Surf> {
        let mut best: Option<Surf> = None;
        let inv = DVec3::ONE / ray.d;
        let mut test = |i: u32, tmax: &mut f64| -> bool {
            if let Some(s) = self.solids[i as usize].first_hit(ray, inv, tmin, *tmax) {
                *tmax = s.t;
                best = Some(s);
                return any;
            }
            false
        };
        for &i in &self.unbounded {
            if test(i, &mut tmax) {
                return best;
            }
        }
        self.bvh.traverse(ray.o, inv, tmin, tmax, test);
        best
    }

    pub fn intersect(&self, ray: &Ray, tmin: f64, tmax: f64) -> Option<Hit> {
        self.traverse(ray, tmin, tmax, false).map(|s| Hit {
            t: s.t,
            p: ray.at(s.t),
            n: s.n,
            mat: s.mat,
            light: s.light,
        })
    }

    pub fn occluded(&self, ray: &Ray, tmin: f64, tmax: f64) -> bool {
        self.traverse(ray, tmin, tmax, true).is_some()
    }
}

fn opaque(node: &Node, scene: &Scene) -> bool {
    match node {
        Node::Primitive { material, .. } | Node::Blob { material, .. } | Node::Isosurface { material, .. } | Node::Mesh { material, .. } => scene.materials[*material].transmission == 0.0,
        Node::Csg { children, .. } => children.iter().all(|c| opaque(c, scene)),
    }
}

fn flatten<'a>(node: &'a Node, scene: &Scene, out: &mut Vec<&'a Node>) {
    match node {
        Node::Csg { op: CsgOp::Union, children } if opaque(node, scene) => {
            for c in children {
                flatten(c, scene, out);
            }
        }
        _ => out.push(node),
    }
}
