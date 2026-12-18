//! The renderable world: solids in a BVH, plus unbounded solids (planes)
//! tested separately.

use glam::DVec3;

use super::geometry::{Aabb, Ray, Solid, Surf};
use crate::scene::{CsgOp, Node, Scene};

pub struct Hit {
    pub t: f64,
    pub p: DVec3,
    pub n: DVec3,
    pub mat: u32,
    pub light: u32,
}

struct BNode {
    bb: Aabb,
    /// For leaves: first index into `order`; for interior: left child (right = left + 1).
    start: u32,
    /// Leaf item count; 0 for interior nodes.
    count: u32,
}

pub struct World {
    solids: Vec<Solid>,
    nodes: Vec<BNode>,
    order: Vec<u32>,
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
        let solids: Vec<Solid> = flat.iter().map(|n| Solid::build(n)).collect();
        let mut bounded = Vec::new();
        let mut unbounded = Vec::new();
        for (i, s) in solids.iter().enumerate() {
            match s.bounds() {
                Some(b) if b.min.is_finite() && b.max.is_finite() => bounded.push((i as u32, b)),
                _ => unbounded.push(i as u32),
            }
        }
        let mut w = World { solids, nodes: Vec::new(), order: Vec::new(), unbounded };
        if !bounded.is_empty() {
            w.nodes.push(BNode { bb: Aabb::EMPTY, start: 0, count: 0 });
            w.build(0, &mut bounded);
        }
        w
    }

    fn build(&mut self, node: usize, items: &mut [(u32, Aabb)]) {
        let bb = items.iter().fold(Aabb::EMPTY, |a, (_, b)| a.union(*b));
        self.nodes[node].bb = bb;
        if items.len() <= 2 {
            self.nodes[node].start = self.order.len() as u32;
            self.nodes[node].count = items.len() as u32;
            self.order.extend(items.iter().map(|(i, _)| *i));
            return;
        }
        let cb = items.iter().fold(Aabb::EMPTY, |a, (_, b)| {
            let c = b.centroid();
            a.union(Aabb { min: c, max: c })
        });
        let ext = cb.max - cb.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };
        items.sort_by(|a, b| a.1.centroid()[axis].total_cmp(&b.1.centroid()[axis]));
        let mid = items.len() / 2;
        let left = self.nodes.len();
        self.nodes.push(BNode { bb: Aabb::EMPTY, start: 0, count: 0 });
        self.nodes.push(BNode { bb: Aabb::EMPTY, start: 0, count: 0 });
        self.nodes[node].start = left as u32;
        let (l, r) = items.split_at_mut(mid);
        self.build(left, l);
        self.build(left + 1, r);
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
        if self.nodes.is_empty() {
            return best;
        }
        let mut stack = [0u32; 64];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if n.bb.hit(ray.o, inv, tmin, tmax).is_none() {
                continue;
            }
            if n.count > 0 {
                for k in n.start..n.start + n.count {
                    if test(self.order[k as usize], &mut tmax) {
                        return best;
                    }
                }
            } else {
                // push far child first so the near one is visited first
                let (l, r) = (n.start, n.start + 1);
                let dl = self.nodes[l as usize].bb.hit(ray.o, inv, tmin, tmax);
                let dr = self.nodes[r as usize].bb.hit(ray.o, inv, tmin, tmax);
                match (dl, dr) {
                    (Some(a), Some(b)) => {
                        let (near, far) = if a <= b { (l, r) } else { (r, l) };
                        stack[sp] = far;
                        stack[sp + 1] = near;
                        sp += 2;
                    }
                    (Some(_), None) => {
                        stack[sp] = l;
                        sp += 1;
                    }
                    (None, Some(_)) => {
                        stack[sp] = r;
                        sp += 1;
                    }
                    (None, None) => {}
                }
            }
        }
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
        Node::Primitive { material, .. } | Node::Blob { material, .. } | Node::Isosurface { material, .. } => scene.materials[*material].transmission == 0.0,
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
