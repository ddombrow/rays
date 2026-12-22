//! Displacement (`displace f`): the surface itself moves along its normal
//! by a height function. Like Cycles' true displacement, the surface is
//! first diced into triangles small on screen (`Settings::dicing` pixels,
//! offscreen four times coarser, as Cycles' `offscreen_dicing_scale`), then
//! each vertex moves by the function's value there.
//!
//! `bake` does this once for the whole scene, before rendering or
//! exporting: every object using a displaced material becomes world-space
//! meshes, so the CPU and GPU renderers and the USD export all see the same
//! geometry (Cycles' Hydra delegate would only bump a displacement graph).

use std::collections::HashMap;

use glam::{DMat4, DVec3};

use crate::mesh::{object_parts, Detail};
use crate::scene::{Camera, Mesh, Node, Scene};

/// Most triangles baking may make, over all displaced objects.
pub const MAX_TRIANGLES: usize = 24_000_000;

/// Offscreen surfaces are diced this many times coarser.
const OFFSCREEN: f64 = 4.0;

/// Shading normals split across edges sharper than this (degrees).
const SHARP_ANGLE: f64 = 60.0;

/// Whether the scene has displacement still to bake.
pub fn needs_baking(scene: &Scene) -> bool {
    scene.materials.iter().any(|m| m.displace.is_some())
}

/// An error for renderers and exporters handed a scene not yet baked.
pub fn require_baked(scene: &Scene) -> Result<(), String> {
    if needs_baking(scene) {
        return Err("the scene has displacement that isn't baked yet: pass it through `rays::displace::bake` first".into());
    }
    Ok(())
}

/// Bake displacement: objects whose materials displace become diced,
/// displaced world-space meshes; the materials keep everything else. A
/// scene without displacement comes back unchanged.
pub fn bake(mut scene: Scene) -> Result<Scene, String> {
    if !needs_baking(&scene) {
        return Ok(scene);
    }
    let view = View::new(&scene.camera, scene.settings.width, scene.settings.height, scene.settings.dicing);
    let detail = Detail { segments: 64, plane_extent: 200.0 };
    let mut total = 0;
    let mut extra = Vec::new();
    for oi in 0..scene.objects.len() {
        if !uses_displacement(&scene, &scene.objects[oi]) {
            continue;
        }
        let mut surf = Surface::default();
        for part in object_parts(&scene, oi, &detail) {
            surf.add(&part.positions, &part.indices, part.material);
        }
        let displaced: Vec<bool> = scene.materials.iter().map(|m| m.displace.is_some()).collect();
        let t0 = std::time::Instant::now();
        surf.dice(&view, &displaced, MAX_TRIANGLES.saturating_sub(total))?;
        surf.displace(&scene);
        total += surf.tris.len();
        let ms = surf.meshes();
        if std::env::var_os("RAYS_DEBUG_DICE").is_some() {
            eprintln!("object {oi}: {} triangles in {:.2}s", surf.tris.len(), t0.elapsed().as_secs_f64());
        }
        let mut nodes = ms.into_iter().map(|(material, mesh)| {
            scene.meshes.push(mesh);
            Node::Mesh { mesh: scene.meshes.len() - 1, transform: DMat4::IDENTITY, material }
        });
        match nodes.next() {
            Some(first) => scene.objects[oi] = first,
            None => scene.objects[oi] = Node::Csg { op: crate::scene::CsgOp::Union, children: vec![] },
        }
        extra.extend(nodes);
    }
    scene.objects.extend(extra);
    for m in &mut scene.materials {
        m.displace = None;
    }
    Ok(scene)
}

fn uses_displacement(scene: &Scene, node: &Node) -> bool {
    let d = |m: &usize| scene.materials[*m].displace.is_some();
    match node {
        Node::Primitive { light: Some(_), .. } => false,
        Node::Primitive { material, .. } | Node::Blob { material, .. } | Node::Isosurface { material, .. } | Node::Mesh { material, .. } => d(material),
        Node::Csg { children, .. } => children.iter().any(|c| uses_displacement(scene, c)),
    }
}

/// How big things look: pixels per meter at a given depth.
struct View {
    position: DVec3,
    forward: DVec3,
    right: DVec3,
    up: DVec3,
    /// tan(fov / 2), vertical and horizontal
    tan_v: f64,
    tan_h: f64,
    height: f64,
    rate: f64,
}

impl View {
    fn new(c: &Camera, width: u32, height: u32, rate: f64) -> View {
        let forward = (c.look_at - c.position).normalize_or(DVec3::Z);
        let right = forward.cross(c.up).normalize_or(DVec3::X);
        let up = right.cross(forward);
        let tan_v = (c.fov.to_radians() / 2.0).tan();
        View { position: c.position, forward, right, up, tan_v, tan_h: tan_v * width as f64 / height as f64, height: height as f64, rate }
    }

    /// Whether the edge a–b is longer on screen than the dicing rate;
    /// `facing`: whether a triangle along it faces the camera (if none
    /// does, it is diced as if offscreen).
    fn too_long(&self, a: DVec3, b: DVec3, facing: bool) -> bool {
        let len = (b - a).length();
        let mid = (a + b) * 0.5 - self.position;
        let depth = mid.dot(self.forward);
        let dist = mid.length();
        let onscreen = facing && depth > 0.0 && (mid.dot(self.right) / depth).abs() <= self.tan_h * 1.05 && (mid.dot(self.up) / depth).abs() <= self.tan_v * 1.05;
        if len <= 1e-5 {
            return false;
        }
        let (da, db) = ((a - self.position).dot(self.forward), (b - self.position).dot(self.forward));
        if onscreen && da > 1e-3 && db > 1e-3 {
            // its length on screen, in pixels
            let px = |p: DVec3, d: f64| {
                let v = p - self.position;
                glam::DVec2::new(v.dot(self.right), v.dot(self.up)) / d * (self.height / (2.0 * self.tan_v))
            };
            return px(a, da).distance(px(b, db)) > self.rate;
        }
        // offscreen: its length against a pixel's size at that distance
        let size = 2.0 * dist.max(1e-3) * self.tan_v / self.height;
        len > self.rate * OFFSCREEN * size
    }
}

/// A welded triangle surface: shared vertices, so moving one moves every
/// triangle around it and nothing cracks open.
#[derive(Default)]
struct Surface {
    pos: Vec<DVec3>,
    tris: Vec<([u32; 3], usize)>,
    weld: HashMap<[u32; 3], u32>,
}

fn key(p: [f32; 3]) -> [u32; 3] {
    // +0.0 and -0.0 are one point
    p.map(|x| (x + 0.0).to_bits())
}

impl Surface {
    fn vertex(&mut self, p: [f32; 3]) -> u32 {
        let n = self.pos.len() as u32;
        let i = *self.weld.entry(key(p)).or_insert(n);
        if i == n {
            self.pos.push(DVec3::from_array(p.map(|x| x as f64)));
        }
        i
    }

    fn add(&mut self, positions: &[[f32; 3]], indices: &[u32], material: usize) {
        let ids: Vec<u32> = positions.iter().map(|&p| self.vertex(p)).collect();
        for t in indices.chunks(3) {
            let t = [ids[t[0] as usize], ids[t[1] as usize], ids[t[2] as usize]];
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                self.tris.push((t, material));
            }
        }
    }

    /// Make flat regions Delaunay by flipping edges (Lawson's algorithm):
    /// meshing leaves long slivers on flat faces, and splitting edges in
    /// half keeps them thin, so dicing would make far too many. Only edges
    /// between coplanar triangles of one material flip.
    fn flip_flat(&mut self, fresh: &[bool]) {
        let mut adj: HashMap<(u32, u32), [u32; 2]> = HashMap::with_capacity(self.tris.len() * 2);
        for (ti, &(t, _)) in self.tris.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                adj.entry((a.min(b), a.max(b))).or_insert([u32::MAX; 2])[if a < b { 0 } else { 1 }] = ti as u32;
            }
        }
        let mut stack: Vec<(u32, u32)> = Vec::new();
        for (ti, &(t, _)) in self.tris.iter().enumerate() {
            if fresh.get(ti).copied().unwrap_or(true) {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    stack.push((a.min(b), a.max(b)));
                }
            }
        }
        let mut budget = self.tris.len() * 20;
        while let Some(e) = stack.pop() {
            if budget == 0 {
                break;
            }
            budget -= 1;
            let Some(&[t1, t2]) = adj.get(&e) else { continue };
            if t1 == u32::MAX || t2 == u32::MAX {
                continue;
            }
            let ((ta, m1), (tb, m2)) = (self.tris[t1 as usize], self.tris[t2 as usize]);
            if m1 != m2 {
                continue;
            }
            // t1 holds the edge as a→b, t2 as b→a; c and d are opposite
            let (a, b) = e;
            let r1 = (0..3).find(|&k| ta[k] == a && ta[(k + 1) % 3] == b).unwrap();
            let r2 = (0..3).find(|&k| tb[k] == b && tb[(k + 1) % 3] == a).unwrap();
            let (c, d) = (ta[(r1 + 2) % 3], tb[(r2 + 2) % 3]);
            if c == d || adj.contains_key(&(c.min(d), c.max(d))) {
                continue;
            }
            let [pa, pb, pc, pd] = [a, b, c, d].map(|i| self.pos[i as usize]);
            let (n1, n2) = ((pb - pa).cross(pc - pa), (pa - pb).cross(pd - pb));
            if n1.normalize_or_zero().dot(n2.normalize_or_zero()) < 1.0 - 1e-9 {
                continue;
            }
            let angle = |o: DVec3| (pa - o).angle_between(pb - o);
            if angle(pc) + angle(pd) <= std::f64::consts::PI + 1e-9 {
                continue;
            }
            // flip: (a, b, c) + (b, a, d) → (c, a, d) + (d, b, c)
            self.tris[t1 as usize].0 = [c, a, d];
            self.tris[t2 as usize].0 = [d, b, c];
            adj.remove(&e);
            let set = |adj: &mut HashMap<(u32, u32), [u32; 2]>, x: u32, y: u32, t: u32| {
                adj.entry((x.min(y), x.max(y))).or_insert([u32::MAX; 2])[if x < y { 0 } else { 1 }] = t;
            };
            set(&mut adj, c, a, t1);
            set(&mut adj, a, d, t1);
            set(&mut adj, d, c, t1);
            set(&mut adj, d, b, t2);
            set(&mut adj, b, c, t2);
            set(&mut adj, c, d, t2);
            for (x, y) in [(c, a), (a, d), (d, b), (b, c)] {
                stack.push((x.min(y), x.max(y)));
            }
        }
    }

    /// Whether two triangles sharing an edge are one flat piece of one
    /// material (so the edge between them can flip).
    fn flat_pair(&self, t1: usize, t2: usize) -> bool {
        let ((a, m1), (b, m2)) = (self.tris[t1], self.tris[t2]);
        let n = |t: [u32; 3]| {
            let [p, q, r] = t.map(|i| self.pos[i as usize]);
            (q - p).cross(r - p).normalize_or_zero()
        };
        m1 == m2 && n(a).dot(n(b)) >= 1.0 - 1e-9
    }

    /// Split edges of displaced triangles until none looks longer than the
    /// dicing rate. Each edge is judged alone, so the triangles on both of
    /// its sides split it the same way: no T-junctions, no cracks.
    fn dice(&mut self, view: &View, displaced: &[bool], budget: usize) -> Result<(), String> {
        // triangles made by the last pass: only their edges may need flips
        let mut fresh = vec![true; self.tris.len()];
        for _ in 0..40 {
            self.flip_flat(&fresh);
            // the edges of displaced triangles: whether any triangle along
            // each faces the camera, and the triangles on its two sides
            let mut edges: HashMap<(u32, u32), (bool, [u32; 2])> = HashMap::new();
            for (ti, &(t, m)) in self.tris.iter().enumerate() {
                if !displaced[m] {
                    continue;
                }
                let [a, b, c] = t.map(|i| self.pos[i as usize]);
                let facing = (b - a).cross(c - a).dot(view.position - a) > 0.0;
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    let e = edges.entry((a.min(b), a.max(b))).or_insert((false, [u32::MAX; 2]));
                    e.0 |= facing;
                    e.1[if a < b { 0 } else { 1 }] = ti as u32;
                }
            }
            // A long edge inside a flat region gets a point at the centre of
            // the triangles on each side (Delaunay flips then reshape the
            // region); any other long edge is split in half, the same way
            // from both sides.
            let mut split: HashMap<(u32, u32), u32> = HashMap::new();
            let mut centre = vec![false; self.tris.len()];
            for (&(a, b), &(facing, [t1, t2])) in &edges {
                if !view.too_long(self.pos[a as usize], self.pos[b as usize], facing) {
                    continue;
                }
                if t1 != u32::MAX && t2 != u32::MAX && self.flat_pair(t1 as usize, t2 as usize) {
                    centre[t1 as usize] = true;
                    centre[t2 as usize] = true;
                } else {
                    split.insert((a, b), u32::MAX);
                }
            }
            // done when nothing is too long, or so little that what is left
            // is barely over (it converges slowly at the offscreen edge)
            let work = split.len() + centre.iter().filter(|&&c| c).count();
            if work == 0 || work * 2000 < self.tris.len() {
                return Ok(());
            }
            for (e, mid) in split.iter_mut() {
                *mid = self.pos.len() as u32;
                self.pos.push((self.pos[e.0 as usize] + self.pos[e.1 as usize]) * 0.5);
            }
            let mid = |a: u32, b: u32| split.get(&(a.min(b), a.max(b))).copied();
            let mut out = Vec::with_capacity(self.tris.len() * 3);
            fresh.clear();
            for (ti, &(t, m)) in self.tris.iter().enumerate() {
                let ms = [mid(t[0], t[1]), mid(t[1], t[2]), mid(t[2], t[0])];
                match ms.iter().filter(|x| x.is_some()).count() {
                    0 if centre[ti] => {
                        let g = self.pos.len() as u32;
                        self.pos.push(t.iter().map(|&i| self.pos[i as usize]).sum::<DVec3>() / 3.0);
                        out.extend([([t[0], t[1], g], m), ([t[1], t[2], g], m), ([t[2], t[0], g], m)]);
                    }
                    0 => {
                        out.push((t, m));
                        fresh.push(false);
                    }
                    3 => {
                        let [ab, bc, ca] = ms.map(Option::unwrap);
                        out.extend([([t[0], ab, ca], m), ([ab, t[1], bc], m), ([ca, bc, t[2]], m), ([ab, bc, ca], m)]);
                    }
                    n => {
                        // turn the triangle so that edge 0 (a–b) is split,
                        // and with two splits, edge 1 (b–c) too
                        let r = (0..3).find(|&r| ms[r].is_some() && (n == 1 || ms[(r + 1) % 3].is_some())).unwrap();
                        let (a, b, c) = (t[r], t[(r + 1) % 3], t[(r + 2) % 3]);
                        let ab = ms[r].unwrap();
                        if n == 1 {
                            out.extend([([a, ab, c], m), ([ab, b, c], m)]);
                        } else {
                            let bc = ms[(r + 1) % 3].unwrap();
                            out.extend([([a, ab, bc], m), ([ab, b, bc], m), ([a, bc, c], m)]);
                        }
                    }
                }
                fresh.resize(out.len(), true);
            }
            if out.len() > budget {
                return Err(format!(
                    "displacement needs more than {MAX_TRIANGLES} triangles; raise `dicing` in `settings` (it is {} pixels) or displace smaller surfaces",
                    view.rate
                ));
            }
            self.tris = out;
        }
        Ok(())
    }

    /// Move each vertex of a displaced triangle along the surface's normal
    /// there (the area-weighted mean of the faces around it) by its
    /// material's height (the mean, where displaced materials meet).
    fn displace(&mut self, scene: &Scene) {
        let n = self.pos.len();
        let mut normal = vec![DVec3::ZERO; n];
        let mut height = vec![(0.0, 0u32); n];
        let mut seen = std::collections::HashSet::new();
        for &(t, m) in &self.tris {
            let [a, b, c] = t.map(|i| self.pos[i as usize]);
            let f = (b - a).cross(c - a);
            for &i in &t {
                normal[i as usize] += f;
            }
            if let Some(func) = &scene.materials[m].displace {
                for &i in &t {
                    if seen.insert((i, m)) {
                        let h = &mut height[i as usize];
                        h.0 += func.value(self.pos[i as usize]);
                        h.1 += 1;
                    }
                }
            }
        }
        for i in 0..n {
            let (sum, count) = height[i];
            if count > 0 {
                let h = sum / count as f64;
                if h.is_finite() {
                    self.pos[i] += normal[i].normalize_or_zero() * h;
                }
            }
        }
    }

    /// One world-space mesh per material, with shading normals that are
    /// smooth except across sharp edges.
    fn meshes(&self) -> Vec<(usize, Mesh)> {
        let face: Vec<DVec3> = self
            .tris
            .iter()
            .map(|&(t, _)| {
                let [a, b, c] = t.map(|i| self.pos[i as usize]);
                (b - a).cross(c - a)
            })
            .collect();
        let mut around: Vec<Vec<u32>> = vec![Vec::new(); self.pos.len()];
        for (ti, &(t, _)) in self.tris.iter().enumerate() {
            for &i in &t {
                around[i as usize].push(ti as u32);
            }
        }
        let cos_sharp = SHARP_ANGLE.to_radians().cos();
        // per material: its mesh, and (vertex, normal) → index in it
        type Corners = HashMap<(u32, [u32; 3]), u32>;
        let mut by_material: Vec<(usize, Mesh, Corners)> = Vec::new();
        for (ti, &(t, m)) in self.tris.iter().enumerate() {
            let fi = face[ti].normalize_or_zero();
            if fi == DVec3::ZERO {
                continue;
            }
            let slot = match by_material.iter().position(|(mm, ..)| *mm == m) {
                Some(s) => s,
                None => {
                    by_material.push((m, Mesh { positions: vec![], normals: vec![], triangles: vec![] }, HashMap::new()));
                    by_material.len() - 1
                }
            };
            let (_, mesh, index) = &mut by_material[slot];
            let mut tri = [0u32; 3];
            for (k, &v) in t.iter().enumerate() {
                let mut nsum = DVec3::ZERO;
                for &o in &around[v as usize] {
                    let f = face[o as usize];
                    if f.normalize_or_zero().dot(fi) >= cos_sharp {
                        nsum += f;
                    }
                }
                let nrm = nsum.normalize_or(fi).as_vec3().to_array();
                let id = (v, nrm.map(f32::to_bits));
                tri[k] = *index.entry(id).or_insert_with(|| {
                    mesh.positions.push(self.pos[v as usize].as_vec3().to_array());
                    mesh.normals.push(nrm);
                    mesh.positions.len() as u32 - 1
                });
            }
            mesh.triangles.push(tri);
        }
        by_material.into_iter().map(|(m, mesh, _)| (m, mesh)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baked(src: &str) -> Scene {
        bake(crate::lang::compile(src).unwrap()).unwrap()
    }

    #[test]
    fn a_displaced_box_is_diced_and_moved_without_cracks() {
        let s = baked(
            "settings { width 200 height 150 dicing 4 }
            camera { position <0, 0.5, -3>  look_at <0, 0, 0> }
            fn wave(p) = 0.05 * sin(p.x * 20)
            box { size 1  material { color #fff  displace wave } }",
        );
        assert!(!needs_baking(&s));
        assert_eq!(s.objects.len(), 1);
        let Node::Mesh { mesh, .. } = &s.objects[0] else { panic!("a mesh, got {:?}", s.objects[0]) };
        let m = &s.meshes[*mesh];
        assert!(m.triangles.len() > 500, "diced: {} triangles", m.triangles.len());
        // on the front face (z = -0.5), points moved by the wave
        let front: Vec<_> = m.positions.iter().filter(|p| p[2] < -0.45 && p[0].abs() < 0.4 && p[1].abs() < 0.4).collect();
        assert!(front.len() > 50);
        for p in front {
            let want = -0.5 - 0.05 * (p[0] as f64 * 20.0).sin();
            assert!((p[2] as f64 - want).abs() < 2e-3, "{p:?}: z should be {want}");
        }
        // closed: every edge (by position) has two triangles
        let mut edges: HashMap<([u32; 3], [u32; 3]), i32> = HashMap::new();
        for t in &m.triangles {
            for k in 0..3 {
                let (a, b) = (key(m.positions[t[k] as usize]), key(m.positions[t[(k + 1) % 3] as usize]));
                *edges.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        assert!(edges.values().all(|&c| c == 2), "an edge with {} triangles", edges.values().find(|&&c| c != 2).unwrap());
    }

    #[test]
    fn dicing_follows_the_screen() {
        // the near end of a long floor is diced finer than the far end
        let s = baked(
            "settings { width 320 height 240 }
            camera { position <0, 1, -1>  look_at <0, 0, 6> }
            fn h(p) = 0.001 * noise(p * 10)
            box { min <-2, -0.1, 0>  max <2, 0, 20>  material { displace h } }",
        );
        let Node::Mesh { mesh, .. } = &s.objects[0] else { panic!() };
        let m = &s.meshes[*mesh];
        let size = |z0: f32, z1: f32| {
            let e: Vec<f32> = m
                .triangles
                .iter()
                .filter(|t| t.iter().all(|&i| m.positions[i as usize][1] > -0.01 && (z0..z1).contains(&m.positions[i as usize][2])))
                .map(|t| {
                    let [a, b] = [t[0], t[1]].map(|i| glam::Vec3::from_array(m.positions[i as usize]));
                    (a - b).length()
                })
                .collect();
            e.iter().sum::<f32>() / e.len() as f32
        };
        let (near, far) = (size(0.0, 1.0), size(15.0, 20.0));
        assert!(far > 4.0 * near, "near edges {near} m, far {far} m");
    }

    #[test]
    fn materials_that_do_not_displace_stay_put() {
        let s = baked(
            "fn up(p) = 0.1
            sphere { radius 0.5  material { displace up } }
            box { center <2, 0, 0>  size 1 }",
        );
        assert!(matches!(s.objects[1], Node::Primitive { .. }), "the box stays exact");
        let Node::Mesh { mesh, .. } = &s.objects[0] else { panic!() };
        for p in &s.meshes[*mesh].positions {
            let r = glam::Vec3::from_array(*p).length();
            assert!((r - 0.6).abs() < 0.01, "radius {r}");
        }
    }
}
