//! Turns the scene IR into triangle meshes (via Manifold for CSG), for the
//! interactive viewer, the GPU path tracer (`gpu`) and, later, mesh export.
//! The CPU path tracer never uses this: it intersects the exact shapes.

use std::collections::HashMap;

use glam::{DMat4, DVec3};
use manifold3d::{CrossSection, Manifold, MeshGL};

use crate::render::blob::Field;
use crate::scene::{BlobPart, CsgOp, Func, Mesh, Node, Scene, Shape};

/// Triangles of one object that share a material.
pub struct MeshPart {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
    pub material: usize,
    /// Index of the top-level object this came from.
    pub object: usize,
    /// Placements of these triangles, which are then in the mesh's own
    /// space; empty = drawn once, already in world space.
    pub instances: Vec<DMat4>,
}

pub struct Detail {
    /// Segments around a full circle.
    pub segments: i32,
    /// Half-size of the square that stands in for an infinite plane.
    pub plane_extent: f64,
}

impl Default for Detail {
    fn default() -> Self {
        Detail { segments: 64, plane_extent: 50.0 }
    }
}

/// Edges sharper than this (degrees) get split normals.
const SHARP_ANGLE: f64 = 50.0;

/// Manifold's 4x3 column-major affine layout.
fn affine(m: &DMat4) -> [f64; 12] {
    let c = m.to_cols_array();
    [c[0], c[1], c[2], c[4], c[5], c[6], c[8], c[9], c[10], c[12], c[13], c[14]]
}

/// Manifold builds round things around +Z; our canonical shapes use +Y.
fn z_to_y(m: Manifold) -> Manifold {
    m.rotate(-90.0, 0.0, 0.0)
}

/// Mesh a blob's surface on a grid fine enough for its thinnest part, but
/// at most ~100 cells along the longest side.
fn blob(reach: f64, parts: &[BlobPart]) -> Manifold {
    let field = Field::new(reach, parts);
    let b = field.bounds;
    let thinnest = parts
        .iter()
        .flat_map(|p| [p.transform.x_axis, p.transform.y_axis, p.transform.z_axis])
        .map(|axis| axis.truncate().length())
        .fold(f64::INFINITY, f64::min);
    let edge = (thinnest / 6.0).max((b.max - b.min).max_element() / 100.0);
    let f = |x, y, z| field.eval(DVec3::new(x, y, z)).0;
    Manifold::from_sdf(f, (b.min.to_array(), b.max.to_array()), edge, 0.0, edge * 0.01)
}

/// Mesh an isosurface in its own space, closed off by its box.
fn isosurface(func: &Func, threshold: f64, lo: DVec3, hi: DVec3) -> Manifold {
    let size = hi - lo;
    // 128 cells along the longest side, but at least 4 across the thinnest
    // (a wide, flat ground needs them), up to about 8M cells in all
    let edge = (size.max_element() / 128.0).min(size.min_element() / 4.0);
    let edge = edge.max((size.x * size.y * size.z / 8.0e6).cbrt());
    // positive inside: below the threshold and within the box
    let f = |x, y, z| {
        let p = DVec3::new(x, y, z);
        let v = threshold - func.value(p);
        let v = if v.is_nan() { -1.0 } else { v };
        v.min((p - lo).min_element()).min((hi - p).min_element())
    };
    let pad = DVec3::splat(edge * 2.0);
    Manifold::from_sdf(f, ((lo - pad).to_array(), (hi + pad).to_array()), edge, 0.0, edge * 0.01)
}

/// A top-level plane as a graded grid: cells of 0.25 m at its origin,
/// growing by 15% a step out to `extent`. Small triangles near the scene
/// keep ray hits there precise (in f32, error grows with the size of a
/// triangle's coordinates); the grid has no T-junctions, so no cracks.
fn plane_grid(transform: &DMat4, material: usize, object: usize, extent: f64) -> MeshPart {
    let mut half = vec![0.0];
    let (mut x, mut step) = (0.0, 0.25);
    while x < extent {
        x = (x + step).min(extent);
        half.push(x);
        step *= 1.15;
    }
    let coords: Vec<f64> = half.iter().skip(1).rev().map(|v| -v).chain(half.iter().copied()).collect();
    let n = coords.len();
    let normal = transform.inverse().transpose().transform_vector3(DVec3::Y).normalize();
    let mut part = MeshPart { positions: vec![], normals: vec![], indices: vec![], material, object, instances: vec![] };
    for &z in &coords {
        for &x in &coords {
            let p = transform.transform_point3(DVec3::new(x, 0.0, z));
            part.positions.push([p.x as f32, p.y as f32, p.z as f32]);
            part.normals.push([normal.x as f32, normal.y as f32, normal.z as f32]);
        }
    }
    let flip = transform.determinant() < 0.0;
    for j in 0..n as u32 - 1 {
        for i in 0..n as u32 - 1 {
            let (v00, v10, v01, v11) = (j * n as u32 + i, j * n as u32 + i + 1, (j + 1) * n as u32 + i, (j + 1) * n as u32 + i + 1);
            // counter-clockwise seen from +Y
            let tris = [[v00, v01, v10], [v10, v01, v11]];
            for [a, b, c] in tris {
                part.indices.extend(if flip { [a, c, b] } else { [a, b, c] });
            }
        }
    }
    part
}

/// A scene mesh as drawable triangles: its own normals if it has them,
/// otherwise split into flat-shaded triangles.
fn mesh_triangles(m: &Mesh) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>) {
    if !m.normals.is_empty() {
        return (m.positions.clone(), m.normals.clone(), m.triangles.iter().flatten().copied().collect());
    }
    let (mut p, mut n, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| {
            let v = m.positions[i as usize];
            DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
        });
        let f = (b - a).cross(c - a).normalize_or_zero();
        for v in [a, b, c] {
            idx.push(p.len() as u32);
            p.push([v.x as f32, v.y as f32, v.z as f32]);
            n.push([f.x as f32, f.y as f32, f.z as f32]);
        }
    }
    (p, n, idx)
}

/// True if `node` is only mesh placements (perhaps in unions), which are
/// drawn as GPU instances instead of going through Manifold.
fn only_instances(node: &Node) -> bool {
    match node {
        Node::Mesh { .. } => true,
        Node::Csg { op: CsgOp::Union, children } => children.iter().all(only_instances),
        _ => false,
    }
}

fn collect_instances(node: &Node, out: &mut Vec<(usize, usize, DMat4)>) {
    match node {
        Node::Mesh { mesh, transform, material } => out.push((*mesh, *material, *transform)),
        Node::Csg { children, .. } => children.iter().for_each(|c| collect_instances(c, out)),
        _ => {}
    }
}

struct Mesher<'a> {
    detail: &'a Detail,
    meshes: &'a [Mesh],
    /// Manifold original ID → material index.
    id_material: Vec<(u32, usize)>,
}

impl Mesher<'_> {
    fn primitive(&self, shape: Shape) -> Manifold {
        let s = self.detail.segments;
        match shape {
            Shape::Sphere => Manifold::sphere(1.0, s),
            Shape::Cube => Manifold::cube(2.0, 2.0, 2.0, true),
            Shape::Cylinder => z_to_y(Manifold::cylinder(1.0, 1.0, 1.0, s, false)),
            Shape::Cone { top } => z_to_y(Manifold::cylinder(1.0, 1.0, top, s, false)),
            Shape::Torus { minor } => {
                let ring = CrossSection::circle(minor, (s / 2).max(8)).translate(1.0, 0.0);
                z_to_y(Manifold::revolve(&ring, s, 360.0))
            }
            Shape::Plane => {
                let e = self.detail.plane_extent;
                Manifold::cube(2.0 * e, e, 2.0 * e, true).translate(0.0, -e / 2.0, 0.0)
            }
        }
    }

    /// Record which material the triangles of `m` have.
    fn tag(&mut self, m: Manifold, material: usize) -> Manifold {
        let id = self.id_material.len() as i32 + 1;
        self.id_material.push((id as u32, material));
        m.as_original(id)
    }

    fn node(&mut self, node: &Node) -> Manifold {
        match node {
            Node::Primitive { shape, transform, material, .. } => {
                let m = self.primitive(*shape).transform(&affine(transform));
                self.tag(m, *material)
            }
            Node::Blob { reach, parts, material } => self.tag(blob(*reach, parts), *material),
            Node::Isosurface { func, threshold, min, max, transform, material } => {
                let m = isosurface(func, *threshold, *min, *max).transform(&affine(transform));
                self.tag(m, *material)
            }
            Node::Mesh { mesh, transform, material } => {
                // only closed meshes can take part in CSG; others vanish
                let m = &self.meshes[*mesh];
                let props: Vec<f32> = m.positions.iter().flatten().copied().collect();
                let idx: Vec<u32> = m.triangles.iter().flatten().copied().collect();
                let solid = MeshGL::new(&props, 3, &idx)
                    .ok()
                    .and_then(|gl| Manifold::from_meshgl(&gl).ok())
                    .unwrap_or_else(Manifold::empty)
                    .transform(&affine(transform));
                self.tag(solid, *material)
            }
            Node::Csg { op, children } => {
                let kids: Vec<Manifold> = children.iter().map(|c| self.node(c)).collect();
                match op {
                    CsgOp::Union => Manifold::batch_union(&kids),
                    CsgOp::Difference => Manifold::batch_difference(&kids),
                    CsgOp::Intersection => kids[1..].iter().fold(kids[0].clone(), |acc, k| acc.intersection(k)),
                }
            }
        }
    }
}

/// Mesh every object in the scene: one part per (object, material).
pub fn mesh_scene(scene: &Scene, detail: &Detail) -> Vec<MeshPart> {
    let mut parts: Vec<MeshPart> = Vec::new();
    // (mesh, material) → part holding its instances
    let mut instanced: HashMap<(usize, usize), usize> = HashMap::new();
    for (oi, obj) in scene.objects.iter().enumerate() {
        if only_instances(obj) {
            let mut found = Vec::new();
            collect_instances(obj, &mut found);
            for (mesh, material, transform) in found {
                let i = *instanced.entry((mesh, material)).or_insert_with(|| {
                    let (positions, normals, indices) = mesh_triangles(&scene.meshes[mesh]);
                    parts.push(MeshPart { positions, normals, indices, material, object: oi, instances: vec![] });
                    parts.len() - 1
                });
                parts[i].instances.push(transform);
            }
            continue;
        }
        if let Node::Primitive { shape: Shape::Plane, transform, material, .. } = obj {
            parts.push(plane_grid(transform, *material, oi, detail.plane_extent));
            continue;
        }
        solid_parts(scene, oi, detail, &mut parts);
    }
    parts
}

/// One top-level object's triangles in world space, one part per material
/// (placements of shared meshes written out).
pub fn object_parts(scene: &Scene, oi: usize, detail: &Detail) -> Vec<MeshPart> {
    let obj = &scene.objects[oi];
    let mut parts: Vec<MeshPart> = Vec::new();
    if only_instances(obj) {
        let mut found = Vec::new();
        collect_instances(obj, &mut found);
        for (mesh, material, transform) in found {
            let (positions, normals, indices) = mesh_triangles(&scene.meshes[mesh]);
            let nt = transform.inverse().transpose();
            let base = match parts.iter().position(|p| p.material == material) {
                Some(i) => i,
                None => {
                    parts.push(MeshPart { positions: vec![], normals: vec![], indices: vec![], material, object: oi, instances: vec![] });
                    parts.len() - 1
                }
            };
            let part = &mut parts[base];
            let off = part.positions.len() as u32;
            let flip = transform.determinant() < 0.0;
            for (p, n) in positions.iter().zip(&normals) {
                let q = transform.transform_point3(DVec3::from_array(p.map(|x| x as f64)));
                let m = nt.transform_vector3(DVec3::from_array(n.map(|x| x as f64))).normalize_or_zero();
                part.positions.push(q.as_vec3().to_array());
                part.normals.push(m.as_vec3().to_array());
            }
            for t in indices.chunks(3) {
                let t = if flip { [t[0], t[2], t[1]] } else { [t[0], t[1], t[2]] };
                part.indices.extend(t.map(|i| i + off));
            }
        }
        return parts;
    }
    if let Node::Primitive { shape: Shape::Plane, transform, material, .. } = obj {
        return vec![plane_grid(transform, *material, oi, detail.plane_extent)];
    }
    solid_parts(scene, oi, detail, &mut parts);
    parts
}

/// Mesh object `oi` through Manifold, adding one part per material.
fn solid_parts(scene: &Scene, oi: usize, detail: &Detail, parts: &mut Vec<MeshPart>) {
    let obj = &scene.objects[oi];
    {
        let first = parts.len();
        let mut mesher = Mesher { detail, meshes: &scene.meshes, id_material: Vec::new() };
        let solid = mesher.node(obj);
        if solid.is_empty() {
            return;
        }
        // positions + normals (props 3..6)
        let gl = solid.calculate_normals(SHARP_ANGLE).to_meshgl();
        let props = gl.vert_properties();
        let np = gl.num_prop();
        let tris = gl.tri_verts();
        let run_index = gl.run_index();
        let run_ids = gl.run_original_id();

        for (run, &orig) in run_ids.iter().enumerate() {
            let material = mesher
                .id_material
                .iter()
                .find(|(id, _)| *id == orig)
                .map(|(_, m)| *m)
                .unwrap_or(0);
            let (t0, t1) = (run_index[run] as usize, run_index[run + 1] as usize);
            let part = match parts[first..].iter().position(|p| p.material == material && p.instances.is_empty()) {
                Some(i) => &mut parts[first + i],
                None => {
                    parts.push(MeshPart { positions: vec![], normals: vec![], indices: vec![], material, object: oi, instances: vec![] });
                    parts.last_mut().unwrap()
                }
            };
            // Copy the run's vertices, remapping indices locally.
            let mut remap = std::collections::HashMap::new();
            for &v in &tris[t0..t1] {
                let next = part.positions.len() as u32;
                let idx = *remap.entry(v).or_insert_with(|| {
                    let p = &props[v as usize * np..v as usize * np + np];
                    part.positions.push([p[0], p[1], p[2]]);
                    let n = if np >= 6 { DVec3::new(p[3] as f64, p[4] as f64, p[5] as f64) } else { DVec3::ZERO };
                    let n = n.normalize_or_zero();
                    part.normals.push([n.x as f32, n.y as f32, n.z as f32]);
                    next
                });
                part.indices.push(idx);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_are_graded_grids_facing_up() {
        let scene = crate::lang::compile("plane { }").unwrap();
        let parts = mesh_scene(&scene, &Detail::default());
        assert_eq!(parts.len(), 1);
        let p = &parts[0];
        assert!(p.positions.iter().all(|v| v[1] == 0.0));
        let reach = p.positions.iter().map(|v| v[0].abs().max(v[2].abs())).fold(0f32, f32::max);
        assert_eq!(reach as f64, Detail::default().plane_extent);
        for t in p.indices.chunks(3) {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| DVec3::from_array(p.positions[i as usize].map(|x| x as f64)));
            let n = (b - a).cross(c - a);
            assert!(n.y > 0.0, "counter-clockwise from above");
            // near the origin, triangles are small
            if a.length() < 1.0 {
                assert!((b - a).length() < 0.5);
            }
        }
    }

    #[test]
    fn blob_mesh_matches_the_surface() {
        let scene = crate::lang::compile("blob { sphere { radius 0.5 } translate <0, 1, 0> }").unwrap();
        let parts = mesh_scene(&scene, &Detail::default());
        assert_eq!(parts.len(), 1);
        assert!(parts[0].positions.len() > 100);
        for (p, n) in parts[0].positions.iter().zip(&parts[0].normals) {
            let d = DVec3::new(p[0] as f64, p[1] as f64 - 1.0, p[2] as f64);
            assert!((d.length() - 0.5).abs() < 0.01, "vertex at radius {}", d.length());
            assert!(d.dot(DVec3::new(n[0] as f64, n[1] as f64, n[2] as f64)) > 0.0, "normals point out");
        }
    }

    #[test]
    fn isosurface_mesh_matches_the_surface_and_box() {
        // a ball of radius 0.8 cut flat by its box at y = 0.5
        let src = "fn ball(p) = length(p) - 0.8\nisosurface { function ball  min <-1, -1, -1>  max <1, 0.5, 1>  translate <0, 1, 0> }";
        let scene = crate::lang::compile(src).unwrap();
        let parts = mesh_scene(&scene, &Detail::default());
        assert_eq!(parts.len(), 1);
        let (mut ball, mut lid) = (0, 0);
        for p in &parts[0].positions {
            let d = DVec3::new(p[0] as f64, p[1] as f64 - 1.0, p[2] as f64);
            if (d.y - 0.5).abs() < 0.02 {
                lid += 1;
                assert!(d.length() < 0.81);
            } else {
                ball += 1;
                assert!((d.length() - 0.8).abs() < 0.02, "vertex at radius {}", d.length());
            }
        }
        assert!(ball > 100 && lid > 10, "{ball} on the ball, {lid} on the cut");
    }

    #[test]
    fn drilled_cube_has_triangles_and_materials() {
        let src = r#"
            difference {
              box { size 2  material { color #ff0000 } }
              cylinder { from <0,-2,0> to <0,2,0> radius 0.5  material { color #00ff00 } }
            }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let parts = mesh_scene(&scene, &Detail::default());
        // the box's outside and the hole's wall keep their own materials
        assert_eq!(parts.len(), 2, "one part per material");
        for p in &parts {
            assert!(!p.indices.is_empty());
            assert_eq!(p.indices.len() % 3, 0);
            assert_eq!(p.positions.len(), p.normals.len());
        }
        // the hole wall is inside the cube's footprint
        let red = scene.materials.iter().position(|m| matches!(m.color, crate::scene::ColorSource::Solid { color } if color.x > 0.9 && color.y < 0.1)).unwrap();
        let wall = parts.iter().find(|p| p.material != red).unwrap();
        for p in &wall.positions {
            let r = (p[0] * p[0] + p[2] * p[2]).sqrt();
            assert!((r - 0.5).abs() < 0.01, "hole wall vertex at radius {r}");
        }
    }

    #[test]
    fn mesh_placements_become_instances_and_closed_meshes_do_csg() {
        let src = r#"
            let cube = mesh {
              vertices [<-1,-1,-1>, <1,-1,-1>, <-1,1,-1>, <1,1,-1>, <-1,-1,1>, <1,-1,1>, <-1,1,1>, <1,1,1>]
              triangles [<0,4,6>, <0,6,2>, <1,3,7>, <1,7,5>, <0,1,5>, <0,5,4>, <2,6,7>, <2,7,3>, <0,2,3>, <0,3,1>, <4,5,7>, <4,7,6>]
            }
            cube { translate <3, 0, 0> }
            union { cube { translate <6, 0, 0> } cube { translate <9, 0, 0> } }
            difference { cube { } sphere { radius 1.2 } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let parts = mesh_scene(&scene, &Detail::default());
        let inst: Vec<&MeshPart> = parts.iter().filter(|p| !p.instances.is_empty()).collect();
        assert_eq!(inst.len(), 1, "one part for the three placements");
        assert_eq!(inst[0].instances.len(), 3);
        assert_eq!(inst[0].indices.len(), 36, "flat: 12 triangles, split per face");
        // the cube minus a ball leaves its eight corners
        let csg: Vec<&MeshPart> = parts.iter().filter(|p| p.instances.is_empty()).collect();
        assert!(!csg.is_empty() && csg.iter().all(|p| !p.indices.is_empty()));
        for p in &csg {
            for v in &p.positions {
                let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                assert!(r > 1.19 && v.iter().all(|c| c.abs() <= 1.0001), "vertex {v:?}");
            }
        }
    }
}
