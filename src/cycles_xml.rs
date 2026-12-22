//! Cycles XML export (`rays export scene.ray -o scene.xml`): the scene IR,
//! meshed by `mesh::mesh_scene`, as the scene format of Cycles' standalone
//! binary (`~/code/cycles/src/app/cycles_xml.cpp`, which is the spec).
//! Renders with a stock Cycles: `cycles --samples 64 --width W --height H
//! --output out.exr scene.xml`.
//!
//! What the format can't say, and what is done instead:
//! - no instancing: every placement is written out, in world space;
//! - no vertex colors: function colors ride in the per-corner `tangent`
//!   attribute, which nothing else uses here, read back by an `attribute`
//!   node (hence world space: Cycles would rotate it with an object);
//! - lights are invisible to the camera: the bodies rays draws are meshes
//!   seen by camera rays only, glowing with the light's radiance and kept
//!   out of light sampling (the light itself does the lighting);
//! - Cycles' environment maps are Z-up: the whole scene is written rotated
//!   by `ZUP` (+Y → +Z, and rays' HDRI center −Z → Cycles' +X), which also
//!   lines lat-long images up the way rays reads them.
//!
//! Units need no conversion: rays' lights follow Cycles (strength = watts,
//! sun strength = irradiance, both `normalize`d by default).

use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use glam::{DMat3, DMat4, DVec3};

use crate::mesh::{mesh_scene, MeshPart};
use crate::scene::{ColorSource, Light, Material, Node, Scene, Sky};

/// Beyond this the file runs to gigabytes (~100 bytes a triangle).
const MAX_TRIANGLES: usize = 20_000_000;

/// rays (Y-up) → Cycles (Z-up): (x, y, z) → (−z, −x, y). A rotation, and
/// a signed permutation, so checker cells keep their parity.
const ZUP: DMat3 = DMat3::from_cols(DVec3::new(0.0, -1.0, 0.0), DVec3::new(0.0, 0.0, 1.0), DVec3::new(-1.0, 0.0, 0.0));

/// Export `scene` to `out`. `base` is where the scene file is, for HDRI
/// paths. Returns notes on what could not be carried over.
pub fn export(scene: &Scene, base: &Path, out: &Path) -> Result<Vec<String>, String> {
    crate::displace::require_baked(scene)?;
    let mut notes = Vec::new();
    let parts = mesh_scene(scene, &crate::usd::DETAIL);
    let triangles: usize = parts.iter().map(|p| p.indices.len() / 3 * p.instances.len().max(1)).sum();
    if triangles > MAX_TRIANGLES {
        return Err(format!(
            "can't export to Cycles XML: it has no instancing, so this scene would be {triangles} triangles written out (the limit is {MAX_TRIANGLES}); export to USD (-o scene.usdc) instead"
        ));
    }
    let werr = |e: std::io::Error| format!("can't write {}: {e}", out.display());
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).map_err(werr)?);
    let mut x = String::with_capacity(1 << 20);
    x.push_str("<?xml version=\"1.0\" ?>\n<!-- exported by rays -->\n<cycles>\n");
    settings(&mut x, scene);
    camera(&mut x, scene);
    background(&mut x, scene, base, out, &mut notes)?;

    // lights: plain emission shaders; the light's strength does the rest
    x.push_str("<shader name=\"rays_light\">\n  <emission name=\"e\" color=\"1 1 1\" strength=\"1\" />\n  <connect from=\"e emission\" to=\"output surface\" />\n</shader>\n");
    x.push_str("<state shader=\"rays_light\">\n");
    for l in &scene.lights {
        light(&mut x, l);
    }
    x.push_str("</state>\n");

    for i in 0..scene.materials.len() {
        material(&mut x, &format!("mat_{i}"), scene.preview_material(i));
    }

    let mut bodies = 0;
    let mut written = 0usize;
    for part in &parts {
        let placements: Vec<DMat4> = if part.instances.is_empty() { vec![DMat4::IDENTITY] } else { part.instances.clone() };
        let mat = scene.preview_material(part.material);
        let colors = match &mat.color {
            c @ ColorSource::Function { .. } => Some(c),
            _ => None,
        };
        let smooth = has_normals(part);
        if let Node::Primitive { light: Some(li), .. } = &scene.objects[part.object] {
            // seen by the camera only; the light lights the scene
            let name = format!("body_{bodies}");
            bodies += 1;
            let _ = writeln!(
                x,
                "<shader name=\"{name}\" emission_sampling_method=\"none\">\n  <emission name=\"e\" color=\"{}\" strength=\"1\" />\n  <connect from=\"e emission\" to=\"output surface\" />\n</shader>",
                v3(scene.lights[*li].radiance())
            );
            for (k, t) in placements.iter().enumerate() {
                let _ = writeln!(x, "<object name=\"{name}_{k}\" visibility=\"1\" />");
                let _ = writeln!(x, "<state object=\"{name}_{k}\" shader=\"{name}\" interpolation=\"{}\">", interp(smooth));
                mesh(&mut x, part, *t, None);
                x.push_str("</state>\n");
            }
            continue;
        }
        let _ = writeln!(x, "<state shader=\"mat_{}\" interpolation=\"{}\">", part.material, interp(smooth));
        for t in &placements {
            mesh(&mut x, part, *t, colors);
            written += 1;
            if x.len() > 1 << 23 {
                f.write_all(x.as_bytes()).map_err(werr)?;
                x.clear();
            }
        }
        x.push_str("</state>\n");
    }
    x.push_str("</cycles>\n");

    if scene.materials.iter().any(|m| matches!(m.color, ColorSource::Function { .. })) {
        notes.push("color functions are baked to vertex colors".into());
    }
    if scene.materials.iter().any(|m| m.bump.is_some()) {
        notes.push("bump functions aren't exported yet: those surfaces are smooth".into());
    }
    if scene.materials.iter().any(|m| m.layer.is_some()) {
        notes.push("layered materials aren't exported: those surfaces show one of their layers".into());
    }
    if scene.materials.iter().any(|m| m.roughness_fn.is_some() || m.metallic_fn.is_some() || m.transmission_fn.is_some() || m.emission_fn.is_some()) {
        notes.push("material properties given as functions aren't exported: those surfaces use the plain values".into());
    }
    if parts.iter().any(|p| p.instances.len() > 1) {
        notes.push(format!("Cycles XML has no instancing: {written} meshes written out in full"));
    }
    f.write_all(x.as_bytes()).map_err(werr)?;
    f.flush().map_err(werr)?;
    Ok(notes)
}

fn interp(smooth: bool) -> &'static str {
    if smooth { "smooth" } else { "flat" }
}

fn has_normals(part: &MeshPart) -> bool {
    part.normals.len() == part.positions.len() && part.normals.iter().any(|n| n != &[0.0; 3])
}

fn num(x: f64) -> String {
    format!("{}", x as f32)
}

fn v3(v: DVec3) -> String {
    format!("{} {} {}", v.x as f32, v.y as f32, v.z as f32)
}

/// A point or direction in Cycles' space.
fn zup(v: DVec3) -> DVec3 {
    ZUP * v
}

/// Cycles reads 16 floats and transposes them: write the columns.
fn matrix(m: DMat4) -> String {
    m.to_cols_array().iter().map(|x| format!("{}", *x as f32)).collect::<Vec<_>>().join(" ")
}

/// A frame (columns x, y, z at `origin`), already in Cycles' space.
fn frame(x: DVec3, y: DVec3, z: DVec3, origin: DVec3) -> DMat4 {
    DMat4::from_cols(x.extend(0.0), y.extend(0.0), z.extend(0.0), origin.extend(1.0))
}

/// Unit vectors completing `z` to a right-handed frame.
fn basis(z: DVec3) -> (DVec3, DVec3) {
    let a = if z.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let x = a.cross(z).normalize();
    (x, z.cross(x))
}

fn settings(x: &mut String, scene: &Scene) {
    let s = &scene.settings;
    let b = s.bounces;
    let _ = write!(
        x,
        "<integrator max_bounce=\"{b}\" max_diffuse_bounce=\"{b}\" max_glossy_bounce=\"{b}\" max_transmission_bounce=\"{b}\" transparent_max_bounce=\"{b}\""
    );
    if s.clamp > 0.0 {
        // rays clamps the largest component of indirect light, as Cycles does
        let _ = write!(x, " sample_clamp_indirect=\"{}\"", num(s.clamp));
    }
    x.push_str(" />\n");
    if s.exposure != 0.0 {
        let _ = writeln!(x, "<film exposure=\"{}\" />", num(2f64.powf(s.exposure)));
    }
}

fn camera(x: &mut String, scene: &Scene) {
    let c = &scene.camera;
    let s = &scene.settings;
    // Cycles' camera: x right, y up, looking down +z
    let f = zup((c.look_at - c.position).normalize());
    let up = zup(c.up);
    let right = f.cross(up).normalize();
    let up = right.cross(f);
    let m = frame(right, up, f, zup(c.position));
    // Cycles' fov spans the image's shorter side; rays' is vertical
    let half = (c.fov.to_radians() * 0.5).tan();
    let fov = if s.width >= s.height { c.fov.to_radians() } else { 2.0 * (half * s.width as f64 / s.height as f64).atan() };
    let _ = write!(
        x,
        "<transform matrix=\"{}\">\n  <camera type=\"perspective\" width=\"{}\" height=\"{}\" fov=\"{}\" nearclip=\"0.001\" farclip=\"1000000\"",
        matrix(m),
        s.width,
        s.height,
        num(fov)
    );
    if c.aperture > 0.0 {
        // both are the lens radius
        let _ = write!(x, " aperturesize=\"{}\" focaldistance=\"{}\"", num(c.aperture), num(c.focus_distance));
    }
    x.push_str(" />\n</transform>\n");
}

fn light(x: &mut String, l: &Light) {
    let (m, attrs) = match *l {
        Light::Point { position, color, power } => (
            frame(DVec3::X, DVec3::Y, DVec3::Z, zup(position)),
            format!("light_type=\"point\" strength=\"{}\" radius=\"0\"", v3(color * power)),
        ),
        Light::Sphere { center, radius, color, power } => (
            frame(DVec3::X, DVec3::Y, DVec3::Z, zup(center)),
            format!("light_type=\"point\" strength=\"{}\" radius=\"{}\" use_mis=\"true\"", v3(color * power), num(radius)),
        ),
        Light::Sun { direction, color, strength, angle } => {
            // Cycles' sun shines down −z: z points toward it
            let z = zup(direction).normalize();
            let (a, b) = basis(z);
            (
                frame(a, b, z, DVec3::ZERO),
                format!("light_type=\"sun\" strength=\"{}\" angle=\"{}\" use_mis=\"true\"", v3(color * strength), num(angle.to_radians())),
            )
        }
        Light::Rect { center, u, v, color, power } => {
            // area lights emit down −z, which must be u × v; x = u, y = −v
            let (ux, vy) = (zup(u).normalize(), -zup(v).normalize());
            (
                frame(ux, vy, ux.cross(vy), zup(center)),
                format!(
                    "light_type=\"area\" strength=\"{}\" sizeu=\"{}\" sizev=\"{}\" use_mis=\"true\"",
                    v3(color * power),
                    num(2.0 * u.length()),
                    num(2.0 * v.length())
                ),
            )
        }
        Light::Disk { center, normal, radius, color, power } => {
            let z = -zup(normal).normalize();
            let (a, b) = basis(z);
            let d = num(2.0 * radius);
            (
                frame(a, b, z, zup(center)),
                format!("light_type=\"area\" strength=\"{}\" sizeu=\"{d}\" sizev=\"{d}\" ellipse=\"true\" use_mis=\"true\"", v3(color * power)),
            )
        }
    };
    let _ = writeln!(x, "<transform matrix=\"{}\">\n  <light {attrs} />\n</transform>", matrix(m));
}

fn material(x: &mut String, name: &str, m: &Material) {
    let _ = writeln!(x, "<shader name=\"{name}\">");
    let mut base = String::new();
    // connections resolve as they are read: the bsdf's comes after it
    let mut link = None;
    match &m.color {
        ColorSource::Solid { color } => base = format!(" base_color=\"{}\"", v3(*color)),
        ColorSource::Checker { a, b, size } => {
            // Cycles' color1 is where floor(x)+floor(y)+floor(z) is odd;
            // ZUP keeps that parity
            x.push_str("  <geometry name=\"geo\" />\n");
            let _ = writeln!(
                x,
                "  <checker_texture name=\"checker\" color1=\"{}\" color2=\"{}\" scale=\"{}\" />",
                v3(*b),
                v3(*a),
                num(1.0 / size)
            );
            x.push_str("  <connect from=\"geo position\" to=\"checker vector\" />\n");
            link = Some("checker color");
        }
        ColorSource::Function { .. } => {
            // the colors, per corner, in the tangent attribute (see the top)
            x.push_str("  <attribute name=\"colors\" attribute=\"tangent\" />\n");
            link = Some("colors color");
        }
    }
    let _ = write!(
        x,
        "  <principled_bsdf name=\"bsdf\"{base} metallic=\"{}\" roughness=\"{}\" ior=\"{}\" transmission_weight=\"{}\"",
        num(m.metallic),
        num(m.roughness),
        num(m.ior),
        num(m.transmission)
    );
    if m.emission != DVec3::ZERO && m.emission_fn.is_none() {
        let _ = write!(x, " emission_color=\"{}\" emission_strength=\"1\"", v3(m.emission));
    }
    x.push_str(" />\n");
    if let Some(from) = link {
        let _ = writeln!(x, "  <connect from=\"{from}\" to=\"bsdf base_color\" />");
    }
    x.push_str("  <connect from=\"bsdf bsdf\" to=\"output surface\" />\n</shader>\n");
}

/// One mesh, placed by `t` and written in Cycles' world space.
fn mesh(x: &mut String, part: &MeshPart, t: DMat4, colors: Option<&ColorSource>) {
    let to_world = |p: &[f32; 3]| t.transform_point3(DVec3::from_array(p.map(|c| c as f64)));
    let lin = DMat3::from_mat4(t);
    let normal_m = lin.inverse().transpose();
    let flip = lin.determinant() < 0.0;
    x.push_str("<mesh P=\"");
    for p in &part.positions {
        let _ = write!(x, "{} ", v3(zup(to_world(p))));
    }
    let ntri = part.indices.len() / 3;
    x.push_str("\" nverts=\"");
    for _ in 0..ntri {
        x.push_str("3 ");
    }
    x.push_str("\" verts=\"");
    for &[i0, i1, i2] in part.indices.as_chunks::<3>().0 {
        let [a, b, c] = if flip { [i0, i2, i1] } else { [i0, i1, i2] };
        let _ = write!(x, "{a} {b} {c} ");
    }
    x.push('"');
    if has_normals(part) {
        x.push_str(" N=\"");
        for n in &part.normals {
            let n = zup((normal_m * DVec3::from_array(n.map(|c| c as f64))).normalize_or_zero());
            let _ = write!(x, "{} ", v3(n));
        }
        x.push('"');
    }
    if let Some(c) = colors {
        let cols: Vec<String> = part.positions.iter().map(|p| v3(c.at(to_world(p)))).collect();
        x.push_str(" tangent=\"");
        for &[i0, i1, i2] in part.indices.as_chunks::<3>().0 {
            let [a, b, c] = if flip { [i0, i2, i1] } else { [i0, i1, i2] };
            let _ = write!(x, "{} {} {} ", cols[a as usize], cols[b as usize], cols[c as usize]);
        }
        x.push('"');
    }
    x.push_str(" />\n");
}

fn background(x: &mut String, scene: &Scene, base: &Path, out: &Path, notes: &mut Vec<String>) -> Result<(), String> {
    x.push_str("<background>\n");
    match &scene.sky {
        Sky::Color { color } => {
            let _ = writeln!(x, "  <background_shader name=\"bg\" color=\"{}\" strength=\"1\" />", v3(*color));
        }
        Sky::Gradient { .. } => {
            let file = crate::usd::bake_gradient(scene, base, out)?;
            notes.push(format!("the gradient sky is baked to {}, which the scene refers to", file.display()));
            env(x, &relative(&file, out), 1.0, 0.0);
        }
        Sky::Hdri { path, strength, rotation } => env(x, &relative(&base.join(path), out), *strength, *rotation),
    }
    x.push_str("  <connect from=\"bg background\" to=\"output surface\" />\n</background>\n");
    Ok(())
}

/// A lat-long environment. With `ZUP`, Cycles' mapping is rays' own, and
/// rays' rotation (degrees, added to the azimuth) turns about −z.
fn env(x: &mut String, file: &str, strength: f64, rotation: f64) {
    let _ = writeln!(x, "  <environment_texture name=\"env\" filename=\"{}\" />", escape(file));
    if rotation != 0.0 {
        x.push_str("  <geometry name=\"dir\" />\n");
        let _ = writeln!(x, "  <vector_rotate name=\"turn\" rotate_type=\"z_axis\" angle=\"{}\" />", num(-rotation.to_radians()));
        x.push_str("  <connect from=\"dir position\" to=\"turn vector\" />\n  <connect from=\"turn vector\" to=\"env vector\" />\n");
    }
    let _ = writeln!(x, "  <background_shader name=\"bg\" strength=\"{}\" />", num(strength));
    x.push_str("  <connect from=\"env color\" to=\"bg color\" />\n");
}

/// `file` relative to `out`'s directory: Cycles joins the two, even when
/// `file` is absolute.
fn relative(file: &Path, out: &Path) -> String {
    let abs = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    let file = abs(file);
    let dir = abs(out.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new(".")));
    let (f, d): (Vec<_>, Vec<_>) = (file.components().collect(), dir.components().collect());
    let common = f.iter().zip(&d).take_while(|(a, b)| a == b).count();
    let mut rel = PathBuf::new();
    for _ in common..d.len() {
        rel.push("..");
    }
    for c in &f[common..] {
        rel.push(c);
    }
    rel.to_string_lossy().into_owned()
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;").replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn export_text(src: &str) -> String {
        let scene = crate::lang::compile(src).unwrap();
        let dir = std::env::temp_dir().join(format!("rays-cycles-xml-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join(format!("t{}.xml", src.len()));
        export(&scene, Path::new("."), &out).unwrap();
        std::fs::read_to_string(out).unwrap()
    }

    #[test]
    fn zup_is_a_rotation_taking_y_up_to_z_up() {
        assert!((ZUP.determinant() - 1.0).abs() < 1e-12);
        assert_eq!(zup(DVec3::Y), DVec3::Z);
        // rays' HDRI center (−Z) is Cycles' lat-long center (+X)
        assert_eq!(zup(-DVec3::Z), DVec3::X);
    }

    #[test]
    fn writes_every_placement_and_the_light_bodies() {
        let text = export_text(
            r#"
            camera { position <0, 1, 5>  look_at <0, 0.5, 0> }
            rect_light { center <0, 3, 0>  width 1  height 1  power 100 }
            sun { elevation 40  azimuth 30  strength 3 }
            let blade = mesh { vertices [<0,0,0>, <0.1,0,0>, <0,1,0>]  triangles [<0,1,2>] }
            for i in 0..3 { blade { translate <i, 0, 0> } }
            plane { material { color checker(#fff, #000, 1) } }
            "#,
        );
        // pugixml is lenient; check it is well-formed enough to count on
        assert_eq!(text.matches("<cycles>").count(), 1);
        assert!(text.contains("light_type=\"area\" strength=\"100 100 100\""), "{text}");
        assert!(text.contains("light_type=\"sun\" strength=\"3 3 3\""), "{text}");
        assert!(text.contains("<checker_texture"), "{text}");
        assert!(text.contains("visibility=\"1\""), "the rect light's body: {text}");
        // 3 blades + the plane + the light body
        assert_eq!(text.matches("<mesh ").count(), 5, "{text}");
    }

    #[test]
    fn function_colors_go_per_corner() {
        let text = export_text(
            r#"
            fn c(p) = mix(#000, #fff, p.x)
            mesh { vertices [<0,0,0>, <1,0,0>, <0,1,0>]  triangles [<0,1,2>]  material { color c } }
            "#,
        );
        let t = text.split("tangent=\"").nth(1).unwrap().split('"').next().unwrap();
        assert_eq!(t.split_whitespace().count(), 9, "3 corners × rgb: {t}");
        assert!(text.contains("attribute=\"tangent\""), "{text}");
    }

    #[test]
    fn relative_paths_climb_out() {
        let r = relative(Path::new("/a/b/sky.hdr"), Path::new("/a/c/d/scene.xml"));
        assert_eq!(r, "../../b/sky.hdr");
    }

    #[test]
    fn mirrored_mesh_flips_winding_and_emission_fn_not_solid_white() {
        let text = export_text(
            r#"
            fn glow(p) = select(p.x > 0, #fff, #000)
            let tri = mesh { vertices [<0,0,0>, <1,0,0>, <0,1,0>]  triangles [<0,1,2>] }
            tri { scale <-1, 1, 1>  material { emission glow  emission_strength 5 } }
            "#,
        );
        assert!(text.contains("verts=\"0 2 1 \""), "mirrored winding should flip: {text}");
        assert!(!text.contains("emission_color=\"5 5 5\""), "emission_fn must not export solid white: {text}");
    }
}
