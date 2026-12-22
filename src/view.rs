//! `rays view`: an interactive, approximate preview for checking modeling.
//! Meshes the scene (exact shapes → triangles via Manifold), shades it with
//! a rasterizer, and reloads whenever the scene file changes.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use glam::DVec3;
use three_d::*;

use crate::mesh::{mesh_scene, Detail};
use crate::scene::{ColorSource, Light as SceneLight, Scene, Sky};

fn linear_to_srgb8(c: DVec3, alpha: u8) -> Srgba {
    let f = |v: f64| {
        let v = v.clamp(0.0, 1.0);
        let s = if v <= 0.0031308 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0).round() as u8
    };
    Srgba::new(f(c.x), f(c.y), f(c.z), alpha)
}

fn v3(v: DVec3) -> Vec3 {
    vec3(v.x as f32, v.y as f32, v.z as f32)
}

/// Everything drawn for one version of the scene.
struct Built {
    models: Vec<Gm<Mesh, PhysicalMaterial>>,
    instanced: Vec<Gm<InstancedMesh, PhysicalMaterial>>,
    suns: Vec<DirectionalLight>,
    points: Vec<PointLight>,
    ambient: AmbientLight,
    background: DVec3,
    camera: crate::scene::Camera,
    triangles: usize,
}

fn build(context: &Context, scene: &Scene) -> Built {
    let detail = Detail::default();
    let parts = mesh_scene(scene, &detail);
    let mut models = Vec::new();
    let mut instanced = Vec::new();
    let mut casters = Vec::new(); // indices of models that cast shadows
    let mut instanced_casters = Vec::new();
    let mut triangles = 0;
    for part in &parts {
        if part.indices.is_empty() {
            continue;
        }
        triangles += part.indices.len() / 3 * part.instances.len().max(1);
        let mut cpu = CpuMesh {
            positions: Positions::F32(part.positions.iter().map(|p| vec3(p[0], p[1], p[2])).collect()),
            indices: Indices::U32(part.indices.clone()),
            normals: Some(part.normals.iter().map(|n| vec3(n[0], n[1], n[2])).collect()),
            ..Default::default()
        };
        let m = scene.preview_material(part.material);
        let mut instance_colors = None;
        let base = match &m.color {
            ColorSource::Solid { color } => *color,
            ColorSource::Checker { a, b, .. } => (*a + *b) * 0.5,
            ColorSource::Function { .. } if !part.instances.is_empty() => {
                // one color per instance, taken at its origin
                let at = |t: &glam::DMat4| linear_to_srgb8(m.color.at(t.w_axis.truncate()), 255);
                instance_colors = Some(part.instances.iter().map(at).collect());
                DVec3::ONE
            }
            ColorSource::Function { .. } => {
                // per-vertex colors show the pattern, at mesh resolution
                let colors = part.positions.iter().map(|p| {
                    let p = DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64);
                    linear_to_srgb8(m.color.at(p), 255)
                });
                cpu.colors = Some(colors.collect());
                DVec3::ONE
            }
        };
        let glass = (1.0 - m.metallic) * m.transmission > 0.5;
        let cpu_mat = CpuMaterial {
            albedo: linear_to_srgb8(base, if glass { 90 } else { 255 }),
            // Without an environment map, metals have nothing to reflect
            // and render black; show them as their tinted surface instead.
            metallic: (m.metallic as f32).min(0.3),
            roughness: (m.roughness as f32).max(0.35),
            emissive: linear_to_srgb8(if m.emission_fn.is_some() { DVec3::ZERO } else { m.emission }, 255),
            ..Default::default()
        };
        let mut material = if glass {
            PhysicalMaterial::new_transparent(context, &cpu_mat)
        } else {
            PhysicalMaterial::new_opaque(context, &cpu_mat)
        };
        if !part.instances.is_empty() {
            // meshes may be open (a blade of grass): show both sides
            material.render_states.cull = Cull::None;
            let f = |t: &glam::DMat4| Mat4::from_cols(
                t.x_axis.as_vec4().to_array().into(),
                t.y_axis.as_vec4().to_array().into(),
                t.z_axis.as_vec4().to_array().into(),
                t.w_axis.as_vec4().to_array().into(),
            );
            let instances = Instances { transformations: part.instances.iter().map(f).collect(), texture_transformations: None, colors: instance_colors };
            if !glass {
                instanced_casters.push(instanced.len());
            }
            instanced.push(Gm::new(InstancedMesh::new(context, &instances, &cpu), material));
            continue;
        }
        // The stand-in for an infinite plane is huge; it would blur every
        // shadow map, so it only receives shadows.
        let big = part
            .positions
            .iter()
            .any(|p| p[0].abs().max(p[2].abs()) as f64 > detail.plane_extent * 0.9);
        if !big && !glass {
            casters.push(models.len());
        }
        models.push(Gm::new(Mesh::new(context, &cpu), material));
    }

    let mut suns = Vec::new();
    let mut points = Vec::new();
    for l in &scene.lights {
        match *l {
            SceneLight::Sun { direction, color, strength, .. } => {
                let mut sun = DirectionalLight::new(context, strength as f32, linear_to_srgb8(color, 255), v3(-direction));
                let caster_models: Vec<&dyn Geometry> = casters
                    .iter()
                    .map(|&i| &models[i].geometry as &dyn Geometry)
                    .chain(instanced_casters.iter().map(|&i| &instanced[i].geometry as &dyn Geometry))
                    .collect();
                if !caster_models.is_empty() {
                    if let Err(e) = sun.generate_shadow_map(2048, caster_models.iter().copied()) {
                        eprintln!("warning: no sun shadows: {e}");
                    }
                }
                suns.push(sun);
            }
            SceneLight::Point { position, color, power }
            | SceneLight::Sphere { center: position, color, power, .. }
            | SceneLight::Rect { center: position, color, power, .. }
            | SceneLight::Disk { center: position, color, power, .. } => {
                points.push(PointLight::new(
                    context,
                    (power / (4.0 * std::f64::consts::PI)) as f32,
                    linear_to_srgb8(color, 255),
                    v3(position),
                    Attenuation { constant: 0.0, linear: 0.0, quadratic: 1.0 },
                ));
            }
        }
    }

    // Approximate sky lighting as a flat ambient term.
    let (sky, background) = match &scene.sky {
        Sky::Color { color } => (*color, *color),
        Sky::Gradient { zenith, horizon, ground } => ((*zenith + *horizon * 2.0 + *ground) / 4.0, *horizon),
        Sky::Hdri { strength, .. } => (DVec3::splat(0.5 * strength), DVec3::splat(0.5)),
    };
    let intensity = sky.max_element().max(1e-6);
    let ambient = AmbientLight::new(context, intensity as f32, linear_to_srgb8(sky / intensity, 255));

    Built { models, instanced, suns, points, ambient, background, camera: scene.camera.clone(), triangles }
}

fn load(path: &Path) -> Result<Scene, String> {
    let src = std::fs::read_to_string(path).map_err(|e| format!("can't read {}: {e}", path.display()))?;
    let scene = crate::lang::compile_in(&src, path.parent().unwrap_or(Path::new("."))).map_err(|e| e.render(&path.display().to_string(), &src))?;
    crate::displace::bake(scene)
}

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn set_camera(camera: &mut Camera, control: &mut OrbitControl, c: &crate::scene::Camera) {
    camera.set_view(v3(c.position), v3(c.look_at), v3(c.up));
    camera.set_perspective_projection(degrees(c.fov as f32), 0.01, 2000.0);
    *control = OrbitControl::new(v3(c.look_at), 0.05, 2000.0);
}

/// Open the viewer. With `screenshot`, render one frame to that PNG and exit.
pub fn run(path: PathBuf, screenshot: Option<PathBuf>) -> Result<(), String> {
    let window = Window::new(WindowSettings {
        title: format!("rays view — {}", path.display()),
        max_size: Some((1280, 800)),
        ..Default::default()
    })
    .map_err(|e| format!("can't open a window: {e}"))?;
    let context = window.gl();

    eprintln!("rays view: drag to orbit, scroll to zoom. Keys: R reset camera, C print camera block. Edits to the file reload automatically.");

    let empty = || Scene {
        settings: Default::default(),
        camera: Default::default(),
        sky: Default::default(),
        lights: vec![],
        materials: vec![],
        meshes: vec![],
        objects: vec![],
    };
    let mut built = match load(&path) {
        Ok(scene) => build(&context, &scene),
        Err(e) if screenshot.is_some() => return Err(e),
        Err(e) => {
            eprint!("{e}");
            build(&context, &empty())
        }
    };
    eprintln!("loaded: {} triangles", built.triangles);

    let c = &built.camera;
    let mut camera = Camera::new_perspective(
        window.viewport(),
        v3(c.position),
        v3(c.look_at),
        v3(c.up),
        degrees(c.fov as f32),
        0.01,
        2000.0,
    );
    let mut control = OrbitControl::new(v3(c.look_at), 0.05, 2000.0);
    let mut last_mtime = mtime(&path);
    let mut last_check = Instant::now();
    let mut frames = 0u32;

    let save_err = std::rc::Rc::new(std::cell::RefCell::new(None::<String>));
    let save_err_loop = save_err.clone();
    window.render_loop(move |mut frame| {
        // reload on change
        if last_check.elapsed() > Duration::from_millis(250) {
            last_check = Instant::now();
            let m = mtime(&path);
            if m != last_mtime {
                last_mtime = m;
                let t = Instant::now();
                match load(&path) {
                    Ok(scene) => {
                        let camera_changed = scene.camera.position != built.camera.position
                            || scene.camera.look_at != built.camera.look_at
                            || scene.camera.up != built.camera.up
                            || scene.camera.fov != built.camera.fov;
                        built = build(&context, &scene);
                        if camera_changed {
                            set_camera(&mut camera, &mut control, &built.camera);
                        }
                        eprintln!("reloaded: {} triangles in {:.0} ms", built.triangles, t.elapsed().as_secs_f64() * 1000.0);
                    }
                    Err(e) => eprintln!("{e}(keeping the last good scene)"),
                }
            }
        }

        for ev in frame.events.iter() {
            if let Event::KeyPress { kind, handled: false, .. } = ev {
                match kind {
                    Key::R => set_camera(&mut camera, &mut control, &built.camera),
                    Key::C => {
                        let (p, t) = (camera.position(), camera.target());
                        println!(
                            "camera {{ position <{:.3}, {:.3}, {:.3}>  look_at <{:.3}, {:.3}, {:.3}>  fov {} }}",
                            p.x, p.y, p.z, t.x, t.y, t.z, built.camera.fov
                        );
                    }
                    _ => {}
                }
            }
        }

        camera.set_viewport(frame.viewport);
        control.handle_events(&mut camera, &mut frame.events);

        let mut lights: Vec<&dyn Light> = vec![&built.ambient];
        lights.extend(built.suns.iter().map(|l| l as &dyn Light));
        lights.extend(built.points.iter().map(|l| l as &dyn Light));
        let bg = linear_to_srgb8(built.background, 255);
        frame
            .screen()
            .clear(ClearState::color_and_depth(
                bg.r as f32 / 255.0,
                bg.g as f32 / 255.0,
                bg.b as f32 / 255.0,
                1.0,
                1.0,
            ))
            .render(
                &camera,
                built.models.iter().map(|m| m as &dyn Object).chain(built.instanced.iter().map(|m| m as &dyn Object)),
                &lights,
            );

        frames += 1;
        if let Some(out) = &screenshot {
            // a couple of frames in, so the window has its final size
            if frames >= 3 {
                let (w, h) = (frame.viewport.width, frame.viewport.height);
                let px: Vec<[u8; 4]> = frame.screen().read_color();
                let mut rgb = Vec::with_capacity((w * h * 3) as usize);
                for y in 0..h {
                    for x in 0..w {
                        let p = px[(y * w + x) as usize];
                        rgb.extend([p[0], p[1], p[2]]);
                    }
                }
                match image::save_buffer(out, &rgb, w, h, image::ExtendedColorType::Rgb8) {
                    Ok(()) => println!("wrote {} ({w}x{h})", out.display()),
                    Err(e) => *save_err_loop.borrow_mut() = Some(format!("can't write {}: {e}", out.display())),
                }
                return FrameOutput { exit: true, ..Default::default() };
            }
        }
        FrameOutput::default()
    });
    if let Some(e) = save_err.borrow_mut().take() {
        return Err(e);
    }
    Ok(())
}
