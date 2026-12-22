//! GPU path tracer on wgpu hardware ray queries (Vulkan ray tracing).
//!
//! The scene is meshed (`mesh::mesh_scene`, the viewer's Manifold path)
//! and traced as triangles: wgpu only builds triangle acceleration
//! structures, so curved shapes are approximated, unlike the CPU renderer's
//! exact intersections. Shading (`trace.wgsl`) is a port of the CPU
//! integrator in f32; runtime functions run in an interpreter (`funcgen`).
//! Each pass takes one sample per pixel; there is no adaptive sampling.

mod funcgen;

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use wgpu::util::DeviceExt;

use crate::mesh::{mesh_scene, Detail};
use crate::render::sky::Env;
use crate::render::Image;
use crate::scene::{ColorSource, Light, Node, Scene};

const SHADER: &str = include_str!("trace.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniforms {
    cam_pos: [f32; 4],
    cam_u: [f32; 4],
    cam_v: [f32; 4],
    cam_w: [f32; 4],
    sky_a: [f32; 4],
    sky_b: [f32; 4],
    sky_c: [f32; 4],
    width: u32,
    height: u32,
    sample: u32,
    bounces: u32,
    sky_kind: u32,
    hdri_w: u32,
    hdri_h: u32,
    num_lights: u32,
    clamp_max: f32,
    seed: u32,
    /// Where the program buffer's texture table starts.
    tex_table: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuVertex {
    p: [f32; 4],
    n: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPart {
    vertex_offset: u32,
    index_offset: u32,
    material: u32,
    light: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMaterial {
    a: [f32; 4],
    b: [f32; 4],
    emission: [f32; 4],
    params: [f32; 4],
    kind: u32,
    func: u32,
    /// 1 + index of the bump function, or 0 for none.
    bump: u32,
    /// 1 + index of the roughness function, or 0 for none.
    rough: u32,
    /// The same for metallic, transmission and the emission color.
    metal: u32,
    trans: u32,
    emit: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuLight {
    kind: u32,
    _pad: [u32; 3],
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    color: [f32; 4],
    rad: [f32; 4],
}

const NO_LIGHT: u32 = u32::MAX;
const MASK_SOLID: u8 = 1;
const MASK_LIGHT: u8 = 2;

fn v4(v: DVec3, w: f64) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, w as f32]
}

/// Row-major 3×4, as acceleration-structure instances want.
fn affine_rows(m: &DMat4) -> [f32; 12] {
    let c = m.to_cols_array_2d();
    let mut out = [0f32; 12];
    for r in 0..3 {
        for k in 0..4 {
            out[r * 4 + k] = c[k][r] as f32;
        }
    }
    out
}

fn material<'s>(m: &'s crate::scene::Material, funcs: &mut Vec<&'s crate::func::Func>) -> GpuMaterial {
    let mut g = GpuMaterial {
        a: [0.0; 4],
        b: [0.0; 4],
        emission: v4(m.emission, 0.0),
        params: [m.metallic as f32, m.roughness as f32, m.transmission as f32, m.ior as f32],
        kind: 0,
        func: 0,
        bump: 0,
        rough: 0,
        metal: 0,
        trans: 0,
        emit: 0,
        _pad: 0,
    };
    if let Some(l) = &m.layer {
        // see `shading_material` in trace.wgsl
        g.kind = 3;
        g.a = [l.amount as f32, 0.0, 0.0, 0.0];
        g.bump = l.base as u32;
        g.rough = l.top as u32;
        if let Some(f) = &l.amount_fn {
            funcs.push(f);
            g.func = funcs.len() as u32;
        }
        return g;
    }
    match &m.color {
        ColorSource::Solid { color } => g.a = v4(*color, 1.0),
        ColorSource::Checker { a, b, size } => {
            g.kind = 1;
            g.a = v4(*a, *size);
            g.b = v4(*b, 0.0);
        }
        ColorSource::Function { func } => {
            g.kind = 2;
            g.func = funcs.len() as u32;
            funcs.push(func);
        }
    }
    if let Some(f) = &m.bump {
        funcs.push(f);
        g.bump = funcs.len() as u32;
    }
    for (slot, f) in [
        (&mut g.rough, &m.roughness_fn),
        (&mut g.metal, &m.metallic_fn),
        (&mut g.trans, &m.transmission_fn),
        (&mut g.emit, &m.emission_fn),
    ] {
        if let Some(f) = f {
            funcs.push(f);
            *slot = funcs.len() as u32;
        }
    }
    g
}

fn light(l: &Light) -> GpuLight {
    let mut g = GpuLight { kind: 0, _pad: [0; 3], a: [0.0; 4], b: [0.0; 4], c: [0.0; 4], color: [0.0; 4], rad: v4(l.radiance(), 0.0) };
    match *l {
        Light::Point { position, color, power } => {
            g.kind = 0;
            g.a = v4(position, 0.0);
            g.color = v4(color, power);
        }
        Light::Sun { direction, color, strength, angle } => {
            g.kind = 1;
            g.a = v4(direction.normalize(), 0.0);
            // cos of the half-angle and 1 - that (stably), in f64: see `uniform_cone`
            let half = (angle * 0.5).to_radians();
            let one_minus = if half < 1e-6 { 0.0 } else { 2.0 * (half / 2.0).sin().powi(2) };
            g.b = [strength as f32, half.cos() as f32, one_minus as f32, 0.0];
            g.color = v4(color, 0.0);
        }
        Light::Sphere { center, radius, color, power } => {
            g.kind = 2;
            g.a = v4(center, 0.0);
            g.b = [radius as f32, 0.0, 0.0, 0.0];
            g.color = v4(color, power);
        }
        Light::Rect { center, u, v, color, power } => {
            g.kind = 3;
            g.a = v4(center, 0.0);
            g.b = v4(u, 0.0);
            g.c = v4(v, 0.0);
            g.color = v4(color, power);
        }
        Light::Disk { center, normal, radius, color, power } => {
            g.kind = 4;
            g.a = v4(center, 0.0);
            g.b = v4(normal.normalize(), 0.0);
            g.c = [radius as f32, 0.0, 0.0, 0.0];
            g.color = v4(color, power);
        }
    }
    g
}

/// Open a device on `adapter` that [`GpuRenderer::with_device`] can trace
/// on: it needs hardware ray queries.
pub fn open_device(adapter: &wgpu::Adapter, label: &str) -> Result<(wgpu::Device, wgpu::Queue), String> {
    let info = adapter.get_info();
    if !adapter.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
        return Err(format!("{} ({:?}) has no hardware ray tracing (ray queries)", info.name, info.backend));
    }
    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some(label),
        required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY,
        required_limits: adapter.limits(),
        // SAFETY: ray queries are only used as wgpu's own tests do.
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        ..Default::default()
    }))
    .map_err(|e| format!("can't open {}: {e}", info.name))
}

pub struct GpuRenderer<'a> {
    scene: &'a Scene,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    uniforms: Uniforms,
    uniform_buf: wgpu::Buffer,
    accum: wgpu::Buffer,
    adapter_name: String,
    /// Kept alive while the bind group uses it.
    _tlas: wgpu::Tlas,
    _blases: Vec<wgpu::Blas>,
    pub triangles: usize,
}

impl<'a> GpuRenderer<'a> {
    pub fn new(scene: &'a Scene, base_dir: &Path) -> Result<GpuRenderer<'a>, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU found: {e}"))?;
        let (device, queue) = open_device(&adapter, "rays")?;
        GpuRenderer::with_device(device, queue, adapter.get_info().name, scene, base_dir)
    }

    /// Render on a device the caller opened with [`open_device`], e.g. one it
    /// draws with too: making a device per render is slow, and Vulkan
    /// instances made on one thread while another uses its own can crash in
    /// the loader.
    pub fn with_device(
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_name: String,
        scene: &'a Scene,
        base_dir: &Path,
    ) -> Result<GpuRenderer<'a>, String> {
        crate::displace::require_baked(scene)?;
        if !device.features().contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) {
            return Err(format!("{adapter_name}: the device was opened without ray queries"));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);

        // ---- geometry: every part's triangles, one BLAS per part
        let detail = Detail { segments: 128, plane_extent: 5000.0 };
        let parts = mesh_scene(scene, &detail);
        let mut verts: Vec<GpuVertex> = Vec::new();
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        let mut gparts: Vec<GpuPart> = Vec::new();
        for p in &parts {
            let light = match scene.objects.get(p.object) {
                Some(Node::Primitive { light: Some(l), .. }) => *l as u32,
                _ => NO_LIGHT,
            };
            gparts.push(GpuPart { vertex_offset: verts.len() as u32, index_offset: indices.len() as u32, material: p.material as u32, light });
            for (pos, n) in p.positions.iter().zip(&p.normals) {
                verts.push(GpuVertex { p: [pos[0], pos[1], pos[2], 0.0], n: [n[0], n[1], n[2], 0.0] });
                positions.push(*pos);
            }
            indices.extend_from_slice(&p.indices);
        }
        let triangles = indices.len() / 3;
        if verts.is_empty() {
            // an empty scene still needs non-empty buffers
            verts.push(GpuVertex::zeroed());
            positions.push([0.0; 3]);
            indices.extend([0, 0, 0]);
        }
        let storage = |label: &str, contents: &[u8], extra: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE | extra })
        };
        let vertex_buf = storage("vertices", bytemuck::cast_slice(&verts), wgpu::BufferUsages::empty());
        let pos_buf = storage("positions", bytemuck::cast_slice(&positions), wgpu::BufferUsages::BLAS_INPUT);
        let index_buf = storage("indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::BLAS_INPUT);

        let mut sizes = Vec::new();
        for p in &parts {
            sizes.push(wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: p.positions.len() as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(p.indices.len() as u32),
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            });
        }
        let blases: Vec<wgpu::Blas> = sizes
            .iter()
            .map(|s| {
                device.create_blas(
                    &wgpu::CreateBlasDescriptor {
                        label: None,
                        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                    },
                    wgpu::BlasGeometrySizeDescriptors::Triangles { descriptors: vec![s.clone()] },
                )
            })
            .collect();

        let placements: usize = parts.iter().map(|p| p.instances.len().max(1)).sum();
        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("scene"),
            max_instances: placements.max(1) as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut k = 0;
        for (i, p) in parts.iter().enumerate() {
            let mask = if gparts[i].light == NO_LIGHT { MASK_SOLID } else { MASK_LIGHT };
            let identity = [DMat4::IDENTITY];
            let xforms: &[DMat4] = if p.instances.is_empty() { &identity } else { &p.instances };
            for m in xforms {
                tlas[k] = Some(wgpu::TlasInstance::new(&blases[i], affine_rows(m), i as u32, mask));
                k += 1;
            }
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        let entries: Vec<wgpu::BlasBuildEntry> = parts
            .iter()
            .enumerate()
            .map(|(i, _)| wgpu::BlasBuildEntry {
                blas: &blases[i],
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
                    size: &sizes[i],
                    vertex_buffer: &pos_buf,
                    first_vertex: gparts[i].vertex_offset,
                    vertex_stride: 12,
                    index_buffer: Some(&index_buf),
                    first_index: Some(gparts[i].index_offset),
                    transform_buffer: None,
                    transform_buffer_offset: None,
                }]),
            })
            .collect();
        encoder.build_acceleration_structures(entries.iter(), std::iter::once(&tlas));
        queue.submit([encoder.finish()]);

        // ---- materials, color functions, lights, sky
        let mut funcs = Vec::new();
        let mats: Vec<GpuMaterial> = scene.materials.iter().map(|m| material(m, &mut funcs)).collect();
        let mats = if mats.is_empty() { vec![GpuMaterial::zeroed()] } else { mats };
        let lights: Vec<GpuLight> = scene.lights.iter().map(light).collect();
        let lights_data = if lights.is_empty() { vec![GpuLight::zeroed()] } else { lights };

        let s = &scene.settings;
        let c = &scene.camera;
        let w = (c.position - c.look_at).normalize();
        let uu = c.up.cross(w).normalize();
        let vv = w.cross(uu);
        let half_h = (c.fov.to_radians() * 0.5).tan();
        let half_w = half_h * s.width as f64 / s.height as f64;
        let mut uniforms = Uniforms {
            cam_pos: v4(c.position, c.aperture),
            cam_u: v4(uu, half_w),
            cam_v: v4(vv, half_h),
            cam_w: v4(w, c.focus_distance),
            sky_a: [0.0; 4],
            sky_b: [0.0; 4],
            sky_c: [0.0; 4],
            width: s.width,
            height: s.height,
            sample: 0,
            bounces: s.bounces,
            sky_kind: 0,
            hdri_w: 1,
            hdri_h: 1,
            num_lights: scene.lights.len() as u32,
            clamp_max: s.clamp as f32,
            seed: s.seed,
            tex_table: 0,
            _pad: 0,
        };
        let mut hdri = vec![0f32; 3];
        match Env::new(&scene.sky, base_dir)? {
            Env::Color(c) => uniforms.sky_a = v4(c, 0.0),
            Env::Gradient { zenith, horizon, ground } => {
                uniforms.sky_kind = 1;
                uniforms.sky_a = v4(zenith, 0.0);
                uniforms.sky_b = v4(horizon, 0.0);
                uniforms.sky_c = v4(ground, 0.0);
            }
            Env::Hdri { data, w, h, strength, rotation } => {
                uniforms.sky_kind = 2;
                uniforms.sky_a[3] = strength as f32;
                uniforms.sky_b[3] = rotation as f32;
                uniforms.hdri_w = w as u32;
                uniforms.hdri_h = h as u32;
                hdri = data;
            }
        }

        let (prog, tex_table) = funcgen::program(&funcs)?;
        uniforms.tex_table = tex_table;
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let part_buf = storage("parts", bytemuck::cast_slice(&gparts.iter().copied().chain(std::iter::once(GpuPart::zeroed())).collect::<Vec<_>>()), wgpu::BufferUsages::empty());
        let mat_buf = storage("materials", bytemuck::cast_slice(&mats), wgpu::BufferUsages::empty());
        let light_buf = storage("lights", bytemuck::cast_slice(&lights_data), wgpu::BufferUsages::empty());
        let hdri_buf = storage("hdri", bytemuck::cast_slice(&hdri), wgpu::BufferUsages::empty());
        let pixels = s.width as u64 * s.height as u64;
        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: pixels * 3 * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let prog_buf = storage("functions", bytemuck::cast_slice(&prog), wgpu::BufferUsages::empty());
        let source = format!("{SHADER}\nconst MAX_LAYER_DEPTH: u32 = {}u;\n{}", crate::scene::MAX_LAYER_DEPTH, funcgen::interpreter());
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("trace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("trace"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::AccelerationStructure(&tlas) },
                wgpu::BindGroupEntry { binding: 2, resource: vertex_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: index_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: part_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: mat_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: hdri_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: prog_buf.as_entire_binding() },
            ],
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU setup failed: {e}"));
        }

        Ok(GpuRenderer {
            scene,
            device,
            queue,
            pipeline,
            bind_group,
            uniforms,
            uniform_buf,
            accum,
            adapter_name,
            _tlas: tlas,
            _blases: blases,
            triangles,
        })
    }

    /// The GPU's name, e.g. for logs.
    pub fn device_name(&self) -> &str {
        &self.adapter_name
    }

    /// Render `settings.samples` passes, calling `progress(done, total)`
    /// now and then.
    pub fn render(&mut self, progress: impl Fn(usize, usize)) -> Result<Image, String> {
        let on_update = |done: u32, total: u32, _: Option<Vec<DVec3>>| progress(done as usize, total as usize);
        Ok(self.render_live(on_update, false, &AtomicBool::new(false))?.expect("not cancelled"))
    }

    /// Render, calling `on_update(passes done, total, image)` as passes
    /// finish. With `previews`, about four times a second the image so far
    /// (linear, averaged over the passes done) comes along. Returns None if
    /// `cancel` was set before the end.
    pub fn render_live(
        &mut self,
        mut on_update: impl FnMut(u32, u32, Option<Vec<DVec3>>),
        previews: bool,
        cancel: &AtomicBool,
    ) -> Result<Option<Image>, String> {
        let (w, h) = (self.scene.settings.width, self.scene.settings.height);
        let total = self.scene.settings.samples.max(1);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut clear = self.device.create_command_encoder(&Default::default());
        clear.clear_buffer(&self.accum, 0, None);
        self.queue.submit([clear.finish()]);
        let mut shown = Instant::now();
        for i in 0..total {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            self.uniforms.sample = i;
            self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&self.uniforms));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
            }
            self.queue.submit([encoder.finish()]);
            // wait now and then, so progress is real and the queue stays short
            let done = i + 1;
            if done % 4 == 0 || done == total {
                self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU: {e}"))?;
                let image = if previews && done < total && shown.elapsed().as_secs_f64() > 0.25 {
                    shown = Instant::now();
                    Some(self.read(1)?.pixels)
                } else {
                    None
                };
                on_update(done, total, image);
            }
        }
        let img = self.read(3)?;
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(format!("GPU render failed: {e}"));
        }
        Ok(Some(img))
    }

    /// Read the sums back as an image: color only (`planes` 1) or with the
    /// denoiser guides too (3).
    fn read(&self, planes: u64) -> Result<Image, String> {
        let (w, h) = (self.scene.settings.width, self.scene.settings.height);
        let n = (w * h) as usize;
        let size = n as u64 * 16 * planes;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.accum, 0, &readback, 0, size);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| format!("GPU: {e}"))?;
        rx.recv().map_err(|_| "GPU readback cancelled".to_string())?.map_err(|e| format!("GPU map failed: {e}"))?;
        let data = readback.slice(..).get_mapped_range();
        let sums: &[[f32; 4]] = bytemuck::cast_slice(&data);
        // samples whose radiance wasn't finite were dropped; average the rest
        let pixels: Vec<DVec3> = sums[..n]
            .iter()
            .map(|v| if v[3] > 0.0 { DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64) / v[3] as f64 } else { DVec3::ZERO })
            .collect();
        let passes = self.uniforms.sample as f64 + 1.0;
        let plane = |k: usize| -> Vec<DVec3> {
            if (k as u64) < planes {
                sums[k * n..(k + 1) * n].iter().map(|v| DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64) / passes).collect()
            } else {
                Vec::new()
            }
        };
        Ok(Image { width: w, height: h, avg_samples: passes, albedo: plane(1), normal: plane(2), pixels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU's mean color agrees with the CPU renderer's on a scene with
    /// every light type, a checker floor, glass and a color function.
    /// Without a GPU with ray queries the tests skip themselves; any other
    /// setup error (an invalid shader, say) fails them.
    fn skip(e: String) {
        assert!(e.starts_with("no GPU found") || e.contains("has no hardware ray tracing"), "GPU setup failed: {e}");
        eprintln!("skipped: {e}");
    }

    /// Skipped where there is no GPU with ray queries.
    #[test]
    fn matches_the_cpu_renderer() {
        let src = r#"
            settings { width 96 height 64 samples 256 }
            camera { position <0, 1.2, 4>  look_at <0, 0.4, 0>  fov 45 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sun { elevation 40  azimuth -35  strength 2  angle 2 }
            point_light { position <-2, 3, 2>  power 300 }
            sphere_light { center <2, 2, 1>  radius 0.2  power 200 }
            rect_light { center <0, 2.5, 0>  width 1  height 1  power 100 }
            plane { material { color checker(#d8d8d8, #8a8a8a, 0.5) } }
            fn stripes(p) = mix(#ff0000, #0000ff, 0.5 + 0.5 * sin(p.x * 9 + 3 * noise(p * 2)))
            sphere { center <-0.8, 0.5, 0>  radius 0.5  material { color stripes } }
            sphere { center <0.6, 0.5, 0.3>  radius 0.5  material { transmission 1  roughness 0 } }
            box { min <0.2, 0, -1>  max <1.2, 0.6, -0.4>  material { metallic 1  roughness 0.3  color #d4af37 } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let mean = |img: &Image| img.pixels.iter().copied().sum::<DVec3>() / img.pixels.len() as f64;
        let (mg, mc) = (mean(&g), mean(&c));
        for k in 0..3 {
            assert!((mg[k] / mc[k] - 1.0).abs() < 0.03, "GPU {mg:?} vs CPU {mc:?}");
        }
    }

    /// A roughness function: stripes of mirror and matte metal reflecting
    /// a bright light, compared block by block (8×8 pixel means).
    #[test]
    fn roughness_function_matches_the_cpu() {
        let src = r#"
            settings { width 96 height 64 samples 256  denoise false }
            camera { position <0, 1.5, 3>  look_at <0, 0, 0>  fov 50 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sphere_light { center <0, 1.5, -2>  radius 0.3  power 2000 }
            fn polish(p) = 0.5 + 0.6 * sin(p.x * 6 + 2 * noise(p * 3))
            plane { material { metallic 1  color #d0d0d0  roughness polish } }
            sphere { center <0.8, 0.4, -0.5>  radius 0.4  material { color #c03020 } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let err = block_error(&g, &c);
        eprintln!("roughness blocks differ by {:.2}%", 100.0 * err);
        assert!(err < 0.05, "GPU and CPU differ by {:.1}% over 8×8 blocks", 100.0 * err);
    }

    /// Metallic, transmission and emission from functions: stripes of
    /// metal and dielectric, a half-clear sphere and a patterned glow.
    #[test]
    fn property_functions_match_the_cpu() {
        let src = r#"
            settings { width 96 height 64 samples 256  denoise false }
            camera { position <0, 1.5, 3>  look_at <0, 0.3, 0>  fov 50 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sun { elevation 35  azimuth -30  strength 3 }
            fn stripes(p) = step(0, sin(p.x * 6 + 2 * noise(p * 3)))
            fn half(p) = step(0.4, p.y)
            fn glow(p) = mix(#000000, #ffaa44, step(0.5, (p.z * 3) % 1))
            plane { material { color #c0a080  metallic stripes  roughness 0.3 } }
            sphere { center <-0.6, 0.4, 0>  radius 0.4  material { transmission half  roughness 0 } }
            box { min <0.3, 0, -0.6>  max <0.9, 0.6, 0.4>  material { color #222222  emission glow  emission_strength 3 } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let err = block_error(&g, &c);
        eprintln!("property blocks differ by {:.2}%", 100.0 * err);
        assert!(err < 0.05, "GPU and CPU differ by {:.1}% over 8×8 blocks", 100.0 * err);
    }

    /// Layered materials, one nested and one with a fixed amount.
    #[test]
    fn layered_materials_match_the_cpu() {
        let src = r#"
            settings { width 96 height 64 samples 256  denoise false }
            camera { position <0, 1.4, -3.4>  look_at <0, 0.5, 0>  fov 45 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sun { elevation 35  azimuth -40  strength 3.5 }
            plane { material { color #777066  roughness 0.9 } }
            let paint = material { color #2f5d8c  roughness 0.35 }
            let rust = material { color #7a3a18  roughness 0.9 }
            fn peel(p) = smoothstep(0.05, 0.12, fbm(p * 3, 5) + 0.25 - p.y * 0.4)
            box { min <-1.4, 0, -0.4>  max <-0.4, 1, 0.4>  material { base paint  top rust  amount peel } }
            fn on_top(p) = smoothstep(0.55, 0.75, p.y)
            sphere { center <0.3, 0.5, 0>  radius 0.5  material { base material { base white  top gold  amount 0.5 }  top rubber  amount on_top } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let err = block_error(&g, &c);
        eprintln!("layered blocks differ by {:.2}%", 100.0 * err);
        assert!(err < 0.05, "GPU and CPU differ by {:.1}% over 8×8 blocks", 100.0 * err);
    }

    /// Cell patterns: tiles from `cell`, cobbles from Worley.
    #[test]
    fn cell_patterns_match_the_cpu() {
        let src = r#"
            settings { width 96 height 64 samples 256  denoise false }
            camera { position <0, 1.6, -3.2>  look_at <0, 0.2, 0.5>  fov 50 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sun { elevation 25  azimuth -60  strength 3.5 }
            fn q(p) = <p.x, 0, p.z> * 4
            fn cobble_c(p) = mix(mix(#5e5a55, #e5ddd0, worley_id(q(p))), #3a3632, 1 - smoothstep(0, 0.06, worley_edge(q(p))))
            box { min <-3, -0.1, -2>  max <0.2, 0, 4>  material { color cobble_c  roughness 0.8 } }
            fn tile(p) = mix(#b04a2a, #e0a070, cell(<p.x, 0, p.z> * 2))
            box { min <0.2, -0.1, -2>  max <3, 0, 4>  material { color tile  roughness 0.5 } }
            fn w(p) = mix(#202840, #a0c0ff, worley(p * 6))
            sphere { center <0.9, 0.4, 0.6>  radius 0.4  material { color w } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let err = block_error(&g, &c);
        eprintln!("cell pattern blocks differ by {:.2}%", 100.0 * err);
        assert!(err < 0.05, "GPU and CPU differ by {:.1}% over 8×8 blocks", 100.0 * err);
    }

    /// An image as a color and as bump, read on the GPU from the program
    /// buffer as the CPU reads it.
    #[test]
    fn images_match_the_cpu() {
        let dir = std::env::temp_dir().join(format!("rays-gpu-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = image::RgbaImage::from_fn(16, 8, |x, y| image::Rgba([(x * 16) as u8, (y * 32) as u8, if x < 4 && y < 3 { 255 } else { 40 }, (x * y * 2) as u8]));
        img.save(dir.join("t.png")).unwrap();
        let src = r#"
            settings { width 96 height 64 samples 256  denoise false }
            camera { position <0, 3, -2>  look_at <0, 0, 0.3>  fov 50 }
            sky { zenith #4d6f9e  horizon #dfe7ef  ground #3a3530 }
            sun { elevation 35  azimuth -60  strength 3 }
            fn pic(p) = image("t.png", p.x / 4 + 0.5, p.z / 2 + 0.5)
            fn h(p) = 0.02 * image_alpha("t.png", p.x / 2, p.z / 2)
            box { min <-2, -0.1, -1>  max <2, 0, 1>  material { color pic  roughness 0.6  bump h } }
        "#;
        let scene = crate::lang::compile_in(src, &dir).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        std::fs::remove_dir_all(&dir).ok();
        let err = block_error(&g, &c);
        eprintln!("image blocks differ by {:.2}%", 100.0 * err);
        assert!(err < 0.05, "GPU and CPU differ by {:.1}% over 8×8 blocks", 100.0 * err);
    }

    /// Mean absolute difference of 8×8-pixel block means, relative to the
    /// CPU image's total.
    fn block_error(g: &Image, c: &Image) -> f64 {
        let block = |img: &Image, bx: usize, by: usize| {
            let mut sum = DVec3::ZERO;
            for y in by * 8..by * 8 + 8 {
                for x in bx * 8..bx * 8 + 8 {
                    sum += img.pixels[y * img.width as usize + x];
                }
            }
            sum / 64.0
        };
        let (mut err, mut total) = (0.0, 0.0);
        for by in 0..c.height as usize / 8 {
            for bx in 0..c.width as usize / 8 {
                let (a, b) = (block(g, bx, by), block(c, bx, by));
                err += (a - b).abs().element_sum();
                total += b.element_sum();
            }
        }
        err / total
    }

    /// Bump: the GPU's finite-difference normals match the CPU's exact
    /// ones, compared through the denoiser's normal guide.
    #[test]
    fn bump_matches_the_cpu() {
        let src = r#"
            settings { width 64 height 48 samples 256 }
            camera { position <0, 2, -1.5>  look_at <0, 0, 0.5>  fov 50 }
            sun { elevation 50  strength 3 }
            fn ridges(p) = 0.004 * sin(p.x * 30) + 0.002 * noise(p * 12)
            plane { material { roughness 0.7  bump ridges } }
        "#;
        let scene = crate::lang::compile(src).unwrap();
        let mut gpu = match GpuRenderer::new(&scene, Path::new(".")) {
            Ok(r) => r,
            Err(e) => return skip(e),
        };
        let g = gpu.render(|_, _| {}).unwrap();
        let mut cpu_scene = scene.clone();
        cpu_scene.settings.noise_threshold = 0.0;
        let c = crate::render::Renderer::new(&cpu_scene, Path::new(".")).unwrap().render(|_, _| {});
        let (mut sum, mut tilt, mut n) = (0.0, 0.0, 0);
        let mut tilted = 0;
        for (ng, nc) in g.normal.iter().zip(&c.normal) {
            if nc.length() < 0.5 {
                continue; // sky
            }
            if nc.x.abs() > 0.02 {
                tilted += 1;
            }
            sum += (*ng - *nc).length();
            tilt += nc.x.abs();
            n += 1;
        }
        let (err, tilt) = (sum / n as f64, tilt / n as f64);
        eprintln!("mean difference {err}, mean tilt {tilt}, tilted {tilted} of {n}");
        assert!(tilted * 2 > n, "the bump should tilt most normals, tilted {tilted} of {n}");
        assert!(err < 0.1 * tilt, "GPU and CPU bumped normals differ by {err} on average (tilt {tilt})");
    }
}
