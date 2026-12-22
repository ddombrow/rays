# rays

A POV-Ray-inspired scene description language (`.ray`) plus a CPU path
tracer, in Rust. Designed so that AI can write scenes, render them, look at
the result and iterate.

## Layout

- `src/lang/` — language: `lexer` → `parser` (AST in `ast`) → `eval` (variables,
  loops, functions → plain blocks) → `lower` (validates blocks → scene IR).
  `prelude.ray` defines the material presets.
- `src/func.rs` — runtime functions: a tape of ops over (x, y, z), evaluated
  as `f64`, `Dual` (gradients → normals) and `Interval` (sound bounds).
  `noise` is a port of Cycles' Perlin (`kernel/svm/noise.h`, BSD-3), so
  exports match; every op must map to Cycles/MaterialX nodes.
  `src/lang/trace.rs` builds tapes by calling an ordinary `fn` with a
  symbolic point (`Value::Sym*`), Zig-comptime style: anything not
  depending on the point folds to constants. A new op needs all three
  number types, and `intervals_contain_samples` must pass.
- `src/spline.rs` — centripetal Catmull–Rom splines measured by arc length,
  rotation-minimizing frames, ear clipping. `sweep`, `revolve` and `loft`
  (in `lower.rs`, built on `outline` + `grid`) turn them into meshes, so
  they share geometry like any mesh; so does `patch` (Bézier), and so does
  `height_field` (image or function → grid; images are read at lowering,
  relative to the scene's folder: `lang::compile_in`).
- `src/texture.rs` — images for `image(file, u, v)`: Cycles' Image Texture
  sampling (Linear, Repeat, rows from the bottom, values as stored),
  with derivatives for `Dual`.
- `src/displace.rs` — displacement (`displace f`): `bake` turns objects
  whose materials displace into diced world-space meshes before any
  renderer or exporter sees the scene (they refuse an unbaked one:
  `require_baked`). Dicing is per edge in screen pixels (`dicing`), so
  both sides of an edge agree (no cracks); long edges inside flat regions
  get centroids plus Delaunay flips instead of halving, since Manifold's
  slivers would never get better. Baked into USD on purpose: HdCycles
  can't switch Cycles to true displacement.
- `src/scene.rs` — the scene IR (JSON-serializable). Renderer-independent;
  backends/exporters consume this, never the AST.
- `src/render/` — path tracer. `geometry.rs` does exact ray–solid
  intersection returning *segments*, so CSG is set operations on segment
  lists (POV-Ray's approach). `blob.rs` metaballs, also exact segments.
  `iso.rs` isosurfaces: interval-arithmetic search, then false position.
  `trimesh.rs` triangle meshes: one BVH per mesh, shared by every
  placement (`Node::Mesh` → `scene.meshes[i]`); rays move into mesh space.
  `bvh.rs` binned-SAH BVH used by the world and by meshes.
  `bsdf.rs` material model, `lights.rs` NEE (point, sun, sphere, rect,
  disk; `pdf` must match `sample` for MIS, see its tests),
  `world.rs` top-level BVH, `mod.rs` integrator, `output.rs` tone map + PNG.
- `src/render/denoise.rs` — OIDN denoising with prefiltered albedo/normal
  guides; `radiance()` records the guides (through mirrors and clear glass).
- `scripts/fetch-oidn.sh` + `.cargo/config.toml` (`OIDN_DIR`) + `build.rs`
  (rpath) — OIDN comes from Intel's official release, checksum-pinned. The
  `oidn` crate's `bundled` feature is broken in 2.5.1 (missing hash files).
  OIDN picks the GPU when it can (Intel Arc via SYCL needs `libze1`,
  `libze-intel-gpu1`, `libigc2`, `libigdfcl2` and the `render` group). The
  binaries must carry DT_RPATH (`--disable-new-dtags`), or the SYCL runtime
  can't dlopen its Level Zero adapter and OIDN silently uses the CPU;
  the render line names the device (`OIDN_DEFAULT_DEVICE=cpu` forces the
  CPU). The crate's `clean_aux` is ignored
  (wrong parameter name), so the beauty pass uses the C API directly.
- `src/mesh.rs` — scene → triangle meshes via Manifold (`manifold3d`);
  per-triangle materials come from Manifold's original-ID tracking.
  Top-level planes become graded grids (fine near the origin), not one
  huge square: f32 ray hits are only precise on small coordinates.
- `src/gpu/` — `rays render --gpu`: path tracing with wgpu hardware ray
  queries (Vulkan). wgpu builds only triangle acceleration structures, so
  the scene goes through `mesh_scene` (one BLAS per part, TLAS instances
  for placements; light bodies get their own instance mask so shadow rays
  skip them). `trace.wgsl` ports `render::radiance`, `bsdf`, `lights` and
  `sky` to f32: **change them together**. `funcgen.rs` runs runtime
  functions like Cycles' SVM: all tapes become one `u32` program (registers
  by liveness, constants loaded inline) for one interpreter, `color_fn`.
  Don't compile tapes to WGSL: drivers inline every call site, and big
  materials took minutes to compile or crashed the compiler. A new op
  needs an `OPS` row and an `encode` arm. GPU tests skip only without a
  GPU; a setup error fails them.
  f32 pitfalls met so far: GPU `cos` near 0 (precompute 1 − cos in f64 on
  the host), hit points on either side of y = 0 (checker cells: evaluate
  patterns just outside), offsets that must grow with coordinate size.
  Bump (`Material::bump`, a height function): the CPU tilts the normal by
  the tape's exact `Dual` gradient (`bsdf::bump_normal`); the GPU uses
  central differences of the same compiled function (`bump_grad`).
  No adaptive sampling yet. `gpu::tests` compares against the CPU and
  skips itself without a GPU.
- `src/usd.rs` — `rays export`: USD via the pure-Rust `openusd` crate,
  written as raw Sdf specs (`Layer` keeps children lists in order). Geometry
  from `mesh_scene`; meshes placed many times → `/Prototypes` + instanceable
  references. Light intensities and material nodes are chosen to match what
  Cycles' Hydra delegate does (`~/cycles/src/hydra/light.cpp`,
  `material.cpp`): area-light intensity = surface radiance, point = W/sr,
  sun `normalize`d; materials carry a `UsdPreviewSurface` and a native
  `cycles:surface` graph. Light bodies are skipped (UsdLux lights draw
  themselves). Checked against
  Cycles' standalone binary (`~/code/cycles`), which needs
  `scripts/cycles-usd-instancing.patch` to expand instances.
  Function colors and bump become native Cycles node graphs (`cycles_func`:
  one `cycles_math` per op, Geometry position, `noise` → Noise Texture,
  `cell` → White Noise, `worley*` → Voronoi (ported in `func::cellular`);
  colors get the clamp + sRGB→linear appended as ops by `linear_color`),
  so Cycles computes exactly what rays does. Hydra names node inputs by
  socket identifiers (`math_type`, `use_normalize`, `fac`, `r`), not UI
  names; UsdLux keeps its own (`inputs:normalize`). The `UsdPreviewSurface`
  still shows patterned colors as `displayColor` primvars (a mean per
  instance), for readers other than Cycles.
- `src/cycles_xml.rs` — `rays export -o scene.xml`: Cycles' standalone XML
  format (`~/code/cycles/src/app/cycles_xml.cpp` is the spec). Native
  Cycles units, so rays' lights carry over unchanged. The format has no
  instancing (placements are written out in world space) and no vertex
  colors (function colors ride in the per-corner `tangent` attribute);
  lights can't be seen by the camera, so their bodies are camera-only
  emissive meshes. Written rotated to Z-up (`ZUP`) so Cycles' lat-long
  environment mapping is rays' own.
- `src/view.rs` — `rays view`: three-d rasterizer preview, orbit camera,
  reload on save, `--screenshot` for headless-ish checks. Approximate on
  purpose: metals are flattened (no environment map), glass is just
  transparent, planes are 100 m squares.
- `src/lang/tests.rs` — language tests, including exact error positions and
  hints. Add a case when adding a property or an error message.
- `studio/` — `rays-studio`, a browser editor (POV-Ray-editor style) built
  with [Topcoat](https://github.com/tokio-rs/topcoat) (server-rendered Rust,
  Tailwind, Topcoat UI components vendored in `studio/src/components`).
  `editor.js` is the client: highlighting, live check, render controls. The
  render streams over SSE (`/api/events`); `Renderer::render_live` gives it
  rows as they finish, `GpuRenderer::render_live` passes with the image so
  far (read back ~4×/s); both can be cancelled. The engine menu picks
  CPU, GPU (falls back to the CPU) or Cycles (`features/cycles.rs`: USD
  export → the `cycles` binary from `RAYS_CYCLES` or the PATH → EXR, killed
  on Stop); progress is `done`/`total` throughout. Needs `cargo install topcoat-cli`
  (Rust 1.99+) for `topcoat asset bundle`; `just serve` does it all.
- `docs/language.md` — the language reference. **Keep it in sync** with
  `lower.rs` when adding properties or blocks.
- `examples/` — scenes.

## Writing and checking scenes

Read `docs/language.md` first. Then:

```
just setup                # once: fetch Open Image Denoise into third_party/
just check scene.ray      # fast validation
just snapshot scene.ray   # rasterized preview → scene.view.png (~1 s): check shapes/layout
just view scene.ray       # interactive window for the human; reloads on save
just serve                # browser editor for the human, on 127.0.0.1:3000
just tailnet              # same, shared on the tailnet via `tailscale serve`
just preview scene.ray    # quick look (half size, 16 spp)
just render scene.ray     # full quality → scene.png (add --gpu for the GPU)
just export scene.ray     # USD → scene.usda (-o scene.usdc for binary, -o scene.xml for Cycles XML)
just test                 # unit tests
```

Recipes accept a path or a bare example name (`just render studio`) and
pass extra flags through to `rays` (`just render studio -s 512`). Run
`just` to list them all.

Use `just snapshot` to check that the modeling is right (it is fast and
shows shapes plainly), then render, look at the PNG, and fix composition,
lighting and materials before calling a scene done.

## Conventions

- Meters, right-handed, +Y up. Colors in the language are sRGB; the IR
  stores linear. Light units follow Cycles.
- Every language feature (materials above all) must be expressible in
  USD + MaterialX, so Cycles via Hydra stays a first-class renderer: don't
  add what the exporter would have to bake or approximate. Until HdCycles
  reads MaterialX, a native Cycles graph on `cycles:surface` carries it.
- Error messages must point at the source location and, where possible,
  suggest the fix ("did you mean ..."); they are the main feedback channel
  for AI authors.

## Reference sources (cloned locally, read-only)

- `~/cycles` (Apache-2.0) — BSDFs, sampling, light conventions; code may be
  ported with attribution.
- `~/OpenUSD` (Apache-2.0 variant) — scene graph ideas, possible `.usda` export.
- `~/truck` (Apache-2.0) — NURBS / B-rep kernel for the NURBS phase; usable as a dependency or ported with attribution.
- `~/povray` (AGPL), `~/sculta` (GPL), `~/openscad` (GPL) — design
  reference only; do not copy code.
  Exception: POV-Ray's sample scenes under `~/povray/distribution/scenes`
  carry a CC-BY 3.0 header (check each file): their data and layouts may
  be ported with credit (`examples/teapot.ray` ports `teapot.inc`).
- [Art of Illusion](https://sourceforge.net/p/aoi/code/HEAD/tree/) (GPL,
  Java) — procedural texture graphs, triangle-mesh and subdivision
  modelling; design reference only.
- Gilles Tran's POV-Ray macros, http://www.oyonale.com (site's HTTPS is
  broken: fetch over plain HTTP). MakeGrass (`downloads/makegrass.zip`) and
  MadPipe (`downloads/madpipe.zip`) are CC-BY 2.0: portable with credit to
  Gilles Tran. MakeSnow (page 35, `trace` + blob), MakeCloud (page 36, df3
  media), ExtrudeSpline (page 22, sweep a profile spline along a path —
  phase 4). MakeTree (`downloads/maketree.zip`, CC-BY 2.0) is ported in
  `examples/tree.ray`; `examples/forest.ray` grows all seven of its example
  species (as `params` blocks) and places copies. Check each file's header for its license before porting.
- Friedrich Lohmüller's POV-Ray tutorials (f-lohmueller.de; plants, POV-Tree
  texturing): no license stated, design reference only.

## Roadmap

1. ✅ Language, IR, exact primitives + ray-CSG, CPU path tracer, CLI.
2. ✅ Metaballs (`blob`), ray-traced directly; root finding as for the torus. Isosurfaces and procedural colors from runtime functions (`isosurface`, `color f`), bump (`bump f`, `examples/bump.ray`), roughness, metallic, transmission and emission (`Material::*_fn`, read through `roughness_at` etc.), layered materials (`Material::layer`; renderers pick one layer per hit with probability `amount`, `Scene::shading_material` / WGSL `shading_material`; USD → Cycles `mix_closure`). Cell patterns (`cell`, `worley`, `worley_edge`, `worley_id`; `examples/cells.ray`). Height fields from images or functions (`height_field`, `examples/terrain.ray`). Displacement (`displace f`, `src/displace.rs`, baked to meshes). Image textures (`image(file, u, v)`, `image_alpha`; `src/texture.rs` samples exactly as Cycles' Image Texture, Linear + Repeat; `Op::Image` indexes `Func::textures`, serialized as paths; the GPU keeps texels in the program buffer after the code, table at `Uniforms::tex_table`; USD → `cycles_image_texture`, `data` colorspace; `examples/gallery.ray`). Next for materials (chosen by studying IRTC entries): alpha-cutout cards. Next for isosurfaces: speed (mean-value / derivative intervals).
3. ✅ Triangle meshes with instancing (`mesh`; lowering shares geometry by
   content, `eval::Items` makes block copies share items; `examples/prairie.ray`).
   Next: `.obj` import, poly-mesh modeling with semantic selectors (`top face`, not vertex 417) + subdivision surfaces.
4. ✅ Splines (`spline`, `at`, `tangent`, `orient`), `sweep` (profile along a path, taper, twist),
   `revolve` (lathe) and `loft` (skin through outlines); `examples/lathe.ray`.
   Bicubic Bézier `patch`; `examples/teapot.ray`.
   Next: NURBS (truck).
5. Renderer: ✅ GPU path tracing on meshes (wgpu ray queries, `--gpu`), ✅ denoising (OIDN).
   Next for the GPU: exact analytic primitives in the shader alongside
   hardware triangles, adaptive sampling.
   ✅ USD and Cycles XML export (`rays export`), rendered by Cycles (also from the studio).
   Function colors and bump export as Cycles node graphs (exact, noise included).
   Next: the same graphs as MaterialX, for Hydra delegates other than Cycles.
   Then a Cycles-grade BSDF.

Later: images readable inside runtime functions; volumetric media with
runtime-function densities (clouds, à la MakeCloud).

Mixed-representation CSG: exact ray-CSG where every shape can report
inside-segments; otherwise convert to watertight meshes.
