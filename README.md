# rays

A scene description language in the spirit of [POV-Ray](https://www.povray.org/),
and a CPU path tracer to render it, written in Rust. It is designed so that
people *and* AI models can write scenes, render them, look at the result and
iterate: exact solids and CSG (and meshes where you want them), physically based materials,
and error messages that point at the problem and suggest the fix.

![CSG, glass and metal](docs/images/showcase.png)

```
settings { width 800  height 450  samples 128 }
camera   { position <0, 2, 6>  look_at <0, 0.5, 0>  fov 35 }
sun      { elevation 40  azimuth -35 }

plane  { material { color checker(#ddd, #888, 0.5) } }
sphere { center <0, 0.7, 0>  radius 0.7  material glass }

difference {
  box { size 1.2 }
  cylinder { from <0, -1, 0>  to <0, 1, 0>  radius 0.35 }
  material { color #c8402a  roughness 0.35 }
  translate <-1.9, 0.6, 0>
}
```

## Features

- **Language:** blocks and properties, variables, loops, functions, and
  "copy and modify" (`ball { translate <1, 0, 0> }`). See
  [docs/language.md](docs/language.md).
- **Exact geometry:** spheres, boxes, cylinders, cones, tori and planes are
  intersected exactly, and CSG (`union`, `intersection`, `difference`) works
  on the ray's inside-segments, as in POV-Ray.
- **Metaballs:** `blob { sphere { } cylinder { } }`, ray-traced directly
  with exact root finding.
- **Runtime functions:** an ordinary `fn` of a point becomes a program the
  renderer runs at every point, Zig-`comptime` style: whatever doesn't
  depend on the point is folded at load time. Use them for `isosurface`
  shapes (gyroids, noisy rocks, twisted bars) and procedural colors (marble,
  wood), with `noise` and `fbm` built in. Isosurfaces are traced with
  interval arithmetic, so there is no `max_gradient` to tune.
- **Bump:** `bump f` in a material takes a height function in meters and
  tilts the shading normal by its exact gradient: mortar joints, stone
  grain, ripples and bark without extra geometry. `roughness`,
  `metallic`, `transmission` and `emission` take functions too (puddles,
  rust, frosted glass, lit windows), and layered materials blend two whole
  materials by a function (chipped paint, moss). See `examples/bump.ray`.
- **Scattering and generators, Gilles Tran style:** compile-time
  `trace(shape, from, dir)` finds where a ray lands, to drop snow, grass or
  rocks onto any shape, and `set` carries state through loops for random
  walks like MadPipe's pipes. See `examples/snow.ray` and
  `examples/pipes.ray`.
- **Triangle meshes with instancing:** `mesh { vertex ... triangle ... }`,
  built with loops, with smooth shading. Every copy of a mesh shares one
  stored copy, and meshes merge into bigger meshes, so a prairie of
  millions of grass blades (after Gilles Tran's MakeGrass) compiles in a
  second and fits in about 120 MB. See `examples/prairie.ray`.
- **Recursion and parameter sets:** functions can call themselves, and a
  `params { ... }` block carries named values into them, so one function
  grows many kinds of trees (after Gilles Tran's MakeTree). See
  `examples/tree.ray` and `examples/forest.ray`.
- **Splines and sweeps:** `spline([...])` curves with `at`, `tangent` and
  `orient` for placing things along them (chains, after Chris Colefax's
  Link macro), and `sweep` to move a profile along a path, with taper and
  twist (hoses, cables, mouldings, ribbons; after Gilles Tran's
  ExtrudeSpline). See `examples/splines.ray`.
- **Revolve and loft:** `revolve` spins an outline around an axis (lathe:
  glasses, vases, chess pieces; partial turns are capped), and `loft` skins
  a series of outlines along a path (square to round). See
  `examples/lathe.ray`.
- **Global illumination and area lights:** the path tracer bounces light
  between surfaces (color bleeding, caustics); `rect_light` and
  `disk_light` are panel and disk lights for interiors, sampled directly.
  See `examples/cornell.ray`.
- **Bézier patches:** `patch` (POV-Ray's `bicubic_patch`), 16 control points
  with exact normals. `examples/teapot.ray` is the Utah teapot (Martin
  Newell's data as adapted by Alexander Enzmann for POV-Ray's sample scene,
  CC-BY 3.0).
- **Renderer:** unidirectional path tracing with next-event estimation and
  MIS, a metal/glass/plastic material model, sun, point and sphere lights,
  HDRI skies, depth of field, adaptive sampling, and
  [Open Image Denoise](https://www.openimagedenoise.org/).
- **GPU rendering:** `rays render --gpu` path-traces on GPUs with hardware ray
  tracing (Vulkan ray queries, via wgpu), many times faster. It traces the
  scene as triangle meshes, so curved shapes are approximated; the CPU
  renderer stays the exact reference.
- **USD export:** `rays export scene.ray` writes the scene as USD
  (`.usda`, or binary `.usdc`) for Blender, usdview and Hydra renderers:
  meshed as for the GPU, with instancing, UsdLux lights and materials
  (a `UsdPreviewSurface`, plus native Cycles nodes that Cycles' Hydra
  delegate uses, so glass and checkers come through exactly).
  `-o scene.xml` writes Cycles' own XML scene format instead, which a stock
  Cycles renders (`cycles --width W --height H --output x.exr scene.xml`);
  it has no instancing, so every placement is written out.
- **Studio:** a browser editor in the style of the old POV-Ray editor, with
  live error checking and a render window that fills in as it renders,
  built with [Topcoat](https://github.com/tokio-rs/topcoat). See
  [studio/README.md](studio/README.md).
- **Preview:** `rays view` opens a fast rasterized 3D view that reloads on save.

![Metaballs](docs/images/blob.png)

![Runtime functions: a gyroid ball, a noise rock and a twisted bar on marble](docs/images/functions.png)

![Brick paving with puddles, a rippled pond, sandstone, bark, moss and a rusting painted planter: relief from bump functions, wetness and rust from property functions, moss and paint as layered materials](docs/images/bump.png)

![Cobbles, cracked mud and glazed tiles from cell patterns (Worley and per-cell random)](docs/images/cells.png)

![A mountain lake: a valley height field from a function, an island from a 16-bit image, snow and rock by height and slope](docs/images/terrain.png)

![A small gallery hung with rays' own renders, shown with image textures](docs/images/gallery.png)

![Snow dropped onto rocks and a log with trace](docs/images/snow.png)

![Random-walk pipes after Gilles Tran's MadPipe](docs/images/pipes.png)

![A prairie of mesh grass after Gilles Tran's MakeGrass](docs/images/prairie.png)

![A forest glade grown from the seven species of Gilles Tran's MakeTree](docs/images/forest.png)

![A chain, a hose, twisted candles and a ribbon, from splines and sweeps](docs/images/splines.png)

![A wine glass, a vase, a cutaway bowl, chess pawns and a perfume bottle, from revolve and loft](docs/images/lathe.png)

![The Utah teapot in chrome over a checkered floor, after POV-Ray's teapot.pov](docs/images/teapot.png)

![A Cornell box lit by one ceiling panel: color bleeding and a caustic](docs/images/cornell.png)

## Getting started

Needs Rust 1.99+ and [just](https://github.com/casey/just). Linux x86-64 is
what it's tested on; the denoiser download in `scripts/fetch-oidn.sh` is for
that platform.

```sh
just setup                  # fetch Open Image Denoise (checksum-verified)
just render showcase        # examples/showcase.ray -> examples/showcase.png
just preview blob           # quick half-size look
just render prairie --gpu   # on the GPU (hardware ray tracing)
just check my.ray           # validate without rendering
just export prairie         # examples/prairie.usda, for Blender or usdview
just export cornell -o cornell.xml   # Cycles XML
just view my.ray            # live 3D preview window
just serve                  # browser editor on http://127.0.0.1:3000
just test
```

Run `just` to list all recipes, or `cargo run --release -- --help` for the CLI.

## Roadmap

1. ✅ Language, scene IR, exact primitives and ray-CSG, path tracer, CLI
2. ✅ Metaballs, isosurfaces and procedural colors (runtime functions),
   bump and every material property from functions, layered materials,
   cell patterns, height fields, image textures, displacement; next, alpha-cutout cards
3. Triangle meshes with instancing (✅); next, polygon-mesh modeling with
   semantic selectors (`top face`, not vertex 417) and subdivision surfaces
4. Splines, sweeps, revolve, loft and Bézier patches (✅); next, NURBS
5. GPU rendering (✅, on meshes; next, exact primitives on the GPU too), USD
   and Cycles XML export (✅, both checked against Cycles renders), and
   a Cycles-grade BSDF

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
