# The .ray scene language

A `.ray` file describes a scene: shapes, materials, lights, a camera.
`rays render scene.ray` turns it into a PNG.

```
settings { width 800  height 450  samples 128 }
camera   { position <0, 2, 6>  look_at <0, 0.5, 0>  fov 35 }
sun      { elevation 40  azimuth -35 }

plane  { material { color checker(#ddd, #888, 0.5) } }
sphere { center <0, 0.7, 0>  radius 0.7  material glass }
```

## Conventions

- **Units are meters.** A person is ~1.7 tall; a table top is ~0.75 high.
- **Right-handed, +Y up.** Ground is the plane y = 0. With the default camera,
  +X is right and +Z points toward the viewer.
- **Angles are degrees** in `rotate`, `fov`, sun `elevation`/`azimuth`/`angle`.
  The math functions `sin`, `cos`, ... use **radians** (`pi` is defined; use
  `radians(deg)` to convert).
- **Colors are sRGB in 0..1**, like a color picker: `#ff8800`, `#f80`,
  `rgb(1, 0.5, 0)`, `hsv(0.08, 1, 1)` or `<1, 0.5, 0>`.

## Syntax

Everything is a **block** — `kind { ... }` — holding **properties** — `key value`.
Properties are separated by whitespace; no `=`, `:` or `;`.

```
sphere { center <0, 1, 0>  radius 0.5  material gold }
```

Values: numbers (`1`, `-0.5`, `1e-3`), vectors `<x, y, z>`, colors, strings
`"file.hdr"`, lists `[1, 2, 3]`, booleans `true`/`false`, and blocks.

Comments: `// line` and `/* block */`.

### Variables and reuse

```
let r = 0.4
let red = material { color #c03020  roughness 0.3 }
let ball = sphere { radius r  material red }

ball { translate <-1, r, 0> }          // place a copy
ball { translate <1, r, 0>  material gold }   // copy and override
```

Writing `name { ... }` where `name` holds a block makes a copy of that block
with the new properties appended. Later properties override earlier ones;
transforms accumulate. A bare `name {}` places an unmodified copy. Copies
are cheap: they share the original's properties and store only what they
add. To change what a function returns, name it first: `let b = post(1, 2)`
then `b { rotate <0, 45, 0> }`.

A block stored in a variable is **not** in the scene until placed.

Read a block's properties with a dot: `ball.radius`, `gold.metallic`. If
a property is given twice, the last one counts. Transforms aren't applied:
`sphere { center <1, 0, 0>  translate <5, 0, 0> }.center` is `<1, 0, 0>`.

A **`params`** block holds any properties you like and is never drawn: a
set of named values to hand to a function. Copy it with overrides like any
block:

```
let oak = params { height 12  spread 35  leafy true }
let young_oak = oak { height 5 }
fn tree(p) = cylinder { from <0, 0, 0>  to <0, p.height, 0>  radius 0.02 * p.height }
tree(oak)
tree(young_oak)
```

### Changing variables: `set`

`let` makes a new variable; `set` changes an existing one, where it was
declared. That is how a loop carries something from one pass to the next:

```
let pos = <0, 0, 0>
for i in 0..20 {
  set pos = pos + <rand(i), 0, rand(i, 1)>    // a random walk
  sphere { center pos  radius 0.05 }
}
```

A `let` inside a loop body or block is new on every pass and gone after
it. A function can `set` its own variables but not ones from outside it:
functions return values, they don't have side effects.

### Expressions

`+ - * / %` work on numbers and vectors (component-wise; a number with a
vector applies to each component). Comparisons `< > <= >= == !=`, logic
`&& || !`. Access components with `.x .y .z` (or `.r .g .b`) or `v[0]`.

Inside `<x, y, z>`, wrap comparisons in parentheses (`>` closes the vector).

### Loops, conditionals, functions

```
for i in 0..10 { sphere { center <i * 0.5, 0.2, 0>  radius 0.2 } }   // 0..9
for c in [#f00, #0f0, #00f] { ... }

if i % 2 == 0 { ... } else { ... }

fn post(x, h) = cylinder { from <x, 0, 0>  to <x, h, 0>  radius 0.05 }
post(1, 2)                      // a call on its own line places the result
union { for i in 0..5 { post(i, 1 + i * 0.3) } }
```

A function body is one expression (often a block). A call used as a
statement places its result, which must be a block or a list of blocks.
Write calls without a space: `post(1, 2)`. With a space, `radius (a + b) / 2`
is a property whose value starts with parentheses.

### Built-in functions

| function | meaning |
|---|---|
| `sin cos tan asin acos atan atan2(y, x)` | trig, radians |
| `sqrt abs floor ceil round exp ln pow(x, y)` | math (also per-component on vectors) |
| `min(a, b, ...) max(...) clamp(x, lo, hi)` | |
| `mix(a, b, t)` | linear interpolation of numbers or vectors |
| `smoothstep(e0, e1, x)` | |
| `radians(deg) degrees(rad)` | |
| `length(v) normalize(v) dot(a, b) cross(a, b)` | vector math |
| `vec(x, y, z) rgb(r, g, b)` | build a vector / color |
| `hsv(h, s, v)` | color from hue (0..1, wraps), saturation, value |
| `rand(seed)`, `rand(seed, salt)` | deterministic pseudo-random number in [0, 1) |
| `len(list)` | |
| `checker(a, b, size)` | checker pattern for a material `color` |
| `noise(p)` | smooth gradient noise of a point, about [-1, 1] (0 on whole-number points). It is Cycles' Perlin noise (its Noise Texture with detail 0, not normalized), so exported scenes render the same pattern |
| `fbm(p, octaves)` | fractal noise: `octaves` (1–12) layers of `noise`, each twice as fine and half as strong, about [-1, 1] |
| `cell(p)` | a random number in [0, 1], the same everywhere in a unit cube (between whole numbers): one per tile or brick, as `cell(<column, row, 0>)`. Cycles' White Noise of `floor(p)` |
| `worley(p)` | Worley (cellular) noise: the distance from `p` to the nearest of points scattered one per unit cube, 0 at the points, up to about 1.5. Cycles' Voronoi Texture (F1, scale 1) |
| `worley_edge(p)` | distance from `p` to the nearest border between those points' cells: 0 on the borders. Stones, cobbles, cracks, scales: `smoothstep(0, 0.1, worley_edge(p))` is 0 in the joints and 1 inside |
| `worley_id(p)` | a random number in [0, 1] per Worley cell: a shade per stone (the red of the Voronoi Texture's color) |
| `image("file.png", u, v)` | an image's color at (u, v), as an sRGB color like `#rrggbb` (see [Images](#images)) |
| `image_alpha("file.png", u, v)` | its alpha (opacity) there, 0..1; 1 for images without alpha |
| `select(cond, a, b)` | `a` if `cond` is true, else `b` (an `if` for expressions) |
| `step(edge, x)` | 0 if `x < edge`, else 1 |
| `trace(shape, from, dir)` | where a ray first hits a shape (see below) |
| `spline(points)`, `spline(points, true)` | a smooth curve through a list of points; `true` closes it into a loop (see [Splines](#splines-and-sweeps)) |
| `at(s, t) tangent(s, t)` | the point, and the unit direction, a fraction `t` (0..1) of the way along spline `s` |
| `length(s)` | a spline's length |

### Dropping things onto shapes: `trace`

`trace(shape, from, direction)` shoots a ray at a shape while the scene is
being built and returns a `hit` block: `.hit` (true or false), and when it
hit, `.point`, `.normal` (pointing out of the shape) and `.distance`. Use it
to put things on surfaces: grass on terrain, snow on rocks, lamps on a
ceiling.

```
let ground = isosurface { function hills  min <-10, -1, -10> max <10, 1, 10> }
ground {}
for i in 0..500 {
  let h = trace(ground, <rand(i) * 20 - 10, 5, rand(i, 1) * 20 - 10>, <0, -1, 0>)
  if h.hit && h.normal.y > 0.7 {          // only on gentle slopes
    cone { from h.point  to h.point + h.normal * 0.3  radius 0.04 }
  }
}
```

The shape is any shape value, including unions, CSG and isosurfaces, with
its transforms. It is prepared once and reused for every `trace` call
with the same variable, so thousands of traces are cheap. Check `.hit`
before using `.point`: a ray that misses has no point.

## Scene blocks

### `settings`

| property | default | |
|---|---|---|
| `width`, `height` | 640, 480 | pixels |
| `samples` | 64 | max samples per pixel; more = less noise, slower |
| `denoise` | true | clean up remaining noise with an AI denoiser (Open Image Denoise). Makes even 16–32 samples look clean; turn off to see raw noise |
| `noise_threshold` | 0.004 | adaptive sampling: a pixel stops early once its noise is below this (in display units, 0..1). Lower = cleaner and slower; 0 = always take all `samples` |
| `bounces` | 8 | max path length |
| `exposure` | 0 | in stops; +1 is twice as bright |
| `clamp` | 10 | caps indirect light per sample to reduce fireflies; 0 = off |
| `seed` | 0 | noise pattern |
| `dicing` | 2 | size of displaced triangles on screen, in pixels (see [Displacement](#displacement)) |

### `camera`

| property | default | |
|---|---|---|
| `position` | <0, 1.5, 5> | |
| `look_at` | <0, 0.5, 0> | |
| `up` | <0, 1, 0> | |
| `fov` | 40 | **vertical** field of view, degrees |
| `aperture` | 0 | lens radius in meters for depth of field (try 0.02–0.1) |
| `focus_distance` | distance to `look_at` | |

### `sky`

One of:
- `sky { zenith #... horizon #... ground #... }` — gradient (the default sky)
- `sky { color #... }` — uniform; `sky { color #000 }` for a black void
- `sky { hdri "file.hdr" rotation 0 }` — equirectangular HDR image (path relative to the scene file)

All accept `strength` (default 1), a brightness multiplier.

### Lights

The sky lights the scene too; add lights for direct light and shadows.
Power units match Blender/Cycles.

```
sun          { elevation 40  azimuth 30  strength 3  angle 0.5  color #fff }
point_light  { position <2, 3, 1>  power 1000  color #fff }
sphere_light { center <2, 3, 1>  radius 0.25  power 1000  color #fff }
rect_light   { center <0, 2.9, 0>  width 1  height 0.5  power 300 }          // a ceiling panel
rect_light   { center <0, 1.5, -3>  look_at <0, 1, 0>  width 1.2  height 1.6  power 800 }   // a window
disk_light   { center <0, 2.5, 0>  radius 0.3  normal <0, -1, 0>  power 200 }
```

- `sun`: infinitely far. `elevation` above the horizon and `azimuth`
  (0 = light comes from +Z, the viewer's side; 90 = from +X) — or
  `direction <x, y, z>` pointing from the scene *toward* the sun. `strength`
  is irradiance in W/m² (3–5 ≈ daylight). `angle` is the sun's apparent
  diameter in degrees: bigger = softer shadows.
- `point_light`: `power` in watts; a few hundred to a few thousand at 2–5 m.
- `sphere_light`: a visible glowing ball; gives soft shadows and nice
  highlights. Prefer it to `point_light`.
- `rect_light` and `disk_light`: a visible glowing panel or disk, lit on
  one side only: the side `normal` points to (default `<0, -1, 0>`, a
  ceiling light), or toward `look_at`. A `rect_light` is `width` across and
  `height` along its other side (up, for a light facing sideways like a
  window); a `disk_light` has a `radius`. Bigger lights give softer
  shadows. These are the lights for interiors.
- Light bounces between surfaces (global illumination) always: walls
  tint what's near them and rooms are lit by their own walls; see
  `examples/cornell.ray`. To light a scene with something glowing, use a
  light rather than an `emission` material: lights are aimed at directly,
  while glowing materials are only found when light bounces into them,
  which is noisy, and the `clamp` setting dims them when seen indirectly.

## Geometry

All shapes accept `material`, and the transforms `translate <v>`,
`rotate <x°, y°, z°>`, `scale <v>` (or `scale s`) and `orient <dir>`.
Transforms apply **in the order written**, after the shape is built, around
the world origin. So to spin something in place, rotate before translating.
`rotate` applies X, then Y, then Z. `orient <dir>` turns the shape's +Y axis
to point along `dir` (handy with `tangent`, below).

| shape | properties (defaults) |
|---|---|
| `sphere` | `center` (0), `radius` (1) |
| `box` | `min` + `max`, **or** `center` (0) + `size` (1; number or vector) |
| `cylinder` | `from` (<0,0,0>), `to` (<0,1,0>), `radius` (0.5); capped |
| `cone` | `from`, `to`, `radius` (0.5, at `from`), `top_radius` (0, at `to`) |
| `torus` | `center` (0), `major` (1, ring radius), `minor` (0.25, tube radius), `normal` (<0,1,0>, ring axis) |
| `plane` | `normal` (<0,1,0>), `offset` (0): the infinite solid below the surface `dot(p, normal) = offset` |

Shapes are exact solids, not meshes: spheres are perfectly round at any zoom.

### CSG

```
union        { a b c ... }   // everything
intersection { a b c ... }   // only where all overlap
difference   { a b c ... }   // a, minus b, minus c ...
```

CSG blocks take `material` and transforms like any shape; they apply to
all children. A child's own `material` wins over its parent's. CSG blocks
nest freely. A `plane` is a solid half-space, so `intersection { sphere {}
plane {} }` is a hemisphere.

Faces where a cut is made take the material of the shape that made the cut.

### Metaballs: `blob`

A `blob` melts soft shapes together. Use it for organic forms: creatures,
liquids, clay, smooth joints.

```
blob {
  sphere   { center <0, 1, 0>  radius 0.4 }
  cylinder { from <0, 1, 0>  to <0.8, 0.2, 0>  radius 0.12 }
  sphere   { center <0.1, 1.1, 0.4>  radius 0.15  negative true }  // a dent
  reach 2
  material plastic
}
```

- Only `sphere` and `cylinder` go inside, with their usual properties and
  transforms (so `scale` makes ellipsoids). Cylinders get **rounded ends**
  that extend past `from` and `to` by `radius`.
- `radius` is the size a shape has on its own. Where shapes are close they
  swell and join; small ones inside a big one add a gentle bulge.
- `negative true` on a shape pushes the surface away instead.
- `reach` (default 2, from 1.1 to 10) is how far each shape pulls on others,
  in multiples of its radius: 1.3 = tight joints, 2 = smooth, 4 = very gooey.
- The whole blob has one `material`; shapes inside can't have their own.

A blob is an exact solid like the others, so it works inside CSG.

### Shapes from formulas: `isosurface`

An `isosurface` is everything where a function of the point is **below 0**
(below `threshold`), inside a box. Write the function as an ordinary `fn`
of a point `p` (or of `x, y, z`) and pass it by name:

```
fn ball(p) = length(p) - 1                     // a sphere of radius 1
fn rock(p) = length(p) - 0.8 + 0.2 * fbm(p * 2, 5)
fn gyroid(p) = abs(sin(p.x * 6) * cos(p.y * 6) + sin(p.y * 6) * cos(p.z * 6) + sin(p.z * 6) * cos(p.x * 6)) - 0.2

isosurface {
  function rock
  size 2.2              // the box: `center`/`size` (default size 2) or `min`/`max`
  material { color #8a8075  roughness 0.9 }
  translate <0, 0.8, 0>
}
```

- `p` is in the shape's own space; transforms after it move the result.
- The box closes the shape: where the function is still negative at the
  box's walls, you get flat faces. Make the box a bit larger than the shape.
- Signed distance functions (shadertoy-style `length(p) - r`,
  `max(a, b)` for intersection, `min(a, b)` for union, `max(a, -b)` to
  subtract) work directly, but any function does: it needn't be a distance.
- Combine with `max` / `min` inside one function, or with CSG outside it:
  an isosurface is a solid like any other.
- Features smaller than about 1/10000 of the box can be missed; noise with
  many octaves renders slower than plain shapes.

### Runtime functions

Functions used as `function` (or as a material `color`) run **while
rendering**, at every point. They are ordinary `fn`s, compiled the way Zig
does `comptime`: everything that doesn't depend on the point — `let`
variables, other function calls with fixed arguments, `rand`, list
lookups — is worked out once when the scene loads, and only the arithmetic
on the point is left for the renderer.

```
let freq = 3
fn ripple(p) = sin(length(p) * freq * 2 * pi)   // `freq * 2 * pi` is folded
```

Inside them you can use numbers, vectors, arithmetic, comparisons and
`&& || !`, the math built-ins, `mix clamp smoothstep step select`,
`noise` and `fbm`, and your own functions. Because the point isn't known
until rendering, a few things can't depend on it: `if` (use
`select(cond, a, b)`, or `min`/`max`/`step`), loops, `rand` (use `noise`),
and the number of `fbm` octaves. The same `fn` called with a plain
vector, like `rock(<1, 0, 0>)`, just returns a number.

### Triangle meshes: `mesh`

A `mesh` is a surface made of triangles: give its corners with `vertex`,
then each `triangle` as three indices into them, counting from 0. Loops
build them:

```
// a wavy 16 × 16 sheet
let n = 16
let sheet = mesh {
  smooth true
  for j in 0..n + 1 { for i in 0..n + 1 {
    let x = i / n * 2 - 1
    let z = j / n * 2 - 1
    vertex <x, 0.15 * sin(x * 6) * cos(z * 5), z>
  } }
  for j in 0..n { for i in 0..n {
    let a = j * (n + 1) + i
    triangle <a, a + n + 1, a + 1>
    triangle <a + 1, a + n + 1, a + n + 2>
  } }
}
sheet { translate <0, 1, 0>  material gold }
```

| property | |
|---|---|
| `vertex <x, y, z>` | a corner; repeat for each one. They are numbered 0, 1, 2, ... in order |
| `vertices [<..>, <..>, ...]` | many corners at once (adds to any `vertex` lines) |
| `triangle <a, b, c>` | a triangle between corners `a`, `b`, `c`; repeat for each one |
| `triangles [<a, b, c>, ...]` | many triangles at once |
| `smooth true` | shade with normals averaged at the corners, hiding the facets (default `false`) |
| `mesh { ... }` | another mesh, merged into this one (see below) |

- Triangles show from both sides, so open surfaces (a leaf, a blade of
  grass, a sheet) work. Counter-clockwise corners, seen from outside, keep
  `smooth` normals and CSG the right way round.
- Indices are counted within the mesh block that has the `vertex` lines.
- In CSG, a mesh is solid only if it is **closed** (watertight); an open
  mesh in a `difference` gives wrong results.

**Placing many copies is cheap.** Every copy of a mesh (`sheet { ... }`,
or a function called again with the same arguments) shares one stored
mesh; only its transform and material are new. So build big things once
and place them many times.

**Meshes inside a mesh are merged** into one, each moved by its own
transforms. That is how to make a patch of grass from a thousand
different blades, then place the patch a thousand times:

```
fn blade(len, lean) = mesh { ... }          // a few triangles
let patch = mesh {
  for i in 0..1000 {
    let b = blade(0.2 + 0.1 * rand(i), rand(i, 1))
    b { rotate <0, 360 * rand(i, 2), 0>  translate <rand(i, 3), 0, rand(i, 4)> }
  }
}
for i in 0..1000 { patch { translate <i % 40, 0, floor(i / 40)> } }   // a million blades
```

Meshes inside a mesh can't have their own `material`. See
`examples/prairie.ray` for a full meadow.

### Splines and sweeps

A **spline** is a smooth curve through points. It is a value, like a list:

```
let path = spline([<0, 0, 0>, <1, 0.5, 0>, <2, 0, 1>, <3, 1, 1>])
let ring = spline([<1, 0, 0>, <0, 0, 1>, <-1, 0, 0>, <0, 0, -1>], true)   // a closed loop

at(path, 0.5)          // the point halfway along (by distance)
tangent(path, 0.5)     // the direction of travel there (unit length)
length(path)           // how long it is
```

The curve passes through every point without overshooting (centripetal
Catmull–Rom). `t` runs from 0 to 1 **by distance**, so equal steps of `t`
are equal steps along the curve; on a loop it wraps around. To place
things along a curve, combine `at`, `tangent` and `orient`:

```
// a chain: links along the curve, every other one turned a quarter
let link = torus { major 0.03  minor 0.0075  scale <1, 1, 1.7>  rotate <90, 0, 0> }
let n = floor(length(path) / 0.078)
for i in 0..n {
  let t = (i + 0.5) / n
  link { rotate <0, 90 * (i % 2), 0>  orient tangent(path, t)  translate at(path, t) }
}
```

A **sweep** moves a 2D outline (the profile) along a path and makes the
surface it leaves behind: tubes, cables, hoses, mouldings, twisted
columns, ribbons. It is a mesh, so copies are cheap and sweeps can go
inside a `mesh`.

```
sweep { path path  radius 0.05  material rubber }          // a tube

sweep {                                                     // a twisted, tapering star
  path [<0, 0, 0>, <0, 1, 0>]
  profile [<0.3, 0, 0>, <0.1, 0.1, 0>, <0, 0.3, 0>, <-0.1, 0.1, 0>, <-0.3, 0, 0>, <-0.1, -0.1, 0>, <0, -0.3, 0>, <0.1, -0.1, 0>]
  twist 180  taper 0.3
}
```

| property | |
|---|---|
| `path` | a spline (or a list of points, made into one) |
| `radius r` | a round profile: a tube |
| `profile [<x, y, 0>, ...]` | a closed outline with sharp corners: x is across the path, y is "up" |
| `profile spline(...)` | a smooth outline; a closed spline is a smooth solid, an open one a curved strip (a ribbon) |
| `sides` | points around a round or spline profile (16 for `radius`, 24 for a closed spline, 8 for an open one) |
| `segments` | steps along the path (12 per span between path points, at least 16) |
| `taper` | the profile's size at the end of the path, relative to the start (default 1) |
| `twist` | degrees the profile turns from start to end (default 0) |
| `caps` | close the ends of an open path with flat faces (default `true`) |

- The profile is carried along without spinning (rotation-minimizing
  frames). Its y axis starts as close to world up as it can, so a sweep
  along a flat path keeps its profile upright.
- On a closed path, keep `taper` at 1 and `twist` a multiple of 360, or
  the ends won't meet.
- Raise `segments` for long paths with tight bends: a sweep is made of
  straight pieces.

### Revolve and loft

A **revolve** spins an outline around the Y axis, like a lathe: glasses,
vases, bowls, bottles, chess pieces, columns. x is the distance from the
axis and y the height.

```
revolve {                                     // a pawn
  profile spline([<0, 0, 0>, <0.024, 0, 0>, <0.019, 0.011, 0>, <0.009, 0.04, 0>,
                  <0.014, 0.046, 0>, <0.007, 0.05, 0>, <0.0125, 0.067, 0>, <0, 0.08, 0>])
}
revolve {                                     // a cup with a flat bottom, cut open
  profile [<0, 0, 0>, <0.04, 0, 0>, <0.04, 0.09, 0>, <0.036, 0.09, 0>, <0.036, 0.004, 0>, <0, 0.004, 0>]
  angle 270
}
```

| property | |
|---|---|
| `profile [<x, y, 0>, ...]` | an outline with sharp corners, open (repeat the first point at the end to close it) |
| `profile spline(...)` | a smooth outline, open or closed |
| `angle` | degrees to turn, up to 360 (default); it turns like `rotate <0, angle, 0>`, from +x toward -z |
| `sides` | points along a spline profile (24 for an open one, 32 for a closed one) |
| `segments` | steps around the axis (48 for a full turn) |
| `caps` | close the cut faces when `angle` is less than 360 (default `true`) |

- An outline that **starts and ends on the axis** (x = 0) is a solid:
  out along the bottom, up the outside, and for a hollow thing over the
  lip and back down the inside. A spline that ends on the axis meets it
  squarely, so the top of a pawn is round, not pointed.
- A closed outline away from the axis makes a ring (a torus-like solid).
  Any other open outline is a thin surface; walk it with the outside on
  your right (bottom to top along the outside) so it faces out.
- Points can't have x below 0: the outline would cross the axis.

A **loft** passes a skin through several outlines placed along a path:
a bottle that goes from square to round, a boat hull from its sections, a
nozzle.

```
let square = [<-0.03, -0.03, 0>, <0.03, -0.03, 0>, <0.03, 0.03, 0>, <-0.03, 0.03, 0>]
fn ring(r) = spline([<r, 0, 0>, <0, r, 0>, <-r, 0, 0>, <0, -r, 0>], true)
loft {
  path [<0, 0, 0>, <0, 0.13, 0>]
  profiles [square, square, ring(0.024), ring(0.011)]
  positions [0, 0.6, 0.8, 1]
}
```

| property | |
|---|---|
| `path` | an open spline (or list of points) the outlines are placed along, like a sweep's |
| `profiles [a, b, ...]` | the outlines, in order: lists of corners or splines, all closed or all open |
| `positions [0, ..., 1]` | where along the path each outline sits (0 = start, 1 = end; default evenly spaced). Before the first and after the last, the shape holds steady |
| `sides` | points around each outline when they have to be resampled (default 32) |
| `segments` | steps along the path (12 per span between path points or per pair of profiles, at least 16) |
| `caps` | close the ends of closed outlines (default `true`) |

- Each point of the skin follows a smooth curve through the outlines,
  so a loft through several outlines bulges and narrows smoothly.
- If every outline is a list with the same number of corners, the corners
  are joined directly and stay sharp. Otherwise each outline is resampled
  to `sides` evenly spaced points, and the skin is smooth.
- Each outline's starting point is matched to the previous one's, so the
  skin doesn't twist.

Like sweeps, revolves and lofts are meshes: copies are cheap and they can
go inside a `mesh`.

### Bézier patches: `patch`

A **patch** is a smooth curved surface shaped by 16 control points, 4
rows of 4 (POV-Ray's `bicubic_patch`). It passes through the four corner
points; the others pull the surface toward them. Patches that share edge
points join seamlessly, so many of them make a smooth object: the Utah
teapot is 32 (`examples/teapot.ray`).

```
patch {
  points [<0, 0, 0>, <1, 0, 0>,  <2, 0, 0>,  <3, 0, 0>,
          <0, 0, -1>, <1, 1, -1>, <2, 1, -1>, <3, 0, -1>,
          <0, 0, -2>, <1, 1, -2>, <2, 1, -2>, <3, 0, -2>,
          <0, 0, -3>, <1, 0, -3>, <2, 0, -3>, <3, 0, -3>]
  steps 12
  material steel
}
```

| property | |
|---|---|
| `points [...]` | 16 control points, row by row |
| `steps` | quads along each side (default 8); the normals are exact, so a few go a long way |

A patch is a mesh too: put many inside one `mesh` (with one material) to
make an object you can copy cheaply. It is a surface, not a solid, so it
doesn't belong in CSG.

### Terrain: `height_field`

A **height field** is a landscape: a grid of heights over a rectangle,
read from a greyscale image (POV-Ray's `height_field`) or from a function.
It covers `size.x` × `size.z` meters, centered on the origin, and rises
from y = 0 (black, or 0) to y = `size.y` (white, or 1).

```
// from an image: 16-bit greyscale PNGs give smooth slopes
height_field { image "valley.png"  size <200, 30, 200>  material { color #6b7a4a } }

// from a function of <x, 0, z> (meters, the field's own space), 0 to 1
fn hills(p) = 0.4 + 0.6 * fbm(p * 0.02, 6)
height_field { function hills  size <200, 30, 200>  resolution 512 }
```

| property | |
|---|---|
| `image "file.png"` | the heights: brightness, 0 (black) to 1 (white), read as stored (no sRGB decoding). Path relative to the scene file. One vertex per pixel, at most 2049 on a side |
| `function f` | the heights from `fn f(p)`, at p = <x, 0, z>; values are clamped to 0..1 |
| `size <x, y, z>` | width, height of white, depth, in meters (required) |
| `resolution` | function fields: grid cells along the longer side (default 256, up to 2048) |
| `smooth` | shade with smooth normals (default `true`): exact slopes for functions, neighboring pixels for images |

- The image lies as if seen from above with -z up: its left edge at -x,
  its top edge at -z. With the usual camera (looking toward +z) its top
  is nearest; `rotate <0, 180, 0>` turns it to the far side.
- It is a surface (open underneath), not a solid: keep it out of CSG.
  Water is a separate `box` or `plane` with `transmission`.
- Material functions get world positions, so color by height (`p.y`) for
  snow lines and shores, or by slope with the same function's `fbm`.
- It is a mesh, so it renders on the GPU and exports to USD as one.
  `examples/terrain.ray` has both kinds: a valley from a function and an
  island from `maps/island.png`.

## Materials

```
material { color #c03020  roughness 0.3 }
material gold
material gold { roughness 0.4 }            // a preset, modified
```

| property | default | |
|---|---|---|
| `color` | 0.8 gray | base color, `checker(a, b, size)`, or a function of the point (below) |
| `roughness` | 0.5 | 0 = mirror-smooth, 1 = fully matte; or a function of the point (below) |
| `metallic` | 0 | 1 = metal (`color` tints reflections); or a function (below) |
| `transmission` | 0 | 1 = glass-like (`color` tints transmitted light); or a function (below) |
| `ior` | 1.5 | index of refraction for transmission (water 1.33, diamond 2.42) |
| `emission` | black | glow color; or a color function (below) |
| `emission_strength` | 1 | glow brightness (try 2–20) |
| `bump` | none | a height function of the point, in meters: fine relief without geometry (below) |
| `bump_strength` | 1 | multiplies the bump's height (0 turns it off) |
| `displace` | none | a height function of the point, in meters: moves the surface itself (below) |
| `base`, `top`, `amount` | | a layered material: `top` over `base` by `amount` (below) |

Presets: `white matte plastic rubber chrome mirror steel silver gold
copper brass glass water diamond`.

### Procedural colors

Give `color` a function of the point that returns a color (sRGB, like
`#rrggbb`; a number means gray). It is evaluated at every shading point, in
world space:

```
fn marble(p) = mix(#f4f1ea, #5c5a66, pow(0.5 + 0.5 * sin(p.x * 3 + 6 * fbm(p * 0.8, 5)), 6))
fn wood(p) = mix(#c08a50, #7a4a22, smoothstep(0.3, 0.7, (sqrt(p.x * p.x + p.z * p.z) * 12 + 2 * noise(p * 3)) % 1))
fn tiles(p) = select((floor(p.x) + floor(p.z)) % 2 == 0, #eeeeee, #333333)

plane { material { color marble  roughness 0.2 } }
```

### Bump

`bump` gives a surface fine relief (grain, mortar joints, ripples, bark)
without changing its shape. Give it a function of the point that returns a
**height in meters**, measured out along the surface: the renderer tilts the
shading normal by how that height changes (its gradient), so light and
shadow pick out the relief. Like colors, it is in world space.

```
fn grain(p) = 0.0005 * fbm(p * 300, 4)                 // sand, plaster: half a millimeter
fn ripples(p) = 0.002 * sin(length(<p.x, 0, p.z>) * 40)   // rings on water
let bw = 0.2   let bh = 0.1                             // bricks 20 × 10 cm
fn row(p) = floor(p.z / bh)
fn u(p) = p.x / bw + 0.5 * (row(p) % 2)
fn joint(p) = min(min(u(p) - floor(u(p)), 1 - u(p) + floor(u(p))) * bw, (p.z / bh - row(p)) * bh, (1 - p.z / bh + row(p)) * bh)
fn bricks(p) = 0.006 * smoothstep(0, 0.012, joint(p)) + 0.0008 * fbm(p * 50, 4)

plane { material { color #a5634a  roughness 0.8  bump bricks } }
sphere { center <0, 1, 0>  material water { bump ripples } }
```

What matters is the slope, not the height itself: a bump `0.001` high over
`0.01` across is a steep 1-in-10. Start small (millimeters) and raise
`bump_strength` until the relief reads. A function written for a color (0
to 1, or -1 to 1) works too, with `bump_strength` turning it into meters,
e.g. `bump marble  bump_strength 0.002`.

Bump only changes shading: silhouettes stay smooth and nothing casts a real
shadow, so it suits relief smaller than what the camera sees edge-on. For
bigger relief, model it (`isosurface`, `mesh`). The USD export gives Cycles
bump functions (and color functions) as graphs of its own math and noise
nodes, so Cycles computes the same relief. `rays view`, USD's preview
surface and the Cycles XML export ignore bump.

### Displacement

`displace` moves the surface itself: a height function of the point, in
meters along the surface's normal, like `bump`, but real geometry, so
relief casts shadows, hides what is behind it and breaks the outline.
Deep mortar joints, cobbles, rough stone, bark.

```
fn joints(p) = 0.01 * (smoothstep(0, 0.012, bjoint(p)) - 1)    // mortar 1 cm deep
fn grain(p) = 0.0008 * fbm(p * 70, 4)
box { min <-3, 0, 6>  max <3, 3, 6.3>  material { color brick_c  bump grain  displace joints } }
```

- Before rendering, every object whose material displaces is cut into
  triangles that look about `dicing` pixels across (`settings { dicing 1 }`
  is as fine as a pixel; the default 2 is plenty with denoising), finer
  near the camera and coarser far away, four times coarser out of view
  and on faces turned away. Then each corner moves by the function.
- Let relief cut **into** a surface (heights ≤ 0, as above): things set
  against it (a sign on a wall, a leaf on the ground) then stay in front.
- Displacement and bump go together: displace the relief the camera can
  see (joints, stones), bump the grain finer than a pixel.
- Corners move along the average of the faces' normals, so a box's edges
  round off by about the height.
- It costs memory: a wall filling the picture becomes a few hundred
  thousand triangles at 1280 × 720. Keep displaced shapes to what the
  camera sees (a floor needn't reach behind it); if a scene needs more
  than 24 million triangles, raise `dicing`.
- `displace` goes on a whole material: with layers, on the layered
  material (`material { base ...  top ...  amount ...  displace f }`).
- Exports write the displaced triangles themselves, so every renderer
  shows the same shape (Cycles' Hydra delegate would only bump it).
  `rays view` shows it too.

### Properties from functions

`roughness`, `metallic` and `transmission` also take a function of the
point returning a number, and `emission` a function returning a color (read
like a color function, then multiplied by `emission_strength`). Numbers are
clamped to 0..1 at each point (as in Cycles), so a function may overshoot to
make sharp edges. Uses: wet patches and puddles, polished wear, rust
eating into steel, frosted bands on glass, lit windows on a facade.

```
fn puddles(p) = smoothstep(0.1, 0.25, fbm(p * 0.8, 3))         // 0 in puddles
plane { material { color #6b6560  roughness puddles } }      // a mirror where it's wet

fn rust(p) = smoothstep(0.1, 0.4, fbm(p * 4, 4))                // 1 where rusted
fn steel(p) = mix(#9a9ea3, #7a3e1c, rust(p))
fn bare(p) = 1 - rust(p)
fn pitted(p) = mix(0.25, 0.9, rust(p))
box { material { color steel  metallic bare  roughness pitted } }

// lit windows: a grid of panes, some on and some off
fn pane(p) = step(0.15, (p.x * 2) % 1) * step(0.2, (p.y * 1.5) % 1)
fn lit(p) = step(0.6, cell(<p.x * 2, p.y * 1.5, 0>))
fn windows(p) = mix(#000000, #ffc070, pane(p) * lit(p))
box { size <6, 4, 0.2>  material { color #3a3a40  emission windows  emission_strength 4 } }
```

One function can drive several properties so they stay in step: wet
things are darker *and* glossier, rust is brown, rough *and* not metal.
Previews (`rays view`, USD's preview surface) use the plain defaults for
these properties. Glowing materials light their surroundings, but only
through bounced light, which is noisier than a real light (see Lights).

### Cell patterns

`cell`, `worley`, `worley_edge` and `worley_id` cut space into cells:
unit cubes for `cell`, Voronoi cells around scattered points for the
Worley ones. Scale the point to choose the cell size, and flatten it
(`<p.x, 0, p.z>`) so a floor's cells don't change with height:

```
// cobbles about 11 cm across: a shade per stone, rounded tops, sandy joints
fn cq(p) = <p.x, 0, p.z> * 9
fn joint(p) = 1 - smoothstep(0.02, 0.09, worley_edge(cq(p)))
fn cobble_color(p) = mix(mix(#57524c, #a39b8d, worley_id(cq(p))), #8a7a62, joint(p))
fn cobble_h(p) = 0.012 * sqrt(smoothstep(0, 0.3, worley_edge(cq(p))))
box { material { color cobble_color  bump cobble_h } }

// 10 cm tiles, each its own shade
fn tile(p) = mix(#1d4f7a, #3f7fae, cell(<p.x, p.y, 0> * 10))
```

They are Cycles' own White Noise and Voronoi textures, so exports render
the same cells. See `examples/cells.ray`.

### Images

`image("file.png", u, v)` reads a picture: PNG, JPEG and the other common
formats, 8 or 16 bits, grey or color, with or without alpha; paths are
relative to the scene file. You choose how it lies on the surface by
computing `u` and `v` from the point: `u` runs left to right across the
image, `v` from its bottom edge up, each 0..1 across it. Outside 0..1 the
image repeats. Between pixels the colors blend smoothly (bilinear).

```
// a 1.6 × 0.9 m picture on a wall facing -z, its lower-left corner at <-0.8, 1.1>
fn shown(p) = image("maps/lake.png", (p.x + 0.8) / 1.6, (p.y - 1.1) / 0.9)
box { min <-0.8, 1.1, 2.97>  max <0.8, 2, 3>  material { color shown } }

// a tiled floor texture, a repeat every 50 cm
fn floor_c(p) = image("maps/tiles.png", p.x / 0.5, p.z / 0.5)
// the same image's brightness as bump
fn floor_h(p) = 0.002 * image("maps/tiles.png", p.x / 0.5, p.z / 0.5).x
```

The result is the image's numbers as stored, a color like `#rrggbb`, so
`mix`, arithmetic and the other properties take it like any color:
`roughness`, `bump` or `metallic` can read a channel (`.x` red, `.y`
green, `.z` blue) or `image_alpha`. Each file is read once however often
it is used. Exports use Cycles' Image Texture (Linear, Repeat, Non-Color
data, alpha kept apart), so Cycles reads the same pixels. See
`examples/gallery.ray`.

### Layered materials

A material can be two materials blended: `top` over `base`, by an
`amount` from 0 (all base) to 1 (all top), a number or a function of the
point. Paint chipped off rusty steel, moss on stone, dirt over anything:
each layer is a whole material with its own color, roughness, metal, bump
and glow, so a glossy paint and a matte rust stay themselves where they
meet.

```
let steel = material { color #8d9096  metallic 1  roughness 0.3 }
let paint = material { color #3d5c46  roughness 0.4 }
fn painted(p) = smoothstep(0.08, 0.14, 0.5 * fbm(p * 9, 5) + p.y * 1.2 - 0.1)
box { material { base steel  top paint  amount painted } }

let stone = material { color #b9b2a5  roughness 0.8 }
let moss = material { color #2f4a1c  roughness 1 }
fn moss_on_top(p) = smoothstep(0.55, 0.75, p.y + 0.3 * fbm(p * 4, 4))
sphere { material { base stone  top moss  amount moss_on_top } }
```

`amount` defaults to 0.5 and is clamped to 0..1 at each point. Layers
nest: `base` or `top` can itself be a layered material. A layered
material only takes `base`, `top` and `amount`; set everything else in
the layers. This is Cycles' Mix Shader (and MaterialX's `mix`): exports
carry it exactly. Previews show one layer: the base, or the top when a
fixed `amount` is above one half.

## Tips for good images

- Put something under objects (`plane {}`) and give the scene a light
  (`sun` or `sphere_light`); the sky alone gives flat lighting.
- Rest objects on the floor: a sphere of radius r sits at `y = r`.
- `rays view scene.ray` opens a live 3D preview (drag to orbit, scroll to
  zoom) that updates every time the file is saved. Press C to print the
  current view as a `camera { ... }` block to paste into the scene.
- `rays render scene.ray --preview` gives a quick low-quality real render.
- With the denoiser (on by default), 32–64 `samples` is usually plenty;
  16 is fine for drafts. If the image looks blotchy or smeared rather than
  grainy, raise `samples`. `--no-denoise` shows the raw render.
- Too dark/bright: change light `power`/`strength` or `settings { exposure 1 }`.
