// GPU path tracer: a port of `render::radiance` (NEE + MIS, Russian
// roulette, denoiser guides) to f32 WGSL, tracing the scene's triangle
// meshes with hardware ray queries. `bsdf`, `lights` and `sky` follow the
// CPU modules of the same names line by line; keep them in step.
//
// The host appends `fn color_fn(k: u32, p: vec3f) -> vec3f`, an
// interpreter for the scene's runtime functions (see `gpu/funcgen.rs`).

enable wgpu_ray_query;

const PI: f32 = 3.14159265358979;
const NO_LIGHT: u32 = 0xffffffffu;
/// Instance masks: light bodies don't cast shadows on their own light.
const MASK_SOLID: u32 = 1u;
const MASK_ALL: u32 = 0xffu;
const DELTA_ALPHA: f32 = 1e-3;

struct Uniforms {
    cam_pos: vec4f, // w: aperture (lens radius)
    cam_u: vec4f,   // w: half width of the image plane at distance 1
    cam_v: vec4f,   // w: half height
    cam_w: vec4f,   // w: focus distance
    sky_a: vec4f,   // color / zenith; w: HDRI strength
    sky_b: vec4f,   // horizon; w: HDRI rotation (radians)
    sky_c: vec4f,   // ground
    width: u32,
    height: u32,
    sample: u32,
    bounces: u32,
    sky_kind: u32, // 0 color, 1 gradient, 2 HDRI
    hdri_w: u32,
    hdri_h: u32,
    num_lights: u32,
    clamp_max: f32,
    seed: u32,
    tex_table: u32, // where `prog` keeps its textures' table (see funcgen)
    _p1: u32,
}

struct Vertex {
    p: vec4f,
    n: vec4f,
}

struct Part {
    vertex_offset: u32,
    index_offset: u32,
    material: u32,
    light: u32,
}

struct Material {
    a: vec4f,        // color (or checker's first); w: checker size
    b: vec4f,        // checker's second color
    emission: vec4f,
    params: vec4f,   // metallic, roughness, transmission, ior
    kind: u32,       // 0 solid, 1 checker, 2 function, 3 layered (see shading_material)
    func: u32,
    bump: u32,       // 1 + index of the bump function; 0 for none
    rough: u32,      // 1 + index of the roughness function; 0 for none
    metal: u32,      // the same for metallic,
    trans: u32,      // transmission
    emit: u32,       // and the emission color (times emission.xyz)
    _p2: u32,
}

struct Light {
    kind: u32, // 0 point, 1 sun, 2 sphere, 3 rect, 4 disk
    _p0: u32,
    _p1: u32,
    _p2: u32,
    a: vec4f,     // position / direction / center
    b: vec4f,     // sun: (strength, cos of half-angle, 1 - that); sphere: (radius); rect: u; disk: normal
    c: vec4f,     // rect: v; disk: (radius)
    color: vec4f, // w: power
    rad: vec4f,   // area lights' surface radiance
}

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var accel: acceleration_structure;
@group(0) @binding(2) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(3) var<storage, read> indices: array<u32>;
@group(0) @binding(4) var<storage, read> parts: array<Part>;
@group(0) @binding(5) var<storage, read> materials: array<Material>;
@group(0) @binding(6) var<storage, read> lights: array<Light>;
@group(0) @binding(7) var<storage, read> hdri: array<f32>;
/// Sums over samples: color, then albedo, then normal (w × h each).
@group(0) @binding(8) var<storage, read_write> accum: array<vec4f>;
/// Runtime functions as a program for `color_fn` (see `gpu::funcgen`).
@group(0) @binding(9) var<storage, read> prog: array<u32>;

// ---------------------------------------------------------------- random

var<private> rng: u32;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rnd() -> f32 {
    rng = pcg(rng);
    return f32(rng >> 8u) * (1.0 / 16777216.0);
}

fn rnd2() -> vec2f {
    let a = rnd();
    return vec2f(a, rnd());
}

// ---------------------------------------------------------------- sampling

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

/// Orthonormal basis around `n` (Duff et al. 2017): returns (t, b).
fn basis_t(n: vec3f) -> vec3f {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    return vec3f(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
}

fn basis_b(n: vec3f) -> vec3f {
    let sign = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    return vec3f(b, sign + n.y * n.y * a, -n.y);
}

fn to_world(l: vec3f, n: vec3f) -> vec3f {
    return basis_t(n) * l.x + basis_b(n) * l.y + n * l.z;
}

fn cosine_hemisphere(s: vec2f) -> vec3f {
    let r = sqrt(s.x);
    let phi = 2.0 * PI * s.y;
    return vec3f(r * cos(phi), r * sin(phi), sqrt(max(1.0 - s.x, 0.0)));
}

/// `one_minus` is 1 - cos of the half-angle, passed in so tiny cones (the
/// sun) keep their precision: GPU `cos` is too coarse for it.
fn uniform_cone(s: vec2f, one_minus: f32) -> vec3f {
    let t = s.x * one_minus;
    let cos_t = 1.0 - t;
    let sin_t = sqrt(max(t * (2.0 - t), 0.0));
    let phi = 2.0 * PI * s.y;
    return vec3f(sin_t * cos(phi), sin_t * sin(phi), cos_t);
}

fn concentric_disk(s: vec2f) -> vec2f {
    let a = 2.0 * s.x - 1.0;
    let b = 2.0 * s.y - 1.0;
    if a == 0.0 && b == 0.0 {
        return vec2f(0.0);
    }
    var r: f32;
    var theta: f32;
    if abs(a) > abs(b) {
        r = a;
        theta = PI / 4.0 * (b / a);
    } else {
        r = b;
        theta = PI / 2.0 - PI / 4.0 * (a / b);
    }
    return vec2f(r * cos(theta), r * sin(theta));
}

fn power_heuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    if a2 + b2 == 0.0 {
        return 0.0;
    }
    return a2 / (a2 + b2);
}

fn finite3(c: vec3f) -> bool {
    return all(abs(c) <= vec3f(3.0e38));
}

// ---------------------------------------------------------------- tracing

struct Hit {
    found: bool,
    t: f32,
    p: vec3f,
    /// Geometric normal, outward (triangles are counter-clockwise from outside).
    ng: vec3f,
    /// Interpolated shading normal, outward.
    ns: vec3f,
    /// Largest coordinate magnitude involved in the hit (triangle vertices,
    /// point): hardware intersection errors scale with it.
    scale: f32,
    material: u32,
    light: u32,
}

fn xform_normal(w2o: mat4x3f, n: vec3f) -> vec3f {
    // the inverse transpose of object-to-world is the transpose of world-to-object
    let v = vec3f(dot(w2o[0], n), dot(w2o[1], n), dot(w2o[2], n));
    let l2 = dot(v, v);
    return select(vec3f(0.0, 1.0, 0.0), v * inverseSqrt(l2), l2 > 0.0);
}

fn trace(o: vec3f, d: vec3f) -> Hit {
    var hit: Hit;
    hit.found = false;
    var rq: ray_query;
    rayQueryInitialize(&rq, accel, RayDesc(RAY_FLAG_FORCE_OPAQUE, MASK_ALL, 0.0, 1e30, o, d));
    rayQueryProceed(&rq);
    let x = rayQueryGetCommittedIntersection(&rq);
    if x.kind == RAY_QUERY_INTERSECTION_NONE {
        return hit;
    }
    let part = parts[x.instance_custom_data];
    let i = part.index_offset + 3u * x.primitive_index;
    let v0 = vertices[part.vertex_offset + indices[i]];
    let v1 = vertices[part.vertex_offset + indices[i + 1u]];
    let v2 = vertices[part.vertex_offset + indices[i + 2u]];
    let bc = x.barycentrics;
    let ng = cross(v1.p.xyz - v0.p.xyz, v2.p.xyz - v0.p.xyz);
    let ns = v0.n.xyz * (1.0 - bc.x - bc.y) + v1.n.xyz * bc.x + v2.n.xyz * bc.y;
    hit.found = true;
    hit.t = x.t;
    hit.p = o + d * x.t;
    hit.ng = xform_normal(x.world_to_object, ng);
    hit.ns = hit.ng;
    if dot(ns, ns) > 1e-12 {
        hit.ns = xform_normal(x.world_to_object, ns);
    }
    let m0 = max(abs(v0.p.xyz), max(abs(v1.p.xyz), abs(v2.p.xyz)));
    let m1 = abs(hit.p);
    hit.scale = max(max(m0.x, max(m0.y, m0.z)), max(m1.x, max(m1.y, m1.z)));
    hit.material = part.material;
    hit.light = part.light;
    return hit;
}

fn occluded(o: vec3f, d: vec3f, tmax: f32) -> bool {
    var rq: ray_query;
    let flags = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT;
    rayQueryInitialize(&rq, accel, RayDesc(flags, MASK_SOLID, 0.0, tmax, o, d));
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE;
}

/// Offset a ray origin off the surface, to the side `dir` points to;
/// `scale` is the hit's coordinate magnitude (`Hit::scale`). Big triangles
/// (the squares that stand in for infinite planes) need bigger offsets.
fn offset(p: vec3f, n: vec3f, dir: vec3f, scale: f32) -> vec3f {
    let eps = 4e-6 * scale + 2e-5;
    return p + n * select(-eps, eps, dot(dir, n) > 0.0);
}

// ---------------------------------------------------------------- materials

fn srgb_to_linear(c: vec3f) -> vec3f {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3f(2.4));
    return select(hi, lo, c <= vec3f(0.04045));
}

// A function's number clamped to [0, 1], NaN → 0 (Cycles' saturatef), or
// `plain` when there is no function (`k` = 0).
fn unit_fn(k: u32, plain: f32, p: vec3f) -> f32 {
    if k == 0u {
        return plain;
    }
    let r = color_fn(k - 1u, p).x;
    return select(0.0, clamp(r, 0.0, 1.0), r == r);
}

// A color function's linear color, as `scene::function_color`.
fn fn_color(k: u32, p: vec3f) -> vec3f {
    var c = color_fn(k, p);
    if !finite3(c) {
        c = vec3f(0.0);
    }
    return srgb_to_linear(clamp(c, vec3f(0.0), vec3f(1.0)));
}

fn emission_at(m: Material, p: vec3f) -> vec3f {
    if m.emit == 0u {
        return m.emission.xyz;
    }
    return m.emission.xyz * fn_color(m.emit - 1u, p);
}

// A layered material (kind 3: a.x amount, func = 1 + amount function,
// `bump` = base index, `rough` = top index) picks its top with probability
// `amount`, recursively, as `Scene::shading_material` does.
fn shading_material(i: u32, p: vec3f) -> Material {
    var m = materials[i];
    for (var depth = 0u; depth < MAX_LAYER_DEPTH && m.kind == 3u; depth++) {
        let amount = unit_fn(m.func, m.a.x, p);
        m = materials[select(m.bump, m.rough, rnd() < amount)];
    }
    if m.kind == 3u {
        // Past MAX_LAYER_DEPTH, match `Material::default()` without aliasing layer indices.
        var safe: Material;
        safe.a = vec4f(0.8, 0.8, 0.8, 0.0);
        safe.params = vec4f(0.0, 0.5, 0.0, 1.5);
        return safe;
    }
    return m;
}

fn base_color(m: Material, p: vec3f) -> vec3f {
    switch m.kind {
        case 1u: {
            let q = floor(p / m.a.w);
            let s = q.x + q.y + q.z;
            if s - 2.0 * floor(s / 2.0) < 0.5 {
                return m.a.xyz;
            }
            return m.b.xyz;
        }
        case 2u: {
            return fn_color(m.func, p);
        }
        default: {
            return m.a.xyz;
        }
    }
}

/// Gradient of a bump height function, by central differences (the CPU
/// differentiates exactly). The step grows with the coordinates, since f32
/// points far from the origin are coarser.
fn bump_grad(k: u32, p: vec3f) -> vec3f {
    let e = 2e-5 * max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z))));
    let dx = color_fn(k, p + vec3f(e, 0.0, 0.0)).x - color_fn(k, p - vec3f(e, 0.0, 0.0)).x;
    let dy = color_fn(k, p + vec3f(0.0, e, 0.0)).x - color_fn(k, p - vec3f(0.0, e, 0.0)).x;
    let dz = color_fn(k, p + vec3f(0.0, 0.0, e)).x - color_fn(k, p - vec3f(0.0, 0.0, e)).x;
    return vec3f(dx, dy, dz) / (2.0 * e);
}

/// As `bsdf::bump_normal`.
fn bump_normal(n: vec3f, g: vec3f, wo: vec3f) -> vec3f {
    if !finite3(g) {
        return n;
    }
    let ns = normalize(n - (g - n * dot(g, n)));
    let min_cos = 0.05;
    let c = dot(ns, wo);
    if c >= min_cos {
        return ns;
    }
    return normalize(ns + wo * (min_cos - c));
}

// Mirrors and clear glass: the denoiser guides describe what they show
// (roughness < 0.1 ⇔ alpha < 0.01).
fn see_through(b: Bsdf) -> bool {
    return b.alpha < 0.01 && ((1.0 - b.metallic) * b.transmission >= 0.5 || b.metallic >= 0.5);
}

// ---------------------------------------------------------------- bsdf

struct Bsdf {
    n: vec3f,
    ng: vec3f,
    albedo: vec3f,
    metallic: f32,
    alpha: f32,
    transmission: f32,
    eta: f32,
    p_trans: f32,
    p_spec: f32,
}

struct BsdfSample {
    ok: bool,
    wi: vec3f,
    weight: vec3f,
    pdf: f32,
    delta: bool,
}

struct Eval {
    f: vec3f,
    pdf: f32,
}

fn schlick(f0: vec3f, cos: f32) -> vec3f {
    let m = clamp(1.0 - cos, 0.0, 1.0);
    let m5 = m * m * m * m * m;
    return f0 + (vec3f(1.0) - f0) * m5;
}

fn fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = (1.0 - cos_i * cos_i) / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0;
    }
    let cos_t = sqrt(1.0 - sin2_t);
    let rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    let rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    return 0.5 * (rs * rs + rp * rp);
}

fn ggx_d(n_h: f32, a2: f32) -> f32 {
    let d = n_h * n_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn ggx_g1(n_v: f32, a2: f32) -> f32 {
    return 2.0 * n_v / (n_v + sqrt(a2 + (1.0 - a2) * n_v * n_v));
}

fn sample_ggx_vndf(n: vec3f, wo: vec3f, alpha: f32, s: vec2f) -> vec3f {
    let t = basis_t(n);
    let b = basis_b(n);
    let v = vec3f(dot(wo, t), dot(wo, b), max(dot(wo, n), 1e-6));
    let vh = normalize(vec3f(alpha * v.x, alpha * v.y, v.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3f(1.0, 0.0, 0.0), vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 0.0);
    let t2 = cross(vh, t1);
    let r = sqrt(s.x);
    let phi = 2.0 * PI * s.y;
    let p1 = r * cos(phi);
    let k = 0.5 * (1.0 + vh.z);
    let p2 = (1.0 - k) * sqrt(max(1.0 - p1 * p1, 0.0)) + k * r * sin(phi);
    let nh = t1 * p1 + t2 * p2 + vh * sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0));
    let ne = normalize(vec3f(alpha * nh.x, alpha * nh.y, max(nh.z, 0.0)));
    return normalize(t * ne.x + b * ne.y + n * ne.z);
}

fn reflect_about(v: vec3f, n: vec3f) -> vec3f {
    return 2.0 * dot(v, n) * n - v;
}

/// `n` is the shading normal on the viewer's side; `front` says whether the
/// viewer is outside the solid.
fn make_bsdf(m: Material, p: vec3f, n_in: vec3f, ng: vec3f, front: bool, wo: vec3f) -> Bsdf {
    var b: Bsdf;
    let metallic = unit_fn(m.metal, m.params.x, p);
    let roughness = unit_fn(m.rough, m.params.y, p);
    let transmission = unit_fn(m.trans, m.params.z, p);
    var n = n_in;
    if m.bump != 0u {
        n = bump_normal(n, bump_grad(m.bump - 1u, p), wo);
    }
    b.n = n;
    b.ng = ng;
    b.albedo = base_color(m, p);
    b.metallic = metallic;
    b.alpha = max(roughness * roughness, 1e-4);
    b.transmission = transmission;
    b.eta = select(1.0 / m.params.w, m.params.w, front);
    b.p_trans = (1.0 - metallic) * transmission;
    let n_v = max(dot(n, wo), 1e-6);
    let spec_f = schlick(mix(vec3f(0.04), b.albedo, metallic), n_v);
    let w_spec = max(luminance(spec_f), 0.15);
    let w_diff = (1.0 - metallic) * (1.0 - transmission) * luminance(b.albedo);
    b.p_spec = select(1.0, w_spec / (w_spec + w_diff), w_spec + w_diff > 0.0);
    return b;
}

fn spec_is_delta(b: Bsdf) -> bool {
    return b.alpha < DELTA_ALPHA;
}

fn bsdf_eval(b: Bsdf, wo: vec3f, wi: vec3f) -> Eval {
    var e: Eval;
    e.f = vec3f(0.0);
    e.pdf = 0.0;
    let n_v = dot(b.n, wo);
    let n_l = dot(b.n, wi);
    if n_l <= 0.0 || n_v <= 0.0 || dot(b.ng, wi) <= 0.0 {
        return e;
    }
    let p_opaque = 1.0 - b.p_trans;
    let w_opaque = 1.0 - (1.0 - b.metallic) * b.transmission;
    let w_diff = (1.0 - b.metallic) * (1.0 - b.transmission);

    let fd = schlick(vec3f(0.04), n_v).x;
    e.f += b.albedo * (w_diff * (1.0 - fd) / PI * n_l);
    e.pdf += p_opaque * (1.0 - b.p_spec) * n_l / PI;

    if !spec_is_delta(b) {
        let h = normalize(wo + wi);
        let n_h = max(dot(b.n, h), 0.0);
        let v_h = max(dot(wo, h), 1e-9);
        let a2 = b.alpha * b.alpha;
        let d = ggx_d(n_h, a2);
        let g1_v = ggx_g1(n_v, a2);
        let g = g1_v * ggx_g1(n_l, a2);
        let fr = schlick(mix(vec3f(0.04), b.albedo, b.metallic), v_h);
        e.f += fr * (w_opaque * d * g / (4.0 * n_v));
        e.pdf += p_opaque * b.p_spec * g1_v * d / (4.0 * n_v);
    }
    return e;
}

fn sample_dielectric(b: Bsdf, wo: vec3f) -> BsdfSample {
    var s: BsdfSample;
    s.ok = false;
    var h = b.n;
    if b.alpha >= DELTA_ALPHA {
        h = sample_ggx_vndf(b.n, wo, b.alpha, rnd2());
    }
    let cos_i = dot(wo, h);
    if cos_i <= 0.0 {
        return s;
    }
    let fr = fresnel_dielectric(cos_i, b.eta);
    let a2 = b.alpha * b.alpha;
    var wi: vec3f;
    var tint = vec3f(1.0);
    let reflected = rnd() < fr;
    if reflected {
        wi = reflect_about(wo, h);
    } else {
        let sin2_t = (1.0 - cos_i * cos_i) / (b.eta * b.eta);
        let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
        wi = -wo / b.eta + (cos_i / b.eta - cos_t) * h;
        tint = b.albedo;
    }
    // reflections stay outside the surface, refractions go in
    if (dot(b.ng, wi) > 0.0) != reflected || (dot(b.n, wi) > 0.0) != reflected {
        return s;
    }
    var weight = tint;
    if b.alpha >= DELTA_ALPHA {
        let n_l = abs(dot(b.n, wi));
        weight *= ggx_g1(max(n_l, 1e-6), a2);
    }
    s.ok = true;
    s.wi = normalize(wi);
    s.weight = weight;
    s.pdf = 0.0;
    s.delta = true;
    return s;
}

fn bsdf_sample(b: Bsdf, wo: vec3f) -> BsdfSample {
    var s: BsdfSample;
    s.ok = false;
    var x = rnd();
    if x < b.p_trans {
        return sample_dielectric(b, wo);
    }
    let p_opaque = 1.0 - b.p_trans;
    let w_opaque = 1.0 - (1.0 - b.metallic) * b.transmission;
    x = (x - b.p_trans) / p_opaque;
    var wi: vec3f;
    if x < b.p_spec {
        if spec_is_delta(b) {
            wi = reflect_about(wo, b.n);
            if dot(b.n, wi) <= 0.0 || dot(b.ng, wi) <= 0.0 {
                return s;
            }
            let fr = schlick(mix(vec3f(0.04), b.albedo, b.metallic), max(dot(wo, b.n), 0.0));
            s.ok = true;
            s.wi = wi;
            s.weight = fr * (w_opaque / (p_opaque * b.p_spec));
            s.pdf = 0.0;
            s.delta = true;
            return s;
        }
        let h = sample_ggx_vndf(b.n, wo, b.alpha, rnd2());
        wi = reflect_about(wo, h);
    } else {
        wi = to_world(cosine_hemisphere(rnd2()), b.n);
    }
    let e = bsdf_eval(b, wo, wi);
    if e.pdf <= 0.0 {
        return s;
    }
    s.ok = true;
    s.wi = wi;
    s.weight = e.f / e.pdf;
    s.pdf = e.pdf;
    s.delta = false;
    return s;
}

fn has_smooth_lobes(b: Bsdf) -> bool {
    return b.p_trans < 1.0 && (!spec_is_delta(b) || (1.0 - b.metallic) * (1.0 - b.transmission) > 0.0);
}

// ---------------------------------------------------------------- lights

struct LightSample {
    ok: bool,
    wi: vec3f,
    li: vec3f,
    pdf: f32,
    dist: f32,
}

const INF: f32 = 1e30;
/// Reach of rays to infinitely distant lights; past this, drivers may misbehave.
const FAR: f32 = 1e7;

/// (cos_max, 1 - cos_max) of a sphere seen from distance d; x < 0 if inside.
fn sphere_cone(radius: f32, d: f32) -> vec2f {
    if d <= radius * 1.0001 {
        return vec2f(-1.0, 0.0);
    }
    let sin2 = (radius / d) * (radius / d);
    let cos_max = sqrt(1.0 - sin2);
    return vec2f(cos_max, sin2 / (1.0 + cos_max));
}

fn area_sample(l: Light, p: vec3f, q: vec3f, n: vec3f, area: f32) -> LightSample {
    var s: LightSample;
    s.ok = false;
    let v = q - p;
    let d = length(v);
    if d <= 0.0 {
        return s;
    }
    let wi = v / d;
    let cos = -dot(wi, normalize(n));
    if cos <= 1e-8 {
        return s;
    }
    let pdf = d * d / (area * cos);
    s.ok = true;
    s.wi = wi;
    s.li = l.rad.xyz / pdf;
    s.pdf = pdf;
    s.dist = d;
    return s;
}

fn sample_light(l: Light, p: vec3f) -> LightSample {
    var s: LightSample;
    s.ok = false;
    switch l.kind {
        case 0u: {
            let v = l.a.xyz - p;
            let d2 = dot(v, v);
            let d = sqrt(d2);
            s.ok = true;
            s.wi = v / d;
            s.li = l.color.xyz * (l.color.w / (4.0 * PI) / d2);
            s.pdf = 0.0;
            s.dist = d;
        }
        case 1u: {
            s.ok = true;
            s.li = l.color.xyz * l.b.x;
            s.dist = INF;
            if l.b.z <= 0.0 {
                s.wi = l.a.xyz;
                s.pdf = 0.0;
            } else {
                s.wi = to_world(uniform_cone(rnd2(), l.b.z), l.a.xyz);
                s.pdf = 1.0 / (2.0 * PI * l.b.z);
            }
        }
        case 2u: {
            let radius = l.b.x;
            let v = l.a.xyz - p;
            let d = length(v);
            let cone = sphere_cone(radius, d);
            if cone.x < 0.0 {
                return s;
            }
            let wi = to_world(uniform_cone(rnd2(), cone.y), v / d);
            let b = dot(wi, v);
            let disc = max(b * b - (d * d - radius * radius), 0.0);
            let pdf = 1.0 / (2.0 * PI * cone.y);
            s.ok = true;
            s.wi = wi;
            s.dist = b - sqrt(disc);
            s.pdf = pdf;
            s.li = l.rad.xyz / pdf;
        }
        case 3u: {
            let r = rnd2();
            let q = l.a.xyz + l.b.xyz * (2.0 * r.x - 1.0) + l.c.xyz * (2.0 * r.y - 1.0);
            let n = cross(l.b.xyz, l.c.xyz);
            return area_sample(l, p, q, n, 4.0 * length(n));
        }
        case 4u: {
            let r = rnd2();
            let n = l.b.xyz;
            let radius = l.c.x;
            let rr = radius * sqrt(r.x);
            let phi = 2.0 * PI * r.y;
            let q = l.a.xyz + (basis_t(n) * cos(phi) + basis_b(n) * sin(phi)) * rr;
            return area_sample(l, p, q, n, PI * radius * radius);
        }
        default: {}
    }
    return s;
}

fn lit_side(l: Light, n: vec3f, d: vec3f) -> bool {
    switch l.kind {
        case 3u: {
            return dot(cross(l.b.xyz, l.c.xyz), d) < 0.0;
        }
        case 4u: {
            return dot(l.b.xyz, d) < 0.0;
        }
        default: {
            return dot(n, d) < 0.0;
        }
    }
}

fn flat_pdf(p: vec3f, q: vec3f, n: vec3f, area: f32) -> f32 {
    let v = q - p;
    let d2 = dot(v, v);
    if d2 <= 0.0 {
        return 0.0;
    }
    let cos = abs(dot(v / sqrt(d2), normalize(n)));
    if cos <= 1e-8 {
        return 0.0;
    }
    return d2 / (area * cos);
}

fn light_pdf(l: Light, p: vec3f, q: vec3f) -> f32 {
    switch l.kind {
        case 2u: {
            let cone = sphere_cone(l.b.x, length(l.a.xyz - p));
            if cone.x < 0.0 {
                return 0.0;
            }
            return 1.0 / (2.0 * PI * cone.y);
        }
        case 3u: {
            let n = cross(l.b.xyz, l.c.xyz);
            return flat_pdf(p, q, n, 4.0 * length(n));
        }
        case 4u: {
            return flat_pdf(p, q, l.b.xyz, PI * l.c.x * l.c.x);
        }
        default: {
            return 0.0;
        }
    }
}

// ---------------------------------------------------------------- sky

fn sky(d: vec3f) -> vec3f {
    switch u.sky_kind {
        case 1u: {
            if d.y >= 0.0 {
                return mix(u.sky_b.xyz, u.sky_a.xyz, pow(d.y, 0.6));
            }
            return mix(u.sky_b.xyz, u.sky_c.xyz, min(-d.y * 6.0, 1.0));
        }
        case 2u: {
            let phi = atan2(d.x, -d.z) + u.sky_b.w;
            let uu = fract(phi / (2.0 * PI) + 0.5);
            let vv = acos(clamp(d.y, -1.0, 1.0)) / PI;
            let x = min(u32(uu * f32(u.hdri_w)), u.hdri_w - 1u);
            let y = min(u32(vv * f32(u.hdri_h)), u.hdri_h - 1u);
            let i = (y * u.hdri_w + x) * 3u;
            return vec3f(hdri[i], hdri[i + 1u], hdri[i + 2u]) * u.sky_a.w;
        }
        default: {
            return u.sky_a.xyz;
        }
    }
}

// ---------------------------------------------------------------- integrator

struct Result {
    l: vec3f,
    albedo: vec3f,
    normal: vec3f,
}

fn clamp_indirect(c: vec3f, depth: u32) -> vec3f {
    if depth == 0u || u.clamp_max <= 0.0 {
        return c;
    }
    let m = max(c.x, max(c.y, c.z));
    if m > u.clamp_max {
        return c * (u.clamp_max / m);
    }
    return c;
}

fn radiance(o_in: vec3f, d_in: vec3f) -> Result {
    var o = o_in;
    var d = d_in;
    var has_aux = false;
    var aux_albedo = vec3f(0.0);
    var aux_normal = vec3f(0.0);
    var aux_tint = vec3f(1.0);
    var l = vec3f(0.0);
    var beta = vec3f(1.0);
    var prev_pdf = 0.0;
    var prev_delta = true;
    var prev_p = o;

    for (var depth = 0u; depth <= u.bounces; depth++) {
        let hit = trace(o, d);
        if !hit.found {
            var e = sky(d);
            for (var i = 0u; i < u.num_lights; i++) {
                let lt = lights[i];
                if lt.kind != 1u {
                    continue;
                }
                if lt.b.z <= 0.0 {
                    continue;
                }
                let diff = d - lt.a.xyz;
                if 0.5 * dot(diff, diff) <= lt.b.z {
                    let pdf = 1.0 / (2.0 * PI * lt.b.z);
                    let w = select(power_heuristic(prev_pdf, pdf), 1.0, prev_delta);
                    e += lt.color.xyz * lt.b.x * pdf * w;
                }
            }
            l += clamp_indirect(beta * e, depth);
            if !has_aux {
                has_aux = true;
                aux_albedo = clamp(aux_tint * e, vec3f(0.0), vec3f(1.0));
                aux_normal = vec3f(0.0);
            }
            break;
        }

        // Patterns (checker cells) change right at surfaces such as y = 0,
        // where f32 hit points fall on either side: look just outside.
        let pattern_p = hit.p + hit.ng * (4e-6 * hit.scale + 2e-5);
        let mat = shading_material(hit.material, pattern_p);

        if hit.light != NO_LIGHT {
            if !has_aux {
                has_aux = true;
                aux_albedo = min(aux_tint, vec3f(1.0));
                aux_normal = -d;
            }
            let lt = lights[hit.light];
            if lit_side(lt, hit.ng, d) {
                let w = select(power_heuristic(prev_pdf, light_pdf(lt, prev_p, hit.p)), 1.0, prev_delta);
                l += clamp_indirect(beta * mat.emission.xyz * w, depth);
            }
            break;
        }
        let emission = emission_at(mat, pattern_p);
        if any(emission != vec3f(0.0)) {
            l += clamp_indirect(beta * emission, depth);
        }
        if depth == u.bounces {
            break;
        }

        let wo = -d;
        let front = dot(hit.ng, wo) >= 0.0;
        let ng = select(-hit.ng, hit.ng, front);
        var n = select(-hit.ns, hit.ns, front);
        if dot(n, wo) <= 0.0 {
            n = ng; // the interpolated normal faces away: fall back to the facet
        }
        let b = make_bsdf(mat, pattern_p, n, ng, front, wo);
        if !has_aux {
            if see_through(b) && depth < 4u {
                aux_tint *= b.albedo;
            } else {
                has_aux = true;
                var albedo = b.albedo;
                if any(emission != vec3f(0.0)) {
                    albedo = min(emission, vec3f(1.0));
                }
                aux_albedo = aux_tint * albedo;
                aux_normal = b.n;
            }
        }

        if has_smooth_lobes(b) {
            for (var i = 0u; i < u.num_lights; i++) {
                let lt = lights[i];
                let ls = sample_light(lt, hit.p);
                if !ls.ok {
                    continue;
                }
                let e = bsdf_eval(b, wo, ls.wi);
                if all(e.f == vec3f(0.0)) {
                    continue;
                }
                // shadow rays leave from the facet, not the smooth surface
                if dot(ls.wi, ng) <= 0.0 && b.p_trans <= 0.0 {
                    continue;
                }
                let so = offset(hit.p, ng, ls.wi, hit.scale);
                var tmax = FAR;
                if ls.dist < INF {
                    tmax = ls.dist * (1.0 - 1e-4);
                }
                if occluded(so, ls.wi, tmax) {
                    continue;
                }
                let w = select(power_heuristic(ls.pdf, e.pdf), 1.0, ls.pdf == 0.0);
                l += clamp_indirect(beta * e.f * ls.li * w, depth);
            }
        }

        let s = bsdf_sample(b, wo);
        if !s.ok {
            break;
        }
        beta *= s.weight;
        prev_pdf = s.pdf;
        prev_delta = s.delta;
        prev_p = hit.p;
        o = offset(hit.p, ng, s.wi, hit.scale);
        d = s.wi;

        if depth >= 3u {
            let q = clamp(luminance(beta), 0.05, 0.95);
            if rnd() > q {
                break;
            }
            beta /= q;
        }
    }
    var r: Result;
    r.l = l;
    if has_aux {
        r.albedo = aux_albedo;
        r.normal = aux_normal;
    } else {
        r.albedo = min(aux_tint, vec3f(1.0));
        r.normal = vec3f(0.0);
    }
    return r;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.width || gid.y >= u.height {
        return;
    }
    let pix = gid.y * u.width + gid.x;
    rng = pcg(pix ^ pcg(u.sample ^ pcg(u.seed + 0x9e3779b9u)));

    let j = rnd2();
    let sx = 2.0 * (f32(gid.x) + j.x) / f32(u.width) - 1.0;
    let sy = 1.0 - 2.0 * (f32(gid.y) + j.y) / f32(u.height);
    var o = u.cam_pos.xyz;
    var d = normalize(u.cam_u.xyz * (sx * u.cam_u.w) + u.cam_v.xyz * (sy * u.cam_v.w) - u.cam_w.xyz);
    if u.cam_pos.w > 0.0 {
        let focus = o + d * (u.cam_w.w / dot(d, -u.cam_w.xyz));
        let lens = concentric_disk(rnd2()) * u.cam_pos.w;
        o = o + u.cam_u.xyz * lens.x + u.cam_v.xyz * lens.y;
        d = normalize(focus - o);
    }

    let r = radiance(o, d);
    let n = u.width * u.height;
    if finite3(r.l) {
        accum[pix] += vec4f(r.l, 1.0);
    }
    if finite3(r.albedo) {
        accum[n + pix] += vec4f(r.albedo, 0.0);
    }
    if finite3(r.normal) {
        accum[2u * n + pix] += vec4f(r.normal, 0.0);
    }
}
