//! Tests for the language front end, through the public `compile`. Error
//! messages matter most: they are how AI authors find their mistakes.

use glam::{DMat4, DVec3};

use super::compile;
use super::lower::srgb_to_linear;
use crate::scene::*;

fn ok(src: &str) -> Scene {
    compile(src).unwrap_or_else(|e| panic!("should compile:\n{}", e.render("test.ray", src)))
}

/// Compile a broken scene; check the position, and that the rendered error
/// contains each of `needles`.
#[track_caller]
fn fails(src: &str, line: usize, col: usize, needles: &[&str]) {
    let e = compile(src).expect_err("should not compile");
    let text = e.render("test.ray", src);
    assert_eq!((e.span.line, e.span.col), (line, col), "{text}");
    for n in needles {
        assert!(text.contains(n), "expected `{n}` in:\n{text}");
    }
}

fn transform(n: &Node) -> DMat4 {
    match n {
        Node::Primitive { transform, .. } => *transform,
        _ => panic!("not a primitive: {n:?}"),
    }
}

/// Evaluate a numeric expression by way of a sphere's x position.
#[track_caller]
fn num(expr: &str) -> f64 {
    let s = ok(&format!("sphere {{ center <({expr}), 0, 0> }}"));
    transform(&s.objects[0]).w_axis.x
}

#[track_caller]
fn near_by(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} != {b}");
}

#[track_caller]
fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

// ---- expressions and statements ----------------------------------------

#[test]
fn arithmetic() {
    near(num("1 + 2 * 3"), 7.0);
    near(num("(1 + 2) * 3"), 9.0);
    near(num("10 - 4 - 3"), 3.0);
    near(num("-2 * -3"), 6.0);
    near(num("-1 % 3"), 2.0); // remainder wraps, for cyclic patterns
    near(num("1.5e2 + .5"), 150.5);
    near(num("<1, 2, 3>.y + [4, 5][-1]"), 7.0);
    near(num("dot(<1, 2, 3> * 2, <1, 0, 1>)"), 8.0);
    near(num("clamp(5, 0, 2) + mix(0, 10, 0.5) + max(1, 3, 2)"), 10.0);
}

#[test]
fn comments_are_skipped() {
    assert_eq!(ok("// sphere {}\n/* sphere {}\n */ sphere { }").objects.len(), 1);
}

#[test]
fn loops_and_conditionals() {
    assert_eq!(ok("for i in 0..5 { if i % 2 == 0 { sphere { } } else { box { } box { } } }").objects.len(), 7);
    assert_eq!(ok("for c in [#f00, #0f0] { sphere { material { color c } } }").objects.len(), 2);
    assert_eq!(ok("for i in 3..0 { sphere { } }").objects.len(), 0);
}

#[test]
fn functions() {
    let s = ok("fn ball(x) = sphere { center <x, 0, 0> }\nball(3)");
    near(transform(&s.objects[0]).w_axis.x, 3.0);
    let s = ok("fn pair(x) = [sphere { }, box { }]\npair(0)");
    assert_eq!(s.objects.len(), 2);
}

#[test]
fn variables_are_lexically_scoped() {
    let s = ok("let x = 1\nfn f() = x\nfor i in 0..1 { let x = 5 }\nif true { let x = 9 sphere { center <f(), x, 0> } }");
    let p = transform(&s.objects[0]).w_axis;
    assert_eq!((p.x, p.y), (1.0, 9.0));
}

#[test]
fn copies_override_properties_and_accumulate_transforms() {
    let s = ok("let b = sphere { radius 1 translate <1, 0, 0> }\nb { radius 2 translate <0, 3, 0> }\nb { }");
    let m = transform(&s.objects[0]);
    assert_eq!((m.w_axis.x, m.w_axis.y, m.x_axis.x), (1.0, 3.0, 2.0));
    assert_eq!(transform(&s.objects[1]).x_axis.x, 1.0, "the original is untouched");
}

// ---- lowering ------------------------------------------------------------

#[test]
fn transforms_apply_in_order() {
    let at = |t: &str| transform(&ok(&format!("sphere {{ {t} }}")).objects[0]).w_axis.truncate();
    assert!((at("translate <1, 0, 0> rotate <0, 90, 0>") - DVec3::NEG_Z).length() < 1e-9);
    assert!((at("rotate <0, 90, 0> translate <1, 0, 0>") - DVec3::X).length() < 1e-9);
}

#[test]
fn csg_children_inherit_transform_and_material() {
    let s = ok("union { sphere { } box { material gold } material { color #f00 } translate <0, 2, 0> }");
    let Node::Csg { op: CsgOp::Union, children } = &s.objects[0] else { panic!() };
    let mats: Vec<usize> = children
        .iter()
        .map(|c| match c {
            Node::Primitive { material, .. } => *material,
            _ => panic!(),
        })
        .collect();
    assert_eq!(transform(&children[0]).w_axis.y, 2.0);
    assert_eq!(s.materials[mats[0]].metallic, 0.0);
    assert_eq!(s.materials[mats[1]].metallic, 1.0, "a child's own material wins");
}

#[test]
fn colors_become_linear_exactly_once() {
    let want = srgb_to_linear(DVec3::splat(0.5));
    let s = ok("sphere { material { color 0.5 } }\nplane { material { color checker(<0.5, 0.5, 0.5>, #000, 2) } }");
    assert!(s.materials.iter().any(|m| m.color == ColorSource::Solid { color: want }));
    assert!(s.materials.iter().any(|m| m.color == ColorSource::Checker { a: want, b: DVec3::ZERO, size: 2.0 }));
}

#[test]
fn equal_materials_are_shared() {
    // the default material plus gold
    assert_eq!(ok("sphere { material gold }\nbox { material gold }").materials.len(), 2);
}

#[test]
fn blob_lowers_to_parts() {
    let s = ok("blob { reach 3  sphere { radius 0.5 }  cylinder { to <0, 2, 0> radius 0.25 negative true }  translate <1, 0, 0> }");
    let Node::Blob { reach, parts, .. } = &s.objects[0] else { panic!() };
    assert_eq!((*reach, parts.len()), (3.0, 2));
    assert_eq!(parts[0].transform.w_axis.x, 1.0);
    assert_eq!((parts[0].length, parts[1].length), (0.0, 8.0));
    assert!(!parts[0].negative && parts[1].negative);
}

#[test]
fn scene_survives_json() {
    let s = ok("blob { sphere { } }\ndifference { box { } cone { } torus { } }\nsun { }");
    let a = serde_json::to_string(&s).unwrap();
    let back: Scene = serde_json::from_str(&a).unwrap();
    assert_eq!(a, serde_json::to_string(&back).unwrap());
}

#[test]
fn examples_compile() {
    for f in std::fs::read_dir("examples").unwrap() {
        let p = f.unwrap().path();
        if p.extension().is_some_and(|e| e == "ray") {
            let scene = super::compile_in(&std::fs::read_to_string(&p).unwrap(), std::path::Path::new("examples"));
            assert!(!scene.unwrap_or_else(|e| panic!("{p:?}: {}", e.msg)).objects.is_empty(), "{p:?}");
        }
    }
}

// ---- error messages ------------------------------------------------------

#[test]
fn error_snippet_points_at_the_problem() {
    let src = "plane { }\nsphere { raduis 1 }";
    let text = compile(src).unwrap_err().render("a.ray", src);
    assert!(text.starts_with("a.ray:2:10: error: `raduis` is not a property of `sphere`\n2 | sphere { raduis 1 }\n  |          ^\nhint: did you mean `radius`?"), "{text}");
}

#[test]
fn typos_get_suggestions() {
    fails("spher { }", 1, 1, &["unknown block `spher`", "did you mean `sphere`"]);
    fails("sphere { material gld }", 1, 19, &["unknown name `gld`", "did you mean `gold`"]);
    fails("sphere { radius sqt(2) }", 1, 17, &["unknown function `sqt`", "did you mean `sqrt`"]);
}

#[test]
fn syntax_errors() {
    fails("sphere { radius = 1 }", 1, 17, &["properties don't use `=`"]);
    fails("sphere { center <1, 2> }", 1, 22, &["exactly 3 components"]);
    fails("sphere {\n  radius 1", 2, 11, &["expected `}`, found end of file"]);
    fails("sphere { material { color #12345 } }", 1, 27, &["3 or 6 hex digits"]);
    fails("sky { hdri \"a.hdr }", 1, 12, &["unterminated string"]);
    fails("sphere { }\n/* oops", 2, 1, &["unterminated /* comment"]);
    fails("sphere { } ; ", 1, 12, &["unexpected character `;`"]);
    fails("sphere { radius }", 1, 10, &["if `radius` is a property, it needs a value"]);
}

#[test]
fn type_and_range_errors() {
    fails("sphere { radius <1, 2, 3> }", 1, 10, &["must be a number, got a vector"]);
    fails("sphere { radius -1 }", 1, 10, &["greater than 0"]);
    fails("sphere { material { color \"red\" } }", 1, 21, &["must be a color"]);
    fails("sphere { material { roughness 2 } }", 1, 21, &["between 0 and 1"]);
    fails("box { min <0, 0, 0> }", 1, 1, &["needs both `min` and `max`"]);
    fails("sphere { scale <1, 0, 1> }", 1, 10, &["can't be zero"]);
    fails("fn f(a, b) = a + b\nsphere { radius f(1) }", 2, 17, &["takes 2 argument(s) (a, b), got 1"]);
}

#[test]
fn bad_math_is_reported_instead_of_rendered() {
    fails("sphere { radius 1 / 0 }", 1, 10, &["infinite or not a number"]);
    fails("sphere { center <0, sqrt(-1), 0> }", 1, 10, &["infinite or not a number"]);
    fails("sphere { radius clamp(1, 3, 2) }", 1, 17, &["clamp(x, low, high)"]);
    fails("camera { up <0, 0, 0> }", 1, 1, &["`up` can't be <0, 0, 0>"]);
}

#[test]
fn infinite_recursion_is_caught() {
    fails("fn f(x) = f(x + 1)\nsphere { radius f(1) }", 1, 11, &["nested too deeply"]);
    // through nested blocks, which use more stack per call
    fails("fn f(x) = union { union { f(x + 1) } }\nf(1)", 1, 27, &["nested too deeply"]);
}

#[test]
fn params_blocks_carry_values() {
    let s = ok(r#"
        let oak = params { height 2  lean <1, 0, 0>  leafy true }
        let elm = oak { height 3 }
        fn tree(p) = sphere { radius p.height  center p.lean * select(p.leafy, 1, 0) }
        tree(oak)
        tree(elm)
    "#);
    assert_eq!(s.objects.len(), 2);
    fails("let p = params { a 1 }\nsphere { radius p.b }", 2, 17, &["has no `b`", "it has: a"]);
}

#[test]
fn bump_materials() {
    let s = ok(r#"
        fn grain(p) = 0.001 * noise(p * 50)
        sphere { material { bump grain } }
        sphere { material { bump grain  bump_strength 2 } }
        sphere { material { bump grain  bump_strength 0 } }
    "#);
    let bumps: Vec<_> = s.materials.iter().filter_map(|m| m.bump.as_ref()).collect();
    assert_eq!(bumps.len(), 2, "strength 0 is no bump");
    let p = glam::DVec3::new(0.3, 0.1, -0.2);
    let (g1, g2) = (bumps[0].grad(p).1, bumps[1].grad(p).1);
    assert!(g1.length() > 0.0 && (g2 - 2.0 * g1).length() < 1e-12, "bump_strength scales the height");
    fails("sphere { material { bump 0.5 } }", 1, 21, &["`bump` needs a function of the point", "bump grain"]);
    fails("sphere { material { bump_strength 2 } }", 1, 21, &["has no `bump`"]);
    fails("fn c(p) = <1, 0, 0>\nsphere { material { bump c } }", 2, 21, &["a bump function must return a number"]);
}

#[test]
fn roughness_functions() {
    let s = ok(r#"
        fn wet(p) = 0.2 + 0.3 * noise(p * 4)
        fn fixed(p) = 0.25
        fn wild(p) = 3 * p.x
        sphere { material { roughness wet } }
        sphere { material { roughness fixed } }
        sphere { material { roughness wild } }
    "#);
    let funcs: Vec<_> = s.materials.iter().filter(|m| m.roughness_fn.is_some()).collect();
    assert_eq!(funcs.len(), 2, "a constant function is a plain number");
    assert!(s.materials.iter().any(|m| m.roughness_fn.is_none() && m.roughness == 0.25));
    let p = glam::DVec3::new(0.3, 0.1, -0.2);
    let r = funcs[0].roughness_at(p);
    assert!((r - (0.2 + 0.3 * rays_noise(p * 4.0))).abs() < 1e-12);
    // clamped to [0, 1] at each point, as Cycles does
    assert_eq!(funcs[1].roughness_at(glam::DVec3::new(1.0, 0.0, 0.0)), 1.0);
    assert_eq!(funcs[1].roughness_at(glam::DVec3::new(-1.0, 0.0, 0.0)), 0.0);
    fails("fn c(p) = <1, 0, 0>\nsphere { material { roughness c } }", 2, 21, &["a roughness function must return a number"]);
    fails("sphere { material { roughness 2 } }", 1, 21, &["between 0 and 1"]);
}

#[test]
fn metallic_transmission_and_emission_functions() {
    let s = ok(r#"
        fn rust(p) = smoothstep(0.2, 0.5, noise(p * 3))
        fn frosted(p) = step(0, p.y)
        fn windows(p) = mix(#000000, #ffcc66, step(0.5, (p.x * 4) % 1))
        fn plain(p) = #ff0000
        sphere { material { metallic rust  transmission frosted  emission windows  emission_strength 5 } }
        sphere { material { emission plain  emission_strength 2 } }
    "#);
    let m = s.materials.iter().find(|m| m.metallic_fn.is_some()).unwrap();
    assert!(m.transmission_fn.is_some() && m.emission_fn.is_some());
    assert_eq!(m.emission, glam::DVec3::splat(5.0), "with a function, `emission` holds the strength");
    let lit = m.emission_at(glam::DVec3::new(0.2, 0.0, 0.0));
    let dark = m.emission_at(glam::DVec3::new(0.1, 0.0, 0.0));
    assert!(dark == glam::DVec3::ZERO && (lit.x - 5.0).abs() < 1e-9, "{lit} {dark}");
    assert_eq!(m.transmission_at(glam::DVec3::new(0.0, 1.0, 0.0)), 1.0);
    assert_eq!(m.transmission_at(glam::DVec3::new(0.0, -1.0, 0.0)), 0.0);
    assert!(m.may_transmit());
    // a function that doesn't depend on the point is a plain color
    let red = s.materials.iter().find(|m| m.emission.x > 1.0 && m.emission_fn.is_none()).unwrap();
    assert_eq!(red.emission, glam::DVec3::new(2.0, 0.0, 0.0));
    fails("fn c(p) = <1, 0, 0>\nsphere { material { metallic c } }", 2, 21, &["a metallic function must return a number"]);
}

#[test]
fn layered_materials() {
    let s = ok(r#"
        let paint = material { color #2f5d8c  roughness 0.35 }
        let rust = material { color #7a3a18  roughness 0.9 }
        fn peel(p) = step(0, p.y)
        sphere { material { base paint  top rust  amount peel } }
        sphere { material { base paint  top rust  amount 1 } }
        sphere { material { base paint  top rust } }
        sphere { material { base gold  top material { base paint  top rust  amount 0.25 }  amount peel } }
    "#);
    let layered: Vec<_> = s.materials.iter().filter_map(|m| m.layer.as_ref()).collect();
    assert_eq!(layered.len(), 4, "amount 1 is just the top; the default amount is 0.5; one nested");
    assert!(layered.iter().any(|l| l.amount_fn.is_none() && l.amount == 0.5));
    let i = s.materials.iter().position(|m| m.layer.as_ref().is_some_and(|l| l.amount_fn.is_some())).unwrap();
    let paint_color = |m: &Material| m.color.at(glam::DVec3::ZERO);
    let base = s.shading_material(i, glam::DVec3::new(0.0, -1.0, 0.0), 0.3);
    let top = s.shading_material(i, glam::DVec3::new(0.0, 1.0, 0.0), 0.3);
    assert!(paint_color(base).z > paint_color(base).x && paint_color(top).x > paint_color(top).z, "below y = 0 paint, above rust");
    fails("sphere { material { base gold  color #ff0000 } }", 1, 32, &["can't also set `color`", "inside the `base` or `top`"]);
    fails("sphere { material { base gold } }", 1, 10, &["has no `top`"]);
    fails("sphere { material { base gold  top 3 } }", 1, 32, &["`top` needs a material"]);
}

#[test]
fn cell_patterns() {
    // usable at compile time and in runtime functions, with the same values
    let s = ok(r#"
        let c = cell(<2.5, 0.5, 0.5>)
        fn tiles(p) = mix(#000000, #ffffff, cell(p * 4))
        fn stones(p) = 0.002 * smoothstep(0, 0.1, worley_edge(p * 8)) + 0.001 * worley(p) + 0.001 * worley_id(p)
        sphere { radius c  material { color tiles  bump stones } }
    "#);
    let m = s.materials.iter().find(|m| m.bump.is_some()).unwrap();
    assert!(m.bump.as_ref().unwrap().ops.iter().any(|o| matches!(o, crate::func::Op::Cellular(crate::func::Cellular::WorleyEdge, ..))));
    fails("let c = cell(3)", 1, 9, &["`cell` takes a point"]);
}

fn rays_noise(p: glam::DVec3) -> f64 {
    crate::func::noise(p).0
}

#[test]
fn misplaced_blocks() {
    fails("radius 1", 1, 1, &["unexpected property `radius` at the top level"]);
    fails("material { }", 1, 1, &["a material on its own does nothing"]);
    fails("params { a 1 }", 1, 1, &["holds values to read", "let oak = params"]);
    fails("camera { }\ncamera { }", 2, 1, &["only have one camera"]);
    fails("union { }", 1, 1, &["has no shapes inside it"]);
}

#[test]
fn blob_errors() {
    fails("blob { }", 1, 1, &["no shapes inside it"]);
    fails("blob { sphere { negative true } }", 1, 1, &["every shape in this `blob` is negative"]);
    fails("blob { box { } }", 1, 8, &["can't contain a `box`", "use `union`"]);
    fails("blob { sphere { material gold } }", 1, 17, &["move `material` up"]);
    fails("blob { reach 1 sphere { } }", 1, 8, &["between 1.1 and 10"]);
    fails("blob { sphere { raduis 1 } }", 1, 17, &["did you mean `radius`"]);
}

// ---- runtime functions ---------------------------------------------------

fn iso_func(s: &Scene) -> &Func {
    s.objects
        .iter()
        .find_map(|o| match o {
            Node::Isosurface { func, .. } => Some(func),
            _ => None,
        })
        .expect("an isosurface")
}

/// The same `fn`, called with a plain point at compile time and traced into
/// a tape for the renderer, must agree everywhere.
#[test]
fn runtime_functions_match_compile_time() {
    let bodies = [
        "length(p) - 1",
        "p.x * p.y - p.z / 3 + p[1] % 0.7",
        "sin(p.x * 3) * cos(p.y) + atan2(p.y, p.x) + abs(p.z) - sqrt(abs(p.x))",
        "pow(abs(p.x), 3) + pow(abs(p.y) + 1, 0.5) + exp(-p.z) + ln(1 + p.x * p.x)",
        "min(p.x, p.y, p.z) + max(p.x, 0.5) + clamp(p.y, -0.2, 0.3) + floor(p.z * 2) + round(p.x)",
        "mix(p.x, p.y, 0.25) + smoothstep(-1, 1, p.z) + step(0.1, p.x) + dot(p, <1, 2, 3>) + cross(p, <0, 1, 0>).x",
        "select(p.x < p.y && p.z >= 0 || !(p.x > 0.5), 2, -3) + select(p.x == p.y, 1, 0) + select(p.y != 1, 1, 0)",
        "length(normalize(p + <0.1, 0.2, 0.3>)) + radians(degrees(p.x)) + vec(p.x, 1, 2).z",
        "noise(p * 3) + fbm(p, 5) * 2 - fbm(<p.z, p.x, p.y> + 4, 3)",
    ];
    for body in bodies {
        let s = ok(&format!("fn f(p) = {body}\nisosurface {{ function f }}"));
        let func = iso_func(&s);
        for i in 0..20 {
            let p = DVec3::new(i as f64 * 0.37 - 3.1, (i * 7 % 11) as f64 * 0.29 - 1.4, (i * 3 % 5) as f64 * 0.51 - 1.2);
            let at = format!("<{}, {}, {}>", p.x, p.y, p.z);
            let compiled = ok(&format!("fn f(p) = {body}\nsphere {{ center <f({at}), 0, 0> }}"));
            let want = transform(&compiled.objects[0]).w_axis.x;
            let got = func.value(p);
            assert!((want - got).abs() < 1e-9, "`{body}` at {p}: {want} vs {got}");
        }
    }
}

#[test]
fn runtime_functions_fold_constants_and_share_work() {
    // `k` and `sin(1)` are known at compile time: X, 3, ×, sin(1), +
    let s = ok("let k = 3\nfn f(p) = p.x * k + sin(1)\nisosurface { function f }");
    assert_eq!(iso_func(&s).ops.len(), 5, "{:?}", iso_func(&s).ops);
    // a function that ignores the point is a constant
    let s = ok("fn f(p) = 2 * 3 - 7\nisosurface { function f }");
    assert_eq!(iso_func(&s).ops, vec![crate::func::Op::Const(-1.0)]);
    // repeated subexpressions are computed once
    let s = ok("fn f(p) = sin(p.x) * sin(p.x) + sin(p.x)\nisosurface { function f }");
    assert_eq!(iso_func(&s).ops.len(), 4, "{:?}", iso_func(&s).ops);
    // helper functions, captured constants and x, y, z parameters
    let s = ok("let r = 0.5\nfn ball(q, r) = length(q) - r\nfn f(x, y, z) = ball(<x, y * 2, z>, r)\nisosurface { function f }");
    near(iso_func(&s).value(DVec3::new(0.0, 0.25, 0.0)), 0.0);
}

#[test]
fn isosurface_lowering() {
    let s = ok("fn f(p) = length(p) - 1\nisosurface { function f  threshold 0.5  min <-1, -2, -3> max <1, 2, 3>  translate <0, 1, 0>  material gold }");
    let Node::Isosurface { threshold, min, max, transform, .. } = &s.objects[0] else { panic!() };
    assert_eq!((*threshold, *min, *max), (0.5, DVec3::new(-1.0, -2.0, -3.0), DVec3::new(1.0, 2.0, 3.0)));
    assert_eq!(transform.w_axis.y, 1.0);
    // default box: center 0, size 2
    let s = ok("fn f(p) = length(p) - 1\nisosurface { function f }");
    let Node::Isosurface { min, max, .. } = &s.objects[0] else { panic!() };
    assert_eq!((*min, *max), (DVec3::splat(-1.0), DVec3::ONE));
}

#[test]
fn color_functions() {
    let s = ok("fn stripes(p) = select(p.x % 1 < 0.5, #ff0000, #0000ff)\nsphere { material { color stripes } }");
    let ColorSource::Function { .. } = &s.materials.last().unwrap().color else { panic!() };
    let c = &s.materials.last().unwrap().color;
    assert_eq!(c.at(DVec3::new(0.25, 0.0, 0.0)), DVec3::X);
    assert_eq!(c.at(DVec3::new(0.75, 0.0, 0.0)), DVec3::Z);
    // a number means grey; colors are sRGB like everywhere else
    let s = ok("fn g(p) = 0.5\nsphere { material { color g } }");
    near(s.materials.last().unwrap().color.at(DVec3::ZERO).x, srgb_to_linear(DVec3::splat(0.5)).x);
}

#[test]
fn runtime_function_errors() {
    fails("fn f(p) = 1\nisosurface { }", 2, 1, &["needs a `function`", "fn ball(p)"]);
    fails("fn f(p) = 1\nisosurface { function f(<0,0,0>) }", 2, 14, &["must be a function, got a number", "without calling it"]);
    fails("fn f(a, b) = a\nisosurface { function f }", 2, 14, &["takes 2 argument(s)", "fn f(p)"]);
    fails("fn f(p) = sphere { }\nisosurface { function f }", 2, 14, &["must return a number", "returns a block"]);
    fails("fn f(p) = sphere { }\nsphere { material { color f } }", 2, 21, &["must return a color"]);
    fails("fn f(p) = rand(p.x)\nisosurface { function f }", 1, 11, &["`rand` can't take a value that depends on the point", "noise"]);
    fails("fn f(p) = fbm(p, p.x)\nisosurface { function f }", 1, 11, &["octaves must be a fixed number"]);
    fails("fn f(p) = fbm(p, 20)\nisosurface { function f }", 1, 11, &["from 1 to 12"]);
    fails("fn f(p) = noise(p.x)\nisosurface { function f }", 1, 11, &["takes a point"]);
    fails("fn f(p) = 1\nisosurface { function f  min <0,0,0> max <1,1,0> }", 2, 1, &["box is flat"]);
    fails("fn f(p) = (p.x > 0) * 2\nisosurface { function f }", 1, 12, &["cannot apply Mul to a bool that depends on the point and a number", "select(condition, 1, 0)"]);
    fails("fn f(p) = sphere { if p.x > 0 { radius 1 } }\nisosurface { function f }", 1, 23, &["`if` can't depend on the point", "select(condition, a, b)"]);
    fails("fn f(p) = select(<1, 2, 3> + p, 1, 2)\nisosurface { function f }", 1, 11, &["condition of `select` must be a bool"]);
    fails("fn f(p) = 1\nisosurface { function f  min <0,0,0> }", 2, 1, &["needs both `min` and `max`"]);
}

#[test]
fn identical_materials_are_stored_once() {
    let s = ok("for i in 0..50 { sphere { material { color hsv(i % 5 / 5, 1, 1)  roughness 0 * -1 } } }\nfn f(p) = p.x\nfn g(p) = p.x\nsphere { material { color f } }\nsphere { material { color g } }\nsphere { material { color f  roughness 0.3 } }");
    // the default, 5 colors (-0 roughness is 0), one function color, one with other roughness
    assert_eq!(s.materials.len(), 1 + 5 + 2, "{:#?}", s.materials);
}

// ---- set, block properties, trace -------------------------------------------

#[test]
fn set_carries_values_through_loops() {
    near(num("0 + 0\n"), 0.0);
    // a running total, and a random walk
    let s = ok("let total = 0\nfor i in 1..5 { set total = total + i }\nsphere { center <total, 0, 0> }");
    near(transform(&s.objects[0]).w_axis.x, 10.0);
    let s = ok("let pos = <0, 0, 0>\nfor i in 0..3 {\n  set pos = pos + <1, 0, 0>\n  sphere { center pos  radius 0.1 }\n}");
    let xs: Vec<f64> = s.objects.iter().map(|o| transform(o).w_axis.x).collect();
    assert_eq!(xs, vec![1.0, 2.0, 3.0]);
    // `set` reaches out of nested blocks and ifs; `let` inside makes a new variable
    let s = ok("let n = 0\nunion { for i in 0..4 { if i % 2 == 0 { set n = n + 1 } } sphere {} }\nlet m = 5\nfor i in 0..2 { let m = 100 }\nsphere { center <n, m, 0> }");
    let w = transform(&s.objects[1]).w_axis;
    assert_eq!((w.x, w.y), (2.0, 5.0));
    // functions see the current value of what they captured
    let s = ok("let k = 1\nfn f() = k\nset k = 7\nsphere { center <f(), 0, 0> }");
    near(transform(&s.objects[0]).w_axis.x, 7.0);
}

#[test]
fn set_errors() {
    fails("set x = 1", 1, 1, &["no variable `x` to set", "let x = ..."]);
    fails("let count = 0\nset cuont = 1", 2, 1, &["did you mean `count`?"]);
    fails("let n = 0\nfn bump() = union { set n = n + 1 }\nbump()", 2, 21, &["a function can't change `n`", "no side effects"]);
    // inside a function, its own variables can change
    ok("fn f(a) = union { let t = a\n set t = t + 1\n sphere { radius t } }\nf(1)");
    ok("fn f(a) = union { set a = a * 2\n sphere { radius a } }\nf(1)");
}

#[test]
fn block_properties() {
    near(num("sphere { radius 3  radius 4 }.radius"), 4.0); // the last one wins, like in lowering
    near(num("gold.metallic"), 1.0);
    fails("let b = sphere { radius 1 }\nsphere { radius b.size }", 2, 17, &["this `sphere` block has no `size`", "it has: radius"]);
}

#[test]
fn trace_finds_surfaces() {
    // straight down onto a box top, and onto a tilted plane
    let src = "let table = box { min <-1, 0, -1> max <1, 0.8, 1> }
let h = trace(table, <0.2, 5, 0.3>, <0, -2, 0>)
sphere { center h.point  radius 0.1 }
sphere { center h.normal }
sphere { center <h.distance, select(h.hit, 1, 0), 0> }
let miss = trace(table, <5, 5, 5>, <0, -1, 0>)
sphere { center <select(miss.hit, 1, 0), 0, 0> }";
    let s = ok(src);
    let w = |i: usize| transform(&s.objects[i]).w_axis.truncate();
    assert!((w(0) - DVec3::new(0.2, 0.8, 0.3)).length() < 1e-9, "{}", w(0));
    assert!((w(1) - DVec3::Y).length() < 1e-9);
    assert!((w(2) - DVec3::new(4.2, 1.0, 0.0)).length() < 1e-9);
    assert_eq!(w(3).x, 0.0);
    // works on CSG, transforms and isosurfaces
    let s = ok("fn hill(p) = p.y - 0.5 * cos(p.x)
let ground = isosurface { function hill  size 6 }
let h = trace(difference { box { size 2 } sphere { radius 0.5 } translate <0, 3, 0> }, <0, 9, 0>, <0, -1, 0>)
let g = trace(ground, <0, 2.9, 0>, <0, -1, 0>)
sphere { center <h.point.y, g.point.y, g.normal.y> }");
    let w = transform(&s.objects[0]).w_axis;
    assert!((w.x - 4.0).abs() < 1e-9 && (w.y - 0.5).abs() < 1e-9 && (w.z - 1.0).abs() < 1e-6, "{w}");
}

#[test]
fn trace_errors() {
    fails("let h = trace(sphere {}, <0, 5, 0>)", 1, 9, &["takes 3 arguments", "trace(ground"]);
    fails("let h = trace(1, <0, 5, 0>, <0, -1, 0>)", 1, 9, &["must be a shape, got a number"]);
    fails("let h = trace(material {}, <0, 5, 0>, <0, -1, 0>)", 1, 15, &["needs a shape, but this is a `material` block"]);
    fails("let h = trace(sphere {}, <0, 5, 0>, <0, 0, 0>)", 1, 9, &["non-zero"]);
    fails("let h = trace(sphere {}, <5, 5, 5>, <0, -1, 0>)\nsphere { center h.point }", 2, 17, &["the ray missed", "h.hit"]);
    fails("let h = trace(sphere { radius -1 }, <5, 5, 5>, <0, -1, 0>)", 1, 24, &["greater than 0"]);
}

// ---- meshes --------------------------------------------------------------

const TRI: &str = "vertex <0, 0, 0>  vertex <1, 0, 0>  vertex <0, 1, 0>  triangle <0, 1, 2>";

fn placements(s: &Scene) -> Vec<(usize, DMat4)> {
    s.objects
        .iter()
        .filter_map(|o| match o {
            Node::Mesh { mesh, transform, .. } => Some((*mesh, *transform)),
            _ => None,
        })
        .collect()
}

#[test]
fn mesh_lowering() {
    // one item at a time, or as lists; both kinds of index triple
    let s = ok(&format!("mesh {{ {TRI} }}\nmesh {{ vertices [<0,0,0>, <1,0,0>, <0,1,0>, <1,1,0>]  triangles [<0,1,2>, [1,3,2]] }}"));
    assert_eq!(s.meshes.len(), 2);
    assert_eq!(s.meshes[0].positions, vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
    assert_eq!(s.meshes[0].triangles, vec![[0, 1, 2]]);
    assert!(s.meshes[0].normals.is_empty(), "flat unless smooth");
    assert_eq!(s.meshes[1].triangles, vec![[0, 1, 2], [1, 3, 2]]);

    // smooth: one normal per vertex, facing the counter-clockwise side
    let s = ok(&format!("mesh {{ {TRI}  smooth true }}"));
    assert_eq!(s.meshes[0].normals, vec![[0.0, 0.0, 1.0]; 3]);

    // meshes inside a mesh are merged, moved by their own transforms
    let s = ok(&format!("let t = mesh {{ {TRI} }}\nmesh {{ t {{}}  t {{ translate <5, 0, 0> }}  translate <0, 2, 0> }}"));
    assert_eq!(s.meshes.len(), 1);
    let m = &s.meshes[0];
    assert_eq!(m.positions.len(), 6);
    assert_eq!(m.positions[4], [6.0, 0.0, 0.0]);
    assert_eq!(m.triangles, vec![[0, 1, 2], [3, 4, 5]]);
    // the outer mesh's transforms place it; they aren't baked in
    assert_eq!(placements(&s)[0].1, DMat4::from_translation(DVec3::new(0.0, 2.0, 0.0)));

    // merging smooth with flat splits the flat part's vertices
    let s = ok(&format!("let a = mesh {{ {TRI} smooth true }}\nlet b = mesh {{ {TRI} }}\nmesh {{ a {{}} b {{ rotate <90, 0, 0> }} }}"));
    let m = &s.meshes[0];
    assert_eq!((m.positions.len(), m.normals.len()), (6, 6));
    let n = m.normals[4];
    assert!((n[1] + 1.0).abs() < 1e-6, "rotated flat normal: {n:?}");
}

#[test]
fn copies_of_a_mesh_share_its_geometry() {
    let src = format!(
        "let t = mesh {{ {TRI} }}
         for i in 0..50 {{ t {{ translate <i, 0, 0>  material gold }} }}
         fn tri(s) = mesh {{ vertex <0, 0, 0>  vertex <s, 0, 0>  vertex <0, s, 0>  triangle <0, 1, 2> }}
         for i in 0..10 {{ tri(1 + i % 2) }}
         let patch = mesh {{ for i in 0..20 {{ t {{ translate <0, 0, i> }} }} }}
         for i in 0..30 {{ patch {{ rotate <0, i, 0> }} }}
         union {{ t {{}} }}"
    );
    let s = ok(&src);
    // t (also the same as tri(1)), tri(2), and the patch
    assert_eq!(s.meshes.len(), 3, "{:?}", s.meshes.iter().map(|m| m.positions.len()).collect::<Vec<_>>());
    let p = placements(&s);
    assert_eq!(p.len(), 50 + 10 + 30);
    assert!(p[..50].iter().all(|(m, _)| *m == p[0].0));
    assert_eq!(p[50].0, p[0].0, "tri(1) is the same geometry as t");
    assert_ne!(p[51].0, p[0].0);
    assert_eq!(s.meshes[p[60].0].triangles.len(), 20);
}

#[test]
fn mesh_errors() {
    fails("mesh { }", 1, 1, &["has no triangles", "`triangle <a, b, c>`"]);
    fails("mesh { vertex <0,0,0>  vertex <1,0,0>  triangle <0, 1, 2> }", 1, 40, &["uses vertex 2", "has 2 vertices (0 to 1)", "numbered from 0"]);
    fails("mesh { triangle <0, 1, 2> }", 1, 8, &["has no vertices"]);
    fails(&format!("mesh {{ {TRI}  triangle <0, 1.5, 2> }}"), 1, 82, &["whole numbers", "1.5"]);
    fails(&format!("mesh {{ {TRI}  triangle <0, -1, 2> }}"), 1, 82, &["whole numbers"]);
    fails(&format!("mesh {{ {TRI}  triangle 3 }}"), 1, 82, &["three vertex indices <a, b, c>"]);
    fails("mesh { vertex 1 }", 1, 8, &["`vertex` must be a vector"]);
    fails("mesh { vertices <1, 2, 3> }", 1, 8, &["`vertices` must be a list", "vertex <0, 0, 0>"]);
    fails("mesh { vertices [<0,0,0>, 2] }", 1, 8, &["item 1 is a number"]);
    fails(&format!("mesh {{ {TRI}  smooth 1 }}"), 1, 82, &["true or false"]);
    fails(&format!("mesh {{ {TRI}  sphere {{ }} }}"), 1, 82, &["can't contain a `sphere`", "`union`"]);
    fails(&format!("let t = mesh {{ {TRI} }}\nmesh {{ t {{ material gold }} }}"), 2, 12, &["can't have its own material"]);
    fails(&format!("mesh {{ {TRI}  vertexes [] }}"), 1, 82, &["did you mean `vertex`"]);
    fails(&format!("fn t() = mesh {{ {TRI} }}\nt() {{ translate <1, 0, 0> }}"), 2, 5, &["can't add properties to a call of `t`", "let b = t(...)"]);
}

#[test]
fn copies_share_items_but_override_in_order() {
    let s = ok("let a = sphere { radius 1 }\nlet b = a { radius 2 }\nlet c = b { translate <1, 0, 0> }\nc { radius 3 }\nc {}\nsphere { radius a.radius + b.radius + c.radius }");
    assert_eq!(transform(&s.objects[0]).x_axis.x, 3.0);
    assert_eq!(transform(&s.objects[1]).x_axis.x, 2.0);
    assert_eq!(transform(&s.objects[1]).w_axis.x, 1.0);
    assert_eq!(transform(&s.objects[2]).x_axis.x, 5.0);
}

// ---- splines and sweeps --------------------------------------------------

fn v3(p: [f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

#[test]
fn spline_builtins() {
    // a straight spline is measured exactly, and moves at constant speed
    assert!((num("length(spline([<0, 0, 0>, <0, 0, 3>]))") - 3.0).abs() < 1e-9);
    assert!((num("at(spline([<0, 0, 0>, <4, 0, 0>]), 0.25).x") - 1.0).abs() < 1e-9);
    assert!((num("tangent(spline([<0, 0, 0>, <0, 2, 0>]), 0.5).y") - 1.0).abs() < 1e-9);
    // it passes through its points; ends clamp, closed loops wrap
    assert!((num("at(spline([<0, 0, 0>, <1, 1, 0>, <2, 0, 0>]), 1).x") - 2.0).abs() < 1e-12);
    assert!((num("at(spline([<0, 0, 0>, <1, 0, 0>]), 7).x") - 1.0).abs() < 1e-12);
    let s = "spline([<1, 0, 0>, <0, 0, 1>, <-1, 0, 0>, <0, 0, -1>], true)";
    assert!((num(&format!("at({s}, 1.25).x")) - num(&format!("at({s}, 0.25).x"))).abs() < 1e-12);
    // `orient` turns +Y to the direction
    let sc = ok("cylinder { orient <1, 0, 0> }");
    let m = transform(&sc.objects[0]);
    assert!(m.transform_vector3(DVec3::Y).normalize().abs_diff_eq(DVec3::X, 1e-9));
}

#[test]
fn spline_errors() {
    fails("let s = spline([<0, 0, 0>])", 1, 9, &["at least 2 different points, got 1"]);
    fails("let s = spline([<0, 0, 0>, <0, 0, 0>])", 1, 9, &["at least 2 different points, got 1"]);
    fails("let s = spline([<0, 0, 0>, <1, 0, 0>], true)", 1, 9, &["closed spline needs at least 3"]);
    fails("let s = spline([<0, 0, 0>, 1])", 1, 9, &["item 1 is a number"]);
    fails("let s = spline(<0, 0, 0>)", 1, 9, &["needs a list of points"]);
    fails("let s = spline([<0, 0, 0>, <1, 0, 0>], 1)", 1, 9, &["true or false"]);
    fails("let p = at([<0, 0, 0>], 0.5)", 1, 9, &["`at` needs a spline first", "let path = spline"]);
    fails("sphere { orient <0, 0, 0> }", 1, 10, &["needs a direction"]);
}

#[test]
fn sweep_tube() {
    // a tube of radius 0.5 straight up from the origin, 2 long
    let s = ok("sweep { path [<0, 0, 0>, <0, 2, 0>]  radius 0.5  sides 8  segments 4 }");
    let m = &s.meshes[0];
    let sides = 5 * 8;
    assert_eq!(m.positions.len(), sides + 2 * 8, "5 rings of 8, plus a cap at each end");
    assert_eq!(m.triangles.len(), 4 * 8 * 2 + 2 * 6);
    for (p, n) in m.positions[..sides].iter().zip(&m.normals) {
        let (p, n) = (v3(*p), v3(*n));
        let radial = DVec3::new(p.x, 0.0, p.z);
        assert!((radial.length() - 0.5).abs() < 1e-6, "on the tube: {p}");
        assert!(n.dot(radial.normalize()) > 0.999, "normal {n} faces out at {p}");
    }
    // flat caps facing out of each end
    for (p, n) in m.positions[sides..].iter().zip(&m.normals[sides..]) {
        let want = if p[1] < 1.0 { -DVec3::Y } else { DVec3::Y };
        assert!(v3(*n).abs_diff_eq(want, 1e-6), "cap normal {n:?} at {p:?}");
    }
    // the triangles' winding agrees with the normals
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| v3(m.positions[i as usize]));
        let face = (b - a).cross(c - a);
        assert!(face.dot(v3(m.normals[t[0] as usize])) > 0.0);
    }
}

#[test]
fn sweep_profiles() {
    // a square profile keeps sharp corners: every side normal is axis-aligned
    let s = ok("sweep { path [<0, 0, 0>, <0, 0, 3>]  profile [<-1, -1, 0>, <1, -1, 0>, <1, 1, 0>, <-1, 1, 0>]  caps false }");
    for n in &s.meshes[0].normals {
        let n = v3(*n);
        assert!((n.abs().max_element() - 1.0).abs() < 1e-6, "{n}");
    }
    // clockwise corners are turned around, so the surface still faces out
    let s = ok("sweep { path [<0, 0, 0>, <0, 0, 3>]  profile [<-1, 1, 0>, <1, 1, 0>, <1, -1, 0>, <-1, -1, 0>]  caps false }");
    for (p, n) in s.meshes[0].positions.iter().zip(&s.meshes[0].normals) {
        assert!(v3(*n).dot(DVec3::new(p[0] as f64, p[1] as f64, 0.0)) > 0.0);
    }
    // taper and twist: the end ring is a quarter turned and half the size
    let s = ok("sweep { path [<0, 0, 0>, <0, 0, 1>]  profile [<1, 0, 0>, <0, 1, 0>, <-1, 0, 0>]  taper 0.5  twist 90  segments 2  caps false }");
    let end: Vec<DVec3> = s.meshes[0].positions.iter().map(|p| v3(*p)).filter(|p| p.z > 0.99).collect();
    assert!(end.iter().any(|p| p.abs_diff_eq(DVec3::new(0.0, 0.5, 1.0), 1e-6)), "{end:?}");
    // a closed path has no caps and no seam
    let s = ok("sweep { path spline([<1, 0, 0>, <0, 0, 1>, <-1, 0, 0>, <0, 0, -1>], true)  radius 0.1  sides 6  segments 30 }");
    assert_eq!(s.meshes[0].positions.len(), 30 * 6);
    // an open profile spline is a ribbon: no caps
    let s = ok("sweep { path [<0, 0, 0>, <0, 0, 1>]  profile spline([<-1, 0, 0>, <1, 0, 0>])  sides 4  segments 3 }");
    assert_eq!(s.meshes[0].triangles.len(), 3 * 4 * 2);
    // sweeps merge into meshes, and copies share
    let s = ok("let t = sweep { path [<0, 0, 0>, <0, 1, 0>]  radius 0.1 }\nmesh { t {}  t { translate <1, 0, 0> } }\nt { translate <5, 0, 0> }\nt {}");
    assert_eq!(s.meshes.len(), 2);
}

#[test]
fn sweep_errors() {
    fails("sweep { radius 1 }", 1, 1, &["`sweep` needs a `path`"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>] }", 1, 1, &["needs a `radius`", "`profile`"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  profile [] }", 1, 48, &["not both"]);
    fails("sweep { path 3  radius 1 }", 1, 9, &["`path` must be a spline"]);
    fails("sweep { path [<0, 0, 0>]  radius 1 }", 1, 9, &["at least 2 different points"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  profile [<0, 0, 0>, <1, 0, 0>] }", 1, 38, &["at least 3 corners", "open spline"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  profile [<0, 0, 0>, <1, 0, 0>, <2, 0, 0>] }", 1, 38, &["no area"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  taper -1 }", 1, 48, &["can't be negative"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  sides 2 }", 1, 48, &["whole number from 3"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  segments 1.5 }", 1, 48, &["whole number"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  caps 1 }", 1, 48, &["true or false"]);
    fails("sweep { path [<0, 0, 0>, <1, 0, 0>]  raduis 1 }", 1, 38, &["did you mean `radius`"]);
    fails("mesh { sweep { path [<0, 0, 0>, <1, 0, 0>]  radius 1  segmens 3 } }", 1, 55, &["did you mean `segments`"]);
}

/// The volume a closed mesh encloses: positive when its triangles face out.
fn volume(m: &Mesh) -> f64 {
    m.triangles.iter().map(|t| {
        let [a, b, c] = t.map(|i| v3(m.positions[i as usize]));
        a.dot(b.cross(c)) / 6.0
    }).sum()
}

#[test]
fn revolve_lathes() {
    use std::f64::consts::PI;
    // a sharp outline from the axis out and back: an n-sided cylinder,
    // welded at the poles, facing out
    let s = ok("revolve { profile [<0, 0, 0>, <1, 0, 0>, <1, 2, 0>, <0, 2, 0>]  segments 64 }");
    let m = &s.meshes[0];
    let n = 64.0;
    near_by(volume(m), n / 2.0 * (2.0 * PI / n).sin() * 2.0, 1e-5);
    for t in &m.triangles {
        assert!(t[0] != t[1] && t[1] != t[2] && t[0] != t[2], "no degenerate triangles at the poles");
    }
    // drawn the other way round, it still faces out
    let s = ok("revolve { profile [<0, 2, 0>, <1, 2, 0>, <1, 0, 0>, <0, 0, 0>]  segments 64 }");
    assert!(volume(&s.meshes[0]) > 0.0);
    // a closed outline away from the axis: a torus-like ring, 2π · x̄ · area
    let s = ok("revolve { profile [<2, 0, 0>, <3, 0, 0>, <3, 1, 0>, <2, 1, 0>, <2, 0, 0>]  segments 720 }");
    near_by(volume(&s.meshes[0]), 2.0 * PI * 2.5, 1e-3);
    // a quarter turn, capped: a quarter of the volume, still closed and facing out
    let s = ok("revolve { profile [<2, 0, 0>, <3, 0, 0>, <3, 1, 0>, <2, 1, 0>, <2, 0, 0>]  angle 90  segments 180 }");
    near_by(volume(&s.meshes[0]), 2.0 * PI * 2.5 / 4.0, 1e-3);
    // it turns like `rotate <0, a, 0>`: +x toward -z
    assert!(s.meshes[0].positions.iter().any(|p| (v3(*p) - DVec3::new(0.0, 0.0, -3.0)).length() < 1e-6));
    // smooth spline outlines: a sphere from a half circle, pole normals on the axis
    let s = ok("let h = spline([<0, -1, 0>, <0.7071, -0.7071, 0>, <1, 0, 0>, <0.7071, 0.7071, 0>, <0, 1, 0>])\nrevolve { profile h  sides 64  segments 128 }");
    let m = &s.meshes[0];
    near_by(volume(m), 4.0 / 3.0 * PI, 0.1); // the spline is only nearly a circle
    for (p, nm) in m.positions.iter().zip(&m.normals) {
        assert!(v3(*nm).dot(v3(*p).normalize()) > 0.99, "normal {nm:?} at {p:?}");
    }
    // an open outline that doesn't close on the axis is just a surface (a bowl)
    let s = ok("revolve { profile spline([<0.5, 0, 0>, <1, 1, 0>])  caps true  angle 180 }");
    assert!(!s.meshes[0].triangles.is_empty());
}

#[test]
fn loft_skins() {
    // two equal squares 1 apart: a cube, sharp edges, closed and facing out
    let sq = "[<-0.5, -0.5, 0>, <0.5, -0.5, 0>, <0.5, 0.5, 0>, <-0.5, 0.5, 0>]";
    let s = ok(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, {sq}] }}"));
    let m = &s.meshes[0];
    near_by(volume(m), 1.0, 1e-9);
    for n in &m.normals {
        assert!((v3(*n).abs().max_element() - 1.0).abs() < 1e-6, "sharp: {n:?}");
    }
    // square to round: resampled to even points; the middle is in between
    let s = ok(&format!("loft {{ path [<0, 0, 0>, <0, 0, 2>]  profiles [{sq}, spline([<0.5, 0, 0>, <0, 0.5, 0>, <-0.5, 0, 0>, <0, -0.5, 0>], true)]  sides 32  segments 2 }}"));
    let m = &s.meshes[0];
    let vol = volume(m);
    assert!(vol > 0.75 * 2.0 * 0.78 && vol < 2.0, "{vol}");
    // the far end is round
    let far: Vec<DVec3> = m.positions.iter().map(|p| v3(*p)).filter(|p| p.z > 1.999).collect();
    assert!(far.iter().all(|p| (DVec3::new(p.x, p.y, 0.0).length() - 0.5).abs() < 0.07), "{far:?}"); // a 4-point loop is nearly round
    // positions: the profile holds steady before its position
    let s = ok(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, {sq}, [<-1, -1, 0>, <1, -1, 0>, <1, 1, 0>, <-1, 1, 0>]]  positions [0.25, 0.5, 1]  segments 4  caps false }}"));
    let first: Vec<DVec3> = s.meshes[0].positions.iter().map(|p| v3(*p)).filter(|p| p.z < 0.3).collect();
    assert!(first.iter().all(|p| (p.x.abs() - 0.5).abs() < 1e-9), "{first:?}");
    // open profiles make a sheet with no caps
    let s = ok("loft { path [<0, 0, 0>, <0, 0, 1>]  profiles [spline([<-1, 0, 0>, <1, 0, 0>]), spline([<-1, 0, 0>, <0, 1, 0>, <1, 0, 0>])]  sides 4  segments 3 }");
    assert_eq!(s.meshes[0].triangles.len(), 3 * 4 * 2);
    // lofts and revolves merge into meshes and share
    let s = ok("let r = revolve { profile [<0, 0, 0>, <1, 0, 0>, <0, 1, 0>] }\nmesh { r {}  r { translate <2, 0, 0> } }\nr { translate <5, 0, 0> }\nr {}");
    assert_eq!(s.meshes.len(), 2);
}

#[test]
fn revolve_and_loft_errors() {
    fails("revolve { angle 90 }", 1, 1, &["needs a `profile`", "distance from the axis"]);
    fails("revolve { profile [<0, 0, 0>, <-1, 1, 0>] }", 1, 11, &["crosses the Y axis", "x = -1"]);
    fails("revolve { profile [<0, 0, 0>, <0, 1, 0>] }", 1, 11, &["lies on the Y axis"]);
    fails("revolve { profile [<1, 0, 0>] }", 1, 11, &["at least 2 different points"]);
    fails("revolve { profile [<1, 0, 0>, <2, 0, 0>]  angle 400 }", 1, 43, &["at most 360"]);
    fails("revolve { profile [<1, 0, 0>, <2, 0, 0>]  segments 2 }", 1, 43, &["whole number from 3"]);
    fails("revolve { profile [<1, 0, 0>, <2, 0, 0>]  path [<0, 0, 0>, <1, 0, 0>] }", 1, 43, &["`path`"]);
    let sq = "[<0, 0, 0>, <1, 0, 0>, <1, 1, 0>]";
    fails(&format!("loft {{ profiles [{sq}, {sq}] }}"), 1, 1, &["`loft` needs a `path`"]);
    fails("loft { path [<0, 0, 0>, <0, 0, 1>] }", 1, 1, &["needs `profiles`"]);
    fails(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}] }}"), 1, 37, &["at least 2 profiles", "`sweep`"]);
    fails(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, 3] }}"), 1, 37, &["`profiles[1]` must be a list of corners or a spline"]);
    fails(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, spline([<0, 0, 0>, <1, 0, 0>])] }}"), 1, 37, &["all be closed"]);
    fails(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, {sq}]  positions [0, 0.5, 1] }}"), 1, 118, &["one per profile"]);
    fails(&format!("loft {{ path [<0, 0, 0>, <0, 0, 1>]  profiles [{sq}, {sq}]  positions [0.5, 0.2] }}"), 1, 118, &["go up"]);
    fails(&format!("loft {{ path spline([<0, 0, 0>, <1, 0, 0>, <0, 1, 0>], true)  profiles [{sq}, {sq}] }}"), 1, 8, &["must be open"]);
}

#[test]
fn bezier_patches() {
    // a flat patch: a (steps + 1)² grid, normals straight up (u × v)
    let flat: Vec<String> = (0..16).map(|i| format!("<{}, 0, {}>", i % 4, -(i / 4))).collect();
    let s = ok(&format!("patch {{ points [{}]  steps 4 }}", flat.join(", ")));
    let m = &s.meshes[0];
    assert_eq!(m.positions.len(), 25);
    assert_eq!(m.triangles.len(), 32);
    for n in &m.normals {
        assert!(v3(*n).abs_diff_eq(DVec3::Y, 1e-9), "{n:?}");
    }
    // it passes through its corners, and the triangles agree with the normals
    let has = |p: DVec3| m.positions.iter().any(|q| v3(*q).abs_diff_eq(p, 1e-6));
    assert!(has(DVec3::ZERO) && has(DVec3::new(3.0, 0.0, -3.0)));
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| v3(m.positions[i as usize]));
        assert!((b - a).cross(c - a).dot(v3(m.normals[t[0] as usize])) > 0.0);
    }
    // a first row collapsed to a point (like the teapot's lid): no
    // degenerate triangles there, and the normals there still make sense
    let dome: Vec<String> = (0..16).map(|i| {
        let (r, k) = (i / 4, i % 4);
        if r == 0 { "<0, 1, 0>".to_string() } else { format!("<{}, {}, {}>", k as f64 - 1.5, 1.0 - r as f64 * 0.3, r as f64 - 1.5) }
    }).collect();
    let s = ok(&format!("patch {{ points [{}]  steps 6 }}", dome.join(", ")));
    let m = &s.meshes[0];
    assert_eq!(m.triangles.len(), 6 * 6 * 2 - 6, "one triangle of each quad on the point is dropped");
    assert!(m.normals.iter().all(|n| (v3(*n).length() - 1.0).abs() < 1e-6));
    // patches merge into meshes
    let s = ok(&format!("mesh {{ patch {{ points [{0}] }}  patch {{ points [{0}]  translate <3, 0, 0> }} }}", flat.join(", ")));
    assert_eq!(s.meshes[0].positions.len(), 2 * 81);
}

#[test]
fn patch_errors() {
    fails("patch { steps 4 }", 1, 1, &["needs `points`", "4 rows of 4"]);
    fails("patch { points [<0, 0, 0>] }", 1, 9, &["16 control points", "got 1"]);
    fails("patch { points 3 }", 1, 9, &["list of 16 vectors"]);
    let pts = vec!["<0, 0, 0>"; 15].join(", ");
    fails(&format!("patch {{ points [{pts}, 1] }}"), 1, 9, &["item 15 is a number"]);
    fails(&format!("patch {{ points [{pts}, <0, 0, 0>] }}"), 1, 9, &["flat to nothing"]);
    fails(&format!("patch {{ points [{pts}, <1, 0, 0>]  steps 0 }}"), 1, 194, &["whole number from 1"]);
    fails(&format!("patch {{ points [{pts}, <1, 0, 0>]  step 4 }}"), 1, 194, &["did you mean `steps`"]);
}

#[test]
fn area_lights() {
    let s = ok("rect_light { center <0, 2, 0>  width 2  height 0.5  power 100 }");
    let Light::Rect { center, u, v, power, .. } = s.lights[0] else { panic!("{:?}", s.lights[0]) };
    assert_eq!((center, power), (DVec3::new(0.0, 2.0, 0.0), 100.0));
    assert!(u.cross(v).normalize().abs_diff_eq(DVec3::NEG_Y, 1e-12), "a ceiling light by default");
    near(u.length() * v.length() * 4.0, 1.0);
    // its body: black, glowing with radiance P / (π A), the lit face at `center`
    let Node::Primitive { material, light: Some(0), transform, .. } = &s.objects[0] else { panic!() };
    let m = &s.materials[*material];
    near(m.emission.x, 100.0 / std::f64::consts::PI);
    assert!((transform.transform_point3(DVec3::NEG_Y).y - 2.0).abs() < 1e-9 || (transform.transform_point3(DVec3::Y).y - 2.0).abs() < 1e-9);
    // a window: facing in, width across, height up
    let s = ok("rect_light { center <0, 1, -3>  look_at <0, 1, 0>  width 1.2  height 1.6 }");
    let Light::Rect { u, v, .. } = s.lights[0] else { panic!() };
    assert!(u.cross(v).normalize().abs_diff_eq(DVec3::Z, 1e-12));
    near(v.y.abs(), 0.8);
    let s = ok("disk_light { center <0, 2, 0>  radius 0.3  normal <1, -1, 0> }");
    let Light::Disk { normal, radius, .. } = s.lights[0] else { panic!() };
    assert!(normal.abs_diff_eq(DVec3::new(1.0, -1.0, 0.0).normalize(), 1e-12));
    near(radius, 0.3);
}

#[test]
fn area_light_errors() {
    fails("rect_light { normal <0, 0, 0> }", 1, 14, &["can't be <0, 0, 0>"]);
    fails("rect_light { normal <0, -1, 0>  look_at <0, 0, 0> }", 1, 33, &["either `normal` or `look_at`"]);
    fails("disk_light { center <1, 2, 3>  look_at <1, 2, 3> }", 1, 32, &["points nowhere"]);
    fails("rect_light { radius 1 }", 1, 14, &["not a property of `rect_light`"]);
    fails("disk_light { width 1 }", 1, 14, &["not a property of `disk_light`"]);
    fails("rect_light { width -1 }", 1, 14, &["greater than 0"]);
    fails("disk_light { radus 1 }", 1, 14, &["did you mean `radius`"]);
}

#[test]
fn height_fields() {
    // an image: pixel (0, 0) at -x, -z; white is size.y high
    let dir = std::env::temp_dir().join(format!("rays-hf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut img = image::ImageBuffer::<image::Luma<u16>, _>::new(3, 2);
    img.put_pixel(0, 0, image::Luma([65535]));
    img.put_pixel(2, 1, image::Luma([32768]));
    img.save(dir.join("hf.png")).unwrap();
    let scene = super::compile_in(r#"height_field { image "hf.png"  size <4, 2, 1> }"#, &dir).unwrap();
    let m = &scene.meshes[0];
    assert_eq!((m.positions.len(), m.triangles.len()), (6, 4));
    assert_eq!(m.positions[0], [-2.0, 2.0, -0.5]);
    assert_eq!(m.positions[5][0], 2.0);
    assert_eq!(m.positions[5][2], 0.5);
    assert!((m.positions[5][1] - 1.0).abs() < 1e-4);
    // facing up, and smooth by default
    for t in &m.triangles {
        let [a, b, c] = t.map(|i| glam::Vec3::from(m.positions[i as usize]));
        assert!((b - a).cross(c - a).y > 0.0);
    }
    assert_eq!(m.normals.len(), 6);
    let err = super::compile_in(r#"height_field { image "nope.png"  size <1, 1, 1> }"#, &dir).unwrap_err();
    assert!(err.msg.contains("can't find the image"), "{}", err.msg);
    std::fs::remove_dir_all(&dir).ok();

    // a function: 0..1 at <x, 0, z>, exact normals from its slope
    let s = ok("fn ramp(p) = 0.5 + 0.1 * p.x\nheight_field { function ramp  size <2, 3, 2>  resolution 4 }");
    let m = &s.meshes[0];
    assert_eq!(m.positions.len(), 25);
    let n = glam::Vec3::from(m.normals[12]);
    let want = glam::Vec3::new(-0.3, 1.0, 0.0).normalize();
    assert!((n - want).length() < 1e-5, "{n} vs {want}");
    assert!((m.positions[12][1] - 1.5).abs() < 1e-6);

    fails("height_field { size <1, 1, 1> }", 1, 1, &["needs its heights", "image"]);
    fails("fn f(p) = 0\nheight_field { function f }", 2, 1, &["needs a `size`"]);
    fails("fn f(p) = 0\nheight_field { function f  image \"a.png\"  size <1, 1, 1> }", 2, 16, &["not both"]);
    fails("height_field { image \"a.png\"  resolution 9  size <1, 1, 1> }", 1, 31, &["`resolution` is for function"]);
}

#[test]
fn rect_light_side_walls_are_upright() {
    // Window facing +X: width is horizontal (±Z), height is vertical (+Y), u × v = +X
    let s = ok("rect_light { center <0, 1, 0>  normal <1, 0, 0>  width 4  height 2 }");
    let Light::Rect { u, v, .. } = s.lights[0] else { panic!("expected rect light") };
    assert!(u.y.abs() < 1e-12 && (u.length() - 2.0).abs() < 1e-12, "u={u}");
    assert!((v - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-12, "v={v}");
    assert!((u.cross(v).normalize() - DVec3::X).length() < 1e-12);
}

#[test]
fn lowering_and_eval_edge_cases() {
    // torus zero normal rejected instead of panicking/NaN
    fails("torus { normal <0, 0, 0> }", 1, 1, &["torus normal"]);

    // MeshCache must not skip validation on invalid child meshes
    fails(
        "let m = mesh { vertex <0,0,0>  vertex <1,0,0>  vertex <0,1,0>  triangle <0,1,2> }\nmesh { m {} }\nmesh { m { material gold } }",
        3,
        12,
        &["can't have its own material"],
    );

    // Mirrored child mesh flips triangle winding to preserve outward normal
    let s = ok(
        "let m = mesh { vertex <0,0,0>  vertex <1,0,0>  vertex <0,1,0>  triangle <0,1,2> }\nmesh { m { scale <-1, 1, 1> } }",
    );
    let m = &s.meshes[0];
    let p = |i: u32| glam::Vec3::from(m.positions[i as usize]);
    let [a, b, c] = m.triangles[0];
    // original triangle had normal +Z; mirrored in X has flipped winding so normal stays +Z
    assert!((p(b) - p(a)).cross(p(c) - p(a)).z > 0.0);

    // Re-entrant trace(isosurface, ...) inside a runtime function doesn't panic
    let s = ok(
        "fn inner(q) = length(q) - 1\nfn outer(p) = p.x + trace(isosurface { function inner }, <0, 5, 0>, <0, -1, 0>).distance\nisosurface { function outer }",
    );
    assert_eq!(s.objects.len(), 1);

    // Massive loop range doesn't overflow i64 or bypass the 1M cap
    fails("for i in -1e20..1e20 {}", 1, 1, &["million"]);
    fails("for i in (0 / 0)..10 {}", 1, 1, &["finite"]);

    // NaN/fractional index rejected; string != works
    fails("let x = [1, 2][0 / 0]", 1, 16, &["whole number"]);
    let s = ok(r#"if "a" != "b" { sphere {} }"#);
    assert_eq!(s.objects.len(), 1);

    // NaN constant folded in material property function rejected
    fails("fn bad(p) = 0 / 0\nsphere { material { roughness bad } }", 2, 21, &["non-finite"]);

    // Layered materials nested deeper than MAX_LAYER_DEPTH are rejected at compile time
    let mut deep = String::from("let m = material { color #fff }\n");
    for _ in 0..=crate::scene::MAX_LAYER_DEPTH {
        deep.push_str("set m = material { base m  top gold  amount 0.5 }\n");
    }
    deep.push_str("sphere { material m }\n");
    let err = super::compile(&deep).unwrap_err();
    assert!(err.msg.contains("at most"), "{}", err.msg);
}

/// A folder holding `t.png`: 2×2 RGBA, bottom row red then green, top row
/// blue then white at half alpha (rows as stored: top first).
fn image_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("rays-img-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut img = image::RgbaImage::new(2, 2);
    img.put_pixel(0, 1, image::Rgba([255, 0, 0, 255]));
    img.put_pixel(1, 1, image::Rgba([0, 255, 0, 255]));
    img.put_pixel(0, 0, image::Rgba([0, 0, 255, 255]));
    img.put_pixel(1, 0, image::Rgba([255, 255, 255, 128]));
    img.save(dir.join("t.png")).unwrap();
    dir
}

#[test]
fn image_textures() {
    let dir = image_dir("lang");
    // at compile time: texel centres, v up from the bottom row
    let s = super::compile_in(
        r#"let red = image("t.png", 0.25, 0.25)
        let white = image("t.png", 0.75, 0.75)
        let a = image_alpha("t.png", 0.75, 0.75)
        sphere { radius red.x + white.y + a }"#,
        &dir,
    )
    .unwrap();
    let Node::Primitive { transform, .. } = &s.objects[0] else { panic!() };
    let r = transform.transform_vector3(DVec3::X).length();
    assert!((r - (2.0 + 128.0 / 255.0)).abs() < 1e-6, "{r}");

    // in runtime functions: one texture, shared by the color and the bump
    let s = super::compile_in(
        r#"fn pic(p) = image("t.png", p.x, p.z)
        fn h(p) = 0.001 * image_alpha("t.png", p.x, p.z)
        sphere { material { color pic  bump h } }"#,
        &dir,
    )
    .unwrap();
    let m = s.materials.iter().find(|m| m.bump.is_some()).unwrap();
    let ColorSource::Function { func } = &m.color else { panic!() };
    assert_eq!(func.textures.len(), 1);
    assert!(std::sync::Arc::ptr_eq(&func.textures[0].0, &m.bump.as_ref().unwrap().textures[0].0), "read once per compile");
    let c = m.color.at(DVec3::new(0.75, 0.0, 0.25));
    assert!((c - DVec3::new(0.0, 1.0, 0.0)).length() < 1e-6, "{c}");
    // the IR carries the path and reads the image again
    let back: Scene = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
    let m2 = back.materials.iter().find(|m| m.bump.is_some()).unwrap();
    assert_eq!(m2.color.at(DVec3::new(0.75, 0.0, 0.25)), c);

    let err = super::compile_in("fn f(p) = image(\"nope.png\", p.x, p.z)\nsphere { material { color f } }", &dir).unwrap_err();
    assert!(err.msg.contains("can't find the image"), "{}", err.msg);
    fails("fn f(p) = image(3, p.x, p.z)\nsphere { material { color f } }", 1, 11, &["file name first"]);
    fails("fn f(p) = image(\"t.png\", p.x)\nsphere { material { color f } }", 1, 11, &["3"]);
    std::fs::remove_dir_all(&dir).ok();
}
