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
            assert!(!ok(&std::fs::read_to_string(&p).unwrap()).objects.is_empty(), "{p:?}");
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
fn misplaced_blocks() {
    fails("radius 1", 1, 1, &["unexpected property `radius` at the top level"]);
    fails("material { }", 1, 1, &["a material on its own does nothing"]);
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
