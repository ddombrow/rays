//! Splines: smooth curves through points (centripetal Catmull–Rom, which
//! never overshoots into loops or cusps), measured by arc length so that
//! `at(t)` moves at constant speed, plus the frames and polygons that
//! sweeps are built from.

use glam::{DQuat, DVec3};

#[derive(Debug, Clone)]
pub struct Spline {
    pub points: Vec<DVec3>,
    pub closed: bool,
    /// Dense samples along the curve and their running lengths.
    samples: Vec<DVec3>,
    lengths: Vec<f64>,
}

/// Samples per span between two points, for measuring length.
const PER_SPAN: usize = 48;

impl Spline {
    /// Needs at least two distinct points (three for a closed one).
    pub fn new(points: Vec<DVec3>, closed: bool) -> Spline {
        Spline::with_ends(points, closed, None, None)
    }

    /// An open spline whose ends are steered by unseen points before the
    /// first and after the last (by default each end carries straight on).
    pub fn with_ends(points: Vec<DVec3>, closed: bool, before: Option<DVec3>, after: Option<DVec3>) -> Spline {
        let n = points.len();
        let spans = if closed { n } else { n - 1 };
        let p = |i: isize| -> DVec3 {
            if closed {
                points[i.rem_euclid(n as isize) as usize]
            } else if i < 0 {
                before.unwrap_or(2.0 * points[0] - points[1])
            } else if i as usize >= n {
                after.unwrap_or(2.0 * points[n - 1] - points[n - 2])
            } else {
                points[i as usize]
            }
        };
        let mut samples = Vec::with_capacity(spans * PER_SPAN + 1);
        for s in 0..spans as isize {
            let q = [p(s - 1), p(s), p(s + 1), p(s + 2)];
            for k in 0..PER_SPAN {
                samples.push(catmull_rom(q, k as f64 / PER_SPAN as f64));
            }
        }
        samples.push(if closed { points[0] } else { points[n - 1] });
        let mut lengths = Vec::with_capacity(samples.len());
        let mut acc = 0.0;
        lengths.push(0.0);
        for w in samples.windows(2) {
            acc += (w[1] - w[0]).length();
            lengths.push(acc);
        }
        Spline { points, closed, samples, lengths }
    }

    pub fn length(&self) -> f64 {
        *self.lengths.last().unwrap()
    }

    /// The point a fraction `t` of the way along (by length). Outside
    /// 0..1 a closed spline wraps around and an open one stops at its ends.
    pub fn at(&self, t: f64) -> DVec3 {
        let t = if self.closed { t.rem_euclid(1.0) } else { t.clamp(0.0, 1.0) };
        let total = self.length();
        if total == 0.0 {
            return self.samples[0];
        }
        let d = t * total;
        let i = self.lengths.partition_point(|&l| l <= d).clamp(1, self.lengths.len() - 1);
        let (l0, l1) = (self.lengths[i - 1], self.lengths[i]);
        let f = if l1 > l0 { (d - l0) / (l1 - l0) } else { 0.0 };
        self.samples[i - 1].lerp(self.samples[i], f)
    }

    /// The unit direction of travel at `t`.
    pub fn tangent(&self, t: f64) -> DVec3 {
        let h = 0.5 / (self.samples.len() as f64);
        let (a, b) = if self.closed {
            (t - h, t + h)
        } else {
            let t = t.clamp(0.0, 1.0);
            ((t - h).max(0.0), (t + h).min(1.0))
        };
        (self.at(b) - self.at(a)).normalize_or(DVec3::Y)
    }

    /// `count + 1` points evenly spaced along it (the last repeats the
    /// first if closed), with tangents and rotation-minimizing frames.
    pub fn frames(&self, count: usize) -> Vec<Frame> {
        let ts: Vec<f64> = (0..=count).map(|i| i as f64 / count as f64).collect();
        let pos: Vec<DVec3> = ts.iter().map(|&t| self.at(t)).collect();
        let tan: Vec<DVec3> = ts.iter().map(|&t| self.tangent(t)).collect();
        // first frame: the profile's y as close to world up as it can be
        let t0 = tan[0];
        let up = if t0.y.abs() > 0.999 { DVec3::NEG_Z } else { DVec3::Y };
        let s0 = (up - up.dot(t0) * t0).normalize();
        let mut r = s0.cross(t0);
        let mut frames = vec![Frame { p: pos[0], t: t0, r, s: s0 }];
        // double reflection (Wang, Jüttler, Zheng & Liu 2008)
        for i in 0..count {
            let v1 = pos[i + 1] - pos[i];
            let c1 = v1.dot(v1);
            let (rl, tl) = if c1 > 1e-24 {
                (r - (2.0 / c1) * v1.dot(r) * v1, tan[i] - (2.0 / c1) * v1.dot(tan[i]) * v1)
            } else {
                (r, tan[i])
            };
            let v2 = tan[i + 1] - tl;
            let c2 = v2.dot(v2);
            r = if c2 > 1e-24 { rl - (2.0 / c2) * v2.dot(rl) * v2 } else { rl };
            let t = tan[i + 1];
            r = (r - r.dot(t) * t).normalize_or(frames[i].r);
            frames.push(Frame { p: pos[i + 1], t, r, s: t.cross(r) });
        }
        if self.closed {
            // the frame comes back turned by some angle: spread the
            // correction along the loop so the ends meet
            let last = frames[count];
            let angle = last.r.dot(frames[0].s).atan2(last.r.dot(frames[0].r));
            for (i, f) in frames.iter_mut().enumerate() {
                let q = DQuat::from_axis_angle(f.t, -angle * i as f64 / count as f64);
                f.r = q * f.r;
                f.s = f.t.cross(f.r);
            }
        }
        frames
    }
}

/// A point on a path with its direction `t` and the two axes `r`, `s`
/// a profile's x and y are laid along. `(r, s, t)` is right-handed.
#[derive(Debug, Clone, Copy)]
pub struct Frame {
    pub p: DVec3,
    pub t: DVec3,
    pub r: DVec3,
    pub s: DVec3,
}

/// Centripetal Catmull–Rom between q[1] and q[2] (Barry–Goldman pyramid).
fn catmull_rom(q: [DVec3; 4], u: f64) -> DVec3 {
    let knot = |a: DVec3, b: DVec3| (a - b).length().sqrt().max(1e-9);
    let t0 = 0.0;
    let t1 = t0 + knot(q[0], q[1]);
    let t2 = t1 + knot(q[1], q[2]);
    let t3 = t2 + knot(q[2], q[3]);
    let t = t1 + u * (t2 - t1);
    let lerp = |a: DVec3, b: DVec3, ta: f64, tb: f64| a * ((tb - t) / (tb - ta)) + b * ((t - ta) / (tb - ta));
    let a1 = lerp(q[0], q[1], t0, t1);
    let a2 = lerp(q[1], q[2], t1, t2);
    let a3 = lerp(q[2], q[3], t2, t3);
    let b1 = lerp(a1, a2, t0, t2);
    let b2 = lerp(a2, a3, t1, t3);
    lerp(b1, b2, t1, t2)
}

/// Twice the signed area of a 2D polygon (positive = counter-clockwise).
pub fn signed_area(p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    (0..n).map(|i| {
        let (a, b) = (p[i], p[(i + 1) % n]);
        a.0 * b.1 - b.0 * a.1
    }).sum()
}

/// Triangulate a simple counter-clockwise polygon by ear clipping.
pub fn triangulate(p: &[(f64, f64)]) -> Vec<[u32; 3]> {
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    let inside = |q: (f64, f64), a, b, c| cross(a, b, q) >= 0.0 && cross(b, c, q) >= 0.0 && cross(c, a, q) >= 0.0;
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::new();
    let mut guard = 0;
    while idx.len() > 3 && guard < p.len() * p.len() {
        guard += 1;
        let n = idx.len();
        let mut clipped = false;
        for i in 0..n {
            let (ia, ib, ic) = (idx[(i + n - 1) % n], idx[i], idx[(i + 1) % n]);
            let (a, b, c) = (p[ia], p[ib], p[ic]);
            if cross(a, b, c) <= 0.0 {
                continue; // reflex or flat corner
            }
            if idx.iter().any(|&j| j != ia && j != ib && j != ic && inside(p[j], a, b, c)) {
                continue;
            }
            out.push([ia as u32, ib as u32, ic as u32]);
            idx.remove(i);
            clipped = true;
            break;
        }
        if !clipped {
            break; // not simple: fan the rest
        }
    }
    for k in 1..idx.len().saturating_sub(1) {
        out.push([idx[0] as u32, idx[k] as u32, idx[k + 1] as u32]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_through_points_at_even_speed() {
        let pts = vec![DVec3::ZERO, DVec3::new(1.0, 0.0, 0.0), DVec3::new(1.0, 1.0, 0.0), DVec3::new(3.0, 1.0, 1.0)];
        let s = Spline::new(pts.clone(), false);
        assert!(s.at(0.0).abs_diff_eq(pts[0], 1e-12));
        assert!(s.at(1.0).abs_diff_eq(pts[3], 1e-12));
        for p in &pts {
            let near = (0..=2000).map(|i| (s.at(i as f64 / 2000.0) - *p).length()).fold(f64::INFINITY, f64::min);
            assert!(near < 2e-3 * s.length(), "misses {p}");
        }
        // equal steps in t are equal steps in distance
        let steps: Vec<f64> = (0..50).map(|i| (s.at((i + 1) as f64 / 50.0) - s.at(i as f64 / 50.0)).length()).collect();
        let mean = s.length() / 50.0;
        assert!(steps.iter().all(|d| (d - mean).abs() < 0.02 * mean), "{steps:?}");
        // a straight line is its own length
        let line = Spline::new(vec![DVec3::ZERO, DVec3::new(0.0, 0.0, 2.0)], false);
        assert!((line.length() - 2.0).abs() < 1e-9);
        assert!(line.tangent(0.5).abs_diff_eq(DVec3::Z, 1e-9));
    }

    #[test]
    fn frames_are_orthonormal_and_close_on_loops() {
        let pts: Vec<DVec3> = (0..6).map(|i| {
            let a = i as f64 / 6.0 * std::f64::consts::TAU;
            DVec3::new(a.cos(), 0.3 * (2.0 * a).sin(), a.sin())
        }).collect();
        let s = Spline::new(pts, true);
        let f = s.frames(120);
        for fr in &f {
            assert!((fr.r.length() - 1.0).abs() < 1e-9 && fr.r.dot(fr.t).abs() < 1e-9);
            assert!(fr.s.abs_diff_eq(fr.t.cross(fr.r), 1e-9));
        }
        assert!(f[0].r.abs_diff_eq(f[120].r, 1e-6), "{} vs {}", f[0].r, f[120].r);
        // a flat path keeps the profile's y pointing up
        let flat = Spline::new(vec![DVec3::ZERO, DVec3::X, DVec3::new(2.0, 0.0, 1.0)], false);
        assert!(flat.frames(20).iter().all(|f| f.s.abs_diff_eq(DVec3::Y, 1e-6)));
    }

    #[test]
    fn ear_clipping() {
        // an L shape: 6 corners, 4 triangles, covering its area
        let l = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0)];
        let t = triangulate(&l);
        assert_eq!(t.len(), 4);
        let area: f64 = t.iter().map(|tri| signed_area(&tri.map(|i| l[i as usize]))).sum();
        assert!((area - signed_area(&l)).abs() < 1e-12 && (area - 6.0).abs() < 1e-12);
    }
}
