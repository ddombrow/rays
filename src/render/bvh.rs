//! A bounding volume hierarchy over anything with a box: the world's
//! solids, a mesh's triangles. Built with binned SAH (surface area
//! heuristic), traversed front to back.

use glam::DVec3;

use super::geometry::Aabb;

struct Node {
    bb: Aabb,
    /// For leaves: first index into `order`; for interior nodes: the left
    /// child (the right one is `start + 1`).
    start: u32,
    /// Leaf item count; 0 for interior nodes.
    count: u32,
}

pub struct Bvh {
    nodes: Vec<Node>,
    /// Item ids, leaf by leaf.
    order: Vec<u32>,
}

const BINS: usize = 12;
/// Leaves never hold more than this many items.
const MAX_LEAF: usize = 8;
/// Past this depth, split at the median: keeps the tree within the
/// traversal stack whatever the input.
const MAX_SAH_DEPTH: usize = 40;
const STACK: usize = 128;

fn area(b: &Aabb) -> f64 {
    let e = (b.max - b.min).max(DVec3::ZERO);
    e.x * e.y + e.y * e.z + e.z * e.x
}

impl Bvh {
    /// Items are (id, bounds); their order is changed.
    pub fn new(items: &mut [(u32, Aabb)]) -> Bvh {
        let mut bvh = Bvh { nodes: Vec::with_capacity(items.len() * 2), order: Vec::with_capacity(items.len()) };
        if !items.is_empty() {
            bvh.nodes.push(Node { bb: Aabb::EMPTY, start: 0, count: 0 });
            bvh.build(0, items, 0);
        }
        bvh
    }

    /// Bounds of everything; empty if there are no items.
    pub fn bounds(&self) -> Aabb {
        self.nodes.first().map(|n| n.bb).unwrap_or(Aabb::EMPTY)
    }

    fn leaf(&mut self, node: usize, items: &[(u32, Aabb)]) {
        self.nodes[node].start = self.order.len() as u32;
        self.nodes[node].count = items.len() as u32;
        self.order.extend(items.iter().map(|(i, _)| *i));
    }

    fn build(&mut self, node: usize, items: &mut [(u32, Aabb)], depth: usize) {
        let bb = items.iter().fold(Aabb::EMPTY, |a, (_, b)| a.union(*b));
        self.nodes[node].bb = bb;
        let n = items.len();
        if n <= 2 {
            return self.leaf(node, items);
        }
        let cb = items.iter().fold(Aabb::EMPTY, |a, (_, b)| {
            let c = b.centroid();
            a.union(Aabb { min: c, max: c })
        });
        let ext = cb.max - cb.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z { 0 } else if ext.y >= ext.z { 1 } else { 2 };

        let mid = if ext[axis] <= 0.0 {
            // all centroids coincide: nothing to separate them by
            if n <= MAX_LEAF {
                return self.leaf(node, items);
            }
            n / 2
        } else if depth >= MAX_SAH_DEPTH {
            items.select_nth_unstable_by(n / 2, |a, b| a.1.centroid()[axis].total_cmp(&b.1.centroid()[axis]));
            n / 2
        } else {
            match sah_split(items, &cb, &bb) {
                Some(mid) => mid,
                None if n <= MAX_LEAF => return self.leaf(node, items),
                None => {
                    items.select_nth_unstable_by(n / 2, |a, b| a.1.centroid()[axis].total_cmp(&b.1.centroid()[axis]));
                    n / 2
                }
            }
        };

        let left = self.nodes.len();
        self.nodes.push(Node { bb: Aabb::EMPTY, start: 0, count: 0 });
        self.nodes.push(Node { bb: Aabb::EMPTY, start: 0, count: 0 });
        self.nodes[node].start = left as u32;
        let (l, r) = items.split_at_mut(mid);
        self.build(left, l, depth + 1);
        self.build(left + 1, r, depth + 1);
    }

    /// Visit the items whose boxes the ray crosses within [tmin, tmax],
    /// nearest boxes first. `visit(id, &mut tmax)` may shrink `tmax` (a hit
    /// was found) and returns true to stop.
    #[inline]
    pub fn traverse(&self, o: DVec3, inv_d: DVec3, tmin: f64, mut tmax: f64, mut visit: impl FnMut(u32, &mut f64) -> bool) {
        if self.nodes.is_empty() || self.nodes[0].bb.hit(o, inv_d, tmin, tmax).is_none() {
            return;
        }
        let mut stack = [0u32; STACK];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let n = &self.nodes[stack[sp] as usize];
            if n.bb.hit(o, inv_d, tmin, tmax).is_none() {
                continue;
            }
            if n.count > 0 {
                for k in n.start..n.start + n.count {
                    if visit(self.order[k as usize], &mut tmax) {
                        return;
                    }
                }
                continue;
            }
            // push the far child first so the near one is visited first
            let (l, r) = (n.start, n.start + 1);
            let dl = self.nodes[l as usize].bb.hit(o, inv_d, tmin, tmax);
            let dr = self.nodes[r as usize].bb.hit(o, inv_d, tmin, tmax);
            match (dl, dr) {
                (Some(a), Some(b)) => {
                    let (near, far) = if a <= b { (l, r) } else { (r, l) };
                    stack[sp] = far;
                    stack[sp + 1] = near;
                    sp += 2;
                }
                (Some(_), None) => {
                    stack[sp] = l;
                    sp += 1;
                }
                (None, Some(_)) => {
                    stack[sp] = r;
                    sp += 1;
                }
                (None, None) => {}
            }
        }
    }
}

/// Partition `items` at the cheapest binned SAH plane; returns the split
/// index, or None when no split beats keeping them all in one leaf.
fn sah_split(items: &mut [(u32, Aabb)], cb: &Aabb, bb: &Aabb) -> Option<usize> {
    let n = items.len();
    let ext = cb.max - cb.min;
    let bin_of = |c: DVec3, axis: usize| -> usize {
        let f = (c[axis] - cb.min[axis]) / ext[axis] * BINS as f64;
        (f as usize).min(BINS - 1)
    };
    let mut best: Option<(f64, usize, usize)> = None; // (cost, axis, split bin)
    for axis in 0..3 {
        if ext[axis] <= 0.0 {
            continue;
        }
        let mut boxes = [Aabb::EMPTY; BINS];
        let mut counts = [0usize; BINS];
        for (_, b) in items.iter() {
            let i = bin_of(b.centroid(), axis);
            boxes[i] = boxes[i].union(*b);
            counts[i] += 1;
        }
        // sweep from the right, then from the left
        let mut right_area = [0.0; BINS];
        let mut right_count = [0usize; BINS];
        let (mut acc, mut cnt) = (Aabb::EMPTY, 0);
        for i in (1..BINS).rev() {
            acc = acc.union(boxes[i]);
            cnt += counts[i];
            right_area[i] = area(&acc);
            right_count[i] = cnt;
        }
        let (mut acc, mut cnt) = (Aabb::EMPTY, 0);
        for split in 1..BINS {
            acc = acc.union(boxes[split - 1]);
            cnt += counts[split - 1];
            if cnt == 0 || right_count[split] == 0 {
                continue;
            }
            let cost = area(&acc) * cnt as f64 + right_area[split] * right_count[split] as f64;
            if best.is_none_or(|(c, ..)| cost < c) {
                best = Some((cost, axis, split));
            }
        }
    }
    let (cost, axis, split) = best?;
    // cost of a leaf vs. two children (traversal step ~ one item test)
    if n <= MAX_LEAF && cost / area(bb).max(1e-300) + 1.0 >= n as f64 {
        return None;
    }
    let mut mid = 0;
    for i in 0..n {
        if bin_of(items[i].1.centroid(), axis) < split {
            items.swap(i, mid);
            mid += 1;
        }
    }
    (mid > 0 && mid < n).then_some(mid)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every box the ray crosses is visited, whatever the layout.
    #[test]
    fn visits_every_crossed_box() {
        let mut rng = 12345u64;
        let mut r = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let boxes: Vec<Aabb> = (0..2000)
            .map(|_| {
                let c = DVec3::new(r(), r(), r()) * 10.0;
                let h = DVec3::new(r(), r(), r()) * 0.3 + 0.01;
                Aabb { min: c - h, max: c + h }
            })
            .collect();
        let mut items: Vec<(u32, Aabb)> = boxes.iter().enumerate().map(|(i, b)| (i as u32, *b)).collect();
        let bvh = Bvh::new(&mut items);
        for _ in 0..200 {
            let o = DVec3::new(r(), r(), r()) * 14.0 - 2.0;
            let d = (DVec3::new(r(), r(), r()) - 0.5).normalize();
            let inv = DVec3::ONE / d;
            let mut seen = vec![false; boxes.len()];
            bvh.traverse(o, inv, 0.0, f64::INFINITY, |i, _| {
                seen[i as usize] = true;
                false
            });
            for (i, b) in boxes.iter().enumerate() {
                if b.hit(o, inv, 0.0, f64::INFINITY).is_some() {
                    assert!(seen[i], "box {i} missed");
                }
            }
        }
    }

    #[test]
    fn identical_boxes() {
        let b = Aabb { min: DVec3::ZERO, max: DVec3::ONE };
        let mut items: Vec<(u32, Aabb)> = (0..1000).map(|i| (i, b)).collect();
        let bvh = Bvh::new(&mut items);
        let mut n = 0;
        bvh.traverse(DVec3::new(0.5, 0.5, -1.0), DVec3::ONE / DVec3::Z, 0.0, f64::INFINITY, |_, _| {
            n += 1;
            false
        });
        assert_eq!(n, 1000);
    }
}
