// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Close Small Gaps: reduction that may close tiny gaps and tunnels, for meshes `qem` can't take low enough. `qem`
//! refuses every collapse that closes a tunnel, and each tunnel needs triangles, so a model full of them has a floor,
//! and close to it only bad collapses are left and big shapes fold up.
//!
//! `qem` runs first, exactly as always. From its mesh a little above its floor a second run goes on with the same
//! quadrics (Garland and Heckbert 1997, "Surface Simplification Using Quadric Error Metrics", whose pair merges may join
//! surfaces) on a mesh that needn't stay a surface (after Popovic and Hoppe 1997, "Progressive Simplicial Complexes").
//! What `qem` forbids has a price here, in the quadrics' own unit (area times distance squared), in the same heap:
//! - closing a gap: its width squared times the area of the ring round it;
//! - two faces of a thin wall falling onto each other: their area times how far the nearest surface left is, squared;
//! - a whole loose piece: the same, over all of it. The last surface never goes.
//!
//! Every size is a prefix of that run too, and wherever `qem`'s own mesh is as near to the source, that one is given.

use super::{cross, dot, q_add, q_eval, q_plane, sub, Collapse, Grid, Run, BORDER_WEIGHT, Q};
use crate::near::{closest_on_triangle, nearest_faces, FaceTree, Watch};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

type V3 = [f64; 3];

const LEAST: u32 = 4; // `qem` runs this far down, whatever is asked, to find its floor
const START: u32 = 14_000; // the closing run starts at this many triangles,
const ABOVE_FLOOR: u32 = 4; // or at this many times the floor when that is more: higher up `qem` is not short of good collapses
const STEP_TURN: f64 = 0.2; // a face may turn at most 78 degrees in one collapse
const SPOTS: usize = 64; // a loose piece is priced from this many points spread over all of it
const PROBES: usize = 20_000; // points on the source that say which mesh is nearer to it
const BETTER: f64 = 1.02; // the closing run must be this much nearer: a near tie isn't worth edges with three faces
const NOISE: f64 = 1e-7; // of the model's size: under this two distances are the same (FaceTree is in single precision)
const NONE: u32 = u32::MAX;

/// Middle and width of a gap that was closed.
pub type Gap = (V3, f64);

/// One size: the mesh, the source triangle each triangle is, and the gaps closed on the way to it.
pub struct Level {
    pub points: Vec<f64>,
    pub tris: Vec<i64>,
    pub owner: Vec<i64>,
    pub gaps: Vec<Gap>,
}

/// `qem`'s run and, with gaps closing, the one that goes on from it.
pub struct Reduction {
    core: Run,
    closing: Option<Closing>,
}

struct Closing {
    run: Run,
    owner: Vec<i64>, // the source triangle each triangle it starts from is
    joins: Vec<Join>,
    probes: Vec<f64>, // in the box of size one, like everything below
    low: V3,
    span: f64,
}

/// One collapse across a gap. A long tunnel takes several.
struct Join {
    gap: u32,
    also: Vec<u32>, // gaps found to be the same one: a long tunnel closed from both ends
    at: V3,
    width: f64,
    step: u32, // how many collapses it takes to get here
}

/// Runs everything down to `least` triangles. `close` is the widest gap that may close, in the points' unit; 0 closes
/// none (`qem::run`, bit for bit) and infinity leaves it to the price. `locked` vertices (may be empty) never move or go.
pub fn run(points: &[f64], tris: &[u32], locked: &[bool], least: u32, close: f64) -> Reduction {
    if !(close > 0.0) {
        return Reduction { core: super::run(points, tris, locked, least), closing: None };
    }
    let watch = Watch::now();
    let core = super::run(points, tris, locked, least.min(LEAST));
    let closing = if tris.is_empty() || watch.stopped() { None } else { Some(go_on(&core, locked, least, close, &watch)) };
    Reduction { core, closing }
}

fn go_on(core: &Run, locked: &[bool], least: u32, close: f64, watch: &Watch) -> Closing {
    let start = START.max(core.smallest().saturating_mul(ABOVE_FLOOR));
    let (points, tris, owner) = if start >= core.faces {
        (core.points.clone(), core.tris.iter().map(|&v| v as i64).collect(), (0..core.faces as i64).collect())
    } else {
        core.level(start)
    };
    let tris: Vec<u32> = tris.iter().map(|&v| v as u32).collect();
    let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in core.points.chunks_exact(3) {
        for k in 0..3 {
            low[k] = low[k].min(p[k]);
            high[k] = high[k].max(p[k]);
        }
    }
    let span = dot(sub(high, low), sub(high, low)).sqrt().max(1e-300);
    let boxed = |p: &[f64]| [(p[0] - low[0]) / span, (p[1] - low[1]) / span, (p[2] - low[2]) / span];
    // `qem` leaves a locked point exactly where it was, so its place says which ones they are.
    let bits = |p: &[f64]| [p[0].to_bits(), p[1].to_bits(), p[2].to_bits()];
    let held: std::collections::HashSet<[u64; 3]> = core.points.chunks_exact(3).zip(locked).filter(|(_, &l)| l).map(|(p, _)| bits(p)).collect();
    let locked = points.chunks_exact(3).map(|p| held.contains(&bits(p))).collect();
    let mut work = Work::new(points.chunks_exact(3).map(boxed).collect(), &tris, locked, close / span);
    work.reduce(least, watch);
    let source = |t: usize| [0, 1, 2].map(|k| boxed(&core.points[core.tris[3 * t + k] as usize * 3..][..3]));
    let probes = spread(core.faces as usize, source, PROBES).into_iter().flatten().collect();
    let faces = work.tris.len() as u32;
    let run = Run { points, tris, collapses: work.collapses, faces, seams: None, gone: work.gone }.with_span(low, span);
    Closing { run, owner, joins: work.joins, probes, low, span }
}

impl Reduction {
    pub fn smallest(&self) -> u32 {
        self.closing.as_ref().map_or(self.core.smallest(), |c| c.run.smallest().min(self.core.smallest()))
    }

    /// The mesh at `wanted` triangles, or as near as the run could get.
    pub fn level(&self, wanted: u32) -> Level {
        let (points, tris, owner) = self.core.level(wanted);
        let today = Level { points, tris, owner, gaps: Vec::new() };
        let Some(c) = self.closing.as_ref().filter(|c| wanted < c.run.faces) else {
            return today;
        };
        let (points, tris, owner) = c.run.level(wanted);
        let (now, then) = (tris.len() / 3, today.tris.len() / 3);
        let nearer = || {
            let (new, old) = (c.away(&points, &tris), c.away(&today.points, &today.tris));
            new.0 * BETTER <= old.0 + NOISE && new.1 * BETTER <= old.1 + NOISE
        };
        let small = |n: usize| n <= wanted as usize;
        let ours = match (small(now), small(then)) {
            _ if then == 0 => true, // never nothing; the closing run always leaves something
            (true, true) => nearer(),
            (true, false) => true,
            (false, true) => false,
            (false, false) => now < then,
        };
        if !ours {
            return today;
        }
        let mut gaps: Vec<Option<Gap>> = Vec::new(); // numbered as they come
        let mut same = crate::topo::Dsu::new(c.joins.iter().map(|j| j.gap as usize + 1).max().unwrap_or(0));
        let steps = 1 + c.run.collapses.iter().take_while(|s| s.faces_left > wanted).count() as u32;
        for j in c.joins.iter().take_while(|j| j.step <= steps) {
            gaps.resize(gaps.len().max(j.gap as usize + 1), None);
            let mut one: Gap = ([0, 1, 2].map(|k| j.at[k] * c.span + c.low[k]), j.width * c.span);
            for g in std::iter::once(j.gap).chain(j.also.iter().copied()) {
                let known = same.find(g) as usize;
                if let Some((at, width)) = gaps[known].take() {
                    one = (at, one.1.max(width));
                }
                same.union(j.gap, g);
            }
            gaps[same.find(j.gap) as usize] = Some(one);
        }
        let gaps = gaps.into_iter().flatten().collect();
        Level { points, tris, owner: owner.iter().map(|&t| c.owner[t as usize]).collect(), gaps }
    }
}

impl Closing {
    /// How far the source is from this mesh: the mean, and what 99 % of it is within.
    fn away(&self, points: &[f64], tris: &[i64]) -> (f64, f64) {
        let boxed: Vec<f64> = points.iter().enumerate().map(|(i, x)| (x - self.low[i % 3]) / self.span).collect();
        let starts: Vec<i64> = (0..=tris.len() as i64 / 3).map(|t| 3 * t).collect();
        let (_, rows) = nearest_faces(&FaceTree::new(&boxed, &starts, tris), &self.probes, &Default::default());
        let mut away: Vec<f64> = rows.iter().map(|r| r.2).collect();
        let mean = away.iter().sum::<f64>() / away.len() as f64;
        let at = away.len() * 99 / 100;
        (mean, *away.select_nth_unstable_by(at, f64::total_cmp).1)
    }
}

/// `count` points spread evenly over the area of `faces` triangles (Roberts' R2 sequence inside each).
fn spread(faces: usize, corners: impl Fn(usize) -> [V3; 3], count: usize) -> Vec<V3> {
    let mut sum = 0.0;
    let up_to: Vec<f64> = (0..faces)
        .map(|t| {
            let [a, b, c] = corners(t);
            sum += area(a, b, c);
            sum
        })
        .collect();
    (0..count)
        .map(|i| {
            let goal = (i as f64 + 0.5) / count as f64 * sum;
            let [a, b, c] = corners(up_to.partition_point(|&s| s < goal).min(faces - 1));
            let x = (0.5 + (i + 1) as f64 * 0.754_877_666_246_692_7).fract().sqrt();
            let y = (0.5 + (i + 1) as f64 * 0.569_840_290_998_053_2).fract();
            [0, 1, 2].map(|k| a[k] * (1.0 - x) + b[k] * x * (1.0 - y) + c[k] * x * y)
        })
        .collect()
}

fn area(a: V3, b: V3, c: V3) -> f64 {
    let n = cross(sub(b, a), sub(c, a));
    dot(n, n).sqrt() * 0.5
}

#[derive(Clone, Copy)]
struct Entry {
    cost: f64,
    a: u32, // NONE: b is a loose piece, to take away whole
    b: u32,
    stamp_a: u32,
    stamp_b: u32,
    way: u8, // 0 the best point, 1 the middle, 2 at a, 3 at b
    priced: bool, // what it closes is in the cost
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.total_cmp(&self.cost).then_with(|| (other.a, other.b, other.way).cmp(&(self.a, self.b, self.way))) // smallest first
    }
}

struct Work {
    p: Vec<V3>,
    home: Vec<V3>, // where each vertex, or the nearest one merged into it, was at the start
    q: Vec<Q>,
    tris: Vec<[u32; 3]>,
    around: Vec<Vec<u32>>, // live triangles at each vertex
    locked: Vec<bool>,
    stamp: Vec<u32>, // NONE once the vertex is gone
    grid: Grid, // the live triangles by place
    heap: BinaryHeap<Entry>,
    piece: Vec<u32>, // the loose piece each triangle is in
    pieces: Vec<Vec<u32>>,
    widest: f64,
    gap: Vec<u32>, // the closed gap each triangle is a wall of, or NONE
    gaps: u32,
    mark: Vec<u32>, // scratch: neighbour marks by generation
    generation: u32,
    live: u32,
    gone: Vec<u32>,
    collapses: Vec<Collapse>,
    joins: Vec<Join>,
}

impl Work {
    fn new(p: Vec<V3>, tris: &[u32], locked: Vec<bool>, widest: f64) -> Work {
        let (nv, nf) = (p.len(), tris.len() / 3);
        let mut s = Work {
            q: vec![[0.0; 10]; nv],
            tris: tris.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(),
            around: vec![Vec::new(); nv],
            locked,
            stamp: vec![0; nv],
            grid: Grid { base: 1.0, levels: Vec::new(), home: vec![(Grid::NOWHERE, [0; 3]); nf] },
            heap: BinaryHeap::new(),
            piece: Vec::with_capacity(nf),
            pieces: Vec::new(),
            widest,
            gap: vec![NONE; nf],
            gaps: 0,
            mark: vec![0; nv],
            generation: 0,
            live: nf as u32,
            gone: vec![NONE; nf],
            collapses: Vec::new(),
            joins: Vec::new(),
            home: p.clone(),
            p,
        };
        let side = |t: &[u32; 3]| dot(sub(s.p[t[1] as usize], s.p[t[0] as usize]), sub(s.p[t[1] as usize], s.p[t[0] as usize])).sqrt();
        s.grid.base = (s.tris.iter().map(side).sum::<f64>() / nf.max(1) as f64).max(1e-9);
        let mut joined = crate::topo::Dsu::new(nv);
        let mut edges: Vec<(u32, u32, u32)> = Vec::with_capacity(nf * 3);
        for t in 0..nf as u32 {
            s.place(t);
            let tri = s.tris[t as usize];
            let [a, b, c] = s.corners(t);
            let n = cross(sub(b, a), sub(c, a));
            let twice = dot(n, n).sqrt();
            if twice > 0.0 {
                let unit = n.map(|x| x / twice);
                let plane = q_plane(unit, -dot(unit, a), twice * 0.5);
                tri.iter().for_each(|&v| q_add(&mut s.q[v as usize], &plane));
            }
            for k in 0..3 {
                let (x, y) = (tri[k], tri[(k + 1) % 3]);
                s.around[x as usize].push(t);
                joined.union(x, y);
                edges.push((x.min(y), x.max(y), t));
            }
        }
        let mut number = vec![NONE; nv];
        for t in 0..nf {
            let root = joined.find(s.tris[t][0]) as usize;
            if number[root] == NONE {
                number[root] = s.pieces.len() as u32;
                s.pieces.push(Vec::new());
            }
            s.piece.push(number[root]);
            s.pieces[number[root] as usize].push(t as u32);
        }
        crate::topo::sort(&mut edges);
        let edges: Vec<&[(u32, u32, u32)]> = edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)).collect();
        for e in edges.iter().filter(|e| e.len() == 1) {
            let [a, b, c] = s.corners(e[0].2);
            s.hold(e[0].0, e[0].1, cross(sub(b, a), sub(c, a)), BORDER_WEIGHT);
        }
        for e in &edges {
            s.push(e[0].0, e[0].1, 0);
        }
        if s.pieces.len() > 1 {
            let worth: Vec<Option<f64>> = (0..s.pieces.len()).into_par_iter().map(|i| s.worth(i as u32)).collect();
            for (i, w) in worth.into_iter().enumerate() {
                s.push_piece(i as u32, w);
            }
        }
        s
    }

    fn corners(&self, t: u32) -> [V3; 3] {
        self.tris[t as usize].map(|v| self.p[v as usize])
    }

    fn place(&mut self, t: u32) {
        let (low, high) = super::State::bounds(&self.corners(t));
        self.grid.insert(t, low, high);
    }

    /// Holds the line a-b with a plane through it, square to a face with normal `m`.
    fn hold(&mut self, a: u32, b: u32, m: V3, weight: f64) {
        let along = sub(self.p[b as usize], self.p[a as usize]);
        let side = cross(along, m);
        let length = dot(side, side).sqrt();
        if length > 0.0 {
            let unit = side.map(|x| x / length);
            let plane = q_plane(unit, -dot(unit, self.p[a as usize]), weight * dot(along, along));
            q_add(&mut self.q[a as usize], &plane);
            q_add(&mut self.q[b as usize], &plane);
        }
    }

    fn target(&self, a: u32, b: u32, way: u8) -> Option<V3> {
        let (pa, pb) = (self.p[a as usize], self.p[b as usize]);
        match (self.locked[a as usize], self.locked[b as usize]) {
            (true, true) => return None,
            (true, _) => return (way == 2).then_some(pa),
            (_, true) => return (way == 3).then_some(pb),
            _ => {}
        }
        let middle = [0, 1, 2].map(|k| (pa[k] + pb[k]) * 0.5);
        match way {
            0 => {
                // A little pull towards the middle, so there is a best point also where the surface is flat.
                let mut q = self.q[a as usize];
                q_add(&mut q, &self.q[b as usize]);
                let pull = 1e-9 * (q[0] + q[4] + q[7]);
                for k in [0, 4, 7] {
                    q[k] += pull;
                }
                let (a, b, c, e, f, i) = (q[0], q[1], q[2], q[4], q[5], q[7]);
                let (x, y, z) = (pull * middle[0] - q[3], pull * middle[1] - q[6], pull * middle[2] - q[8]);
                let (m0, m1, m2) = (e * i - f * f, c * f - b * i, b * f - c * e);
                let det = a * m0 + b * m1 + c * m2;
                if !(det.abs() > 0.0) {
                    return None;
                }
                let at = [
                    (m0 * x + m1 * y + m2 * z) / det,
                    (m1 * x + (a * i - c * c) * y + (b * c - a * f) * z) / det,
                    (m2 * x + (b * c - a * f) * y + (a * e - b * b) * z) / det,
                ];
                let (off, side) = (sub(at, middle), sub(pa, pb));
                (dot(off, off) <= 4.0 * dot(side, side)).then_some(at)
            }
            1 => Some(middle),
            2 => Some(pa),
            _ => Some(pb),
        }
    }

    fn push(&mut self, a: u32, b: u32, first_way: u8) {
        let (a, b) = (a.min(b), a.max(b));
        for way in first_way..4 {
            if let Some(at) = self.target(a, b, way) {
                let mut q = self.q[a as usize];
                q_add(&mut q, &self.q[b as usize]);
                let side = sub(self.p[a as usize], self.p[b as usize]);
                let cost = q_eval(&q, at).abs() + 1e-9 * dot(side, side) * (q[0] + q[4] + q[7]);
                self.heap.push(Entry { cost, a, b, stamp_a: self.stamp[a as usize], stamp_b: self.stamp[b as usize], way, priced: false });
                return;
            }
        }
    }

    fn push_piece(&mut self, i: u32, worth: Option<f64>) {
        if let Some(cost) = worth {
            self.heap.push(Entry { cost, a: NONE, b: i, stamp_a: 0, stamp_b: 0, way: 0, priced: true });
        }
    }

    /// The squared distance from here to the nearest live triangle not left out.
    fn nearest(&self, at: V3, left_out: impl Fn(u32) -> bool) -> f64 {
        let mut reach = self.grid.base;
        loop {
            let mut best = 1e18; // nothing left at all
            self.grid.visit(at.map(|x| x - reach), at.map(|x| x + reach), |t| {
                if !left_out(t) {
                    let [a, b, c] = self.corners(t);
                    let d = sub(closest_on_triangle(at, a, b, c), at);
                    best = dot(d, d).min(best);
                }
            });
            if best <= reach * reach || reach > 4.0 {
                return best; // everything is in a box of size one
            }
            reach = if best < 1e18 { best.sqrt() * 1.000_001 } else { reach * 2.0 };
        }
    }

    /// What taking away piece `i` costs, priced over the whole of it: its biggest triangles may lie on a neighbour while
    /// the rest doesn't. None when it is gone already or holds a locked point.
    fn worth(&self, i: u32) -> Option<f64> {
        let faces: Vec<u32> = self.pieces[i as usize].iter().copied().filter(|&t| self.gone[t as usize] == NONE).collect();
        if faces.is_empty() || faces.iter().any(|&t| self.tris[t as usize].iter().any(|&v| self.locked[v as usize])) {
            return None;
        }
        let whole: f64 = faces.iter().map(|&t| { let [a, b, c] = self.corners(t); area(a, b, c) }).sum();
        let spots = spread(faces.len(), |k| self.corners(faces[k]), SPOTS);
        Some(3.0 * whole * spots.iter().map(|&x| self.nearest(x, |t| self.piece[t as usize] == i)).sum::<f64>() / SPOTS as f64)
    }

    fn reduce(&mut self, least: u32, watch: &Watch) {
        let mut before = NONE;
        let mut turn = 0u32;
        while self.live > least {
            turn = turn.wrapping_add(1);
            if turn % 1024 == 0 && watch.stopped() {
                return;
            }
            let Some(e) = self.heap.pop() else {
                if self.live == before {
                    return;
                }
                before = self.live; // edges refused earlier may be fine now; stop when a whole round gains nothing
                let mut again: Vec<(u32, u32)> = (0..self.tris.len())
                    .filter(|&t| self.gone[t] == NONE)
                    .flat_map(|t| { let [a, b, c] = self.tris[t]; [(a.min(b), a.max(b)), (b.min(c), b.max(c)), (c.min(a), c.max(a))] })
                    .collect();
                crate::topo::sort(&mut again);
                again.dedup();
                again.into_iter().for_each(|(a, b)| self.push(a, b, 0));
                continue;
            };
            if e.a == NONE {
                self.take_piece(e);
            } else if self.stamp[e.a as usize] == e.stamp_a && self.stamp[e.b as usize] == e.stamp_b {
                self.take_edge(e);
            }
        }
    }

    /// Takes these triangles away for good; `step` collapses later they are not there.
    fn take(&mut self, faces: &[u32], step: u32) {
        for &t in faces {
            self.gone[t as usize] = step;
            self.grid.remove(t);
            for v in self.tris[t as usize] {
                self.around[v as usize].retain(|&x| x != t);
            }
        }
        self.live -= faces.len() as u32;
    }

    fn take_piece(&mut self, e: Entry) {
        let Some(now) = self.worth(e.b) else { return };
        let faces: Vec<u32> = self.pieces[e.b as usize].iter().copied().filter(|&t| self.gone[t as usize] == NONE).collect();
        if faces.len() as u32 >= self.live {
            return; // never leave nothing
        }
        if now > e.cost * 1.02 + 1e-300 {
            return self.push_piece(e.b, Some(now)); // what it lay on has gone meanwhile
        }
        let at = self.tris[faces[0] as usize][0];
        for &t in &faces {
            for v in self.tris[t as usize] {
                self.stamp[v as usize] = NONE;
            }
        }
        self.take(&faces, self.collapses.len() as u32 + 1);
        self.collapses.push(Collapse { keep: at, drop: at, at: [f64::NAN; 3], faces_left: self.live }); // moves and joins nothing
    }

    /// The triangles that lose their area when a and b become one: (those with both ends, others that fall onto a twin,
    /// one of each pair of twins that face each other).
    fn squashed(&self, a: u32, b: u32) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
        let (mut shared, mut keys) = (Vec::new(), Vec::new());
        for v in [a, b] {
            for &t in &self.around[v as usize] {
                let tri = self.tris[t as usize];
                if v == a && tri.contains(&b) {
                    shared.push(t);
                } else if !tri.contains(&if v == a { b } else { a }) {
                    let tri = tri.map(|x| if x == b { a } else { x });
                    let mut key = tri;
                    key.sort_unstable();
                    let first = tri.iter().position(|&x| x == key[0]).unwrap();
                    keys.push((key, t, tri[(first + 1) % 3] == key[1]));
                }
            }
        }
        keys.sort_unstable();
        let (mut twins, mut facing) = (Vec::new(), Vec::new());
        for same in keys.chunk_by(|x, y| x.0 == y.0).filter(|s| s.len() > 1) {
            let mut open: Option<(u32, bool)> = None;
            for &(_, t, way) in same {
                match open {
                    None => open = Some((t, way)),
                    Some((_, other)) if other == way => twins.push(t), // facing the same way: one stays
                    Some((u, _)) => {
                        twins.extend([u, t]);
                        facing.push(t);
                        open = None;
                    }
                }
            }
        }
        (shared, twins, facing)
    }

    fn take_edge(&mut self, e: Entry) {
        let (a, b) = (e.a, e.b);
        let (shared, twins, facing) = self.squashed(a, b);
        if shared.is_empty() {
            return;
        }
        // Points next to both ends without a triangle between: each makes a ring with a and b that closes with them.
        self.generation += 3;
        let now = self.generation;
        let mut rings: Vec<u32> = Vec::new();
        for &t in &self.around[a as usize] {
            self.tris[t as usize].iter().for_each(|&v| self.mark[v as usize] = now);
        }
        for v in self.around[b as usize].iter().flat_map(|&t| self.tris[t as usize]) {
            if self.mark[v as usize] == now && v != a && v != b {
                self.mark[v as usize] = now + 1;
                rings.push(v);
            }
        }
        for v in shared.iter().flat_map(|&t| self.tris[t as usize]) {
            self.mark[v as usize] = now + 2;
        }
        rings.retain(|&v| self.mark[v as usize] == now + 1);
        let side = sub(self.p[a as usize], self.p[b as usize]);
        let width = dot(side, side).sqrt();
        let dead: Vec<u32> = shared.iter().chain(&twins).copied().collect();
        let apart = sub(self.home[a as usize], self.home[b as usize]);
        // A gap may not first shrink and then close: the limit holds for how wide it was, too.
        if (!rings.is_empty() && dot(apart, apart).sqrt().max(width) > self.widest) || dead.len() as u32 >= self.live {
            return;
        }
        let Some(at) = self.target(a, b, e.way) else { return };
        let mut stays = 0;
        for t in self.around[a as usize].iter().chain(&self.around[b as usize]).copied().filter(|t| !dead.contains(t)) {
            stays += 1;
            let old = self.corners(t);
            let tri = self.tris[t as usize];
            let new = [0, 1, 2].map(|k| if tri[k] == a || tri[k] == b { at } else { old[k] });
            let (m, n) = (cross(sub(old[1], old[0]), sub(old[2], old[0])), cross(sub(new[1], new[0]), sub(new[2], new[0])));
            if dot(m, n) <= STEP_TURN * (dot(m, m) * dot(n, n)).sqrt() {
                return self.push(a, b, e.way + 1);
            }
        }
        if !e.priced {
            let mut more: f64 = rings.iter().map(|&w| width * width * area(self.p[a as usize], self.p[b as usize], self.p[w as usize])).sum();
            let lost: &[u32] = if !facing.is_empty() || stays > 0 { &facing } else { &shared }; // or the last of a piece
            let sides = if facing.is_empty() { 3.0 } else { 6.0 };
            for &t in lost {
                let [x, y, z] = self.corners(t);
                let middle = [0, 1, 2].map(|k| (x[k] + y[k] + z[k]) / 3.0);
                more += sides * area(x, y, z) * self.nearest(middle, |t| dead.contains(&t));
            }
            if more > 1e-3 * e.cost {
                return self.heap.push(Entry { cost: e.cost + more, priced: true, ..e });
            }
        }
        self.note_gaps(a, b, &rings, width);
        let (keep, drop) = if self.locked[b as usize] { (b, a) } else { (a, b) };
        let step = self.collapses.len() as u32 + 1;
        self.take(&dead, step);
        self.p[keep as usize] = at;
        let off = |v: u32| dot(sub(self.home[v as usize], at), sub(self.home[v as usize], at));
        if off(drop) < off(keep) {
            self.home[keep as usize] = self.home[drop as usize];
        }
        let q = self.q[drop as usize];
        q_add(&mut self.q[keep as usize], &q);
        self.stamp[keep as usize] += 1;
        self.stamp[drop as usize] = NONE;
        let moved = std::mem::take(&mut self.around[drop as usize]);
        for &t in &moved {
            self.tris[t as usize].iter_mut().filter(|v| **v == drop).for_each(|v| *v = keep);
        }
        self.around[keep as usize].extend(moved);
        for i in 0..self.around[keep as usize].len() {
            let t = self.around[keep as usize][i];
            self.grid.remove(t);
            self.place(t);
        }
        let held = self.locked[keep as usize];
        self.collapses.push(Collapse { keep, drop, at: if held { [f64::NAN; 3] } else { at }, faces_left: self.live });
        // A thin wall now ends in a fold there. Its line is held, or the wall would slide away for free.
        let mut touched: Vec<u32> = Vec::new();
        for &t in &facing {
            let tri = self.tris[t as usize].map(|v| if v == drop { keep } else { v });
            let [x, y, z] = tri.map(|v| self.p[v as usize]);
            let normal = cross(sub(y, x), sub(z, x));
            for k in 0..3 {
                let (x, y) = (tri[k], tri[(k + 1) % 3]);
                if self.around[x as usize].iter().any(|&t| self.tris[t as usize].contains(&y)) {
                    self.hold(x, y, normal, 1.0);
                    touched.extend([x, y]);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        self.push_round(keep);
        for w in touched.into_iter().filter(|&w| w != keep) {
            self.stamp[w as usize] += 1;
            self.push_round(w);
        }
    }

    fn push_round(&mut self, v: u32) {
        let mut near: Vec<u32> = self.around[v as usize].iter().flat_map(|&t| self.tris[t as usize]).filter(|&w| w != v).collect();
        near.sort_unstable();
        near.dedup();
        near.into_iter().for_each(|w| self.push(v, w, 0));
    }

    /// Writes down the rings about to close that go round a gap, and not round a thin bar: there the faces look away from
    /// the ring's middle. The faces that look into it are the gap's walls; what else closes between them is the same gap.
    fn note_gaps(&mut self, a: u32, b: u32, rings: &[u32], width: f64) {
        for &w in rings {
            let ring = [a, b, w];
            let at = [0, 1, 2].map(|k| ring.iter().map(|&v| self.p[v as usize][k]).sum::<f64>() / 3.0);
            let (mut walls, mut inwards) = (Vec::new(), 0.0);
            for &t in ring.iter().flat_map(|&v| &self.around[v as usize]) {
                let [x, y, z] = self.corners(t);
                let n = cross(sub(y, x), sub(z, x));
                let to = sub(at, [0, 1, 2].map(|k| (x[k] + y[k] + z[k]) / 3.0));
                let size = dot(to, to).sqrt();
                let look = dot(n, to) / size.max(1e-300); // the face's area times how straight it looks at the middle
                if self.tris[t as usize].iter().filter(|v| ring.contains(v)).count() > 1 {
                    inwards += look; // only faces along the ring: its points may be on the next tunnel's walls too
                }
                if look > 0.5 * dot(n, n).sqrt() {
                    walls.push(t as usize);
                }
            }
            if inwards <= 0.0 {
                continue;
            }
            let mut also: Vec<u32> = walls.iter().map(|&t| self.gap[t]).filter(|&g| g != NONE).collect();
            also.sort_unstable();
            also.dedup();
            let gap = if also.is_empty() { self.gaps } else { also.remove(0) };
            self.gaps = self.gaps.max(gap + 1);
            walls.iter().for_each(|&t| self.gap[t] = gap);
            self.joins.push(Join { gap, also, at, width, step: self.collapses.len() as u32 + 1 });
        }
    }
}
