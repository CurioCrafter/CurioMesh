// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Lighter copies of a mesh that already looks right: fewer triangles, the same UVs, materials, textures and shading, no
//! new topology and no bake. The add-on's Reduce for Games (`gamelod.py`, `triadq/seen.py`) on the same kernels.
//!
//! One run of the edge-collapse reducer (`qem`: Garland and Heckbert 1997) records every collapse, so each size after the
//! first costs a replay. UV seams, hard edges and material borders are kept as edges (Hoppe 1996, "Progressive Meshes")
//! as far as a size can hold them. Everything a corner carries is then read back from the source on its own side of every
//! seam. How far a size is from the source is measured both ways (Cignoni et al. 1998, "Metro") and told as the distance
//! from which a headset shows it.

use crate::io::{cross, dot, Mesh};
use crate::near::{nearest_faces, FaceTree};
use crate::retopo::go_on;
use crate::{qem, topo, uvqem};
use rayon::prelude::*;
use std::collections::HashMap;

type V3 = [f64; 3];

const WELD: f64 = 1e-6; // of the mesh's size: points nearer than this are one point (glTF splits them at every UV seam)
const SAME_UV: f64 = 1e-5; // two corners hold the same value within this
const SAME_NORMAL: f64 = 2e-2;
const SHARP_SHARE: f64 = 0.5; // more hard edges than this share of all edges: the mesh is faceted, and no edge is special
const NEAR_ENOUGH: f64 = 1.01; // a run that stops within 1 % above the size asked for (or 2 triangles) reached it
const ISLAND_GAP: f64 = 4.0; // islands are moved this many mesh sizes apart for the nearest-face lookup
const NUDGE: f64 = 0.02; // a corner looks for its side of a seam this far towards the middle of its triangle
const SIDE: f64 = 0.2; // of its triangle's spread of values: a corner reading further than this from its point's value is across a seam
const UNSEEN: f64 = 1e-4; // of the mesh's size: while the shape is off by less than this on average, seams are never given up for it
const PROBES: usize = 20_000;
const POINTS: usize = 50_000; // on each surface, for the shape error
const SMEAR: f64 = 8.0; // a triangle whose texel size is this far off its source triangle's (or turned over) is laid out again
const OWN_NORMALS: f64 = 0.5; // of the source's triangles: below this a size is too coarse for the source's shading
const SHARP_ANGLE: f64 = 40.0; // degrees: the hard edges of a size too coarse for the source's shading
const FEWER: usize = 4; // a size that can't hold its seams tries again with this many times fewer, the least important left out
const FEWEST: usize = 256; // under one in this many seam edges none are kept
const OFF_TEXTURE: f64 = 0.004; // of the UV square, 4 pixels of a 1K map: further off than this shows the wrong texture
const WRONG_SHARE: f64 = 0.05; // of the surface showing the wrong texture: over this a size needs a new map
const FINE: f64 = 1.01; // a size found by its error is within 1 % of the smallest that does it
const REACH: f64 = 30.0; // past an island's edge a value is carried on at the edge face's own rate, up to this many face sizes
pub const PIXELS_PER_DEGREE: f64 = 25.0; // Meta's figure for the middle of a Quest 3's lens
pub const HOLD: f64 = 0.25;

/// The error that fills one pixel from `distance` away, in the same unit.
pub fn allowed(distance: f64, ppd: f64) -> f64 {
    (distance / ppd).to_radians()
}

/// How big a lighter copy should be.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    Triangles(usize),
    Share(f64), // of the source's triangles, 0 to 1
    From(f64),  // metres: the smallest that can't be told from the source from this far away
}

impl Size {
    /// "20000" (triangles), "50%" (of the source) or "3m" (seen from 3 metres).
    pub fn parse(word: &str) -> Result<Size, String> {
        let w = word.trim().to_ascii_lowercase();
        let number = |t: &str| t.trim().parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).ok_or(format!("{word}: a size is a number of triangles (20000), a share (50%) or a distance (3m)"));
        Ok(if let Some(t) = w.strip_suffix('%') {
            Size::Share(number(t)? / 100.0)
        } else if let Some(t) = w.strip_suffix('m') {
            Size::From(number(t)?)
        } else {
            Size::Triangles((number(&w)? as usize).max(4))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub close: f64, // the widest gap that may close, in the mesh's unit; 0 none, infinity any where that costs least
    pub hold: f64,  // how much more shape error keeping seams and hard edges may cost, as a share
    pub ppd: f64,   // pixels per degree of the headset
    pub unit: f64,  // metres in one unit of the mesh
}

impl Default for Options {
    fn default() -> Self {
        Options { close: 0.0, hold: HOLD, ppd: PIXELS_PER_DEGREE, unit: 1.0 }
    }
}

/// The area of a face (half its Newell normal).
pub(crate) fn area(mesh: &Mesh, f: usize) -> f64 {
    let face = mesh.face(f);
    let at = |v: i64| [0, 1, 2].map(|k| mesh.points[3 * v as usize + k]);
    let n = face.windows(2).skip(1).fold([0.0; 3], |s, w| {
        let c = cross(sub(at(w[0]), at(face[0])), sub(at(w[1]), at(face[0])));
        [s[0] + c[0], s[1] + c[1], s[2] + c[2]]
    });
    0.5 * dot(n, n).sqrt()
}

/// The triangles of `levels` sizes, each half of the one before, starting at `triangles`. Stops at 4.
pub fn halves(triangles: usize, levels: usize) -> Vec<usize> {
    std::iter::successors(Some(triangles), |t| Some(t / 2)).take_while(|t| *t >= 4).take(levels).collect()
}

/// One lighter copy.
#[derive(Clone, Debug)]
pub struct Light {
    pub mesh: Mesh,
    pub mean: f64,  // how far it is from the source on average, in the mesh's unit
    pub worst: f64, // all but 1 % of the surface is nearer than this
    pub seen_from: f64, // metres: closer than this the change of shape can be seen
    pub gaps: usize,
    pub widest: f64,
    pub seams: (usize, usize), // seam and hard edges the run held on to, of all
    pub wrong: f64, // share of the surface showing another part of the texture
    pub why: String, // why fewer seams were held than there are
}

impl Light {
    pub fn textures_fit(&self) -> bool {
        self.wrong <= WRONG_SHARE
    }

    pub fn text(&self) -> String {
        let mut out = format!("{} triangles, shape off by {:.3}% of its size at most (all but 1% of the surface), seen from nearer than {}", self.mesh.faces(), 100.0 * self.worst / size_of(&self.mesh.points).max(1e-300), metres(self.seen_from));
        if self.gaps > 0 {
            out += &format!(", {} small gap{} closed", self.gaps, if self.gaps == 1 { "" } else { "s" });
        }
        if !self.mesh.uv.is_empty() && !self.textures_fit() {
            out += &format!(". The textures would sit wrong on {:.0}% of the surface at this size: it needs a new map", 100.0 * self.wrong);
        }
        out
    }
}

/// Writes a lighter copy with its own materials and textures, as `target` says. Returns how many pieces were written.
pub fn save(light: &Light, path: &std::path::Path, target: &crate::export::Target, log: &mut dyn FnMut(&str)) -> Result<usize, String> {
    let mut mesh = light.mesh.clone();
    let missing = mesh.drop_missing_images();
    if !missing.is_empty() {
        log(&format!("  Texture files not found, so they are left out: {}", missing.join(", ")));
    }
    let maps: Vec<crate::export::Maps> = if target.format == crate::export::Format::Obj {
        if mesh.surfaces.iter().any(|s| s.images.iter().any(|(t, _)| matches!(t, crate::io::Texture::Bytes(_)))) {
            log("  The textures sit inside the source file, which an OBJ can't point to: save as .glb to keep them");
        }
        (0..mesh.materials.len()).map(|m| crate::export::Maps { color: mesh.textures.get(m).cloned().flatten(), normal: mesh.surfaces.get(m).and_then(|s| s.image("/normalTexture")) }).collect()
    } else {
        vec![] // a .glb takes them with the rest of the material
    };
    crate::export::write_maps(&mesh, path, target, &maps)
}

/// "1.4 mm", "3.2 cm", "2.05 m".
pub fn metres(m: f64) -> String {
    let (v, unit) = if m >= 1.0 { (m, "m") } else if m >= 0.01 { (m * 100.0, "cm") } else { (m * 1000.0, "mm") };
    format!("{v:.*} {unit}", if v >= 100.0 { 0 } else if v >= 10.0 { 1 } else { 2 })
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn at(points: &[f64], v: i64) -> V3 {
    let i = 3 * v as usize;
    [points[i], points[i + 1], points[i + 2]]
}
fn twice_area(t: [V3; 3]) -> f64 {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    dot(n, n).sqrt()
}
fn size_of(points: &[f64]) -> f64 {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for p in points.chunks_exact(3) {
        for k in 0..3 {
            (lo[k], hi[k]) = (lo[k].min(p[k]), hi[k].max(p[k]));
        }
    }
    (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max).max(0.0)
}

/// Weights of the point of triangle `t` nearest to `p`, the side it was pulled back to (None: inside), and the weights
/// of `p`'s own foot on the triangle's plane (not finite on a triangle without area).
fn bary(p: V3, t: [V3; 3]) -> (V3, Option<usize>, V3) {
    let (v0, v1, v2) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(p, t[0]));
    let (d00, d01, d11, d20, d21) = (dot(v0, v0), dot(v0, v1), dot(v1, v1), dot(v2, v0), dot(v2, v1));
    let den = d00 * d11 - d01 * d01;
    let (v, w) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
    let free = [1.0 - v - w, v, w];
    if free.iter().all(|x| x.is_finite() && *x >= 0.0) {
        return (free, None, free);
    }
    let mut best = ([1.0, 0.0, 0.0], 0, f64::INFINITY);
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let side = sub(t[j], t[i]);
        let s = (dot(sub(p, t[i]), side) / dot(side, side).max(1e-300)).clamp(0.0, 1.0);
        let d = sub(add(t[i], side.map(|x| x * s)), p);
        if dot(d, d) < best.2 {
            let mut weights = [0.0; 3];
            (weights[i], weights[j]) = (1.0 - s, s);
            best = (weights, i, dot(d, d));
        }
    }
    (best.0, Some(best.1), free)
}

/// `count` points spread evenly over the surface (one in each equal share of the area; Roberts' R2 sequence inside the
/// triangles): (triangle, corner weights, point).
fn spread(points: &[f64], tris: &[i64], count: usize) -> Vec<(usize, V3, V3)> {
    let mut sum = 0.0;
    let ends: Vec<f64> = tris.chunks_exact(3).map(|t| { sum += twice_area([0, 1, 2].map(|k| at(points, t[k]))); sum }).collect();
    (0..count).map(|i| {
        let f = ends.partition_point(|&s| s < (i as f64 + 0.5) / count as f64 * sum).min(ends.len() - 1);
        let x = (0.5 + (i + 1) as f64 * 0.754_877_666_246_692_7).fract().sqrt();
        let y = (0.5 + (i + 1) as f64 * 0.569_840_290_998_053_2).fract();
        let w = [1.0 - x, x * (1.0 - y), x * y];
        let p = [0, 1, 2].map(|k| at(points, tris[3 * f + k]));
        (f, w, [0, 1, 2].map(|c| w[0] * p[0][c] + w[1] * p[1][c] + w[2] * p[2][c]))
    }).collect()
}

fn tree(points: &[f64], tris: &[i64]) -> FaceTree {
    let starts: Vec<i64> = (0..=tris.len() as i64 / 3).map(|t| 3 * t).collect();
    FaceTree::new(points, &starts, tris)
}

/// Source values per corner (`D` numbers each), cut along the edges where the two sides differ.
struct Lookup<const D: usize> {
    rows: Vec<[f64; D]>,
    island: Vec<u32>,
    side: u32,
    gap: f64,
    tree: FaceTree,
    edge: Vec<bool>, // per side (corner k to k + 1): the edge of its island
    cut: bool,       // is any inner edge a seam
}

/// A welded source: points, triangles, and every edge two triangles share as (side, side).
struct Source {
    points: Vec<f64>,
    tris: Vec<i64>,
    material: Vec<i64>,
    pairs: Vec<[u32; 2]>,
}

fn next(h: usize) -> usize {
    if h % 3 == 2 { h - 2 } else { h + 1 }
}

impl Source {
    fn corners(&self, f: usize) -> [V3; 3] {
        [0, 1, 2].map(|k| at(&self.points, self.tris[3 * f + k]))
    }

    /// Per shared edge: do both ends hold the same value on both sides?
    fn same<const D: usize>(&self, rows: &[[f64; D]], tolerance: f64) -> Vec<bool> {
        let near = |a: usize, b: usize| (0..D).all(|k| (rows[a][k] - rows[b][k]).abs() <= tolerance);
        self.pairs.par_iter().map(|&[g, h]| {
            let (g, h) = (g as usize, h as usize);
            let (g2, h2) = (next(g), next(h));
            if self.tris[g] == self.tris[h] { near(g, h) && near(g2, h2) } else { near(g, h2) && near(g2, h) }
        }).collect()
    }

    /// The group of faces each face is in, joined across the edges `through` says, numbered from 0.
    fn groups(&self, through: &[bool]) -> (Vec<u32>, u32) {
        let mut dsu = topo::Dsu::new(self.tris.len() / 3);
        for (p, _) in self.pairs.iter().zip(through).filter(|(_, &t)| t) {
            dsu.union(p[0] / 3, p[1] / 3);
        }
        let mut number: HashMap<u32, u32> = HashMap::new();
        let out = (0..self.tris.len() as u32 / 3).map(|f| { let n = number.len() as u32; *number.entry(dsu.find(f)).or_insert(n) }).collect();
        (out, number.len() as u32)
    }
}

impl<const D: usize> Lookup<D> {
    fn new(src: &Source, rows: Vec<[f64; D]>, same: &[bool]) -> Lookup<D> {
        let (island, count) = src.groups(same);
        let mut out = Lookup { rows, island, side: (count.max(1) as f64).cbrt().ceil() as u32, gap: ISLAND_GAP * size_of(&src.points).max(1e-300), tree: FaceTree::new(&[], &[0], &[]), edge: vec![true; src.tris.len()], cut: same.iter().any(|s| !s) };
        // Islands are moved apart, so one tree answers "the nearest face of my own island" for all of them at once.
        let apart: Vec<f64> = (0..src.tris.len()).into_par_iter().flat_map_iter(|h| add(at(&src.points, src.tris[h]), out.place(out.island[h / 3]))).collect();
        out.tree = tree(&apart, &(0..src.tris.len() as i64).collect::<Vec<_>>());
        for (p, _) in src.pairs.iter().zip(same).filter(|(_, &s)| s) {
            (out.edge[p[0] as usize], out.edge[p[1] as usize]) = (false, false);
        }
        out
    }

    fn place(&self, island: u32) -> V3 {
        [island % self.side, island / self.side % self.side, island / (self.side * self.side)].map(|k| k as f64 * self.gap)
    }

    fn mix(&self, f: usize, w: V3) -> [f64; D] {
        let r = [0, 1, 2].map(|k| self.rows[3 * f + k]);
        if r[0] == r[1] && r[1] == r[2] {
            return r[0];
        }
        std::array::from_fn(|d| w[0] * r[0][d] + w[1] * r[1][d] + w[2] * r[2][d])
    }

    /// The value at `p` on the face of `island` nearest to `near`.
    fn read(&self, src: &Source, near: V3, island: u32, p: V3) -> [f64; D] {
        let Some((_, f, _)) = self.tree.nearest(add(near, self.place(island))) else { return [0.0; D] };
        let (weights, side, free) = bary(p, src.corners(f as usize));
        // A point past the edge of its island (its triangle hangs over a seam that moved) carries the value on at the
        // edge face's own rate instead of stopping at the edge, so the triangle keeps its texel size.
        let past = side.is_some_and(|k| self.edge[3 * f as usize + k]) && free.iter().all(|x| x.is_finite() && x.abs() <= REACH);
        self.mix(f as usize, if past { free } else { weights })
    }

    /// Each output corner's value, from the island of the source triangle it started as. Corners that meet at a point
    /// inside an island share one value to the last digit, so nothing splits there; where an island meets itself along a
    /// seam a corner reads its own side.
    fn all(&self, src: &Source, points: &[f64], tris: &[i64], owner: &[i64]) -> Vec<[f64; D]> {
        let of = |h: usize| self.island[owner[h / 3] as usize];
        let mut keys: Vec<(i64, u32)> = (0..tris.len()).map(|h| (tris[h], of(h))).collect();
        keys.par_sort_unstable();
        keys.dedup();
        let shared: Vec<[f64; D]> = keys.par_iter().map(|&(v, i)| { let p = at(points, v); self.read(src, p, i, p) }).collect();
        (0..tris.len() / 3).into_par_iter().flat_map_iter(|t| {
            let p = [0, 1, 2].map(|k| at(points, tris[3 * t + k]));
            let mut out = [0, 1, 2].map(|k| shared[keys.binary_search(&(tris[3 * t + k], of(3 * t))).unwrap()]);
            if self.cut {
                let middle = [0, 1, 2].map(|c| (p[0][c] + p[1][c] + p[2][c]) / 3.0);
                let own = p.map(|q| self.read(src, add(q, sub(middle, q).map(|x| x * NUDGE)), of(3 * t), q));
                let gap = |a: &[f64; D], b: &[f64; D]| (0..D).map(|d| (a[d] - b[d]).powi(2)).sum::<f64>().sqrt();
                let wide = gap(&own[0], &own[1]).max(gap(&own[1], &own[2])).max(gap(&own[2], &own[0]));
                for k in 0..3 {
                    if gap(&own[k], &out[k]) > SIDE * wide {
                        out[k] = own[k];
                    }
                }
            }
            out
        }).collect()
    }
}

/// Triangles that hang over a seam that moved can come out with their UVs squeezed, stretched or turned over. Those are
/// laid out again whole on the UV plane of the source triangle they started as.
fn unsmear(src: &Source, rows: &[[f64; 2]], points: &[f64], tris: &[i64], owner: &[i64], uv: &mut [[f64; 2]]) {
    let turn = |u: &[[f64; 2]]| (u[1][0] - u[0][0]) * (u[2][1] - u[0][1]) - (u[1][1] - u[0][1]) * (u[2][0] - u[0][0]);
    uv.par_chunks_exact_mut(3).enumerate().for_each(|(t, uv)| {
        let o = owner[t] as usize;
        let (p, s, own) = ([0, 1, 2].map(|k| at(points, tris[3 * t + k])), src.corners(o), &rows[3 * o..3 * o + 3]);
        let was = turn(own) / twice_area(s);
        let ratio = turn(uv) / twice_area(p) / was;
        if was.abs() > 1e-12 && !(ratio > 1.0 / SMEAR && ratio < SMEAR) {
            for k in 0..3 {
                let free = bary(p[k], s).2;
                if free.iter().all(|x| x.is_finite() && x.abs() < 1e4) {
                    uv[k] = [0, 1].map(|d| (0..3).map(|c| free[c] * own[c][d]).sum());
                }
            }
        }
    });
}

/// Smooth shading with a hard edge wherever two faces meet at more than `degrees` (0 to 180): one normal per corner.
pub fn angle_normals(points: &[f64], tris: &[i64], degrees: f64) -> Vec<V3> {
    let limit = degrees.to_radians().cos();
    let normal: Vec<V3> = tris.chunks_exact(3).map(|t| { let [a, b, c] = [0, 1, 2].map(|k| at(points, t[k])); cross(sub(b, a), sub(c, a)) }).collect();
    let unit = |n: V3| { let l = dot(n, n).sqrt(); if l > 0.0 { n.map(|x| x / l) } else { [0.0, 0.0, 1.0] } };
    let mut fan = topo::Dsu::new(tris.len()); // corners that share a normal
    for [g, h] in shared_edges(tris) {
        let (g, h) = (g as usize, h as usize);
        if dot(unit(normal[g / 3]), unit(normal[h / 3])) >= limit {
            let (x, y) = if tris[g] == tris[h] { (h, next(h)) } else { (next(h), h) };
            fan.union(g as u32, x as u32);
            fan.union(next(g) as u32, y as u32);
        }
    }
    let mut sum = vec![[0.0; 3]; tris.len()];
    for h in 0..tris.len() {
        let root = fan.find(h as u32) as usize;
        sum[root] = add(sum[root], normal[h / 3]);
    }
    (0..tris.len()).map(|h| unit(sum[fan.find(h as u32) as usize])).collect()
}

/// Every edge exactly two triangles share, as the two sides (a side starts at its corner).
fn shared_edges(tris: &[i64]) -> Vec<[u32; 2]> {
    let starts: Vec<i64> = (0..=tris.len() as i64 / 3).map(|t| 3 * t).collect();
    let edges = topo::edges(&topo::halves(&topo::Faces { indptr: &starts, flat: tris }));
    (0..edges.len()).filter_map(|e| <[u32; 2]>::try_from(edges.uses(e)).ok()).collect()
}

/// A mesh ready to be made lighter to any number of sizes.
pub struct Lighter {
    src: Source,
    materials: Mesh, // names, textures and surfaces only
    uv: Option<Lookup<2>>,
    normal: Option<Lookup<3>>,
    smooth: bool, // the source has no hard edge at all
    kept: Vec<u32>, // the seam and hard edges, two points each, the most important first
    judge: (FaceTree, Vec<f64>),
    probes: Vec<f64>,
    options: Options,
    runs: HashMap<usize, Reduced>,
    pub notes: Vec<String>,
}

enum Reduced {
    Seams(qem::Run),
    Plain(qem::gaps::Reduction),
}

impl Reduced {
    fn smallest(&self) -> usize {
        match self {
            Reduced::Seams(r) => r.smallest() as usize,
            Reduced::Plain(r) => r.smallest() as usize,
        }
    }
}

struct Level {
    points: Vec<f64>,
    tris: Vec<i64>,
    owner: Vec<i64>,
    gaps: Vec<f64>,
    seams: usize,
    why: String,
}

impl Lighter {
    pub fn new(mesh: &Mesh, options: Options) -> Result<Lighter, String> {
        let mut tris = crate::export::triangulate(mesh);
        let mut notes = mesh.notes.clone();
        // Points in the same cell of a fine grid become one; triangles that are nothing after that go.
        let mut low = [f64::INFINITY; 3];
        tris.points.chunks_exact(3).for_each(|p| (0..3).for_each(|k| low[k] = low[k].min(p[k])));
        let cell = (size_of(&tris.points) * WELD).max(1e-300);
        let mut index: HashMap<[i64; 3], i64, topo::FxBuild> = HashMap::default();
        let mut points = Vec::new();
        let number: Vec<i64> = tris.points.chunks_exact(3).map(|p| {
            *index.entry([0, 1, 2].map(|k| ((p[k] - low[k]) / cell).round() as i64)).or_insert_with(|| {
                points.extend_from_slice(p);
                points.len() as i64 / 3 - 1
            })
        }).collect();
        let whole: Vec<usize> = (0..tris.faces()).filter(|&f| { let [a, b, c] = [0, 1, 2].map(|k| number[tris.flat[3 * f + k] as usize]); a != b && b != c && a != c }).collect();
        if whole.is_empty() {
            return Err("every face of this model is flat to a line or a point, so there is nothing to make lighter".into());
        }
        let flat: Vec<i64> = whole.iter().flat_map(|&f| [0, 1, 2].map(|k| number[tris.flat[3 * f + k] as usize])).collect();
        fn pick<const D: usize>(rows: &[[f64; D]], whole: &[usize]) -> Vec<[f64; D]> {
            whole.iter().flat_map(|&f| [rows[3 * f], rows[3 * f + 1], rows[3 * f + 2]]).collect()
        }
        let pairs = shared_edges(&flat);
        let src = Source { material: whole.iter().map(|&f| tris.material[f]).collect(), points, tris: flat, pairs };
        go_on()?;
        let mut hard = vec![false; src.pairs.len()];
        let uv = (tris.uv.len() == tris.flat.len()).then(|| {
            let rows = pick(&tris.uv, &whole);
            let same = src.same(&rows, SAME_UV);
            hard.iter_mut().zip(&same).for_each(|(h, s)| *h |= !s);
            Lookup::new(&src, rows, &same)
        });
        let mut smooth = false;
        let normal = (tris.normals.len() == tris.flat.len()).then(|| {
            let rows = pick(&tris.normals, &whole);
            let same = src.same(&rows, SAME_NORMAL);
            let cut = same.iter().filter(|s| !**s).count();
            smooth = cut == 0;
            if cut as f64 > SHARP_SHARE * same.len().max(1) as f64 {
                notes.push("Hard edges are not kept as edges: over half the edges are hard, so the model is faceted.".into());
            } else {
                hard.iter_mut().zip(&same).for_each(|(h, s)| *h |= !s);
            }
            Lookup::new(&src, rows, &same)
        });
        for (h, p) in hard.iter_mut().zip(&src.pairs) {
            *h |= src.material[p[0] as usize / 3] != src.material[p[1] as usize / 3];
        }
        let kept = kept_edges(&src, &hard);
        go_on()?;
        let judge = (tree(&src.points, &src.tris), spread(&src.points, &src.tris, POINTS).into_iter().flat_map(|s| s.2).collect());
        let step = (src.points.len() / 3 / PROBES).max(1);
        let probes = src.points.chunks_exact(3).step_by(step).flatten().copied().collect();
        (tris.points, tris.flat, tris.uv, tris.normals, tris.indptr, tris.material) = Default::default();
        Ok(Lighter { src, materials: tris, uv, normal, smooth, kept, judge, probes, options, runs: HashMap::new(), notes })
    }

    /// Triangles of the source.
    pub fn triangles(&self) -> usize {
        self.src.tris.len() / 3
    }

    /// The run that keeps the `seams` most important edges.
    // ponytail: one run over the whole mesh, on one core; the add-on first cuts a big mesh in pieces and reduces those
    // side by side (gamelod.prepass). Port that if multi-million-triangle scans turn out to be common here.
    fn run(&mut self, seams: usize) -> Result<&Reduced, String> {
        if !self.runs.contains_key(&seams) {
            go_on()?;
            let tris: Vec<u32> = self.src.tris.iter().map(|&v| v as u32).collect();
            let made = if seams > 0 {
                Reduced::Seams(qem::run_seams(&self.src.points, &tris, &[], &self.kept[..2 * seams], None, uvqem::SEAM_PX, 4))
            } else {
                Reduced::Plain(qem::gaps::run(&self.src.points, &tris, &[], 4, self.options.close))
            };
            go_on()?; // cut short, it would hold too few sizes
            self.runs.insert(seams, made);
        }
        Ok(&self.runs[&seams])
    }

    fn at(&mut self, seams: usize, size: usize) -> Result<Level, String> {
        let size = size.min(u32::MAX as usize) as u32;
        Ok(match self.run(seams)? {
            Reduced::Seams(r) => {
                let (points, tris, owner) = r.level(size);
                Level { points, tris, owner, gaps: vec![], seams, why: String::new() }
            }
            Reduced::Plain(r) => {
                let l = r.level(size);
                Level { points: l.points, tris: l.tris, owner: l.owner, gaps: l.gaps.into_iter().map(|g| g.1).collect(), seams, why: String::new() }
            }
        })
    }

    /// How far the source's points are from these triangles, on average.
    fn shape_error(&self, l: &Level) -> f64 {
        let rows = nearest_faces(&tree(&l.points, &l.tris), &self.probes, &Default::default()).1;
        rows.iter().map(|r| r.2).sum::<f64>() / rows.len().max(1) as f64
    }

    /// (mean, all but 1 % is nearer), each the larger of the two ways.
    fn errors(&self, points: &[f64], tris: &[i64]) -> (f64, f64) {
        let of = |tree: &FaceTree, probes: &[f64]| {
            let mut d: Vec<f64> = nearest_faces(tree, probes, &Default::default()).1.into_iter().map(|r| r.2).collect();
            let mean = d.iter().sum::<f64>() / d.len() as f64;
            let k = d.len() * 99 / 100;
            (mean, *d.select_nth_unstable_by(k, f64::total_cmp).1)
        };
        let there = of(&tree(points, tris), &self.judge.1);
        let back = of(&self.judge.0, &spread(points, tris, POINTS).into_iter().flat_map(|s| s.2).collect::<Vec<_>>());
        (there.0.max(back.0), there.1.max(back.1))
    }

    /// This size with the most seams it can hold at a fair price.
    fn make(&mut self, size: usize) -> Result<Level, String> {
        let every = self.kept.len() / 2;
        let fewer = |seams: usize, times: usize| if seams / times * FEWEST >= every { seams / times } else { 0 };
        let (mut seams, mut why) = (every, String::new());
        let mut without: Option<(Level, f64)> = None;
        let mut level = loop {
            if seams == 0 {
                break match without {
                    Some(w) => w.0,
                    None => self.at(0, size)?,
                };
            }
            let floor = self.run(seams)?.smallest();
            if floor as f64 > (size as f64 * NEAR_ENOUGH).max(size as f64 + 2.0) {
                why = "the seams and hard edges alone need more triangles than this size has".into();
                let times = ((floor as f64 / size as f64).ln() / (FEWER as f64).ln()) as u32;
                seams = fewer(seams, FEWER.pow(times.max(1)));
                continue;
            }
            let level = self.at(seams, size)?;
            if size < self.triangles() {
                if without.is_none() {
                    let bare = self.at(0, size)?;
                    let fair = self.shape_error(&bare).max(1e-300);
                    without = Some((bare, fair));
                }
                let error = self.shape_error(&level);
                let cost = error / without.as_ref().unwrap().1 - 1.0;
                if cost > self.options.hold && error > UNSEEN * size_of(&self.src.points) {
                    why = format!("keeping all of them cost {:.0}% more shape error", 100.0 * cost);
                    seams = fewer(seams, FEWER);
                    continue;
                }
            }
            break level;
        };
        level.why = why;
        Ok(level)
    }

    /// The smallest size whose worst 1 % is at most `error` off, by halving the range (in ratio).
    fn find(&mut self, error: f64) -> Result<Level, String> {
        let (mut low, mut high) = (self.run(0)?.smallest().max(4), self.triangles());
        let mut best = None;
        let first = self.make(low)?;
        if self.errors(&first.points, &first.tris).1 <= error {
            return Ok(first);
        }
        while high as f64 > low as f64 * FINE && low + 1 < high {
            go_on()?;
            let size = (((low as f64) * (high as f64)).sqrt() as usize).clamp(low + 1, high - 1);
            let level = self.make(size)?;
            if self.errors(&level.points, &level.tris).1 <= error {
                (high, best) = (size, Some(level));
            } else {
                low = size;
            }
        }
        match best {
            Some(level) => Ok(level),
            None => self.make(self.triangles()),
        }
    }

    pub fn size(&mut self, size: Size) -> Result<Light, String> {
        let all = self.triangles();
        let level = match size {
            Size::Triangles(n) => self.make(n.clamp(4, all.max(4)))?,
            Size::Share(s) => self.make(((s * all as f64).round() as usize).clamp(4, all.max(4)))?,
            Size::From(d) => self.find(allowed(d, self.options.ppd) / self.options.unit)?,
        };
        go_on()?;
        let Level { points, tris, owner, gaps, seams, why } = level;
        if tris.is_empty() {
            return Err("nothing was left of the model at this size".into());
        }
        let (src, n) = (&self.src, tris.len() / 3);
        let mut mesh = Mesh { indptr: (0..=n as i64).map(|t| 3 * t).collect(), material: owner.iter().map(|&t| src.material[t as usize]).collect(), ..self.materials.clone() };
        let mut wrong = 0.0;
        if let Some(look) = &self.uv {
            mesh.uv = look.all(src, &points, &tris, &owner);
            unsmear(src, &look.rows, &points, &tris, &owner, &mut mesh.uv);
            // The share of the surface that shows another part of the texture than the source does there.
            let off = spread(&points, &tris, PROBES).into_par_iter().filter(|(t, w, p)| {
                let Some((_, f, _)) = look.tree.nearest(add(*p, look.place(look.island[owner[*t] as usize]))) else { return false };
                let there = look.mix(f as usize, bary(*p, src.corners(f as usize)).0);
                let u = &mesh.uv[3 * t..3 * t + 3];
                let here = [0, 1].map(|d| w[0] * u[0][d] + w[1] * u[1][d] + w[2] * u[2][d]);
                (here[0] - there[0]).hypot(here[1] - there[1]) > OFF_TEXTURE
            }).count();
            wrong = off as f64 / PROBES as f64;
        }
        if let Some(look) = &self.normal {
            mesh.normals = if n as f64 >= OWN_NORMALS * all as f64 {
                look.all(src, &points, &tris, &owner).into_iter().map(|n| { let l = dot(n, n).sqrt(); if l > 0.0 { n.map(|x| x / l) } else { [0.0, 0.0, 1.0] } }).collect()
            } else {
                angle_normals(&points, &tris, if self.smooth { 180.0 } else { SHARP_ANGLE })
            };
        }
        let (mean, worst) = self.errors(&points, &tris);
        (mesh.points, mesh.flat) = (points, tris);
        Ok(Light {
            mesh: crate::io::compact(&mesh),
            mean,
            worst,
            seen_from: worst * self.options.unit / allowed(1.0, self.options.ppd),
            gaps: gaps.len(),
            widest: gaps.into_iter().fold(0.0, f64::max),
            seams: (seams, self.kept.len() / 2),
            wrong,
            why,
        })
    }
}

/// The `hard` edges as point pairs, those that matter most first: between large pieces of surface, then the longer seams.
fn kept_edges(src: &Source, hard: &[bool]) -> Vec<u32> {
    let (region, count) = src.groups(&hard.iter().map(|h| !h).collect::<Vec<_>>());
    let mut area = vec![0.0; count as usize];
    for f in 0..src.tris.len() / 3 {
        area[region[f] as usize] += twice_area(src.corners(f));
    }
    // (which two pieces, the edge's ends)
    let edges: Vec<((u32, u32), [i64; 2])> = src.pairs.iter().zip(hard).filter(|(_, &h)| h).map(|(p, _)| {
        let (a, b) = (region[p[0] as usize / 3], region[p[1] as usize / 3]);
        ((a.min(b), a.max(b)), [src.tris[p[0] as usize], src.tris[next(p[0] as usize)]])
    }).collect();
    let mut length: HashMap<(u32, u32), f64> = HashMap::new();
    for (seam, [a, b]) in &edges {
        let d = sub(at(&src.points, *a), at(&src.points, *b));
        *length.entry(*seam).or_default() += dot(d, d).sqrt();
    }
    let least = |s: &(u32, u32)| area[s.0 as usize].min(area[s.1 as usize]);
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by(|&x, &y| {
        let (s, t) = (&edges[x].0, &edges[y].0);
        least(t).total_cmp(&least(s)).then(length[t].total_cmp(&length[s])).then(s.cmp(t)).then(x.cmp(&y))
    });
    order.into_iter().flat_map(|e| edges[e].1.map(|v| v as u32)).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A bumpy open tube with its UVs cut along one line, two materials, and smooth normals: `n` x `n` quads.
    pub(crate) fn tube(n: usize) -> Mesh {
        let mut m = Mesh { indptr: vec![0], materials: vec!["a".into(), "b".into()], textures: vec![None, None], ..Default::default() };
        let turn = |i: usize| i as f64 / n as f64 * std::f64::consts::TAU;
        for j in 0..=n {
            for i in 0..n {
                let r = 1.0 + 0.05 * (3.0 * turn(i)).sin() * (6.0 * j as f64 / n as f64).cos();
                m.points.extend([r * turn(i).cos(), 4.0 * j as f64 / n as f64, r * turn(i).sin()]);
            }
        }
        for j in 0..n {
            for i in 0..n {
                let at = |i: usize, j: usize| (j * n + i % n) as i64;
                m.flat.extend([at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)]);
                m.uv.extend([(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)].map(|(i, j)| [i as f64 / n as f64, j as f64 / n as f64]));
                m.indptr.push(m.flat.len() as i64);
                m.material.push((j >= n / 2) as i64);
            }
        }
        let smooth = crate::export::vertex_normals(&m);
        m.normals = m.flat.iter().map(|&v| smooth[v as usize]).collect();
        m
    }

    #[test]
    fn sizes_keep_uvs_materials_and_shape() {
        let source = tube(48);
        let mut lighter = Lighter::new(&source, Options::default()).unwrap();
        assert_eq!(lighter.triangles(), 2 * 48 * 48);
        let mut last = 0.0;
        for wanted in [3000, 1000, 300] {
            let l = lighter.size(Size::Triangles(wanted)).unwrap();
            assert!(l.mesh.faces() <= wanted && l.mesh.faces() + 40 > wanted, "{} for {wanted}", l.mesh.faces());
            assert!(l.worst >= last && l.worst < 0.1, "{wanted}: {}", l.worst);
            last = l.worst;
            assert!(l.textures_fit(), "{wanted}: {} wrong", l.wrong);
            assert_eq!((l.mesh.uv.len(), l.mesh.normals.len()), (l.mesh.flat.len(), l.mesh.flat.len()));
            assert!(crate::issues::check(&l.mesh).non_manifold_edges == 0);
            // each corner's UV is where the tube says it is: v is the height, and the material changes half way up
            for t in 0..l.mesh.faces() {
                let height = |k: usize| l.mesh.points[3 * l.mesh.flat[3 * t + k] as usize + 1] / 4.0;
                for k in 0..3 {
                    assert!((l.mesh.uv[3 * t + k][1] - height(k)).abs() < 0.02);
                    assert!(if l.mesh.material[t] == 1 { height(k) > 0.49 } else { height(k) < 0.51 });
                }
                let u = [0, 1, 2].map(|k| l.mesh.uv[3 * t + k][0]);
                assert!(u.iter().fold(0.0f64, |m, x| m.max(*x)) - u.iter().fold(1.0f64, |m, x| m.min(*x)) < 0.6, "a triangle runs across the seam: {u:?}");
            }
        }
    }

    #[test]
    fn a_saved_copy_keeps_the_whole_material() {
        use crate::io::{Surface, Texture};
        let png = |n: u8| Texture::Bytes(std::sync::Arc::new(vec![0x89, b'P', b'N', b'G', n]));
        let sampler = serde_json::json!({"wrapS": 33071, "wrapT": 33071});
        let look = serde_json::json!({
            "name": "a", "alphaMode": "MASK", "alphaCutoff": 0.25, "doubleSided": true, "emissiveFactor": [1.0, 0.5, 0.0],
            "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 1.0, 1.0], "roughnessFactor": 0.5, "baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}},
            "normalTexture": {"index": 2, "scale": 0.5}, "occlusionTexture": {"index": 1},
            "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 0.75, "clearcoatTexture": {"index": 2}}},
        });
        let mut source = tube(24);
        source.surfaces = vec![Surface { json: look, images: vec![(png(1), sampler.clone()), (png(2), sampler.clone()), (png(3), sampler.clone())] }, Surface { json: serde_json::json!({"name": "b", "pbrMetallicRoughness": {"metallicFactor": 1.0}}), images: vec![] }];
        let light = Lighter::new(&source, Options::default()).unwrap().size(Size::Triangles(400)).unwrap();
        let path = std::env::temp_dir().join("curiomesh_test_lighter.glb");
        let glb = crate::export::Target { format: crate::export::Format::Glb, ..Default::default() };
        save(&light, &path, &glb, &mut |_| {}).unwrap();
        let back = crate::io::read(&path).unwrap();
        assert_eq!((back.faces(), back.uv.len(), back.normals.len()), (light.mesh.faces(), back.flat.len(), back.flat.len()));
        let obj = std::env::temp_dir().join("curiomesh_test_lighter.obj");
        save(&light, &obj, &Default::default(), &mut |_| {}).unwrap();
        let read = crate::io::read(&obj).unwrap();
        assert!(read.normals.iter().zip(&light.mesh.normals).all(|(a, b)| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-3)) && read.normals.len() == light.mesh.normals.len());
        assert_eq!(read.surfaces[0].json["pbrMetallicRoughness"]["baseColorFactor"][1], 0.25);
        let bytes = |s: &Surface, at: &str| match s.image(at) { Some(Texture::Bytes(b)) => b[4], other => panic!("{at}: {other:?}") };
        let (a, b) = (&back.surfaces[0], &back.surfaces[1]);
        assert_eq!(["/pbrMetallicRoughness/baseColorTexture", "/pbrMetallicRoughness/metallicRoughnessTexture", "/normalTexture", "/occlusionTexture", "/extensions/KHR_materials_clearcoat/clearcoatTexture"].map(|t| bytes(a, t)), [1, 2, 3, 2, 3]);
        assert_eq!((&a.json["alphaMode"], &a.json["doubleSided"], &a.json["normalTexture"]["scale"]), (&"MASK".into(), &true.into(), &0.5.into()));
        assert_eq!((&a.images[0].1, &a.json["pbrMetallicRoughness"]["baseColorFactor"][1]), (&sampler, &0.25.into()));
        assert_eq!(b.json["pbrMetallicRoughness"]["metallicFactor"], 1.0);
        // without its images the material keeps its own colour and loses what only made sense with them
        let plain = a.plain().json;
        assert!(plain.get("normalTexture").is_none() && plain["emissiveFactor"][1] == 0.5 && plain["pbrMetallicRoughness"]["baseColorFactor"][0] == 0.5);
    }

    #[test]
    fn a_distance_gives_a_size_that_holds_from_there() {
        let mut lighter = Lighter::new(&tube(48), Options::default()).unwrap();
        let (near, far) = (lighter.size(Size::From(5.0)).unwrap(), lighter.size(Size::From(40.0)).unwrap());
        assert!(near.seen_from <= 5.0 && far.seen_from <= 40.0, "{} {}", near.seen_from, far.seen_from);
        assert!(far.mesh.faces() < near.mesh.faces() && near.mesh.faces() < lighter.triangles());
        // in centimetres the same model is a hundredth of the size, so it takes fewer triangles from there
        let small = Lighter::new(&tube(48), Options { unit: 0.01, ..Default::default() }).unwrap().size(Size::From(5.0)).unwrap();
        assert!(small.mesh.faces() < near.mesh.faces());
        assert_eq!((Size::parse("50%"), Size::parse("3m"), Size::parse("2000")), (Ok(Size::Share(0.5)), Ok(Size::From(3.0)), Ok(Size::Triangles(2000))));
        assert!(Size::parse("-3").is_err() && Size::parse("x").is_err() && Size::parse("nan").is_err());
    }

    #[test]
    fn hard_edges_stay_hard_when_coarse() {
        // a box of many small faces: its shading is flat on each side however few triangles are left
        let mut m = Mesh { indptr: vec![0], ..Default::default() };
        let n = 12;
        for side in 0..6 {
            let start = m.points.len() as i64 / 3;
            for j in 0..=n {
                for i in 0..=n {
                    let (a, b) = (i as f64 / n as f64 * 2.0 - 1.0, j as f64 / n as f64 * 2.0 - 1.0);
                    let s = if side % 2 == 0 { 1.0 } else { -1.0 };
                    let mut p = [0.0; 3];
                    (p[side / 2], p[(side / 2 + 1) % 3], p[(side / 2 + 2) % 3]) = (s, a * s, b);
                    m.points.extend(p);
                }
            }
            for j in 0..n {
                for i in 0..n {
                    let v = start + (j * (n + 1) + i) as i64;
                    m.flat.extend([v, v + 1, v + n as i64 + 2, v + n as i64 + 1]);
                    m.indptr.push(m.flat.len() as i64);
                    m.material.push(-1);
                    m.normals.extend([[0, 1, 2].map(|k| if k == side / 2 { if side % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 }); 4]);
                }
            }
        }
        let l = Lighter::new(&m, Options::default()).unwrap().size(Size::Triangles(12)).unwrap();
        assert_eq!(l.mesh.faces(), 12);
        assert!(l.worst < 1e-6);
        assert!(l.mesh.normals.iter().all(|n| n.iter().any(|x| x.abs() > 0.999)));
    }
}
