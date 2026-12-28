// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! New UVs: a fresh unwrap of a quad result, the add-on's `triadq/uvnew.py` pipeline over the same kernels
//! (`native/src/uv*.rs`). Stages: 1. what the camera sees (`uvsight`); 2. patches and the merge tree (`uvchart`);
//! 3. charts at Stretch allowed, flattened (quad ARAP, straight rows), charts that lie over themselves sent back to
//! a lower Stretch allowed, small stretched charts laid out again, small charts hinged onto a neighbour; 4. per chart
//! the rows axis or the smallest box (rotating calipers, Toussaint 1983) and the Hidden-parts scale; 5. the page:
//! boxes at the largest scale that fits (MaxRects, Jylanki 2010) in whole texels with a mip-clean gap, then the
//! outline packing when it fits more; 6. corner UVs on the 0-1 square.
//!
//! The add-on runs these in 4 ms slices to keep Blender responsive; here each stage simply runs to its end.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::io::Mesh;
use crate::topo::Faces;
use crate::uvchart::{self, Tree};
use crate::uvflat::{self, Chart, FlatOpts, Rows, Start};
use crate::{uvpack, uvsight};

pub const TEXTURE_PX: usize = 1024;
pub const CLEAN_DOWN_TO_PX: usize = 256; // the gap keeps neighbours apart down to this mip size
const LEVEL_STEP: f64 = 0.5; // a chart that lies over itself is redone at this share of the Stretch allowed it had
const OVERLAP_EPS: f64 = 1e-4; // triangles overlapping by less than this share of a chart's triangle size only touch
const REDO_FACES: usize = 64; // charts this small are laid out again on their own when their layout stretches too much
const REDO_MEDIAN: f64 = 1.25; // ... or when more than half their area stretches more than this (L2 stretch)
const ATTACH_FACES: usize = 16; // charts this small are hinged onto a neighbour when that overlaps nothing
const ATTACH_TOL: f64 = 0.05; // border layouts that agree within this share of an edge are glued along the whole border
const BOX_LIKE: f64 = 0.98; // a chart covering this share of its box is reserved as a box
const MIN_FILL: f64 = 0.4; // share of the page the charts must cover before the full gap is kept; below it the gap is halved
const NEST_START: f64 = 0.8; // first guess of the outline packing: the blocks the charts own cover this share of the page
const NEST_MAX_TRIES: usize = 40; // a safety stop for the scale search (it ends at NEST_TOL long before)
const NEST_GROW: f64 = 1.05;
const NEST_TOL: f64 = 0.005;

/// The add-on's New UVs settings, in the units its card shows.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub stretch_allowed: f64, // percent
    pub out_of_sight: bool,   // put the cuts where the camera sees least
    pub hidden_pct: f64,      // pixels per metre of hidden parts, percent of seen ones
    pub views: usize,
    pub all_sides: bool,      // off: the underside counts less
    pub texture_px: usize,
    pub clean_px: usize,
    pub density: Option<f64>, // texels per mesh unit; None = Fill the page
}

impl Default for Settings {
    fn default() -> Self {
        Settings { stretch_allowed: 120.0, out_of_sight: true, hidden_pct: 50.0, views: 6, all_sides: true, texture_px: TEXTURE_PX, clean_px: CLEAN_DOWN_TO_PX, density: None }
    }
}

/// k of the gap rule: how many halvings from the texture size down to `clean_px`.
pub fn mip_level(texture_px: usize, clean_px: usize) -> i64 {
    ((texture_px.max(1) as f64 / clean_px.max(1) as f64).log2().round() as i64).max(0)
}

/// What the outline packing needs to run again with more effort (Keep going).
struct Nest {
    lu: Vec<f64>,
    lv: Vec<f64>,
    chart: Vec<i64>,
    corner_chart: Vec<usize>,
    free: Vec<u8>, // charts that may turn by any angle (straight-row charts turn by quarters only)
    width: Vec<f64>,
    height: Vec<f64>,
    area2: Vec<f64>,
    page: (i64, i64),
    k: i64,
}

pub struct Layout {
    pub uv: Vec<[f64; 2]>, // per corner, on the 0-1 square
    pub chart: Vec<i64>,   // per face
    pub charts: usize,
    pub scale: f64, // texels per mesh unit
    pub messages: Vec<String>,
    pub seen_face: Vec<f64>,
    pub seen_edge_px: Vec<f64>, // empty when the camera was not asked
    pub on_chart: Vec<u8>,      // per face: on a straight-rows chart
    pub col: Vec<i64>,
    pub row: Vec<i64>,
    pub density: Vec<f64>, // per face: the intended Hidden-parts factor
    pub effort: i64,       // the Keep going level the outline packing ran at
    nest: Nest,
}

type P2 = [f64; 2];

fn at(uv: &[f64], c: usize) -> P2 {
    [uv[2 * c], uv[2 * c + 1]]
}

/// Twice the signed area of a UV triangle.
fn area2(a: P2, b: P2, c: P2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// The L2 stretch of one triangle (Sander, Snyder, Gortler, Hoppe 2001), its chart scaled by `ratio` (UV area / 3D
/// area); infinite for a triangle with no UV area.
fn l2_stretch(q: [[f64; 3]; 3], t: [P2; 3], ratio: f64) -> f64 {
    let d = area2(t[0], t[1], t[2]);
    if d == 0.0 {
        return f64::INFINITY;
    }
    let mix = |w: [f64; 3]| -> f64 { (0..3).map(|k| ((q[0][k] * w[0] + q[1][k] * w[1] + q[2][k] * w[2]) / d).powi(2)).sum() };
    let ss = mix([t[1][1] - t[2][1], t[2][1] - t[0][1], t[0][1] - t[1][1]]);
    let st = mix([t[2][0] - t[1][0], t[0][0] - t[2][0], t[1][0] - t[0][0]]);
    let out = (0.5 * (ss + st) * ratio).sqrt();
    if out.is_finite() { out } else { f64::INFINITY }
}

/// Rotation (cos, sin) and shift with R p + t closest to q (least squares, Kabsch in 2D).
fn fit_rigid(p: &[P2], q: &[P2]) -> ((f64, f64), P2) {
    let n = p.len().max(1) as f64;
    let mean = |a: &[P2]| [a.iter().map(|x| x[0]).sum::<f64>() / n, a.iter().map(|x| x[1]).sum::<f64>() / n];
    let (pc, qc) = (mean(p), mean(q));
    let (mut sxx, mut sxy, mut syx, mut syy) = (0.0, 0.0, 0.0, 0.0);
    for (a, b) in p.iter().zip(q) {
        let (px, py, qx, qy) = (a[0] - pc[0], a[1] - pc[1], b[0] - qc[0], b[1] - qc[1]);
        sxx += px * qx;
        sxy += px * qy;
        syx += py * qx;
        syy += py * qy;
    }
    let ang = (sxy - syx).atan2(sxx + syy);
    let (c, s) = (ang.cos(), ang.sin());
    ((c, s), [qc[0] - (c * pc[0] - s * pc[1]), qc[1] - (s * pc[0] + c * pc[1])])
}

/// Faces per label 0..n, each list in face order.
fn groups(label: &[i64], n: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); n];
    for (f, &c) in label.iter().enumerate() {
        if c >= 0 {
            out[c as usize].push(f);
        }
    }
    out
}

/// Labels renumbered 0.. in order of first id, with the old id of each new one.
fn renumber(chart: &mut [i64]) -> Vec<i64> {
    let top = chart.iter().copied().max().unwrap_or(-1) + 1;
    let mut present = vec![false; top as usize];
    chart.iter().for_each(|&c| present[c as usize] = true);
    let used: Vec<i64> = (0..top).filter(|&c| present[c as usize]).collect();
    let mut new = vec![0i64; top as usize];
    used.iter().enumerate().for_each(|(i, &c)| new[c as usize] = i as i64);
    chart.iter_mut().for_each(|c| *c = new[*c as usize]);
    used
}

/// An edge two faces share: corner `a` starts it in one face; in the other, `b0` is the corner at a's start vertex
/// and `b1` the corner at its end vertex.
struct Shared {
    a: usize,
    b0: usize,
    b1: usize,
}

struct Work<'a> {
    points: &'a [f64],
    indptr: &'a [i64],
    flat: &'a [i64],
    s: &'a Settings,
    stop: &'a AtomicBool,
    corner_face: Vec<usize>,
    messages: Vec<String>,
    unresolved: HashSet<i64>, // charts still lying over themselves after every lower level and the grid patches
}

impl<'a> Work<'a> {
    fn new(points: &'a [f64], indptr: &'a [i64], flat: &'a [i64], s: &'a Settings, stop: &'a AtomicBool) -> Self {
        let nf = indptr.len() - 1;
        let corner_face = (0..nf).flat_map(|f| std::iter::repeat(f).take((indptr[f + 1] - indptr[f]) as usize)).collect();
        Work { points, indptr, flat, s, stop, corner_face, messages: Vec::new(), unresolved: HashSet::new() }
    }

    fn nf(&self) -> usize {
        self.indptr.len() - 1
    }

    fn faces(&self) -> Faces<'a> {
        Faces { indptr: self.indptr, flat: self.flat }
    }

    fn corners(&self, f: usize) -> std::ops::Range<usize> {
        self.indptr[f] as usize..self.indptr[f + 1] as usize
    }

    fn next(&self, c: usize) -> usize {
        let f = self.corner_face[c];
        if c + 1 == self.indptr[f + 1] as usize { self.indptr[f] as usize } else { c + 1 }
    }

    fn point(&self, v: i64) -> [f64; 3] {
        let v = 3 * v as usize;
        [self.points[v], self.points[v + 1], self.points[v + 2]]
    }

    /// Fan triangles of a face, as corner indices.
    fn fan(&self, f: usize) -> impl Iterator<Item = [usize; 3]> {
        let r = self.corners(f);
        (r.start + 1..r.end.saturating_sub(1)).map(move |i| [r.start, i, i + 1])
    }

    fn opts(&self, x: f64) -> FlatOpts {
        // One direct factor may take a quarter of the free memory in the add-on, where one chart is solved at a time.
        // Here the charts are solved side by side, one per thread, so that quarter is shared out between the threads;
        // a chart that needs more is solved by the iterative path instead, which is slower and needs little memory.
        let share = crate::mem::available().map_or(uvflat::FACTOR_MAX_BYTES, |(free, _)| 0.25 * free as f64) / rayon::current_num_threads().max(1) as f64;
        FlatOpts { rows: Rows::Auto, stretch_allowed: x / 100.0, texture_px: self.s.texture_px as f64, max_factor_bytes: share.clamp(64e6, uvflat::FACTOR_MAX_BYTES), ..Default::default() }
    }

    /// (corner UVs, chart per face, rows per chart 0 off / 1 soft / 2 on) at Stretch allowed `x`; with `only`, just
    /// those charts of the level are laid out.
    fn flatten(&self, tree: &Tree, x: f64, only: Option<&[u32]>) -> (Vec<f64>, Vec<i64>, Vec<i64>) {
        let l = tree.level_hide(x, true);
        let (uv, stats, _) = tree.flatten_cut(&l.cut, &l.chart, only, Some(tree.start_of(&l)), &self.opts(x), self.stop);
        let mut rows = vec![0i64; l.charts];
        for st in stats.chunks(uvflat::STATS_LEN) {
            let (c, r) = (st[uvflat::stat::CHART], st[uvflat::stat::ROWS]);
            if r.is_finite() && c >= 0.0 && (c as usize) < rows.len() {
                rows[c as usize] = r as i64;
            }
        }
        (uv, l.chart.iter().map(|&c| c as i64).collect(), rows)
    }

    /// The charts among `faces` that overlap themselves or have a face wound against the rest (sorted). Charts whose
    /// `rows` entry is 2 are exact grids and are skipped.
    fn lying(&self, tree: &Tree, chart: &[i64], faces: &[usize], uv: &[f64], rows: Option<&[i64]>) -> Vec<i64> {
        let mut sub = vec![-1i64; chart.len()];
        for &f in faces {
            if rows.map_or(true, |r| r[chart[f] as usize] != 2) {
                sub[f] = chart[f];
            }
        }
        // the kernel first clears every chart that is one-to-one for sure (a disk with a simple border)
        let may = tree.may_lie_over(uv, &sub);
        sub.iter_mut().filter(|c| **c >= 0).for_each(|c| {
            if !may[*c as usize] {
                *c = -1;
            }
        });
        let flags = uvchart::lying_charts(self.indptr, uv, &sub, OVERLAP_EPS, self.stop);
        let mut ids: Vec<i64> = sub.iter().copied().filter(|&c| c >= 0 && flags[c as usize]).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// A chart the solver kept free of flips can still lie over itself (a cap round a pole of five or more edges).
    /// Such a chart is replaced by the charts of a lower Stretch allowed (half, a quarter, ... when they lie inside
    /// it) and finally by its grid patches, whose exact layout cannot overlap. Returns (chart, corner UV, rows per
    /// chart, charts sent back).
    fn split_overlapping(&mut self, tree: &Tree, mut chart: Vec<i64>, mut uv: Vec<f64>, mut rows: Vec<i64>, x: f64) -> (Vec<i64>, Vec<f64>, Vec<i64>, usize) {
        let all: Vec<usize> = (0..self.nf()).collect();
        let mut pending = self.lying(tree, &chart, &all, &uv, Some(&rows));
        let back = pending.len();
        let by_chart = groups(&chart, rows.len());
        let mut faces_of: HashMap<i64, Vec<usize>> = pending.iter().map(|&c| (c, by_chart[c as usize].clone())).collect();
        let mut lower = x;
        while !pending.is_empty() && lower > 0.0 && !self.stop.load(Ordering::Relaxed) {
            lower = if lower >= 1.0 { lower * LEVEL_STEP } else { 0.0 };
            let level = tree.level_hide(lower, true);
            let mut only: Vec<u32> = pending.iter().flat_map(|c| faces_of[c].iter().map(|&f| level.chart[f])).collect();
            only.sort_unstable();
            only.dedup();
            let (luv, lchart, lrows) = self.flatten(tree, lower, Some(&only));
            let wanted: HashSet<u32> = only.iter().copied().collect();
            let mut lfaces: HashMap<i64, Vec<usize>> = HashMap::new();
            for (f, &c) in lchart.iter().enumerate() {
                if wanted.contains(&(c as u32)) {
                    lfaces.entry(c).or_default().push(f);
                }
            }
            let (mut still, mut born) = (Vec::new(), Vec::new());
            for &c in &pending {
                let faces = faces_of[&c].clone();
                let mut inside: Vec<i64> = faces.iter().map(|&f| lchart[f]).collect();
                inside.sort_unstable();
                inside.dedup();
                if !inside.iter().all(|i| lfaces[i].iter().all(|&f| chart[f] == c)) {
                    still.push(c); // not nested: try a lower level
                    continue;
                }
                for &f in &faces {
                    for k in self.corners(f) {
                        uv[2 * k] = luv[2 * k];
                        uv[2 * k + 1] = luv[2 * k + 1];
                    }
                }
                faces_of.remove(&c);
                for i in inside {
                    let id = rows.len() as i64;
                    lfaces[&i].iter().for_each(|&f| chart[f] = id);
                    rows.push(lrows[i as usize]);
                    if lrows[i as usize] != 2 {
                        born.push(id);
                        faces_of.insert(id, lfaces[&i].clone());
                    }
                }
            }
            if !born.is_empty() {
                let mut faces: Vec<usize> = born.iter().flat_map(|b| faces_of[b].iter().copied()).collect();
                faces.sort_unstable();
                still.extend(self.lying(tree, &chart, &faces, &uv, None));
            }
            pending = still;
            let keep: HashSet<i64> = pending.iter().copied().collect();
            faces_of.retain(|c, _| keep.contains(c));
        }
        self.unresolved.clear();
        for c in pending {
            // last resort: the chart's grid patches
            let mut by_patch: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
            faces_of[&c].iter().for_each(|&f| by_patch.entry(tree.patch[f]).or_default().push(f as u32));
            let mut placed = Vec::new();
            for ids in by_patch.values() {
                let (pts, ip, fl, _) = uvflat::sub_chart(self.points, &self.faces(), ids);
                match uvflat::grid_layout(&Chart { points: &pts, faces: Faces { indptr: &ip, flat: &fl } }) {
                    Ok(grid) => placed.push((ids.clone(), fl, grid.uv)),
                    Err(_) => {
                        placed.clear();
                        break;
                    }
                }
            }
            if placed.is_empty() {
                self.unresolved.insert(c); // a patch that is not a clean grid: laid out again on its own (`redo_stretched`)
                continue;
            }
            for (ids, fl, guv) in placed {
                let id = rows.len() as i64;
                let mut k = 0;
                for &f in &ids {
                    chart[f as usize] = id;
                    for corner in self.corners(f as usize) {
                        let v = fl[k] as usize;
                        uv[2 * corner] = guv[2 * v];
                        uv[2 * corner + 1] = guv[2 * v + 1];
                        k += 1;
                    }
                }
                rows.push(2);
            }
        }
        let used = renumber(&mut chart);
        self.unresolved = used.iter().enumerate().filter(|(_, old)| self.unresolved.contains(old)).map(|(new, _)| new as i64).collect();
        (chart, uv, used.iter().map(|&c| rows[c as usize]).collect(), back)
    }

    /// A chart's faces as a mesh of their own, vertices split where the chart's UVs split: (corners in face order,
    /// local vertex per corner, local indptr, local points).
    fn local(&self, faces: &[usize], uv: &[f64]) -> (Vec<usize>, Vec<i64>, Vec<i64>, Vec<f64>) {
        let mut ids: HashMap<(i64, i64, i64), i64> = HashMap::new();
        let (mut corners, mut local, mut lptr, mut lpts) = (Vec::new(), Vec::new(), vec![0i64], Vec::new());
        for &f in faces {
            for c in self.corners(f) {
                let v = self.flat[c];
                let key = (v, (uv[2 * c] * 1e9).round() as i64, (uv[2 * c + 1] * 1e9).round() as i64);
                let next = ids.len() as i64;
                let id = *ids.entry(key).or_insert_with(|| {
                    lpts.extend_from_slice(&self.point(v));
                    next
                });
                corners.push(c);
                local.push(id);
            }
            lptr.push(local.len() as i64);
        }
        (corners, local, lptr, lpts)
    }

    /// A small chart whose layout stretches more than Stretch allowed somewhere, or more than `REDO_MEDIAN` on half
    /// its area, is laid out again on its own (its best-fit plane, then a free flatten) and kept when its worst
    /// stretch drops and nothing overlaps. Returns (corner UV, rows per chart, charts laid out again).
    fn redo_stretched(&self, chart: &[i64], mut uv: Vec<f64>, mut rows: Vec<i64>, x: f64) -> (Vec<f64>, Vec<i64>, usize) {
        let n = rows.len();
        let (mut a3, mut a2) = (vec![0.0; n], vec![0.0; n]);
        let tri = |uv: &[f64], t: [usize; 3]| ([self.point(self.flat[t[0]]), self.point(self.flat[t[1]]), self.point(self.flat[t[2]])], [at(uv, t[0]), at(uv, t[1]), at(uv, t[2])]);
        let area3 = |q: [[f64; 3]; 3]| 0.5 * norm3(cross3(sub3(q[1], q[0]), sub3(q[2], q[0])));
        for f in 0..self.nf() {
            for t in self.fan(f) {
                let (q, p) = tri(&uv, t);
                a3[chart[f] as usize] += area3(q);
                a2[chart[f] as usize] += 0.5 * area2(p[0], p[1], p[2]).abs();
            }
        }
        let (mut worst, mut over) = (vec![0.0f64; n], vec![0.0; n]);
        for f in 0..self.nf() {
            let c = chart[f] as usize;
            for t in self.fan(f) {
                let (q, p) = tri(&uv, t);
                let l = l2_stretch(q, p, a2[c] / a3[c].max(1e-30));
                worst[c] = worst[c].max(l);
                if l > REDO_MEDIAN {
                    over[c] += area3(q);
                }
            }
        }
        let by_chart = groups(chart, n);
        let mut fixed = 0;
        for c in 0..n {
            let lying = self.unresolved.contains(&(c as i64));
            let size = by_chart[c].len();
            if size == 0 || !(lying || (size <= REDO_FACES && (worst[c] > 1.0 + x / 100.0 || over[c] > 0.5 * a3[c]))) {
                continue;
            }
            let (corners, local, lptr, lpts) = self.local(&by_chart[c], &uv);
            let nl = lpts.len() / 3;
            let lfaces = Faces { indptr: &lptr, flat: &local };
            let mut tries = vec![plane(&lpts)];
            let opts = FlatOpts { rows: Rows::Off, start: Start::Free, ..self.opts(x) };
            if let Ok(out) = uvflat::flatten_chart(&Chart { points: &lpts, faces: Faces { indptr: &lptr, flat: &local } }, None, None, &opts, self.stop) {
                if out.uv.iter().all(|v| v.is_finite()) {
                    tries.push(out.uv);
                }
            }
            let (mut best, mut best_w) = (None, if lying { f64::INFINITY } else { worst[c] });
            let ltris: Vec<[usize; 3]> = (0..lfaces.count()).flat_map(|f| { let (lo, hi) = (lptr[f] as usize, lptr[f + 1] as usize); (lo + 1..hi - 1).map(move |i| [lo, i, i + 1]) }).collect();
            for mut flat_uv in tries {
                debug_assert_eq!(flat_uv.len(), 2 * nl);
                let areas = |u: &[f64]| ltris.iter().map(|t| area2(at(u, local[t[0]] as usize), at(u, local[t[1]] as usize), at(u, local[t[2]] as usize))).collect::<Vec<f64>>();
                if areas(&flat_uv).iter().sum::<f64>() < 0.0 {
                    flat_uv.iter_mut().skip(1).step_by(2).for_each(|v| *v = -*v); // the projection may look from behind
                }
                let ar = areas(&flat_uv);
                if !ar.iter().all(|&a| a > 0.0) {
                    continue;
                }
                let lp = |v: i64| [lpts[3 * v as usize], lpts[3 * v as usize + 1], lpts[3 * v as usize + 2]];
                let q3: f64 = ltris.iter().map(|t| area3([lp(local[t[0]]), lp(local[t[1]]), lp(local[t[2]])])).sum();
                let ratio = 0.5 * ar.iter().sum::<f64>() / q3.max(1e-30);
                let got = ltris.iter().map(|t| l2_stretch([lp(local[t[0]]), lp(local[t[1]]), lp(local[t[2]])], [at(&flat_uv, local[t[0]] as usize), at(&flat_uv, local[t[1]] as usize), at(&flat_uv, local[t[2]] as usize)], ratio)).fold(0.0, f64::max);
                if !(got.is_finite() && got < best_w) {
                    continue;
                }
                let corner_uv: Vec<f64> = local.iter().flat_map(|&v| at(&flat_uv, v as usize)).collect();
                if uvchart::lying_charts(&lptr, &corner_uv, &vec![0; lfaces.count()], OVERLAP_EPS, self.stop)[0] {
                    continue;
                }
                best = Some(corner_uv);
                best_w = got;
            }
            if let Some(new) = best {
                for (i, &k) in corners.iter().enumerate() {
                    uv[2 * k] = new[2 * i];
                    uv[2 * k + 1] = new[2 * i + 1];
                }
                rows[c] = 0;
                fixed += 1;
            }
        }
        (uv, rows, fixed)
    }

    /// The edges exactly two faces share, and per corner how many faces use its edge.
    fn shared(&self) -> (Vec<Shared>, Vec<u32>) {
        let mut by_edge: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for c in 0..self.flat.len() {
            let (a, b) = (self.flat[c], self.flat[self.next(c)]);
            by_edge.entry((a.min(b), a.max(b))).or_default().push(c);
        }
        let mut uses = vec![0u32; self.flat.len()];
        let mut out = Vec::new();
        for cs in by_edge.values() {
            cs.iter().for_each(|&c| uses[c] = cs.len() as u32);
            if let [a, b] = cs[..] {
                let same = self.flat[a] == self.flat[b]; // faces that disagree on the winding run the edge the same way
                out.push(Shared { a, b0: if same { b } else { self.next(b) }, b1: if same { self.next(b) } else { b } });
            }
        }
        out.sort_unstable_by_key(|e| e.a); // the map's order changes from run to run: the layout must not
        (out, uses)
    }

    /// Small charts hinged onto a neighbour: a chart of at most `ATTACH_FACES` faces is turned and moved onto the
    /// neighbour it shares the longest border with (not a straight-rows chart), its shared corners snapped to the
    /// neighbour's, so the two become one island. Kept only when no triangle of it then overlaps the neighbour and
    /// none flips. Each one saves a chart's gap ring and box on the page.
    fn attach_small(&mut self, mut chart: Vec<i64>, mut uv: Vec<f64>, rows: Vec<i64>) -> (Vec<i64>, Vec<f64>, Vec<i64>) {
        let n = rows.len();
        let by_chart = groups(&chart, n);
        let size: Vec<usize> = by_chart.iter().map(Vec::len).collect();
        if !size.iter().any(|&s| s > 0 && s <= ATTACH_FACES) {
            return (chart, uv, rows);
        }
        // each shared edge from both sides: (small-side corners a0, a1, other-side corners b0, b1, length)
        let (shared, _) = self.shared();
        let mut of_face: Vec<Vec<(usize, usize, usize, usize, f64)>> = vec![Vec::new(); self.nf()];
        for e in &shared {
            let a1 = self.next(e.a);
            let len = norm3(sub3(self.point(self.flat[a1]), self.point(self.flat[e.a])));
            of_face[self.corner_face[e.a]].push((e.a, a1, e.b0, e.b1, len));
            of_face[self.corner_face[e.b0]].push((e.b0, e.b1, e.a, a1, len));
        }
        let mut signed = vec![0.0; n];
        for f in 0..self.nf() {
            signed[chart[f] as usize] += self.fan(f).map(|t| area2(at(&uv, t[0]), at(&uv, t[1]), at(&uv, t[2]))).sum::<f64>();
        }
        let sign = |x: f64| if x > 0.0 { 1 } else if x < 0.0 { -1 } else { 0 };
        let mut added: HashMap<i64, Vec<usize>> = HashMap::new();
        // each face's box in UV, so a moved chart is tested against the host's faces near it only
        let face_box = |uv: &[f64], f: usize| self.corners(f).fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, k| [b[0].min(uv[2 * k]), b[1].min(uv[2 * k + 1]), b[2].max(uv[2 * k]), b[3].max(uv[2 * k + 1])]);
        let mut boxes: Vec<[f64; 4]> = (0..self.nf()).map(|f| face_box(&uv, f)).collect();
        let mut moved = 0;
        for c in 0..n {
            let faces = &by_chart[c];
            if size[c] == 0 || size[c] > ATTACH_FACES || faces.iter().any(|&f| chart[f] != c as i64) {
                continue;
            }
            let ok = |h: i64| h != c as i64 && rows[h as usize] != 2 && size[h as usize] > ATTACH_FACES;
            let mut edges: Vec<_> = faces.iter().flat_map(|&f| of_face[f].iter().copied()).filter(|e| ok(chart[self.corner_face[e.2]])).collect();
            let mut border: BTreeMap<i64, f64> = BTreeMap::new();
            edges.iter().for_each(|e| *border.entry(chart[self.corner_face[e.2]]).or_default() += e.4);
            let Some(h) = border.iter().fold(None, |best: Option<(i64, f64)>, (&h, &l)| if best.map_or(true, |b| l > b.1) { Some((h, l)) } else { best }).map(|b| b.0) else {
                continue;
            };
            edges.retain(|e| chart[self.corner_face[e.2]] == h);
            let mirror = if sign(signed[c]) != sign(signed[h as usize]) { -1.0 } else { 1.0 }; // wound the other way: mirrored to match
            let own = |k: usize| [uv[2 * k] * mirror, uv[2 * k + 1]];
            let ends = |es: &[(usize, usize, usize, usize, f64)]| -> (Vec<P2>, Vec<P2>) {
                (es.iter().map(|e| own(e.0)).chain(es.iter().map(|e| own(e.1))).collect(), es.iter().map(|e| at(&uv, e.2)).chain(es.iter().map(|e| at(&uv, e.3))).collect())
            };
            let turn = |r: (f64, f64), t: P2, p: P2| [r.0 * p[0] - r.1 * p[1] + t[0], r.1 * p[0] + r.0 * p[1] + t[1]];
            let mean_len = edges.iter().map(|e| e.4).sum::<f64>() / edges.len() as f64;
            let mean_len = if mean_len > 0.0 { mean_len } else { 1.0 };
            let (p, q) = ends(&edges);
            let (mut r, mut t) = fit_rigid(&p, &q);
            let off = p.iter().zip(&q).map(|(a, b)| {
                let m = turn(r, t, *a);
                (m[0] - b[0]).abs().max((m[1] - b[1]).abs())
            });
            if off.fold(0.0, f64::max) > ATTACH_TOL * mean_len {
                let longest = edges.iter().copied().fold(edges[0], |b, e| if e.4 > b.4 { e } else { b });
                edges = vec![longest];
                let (p, q) = ends(&edges);
                (r, t) = fit_rigid(&p, &q);
            }
            let mut snap: HashMap<i64, P2> = HashMap::new();
            for e in &edges {
                snap.insert(self.flat[e.0], at(&uv, e.2));
                snap.insert(self.flat[e.1], at(&uv, e.3));
            }
            let corners: Vec<usize> = faces.iter().flat_map(|&f| self.corners(f)).collect();
            let new: Vec<P2> = corners.iter().map(|&k| snap.get(&self.flat[k]).copied().unwrap_or_else(|| turn(r, t, own(k)))).collect();
            // the host's faces near the moved chart, with it, as one small mesh: no triangle may flip or overlap
            let pad = 1e-6 * mean_len;
            let reach = new.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0] - pad), b[1].min(p[1] - pad), b[2].max(p[0] + pad), b[3].max(p[1] + pad)]);
            let near = |f: &usize| boxes[*f][2] >= reach[0] && boxes[*f][0] <= reach[2] && boxes[*f][3] >= reach[1] && boxes[*f][1] <= reach[3];
            let host: Vec<usize> = by_chart[h as usize].iter().chain(added.get(&h).into_iter().flatten()).copied().filter(near).collect();
            let (mut lptr, mut luv) = (vec![0i64], Vec::new());
            for &f in &host {
                self.corners(f).for_each(|k| luv.extend_from_slice(&at(&uv, k)));
                lptr.push(luv.len() as i64 / 2);
            }
            new.iter().for_each(|p| luv.extend_from_slice(p));
            faces.iter().for_each(|&f| lptr.push(lptr[lptr.len() - 1] + self.indptr[f + 1] - self.indptr[f]));
            let hs = sign(signed[h as usize]);
            let from = lptr[host.len()] as usize;
            let flips = (host.len()..lptr.len() - 1).any(|f| (lptr[f] as usize + 1..lptr[f + 1] as usize - 1).any(|i| sign(area2(at(&luv, lptr[f] as usize), at(&luv, i), at(&luv, i + 1))) != hs));
            debug_assert!(from <= luv.len() / 2);
            if hs == 0 || flips || uvchart::lying_charts(&lptr, &luv, &vec![0; lptr.len() - 1], OVERLAP_EPS, self.stop)[0] {
                continue;
            }
            for (i, &k) in corners.iter().enumerate() {
                uv[2 * k] = new[i][0];
                uv[2 * k + 1] = new[i][1];
            }
            faces.iter().for_each(|&f| (chart[f], boxes[f]) = (h, face_box(&uv, f)));
            added.entry(h).or_default().extend(faces);
            moved += 1;
        }
        if moved > 0 {
            self.messages.push(format!("{moved} small chart{} joined a neighbour.", if moved == 1 { "" } else { "s" }));
        }
        let used = renumber(&mut chart);
        (chart, uv, used.iter().map(|&c| rows[c as usize]).collect())
    }

    /// Grid labels of a straight-rows chart from its own faces: (corners, column and row per corner, the angle that
    /// lays its rows along u).
    fn labels(&self, faces: &[usize], uv: &[f64]) -> Option<(Vec<usize>, Vec<i64>, Vec<i64>, Option<f64>)> {
        let (corners, local, lptr, lpts) = self.local(faces, uv);
        let grid = uvflat::grid_layout(&Chart { points: &lpts, faces: Faces { indptr: &lptr, flat: &local } }).ok()?;
        // mean direction of the edges along a row, modulo 90 degrees (a row has no sign, and v rows differ by 90)
        let (mut sin4, mut cos4, mut any) = (0.0, 0.0, false);
        for f in 0..faces.len() {
            let (lo, hi) = (lptr[f] as usize, lptr[f + 1] as usize);
            for i in lo..hi {
                let j = if i + 1 == hi { lo } else { i + 1 };
                let (a, b) = (local[i] as usize, local[j] as usize);
                if grid.row[a] == grid.row[b] && grid.col[a] != grid.col[b] && grid.row[a] >= 0 {
                    let t = (uv[2 * corners[j] + 1] - uv[2 * corners[i] + 1]).atan2(uv[2 * corners[j]] - uv[2 * corners[i]]);
                    sin4 += (4.0 * t).sin();
                    cos4 += (4.0 * t).cos();
                    any = true;
                }
            }
        }
        let col = local.iter().map(|&v| grid.col[v as usize]).collect();
        let row = local.iter().map(|&v| grid.row[v as usize]).collect();
        Some((corners, col, row, any.then(|| -sin4.atan2(cos4) / 4.0)))
    }

    /// Stages 4 to 6: charts laid out in the plane are turned, scaled and put on the page as boxes.
    fn layout(&mut self, chart: Vec<i64>, uv: Vec<f64>, rows: Vec<i64>, area: &[f64], seen_face: Vec<f64>, seen_edge_px: Vec<f64>) -> Result<Layout, String> {
        let (s, nf, nc) = (self.s, self.nf(), rows.len());
        let corner_chart: Vec<usize> = self.corner_face.iter().map(|&f| chart[f] as usize).collect();
        let by_chart = groups(&chart, nc);
        // 4. per chart: grid labels for straight-rows charts, the rows axis or the smallest box, the Hidden-parts scale
        let mut on_chart: Vec<u8> = chart.iter().map(|&c| u8::from(rows[c as usize] == 2)).collect();
        let (mut col, mut row) = (vec![-1i64; self.flat.len()], vec![-1i64; self.flat.len()]);
        let mut angle = vec![0.0; nc];
        let mut boxed = Vec::new();
        for c in 0..nc {
            if rows[c] == 2 {
                if let Some((corners, ccol, crow, turn)) = self.labels(&by_chart[c], &uv) {
                    corners.iter().enumerate().for_each(|(i, &k)| (col[k], row[k]) = (ccol[i], crow[i]));
                    if let Some(a) = turn {
                        angle[c] = a;
                        continue;
                    }
                }
                by_chart[c].iter().for_each(|&f| on_chart[f] = 0); // no clean labels: not counted as a straight-rows chart
            }
            boxed.push(c as i64);
        }
        let mut order: Vec<i64> = (0..self.flat.len() as i64).collect();
        order.sort_by_key(|&k| corner_chart[k as usize]);
        let mut bounds = vec![0i64; nc + 1];
        corner_chart.iter().for_each(|&c| bounds[c + 1] += 1);
        (0..nc).for_each(|c| bounds[c + 1] += bounds[c]);
        for (&c, a) in boxed.iter().zip(uvchart::box_angles(&uv, &order, &bounds, &boxed, self.stop)) {
            angle[c as usize] = a;
        }
        // Isotropic fit to 3D area per chart (the solver works in surface units already; this only removes rounding),
        // then the Hidden-parts factor: scale ~ sum(area * max(floor, seen)) / sum(area).
        let floor = s.hidden_pct.clamp(0.0, 100.0) / 100.0;
        let (mut a3, mut a2, mut weighted, mut weight) = (vec![0.0; nc], vec![0.0; nc], vec![0.0; nc], vec![0.0; nc]);
        for f in 0..nf {
            let c = chart[f] as usize;
            a3[c] += area[f];
            weighted[c] += area[f] * seen_face[f].max(floor);
            weight[c] += area[f] * seen_face[f];
            let r = self.corners(f);
            a2[c] += 0.5 * r.clone().map(|k| { let n = if k + 1 == r.end { r.start } else { k + 1 }; uv[2 * k] * uv[2 * n + 1] - uv[2 * n] * uv[2 * k + 1] }).sum::<f64>().abs();
        }
        let factor: Vec<f64> = (0..nc).map(|c| if a3[c] > 0.0 { weighted[c] / a3[c] } else { 1.0 }).collect();
        let mult: Vec<f64> = (0..nc).map(|c| factor[c] * if a2[c] > 0.0 { (a3[c] / a2[c]).sqrt() } else { 1.0 }).collect();
        let (mut lu, mut lv) = (vec![0.0; self.flat.len()], vec![0.0; self.flat.len()]);
        let (mut lo, mut hi) = (vec![[f64::INFINITY; 2]; nc], vec![[f64::NEG_INFINITY; 2]; nc]);
        for k in 0..self.flat.len() {
            let c = corner_chart[k];
            let (ca, sa) = (angle[c].cos(), angle[c].sin());
            lu[k] = (uv[2 * k] * ca - uv[2 * k + 1] * sa) * mult[c];
            lv[k] = (uv[2 * k] * sa + uv[2 * k + 1] * ca) * mult[c];
            lo[c] = [lo[c][0].min(lu[k]), lo[c][1].min(lv[k])];
            hi[c] = [hi[c][0].max(lu[k]), hi[c][1].max(lv[k])];
        }
        let width: Vec<f64> = (0..nc).map(|c| (hi[c][0] - lo[c][0]).max(1e-12)).collect();
        let height: Vec<f64> = (0..nc).map(|c| (hi[c][1] - lo[c][1]).max(1e-12)).collect();
        for k in 0..self.flat.len() {
            lu[k] -= lo[corner_chart[k]][0];
            lv[k] -= lo[corner_chart[k]][1];
        }
        // 5. the page
        let mut k = mip_level(s.texture_px, s.clean_px);
        let page = (s.texture_px as i64, s.texture_px as i64);
        weight.iter_mut().for_each(|w| *w = w.max(1e-12));
        let turn_ok = vec![1u8; nc];
        let boxes = uvpack::Boxes { w: &width, h: &height, turn_ok: &turn_ok, weight: &weight };
        let mut fill = None;
        if let Some(density) = s.density {
            fill = uvpack::pack(&boxes, &uvpack::make_order(&boxes, 0), 0, density, page, k).map(|places| (density, places));
            if fill.is_none() {
                self.messages.push("Pixel density does not fit the page: the largest density that fits was used.".into());
            }
        }
        if fill.is_none() {
            // Thousands of small charts: the full gap would eat the page. Halve it until the charts cover MIN_FILL of the
            // page, keeping the layout that covers the most; no gap only when nothing else fits.
            let units: f64 = (0..nc).map(|c| a2[c] * mult[c] * mult[c]).sum();
            let (full, mut best) = (k, None);
            for gap in (-1..=k).rev() {
                let Some(got) = uvpack::fill_page(&boxes, page, gap, None, 0, 0.0, self.stop) else {
                    if best.is_some() {
                        break;
                    }
                    continue;
                };
                if gap < 0 && best.is_some() {
                    break;
                }
                let cover = units * got.scale * got.scale / (page.0 * page.1) as f64;
                if best.as_ref().is_none_or(|b: &(f64, _)| cover > b.0) {
                    (best, k) = (Some((cover, (got.scale, got.places))), gap);
                }
                if cover >= MIN_FILL {
                    break;
                }
            }
            if k < full {
                let gap = if k >= 0 { format!("{} texels", 2 * uvpack::block(k)) } else { "none".into() };
                self.messages.push(format!("Too many small islands for the full gap at this texture size: the gap was made {gap} so they fill the page."));
            }
            fill = best.map(|b| b.1);
        }
        let (scale, places) = fill.ok_or("The charts do not fit on the page, even without a gap.")?;
        // 6. corner UVs on the 0-1 square (the box layout)
        let out = (0..self.flat.len())
            .map(|i| {
                let (c, du, dv) = (corner_chart[i], lu[i] * scale, lv[i] * scale);
                let p = places[c];
                let (u, v) = if p.turned { (dv, width[c] * scale - du) } else { (du, dv) }; // a quarter turn keeps the winding
                [(p.x as f64 + u) / page.0 as f64, (p.y as f64 + v) / page.1 as f64]
            })
            .collect();
        let free = rows.iter().map(|&r| u8::from(r != 2)).collect();
        let area2 = (0..nc).map(|c| a2[c] * mult[c] * mult[c]).collect();
        Ok(Layout {
            uv: out,
            density: chart.iter().map(|&c| factor[c as usize]).collect(),
            charts: nc,
            scale,
            messages: std::mem::take(&mut self.messages),
            seen_face,
            seen_edge_px,
            on_chart,
            col,
            row,
            effort: 0,
            nest: Nest { lu, lv, chart: chart.clone(), corner_chart, free, width, height, area2, page, k },
            chart,
        })
    }

    /// Charts packed by their outline instead of their box (`uvpack::pack_into`: the page as a grid of gap blocks,
    /// every chart owning the blocks it touches plus a ring, so small charts sit in the bays of big ones). The scale
    /// search is plain arithmetic on what the packer answers (no clock): a first guess from the blocks the charts
    /// should own, a growing step while everything fits, then bisection down to `NEST_TOL`; the same mesh and
    /// settings give the same layout. Writes the layout into `out` when it beats what `out` holds; returns whether.
    fn nest(&self, out: &mut Layout, effort: i64) -> bool {
        let n = &out.nest;
        let nc = n.width.len();
        let total: f64 = n.area2.iter().sum();
        if self.s.density.is_some() || nc == 0 || !(total > 0.0) {
            return false;
        }
        let tris: Vec<[usize; 3]> = (0..self.nf()).flat_map(|f| self.fan(f)).collect();
        let tri_chart: Vec<i64> = tris.iter().map(|t| n.chart[self.corner_face[t[0]]]).collect();
        let boxy: Vec<u8> = (0..nc).map(|c| u8::from(n.area2[c] >= BOX_LIKE * n.width[c] * n.height[c])).collect();
        // open edge length: the blocks a chart owns grow with its outline, for the first guess
        let (shared, uses) = self.shared();
        let apart = |a: usize, b: usize| (n.lu[a] - n.lu[b]).abs().max((n.lv[a] - n.lv[b]).abs()) > 1e-6 || n.corner_chart[a] != n.corner_chart[b];
        let len = |c: usize| { let d = self.next(c); (n.lu[d] - n.lu[c]).hypot(n.lv[d] - n.lv[c]) };
        let outline: f64 = (0..self.flat.len()).filter(|&c| uses[c] == 1).map(len).sum::<f64>()
            + shared.iter().filter(|e| apart(e.a, e.b0) || apart(self.next(e.a), e.b1)).map(|e| len(e.a) + len(if self.flat[e.b0] == self.flat[e.a] && self.next(e.b0) == e.b1 { e.b0 } else { e.b1 })).sum::<f64>();
        let g = if n.k >= 0 { uvpack::block(n.k) as f64 } else { 1.0 };
        // owned texels ~ area s^2 + outline s (the blocks a border touches and the ring) + 4 G^2 per chart
        let b = if n.k >= 0 { outline * 1.5 * g } else { 0.0 };
        let c = if n.k >= 0 { 4.0 * g * g * nc as f64 } else { 0.0 } - NEST_START * (n.page.0 * n.page.1) as f64;
        let guess = (-b + (b * b - 4.0 * total * c).sqrt()) / (2.0 * total);
        let tol = NEST_TOL / (1u64 << effort.clamp(0, 40)) as f64; // Keep going searches finer
        let k_call = n.k + uvpack::EFFORT_STEP * effort + uvpack::FREE_TURNS; // every chart turns by quarters, the free ones by any angle
        let s0 = out.scale;
        let (mut lo, mut hi) = (s0, None::<f64>);
        let mut s_try = if effort > 0 { s0 * (1.0 + tol) } else { guess.max(s0 * (1.0 + tol)) }; // Keep going starts just above what is packed
        let mut best = None;
        let trace = std::env::var_os("CURIOMESH_TRACE").is_some();
        if trace {
            let odd = n.lu.iter().chain(&n.lv).filter(|x| !x.is_finite()).count();
            eprintln!("  [uv] outlines: {nc} charts, box scale {s0:.2}, first guess {guess:.2}, {odd} corners not finite, gap blocks of {g}");
        }
        for _ in 0..NEST_MAX_TRIES {
            let flat: Vec<f64> = tris.iter().flat_map(|t| t.iter().flat_map(|&k| [n.lu[k] * s_try, n.lv[k] * s_try])).collect();
            let placed = uvpack::pack_into(n.page, k_call, &[], &flat, &tri_chart, nc, &boxy, &n.free, self.stop);
            if trace {
                eprintln!("  [uv]   scale {s_try:.2}: {} of {nc} charts placed", placed.iter().filter(|p| p.ok).count());
            }
            if placed.iter().all(|p| p.ok) {
                best = Some((s_try, placed));
                lo = s_try;
            } else {
                hi = Some(s_try);
            }
            s_try = hi.map_or(lo * NEST_GROW, |h| (lo * h).sqrt());
            if hi.is_some_and(|h| h <= lo * (1.0 + tol)) || self.stop.load(Ordering::Relaxed) {
                break;
            }
        }
        out.effort = effort;
        let Some((sc, placed)) = best else { return false };
        for i in 0..self.flat.len() {
            let p = placed[n.corner_chart[i]];
            let (mut x, mut y) = (n.lu[i] * sc, n.lv[i] * sc);
            if p.quarter >= 4 {
                let (cs, sn) = uvpack::turn_of((p.quarter >> 2) as i64); // the same arithmetic as the packer
                (x, y) = (cs * x - sn * y, sn * x + cs * y);
            }
            let (tx, ty) = match p.quarter & 3 { 1 => (-y, x), 2 => (-x, -y), 3 => (y, -x), _ => (x, y) };
            out.uv[i] = [(tx + p.dx as f64) / n.page.0 as f64, (ty + p.dy as f64) / n.page.1 as f64];
        }
        let gained = sc > s0 * (1.0 + uvpack::MIN_GAIN);
        out.scale = sc;
        gained
    }
}

/// A chart's points on its best-fit plane, per point (u, v): a small chart is nearly flat.
// ponytail: the two main axes by power iteration on the 3x3 covariance, not a full SVD; a chart with no clear plane
// gets a poor projection, which the stretch test then turns down in favour of the free flatten.
fn plane(points: &[f64]) -> Vec<f64> {
    let n = points.len() / 3;
    let mean: Vec<f64> = (0..3).map(|k| points.iter().skip(k).step_by(3).sum::<f64>() / n.max(1) as f64).collect();
    let p = |i: usize| [points[3 * i] - mean[0], points[3 * i + 1] - mean[1], points[3 * i + 2] - mean[2]];
    let mut cov = [[0.0; 3]; 3];
    for i in 0..n {
        let d = p(i);
        (0..3).for_each(|a| (0..3).for_each(|b| cov[a][b] += d[a] * d[b]));
    }
    let main = |m: &[[f64; 3]; 3]| {
        let mut v = [0.801, 0.534, 0.267];
        for _ in 0..80 {
            let w = [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)];
            let l = norm3(w);
            if l < 1e-300 {
                break;
            }
            v = [w[0] / l, w[1] / l, w[2] / l];
        }
        v
    };
    let a = main(&cov);
    let la = dot3(a, [dot3(cov[0], a), dot3(cov[1], a), dot3(cov[2], a)]);
    (0..3).for_each(|i| (0..3).for_each(|j| cov[i][j] -= la * a[i] * a[j]));
    let b = main(&cov);
    let along = dot3(a, b);
    let b = [b[0] - along * a[0], b[1] - along * a[1], b[2] - along * a[2]];
    let lb = norm3(b).max(1e-300);
    (0..n).flat_map(|i| [dot3(p(i), a), dot3(p(i), b) / lb]).collect()
}

fn face_areas(mesh: &Mesh) -> Result<Vec<f64>, String> {
    let nf = mesh.indptr.len().saturating_sub(1);
    if nf == 0 || mesh.points.is_empty() {
        return Err("The mesh has no faces to unwrap.".into());
    }
    let p = |v: i64| [mesh.points[3 * v as usize], mesh.points[3 * v as usize + 1], mesh.points[3 * v as usize + 2]];
    let area: Vec<f64> = (0..nf)
        .map(|f| {
            let vs = &mesh.flat[mesh.indptr[f] as usize..mesh.indptr[f + 1] as usize];
            let mut n = [0.0; 3]; // Newell
            for i in 0..vs.len() {
                let c = cross3(p(vs[i]), p(vs[(i + 1) % vs.len()]));
                n = [n[0] + c[0], n[1] + c[1], n[2] + c[2]];
            }
            0.5 * norm3(n)
        })
        .collect();
    if !area.iter().all(|a| a.is_finite()) || !(area.iter().sum::<f64>() > 0.0) {
        return Err("The mesh has no surface to unwrap.".into());
    }
    Ok(area)
}

/// What the camera sees: (seen share per face, inside pixels per edge; empty when it was not asked or could not look).
fn sight(mesh: &Mesh, s: &Settings, stop: &AtomicBool, messages: &mut Vec<String>) -> (Vec<f64>, Vec<f64>) {
    let nf = mesh.indptr.len() - 1;
    if !(s.out_of_sight || s.hidden_pct < 100.0) {
        return (vec![1.0; nf], Vec::new());
    }
    let dirs = uvsight::view_dirs(s.views);
    let weights = uvsight::view_weights(&dirs, s.all_sides);
    let pixels = uvsight::default_pixels(&mesh.points, &Faces { indptr: &mesh.indptr, flat: &mesh.flat });
    let seen = uvsight::Pictures::new(&mesh.points, &mesh.indptr, &mesh.flat, dirs, weights, pixels).ok().and_then(|mut pictures| {
        pictures.fill(stop);
        pictures.sight(stop)
    });
    match seen {
        Some(sight) => (sight.seen.seen_face, sight.seen.seen_edge_px),
        None => {
            messages.push("The camera could not look at this model: cuts and pixels are placed as if every side is seen.".into());
            (vec![1.0; nf], Vec::new())
        }
    }
}

/// New UVs for `mesh` (its own UVs, if any, are not read). `forced`: vertex pairs that must be cut.
pub fn new_uvs(mesh: &Mesh, forced: &[i64], s: &Settings, stop: &AtomicBool) -> Result<Layout, String> {
    crate::mem::guarded(stop, "New UVs", |stop| stages(mesh, forced, s, stop))
}

/// Err once `stop` is set: a stage that was stopped hands back half-made data the next one must not build on.
fn halted(stop: &AtomicBool, after: &str) -> Result<(), String> {
    if std::env::var_os("CURIOMESH_TRACE").is_some() {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        eprintln!("  [uv] {:.1} s: {after} done, {:.1} GB of memory left", START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64(), crate::mem::available().map_or(f64::NAN, |m| m.0 as f64 / (1u64 << 30) as f64));
    }
    if stop.load(Ordering::Relaxed) { Err("New UVs was stopped.".into()) } else { Ok(()) }
}

fn stages(mesh: &Mesh, forced: &[i64], s: &Settings, stop: &AtomicBool) -> Result<Layout, String> {
    let area = face_areas(mesh)?;
    let nf = area.len();
    let mut work = Work::new(&mesh.points, &mesh.indptr, &mesh.flat, s, stop);
    let (seen_face, seen_edge_px) = sight(mesh, s, stop, &mut work.messages);
    halted(stop, "what the camera sees")?;
    // a material border is a forced cut
    let labels: Vec<u32> = if mesh.material.len() == nf { mesh.material.iter().map(|&m| m.max(0) as u32).collect() } else { Vec::new() };
    let x = s.stretch_allowed;
    let tree = Tree::build(
        &uvchart::Input {
            points: &mesh.points,
            faces: work.faces(),
            part_label: &labels,
            forced,
            seen_edge_px: (s.out_of_sight && !seen_edge_px.is_empty()).then_some(&seen_edge_px[..]),
            px_per_unit: 0.0,
            out_of_sight: s.out_of_sight && !seen_edge_px.is_empty(),
            hidden_l: uvchart::HIDDEN_L,
            build_stretch: uvchart::BUILD_STRETCH.max(x / 100.0),
        },
        stop,
    )?;
    halted(stop, "patches and the merge tree")?;
    let (uv, chart, rows) = work.flatten(&tree, x, None);
    halted(stop, "flatten")?;
    let (chart, uv, rows, back) = work.split_overlapping(&tree, chart, uv, rows, x);
    halted(stop, "charts that lie over themselves")?;
    if back > 0 {
        work.messages.push(format!("{back} chart{} lay over themselves and were redone at a lower Stretch allowed.", if back == 1 { "" } else { "s" }));
    }
    let (uv, rows, fixed) = work.redo_stretched(&chart, uv, rows, x);
    if fixed > 0 {
        work.messages.push(format!("{fixed} small chart{} laid out again with less stretch.", if fixed == 1 { "" } else { "s" }));
    }
    halted(stop, "small charts laid out again")?;
    let (chart, uv, rows) = work.attach_small(chart, uv, rows);
    halted(stop, "small charts joined")?;
    let mut out = work.layout(chart, uv, rows, &area, seen_face, seen_edge_px)?;
    halted(stop, "boxes on the page")?;
    work.nest(&mut out, 0);
    halted(stop, "outlines on the page")?;
    Ok(out)
}

/// Keep going for the page: the outline packing once more with more effort (more angles, more charts turned by any
/// angle, one more placement order) and a finer search. Never worse than before; false when the pass gained nothing
/// or there is no more effort to add, which is when to stop.
pub fn keep_going(mesh: &Mesh, layout: &mut Layout, s: &Settings, stop: &AtomicBool) -> bool {
    if layout.effort >= uvpack::MAX_EFFORT {
        return false;
    }
    // short of memory: the pass ends early with the best page it reached, and that is the end of Keep going
    crate::mem::guarded(stop, "Keep going", |stop| Ok(Work::new(&mesh.points, &mesh.indptr, &mesh.flat, s, stop).nest(layout, layout.effort + 1))).unwrap_or(false)
}

/// New page layout: the islands `mesh` already has, packed again (turned, scaled by what the camera sees, whole
/// texels, the gap).
pub fn repack(mesh: &Mesh, s: &Settings, stop: &AtomicBool) -> Result<Layout, String> {
    crate::mem::guarded(stop, "New page layout", |stop| repack_stages(mesh, s, stop))
}

fn repack_stages(mesh: &Mesh, s: &Settings, stop: &AtomicBool) -> Result<Layout, String> {
    let area = face_areas(mesh)?;
    if mesh.uv.len() != mesh.flat.len() {
        return Err("New page layout needs a model with UVs.".into());
    }
    let mut work = Work::new(&mesh.points, &mesh.indptr, &mesh.flat, s, stop);
    let (seen_face, seen_edge_px) = sight(mesh, &Settings { out_of_sight: false, ..s.clone() }, stop, &mut work.messages);
    // islands: faces joined through the edges where their UVs agree
    let (shared, _) = work.shared();
    let mut dsu: Vec<usize> = (0..area.len()).collect();
    fn find(d: &mut [usize], mut i: usize) -> usize {
        while d[i] != i {
            d[i] = d[d[i]];
            i = d[i];
        }
        i
    }
    let apart = |a: usize, b: usize| (mesh.uv[a][0] - mesh.uv[b][0]).abs().max((mesh.uv[a][1] - mesh.uv[b][1]).abs()) > 1e-6;
    for e in &shared {
        if !apart(e.a, e.b0) && !apart(work.next(e.a), e.b1) {
            let (a, b) = (find(&mut dsu, work.corner_face[e.a]), find(&mut dsu, work.corner_face[e.b0]));
            dsu[a.max(b)] = a.min(b);
        }
    }
    let mut chart: Vec<i64> = (0..area.len()).map(|f| find(&mut dsu, f) as i64).collect();
    let charts = renumber(&mut chart).len();
    let uv = mesh.uv.iter().flatten().copied().collect();
    let mut out = work.layout(chart, uv, vec![0; charts], &area, seen_face, seen_edge_px)?;
    halted(stop, "boxes on the page")?;
    work.nest(&mut out, 0);
    halted(stop, "outlines on the page")?;
    Ok(out)
}

/// The add-on's UV verdict (`triadq/uvscore.py`, `uv_verdict`): 0 good, 1 check, 2 bad, with the reason in words.
pub struct Verdict {
    pub level: u8,
    pub title: String,
    pub keep: bool, // the source's UVs were kept (else: New UVs)
    pub numbers: Vec<(&'static str, f64)>,
}

impl Verdict {
    pub fn get(&self, name: &str) -> f64 {
        self.numbers.iter().find(|n| n.0 == name).map_or(f64::NAN, |n| n.1)
    }

    /// One line for the log and the result box.
    pub fn text(&self) -> String {
        let common = format!("{} flipped, {:.2}% of texels used twice, stretch {:.2}x (worst 1%: {:.2}x)", self.get("flipped_faces"), self.get("overlap_pct"), self.get("stretch_med"), self.get("stretch_worst1"));
        if self.keep {
            format!("UVs: {}. {} faces across a seam ({:.1}%), texture drift {:.1} px, {common}", self.title, self.get("straddle_faces"), self.get("straddle_pct"), self.get("drift_p99"))
        } else {
            format!("UVs: {}. {:.0}% of the page used, {} islands, {common}", self.title, self.get("space_used_pct"), self.get("islands"))
        }
    }
}

/// 0 good, 1 check, 2 bad for one number; NaN is no problem.
fn rule(value: f64, good: f64, check: f64, higher_is_worse: bool) -> u8 {
    if value.is_nan() {
        0
    } else if higher_is_worse {
        if value <= good { 0 } else if value <= check { 1 } else { 2 }
    } else if value >= good {
        0
    } else if value >= check {
        1
    } else {
        2
    }
}

/// Check the UVs `mesh` has. `source`: the model whose UVs were kept (then faces across seams and texture drift count,
/// and stretch is judged against the source's own); None for New UVs, where `layout` adds what the camera saw.
pub fn check(mesh: &Mesh, source: Option<&Mesh>, layout: Option<&Layout>, texture_px: usize) -> Option<Verdict> {
    use crate::uvscore;
    let never = AtomicBool::new(false);
    let flat = |m: &Mesh| m.uv.iter().flatten().copied().collect::<Vec<f64>>();
    let scored = |m: &Mesh, uv: &[f64]| -> Option<Vec<f64>> {
        let it = uvscore::Mesh { points: &m.points, faces: Faces { indptr: &m.indptr, flat: &m.flat }, uv, material: &m.material };
        uvscore::check(&it, None, &uvscore::Extras::default(), texture_px as f64, &never).map(|o| o.numbers)
    };
    let uv = flat(mesh);
    // New UVs put every material on one page, so the page is judged as one; kept UVs have a page per material
    let material: &[i64] = if source.is_some() { &mesh.material } else { &[] };
    let res = uvscore::Mesh { points: &mesh.points, faces: Faces { indptr: &mesh.indptr, flat: &mesh.flat }, uv: &uv, material };
    let src_uv = source.map(flat);
    let src = source.zip(src_uv.as_ref()).map(|(m, uv)| uvscore::Mesh { points: &m.points, faces: Faces { indptr: &m.indptr, flat: &m.flat }, uv, material: &m.material });
    let extras = layout.map_or_else(uvscore::Extras::default, |l| uvscore::Extras { seen_face: &l.seen_face, seen_edge_px: &l.seen_edge_px, col: &l.col, row: &l.row, on_chart: &l.on_chart, density: &l.density, ..Default::default() });
    let numbers = uvscore::check(&res, src.as_ref(), &extras, texture_px as f64, &never)?.numbers;
    let base = source.zip(src_uv.as_ref()).and_then(|(m, uv)| scored(m, uv));
    let at = |name: &str| uvscore::NAMES.iter().position(|x| *x == name).unwrap();
    let n = |name: &str| numbers[at(name)];
    let s = |name: &str| base.as_ref().map_or(f64::NAN, |b| b[at(name)]);
    let keep = source.is_some();
    let mut found: Vec<(u8, String, bool)> = Vec::new(); // (severity, words, only out of sight)
    let mut add = |sev: u8, words: String, unseen: bool| {
        if sev > 0 {
            found.push((sev, words, unseen));
        }
    };
    if keep {
        add(rule(n("straddle_pct"), 3.0, 10.0, true), format!("{:.1}% of faces cross a seam", n("straddle_pct")), false);
        add(rule(n("drift_p99"), 2.0, 8.0, true), format!("texture drifts {:.1} px", n("drift_p99")), false);
    }
    let faces = n("faces").max(1.0);
    let (per_seen, per_all) = (1000.0 * n("flipped_seen_faces") / faces, 1000.0 * n("flipped_faces") / faces);
    let flip_base = if keep && !s("faces").is_nan() { 1000.0 * s("flipped_seen_faces").max(0.0) / s("faces").max(1.0) } else { 0.0 };
    if per_seen > flip_base {
        add(if per_seen <= 1.0 { 1 } else { 2 }, format!("{} flipped faces in sight", n("flipped_seen_faces")), false);
    } else if per_all > flip_base {
        add(1, format!("{} flipped faces out of sight", n("flipped_faces")), true);
    }
    let over_base = if keep && !s("overlap_pct").is_nan() { s("overlap_pct") } else { 0.0 };
    if n("overlap_pct") > over_base {
        add(if n("overlap_pct") <= 0.5 { 1 } else { 2 }, format!("{:.2}% of texels used twice", n("overlap_pct")), false);
    }
    for (key, label, good, check, delta) in [("stretch_med", "median stretch", 1.10, 1.30, 0.10), ("stretch_worst1", "worst 1% stretch", 1.6, 2.5, 0.5)] {
        let (good, check) = if keep && !s(key).is_nan() { (s(key) + delta, f64::max(check, s(key) + delta)) } else { (good, check) };
        let sev = rule(n(key), good, check, true);
        if key == "stretch_worst1" && sev == 2 && rule(n("stretch_worst1_seen"), good, check, true) < sev {
            add(1, format!("{label} {:.2}x out of sight", n(key)), true);
        } else {
            add(sev, format!("{label} {:.2}x", n(key)), false);
        }
    }
    if !keep {
        add(rule(n("space_used_pct"), 50.0, 40.0, false), format!("only {:.0}% of the page used", n("space_used_pct")), false);
        add(rule(n("seams_in_sight"), 0.65, 0.80, true), format!("{:.0}% of seams in sight", 100.0 * n("seams_in_sight")), false);
        add(rule(n("straight_rows_pct"), 85.0, 60.0, false), format!("only {:.0}% of rows straight", n("straight_rows_pct")), false);
    }
    let (spread_good, spread_check) = if keep && !s("pixel_spread").is_nan() { (s("pixel_spread") + 0.5, f64::max(2.5, s("pixel_spread") + 0.5)) } else { (1.5, 2.5) };
    add(rule(n("pixel_spread"), spread_good, spread_check, true), format!("pixel size varies {:.1}x", n("pixel_spread")), false);
    let (mut level, mut words) = (0, String::new());
    for (sev, text, unseen) in found {
        let sev = if unseen { sev.min(1) } else { sev };
        if sev > level || (sev == level && words.is_empty()) {
            (level, words) = (sev, text);
        }
    }
    let title = match level {
        0 if keep => "Good: UVs kept".to_string(),
        0 => "Good for baking".to_string(),
        1 => format!("Check: {words}"),
        _ => format!("Bad: {words}"),
    };
    Some(Verdict { level, title, keep, numbers: uvscore::NAMES.iter().copied().zip(numbers).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uvscore;

    #[test]
    fn thousands_of_islands_still_fill_the_page() {
        let mut mesh = Mesh { indptr: vec![0], materials: vec!["m".into()], ..Default::default() };
        for k in 0..3000i64 {
            let (x, y) = ((k % 60) as f64 * 1.5, (k / 60) as f64 * 1.5);
            mesh.points.extend([x, y, 0.0, x + 1.0, y, 0.0, x + 1.0, y + 1.0, 0.0, x, y + 1.0, 0.0]);
            mesh.flat.extend([0, 1, 2, 3].map(|c| 4 * k + c));
            mesh.indptr.push(4 * k + 4);
            mesh.material.push(0);
        }
        let done = new_uvs(&mesh, &[], &Settings { texture_px: 2048, ..Settings::default() }, &AtomicBool::new(false)).unwrap();
        let cover: f64 = done.uv.chunks_exact(4).map(crate::uv::uv_area).sum();
        assert_eq!(done.charts, 3000);
        assert!(cover >= MIN_FILL, "{cover}");
        assert!(done.messages.iter().any(|m| m.contains("the gap was made")), "{:?}", done.messages);
    }

    /// A cube of n x n quads per side, welded.
    fn cube(n: usize) -> Mesh {
        let mut ids: HashMap<[i64; 3], i64> = HashMap::new();
        let mut mesh = Mesh::default();
        let mut vertex = |p: [i64; 3], mesh: &mut Mesh| {
            let next = ids.len() as i64;
            *ids.entry(p).or_insert_with(|| {
                mesh.points.extend(p.iter().map(|&x| x as f64 / n as f64));
                next
            })
        };
        mesh.indptr.push(0);
        let n = n as i64;
        for axis in 0..3 {
            for side in [0, n] {
                for i in 0..n {
                    for j in 0..n {
                        let at = |a: i64, b: i64| {
                            let mut p = [0; 3];
                            p[axis] = side;
                            p[(axis + 1) % 3] = a;
                            p[(axis + 2) % 3] = b;
                            p
                        };
                        let mut quad = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                        if side == 0 {
                            quad.reverse();
                        }
                        for p in quad {
                            let v = vertex(p, &mut mesh);
                            mesh.flat.push(v);
                        }
                        mesh.indptr.push(mesh.flat.len() as i64);
                        mesh.material.push(0);
                    }
                }
            }
        }
        mesh.materials.push("m".into());
        mesh
    }

    fn numbers(mesh: &Mesh, layout: &Layout) -> HashMap<&'static str, f64> {
        let uv: Vec<f64> = layout.uv.iter().flatten().copied().collect();
        let scored = uvscore::Mesh { points: &mesh.points, faces: Faces { indptr: &mesh.indptr, flat: &mesh.flat }, uv: &uv, material: &mesh.material };
        let out = uvscore::check(&scored, None, &uvscore::Extras::default(), TEXTURE_PX as f64, &AtomicBool::new(false)).unwrap();
        uvscore::NAMES.iter().copied().zip(out.numbers).collect()
    }

    #[test]
    fn a_cube_unwraps_without_overlaps_or_flips() {
        let mesh = cube(6);
        let stop = AtomicBool::new(false);
        let s = Settings::default();
        let mut layout = new_uvs(&mesh, &[], &s, &stop).unwrap();
        assert_eq!(layout.uv.len(), mesh.flat.len());
        assert!(layout.uv.iter().flatten().all(|&x| (0.0..=1.0).contains(&x)), "UVs leave the page");
        let got = numbers(&mesh, &layout);
        assert_eq!(got["overlap_pct"], 0.0);
        assert_eq!(got["flipped_faces"], 0.0);
        // one cross-shaped island is the fewest cuts, and a cross covers 6 of the 16 squares of a square page
        assert!(got["space_used_pct"] > 30.0, "space used {}", got["space_used_pct"]);
        assert!(layout.charts <= 6, "{} charts for a cube", layout.charts);
        // Keep going never makes the page worse and ends by itself
        let before = layout.scale;
        let mut passes = 0;
        while keep_going(&mesh, &mut layout, &s, &stop) {
            passes += 1;
        }
        assert!(layout.scale >= before && passes <= uvpack::MAX_EFFORT);
        assert_eq!(numbers(&mesh, &layout)["overlap_pct"], 0.0);
    }

    #[test]
    fn new_page_layout_keeps_the_islands() {
        let mut mesh = cube(4);
        let stop = AtomicBool::new(false);
        let first = new_uvs(&mesh, &[], &Settings::default(), &stop).unwrap();
        mesh.uv = first.uv.clone();
        let again = repack(&mesh, &Settings { texture_px: 2048, ..Settings::default() }, &stop).unwrap();
        assert_eq!(again.charts, first.charts);
        let got = numbers(&mesh, &again);
        assert_eq!((got["overlap_pct"], got["flipped_faces"]), (0.0, 0.0));
    }
}
