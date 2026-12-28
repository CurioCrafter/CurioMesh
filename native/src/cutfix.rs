// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Cuts a triangle mesh into clean surfaces, for what comes after `gaps` and wants no edge with three or more faces
//! (quad pairing, strict files). After Gueziec, Taubin, Lazarus and Horn, "Cutting and Stitching: Converting Sets of
//! Polygons to Manifold Surfaces": cut at every such edge, then stitch what belongs together. Here two faces are
//! stitched when there is nothing but inside between them, so solids that touch along an edge come apart whole.

use super::{cross, dot, sub};

/// (points, triangles) with every edge on at most two triangles and no surfaces meeting in just a point. Only a point
/// that is cut is repeated, at the end, so a clean mesh comes back as it was. Where a surface touches itself along one
/// edge and goes on round both ends of it, no cut can part the two: one of them gets a point in the middle of that edge,
/// and its triangles there are halved.
pub fn sheets(points: &[f64], tris: &[i64]) -> (Vec<f64>, Vec<i64>) {
    let at = |v: i64| [points[3 * v as usize], points[3 * v as usize + 1], points[3 * v as usize + 2]];
    let next = |h: usize| if h % 3 == 2 { h - 2 } else { h + 1 };
    // (low point, high point, corner the edge starts at): an edge runs from its corner to the next one.
    let mut edges: Vec<(i64, i64, usize)> = (0..tris.len()).map(|h| (tris[h].min(tris[next(h)]), tris[h].max(tris[next(h)]), h)).collect();
    crate::topo::sort(&mut edges);
    let mut same = crate::topo::Dsu::new(tris.len()); // corners that stay one point
    let mut strands: Vec<(usize, usize)> = Vec::new(); // at the crowded edges: two stitched faces, or one twice
    for edge in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
        if let [(low, _, h), (_, _, g)] = *edge {
            // An ordinary edge, also where the two faces are wound against each other.
            for corner in [h, next(h)] {
                same.union(corner as u32, if (tris[corner] == low) == (tris[g] == low) { g } else { next(g) } as u32);
            }
            continue;
        }
        let (a, along) = (at(edge[0].0), sub(at(edge[0].1), at(edge[0].0)));
        let mut faces: Vec<(f64, bool, usize)> = edge.iter().map(|&(low, _, h)| (0.0, tris[h] == low, h)).collect();
        if faces.len() > 2 {
            // By angle round the edge. From a face that runs it backwards, inside lies ahead; from a forward one, behind.
            let thin = (0..3).min_by(|&i, &j| along[i].abs().total_cmp(&along[j].abs())).unwrap();
            let mut axis = [0.0; 3];
            axis[thin] = 1.0;
            let x = cross(along, axis);
            let y = cross(along, x); // longer than x by |along|
            let length = dot(along, along).sqrt();
            for f in &mut faces {
                let out = sub(at(tris[next(next(f.2))]), a);
                f.0 = dot(out, y).atan2(dot(out, x) * length);
            }
            faces.sort_unstable_by(|f, g| f.0.total_cmp(&g.0).then((f.1, f.2).cmp(&(g.1, g.2))));
        }
        let mut open: Vec<usize> = Vec::new();
        let mut done = vec![false; faces.len()];
        for _ in 0..2 { // twice round, for a wedge across the place the angles start
            for (i, &(_, forward, h)) in faces.iter().enumerate() {
                if done[i] {
                    continue;
                }
                if !forward {
                    if !open.contains(&i) {
                        open.push(i);
                    }
                } else if let Some(j) = open.pop() {
                    (done[i], done[j]) = (true, true);
                    let g = faces[j].2;
                    same.union(h as u32, next(g) as u32);
                    same.union(next(h) as u32, g as u32);
                    strands.push((h, g));
                }
            }
        }
        strands.extend(faces.iter().zip(done).filter(|(_, done)| !done).map(|(f, _)| (f.2, f.2)));
    }
    let (mut out, mut flat) = (points.to_vec(), Vec::with_capacity(tris.len()));
    let mut first = vec![u32::MAX; points.len() / 3]; // the group of corners that keeps each point
    let mut number = vec![-1i64; tris.len()];
    for (h, &v) in tris.iter().enumerate() {
        let group = same.find(h as u32) as usize;
        if number[group] < 0 {
            number[group] = if first[v as usize] == u32::MAX {
                first[v as usize] = group as u32;
                v
            } else {
                out.extend(at(v));
                out.len() as i64 / 3 - 1
            };
        }
        flat.push(number[group]);
    }
    let mut taken = std::collections::HashSet::new();
    let mut middle = vec![-1i64; tris.len()]; // the point put in the edge that starts at each corner
    for (h, g) in strands {
        let (a, b) = (flat[h], flat[next(h)]);
        if !taken.insert((a.min(b), a.max(b))) {
            (middle[h], middle[g]) = (out.len() as i64 / 3, out.len() as i64 / 3);
            out.extend((0..3).map(|k| (points[3 * tris[h] as usize + k] + points[3 * tris[next(h)] as usize + k]) * 0.5));
        }
    }
    if middle.iter().all(|&m| m < 0) {
        return (out, flat);
    }
    let mut split = Vec::with_capacity(flat.len() + 6);
    for t in (0..flat.len()).step_by(3) {
        let Some(from) = (t..t + 3).find(|&h| middle[h] >= 0) else {
            split.extend_from_slice(&flat[t..t + 3]);
            continue;
        };
        let round = [from, next(from), next(next(from))]; // a fan from the first middle
        let rim: Vec<i64> = (0..3).flat_map(|k| [middle[round[k]], flat[round[(k + 1) % 3]]]).skip(1).filter(|&v| v >= 0).collect();
        rim.windows(2).for_each(|w| split.extend([middle[from], w[0], w[1]]));
    }
    (out, split)
}
