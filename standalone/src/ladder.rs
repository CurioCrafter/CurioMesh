// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Quad Size: whole results at several Detail values (a ladder), so an app can offer a slider from small quads to big
//! ones. A port of the add-on's `triadq/ladder.py` (`FACTORS`, `details`, `useful`); here every rung shares one
//! reduction order and one set of source pictures (`retopo::Prepared`), so a rung costs only its own looks.

use crate::io::Mesh;
use crate::near;
use crate::retopo::{Outcome, Prepared};
use crate::settings::{self, Settings};
use std::path::{Path, PathBuf};

pub const FACTORS: [f64; 7] = [0.25, 0.4, 0.63, 1.0, 1.59, 2.52, 4.0]; // of the Detail asked for: smallest quads first
pub const LOWEST: f64 = 0.1;
pub const HIGHEST: f64 = 80.0;

/// One result on the ladder.
pub struct Rung {
    pub detail: f64,
    pub faces: usize,
    pub loss: f64,
    pub outcome: Outcome,
}

/// The Detail of every rung for `base`, smallest first, rounded so the same rung always has the same value.
pub fn details(base: f64) -> Vec<f64> {
    let mut out: Vec<f64> = FACTORS.iter().map(|f| ((base * f).clamp(LOWEST, HIGHEST) * 1000.0).round() / 1000.0).collect();
    out.dedup();
    out
}

/// The Detail halfway between each two neighbours of `details` (sorted), for a finer slider.
pub fn between(details: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = details.windows(2).map(|d| ((d[0] * d[1]).sqrt() * 1000.0).round() / 1000.0).filter(|d| !details.contains(d)).collect();
    out.dedup();
    out
}

/// Which results make a LOD set of `levels`: `first`, then each time the one nearest to half the faces of the one
/// before. `faces` goes from most to fewest. Fewer than asked when the sizes run out.
pub fn lods(faces: &[usize], first: usize, levels: usize) -> Vec<usize> {
    let mut out: Vec<usize> = (first < faces.len() && levels > 0).then_some(first).into_iter().collect();
    while let Some(&last) = out.last().filter(|_| out.len() < levels) {
        let miss = |i: usize| (faces[i].max(1) as f64 / (faces[last].max(1) as f64 / 2.0)).ln().abs();
        let Some(next) = (last + 1..faces.len()).filter(|&i| faces[i] < faces[last]).min_by(|&a, &b| miss(a).total_cmp(&miss(b))) else { break };
        out.push(next);
    }
    out
}

/// The files of a LOD set: `<stem>_LOD0.<ext>`, `<stem>_LOD1.<ext>`, ... in `dir`.
pub fn lod_paths(dir: &Path, stem: &str, levels: usize, settings: &Settings) -> Vec<PathBuf> {
    (0..levels).map(|n| dir.join(format!("{stem}_LOD{n}.{}", settings.export.format.ext()))).collect()
}

/// Write `meshes` (most faces first) as a LOD set. Returns each file with the faces in it.
pub fn save_lods(source: &Mesh, meshes: &[&Mesh], dir: &Path, stem: &str, settings: &Settings, log: &mut dyn FnMut(&str)) -> Result<Vec<(PathBuf, usize)>, String> {
    let mut out = Vec::new();
    for (path, mesh) in lod_paths(dir, stem, meshes.len(), settings).into_iter().zip(meshes) {
        crate::retopo::go_on()?;
        settings::write(source, mesh, &path, settings, log)?;
        out.push((path, settings.export.faces_in(mesh)));
    }
    Ok(out)
}

/// Indexes of the rungs worth showing: none that another rung beats on both faces and view change. A higher Detail can
/// land on more faces; leaving it out keeps the slider's face count going one way. Of two the same, the first.
pub fn useful(rungs: &[(usize, f64)]) -> Vec<usize> {
    (0..rungs.len()).filter(|&i| {
        let (f, c) = rungs[i];
        !rungs.iter().enumerate().any(|(j, &(f2, c2))| f2 <= f && c2 <= c && (f2 < f || c2 < c || j < i))
    }).collect()
}

/// Work out a rung for each of `details` (the Detail asked for first, then outward), calling `on_rung` as each is ready.
/// `reduce_to` in `settings` is ignored: each rung searches on its own Detail. Stopped (`near::stoppable`)
/// it ends after the rungs finished by then.
pub fn run(source: &Mesh, settings: &Settings, details: &[f64], mut on_rung: impl FnMut(Rung), mut log: impl FnMut(&str)) -> Result<(), String> {
    let work = settings::work_on(source, settings, &mut log);
    let prepared = Prepared::new(&work.mesh, settings.pixels, settings.gpu, settings.baked, settings.retopo().seams, &mut log)?;
    let mut order = details.to_vec();
    order.sort_by(|a, b| (a / settings.detail).ln().abs().total_cmp(&(b / settings.detail).ln().abs()));
    for detail in order {
        let mut one = settings.retopo_on(&work);
        (one.detail, one.reduce_to) = (detail, None);
        log(&format!("Quad size at detail {detail}%"));
        let out = match prepared.solve(&one, &mut log) {
            Err(_) if near::halted() => break,
            out => settings::finish(source, settings, &work, out?, &mut log),
        };
        if out.stopped {
            break; // not at its size yet
        }
        on_rung(Rung { detail, faces: out.mesh.faces(), loss: out.loss, outcome: out });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn details_and_useful() {
        assert_eq!(details(6.0), vec![1.5, 2.4, 3.78, 6.0, 9.54, 15.12, 24.0]);
        assert_eq!(details(0.2)[0], LOWEST);
        assert_eq!(between(&[1.0, 4.0, 9.0]), vec![2.0, 6.0]);
        assert_eq!(lods(&[8000, 5000, 3900, 2100, 900], 0, 3), vec![0, 2, 3]);
        assert_eq!(lods(&[8000, 5000], 1, 3), vec![1]);
        assert!(lods(&[], 0, 3).is_empty() && lods(&[5], 0, 0).is_empty());
        // The second rung has more faces and more change than the first: not worth a stop on the slider.
        assert_eq!(useful(&[(100, 2.0), (120, 3.0), (80, 4.0), (80, 4.0)]), vec![0, 2]);
    }
}
