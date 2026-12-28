// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Stopping jobs halfway, and LOD sets whose files hold what was promised.

use curiomesh::settings::{self, Settings};
use curiomesh::{batch, io, ladder, near, retopo};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// A bumpy ball of about 2 x n x n triangles.
fn ball(n: usize) -> io::Mesh {
    let mut m = io::Mesh { indptr: vec![0], materials: vec!["m".into()], ..Default::default() };
    for i in 0..=n {
        for j in 0..n {
            let (t, p) = (std::f64::consts::PI * (i as f64 + 0.01) / (n as f64 + 0.02), std::f64::consts::TAU * j as f64 / n as f64);
            let d = [t.sin() * p.cos(), t.cos(), t.sin() * p.sin()];
            let r = 1.0 + 0.08 * (7.0 * d[0] + 3.0 * d[1]).sin() + 0.03 * (19.0 * d[2] - 11.0 * d[1]).sin();
            m.points.extend(d.map(|x| x * r));
        }
    }
    let id = |i: usize, j: usize| (i * n + j % n) as i64;
    for i in 0..n {
        for j in 0..n {
            for t in [[id(i, j), id(i, j + 1), id(i + 1, j + 1)], [id(i, j), id(i + 1, j + 1), id(i + 1, j)]] {
                m.flat.extend(t);
                m.indptr.push(m.flat.len() as i64);
                m.material.push(0);
            }
        }
    }
    m
}

fn quiet() -> Settings {
    Settings { gpu: false, pixels: 96, tidy: 0.5, ..Settings::default() }
}

fn valid(m: &io::Mesh) {
    assert!(m.faces() > 0 && m.points.iter().all(|x| x.is_finite()));
    for f in 0..m.faces() {
        let mut face = m.face(f).to_vec();
        assert!(face.iter().all(|&v| v >= 0 && (v as usize) < m.points.len() / 3));
        let corners = face.len();
        face.sort_unstable();
        face.dedup();
        assert!(corners >= 3 && face.len() == corners, "face {f}");
    }
}

/// Runs `job` with a flag set after `wait`; its answer, whether the flag was set in time, and how long it took to end.
fn stopped_after<T>(wait: Duration, job: impl FnOnce() -> T) -> (T, bool, Duration) {
    let flag = Arc::new(AtomicBool::new(false));
    let (set, started) = (flag.clone(), Instant::now());
    std::thread::spawn(move || {
        std::thread::sleep(wait);
        set.store(true, Ordering::Relaxed);
    });
    let out = near::stoppable(&flag, job);
    let cut = flag.load(Ordering::Relaxed);
    (out, cut, started.elapsed().saturating_sub(wait))
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("curiomesh_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn stopped_halfway_keeps_a_valid_mesh() {
    let source = ball(120);
    let started = Instant::now();
    let whole = settings::run(&source, &quiet(), |_| {}).unwrap();
    let length = started.elapsed();
    assert!(!whole.stopped);
    let (mut kept, mut none) = (0, 0);
    for k in 1..12 {
        let (out, cut, late) = stopped_after(length * k / 12, || settings::run(&source, &quiet(), |_| {}));
        assert!(late < Duration::from_secs(if std::env::var_os("CI").is_some() { 6 } else { 1 }), "{late:?} at {k}/12");
        match out {
            Ok(out) => {
                valid(&out.mesh);
                assert!(cut || !out.stopped);
                kept += out.stopped as usize;
            }
            Err(e) => {
                assert_eq!(e, retopo::STOPPED);
                none += 1;
            }
        }
    }
    assert!(kept > 0, "no stop came late enough to have a result ({none} without one)");
    // another job right after isn't touched by the last one's stop, and gives the same mesh again
    let again = settings::run(&source, &quiet(), |_| {}).unwrap();
    assert_eq!((again.mesh.points, again.mesh.flat), (whole.mesh.points, whole.mesh.flat));
}

#[test]
fn stop_before_start_and_empty_input() {
    let flag = Arc::new(AtomicBool::new(true));
    let out = near::stoppable(&flag, || settings::run(&ball(20), &quiet(), |_| {}));
    assert_eq!(out.err().as_deref(), Some(retopo::STOPPED));
    let empty = io::Mesh { indptr: vec![0], ..Default::default() };
    // nothing in, nothing out: no panic and no made-up faces (the readers refuse such a file before it gets here)
    assert!(settings::run(&empty, &quiet(), |_| {}).map_or(0, |out| out.mesh.faces()) == 0);
    ladder::run(&empty, &quiet(), &[6.0], |r| assert_eq!(r.faces, 0), |_| {}).ok();
    assert!(ladder::save_lods(&empty, &[], &std::env::temp_dir(), "none", &quiet(), &mut |_| {}).unwrap().is_empty());
    let dir = folder("none");
    assert!(batch::run(&[], &quiet(), &dir, 1, &|_| {}, &flag).unwrap().is_empty());
}

#[test]
fn a_stopped_batch_saves_the_best_so_far() {
    let dir = folder("batch");
    let inputs: Vec<PathBuf> = (0..3).map(|k| dir.join(format!("ball{k}.obj"))).collect();
    for p in &inputs {
        io::write_obj(&ball(120), p).unwrap();
    }
    // stop once the first model has had a look at a size
    let cancel = Arc::new(AtomicBool::new(false));
    let looks = std::sync::atomic::AtomicUsize::new(0);
    let on = |p: batch::Progress| {
        if let batch::Progress::Line { line, .. } = p {
            if line.contains('%') && looks.fetch_add(1, Ordering::Relaxed) == 1 {
                cancel.store(true, Ordering::Relaxed);
            }
        }
    };
    let reports = batch::run(&inputs, &quiet(), &dir.join("out"), 1, &on, &cancel).unwrap();
    assert_eq!(reports[0].status, batch::Status::Stopped);
    let saved = io::read(&reports[0].output).unwrap();
    valid(&saved);
    assert_eq!(saved.faces(), reports[0].faces);
    for r in &reports[1..] {
        assert_eq!(r.status, batch::Status::Cancelled);
        assert!(!r.output.exists());
    }
    // stopped before it starts: nothing is written
    let none = batch::run(&inputs, &quiet(), &dir.join("none"), 1, &|_| {}, &cancel).unwrap();
    assert!(none.iter().all(|r| r.status == batch::Status::Cancelled && !r.output.exists()));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn lod_files_hold_the_counts_shown() {
    let (source, dir) = (ball(60), folder("lods"));
    let mut rungs = Vec::new();
    ladder::run(&source, &quiet(), &ladder::details(6.0), |r| rungs.push(r), |_| {}).unwrap();
    let mut all: Vec<&io::Mesh> = rungs.iter().map(|r| &r.outcome.mesh).collect();
    all.sort_by_key(|m| std::cmp::Reverse(m.faces()));
    let picked = ladder::lods(&all.iter().map(|m| m.faces()).collect::<Vec<_>>(), 0, 3);
    let meshes: Vec<&io::Mesh> = picked.iter().map(|&i| all[i]).collect();
    assert_eq!(meshes.len(), 3);
    for format in [curiomesh::export::Format::Obj, curiomesh::export::Format::Glb] {
        let mut s = quiet();
        s.export.format = format;
        let files = ladder::save_lods(&source, &meshes, &dir, "ball", &s, &mut |_| {}).unwrap();
        for (n, (path, faces)) in files.iter().enumerate() {
            assert!(path.file_stem().unwrap().to_str().unwrap().ends_with(&format!("_LOD{n}")));
            assert_eq!(io::read(path).unwrap().faces(), *faces, "{}", path.display());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
