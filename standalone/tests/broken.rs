// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Broken files, each broken in one known way (the add-on's `tests/broken_meshes.py`): every one gives a sound result or
//! a refusal in words, never a crash, a hang or more faces than it had.

use curiomesh::io::{self, Mesh};
use curiomesh::settings::{self, Settings};
use curiomesh::{export, issues, lighter};
use std::path::{Path, PathBuf};
use std::time::Instant;

type Shape = (Vec<[f64; 3]>, Vec<Vec<usize>>);

/// The same numbers every run.
struct Dice(u64);
impl Dice {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn some(&mut self, n: usize, share: f64) -> Vec<usize> {
        (0..((share * n as f64) as usize).max(1)).map(|_| (self.next() * n as f64) as usize).collect()
    }
}

/// Rows of points joined into quads, closed round when `wrap`.
fn sheet(rows: usize, columns: usize, wrap: bool, at: impl Fn(f64, f64) -> [f64; 3]) -> Shape {
    let points = (0..rows * columns).map(|i| at((i / columns) as f64, (i % columns) as f64)).collect();
    let across = if wrap { columns } else { columns - 1 };
    let faces = (0..rows - 1).flat_map(|r| (0..across).map(move |c| vec![r * columns + c, r * columns + (c + 1) % columns, (r + 1) * columns + (c + 1) % columns, (r + 1) * columns + c])).collect();
    (points, faces)
}

fn shapes() -> Vec<(&'static str, Shape)> {
    let tau = std::f64::consts::TAU;
    let turn = move |c: f64, n: f64| (tau * c / n).sin_cos();
    let bits = |v: usize| [(v >> 2) as f64, (v >> 1 & 1) as f64, (v & 1) as f64];
    let boxy = ((0..8).map(bits).collect(), [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]].map(Vec::from).to_vec());
    let (mut ball, mut faces) = sheet(9, 16, true, |r, c| { let (s, k) = turn(c, 16.0); let (a, b) = (tau / 2.0 * (r + 1.0) / 10.0).sin_cos(); [a * k, a * s, b] });
    faces.extend((0..16).flat_map(|c| [vec![144, (c + 1) % 16, c], vec![145, 128 + c, 128 + (c + 1) % 16]]));
    ball.extend([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]);
    vec![
        ("grid", sheet(12, 12, false, |r, c| [c, r, 0.3 * (c * 0.9).sin() * (r * 0.7).cos()])),
        ("ball", (ball, faces)),
        ("box", boxy),
        ("tube", sheet(20, 12, true, |r, c| { let (s, k) = turn(c, 12.0); [k, s, r * 0.4] })),
    ]
}

fn faults() -> Vec<(&'static str, fn(&mut Dice, &mut Shape))> {
    fn scaled(s: &mut Shape, by: [f64; 3], plus: [f64; 3]) {
        s.0.iter_mut().for_each(|p| (0..3).for_each(|k| p[k] = p[k] * by[k] + plus[k]));
    }
    vec![
        ("sound", |_, _| {}),
        ("doubled", |d, s| for k in d.some(s.1.len(), 0.1) { s.1.push(s.1[k].clone()) }),
        ("all doubled", |_, s| s.1.extend_from_within(..)),
        ("doubled flipped", |d, s| for k in d.some(s.1.len(), 0.1) { s.1.push(s.1[k].iter().rev().copied().collect()) }),
        ("zero area", |d, s| for k in d.some(s.1.len(), 0.08) { let f = &s.1[k]; let (a, c) = (s.0[f[0]], f[2]); s.0[c] = a }),
        ("corners on a line", |d, s| for k in d.some(s.1.len(), 0.08) { let f = &s.1[k]; let (a, b) = (s.0[f[0]], s.0[f[1]]); s.0[f[2]] = [0, 1, 2].map(|k| (a[k] + b[k]) / 2.0) }),
        ("repeated corner", |d, s| for k in d.some(s.1.len(), 0.05) { let v = s.1[k][0]; s.1[k][1] = v }),
        ("corner twice across", |d, s| for k in d.some(s.1.len(), 0.05) { let v = s.1[k][0]; s.1[k][2] = v }),
        ("fins", |d, s| for k in d.some(s.1.len(), 0.06) {
            let (a, b) = (s.1[k][0], s.1[k][1]);
            s.0.extend([[d.next(), d.next(), 2.0], [d.next(), 2.0, d.next()]]);
            let n = s.0.len();
            s.1.extend([vec![a, b, n - 2], vec![b, a, n - 1]]);
        }),
        ("loose points", |d, s| for _ in 0..9 { s.0.push([50.0 * d.next(), -9.0, 50.0 * d.next()]) }),
        ("loose bad point", |_, s| s.0.push([f64::NAN; 3])),
        ("flipped", |d, s| for k in d.some(s.1.len(), 0.3) { s.1[k].reverse() }),
        ("two on top", |_, s| { let n = s.0.len(); s.0.extend_from_within(..); let more: Vec<_> = s.1.iter().map(|f| f.iter().map(|v| v + n).collect()).collect(); s.1.extend::<Vec<Vec<usize>>>(more) }),
        ("touching shells", |_, s| { let n = s.0.len(); let more: Vec<_> = s.0.iter().map(|p| [p[0] - s.0[0][0] + s.0[n - 1][0], p[1] - s.0[0][1] + s.0[n - 1][1], p[2] - s.0[0][2] + s.0[n - 1][2]]).collect(); s.0.extend(more); let more: Vec<_> = s.1.iter().map(|f| f.iter().map(|v| v + n).collect()).collect(); s.1.extend::<Vec<Vec<usize>>>(more) }),
        ("unwelded", |_, s| { let points = s.1.iter().flatten().map(|&v| s.0[v]).collect(); let mut n = 0; s.1.iter_mut().flatten().for_each(|v| { *v = n; n += 1 }); s.0 = points }),
        ("holes", |d, s| { let mut n = 0; s.1.retain(|_| { n += 1; n == 1 || d.next() > 0.25 }) }),
        ("star of 22 corners", |_, s| { let n = s.0.len(); s.0.extend((0..22).map(|k| { let (a, b) = (0.2856 * k as f64).sin_cos(); let r = 1.0 + 0.6 * (k % 2) as f64; [r * b + 9.0, r * a, 0.0] })); s.1.push((n..n + 22).collect()) }),
        ("noise", |d, s| s.0.iter_mut().flatten().for_each(|x| *x += d.next() - 0.5)),
        ("flattened", |_, s| scaled(s, [1.0, 1.0, 0.0], [0.0; 3])),
        ("one line", |_, s| scaled(s, [1.0, 0.0, 0.0], [0.0; 3])),
        ("one point", |_, s| scaled(s, [0.0; 3], [3.0; 3])),
        ("long and thin", |_, s| scaled(s, [1e4, 1.0, 1e-2], [0.0; 3])),
        ("tiny", |_, s| scaled(s, [1e-6; 3], [0.0; 3])),
        ("huge", |_, s| scaled(s, [1e6; 3], [0.0; 3])),
        ("far away", |_, s| scaled(s, [1.0; 3], [1e6, -2e6, 5e5])),
        ("random faces", |d, s| { let n = s.0.len(); s.1 = (0..30).map(|_| d.some(n, 0.0).into_iter().chain((0..3).map(|_| (d.next() * n as f64) as usize)).collect()).collect() }),
        ("not a number", |_, s| { let v = s.1[s.1.len() / 2][0]; s.0[v] = [f64::NAN; 3] }),
        ("endless", |_, s| { let v = s.1[0][0]; s.0[v][1] = f64::INFINITY }),
        ("all not a number", |_, s| s.0.iter_mut().for_each(|p| p[0] = f64::NAN)),
        ("no faces", |_, s| s.1.clear()),
        ("nothing", |_, s| { s.0.clear(); s.1.clear() }),
        ("one face", |_, s| s.1.truncate(1)),
        ("one face twice", |_, s| { s.1.truncate(1); s.1.push(s.1[0].clone()) }),
        ("one face and its back", |_, s| { s.1.truncate(1); s.1.push(s.1[0].iter().rev().copied().collect()) }),
        ("a corner that isn't there", |_, s| s.1.push(vec![0, 1, 1_000_000])),
    ]
}

/// Written by hand, so the breakage reaches the reader as it is.
fn ply(shape: &Shape, path: &Path) {
    let mut text = format!("ply\nformat ascii 1.0\nelement vertex {}\nproperty double x\nproperty double y\nproperty double z\nelement face {}\nproperty list uchar int vertex_indices\nend_header\n", shape.0.len(), shape.1.len());
    shape.0.iter().for_each(|p| text += &format!("{:?} {:?} {:?}\n", p[0], p[1], p[2]));
    shape.1.iter().for_each(|f| text += &format!("{} {}\n", f.len(), f.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(" ")));
    std::fs::write(path, text).unwrap();
}

fn sound(name: &str, m: &Mesh) {
    assert!(m.faces() > 0 && m.points.iter().all(|x| x.is_finite()), "{name}");
    assert!(m.material.len() == m.faces() && m.flat.iter().all(|&v| v >= 0 && (v as usize) < m.points.len() / 3), "{name}");
    for f in 0..m.faces() {
        let mut face = m.face(f).to_vec();
        face.sort_unstable();
        face.dedup();
        assert!(face.len() > 2 && face.len() == m.face(f).len(), "{name}: face {f}");
    }
}

/// A refusal is a sentence about the model, not about the program.
fn worded(name: &str, e: &str) {
    assert!(e.len() > 15 && !["panicked", "index", "unwrap", "internal"].iter().any(|w| e.contains(w)), "{name}: {e}");
}

#[test]
fn every_broken_file_gives_a_result_or_a_reason() {
    let dir: PathBuf = std::env::temp_dir().join(format!("curiomesh_broken_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, out) = (dir.join("in.ply"), dir.join("out.glb"));
    let runs = [
        ("plain", Settings { gpu: false, pixels: 48, ..Settings::default() }),
        ("tidy, mirror and new UVs", Settings { gpu: false, pixels: 48, tidy: 1.0, new_uvs: true, mirror: settings::Mirror::Auto, ..Settings::default() }),
    ];
    let (mut results, mut refusals, mut slowest) = (0, std::collections::BTreeMap::<String, usize>::new(), 0.0f64);
    for (shape_name, shape) in shapes() {
        for (fault, breaks) in faults() {
            let mut broken = shape.clone();
            breaks(&mut Dice(7 + fault.len() as u64), &mut broken);
            ply(&broken, &file);
            let name = format!("{shape_name}, {fault}");
            println!("{name}");
            let mut refuse = |e: String| { worded(&name, &e); *refusals.entry(e.rsplit(": ").next().unwrap().to_string()).or_default() += 1 };
            let source = match io::read(&file) {
                Ok(m) => m,
                Err(e) => { refuse(e); continue }
            };
            assert!(source.points.iter().all(|x| x.is_finite()), "{name}");
            let welded = io::weld(&source);
            for (run, settings) in &runs {
                let (name, started) = (format!("{name}, {run}"), Instant::now());
                match settings::run(&welded, settings, |_| {}) {
                    Ok(made) => {
                        sound(&name, &made.mesh);
                        assert!(made.mesh.faces() <= welded.faces(), "{name}: {} faces from {}", made.mesh.faces(), welded.faces());
                        issues::check(&made.mesh);
                        settings::write(&welded, &made.mesh, &out, &Settings { export: export::Target { format: export::Format::Glb, ..Default::default() }, ..settings.clone() }, &mut |_| {}).unwrap();
                        sound(&name, &io::read(&out).unwrap());
                        results += 1;
                    }
                    Err(e) => refuse(e),
                }
                let took = started.elapsed().as_secs_f64();
                slowest = slowest.max(took);
                // only there to catch a hang; GitHub's machines are several times slower than a PC
                assert!(took < if std::env::var_os("CI").is_some() { 120.0 } else { 20.0 }, "{name}: {took:.1} s");
            }
            for close in [0.0, f64::INFINITY] {
                let made = lighter::Lighter::new(&source, lighter::Options { close, ..Default::default() }).and_then(|mut l| Ok((l.triangles(), l.size(lighter::Size::Share(0.5))?, l.size(lighter::Size::From(2.0))?)));
                match made {
                    Ok((all, half, far)) => for light in [half, far] {
                        sound(&name, &light.mesh);
                        assert!(light.mesh.faces() <= all, "{name}: {} triangles from {all}", light.mesh.faces());
                        lighter::save(&light, &out, &export::Target { format: export::Format::Glb, ..Default::default() }, &mut |_| {}).unwrap();
                        results += 1;
                    },
                    Err(e) => refuse(e),
                }
            }
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
    println!("{results} results, slowest {slowest:.1} s, refusals {refusals:#?}");
}

/// Files that are cut off, empty, or not what their name says.
#[test]
fn files_that_are_not_models_are_refused_in_words() {
    let dir: PathBuf = std::env::temp_dir().join(format!("curiomesh_not_models_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let glb = |json: &str| { let mut b = b"glTF".to_vec(); let pad = json.len().div_ceil(4) * 4; b.extend(2u32.to_le_bytes()); b.extend((20 + pad as u32).to_le_bytes()); b.extend((pad as u32).to_le_bytes()); b.extend(b"JSON"); b.extend(format!("{json:<pad$}").bytes()); b };
    let draco = r#"{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],"extensionsUsed":["KHR_draco_mesh_compression"],"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],"accessors":[{"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,1]},{"componentType":5123,"count":3,"type":"SCALAR"}]}"#;
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty.obj", vec![]), ("empty.glb", vec![]), ("empty.gltf", vec![]), ("empty.ply", vec![]), ("empty.stl", vec![]),
        ("text.stl", b"hello".to_vec()), ("text.glb", b"hello there, not a model".to_vec()), ("cut.glb", b"glTF\x02\0\0\0\xff\xff\0\0".to_vec()),
        ("many.ply", b"ply\nformat ascii 1.0\nelement vertex 99999999999999\nproperty float x\nend_header\n1 2 3\n".to_vec()),
        ("nothing in it.ply", b"ply\nformat ascii 1.0\nelement odd 99999999999999\nend_header\n".to_vec()),
        ("long list.ply", b"ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nelement face 1\nproperty list int int vertex_indices\nend_header\n1\n-1 0 0\n".to_vec()),
        ("cut.stl", { let mut b = vec![b' '; 80]; b.extend(u32::MAX.to_le_bytes()); b }),
        ("noise.obj", (0..400u32).map(|k| (k * 7919 % 251) as u8).collect()),
        ("no scene.glb", glb(r#"{"asset":{"version":"2.0"}}"#)),
        ("model.fbx", b"x".to_vec()),
        ("squeezed.glb", glb(draco)),
    ];
    for (name, bytes) in cases {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let e = io::read(&path).expect_err(name);
        println!("{name}: {}", e.rsplit(": ").next().unwrap());
        assert!(e.len() < 400, "{name}: {e}");
        if name == "squeezed.glb" {
            assert!(e.contains("Draco"), "{e}");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
