// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! `curiomesh`: CurioMesh's automatic quad retopology and its quality check, without Blender.

use curiomesh::settings::{self, Mirror, Settings};
use curiomesh::{batch, export, fix, io, issues, ladder, retopo};
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

const HELP: &str = "CurioMesh standalone: automatic quad retopology that keeps how the model looks, and a check for any retopology.

Commands:
  curiomesh IN -o OUT [settings]               retopologize one model
  curiomesh batch IN... -o FOLDER [--jobs N] [settings]
                                               retopologize every model given (files, or folders of them) into FOLDER,
                                               with a report per file in FOLDER/curiomesh_report.json and .csv.
                                               A file that fails is noted and the rest carry on.
  curiomesh sizes IN [-o FOLDER] [settings]    Quad Size: results at 7 detail values around --detail, from small quads to
                                               big ones, with their faces and view change; -o saves each one
  curiomesh measure SOURCE RESULT [--max-loss PERCENT] [--max-bad FACES] [--report FILE.json] [--cpu]
                                               compare RESULT (from CurioMesh or any other tool) with SOURCE: view change,
                                               bad faces, issue spots. Over a limit, it exits with code 1 (for pipelines).
  curiomesh fix SOURCE RESULT --spot N --redo|--keep-original -o OUT
                                               fix spot N (numbered as measure lists them) and nothing else: --redo
                                               remakes it with smaller quads on the source, --keep-original puts the
                                               source's own faces back there. Refused if it would add bad faces.
  curiomesh uvs IN -o OUT [--repack] [UV settings]
                                               New UVs for a model as it is (no retopology, its vertices kept as they
                                               are, so faces that share no vertex get a cut): a fresh unwrap with few
                                               cuts, put where the camera sees least. --repack keeps IN's own islands
                                               and only lays the page out again (New page layout)
  curiomesh preset list                        the built-in and saved presets
  curiomesh preset show NAME                   a preset's settings as JSON (a file --settings reads)
  curiomesh preset save NAME [settings]        save the settings given as a preset of your own
  curiomesh --help                             this text

Files: IN, SOURCE and RESULT are .obj, .gltf, .glb or .ply. OUT is .obj or .glb.

Settings (later ones win, so --use game-asset --detail 4 is Game Asset with detail 4):
  --use NAME        a preset: game-asset (6%), scan (2%), low-poly (10%, triangles), sculpt-base (6%, mirrored when
                    symmetric), animation (1.5%, mirrored when symmetric), or one you saved
  --settings FILE   settings from a JSON file (see preset show); keys left out keep their defaults
  --detail P        how much of the view may change, in percent (default 6). Lower keeps more faces
  --reduce-to N     aim for about N faces instead of a view change
  --mirror M        off (default), auto (mirror when the model is symmetric), or x, y, z: solve one half, mirror it,
                    and close the seam, so both sides are the same
  --no-rows         keep every part as reduced: don't offer even rows of quads to smooth parts
  --rows            offer them (the default)
  --baked           judge the result as it will look with a normal map baked from the source: fine bumps don't count,
                    moved outlines and shading do (scans; Scan Cleanup turns it on). --not-baked turns it off
  --tidy T          Tidy Up, 0 to 1 (default 0): fewer poles at about the same faces, by redrawing the patches round
                    them as plain grids. 0.5 is one round, 1 two rounds and spinning edges after. Kept only if the view
                    changes at most 1 point more
  --strokes FILE    guided edge loops: a JSON list of polylines on the model ([[[x, y, z], ...], ...], in the model's
                    own coordinates). The result gets an edge loop along each one; a stroke off the model or too short
                    is left out with a note. Rows of quads are left out, and later steps are kept only if they keep the loops
  --pixels N        camera picture size per side (default 192)
  --cpu             make the camera pictures on the processor, not the graphics card
Writing (for game engines):
  --engine E        unreal, unity, godot, roblox or gltf: file type, triangles and triangle limit for that engine
  --format F        obj or glb (batch and sizes; for one model the OUT name decides)
  --triangulate     write triangles (quads are cut along their shorter diagonal)
  --max-tris N      cut meshes into pieces of at most N triangles (0: no limit)
  --scale S         multiply every coordinate by S
  --up z            OBJ only: write Z up instead of Y up
UVs and textures:
  --keep-uvs        give the result the source's UVs and colour textures (a source without UVs gets New UVs)
  --keep-uv-seams   Seam Fit Exact, with --keep-uvs: every UV seam of the source stays a chain of edges of the result,
                    so no face crosses one. Can cost several times the faces; rows, evening out and Tidy Up are left
                    out, and so is --mirror
  --new-uvs         unwrap the result afresh: few cuts, put where the camera sees least, quad rows kept straight,
                    packed in whole pixels with a gap that stays clean in mip-maps
  --uv-stretch P    New UVs: stretch allowed, in percent (default 120). Lower gives more, flatter islands
  --uv-texture N    the page's size in pixels per side (default 1024): islands sit on whole pixels of it
  --uv-clean N      the gap keeps islands apart down to this mip size (default 256)
  --uv-hidden P     surfaces the camera never sees get this percent of the pixels (default 50; 100: all the same)
  --uv-underside-less   count the underside less when deciding what is seen
  --uv-cuts-anywhere    don't steer the cuts out of sight
  --uv-density D    pixels per unit of the model instead of filling the page
  --uv-keep-going   pack the page again with more effort while a pass still fills it better. It stops by itself
                    when a pass gains nothing, or at --uv-time
  --uv-time S       seconds Keep going may take (default 120; 0: no limit). Later passes can take minutes each
  --bake MAPS       normal, color or normal,color: bake these maps into the result's UVs as PNGs next to OUT
                    (normal: the source's surface detail as a tangent-space map; color: from the source's textures).
                    Uses the source's UVs when it has them (--keep-uvs), else New UVs
  --bake-size N     the maps' size in pixels per side (default 2048)
Other:
  --jobs N          batch: models worked on at once (default 1; at most half the processor cores)
  --report FILE     write the numbers and the issue spots as JSON
";

struct Args {
    files: Vec<PathBuf>,
    out: Option<PathBuf>,
    settings: Settings,
    report: Option<PathBuf>,
    jobs: usize,
    max_loss: Option<f64>,
    max_bad: Option<usize>,
    spot: Option<usize>,
    keep_original: Option<bool>,
    repack: bool,
}

fn parse(mut words: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args { files: vec![], out: None, settings: Settings::default(), report: None, jobs: 1, max_loss: None, max_bad: None, spot: None, keep_original: None, repack: false };
    while let Some(w) = words.next() {
        let mut value = |name: &str| words.next().ok_or(format!("{name} needs a value"));
        let number = |s: String, name: &str| s.parse::<f64>().map_err(|_| format!("{name}: not a number: {s}"));
        let s = &mut a.settings;
        match w.as_str() {
            "-o" | "--out" => a.out = Some(value("-o")?.into()),
            "--detail" => s.detail = number(value("--detail")?, "--detail")?.clamp(ladder::LOWEST, ladder::HIGHEST),
            "--reduce-to" => s.reduce_to = Some((number(value("--reduce-to")?, "--reduce-to")? as usize).max(12)),
            "--report" => a.report = Some(value("--report")?.into()),
            "--pixels" => s.pixels = (number(value("--pixels")?, "--pixels")? as usize).clamp(16, 2048),
            "--max-loss" => a.max_loss = Some(number(value("--max-loss")?, "--max-loss")?),
            "--max-bad" => a.max_bad = Some(number(value("--max-bad")?, "--max-bad")? as usize),
            "--spot" => a.spot = Some(number(value("--spot")?, "--spot")? as usize),
            "--redo" => a.keep_original = Some(false),
            "--keep-original" => a.keep_original = Some(true),
            "--jobs" => a.jobs = (number(value("--jobs")?, "--jobs")? as usize).max(1),
            "--cpu" => s.gpu = false,
            "--no-rows" => s.rows = false,
            "--baked" => s.baked = true,
            "--not-baked" => s.baked = false,
            "--tidy" => s.tidy = number(value("--tidy")?, "--tidy")?.clamp(0.0, 1.0),
            "--rows" => s.rows = true,
            "--strokes" => s.strokes = settings::load_strokes(&PathBuf::from(value("--strokes")?))?,
            "--mirror" => s.mirror = Mirror::parse(&value("--mirror")?)?,
            "--use" => *s = settings::preset(&value("--use")?)?,
            "--settings" => *s = Settings::load(&PathBuf::from(value("--settings")?))?,
            "--engine" => s.export = export::engine(&value("--engine")?)?,
            "--format" => s.export.format = export::Format::parse(&value("--format")?)?,
            "--triangulate" => s.export.triangulate = true,
            "--keep-uvs" => s.keep_uvs = true,
            "--new-uvs" => s.new_uvs = true,
            "--keep-uv-seams" => (s.keep_uvs, s.keep_seams) = (true, true),
            "--uv-stretch" => s.uv.stretch_allowed = number(value("--uv-stretch")?, "--uv-stretch")?.max(0.0),
            "--uv-texture" => s.uv.texture_px = (number(value("--uv-texture")?, "--uv-texture")? as usize).max(16),
            "--uv-clean" => s.uv.clean_px = (number(value("--uv-clean")?, "--uv-clean")? as usize).max(1),
            "--uv-hidden" => s.uv.hidden_pct = number(value("--uv-hidden")?, "--uv-hidden")?.clamp(0.0, 100.0),
            "--uv-underside-less" => s.uv.all_sides = false,
            "--uv-cuts-anywhere" => s.uv.out_of_sight = false,
            "--uv-density" => s.uv.density = Some(number(value("--uv-density")?, "--uv-density")?).filter(|d| *d > 0.0),
            "--uv-keep-going" => s.uv_keep_going = true,
            "--uv-time" => s.uv_time = number(value("--uv-time")?, "--uv-time")?.max(0.0),
            "--repack" => a.repack = true,
            "--bake" => s.set_bake(&value("--bake")?.split(',').collect::<Vec<_>>())?,
            "--bake-size" => s.bake_size = (number(value("--bake-size")?, "--bake-size")? as usize).clamp(16, 16384),
            "--max-tris" => s.export.max_tris = number(value("--max-tris")?, "--max-tris")? as usize,
            "--scale" => s.export.scale = Some(number(value("--scale")?, "--scale")?).filter(|x| *x > 0.0).ok_or("--scale must be above 0")?,
            "--up" => s.export.z_up = match value("--up")?.to_ascii_lowercase().as_str() {
                "z" => true,
                "y" => false,
                other => return Err(format!("--up: {other}? Use y or z")),
            },
            "-h" | "--help" => return Err(String::new()),
            _ if w.starts_with('-') => return Err(format!("unknown option {w}")),
            _ => a.files.push(w.into()),
        }
    }
    Ok(a)
}

fn load(path: &PathBuf) -> Result<io::Mesh, String> {
    Ok(io::weld(&io::read(path)?))
}

fn write_report(path: &Option<PathBuf>, value: serde_json::Value) -> Result<(), String> {
    if let Some(path) = path {
        std::fs::write(path, serde_json::to_string_pretty(&value).unwrap()).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(())
}

fn print_check(check: &issues::Check) {
    println!("Bad faces: {} (on broken edges, flipped, duplicate, or bent/concave quads)", check.bad);
    println!("Issue spots: {}", check.spots.len());
    for (rank, s) in check.spots.iter().take(5).enumerate() {
        let kinds: Vec<String> = issues::KINDS.iter().zip(s.kinds).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{n} {k}")).collect();
        println!("  {}. score {:.1} at ({:.3}, {:.3}, {:.3}): {}", rank + 1, s.score, s.center[0], s.center[1], s.center[2], kinds.join(", "));
    }
}

fn measure(a: &Args) -> Result<ExitCode, String> {
    let [_, source, result] = a.files.as_slice() else { return Err("measure needs SOURCE and RESULT".into()) };
    let (source, result) = (load(source)?, load(result)?);
    let change = retopo::measure(&source, &result, a.settings.pixels, a.settings.gpu, a.settings.baked);
    let check = issues::check(&result);
    println!("{} faces ({} quads, {} triangles) from {} source faces", check.faces, check.quads, check.tris, source.faces());
    println!("View change: {change:.2}%");
    print_check(&check);
    write_report(&a.report, json!({"source_faces": source.faces(), "loss": change, "check": check.to_json(200)}))?;
    let over = a.max_loss.is_some_and(|m| change > m) || a.max_bad.is_some_and(|m| check.bad > m);
    if over {
        println!("FAIL: over the limit");
    }
    Ok(if over { ExitCode::from(1) } else { ExitCode::SUCCESS })
}

fn fix_spot(a: &Args) -> Result<ExitCode, String> {
    let [_, source_path, result_path] = a.files.as_slice() else { return Err("fix needs SOURCE and RESULT".into()) };
    let keep = a.keep_original.ok_or("fix needs --redo or --keep-original")?;
    let out = a.out.clone().ok_or("fix needs -o OUT")?;
    let mut target = a.settings.export.clone();
    target.format = export::Format::parse(out.extension().and_then(|e| e.to_str()).unwrap_or("")).map_err(|_| format!("{}: OUT must end in .obj or .glb", out.display()))?;
    let (source, result) = (load(source_path)?, load(result_path)?);
    let check = issues::check(&result);
    let n = a.spot.ok_or("fix needs --spot N")?;
    let spot = check.spots.get(n.wrapping_sub(1)).ok_or(format!("--spot {n}: the result has {} spots (see curiomesh measure)", check.spots.len()))?;
    let done = if keep { fix::keep_original(&source, &result, &spot.faces) } else { fix::redo_spot(&source, &result, &spot.faces) };
    let done = match done {
        Ok(done) => done,
        Err(e) => {
            println!("Not fixed: {e}. The result is unchanged.");
            return Ok(ExitCode::from(1));
        }
    };
    let (was, now) = (retopo::measure(&source, &result, a.settings.pixels, a.settings.gpu, a.settings.baked), retopo::measure(&source, &done.mesh, a.settings.pixels, a.settings.gpu, a.settings.baked));
    export::write(&done.mesh, &out, &target)?;
    println!("Spot {n}: {} faces there -> {}; the whole result {} -> {} faces", done.faces_before, done.faces_after, result.faces(), done.mesh.faces());
    println!("Bad faces: {} -> {}", done.bad_before, done.bad_after);
    println!("View change: {was:.2}% -> {now:.2}%");
    println!("Saved {}", out.display());
    Ok(ExitCode::SUCCESS)
}

fn uvs(a: &Args) -> Result<ExitCode, String> {
    let [_, input] = a.files.as_slice() else { return Err("uvs needs one input file".into()) };
    let out = a.out.clone().ok_or("uvs needs -o OUT")?;
    let mut target = a.settings.export.clone();
    target.format = export::Format::parse(out.extension().and_then(|e| e.to_str()).unwrap_or("")).map_err(|_| format!("{}: OUT must end in .obj or .glb", out.display()))?;
    // as it is, not welded: welding would fuse parts that only touch into edges three faces share, which no unwrap
    // can lay flat, and would join the islands New page layout is asked to keep
    let mut mesh = io::read(input)?;
    println!("{}: {} faces", input.display(), mesh.faces());
    let mut log = |line: &str| println!("{line}");
    let verdict = if a.repack { settings::repack(&mut mesh, &a.settings, &mut log)? } else { settings::unwrap(&mut mesh, &a.settings, &mut log)? };
    println!("{}", verdict.text());
    export::write(&mesh, &out, &target)?;
    println!("Saved {}", out.display());
    write_report(&a.report, json!({"faces": mesh.faces(), "verdict": verdict.title, "level": verdict.level, "uv": verdict.numbers.iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<serde_json::Map<_, _>>()}))?;
    Ok(ExitCode::SUCCESS)
}

fn preset(a: &Args) -> Result<ExitCode, String> {
    let word = |i: usize| a.files.get(i).and_then(|p| p.to_str()).unwrap_or("");
    match word(1) {
        "list" | "" => {
            println!("Built in:");
            for p in settings::presets() {
                println!("  {:<12} {}: {}", p.key, p.label, p.words);
            }
            let saved = settings::saved_presets();
            println!("Saved ({}):", settings::presets_dir().display());
            if saved.is_empty() {
                println!("  none yet (curiomesh preset save NAME [settings])");
            }
            for name in saved {
                println!("  {name}");
            }
        }
        "show" => println!("{}", serde_json::to_string_pretty(&settings::preset(word(2))?.to_json()).unwrap()),
        "save" => {
            let path = settings::save_preset(word(2), &a.settings)?;
            println!("Saved {}", path.display());
        }
        other => return Err(format!("preset {other}? Use list, show NAME or save NAME")),
    }
    Ok(ExitCode::SUCCESS)
}

fn batch_run(a: &Args) -> Result<ExitCode, String> {
    let inputs = batch::inputs(&a.files[1..])?;
    if inputs.is_empty() {
        return Err("batch: no .obj, .gltf, .glb or .ply files found".into());
    }
    let out = a.out.clone().ok_or("batch needs -o FOLDER")?;
    let jobs = a.jobs.min(batch::max_jobs());
    println!("{} models, {} at a time, into {}", inputs.len(), jobs, out.display());
    let progress = |p: batch::Progress| match p {
        batch::Progress::Started { index, total, input } => println!("[{}/{}] {}", index + 1, total, input.display()),
        batch::Progress::Line { index, line } if jobs > 1 => println!("  [{}] {}", index + 1, line.trim()),
        batch::Progress::Line { line, .. } => println!("  {line}"),
        batch::Progress::Finished { index, total, report } => match &report.status {
            batch::Status::Ok => println!("[{}/{}] done: {} faces, {:.2}% of the view changed, {} bad faces, {:.1} s -> {}", index + 1, total, report.faces, report.loss, report.bad, report.seconds, report.output.display()),
            batch::Status::Failed(e) => println!("[{}/{}] FAILED {}: {e}", index + 1, total, report.input.display()),
            batch::Status::Cancelled => {}
        },
    };
    let reports = batch::run(&inputs, &a.settings, &out, jobs, &progress, &AtomicBool::new(false))?;
    let (json_path, csv_path) = (out.join("curiomesh_report.json"), out.join("curiomesh_report.csv"));
    batch::write_json(&reports, &a.settings, &json_path)?;
    batch::write_csv(&reports, &csv_path)?;
    let failed = reports.iter().filter(|r| r.status != batch::Status::Ok).count();
    println!("{} of {} done, {} failed. Reports: {} and {}", reports.len() - failed, reports.len(), failed, json_path.display(), csv_path.display());
    Ok(if failed > 0 { ExitCode::from(1) } else { ExitCode::SUCCESS })
}

fn sizes(a: &Args) -> Result<ExitCode, String> {
    let [_, input] = a.files.as_slice() else { return Err("sizes needs one input file".into()) };
    let source = load(input)?;
    println!("{}: {} faces", input.display(), source.faces());
    if let Some(dir) = &a.out {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let stem = input.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let rungs = ladder::run(&source, &a.settings, &ladder::details(a.settings.detail), |r| println!("  detail {:>6}%: {} faces, {:.2}% of the view changed", r.detail, r.faces, r.loss), |_| {}, &AtomicBool::new(false))?;
    let keep = ladder::useful(&rungs.iter().map(|r| (r.faces, r.loss)).collect::<Vec<_>>());
    println!("Quad sizes worth keeping, smallest quads first:");
    let mut rows = Vec::new();
    for (i, r) in rungs.iter().enumerate() {
        let useful = keep.contains(&i);
        let mut saved = None;
        if let (Some(dir), true) = (&a.out, useful) {
            let path = dir.join(format!("{stem}_detail{}.{}", r.detail, a.settings.export.format.ext()));
            settings::write(&source, &r.outcome.mesh, &path, &a.settings, &mut |line| println!("  {line}"))?;
            saved = Some(path.display().to_string());
        }
        if useful {
            println!("  detail {:>6}%: {:>7} faces, {:.2}%{}", r.detail, r.faces, r.loss, saved.as_ref().map(|p| format!(" -> {p}")).unwrap_or_default());
        }
        rows.push(json!({"detail": r.detail, "faces": r.faces, "loss": r.loss, "useful": useful, "file": saved}));
    }
    write_report(&a.report, json!({"source_faces": source.faces(), "settings": a.settings.to_json(), "sizes": rows}))?;
    Ok(ExitCode::SUCCESS)
}

fn single(mut a: Args) -> Result<ExitCode, String> {
    let [input] = a.files.as_slice() else { return Err("give one input file (or a command: batch, sizes, measure, preset)".into()) };
    let out = a.out.clone().ok_or("-o OUT is needed")?;
    let ext = out.extension().and_then(|e| e.to_str()).unwrap_or("");
    a.settings.export.format = export::Format::parse(ext).map_err(|_| format!("{}: OUT must end in .obj or .glb", out.display()))?;
    let source = load(input)?;
    println!("{}: {} faces, {} vertices", input.display(), source.faces(), source.points.len() / 3);
    let done = settings::run(&source, &a.settings, |line| println!("{line}"))?;
    let pieces = settings::write(&source, &done.mesh, &out, &a.settings, &mut |line| println!("{line}"))?;
    let check = issues::check(&done.mesh);
    let split = if pieces > 1 { format!(" as {pieces} pieces") } else { String::new() };
    println!("{} faces ({} quads, {} triangles), {:.2}% of the view changed, {} looks, {:.1} s -> {}{split}", check.faces, check.quads, check.tris, done.loss, done.looks, done.seconds, out.display());
    if check.faces as f64 >= 0.9 * source.faces() as f64 {
        println!("Note: this kept nearly every face. A rough surface (a scan) needs most of its faces to change this little; --baked (if you will bake a normal map), --use low-poly, a higher --detail or --reduce-to reduce it.");
    }
    if let Some(f) = done.follow {
        println!("{}", curiomesh::strokes::follow_text(f));
    }
    print_check(&check);
    let s = &a.settings;
    let follow = done.follow.map(|f| json!({"strokes": s.strokes.len(), "mean": f.0, "worst": f.1, "left_out": done.stroke_notes}));
    write_report(&a.report, json!({"source_faces": source.faces(), "faces": check.faces, "loss": done.loss, "detail": s.detail, "asked": s.reduce_to, "looks": done.looks, "seconds": done.seconds, "settings": s.to_json(), "check": check.to_json(200), "follow": follow}))?;
    Ok(ExitCode::SUCCESS)
}

fn run(a: Args) -> Result<ExitCode, String> {
    match a.files.first().and_then(|f| f.to_str()) {
        Some("measure") => measure(&a),
        Some("preset") | Some("presets") => preset(&a),
        Some("batch") => batch_run(&a),
        Some("sizes") => sizes(&a),
        Some("fix") => fix_spot(&a),
        Some("uvs") => uvs(&a),
        _ => single(a),
    }
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)).and_then(run) {
        Ok(code) => code,
        Err(e) if e.is_empty() => {
            print!("{HELP}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("curiomesh: {e}\n\nSee curiomesh --help");
            ExitCode::from(2)
        }
    }
}
