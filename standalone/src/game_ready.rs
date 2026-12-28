// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Make Game-Ready: new quads, New UVs, the normal and colour maps baked, and lighter levels that share them, as .glb
//! files, with a Ready card that says what is still wrong. The steps are the ones each has a button for; the card's
//! limits are the add-on's (`verdict.py`).

use crate::export::{Format, Maps, Target};
use crate::io::{self, Mesh};
use crate::lighter::{halves, metres, Lighter, Options, Size};
use crate::settings::{self, Settings};
use crate::{issues, retopo};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const LEVELS: usize = 3; // files, as the add-on's button makes
pub const GOOD_CHANGE: f64 = 1.2; // view change up to this many times the detail asked is still good
pub const CHECK_CHANGE: f64 = 2.0; // past this it is a real problem
pub const CHECK_PER_1000: f64 = 5.0; // bad faces per 1,000 faces: below is "check", above a real problem

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Answer {
    #[default]
    Yes,
    Check,
    NotYet,
}

/// The answer to "can I use this in my game?", with everything found against it, the worst first.
#[derive(Clone, Debug, Default)]
pub struct Card {
    pub answer: Answer,
    pub reasons: Vec<String>,
}

impl Card {
    pub fn title(&self) -> &'static str {
        match self.answer {
            Answer::Yes => "Ready for your game",
            Answer::Check => "Ready, but check this first",
            Answer::NotYet => "Not ready yet",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Level {
    pub path: PathBuf,
    pub triangles: usize,
    pub seen_from: f64, // metres: nearer than this its shape can be told from level 0's
    pub own_maps: bool, // level 0's maps no longer fitted, so it got its own
}

impl Level {
    pub fn text(&self) -> String {
        let name = self.path.file_name().and_then(|f| f.to_str()).unwrap_or_default();
        let from = if self.seen_from > 0.0 { format!(", use from {} away", metres(self.seen_from)) } else { String::new() };
        format!("{name}: {} triangles{from}{}", self.triangles, if self.own_maps { ", with its own UVs and maps" } else { "" })
    }
}

pub struct Ready {
    pub outcome: retopo::Outcome, // level 0, as quads
    pub levels: Vec<Level>,
    pub card: Card,
}

impl Ready {
    pub fn to_json(&self) -> Value {
        let levels: Vec<Value> = self.levels.iter().map(|l| json!({"file": l.path.display().to_string(), "triangles": l.triangles, "seen_from_m": l.seen_from, "own_maps": l.own_maps})).collect();
        json!({"ready": format!("{:?}", self.card.answer), "reasons": self.card.reasons, "levels": levels})
    }
}

/// `settings` with what this always does: New UVs on a page as big as the maps, both maps, one .glb.
pub fn settings(settings: &Settings) -> Settings {
    let mut s = settings.clone();
    (s.new_uvs, s.keep_uvs, s.keep_seams, s.bake_normal, s.bake_color) = (true, false, false, true, true);
    s.uv.texture_px = s.bake_size;
    s.export = Target { format: Format::Glb, triangulate: true, max_tris: 0, ..s.export };
    s
}

/// Faces for level 0 when no count was asked for, by what the settings are for: the add-on's `GAME_READY_FACES`.
/// Faces, not triangles. "Reduce to" asks for any other number, more or fewer.
fn most_faces(s: &Settings) -> usize {
    if s.baked {
        50_000
    } else if !s.rows && s.detail >= 10.0 {
        10_000
    } else {
        30_000
    }
}

/// The whole chain. The files are `<stem>_LOD0.glb`, `<stem>_LOD1.glb`, ... in `dir`, with the maps as PNGs beside them.
/// Stopped, it is Err(`retopo::STOPPED`) and no level is left half written; those done by then stay.
pub fn make(source: &Mesh, asked: &Settings, dir: &Path, stem: &str, levels: usize, log: &mut dyn FnMut(&str)) -> Result<Ready, String> {
    let s = settings(asked);
    let bare = Settings { new_uvs: false, bake_normal: false, bake_color: false, ..s.clone() };
    let mut outcome = settings::run(source, &bare, &mut *log)?;
    retopo::go_on()?; // half a search is no finished asset
    let most = most_faces(&s);
    let capped = s.reduce_to.is_none() && outcome.mesh.faces() > most;
    if capped {
        log(&format!("{} faces is a lot for a game: reducing to about {most}. Reduce to sets another number", outcome.mesh.faces()));
        outcome = settings::run(source, &Settings { reduce_to: Some(most), ..bare }, &mut *log)?;
        retopo::go_on()?;
    }
    let verdict = settings::unwrap(&mut outcome.mesh, &s, log)?;
    log(&format!("  {}", verdict.text()));
    let paths = crate::ladder::lod_paths(dir, stem, levels.max(1), &s);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    log("Baking the maps");
    let (surfaces, maps) = settings::dress(source, &outcome.mesh, &paths[0], &s, log)?;
    retopo::go_on()?;
    let write = |mesh: &Mesh, path: &Path| crate::export::write_maps(&Mesh { surfaces: surfaces.clone(), ..mesh.clone() }, path, &s.export, &maps);
    write(&outcome.mesh, &paths[0])?;
    let triangles = s.export.faces_in(&outcome.mesh);
    let mut done = vec![Level { path: paths[0].clone(), triangles, seen_from: 0.0, own_maps: false }];

    let mut lighter = Lighter::new(&outcome.mesh, Options { unit: s.export.scale, ..Options::default() })?;
    for (path, size) in paths.iter().zip(halves(triangles, levels)).skip(1) {
        log(&format!("Level {}: {size} triangles", done.len()));
        let mut light = lighter.size(Size::Triangles(size))?;
        // ponytail: ends at the first level that can't get lighter; closing gaps (Options::close) could go on from there
        if light.mesh.faces() as f64 > 0.75 * done.last().unwrap().triangles as f64 {
            break;
        }
        let own_maps = !light.textures_fit();
        if own_maps {
            light.mesh.uv.clear();
            settings::unwrap(&mut light.mesh, &s, log)?;
            retopo::go_on()?;
            settings::write(source, &light.mesh, path, &s, log)?;
        } else {
            write(&light.mesh, path)?;
        }
        done.push(Level { path: path.clone(), triangles: light.mesh.faces(), seen_from: light.seen_from, own_maps });
    }

    log("Checking the files");
    let mut found: Vec<(Answer, String)> = Vec::new();
    for level in &done {
        // the files as an engine will read them, not what was meant to be in them
        let name = level.path.file_name().and_then(|f| f.to_str()).unwrap_or_default();
        match io::read(&level.path) {
            Ok(back) if back.faces() == level.triangles && !back.uv.is_empty() => {}
            Ok(back) => found.push((Answer::NotYet, format!("{name} doesn't read back whole: {} of {} triangles", back.faces(), level.triangles))),
            Err(e) => found.push((Answer::NotYet, e)),
        }
    }
    let wants_color = source.textures.iter().any(Option::is_some);
    found.extend(judge(&issues::check(&outcome.mesh), outcome.loss, (s.reduce_to.is_none() && !capped).then_some(s.detail), &verdict, &maps, wants_color));
    if capped && outcome.loss > GOOD_CHANGE * s.detail {
        // this button chose the count, so it is a thing to look at, not a failure
        found.push((Answer::Check, format!("Reduced to about {most} faces for a game, which changed the view by {:.1}% before its maps. Look at it, or set Reduce to higher", outcome.loss)));
    }
    if done.len() < levels.min(halves(triangles, levels).len()) {
        found.push((Answer::Check, format!("Only {} of {levels} levels: it can't get lighter without falling apart", done.len())));
    }
    found.extend(outcome.stroke_notes.iter().map(|n| (Answer::Check, n.clone())));
    found.sort_by_key(|f| std::cmp::Reverse(f.0 as u8));
    let card = Card { answer: found.first().map_or(Answer::Yes, |f| f.0), reasons: found.into_iter().map(|f| f.1).collect() };
    Ok(Ready { outcome, levels: done, card })
}

fn judge(check: &issues::Check, loss: f64, asked: Option<f64>, uvs: &crate::newuv::Verdict, maps: &[Maps], wants_color: bool) -> Vec<(Answer, String)> {
    let mut found = Vec::new();
    let mut add = |not_yet: bool, words: String| found.push((if not_yet { Answer::NotYet } else { Answer::Check }, words));
    let ratio = asked.map_or(0.0, |a| loss / a);
    if ratio > GOOD_CHANGE {
        add(ratio > CHECK_CHANGE, format!("The view changed {loss:.1}%, more than the {:.1}% asked for", asked.unwrap_or(0.0)));
    }
    if check.bad > 0 {
        add(1000.0 * check.bad as f64 / check.faces.max(1) as f64 > CHECK_PER_1000, format!("{} bad face{}", check.bad, if check.bad == 1 { "" } else { "s" }));
    }
    if uvs.level > 0 {
        // UVs that mirror or share pixels bake wrong; a page used badly only wastes pixels
        add(uvs.level > 1 && (uvs.get("flipped_seen_faces") > 0.0 || uvs.get("overlap_pct") > 0.5), format!("UVs: {}", uvs.title.split_once(": ").map_or(uvs.title.as_str(), |t| t.1)));
    }
    if maps.iter().all(|m| m.normal.is_none()) {
        add(true, "No normal map".into());
    }
    if wants_color && maps.iter().all(|m| m.color.is_none()) {
        add(true, "The model's colour textures could not be read, so there is no colour map".into());
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::Texture;

    #[test]
    fn a_game_model_has_a_sensible_size_for_its_preset() {
        let most = |name| most_faces(&settings::preset(name).unwrap());
        assert_eq!([most("game-asset"), most("scan"), most("low-poly"), most("animation")], [30_000, 50_000, 10_000, 30_000]);
    }

    #[test]
    fn a_textured_model_comes_out_whole_and_a_lost_texture_is_not_called_ready() {
        let dir = std::env::temp_dir().join(format!("curiomesh_ready_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let picture = dir.join("red.png");
        image::RgbImage::from_pixel(8, 8, image::Rgb([200, 30, 30])).save(&picture).unwrap();
        let mut source = crate::lighter::tests::tube(48);
        source.textures = vec![Some(Texture::File(picture)); 2];
        let s = Settings { bake_size: 256, pixels: 64, gpu: false, ..Settings::default() };
        let ready = make(&source, &s, &dir, "tube", 3, &mut |_| {}).unwrap();
        assert_eq!(ready.levels.len(), 3, "{:?}", ready.card);
        assert_ne!(ready.card.answer, Answer::NotYet, "{:?}", ready.card);
        for (n, level) in ready.levels.iter().enumerate() {
            let back = io::read(&level.path).unwrap();
            assert_eq!(back.faces(), level.triangles);
            assert!(back.surfaces.iter().all(|x| x.image("/normalTexture").is_some()) && back.textures.iter().all(Option::is_some), "level {n}");
            let color = back.textures[0].as_ref().unwrap().load().unwrap();
            let red = color.pixels().filter(|p| p.0[0] > 150 && p.0[1] < 80).count();
            assert!(red * 10 > color.pixels().len(), "level {n} has the colour");
            assert!(n == 0 || level.triangles < ready.levels[n - 1].triangles * 3 / 4);
        }
        source.textures = vec![Some(Texture::File(dir.join("gone.png"))); 2];
        let ready = make(&source, &s, &dir, "tube", 1, &mut |_| {}).unwrap();
        assert_eq!(ready.card.answer, Answer::NotYet);
        assert!(ready.card.reasons[0].contains("colour textures"), "{:?}", ready.card);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
