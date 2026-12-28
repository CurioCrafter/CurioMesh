// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! CurioMesh, the desktop app: drop a model in, pick what it is for, and compare the original with the new quads side
//! by side. The work is the same as `curiomesh` on the command line (`retopo`, `issues`).

#![cfg_attr(windows, windows_subsystem = "windows")] // no console window behind the app

mod gui_agent;
mod gui_batch;
mod gui_guide;
mod gui_prefs;

use curiomesh::history::History;
use curiomesh::settings::{self, Mirror};
use curiomesh::lighter::{self, Light, Lighter};
use curiomesh::{game_ready, export, fix, io, issues, ladder, mem, near, retopo};
use gui_batch::Batch;
use gui_prefs::{Choices, Prefs, CUSTOM};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, TextStyle, Vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};

// The palette, from the project's own look: slate, the amber of its cages, blue for focus, red for its edge stripe.
const SLATE: Color32 = Color32::from_rgb(30, 31, 36);
const PANEL: Color32 = Color32::from_rgb(38, 40, 46);
const LINE: Color32 = Color32::from_rgb(58, 61, 69);
const TEXT: Color32 = Color32::from_rgb(232, 233, 236);
const MUTED: Color32 = Color32::from_rgb(154, 158, 168);
const AMBER: Color32 = Color32::from_rgb(242, 163, 58);
const BLUE: Color32 = Color32::from_rgb(108, 182, 255);
const RED: Color32 = Color32::from_rgb(229, 72, 77);
const GREEN: Color32 = Color32::from_rgb(124, 201, 138);
const STROKE: Color32 = Color32::from_rgb(64, 224, 208); // drawn loops: a colour nothing else on screen uses

const MOST_DRAWN: usize = 600_000; // triangles drawn per view: a bigger model is thinned out on screen, not in the work

#[derive(Clone, Copy, PartialEq)]
enum Show {
    Split,
    Original,
    Result,
}

/// What the viewport draws of one mesh: points, and triangles with the face each came from (in face order).
struct Drawable {
    points: Vec<[f32; 3]>,
    tris: Vec<[u32; 3]>,
    face_of: Vec<u32>,
}

impl Drawable {
    fn of(mesh: &io::Mesh) -> Drawable {
        let points = mesh.points.chunks_exact(3).map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
        let (mut tris, mut face_of) = (Vec::new(), Vec::new());
        for f in 0..mesh.faces() {
            let face = mesh.face(f);
            for k in 1..face.len().saturating_sub(1) {
                tris.push([face[0] as u32, face[k] as u32, face[k + 1] as u32]);
                face_of.push(f as u32);
            }
        }
        Drawable { points, tris, face_of }
    }
}

struct Camera {
    yaw: f32,
    pitch: f32,
    zoom: f32,
    focus: [f32; 3],
    radius: f32,
    up: u8, // quarter turns about X: 0 Y up (glTF, most game files), 1 Z up (Blender, many CAD exports), 2 and 3 their upside downs
}

impl Camera {
    fn framing(points: &[f64]) -> Camera {
        let (mut low, mut high) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in points.chunks_exact(3) {
            for k in 0..3 {
                low[k] = low[k].min(p[k]);
                high[k] = high[k].max(p[k]);
            }
        }
        let focus = [0, 1, 2].map(|k| ((low[k] + high[k]) / 2.0) as f32);
        let radius = ((0..3).map(|k| (high[k] - low[k]).powi(2)).sum::<f64>().sqrt() / 2.0).max(1e-9) as f32;
        // A guess the Upright button can undo: a model tallest or flattest along Z was most likely made Z-up.
        let extent = [0, 1, 2].map(|k| high[k] - low[k]);
        let z_up = extent[2] >= extent[0].max(extent[1]) || extent[2] < 0.5 * extent[0].min(extent[1]);
        Camera { yaw: 0.6, pitch: 0.35, zoom: 1.0, focus, radius, up: z_up as u8 }
    }

    /// The first view of a model. glTF is Y-up by its own rules, so nothing is guessed there.
    fn of(model: &Loaded) -> Camera {
        let mut camera = Camera::framing(&model.mesh.points);
        if model.path.extension().is_some_and(|e| e.eq_ignore_ascii_case("glb") || e.eq_ignore_ascii_case("gltf")) {
            camera.up = 0;
        }
        camera
    }

    /// A direction in the model turned so that its up axis points up on screen.
    fn upright(&self, v: [f32; 3]) -> [f32; 3] {
        match self.up {
            0 => v,
            1 => [v[0], v[2], -v[1]],
            2 => [v[0], -v[1], -v[2]],
            _ => [v[0], -v[2], v[1]],
        }
    }

    /// Screen position and depth (larger is nearer) of a point, for a view filling `rect`. Y is up in the models.
    fn project(&self, p: [f32; 3], rect: Rect) -> (Pos2, f32) {
        let d = self.upright([p[0] - self.focus[0], p[1] - self.focus[1], p[2] - self.focus[2]]);
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let x = cy * d[0] - sy * d[2];
        let z = sy * d[0] + cy * d[2];
        let y = cp * d[1] - sp * z;
        let depth = sp * d[1] + cp * z;
        let scale = 0.45 * rect.width().min(rect.height()) * self.zoom / self.radius;
        (Pos2::new(rect.center().x + x * scale, rect.center().y - y * scale), depth)
    }

    /// The nearest point of the model under a screen position, if the model is there: every triangle is projected and
    /// the one covering the position nearest the eye wins (the view is orthographic, so this is the ray test).
    /// ponytail: every triangle per call; a tree over screen boxes if picking on huge models gets slow.
    fn pick(&self, d: &Drawable, at: Pos2, rect: Rect) -> Option<[f64; 3]> {
        let screen: Vec<(Pos2, f32)> = d.points.iter().map(|&p| self.project(p, rect)).collect();
        let mut best: Option<(f32, [f32; 3])> = None;
        for t in &d.tris {
            let [a, b, c] = t.map(|v| screen[v as usize]);
            let area = (b.0 - a.0).x * (c.0 - a.0).y - (b.0 - a.0).y * (c.0 - a.0).x;
            if area.abs() < 1e-9 {
                continue;
            }
            let wb = ((at - a.0).x * (c.0 - a.0).y - (at - a.0).y * (c.0 - a.0).x) / area;
            let wc = ((b.0 - a.0).x * (at - a.0).y - (b.0 - a.0).y * (at - a.0).x) / area;
            let wa = 1.0 - wb - wc;
            if wa < 0.0 || wb < 0.0 || wc < 0.0 {
                continue;
            }
            let depth = wa * a.1 + wb * b.1 + wc * c.1;
            if best.is_none_or(|(d0, _)| depth > d0) {
                let [pa, pb, pc] = t.map(|v| d.points[v as usize]);
                best = Some((depth, [0, 1, 2].map(|k| wa * pa[k] + wb * pb[k] + wc * pc[k])));
            }
        }
        best.map(|(_, p)| p.map(|x| x as f64))
    }
}

enum Message {
    Log(String),
    Done(Result<Arc<Made>, String>),
    Size(Size),
    SizesDone(Result<(), String>),
    Light(Result<Arc<Made>, String>),
    Saved(Result<String, String>),
}

/// The work going on beside the window, and the flag that ends it early.
struct Job {
    receive: mpsc::Receiver<Message>,
    stop: Arc<AtomicBool>,
}

/// A result with what the viewport draws of it.
struct Made {
    finished: Finished,
    drawable: Drawable,
}

impl Made {
    fn new(finished: Finished) -> Arc<Made> {
        Arc::new(Made { drawable: Drawable::of(&finished.mesh), finished })
    }

    /// A lighter copy of `source`, with its view change measured like any result's.
    fn light(light: Light, source: &io::Mesh, pixels: usize, gpu: bool, seconds: f64) -> Arc<Made> {
        let mut mesh = light.mesh.clone();
        mesh.normals.clear(); // for checking and drawing only: the copy that is saved keeps its shading
        let loss = retopo::measure(source, &mesh, pixels, gpu, false);
        Made::new(Finished { check: issues::check(&mesh), mesh, loss, seconds, light: Some(light), ..Default::default() })
    }

    fn of(out: retopo::Outcome) -> Arc<Made> {
        Made::ready(out, None)
    }

    fn ready(out: retopo::Outcome, ready: Option<(game_ready::Card, Vec<String>)>) -> Arc<Made> {
        Made::new(Finished { ready, check: issues::check(&out.mesh), mesh: out.mesh, loss: out.loss, seconds: out.seconds, tidy: out.tidy, follow: out.follow, stroke_notes: out.stroke_notes, stopped: out.stopped, light: None })
    }

    fn quads(&self) -> String {
        format!("{} {}", thousands(self.finished.check.faces), if self.finished.check.quads == self.finished.check.faces { "quads" } else { "faces" })
    }
}

/// One stop of the Quad Size slider.
#[derive(Clone)]
struct Size {
    detail: f64,
    made: Arc<Made>,
}

/// The sizes worked out, and what they were worked out for.
struct Sizes {
    model: Arc<Loaded>,
    choices: Choices,
    strokes: Vec<Vec<[f64; 3]>>,
    all: Vec<Size>, // by Detail: smallest quads first
}

impl Sizes {
    fn add(&mut self, size: Size) {
        self.all.retain(|s| s.detail != size.detail);
        self.all.push(size);
        self.all.sort_by(|a, b| a.detail.total_cmp(&b.detail));
    }

    /// The stops of the slider: every size no other one beats on both faces and view change.
    fn stops(&self) -> Vec<Arc<Made>> {
        let numbers: Vec<(usize, f64)> = self.all.iter().map(|s| (s.made.finished.check.faces, s.made.finished.loss)).collect();
        ladder::useful(&numbers).into_iter().map(|i| self.all[i].made.clone()).collect()
    }
}

/// What a History step brings back.
#[derive(Clone)]
struct Moment {
    model: Option<Arc<Loaded>>,
    result: Option<Arc<Made>>,
    choices: Choices,
    strokes: Vec<Vec<[f64; 3]>>,
}

fn same<T>(a: &Option<Arc<T>>, b: &Option<Arc<T>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

impl Moment {
    /// What changed since `was`, in words for the History list. None when nothing did.
    fn change(&self, was: &Moment) -> Option<String> {
        if !same(&self.model, &was.model) {
            return Some(format!("Opened {}", self.model.as_ref().and_then(|m| m.path.file_name()).and_then(|n| n.to_str()).unwrap_or("a model")));
        }
        if !same(&self.result, &was.result) {
            return Some(self.result.as_ref().map_or("No result".into(), |r| format!("Result: {}", r.quads())));
        }
        if self.strokes != was.strokes {
            return Some(if self.strokes.len() > was.strokes.len() { "Loop drawn" } else { "Loop removed" }.into());
        }
        if self.choices != was.choices {
            if self.choices.preset != was.choices.preset {
                return Some(format!("For: {}", self.choices.label()));
            }
            let words = |c: &Choices| Prefs { choices: c.clone(), ..Default::default() }.to_json();
            let (now, then) = (words(&self.choices), words(&was.choices));
            let key = now.as_object().and_then(|o| o.keys().find(|k| now[k.as_str()] != then[k.as_str()]).cloned());
            return Some(format!("Option: {}", key.unwrap_or("changed".into()).replace('_', " ")));
        }
        None
    }
}

const SPOT_FIXED: &str = "Spot fixed"; // the History label of a spot fix, which Put back looks for

#[derive(Default)]
struct Finished {
    mesh: io::Mesh,
    loss: f64,
    seconds: f64,
    check: issues::Check,
    tidy: Option<String>, // what Tidy Up did
    follow: Option<(f64, f64)>, // how closely the drawn loops were followed
    stroke_notes: Vec<String>,
    stopped: bool, // the best so far of a run that was stopped
    light: Option<Light>, // a lighter copy: saved with the model's own UVs, materials and shading
    ready: Option<(game_ready::Card, Vec<String>)>, // Make Game-Ready's card, and a line per file it saved
}

struct Loaded {
    path: PathBuf,
    mesh: io::Mesh,
    drawable: Drawable,
}

impl Loaded {
    fn stem(&self) -> String {
        self.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Screen {
    Home,
    Model,
    Batch,
}

struct App {
    agent: Option<gui_agent::Agent>, // --agent: an AI agent or a script uses the app
    screen: Screen,
    prefs: Prefs,
    saved: String, // the prefs as last written, to save only on a change
    model: Option<Arc<Loaded>>,
    result: Option<Arc<Made>>,
    history: History<Moment>,
    label: Option<String>, // what the change being made is called in the History list
    sizes: Option<Sizes>,
    preview: Option<Arc<Made>>, // the size the slider is on, shown in place of the result until it is used
    lod_levels: usize,
    lighter: LighterChoice,
    lighter_work: Option<(Arc<Loaded>, lighter::Options, Arc<Mutex<Option<Lighter>>>)>, // kept, so another size of the same model is quick
    running: Option<Job>,
    last_line: String,
    note: Option<(String, bool)>, // (message, is an error)
    noted: Option<(String, bool)>, // the note the side panel last scrolled to
    to_result: bool, // a new result: the side panel scrolls to its numbers once
    camera: Option<Camera>,
    show: Show,
    split: f32,
    on_line: bool, // the drag going on began on the compare line, wherever the line is by now
    picked_spot: Option<usize>,
    pending: Option<(fix::Fixed, Drawable)>, // a Keep original waiting to be applied, shown first
    batch: Batch,
    guide_open: bool,
    guide_topic: usize,
    tour: Option<usize>, // the step of the first-run tour being shown
    tour_forget: bool,
    // For screenshots (CURIOMESH_SHOT=file.png): save the picture once the screen is ready, then close.
    shot: Option<PathBuf>,
    shot_asked: bool,
    frames: u32,
    batch_demo: bool,
    strokes: Vec<Vec<[f64; 3]>>, // guided edge loops drawn on the model
    drawing: bool,               // the Draw loops tool is on
    drawing_now: bool,           // a stroke is being drawn
}

impl App {
    fn blank(prefs: Prefs) -> App {
        App {
            agent: None,
            screen: Screen::Home,
            saved: prefs.to_json().to_string(),
            tour: (!prefs.tour_done).then_some(0),
            tour_forget: true,
            prefs,
            model: None,
            result: None,
            history: History::default(),
            label: None,
            sizes: None,
            preview: None,
            lod_levels: 3,
            lighter: LighterChoice::default(),
            lighter_work: None,
            running: None,
            last_line: String::new(),
            note: None,
            noted: None,
            to_result: false,
            camera: None,
            show: Show::Split,
            split: 0.5,
            on_line: false,
            picked_spot: None,
            pending: None,
            batch: Batch::default(),
            guide_open: false,
            guide_topic: 0,
            shot: None,
            shot_asked: false,
            frames: 0,
            batch_demo: false,
            strokes: Vec::new(),
            drawing: false,
            drawing_now: false,
        }
    }

    fn new(cc: &eframe::CreationContext) -> App {
        style(&cc.egui_ctx);
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let mut app = App::blank(Prefs::load());
        app.shot = std::env::var_os("CURIOMESH_SHOT").map(PathBuf::from);
        let files: Vec<PathBuf> = std::env::args_os().skip(1).filter(|a| a != "--agent" && a != "--background").map(PathBuf::from).collect();
        if files.len() == 1 && !files[0].is_dir() {
            app.open(files[0].clone(), &cc.egui_ctx); // a model dropped onto the program's icon
            if let Some(path) = std::env::var_os("CURIOMESH_STROKES") {
                app.strokes = settings::load_strokes(&PathBuf::from(path)).unwrap_or_default();
            }
            if app.shot.is_some() {
                app.start(&cc.egui_ctx);
            }
        } else if !files.is_empty() {
            app.drop_files(files, &cc.egui_ctx);
        }
        if flag("--agent") {
            app.listen(gui_agent::Agent::serve(&cc.egui_ctx));
        }
        // Switches for screenshots and tests.
        match env("CURIOMESH_SCREEN").as_str() {
            "batch" => app.screen = Screen::Batch,
            "guide" => app.guide_open = true,
            s if s.starts_with("guide:") => (app.guide_open, app.guide_topic) = (true, s[6..].parse().unwrap_or(0)),
            _ => {}
        }
        let demo: Vec<PathBuf> = env("CURIOMESH_BATCH").split(';').filter(|s| !s.is_empty()).map(PathBuf::from).collect();
        if !demo.is_empty() {
            app.screen = Screen::Batch;
            app.batch.add(demo);
            if let Some(out) = std::env::var_os("CURIOMESH_OUT") {
                app.batch.out_dir = Some(out.into());
            }
            if app.shot.is_some() {
                app.batch_demo = true;
                app.batch.start(app.prefs.choices.settings(false), &cc.egui_ctx);
            }
        }
        app
    }

    fn open(&mut self, path: PathBuf, ctx: &egui::Context) {
        if self.running.is_some() {
            return;
        }
        match io::read(&path) {
            Ok(mesh) => {
                let mesh = io::weld(&mesh);
                let notes = mesh.notes.join(" ");
                self.prefs.choices.count = (mesh.faces() / 8).max(100);
                self.prefs.remember(&path);
                self.model = Some(Arc::new(Loaded { drawable: Drawable::of(&mesh), path, mesh }));
                self.camera = self.model.as_ref().map(|m| Camera::of(m));
                self.result = None;
                self.picked_spot = None;
                (self.pending, self.preview) = (None, None);
                self.note = (!notes.is_empty()).then_some((notes, false));
                self.show = Show::Split;
                self.strokes.clear(); // strokes belong to the model they were drawn on
                self.drawing_now = false;
                self.screen = Screen::Model;
            }
            Err(e) => self.note = Some((format!("Couldn't open that file. {e}"), true)),
        }
        ctx.request_repaint();
    }

    /// Files dropped on the window or given on the command line: one model opens, anything more goes to the batch.
    fn drop_files(&mut self, paths: Vec<PathBuf>, ctx: &egui::Context) {
        if self.screen != Screen::Batch && paths.len() == 1 && !paths[0].is_dir() {
            self.open(paths[0].clone(), ctx);
        } else if !self.batch.running() {
            self.batch.add(paths);
            self.screen = Screen::Batch;
        }
    }

    /// The batch table's "Open result": the original and the saved result, side by side in the viewer.
    fn open_result(&mut self, n: usize, ctx: &egui::Context) {
        let Some((path, Some(row))) = self.batch.items.get(n).map(|i| (i.path.clone(), i.row.clone())) else { return };
        self.open(path, ctx);
        if self.screen != Screen::Model {
            return;
        }
        match io::read(&row.output) {
            Ok(mesh) => {
                self.result = Some(Made::new(Finished { check: issues::check(&mesh), mesh, loss: row.loss, seconds: row.seconds, ..Default::default() }));
                (self.pending, self.preview) = (None, None);
            }
            Err(e) => self.note = Some((format!("Couldn't read the result. {e}"), true)),
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(model) = &self.model else { return };
        let model = model.clone();
        let settings = self.settings();
        self.spawn(ctx, "Reading the model", move |tell| {
            let log = |line: &str| tell(Message::Log(line.trim().to_string()));
            Message::Done(settings::run(&model.mesh, &settings, log).map(Made::of))
        });
        self.picked_spot = None;
    }

    /// Make Game-Ready into `dir`: the result on screen becomes level 0, one undo step like any run.
    fn start_ready(&mut self, dir: PathBuf, ctx: &egui::Context) {
        let Some(model) = self.model.clone() else { return };
        let (settings, levels) = (self.settings(), self.lod_levels);
        self.spawn(ctx, "Reading the model", move |tell| {
            let started = std::time::Instant::now();
            let made = game_ready::make(&model.mesh, &settings, &dir, &model.stem(), levels, &mut |line| tell(Message::Log(line.trim().to_string())));
            Message::Done(made.map(|mut made| {
                made.outcome.seconds = started.elapsed().as_secs_f64();
                let files = made.levels.iter().map(|l| l.text()).chain([format!("Saved in {}", dir.display())]).collect();
                Made::ready(made.outcome, Some((made.card, files)))
            }))
        });
        self.picked_spot = None;
    }

    fn ask_ready_folder(&mut self, ctx: &egui::Context) {
        let (Some(model), Some(dir)) = (self.model.clone(), gui_agent::pick_folder(rfd::FileDialog::new().set_title("Folder for the game-ready files"))) else { return };
        if may_replace(&ladder::lod_paths(&dir, &model.stem(), self.lod_levels, &game_ready::settings(&self.settings()))) {
            self.start_ready(dir, ctx);
        }
    }

    /// Everything the next run on the open model uses.
    fn settings(&self) -> settings::Settings {
        settings::Settings { strokes: self.strokes.clone(), ..self.prefs.choices.settings(true) }
    }

    /// Run `work` beside the window. What it tells, and the last message it returns, arrive in `poll`; Stop ends it.
    fn spawn(&mut self, ctx: &egui::Context, first_line: &str, work: impl FnOnce(&dyn Fn(Message)) -> Message + Send + 'static) {
        let (send, receive) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (flag, ctx) = (stop.clone(), ctx.clone());
        std::thread::spawn(move || {
            let tell = |m: Message| {
                let _ = send.send(m);
                ctx.request_repaint();
            };
            tell(near::stoppable(&flag, || work(&tell)));
        });
        self.running = Some(Job { receive, stop });
        self.last_line = first_line.into();
        self.note = None;
    }

    fn stop(&mut self) {
        if let Some(job) = &self.running {
            job.stop.store(true, Ordering::Relaxed);
            self.last_line = "Stopping".into();
        }
    }

    fn poll(&mut self) {
        while let Some(job) = &self.running {
            let message = match job.receive.try_recv() {
                Ok(message) => message,
                Err(mpsc::TryRecvError::Empty) => return,
                Err(mpsc::TryRecvError::Disconnected) => Message::Done(Err("an internal error. Your model and results are unchanged".into())),
            };
            let stopped = job.stop.load(Ordering::Relaxed);
            match message {
                Message::Log(line) => {
                    if !stopped {
                        self.last_line = line;
                    }
                    continue;
                }
                Message::Size(size) => {
                    if let Some(sizes) = &mut self.sizes {
                        sizes.add(size);
                    }
                    continue;
                }
                Message::Done(Ok(made)) => {
                    self.label = Some(format!("{}: {}", if made.finished.stopped { "Stopped" } else if made.finished.ready.is_some() { "Make Game-Ready" } else { "Retopologize" }, made.quads()));
                    if made.finished.stopped {
                        self.note = Some(("Stopped. This is the best result so far; Retopologize runs it to the end.".into(), false));
                    }
                    self.result = Some(made);
                    self.to_result = true;
                    (self.pending, self.preview, self.picked_spot) = (None, None, None);
                    self.show = Show::Split;
                }
                Message::Light(Ok(made)) => {
                    (self.preview, self.pending, self.picked_spot) = (Some(made), None, None);
                    self.to_result = true;
                    if self.show == Show::Original {
                        self.show = Show::Split;
                    }
                }
                Message::Light(Err(e)) if e != retopo::STOPPED => self.note = Some((format!("No lighter copy: {e}"), true)),
                Message::Done(Err(e)) | Message::SizesDone(Err(e)) | Message::Light(Err(e)) if e == retopo::STOPPED => self.note = Some(("Stopped before there was a result. Nothing changed.".into(), false)),
                Message::Done(Err(e)) | Message::SizesDone(Err(e)) => self.note = Some((format!("Retopology stopped: {e}"), true)),
                Message::SizesDone(Ok(())) if stopped => self.note = Some(("Stopped. The sizes worked out so far are on the slider.".into(), false)),
                Message::SizesDone(Ok(())) | Message::Light(Err(_)) => {}
                Message::Saved(Ok(text)) => self.note = Some((text, false)),
                Message::Saved(Err(e)) if e == retopo::STOPPED => self.note = Some(("Stopped: the LOD set is not complete.".into(), true)),
                Message::Saved(Err(e)) => self.note = Some((format!("Couldn't save: {e}"), true)),
            }
            self.running = None;
        }
    }

    // ------------------------------------------------------------------------------------------ History

    fn moment(&self) -> Moment {
        Moment { model: self.model.clone(), result: self.result.clone(), choices: self.prefs.choices.clone(), strokes: self.strokes.clone() }
    }

    /// Once a frame: whatever changed since the last step becomes a new one. A slider or a stroke counts when the button
    /// is let go, a typed number when it is entered.
    fn record(&mut self, ctx: &egui::Context) {
        if ctx.input(|i| i.pointer.any_down()) || ctx.wants_keyboard_input() {
            return;
        }
        let now = self.moment();
        let label = match self.history.now() {
            None => Some("Start".to_string()),
            Some(step) => now.change(&step.state),
        };
        let Some(label) = label else { return };
        self.history.push(self.label.take().unwrap_or(label), now);
        let limit = self.prefs.history;
        while limit > 0 && self.history.steps().len() > limit && self.history.drop_oldest() {}
        // One for one while memory is short: the list stops growing, and nothing more is lost than has to be.
        if mem::short() && self.history.steps().iter().any(|s| s.state.result.is_some()) && self.history.drop_oldest() {
            self.note = Some(("The computer is short of memory: the oldest History step was dropped.".into(), true));
        }
    }

    /// Show the History step the list is on now.
    fn restore(&mut self) {
        let Some(step) = self.history.now() else { return };
        let Moment { model, result, choices, strokes } = step.state.clone();
        if !same(&model, &self.model) {
            self.camera = model.as_ref().map(|m| Camera::of(m));
            self.screen = if model.is_some() { Screen::Model } else { Screen::Home };
        }
        (self.model, self.result, self.prefs.choices, self.strokes) = (model, result, choices, strokes);
        (self.pending, self.preview, self.picked_spot, self.label, self.note) = (None, None, None, None, None);
        self.drawing_now = false;
    }

    fn undo(&mut self) {
        if self.running.is_none() && self.history.undo().is_some() {
            self.restore();
        }
    }

    fn redo(&mut self) {
        if self.running.is_none() && self.history.redo().is_some() {
            self.restore();
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if self.screen == Screen::Batch || ctx.wants_keyboard_input() {
            return;
        }
        // the longer one first: Ctrl+Z also matches while Shift is held
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z)) {
            self.redo();
        } else if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Z)) {
            self.undo();
        }
    }

    fn history_section(&mut self, ui: &mut egui::Ui) {
        section(ui, "History");
        let idle = self.running.is_none();
        let (mut undo, mut redo, mut jump) = (false, false, None);
        ui.horizontal(|ui| {
            undo = ui.add_enabled(idle && self.history.can_undo(), egui::Button::new("Undo")).on_hover_text("Go back one step (Ctrl+Z).").clicked();
            redo = ui.add_enabled(idle && self.history.can_redo(), egui::Button::new("Redo")).on_hover_text("Do the undone step again (Ctrl+Shift+Z).").clicked();
        });
        egui::CollapsingHeader::new(RichText::new(format!("All steps ({})", self.history.steps().len())).color(MUTED)).id_salt("history").show(ui, |ui| {
            ui.add_enabled_ui(idle, |ui| {
                egui::ScrollArea::vertical().id_salt("history_list").max_height(180.0).show(ui, |ui| {
                    for (i, step) in self.history.steps().iter().enumerate().rev() {
                        let now = self.history.at() == Some(i);
                        if ui.selectable_label(now, format!("{}.  {}", i + 1, step.label)).on_hover_text("Go to this step. The others stay in the list.").clicked() && !now {
                            jump = Some(i);
                        }
                    }
                });
            });
            ui.horizontal(|ui| {
                ui.label("Steps kept");
                ui.add(egui::DragValue::new(&mut self.prefs.history).range(0..=usize::MAX).custom_formatter(|n, _| if n == 0.0 { "all that fit in memory".into() } else { format!("{n:.0}") })).on_hover_text("0 keeps every step while the computer has memory for it. A number keeps that many of the newest.");
            });
        });
        if undo {
            self.undo();
        } else if redo {
            self.redo();
        } else if let Some(i) = jump {
            self.history.jump(i);
            self.restore();
        }
    }

    // ------------------------------------------------------------------------------------------ Quad Size

    /// The sizes worked out, if they are for the model, options and loops there are now.
    fn sizes_now(&self) -> Option<&Sizes> {
        self.sizes.as_ref().filter(|s| self.model.as_ref().is_some_and(|m| Arc::ptr_eq(m, &s.model)) && s.choices == self.prefs.choices && s.strokes == self.strokes)
    }

    /// Work out the result at several sizes: the seven round the limit, or with `more` one between each two there are.
    fn start_sizes(&mut self, more: bool, ctx: &egui::Context) {
        let Some(model) = self.model.clone() else { return };
        let mut settings = self.settings();
        if let (true, Some(made)) = (self.prefs.choices.aim_for_count, &self.result) {
            settings.detail = made.finished.loss.clamp(ladder::LOWEST, ladder::HIGHEST); // round the result the face count gave
        }
        let details = match self.sizes_now() {
            Some(sizes) if more => ladder::between(&sizes.all.iter().map(|s| s.detail).collect::<Vec<_>>()),
            _ => {
                self.sizes = Some(Sizes { model: model.clone(), choices: self.prefs.choices.clone(), strokes: self.strokes.clone(), all: vec![] });
                ladder::details(settings.detail)
            }
        };
        self.spawn(ctx, "Working out sizes", move |tell| {
            let on_size = |r: ladder::Rung| tell(Message::Size(Size { detail: r.detail, made: Made::of(r.outcome) }));
            Message::SizesDone(ladder::run(&model.mesh, &settings, &details, on_size, |line| tell(Message::Log(line.trim().to_string()))))
        });
    }

    /// Where the slider stands among `stops`: on the size shown, else on the one nearest to the result's faces.
    fn stop_shown(&self, stops: &[Arc<Made>]) -> usize {
        let Some(shown) = self.preview.as_ref().or(self.result.as_ref()) else { return 0 };
        let miss = |m: &Arc<Made>| m.finished.check.faces.abs_diff(shown.finished.check.faces);
        stops.iter().position(|m| Arc::ptr_eq(m, shown)).or_else(|| (0..stops.len()).min_by_key(|&i| miss(&stops[i]))).unwrap_or(0)
    }

    /// The LOD set Save LOD set would write: the size on the slider, then about half the faces each time.
    fn lod_set(&self) -> Vec<Arc<Made>> {
        let stops = self.sizes_now().map(Sizes::stops).unwrap_or_default();
        let faces: Vec<usize> = stops.iter().map(|m| m.finished.check.faces).collect();
        ladder::lods(&faces, self.stop_shown(&stops), self.lod_levels).into_iter().map(|i| stops[i].clone()).collect()
    }

    fn save_lods(&mut self, dir: PathBuf, ctx: &egui::Context) {
        let (Some(model), set) = (self.model.clone(), self.lod_set()) else { return };
        let settings = self.settings();
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        self.spawn(ctx, "Saving the LOD set", move |tell| {
            let meshes: Vec<&io::Mesh> = set.iter().map(|m| &m.finished.mesh).collect();
            let saved = ladder::save_lods(&model.mesh, &meshes, &dir, &stem, &settings, &mut |line| tell(Message::Log(line.trim().to_string())));
            Message::Saved(saved.map(|files| {
                let names: Vec<String> = files.iter().map(|(p, n)| format!("{} ({} faces)", p.file_name().and_then(|f| f.to_str()).unwrap_or_default(), thousands(*n))).collect();
                format!("Saved in {}: {}.", dir.display(), names.join(", "))
            }))
        });
    }

    fn size_section(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        section(ui, "Quad size");
        let idle = self.running.is_none();
        let stops = self.sizes_now().map(Sizes::stops).unwrap_or_default();
        if stops.is_empty() {
            if ui.add_enabled(idle, egui::Button::new("Work out sizes")).on_hover_text("Make this result with smaller and bigger quads too, then slide between them. The result you have stays until you use another size.").clicked() {
                self.start_sizes(false, ctx);
            }
            return;
        }
        let mut at = self.stop_shown(&stops);
        if stops.len() > 1 {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Small").small().color(MUTED));
                if named(ui.add(egui::Slider::new(&mut at, 0..=stops.len() - 1).show_value(false)), "Quad size").on_hover_text("Slide from small quads (more faces, closer to the original) to big ones. The model shows each size as you move.").changed() {
                    self.preview = Some(stops[at].clone());
                    (self.pending, self.picked_spot) = (None, None);
                    if self.show == Show::Original {
                        self.show = Show::Split;
                    }
                }
                ui.label(RichText::new("Big").small().color(MUTED));
            });
        }
        if let (Some(shown), Some(result)) = (self.preview.clone().filter(|p| p.finished.light.is_none()), self.result.clone()) {
            let (a, b) = (&shown.finished, &result.finished);
            ui.label(RichText::new(shown.quads()).size(20.0).strong());
            ui.label(RichText::new(format!("View change {:.1}%, {} bad faces. Your result: {}, {:.1}%, {} bad.", a.loss, a.check.bad, result.quads(), b.loss, b.check.bad)).small().color(MUTED));
            ui.horizontal(|ui| {
                if ui.button("Use this size").on_hover_text("Make this size the result. Undo brings the other one back.").clicked() {
                    self.label = Some(format!("Quad size: {}", shown.quads()));
                    (self.result, self.preview) = (Some(shown.clone()), None);
                }
                if ui.button("Cancel").on_hover_text("Go back to your result.").clicked() {
                    self.preview = None;
                }
            });
        }
        if ui.add_enabled(idle, egui::Button::new("More sizes in between")).on_hover_text("Work out one more size between each two on the slider. You can do this again and again.").clicked() {
            self.start_sizes(true, ctx);
        }
        ui.horizontal(|ui| {
            ui.label("LOD levels");
            ui.add(egui::DragValue::new(&mut self.lod_levels).range(1..=usize::MAX).speed(0.05)).on_hover_text("How many files the LOD set has, each with about half the faces of the one before.");
        });
        let (set, target) = (self.lod_set(), self.prefs.choices.settings(true).export);
        let counts: Vec<String> = set.iter().enumerate().map(|(n, m)| format!("LOD{n} {}", thousands(target.faces_in(&m.finished.mesh)))).collect();
        ui.add(egui::Label::new(RichText::new(format!("{} {}", counts.join(", "), if target.faces_in(&set[0].finished.mesh) > set[0].finished.check.faces { "triangles" } else { "faces" })).small()).wrap());
        if set.len() < self.lod_levels {
            ui.add(egui::Label::new(RichText::new(format!("Only {} of {} levels: no more sizes this side of the slider. More sizes in between can add some.", set.len(), self.lod_levels)).small().color(AMBER)).wrap());
        }
        if ui.add_enabled(idle, egui::Button::new("Save LOD set")).on_hover_text("Save the size on the slider and smaller ones as NAME_LOD0, NAME_LOD1, NAME_LOD2 in a folder you choose.").clicked() {
            if let Some(dir) = gui_agent::pick_folder(rfd::FileDialog::new()) {
                let stem = self.model.as_ref().and_then(|m| m.path.file_stem()).and_then(|s| s.to_str()).unwrap_or("model").to_string();
                if may_replace(&ladder::lod_paths(&dir, &stem, set.len(), &self.settings())) {
                    self.save_lods(dir, ctx);
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------ Reduce for Games

    fn start_lighter(&mut self, ctx: &egui::Context) {
        let Some(model) = self.model.clone() else { return };
        let (choice, settings) = (self.lighter, self.settings());
        let options = lighter::Options { close: if choice.close_gaps { f64::INFINITY } else { 0.0 }, unit: settings.export.scale, ..Default::default() };
        let work = match &self.lighter_work {
            Some((m, o, work)) if Arc::ptr_eq(m, &model) && *o == options => work.clone(),
            _ => Arc::default(),
        };
        self.lighter_work = Some((model.clone(), options, work.clone()));
        self.spawn(ctx, "Making a lighter copy", move |tell| {
            let started = std::time::Instant::now();
            let run = || {
                let mut held = work.lock().unwrap_or_else(|broken| broken.into_inner());
                // taken out while it works: a stopped run is not used again
                let mut lighter = match held.take() {
                    Some(lighter) => lighter,
                    None => Lighter::new(&model.mesh, options)?,
                };
                let light = lighter.size(choice.size())?;
                *held = Some(lighter);
                tell(Message::Log("Measuring the view change".into()));
                Ok(Made::light(light, &model.mesh, settings.pixels, settings.gpu, started.elapsed().as_secs_f64()))
            };
            Message::Light(run())
        });
    }

    /// The lighter copy shown, and the smaller ones of the set, saved as NAME_LOD0, NAME_LOD1...
    fn save_lighter_set(&mut self, dir: PathBuf, ctx: &egui::Context) {
        let Some((model, _, work)) = self.lighter_work.clone() else { return };
        let Some(first) = self.light_shown().and_then(|m| m.finished.light.clone()) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string();
        let (settings, levels) = (self.settings(), self.lod_levels);
        self.spawn(ctx, "Saving the lighter copies", move |tell| {
            let run = || {
                let mut held = work.lock().unwrap_or_else(|broken| broken.into_inner());
                let mut lighter = held.take().ok_or("make the lighter copy again first")?;
                let mut target = settings.export.clone();
                target.triangulate = true;
                let sizes = lighter::halves(first.mesh.faces(), levels);
                let mut names = Vec::new();
                for (n, path) in ladder::lod_paths(&dir, &stem, sizes.len(), &settings).into_iter().enumerate() {
                    let light = if n == 0 { first.clone() } else { lighter.size(lighter::Size::Triangles(sizes[n]))? };
                    lighter::save(&light, &path, &target, &mut |line| tell(Message::Log(line.trim().into())))?;
                    names.push(format!("{} ({} triangles{})", path.file_name().and_then(|f| f.to_str()).unwrap_or_default(), thousands(light.mesh.faces()), if light.textures_fit() || light.mesh.uv.is_empty() { "" } else { ", textures no longer fit" }));
                }
                *held = Some(lighter);
                Ok(format!("Saved in {}: {}.", dir.display(), names.join(", ")))
            };
            Message::Saved(run())
        });
    }

    /// The lighter copy on screen: the one being tried, else the result when that is one.
    fn light_shown(&self) -> Option<&Arc<Made>> {
        self.preview.as_ref().or(self.result.as_ref()).filter(|m| m.finished.light.is_some())
    }

    fn lighter_section(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.add_space(8.0);
        let open = self.light_shown().is_some();
        egui::CollapsingHeader::new("Reduce for Games").id_salt("lighter").default_open(open).show(ui, |ui| {
            let Some(model) = self.model.clone() else { return };
            let idle = self.running.is_none();
            ui.add(egui::Label::new(RichText::new("A lighter copy of a model that already looks right: triangles, with its own UVs, materials and textures.").small().color(MUTED)).wrap());
            let c = &mut self.lighter;
            ui.horizontal(|ui| {
                ui.selectable_value(&mut c.by_distance, false, "By size").on_hover_text("Ask for a share of the model's triangles.");
                ui.selectable_value(&mut c.by_distance, true, "By distance").on_hover_text("Ask for the fewest triangles whose shape can't be told apart from the model's in a headset, from this far away.");
            });
            if c.by_distance {
                named(ui.add(egui::DragValue::new(&mut c.metres).range(0.01..=f64::INFINITY).speed(0.05).suffix(" m away")), "Distance").on_hover_text("Takes the model to be in metres, after the scale of the engine you send it to. Counts shape only: a change in shading or texture can be seen from further away.");
            } else {
                named(ui.add(egui::Slider::new(&mut c.percent, 0.1..=100.0).logarithmic(true).suffix("%").max_decimals(1)), "Size").on_hover_text("The share of the model's triangles to keep.");
            }
            ui.checkbox(&mut c.close_gaps, "Close small gaps").on_hover_text("Lets small gaps and tunnels close where that changes the shape least. For models full of tiny holes, which can't get light otherwise.");
            if ui.add_enabled(idle, egui::Button::new("Make lighter copy")).on_hover_text("Shows the copy next to the model. Nothing changes until you press Apply. Another size of the same model is quicker.").clicked() {
                self.start_lighter(ctx);
            }
            let Some(shown) = self.light_shown().cloned() else { return };
            let light = shown.finished.light.as_ref().unwrap();
            ui.label(RichText::new(format!("{} triangles", thousands(light.mesh.faces()))).size(20.0).strong());
            let from: usize = model.mesh.indptr.windows(2).map(|w| (w[1] - w[0]).saturating_sub(2).max(0) as usize).sum();
            let mut words = format!("from {}. The change of shape can be seen from nearer than {}. View change {:.1}%.", thousands(from), lighter::metres(light.seen_from), shown.finished.loss);
            if light.gaps > 0 {
                words += &format!(" {} small gaps closed.", thousands(light.gaps));
            }
            ui.add(egui::Label::new(RichText::new(words).small().color(MUTED)).wrap());
            if !light.mesh.uv.is_empty() && !light.textures_fit() {
                ui.add(egui::Label::new(RichText::new(format!("The textures sit wrong on {:.0}% of the surface at this size. Choose a bigger size, or bake a new map.", 100.0 * light.wrong)).small().color(AMBER)).wrap());
            }
            if self.preview.is_some() {
                let buttons = ui.horizontal(|ui| {
                    if ui.button("Apply").on_hover_text("Make this copy the result. Undo brings the other one back.").clicked() {
                        self.label = Some(format!("Lighter copy: {} triangles", thousands(light.mesh.faces())));
                        (self.result, self.preview) = (Some(shown.clone()), None);
                    }
                    if ui.button("Cancel").on_hover_text("Go back to what you had.").clicked() {
                        self.preview = None;
                    }
                }).response;
                if std::mem::take(&mut self.to_result) {
                    buttons.scroll_to_me(None);
                }
            }
            ui.horizontal(|ui| {
                named(ui.add(egui::DragValue::new(&mut self.lod_levels).range(1..=usize::MAX).speed(0.05).suffix(" levels")), "Levels").on_hover_text("How many files, each with half the triangles of the one before.");
                if ui.add_enabled(idle && self.lighter_work.as_ref().is_some_and(|w| Arc::ptr_eq(&w.0, &model)), egui::Button::new("Save as LOD set")).on_hover_text("Save this copy and smaller ones as NAME_LOD0, NAME_LOD1, NAME_LOD2 in a folder you choose.").clicked() {
                    self.ask_lighter_folder(light.mesh.faces(), ctx);
                }
            });
        });
    }

    fn ask_lighter_folder(&mut self, triangles: usize, ctx: &egui::Context) {
        let (Some(model), Some(dir)) = (&self.model, gui_agent::pick_folder(rfd::FileDialog::new())) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        if may_replace(&ladder::lod_paths(&dir, stem, lighter::halves(triangles, self.lod_levels).len(), &self.settings())) {
            self.save_lighter_set(dir, ctx);
        }
    }

    fn save(&mut self) {
        let (Some(model), Some(Made { finished, .. })) = (&self.model, self.result.as_deref()) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        let mut settings = self.prefs.choices.settings(true);
        if finished.ready.is_some() {
            settings = settings::Settings { export: settings.export.clone(), ..game_ready::settings(&settings) }; // its UVs are new: its maps are baked again
        }
        let target = settings.export.clone();
        let ext = target.format.ext();
        let mut dialog = rfd::FileDialog::new().add_filter(ext, &[ext]).set_file_name(format!("{stem}_curiomesh.{ext}"));
        if let Some(folder) = model.path.parent() {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = gui_agent::save_file(dialog, ext) {
            // ponytail: a bake runs here on the window's thread (a few seconds at 2048); move it to a worker if that's too long.
            let mut said = Vec::new();
            let mut log = |line: &str| said.push(line.trim().to_string());
            let saved = match &finished.light {
                Some(light) => lighter::save(light, &path, &export::Target { triangulate: true, ..target }, &mut log),
                None => settings::write(&model.mesh, &finished.mesh, &path, &settings, &mut log),
            };
            let extra = said.iter().map(|l| format!(" {l}")).collect::<String>();
            self.note = Some(match saved {
                Ok(1) | Ok(0) => (format!("Saved {}.{extra}", path.display()), false),
                Ok(n) => (format!("Saved {n} pieces next to {}.{extra}", path.display()), false),
                Err(e) => (format!("Couldn't save: {e}"), true),
            });
        }
    }

    /// Redo spot `i` (applied at once) or Keep original there (shown first, applied with Apply).
    fn fix_spot(&mut self, i: usize, keep: bool) {
        let (Some(model), Some(Made { finished, .. })) = (&self.model, self.result.as_deref()) else { return };
        let spot = &finished.check.spots[i].faces;
        let done = if keep { fix::keep_original(&model.mesh, &finished.mesh, spot) } else { fix::redo_spot(&model.mesh, &finished.mesh, spot) };
        match done {
            Err(e) => self.note = Some((format!("Not fixed: {e}. The result is unchanged."), true)),
            Ok(done) if keep => {
                let drawable = Drawable::of(&done.mesh);
                self.pending = Some((done, drawable));
            }
            Ok(done) => self.apply_fix(done),
        }
    }

    fn apply_fix(&mut self, done: fix::Fixed) {
        let (Some(model), Some(before)) = (&self.model, &self.result) else { return };
        // ponytail: the view change is measured on this thread; a few seconds on a model of millions of faces.
        let settings = self.prefs.choices.settings(true);
        let loss = retopo::measure(&model.mesh, &done.mesh, settings.pixels, settings.gpu, settings.baked);
        self.note = Some((format!("Spot fixed: {} faces there now, {} before. Bad faces {} -> {}.", done.faces_after, done.faces_before, done.bad_before, done.bad_after), false));
        self.label = Some(SPOT_FIXED.into());
        self.result = Some(Made::new(Finished { check: issues::check(&done.mesh), mesh: done.mesh, loss, seconds: before.finished.seconds, ..Default::default() }));
        (self.picked_spot, self.pending) = (None, None);
    }

    fn save_report(&mut self) {
        let (Some(model), Some(Made { finished, .. })) = (&self.model, self.result.as_deref()) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        if let Some(path) = gui_agent::save_file(rfd::FileDialog::new().add_filter("JSON", &["json"]).set_file_name(format!("{stem}_issues.json")), "json") {
            let report = serde_json::json!({"source_faces": model.mesh.faces(), "faces": finished.check.faces, "loss": finished.loss, "seconds": finished.seconds, "check": finished.check.to_json(200)});
            self.note = Some(match std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()) {
                Ok(()) => (format!("Saved {}", path.display()), false),
                Err(e) => (format!("Couldn't save: {e}"), true),
            });
        }
    }
}

/// What the next lighter copy is asked to be.
#[derive(Clone, Copy)]
struct LighterChoice {
    by_distance: bool,
    percent: f64,
    metres: f64,
    close_gaps: bool,
}

impl Default for LighterChoice {
    fn default() -> Self {
        LighterChoice { by_distance: false, percent: 50.0, metres: 3.0, close_gaps: false }
    }
}

impl LighterChoice {
    fn size(&self) -> lighter::Size {
        if self.by_distance { lighter::Size::From(self.metres) } else { lighter::Size::Share(self.percent / 100.0) }
    }
}

/// Asks before files that are there already are written over.
fn may_replace(paths: &[PathBuf]) -> bool {
    let there: usize = paths.iter().map(|p| export::already_there(p)).sum();
    there == 0 || gui_agent::may_replace(there).unwrap_or_else(|| rfd::MessageDialog::new().set_title("Save LOD set").set_description(format!("{there} of these files are already in that folder. Replace them?")).set_buttons(rfd::MessageButtons::YesNo).show() == rfd::MessageDialogResult::Yes)
}

fn style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = PANEL;
    visuals.window_fill = PANEL;
    visuals.extreme_bg_color = SLATE;
    visuals.faint_bg_color = Color32::from_rgb(44, 46, 53);
    visuals.override_text_color = Some(TEXT);
    visuals.selection.bg_fill = Color32::from_rgb(92, 66, 30);
    visuals.selection.stroke = Stroke::new(1.0, AMBER);
    visuals.hyperlink_color = BLUE;
    for w in [&mut visuals.widgets.inactive, &mut visuals.widgets.noninteractive] {
        w.bg_stroke = Stroke::new(1.0, LINE);
        w.corner_radius = CornerRadius::same(6);
    }
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(48, 51, 58);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(58, 61, 69);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BLUE);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);
    ctx.set_visuals(visuals);
    ctx.style_mut(|s| {
        s.text_styles.insert(TextStyle::Heading, FontId::proportional(22.0));
        s.text_styles.insert(TextStyle::Body, FontId::proportional(15.0));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(15.0));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(12.5));
        s.spacing.item_spacing = Vec2::new(8.0, 8.0);
        s.spacing.button_padding = Vec2::new(12.0, 6.0);
    });
}

/// The add-on's panel icons (icons/, CC0, drawn for CurioMesh), so the app and the add-on look like one product.
fn icon(ctx: &egui::Context, name: &str) -> egui::TextureHandle {
    let bytes: &[u8] = match name {
        "use_game" => include_bytes!("../../icons/use_game.png"),
        "use_scan" => include_bytes!("../../icons/use_scan.png"),
        "use_lowpoly" => include_bytes!("../../icons/use_lowpoly.png"),
        "use_sculpt" => include_bytes!("../../icons/use_sculpt.png"),
        "use_animation" => include_bytes!("../../icons/use_animation.png"),
        "use_auto" => include_bytes!("../../icons/use_auto.png"),
        "status_good" => include_bytes!("../../icons/status_good.png"),
        "status_check" => include_bytes!("../../icons/status_check.png"),
        _ => include_bytes!("../../icons/status_bad.png"),
    };
    let id = format!("icon:{name}");
    if let Some(texture) = ctx.data(|d| d.get_temp::<egui::TextureHandle>(egui::Id::new(&id))) {
        return texture;
    }
    let image = image::load_from_memory(bytes).map(|i| i.to_rgba8()).unwrap_or_else(|_| image::RgbaImage::new(1, 1));
    let color = egui::ColorImage::from_rgba_unmultiplied([image.width() as usize, image.height() as usize], image.as_raw());
    let texture = ctx.load_texture(&id, color, egui::TextureOptions::LINEAR);
    ctx.data_mut(|d| d.insert_temp(egui::Id::new(&id), texture.clone()));
    texture
}

/// Which icon a use (a preset's key) shows.
fn use_icon(key: &str) -> &'static str {
    match key {
        "game-asset" => "use_game",
        "scan" => "use_scan",
        "low-poly" => "use_lowpoly",
        "sculpt-base" => "use_sculpt",
        "animation" => "use_animation",
        _ => "use_auto",
    }
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(14.0);
    ui.label(RichText::new(title).size(13.5).color(MUTED));
}

fn thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frame(ctx);
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        self.agent_input(ctx, raw);
    }
}

impl App {
    /// One frame of the whole window. The tests run it without one.
    fn frame(&mut self, ctx: &egui::Context) {
        self.poll();
        self.batch.poll();
        self.shortcuts(ctx);
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            self.drop_files(dropped, ctx);
        }
        if self.screen == Screen::Model && self.model.is_none() {
            self.screen = Screen::Home;
        }
        self.top_bar(ctx);
        match self.screen {
            Screen::Home => self.home(ctx),
            Screen::Model => {
                self.side_panel(ctx);
                self.viewport(ctx);
            }
            Screen::Batch => {
                self.batch_panel(ctx);
                self.batch_view(ctx);
            }
        }
        let mut replay = false;
        gui_guide::guide_window(ctx, &mut self.guide_open, &mut self.guide_topic, &mut replay);
        if replay {
            (self.tour, self.screen, self.guide_open) = (Some(0), Screen::Home, false);
        }
        if let (Some(step), Screen::Home, false) = (self.tour, self.screen, self.guide_open) {
            let mut step = step;
            let over = gui_guide::tour(ctx, &mut step, &mut self.tour_forget);
            self.tour = match over {
                Some(forget) => {
                    self.prefs.tour_done |= forget;
                    None
                }
                None => Some(step),
            };
        }
        self.record(ctx);
        let now = self.prefs.to_json().to_string();
        if now != self.saved {
            self.prefs.save();
            self.saved = now;
        }
        self.screenshot(ctx);
        self.agent_turn(ctx);
    }
}

const SIDE: f32 = 336.0;

fn side_frame() -> egui::Frame {
    egui::Frame::new().fill(PANEL).inner_margin(egui::Margin { left: 24, right: 18, top: 8, bottom: 16 })
}

/// Gives a control without words of its own a name, for screen readers and agents.
fn named(response: egui::Response, name: &str) -> egui::Response {
    response.ctx.accesskit_node_builder(response.id, |node| node.set_label(name));
    response
}

fn big_button(ui: &mut egui::Ui, text: &str, primary: bool) -> egui::Response {
    let button = if primary {
        egui::Button::new(RichText::new(text).size(17.0).strong().color(SLATE)).fill(AMBER)
    } else {
        egui::Button::new(RichText::new(text).size(17.0).strong()).stroke(Stroke::new(1.5, AMBER))
    };
    ui.add_sized([ui.available_width(), 46.0], button.corner_radius(8.0))
}

impl App {
    fn top_bar(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("bar").exact_height(46.0).frame(egui::Frame::new().fill(SLATE).inner_margin(egui::Margin { left: 18, right: 14, top: 0, bottom: 0 })).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                let (bar, _) = ui.allocate_exact_size(Vec2::new(5.0, 24.0), Sense::hover());
                ui.painter().rect_filled(bar, 0.0, RED); // the brand's red edge, as on the project's cover image
                ui.label(RichText::new("CurioMesh").size(19.0).strong());
                ui.add_space(18.0);
                let mut go = self.screen;
                ui.selectable_value(&mut go, Screen::Home, "Home").on_hover_text("Choose what the model is for, and open models.");
                if self.model.is_some() {
                    ui.selectable_value(&mut go, Screen::Model, "Model").on_hover_text("The model you opened: compare it with its result.");
                }
                ui.selectable_value(&mut go, Screen::Batch, "Batch").on_hover_text("Run many models, one after another.");
                self.screen = go;
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add(egui::Button::new(RichText::new("Guide").strong()).stroke(Stroke::new(1.0, AMBER))).on_hover_text("A guide to every part of the app.").clicked() {
                        self.guide_open = !self.guide_open;
                    }
                });
            });
        });
    }

    fn pick(&mut self, ctx: &egui::Context) {
        if let Some(path) = gui_agent::pick_file(rfd::FileDialog::new().add_filter("3D models", &curiomesh::batch::READABLE)) {
            self.open(path, ctx);
        }
    }

    // ------------------------------------------------------------------------------------------ the start screen

    fn home(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().frame(egui::Frame::new().fill(SLATE).inner_margin(egui::Margin::symmetric(24, 12))).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                let width = ui.available_width().min(1040.0);
                ui.horizontal_top(|ui| {
                    ui.add_space(((ui.available_width() - width) / 2.0).max(0.0));
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.label(RichText::new("Clean quads from heavy models").size(30.0).strong());
                        ui.label(RichText::new("Choose what your model is for, then add it. CurioMesh keeps how it looks and drops the faces it doesn't need.").color(MUTED));
                        ui.add_space(14.0);
                        ui.columns(2, |cols| {
                            cols[0].label(RichText::new("1   What is it for?").size(17.0).strong().color(AMBER));
                            cols[0].add_space(4.0);
                            let top_down = egui::Layout::top_down(egui::Align::Min);
                            cols[0].with_layout(top_down, |ui| self.settings_ui(ui, true, true, false));
                            cols[1].with_layout(top_down, |ui| self.add_models(ui, ctx));
                        });
                    });
                });
            });
        });
    }

    fn add_models(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.label(RichText::new("2   Add your models").size(17.0).strong().color(AMBER));
        ui.add_space(4.0);
        if big_button(ui, "Open Model...", true).on_hover_text("Choose one OBJ, glTF, GLB or PLY file and retopologize it.").clicked() {
            self.pick(ctx);
        }
        if big_button(ui, "Batch a Folder...", false).on_hover_text("Choose a folder. Every model inside it is retopologized with these settings.").clicked() {
            if let Some(dir) = gui_agent::pick_folder(rfd::FileDialog::new()) {
                self.batch.add([dir]);
                self.screen = Screen::Batch;
            }
        }
        let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 74.0), Sense::hover());
        ui.painter().rect_stroke(rect, 8.0, Stroke::new(1.0, LINE), StrokeKind::Inside);
        ui.painter().text(rect.center() - Vec2::new(0.0, 9.0), Align2::CENTER_CENTER, "or drop files or a folder here", FontId::proportional(15.0), TEXT);
        ui.painter().text(rect.center() + Vec2::new(0.0, 12.0), Align2::CENTER_CENTER, "OBJ, glTF, GLB, PLY, STL.  One file opens. Several go to a batch.", FontId::proportional(12.5), MUTED);
        response.on_hover_text("Drop files anywhere in this window.");
        if let Some((text, error)) = &self.note {
            ui.label(RichText::new(text).color(if *error { RED } else { GREEN }));
        }
        ui.add_space(6.0);
        ui.label(RichText::new("Recent").size(13.5).color(MUTED));
        if self.prefs.recent.is_empty() {
            ui.label(RichText::new("Models you open will show up here.").small().color(MUTED));
        }
        let mut open = None;
        for path in self.prefs.recent.clone() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
            let folder = path.parent().map(|p| p.display().to_string()).unwrap_or_default();
            let exists = path.exists();
            ui.horizontal(|ui| {
                let r = ui.add_enabled(exists, egui::Button::new(RichText::new(&name).color(if exists { TEXT } else { MUTED })).frame(false));
                if r.on_hover_text(if exists { path.display().to_string() } else { "This file has moved or been deleted.".into() }).on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    open = Some(path.clone());
                }
                ui.add(egui::Label::new(RichText::new(folder).small().color(MUTED)).truncate());
            });
        }
        if let Some(path) = open {
            self.open(path, ctx);
        }
        ui.add_space(10.0);
        if ui.button("New here? Read the guide").on_hover_text("Open the guide to every part of the app.").clicked() {
            self.guide_open = true;
        }
    }

    // ------------------------------------------------------------------------------------------ settings, shared

    /// The settings every run uses, on the start screen, beside a model and beside a batch. `count_ok` is false in a
    /// batch, where one face count can't suit every model.
    fn settings_ui(&mut self, ui: &mut egui::Ui, enabled: bool, count_ok: bool, compact: bool) {
        let no_uvs = self.model.as_ref().is_some_and(|m| m.mesh.uv.is_empty());
        let c = &mut self.prefs.choices;
        ui.add_enabled_ui(enabled, |ui| {
            if compact {
                // Beside a model the presets fold into a list, to leave room for the result.
                let preset = egui::ComboBox::from_id_salt("preset").width(ui.available_width() - 8.0).selected_text(c.label()).show_ui(ui, |ui| {
                    for (key, label, words) in gui_prefs::uses() {
                        if ui.selectable_label(c.preset == key, label).on_hover_text(words).clicked() {
                            c.pick(key);
                        }
                    }
                }).response;
                named(preset, "What it's for").on_hover_text("What the model is for. This sets how much of the view may change.");
                let words = gui_prefs::uses().into_iter().find(|u| u.0 == c.preset).map_or("", |u| u.2);
                let texture = icon(ui.ctx(), use_icon(&c.preset));
                ui.horizontal(|ui| {
                    ui.add(egui::Image::new(&texture).fit_to_exact_size(Vec2::splat(28.0)));
                    ui.add(egui::Label::new(RichText::new(words).small().color(MUTED)).wrap());
                });
            }
            for (key, label, words) in gui_prefs::uses().into_iter().filter(|_| !compact) {
                let chosen = c.preset == key;
                let frame = egui::Frame::new()
                    .fill(if chosen { Color32::from_rgb(52, 45, 36) } else { Color32::from_rgb(44, 46, 53) })
                    .stroke(Stroke::new(if chosen { 1.5 } else { 1.0 }, if chosen { AMBER } else { LINE }))
                    .corner_radius(8.0)
                    .inner_margin(egui::Margin::symmetric(10, 6));
                let texture = icon(ui.ctx(), use_icon(key));
                let shown = frame.show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.add(egui::Image::new(&texture).fit_to_exact_size(Vec2::splat(36.0)));
                        ui.add_space(4.0);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.label(RichText::new(label).strong().color(if chosen { AMBER } else { TEXT }));
                            ui.add(egui::Label::new(RichText::new(words).small().color(MUTED)).wrap());
                        });
                    });
                });
                let response = ui.interact(shown.response.rect, ui.id().with(key), Sense::click());
                response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::Button, enabled, chosen, label));
                if response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("{words}. Click to use it.")).clicked() {
                    c.pick(key);
                }
                ui.add_space(-2.0);
            }
            if c.preset == CUSTOM {
                named(ui.add(egui::Slider::new(&mut c.custom_detail, 0.5..=15.0).suffix("% may change").step_by(0.5)), "Most view change").on_hover_text("The most the view may change. Lower keeps more faces and detail.");
            }
            section(ui, "Options");
            if count_ok {
                ui.checkbox(&mut c.aim_for_count, "Aim for a face count instead").on_hover_text("Ask for about this many faces and ignore the view-change limit. Good for a fixed budget.");
                if c.aim_for_count {
                    named(ui.add(egui::DragValue::new(&mut c.count).range(24..=5_000_000).speed(50.0).suffix(" faces")), "Face count").on_hover_text("About how many faces the result should have.");
                }
            } else {
                ui.label(RichText::new("A fixed face count suits one model, so a batch uses the limit above.").small().color(MUTED));
            }
            ui.horizontal(|ui| {
                ui.label("Tidy Up");
                ui.label(RichText::new("More detail").small().color(MUTED));
                named(ui.add(egui::Slider::new(&mut c.tidy, 0.0..=1.0).step_by(0.5).show_value(false)), "Tidy Up").on_hover_text("Tidy Up: fewer poles at about the same faces. Messy patches round poles are redrawn as plain grids, and kept only if the view changes at most 1 point more. Off at the left, one round in the middle, two rounds and spun edges at the right.");
                ui.label(RichText::new("Tidier").small().color(MUTED));
            });
            ui.checkbox(&mut c.rows, "Even rows on smooth parts").on_hover_text("Smooth parts are also tried as even rows of quads, and keep them when the view still holds and no bad faces come in.");
            let more = |ui: &mut egui::Ui, c: &mut gui_prefs::Choices| {
            ui.horizontal(|ui| {
                ui.label("Measuring detail");
                egui::ComboBox::from_id_salt("pixels").selected_text(match c.pixels { 0..=160 => "Quick", 161..=224 => "Normal", _ => "Fine" }).show_ui(ui, |ui| {
                    for (name, pixels) in [("Quick", 128), ("Normal", 192), ("Fine", 256)] {
                        ui.selectable_value(&mut c.pixels, pixels, name);
                    }
                }).response.on_hover_text("How big the camera pictures are when the view change is measured. Fine sees smaller differences and takes longer.");
            });
            ui.horizontal(|ui| {
                ui.label("Mirror");
                let name = |m: Mirror| match m { Mirror::Off => "Off", Mirror::Auto => "Auto", Mirror::Axis(0) => "X", Mirror::Axis(1) => "Y", _ => "Z" };
                egui::ComboBox::from_id_salt("mirror").selected_text(name(c.mirror)).show_ui(ui, |ui| {
                    for m in [Mirror::Off, Mirror::Auto, Mirror::Axis(0), Mirror::Axis(1), Mirror::Axis(2)] {
                        ui.selectable_value(&mut c.mirror, m, name(m));
                    }
                }).response.on_hover_text("For a symmetric model: solve one half and mirror it, so both sides match. Auto looks for the plane and skips models that are not symmetric.");
            });
            ui.horizontal(|ui| {
                ui.label("Send to");
                let engines = export::engines();
                let label = engines.iter().find(|e| e.0 == c.engine).map_or("Plain OBJ", |e| e.1);
                egui::ComboBox::from_id_salt("engine").selected_text(label).show_ui(ui, |ui| {
                    ui.selectable_value(&mut c.engine, String::new(), "Plain OBJ").on_hover_text("An OBJ file with the quads as they are.");
                    for (key, label, words, _) in engines {
                        ui.selectable_value(&mut c.engine, key.to_string(), label).on_hover_text(words);
                    }
                }).response.on_hover_text("The game engine the file is for. This sets the file type, triangles and size limits.");
            });
            ui.checkbox(&mut c.baked, "Judge as baked (normal map)").on_hover_text("For a model that will get a normal map baked from the original, such as a scan: fine bumps the map will paint back don't count, moved outlines and shading do. Far fewer faces on rough surfaces. Scan Cleanup turns it on.");
            ui.checkbox(&mut c.keep_uvs, "Keep the UVs").on_hover_text("Give the result the model's own UVs, so its textures fit the result too.");
            if c.keep_uvs && !c.new_uvs && !no_uvs {
                ui.checkbox(&mut c.keep_seams, "Keep every UV seam").on_hover_text("Seam Fit Exact: every UV seam of the model stays a line of edges in the result, so no face crosses one and the texture fits exactly. Can cost several times the faces. Rows, evening out, Tidy Up and mirroring are left out.");
            }
            ui.checkbox(&mut c.new_uvs, "New UVs").on_hover_text("Unwrap the result afresh: few cuts, put where the camera sees least, with the rows of quads kept straight. A model without UVs gets these whenever UVs are needed.");
            if c.new_uvs || (no_uvs && (c.keep_uvs || c.bake_normal || c.bake_color)) {
                ui.horizontal(|ui| {
                    ui.label("Stretch allowed");
                    // the slider's end is for feel only: a higher number can be typed
                    ui.add(egui::Slider::new(&mut c.uv.stretch_allowed, 0.0..=300.0).suffix("%").step_by(5.0).clamping(egui::SliderClamping::Never)).on_hover_text("How far an island may stretch to stay in one piece. Lower gives more, flatter islands and more cuts.");
                });
                c.uv.stretch_allowed = c.uv.stretch_allowed.max(0.0);
                ui.horizontal(|ui| {
                    ui.label("Texture size");
                    egui::ComboBox::from_id_salt("uv_texture").selected_text(format!("{0} x {0}", c.uv.texture_px)).show_ui(ui, |ui| {
                        for size in [512, 1024, 2048, 4096, 8192] {
                            ui.selectable_value(&mut c.uv.texture_px, size, format!("{size} x {size}"));
                        }
                    }).response.on_hover_text("The page the islands are packed on: they sit on whole pixels of it, with a gap that stays clean in mip-maps.");
                });
                ui.horizontal(|ui| {
                    ui.label("Hidden parts get");
                    ui.add(egui::Slider::new(&mut c.uv.hidden_pct, 0.0..=100.0).suffix("%").step_by(5.0)).on_hover_text("Surfaces the camera never sees get this share of the pixels, so what is seen gets more.");
                });
                ui.checkbox(&mut c.uv.all_sides, "Seen from all sides").on_hover_text("Off: the underside counts less when deciding what is seen.");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut c.uv_keep_going, "Keep going").on_hover_text("Pack the page again with more effort while a pass still fills it better. It stops by itself when a pass gains nothing, or at the time limit.");
                    if c.uv_keep_going {
                        ui.label("for at most");
                        ui.add(egui::DragValue::new(&mut c.uv_time).range(0.0..=f64::INFINITY).speed(5.0).suffix(" s")).on_hover_text("How long Keep going may take. 0 is no limit. Later passes search much harder and can take minutes each.");
                    }
                });
            }
            ui.horizontal(|ui| {
                ui.label("Bake");
                ui.checkbox(&mut c.bake_normal, "Normal map").on_hover_text("The model's surface detail as a normal map on the result's UVs, saved as a PNG next to the result.");
                ui.checkbox(&mut c.bake_color, "Colour").on_hover_text("The model's colour texture painted onto the result's UVs, saved as a PNG next to the result.");
            });
            if c.bake_normal || c.bake_color {
                ui.horizontal(|ui| {
                    ui.label("Map size");
                    egui::ComboBox::from_id_salt("bake_size").selected_text(format!("{0} x {0}", c.bake_size)).show_ui(ui, |ui| {
                        for size in [1024, 2048, 4096] {
                            ui.selectable_value(&mut c.bake_size, size, format!("{size} x {size}"));
                        }
                    }).response.on_hover_text("Pixels per side of the baked maps.");
                });
            }
            if no_uvs && !c.new_uvs && (c.keep_uvs || c.bake_normal || c.bake_color) {
                ui.label(RichText::new("This model has no UVs, so the result gets New UVs.").small().color(MUTED));
            }
            ui.checkbox(&mut c.gpu, "Use the graphics card").on_hover_text("Draw the camera pictures on the graphics card. Faster. Turn it off if it fails on your computer.");
            };
            if compact {
                // Beside a model these fold away, so Retopologize and the result stay in view.
                let summary = format!("More options ({}, mirror {})", export::engines().iter().find(|e| e.0 == c.engine).map_or("plain OBJ", |e| e.1), match c.mirror { Mirror::Off => "off", Mirror::Auto => "auto", _ => "on" });
                egui::CollapsingHeader::new(RichText::new(summary).color(MUTED)).id_salt("more_options").show(ui, |ui| more(ui, c));
            } else {
                more(ui, c);
            }
        });
    }

    // ------------------------------------------------------------------------------------------ one model

    fn side_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("controls").exact_width(SIDE).resizable(false).frame(side_frame()).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                self.model_section(ui, ctx);
                if self.model.is_some() {
                    section(ui, "What it's for");
                    let idle = self.running.is_none();
                    self.settings_ui(ui, idle, true, true);
                    self.loops_section(ui, idle);
                    ui.add_space(12.0);
                    if idle {
                        let button = egui::Button::new(RichText::new("Retopologize").size(16.0).strong().color(SLATE)).fill(AMBER).corner_radius(8.0);
                        if ui.add_sized([ui.available_width(), 40.0], button).on_hover_text("Make the new quad mesh with these settings.").clicked() {
                            self.start(ctx);
                        }
                        ui.horizontal(|ui| {
                            if ui.button("Make Game-Ready").on_hover_text("Everything in one go, with the settings above: the quad mesh, new UVs, baked normal and colour maps, and lighter levels, saved as .glb files in a folder you choose. Then it says whether they are ready.").clicked() {
                                self.ask_ready_folder(ctx);
                            }
                            named(ui.add(egui::DragValue::new(&mut self.lod_levels).range(1..=usize::MAX).speed(0.05).suffix(" levels")), "Levels").on_hover_text("How many files, each with half the triangles of the one before.");
                        });
                    } else {
                        let stopping = self.running.as_ref().is_some_and(|j| j.stop.load(Ordering::Relaxed));
                        let button = egui::Button::new(RichText::new(if stopping { "Stopping" } else { "Stop" }).size(16.0).strong()).stroke(Stroke::new(1.5, RED)).corner_radius(8.0);
                        if ui.add_enabled_ui(!stopping, |ui| ui.add_sized([ui.available_width(), 40.0], button)).inner.on_hover_text("End the work now and keep the best result so far.").clicked() {
                            self.stop();
                        }
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.add(egui::Label::new(RichText::new(&self.last_line).color(MUTED).small()).truncate());
                        });
                    }
                    self.lighter_section(ui, ctx);
                    self.history_section(ui);
                    if self.result.is_some() {
                        self.size_section(ui, ctx);
                    }
                    let numbers = ui.scope(|ui| self.result_section(ui)).response;
                    if std::mem::take(&mut self.to_result) {
                        numbers.scroll_to_me(None);
                    }
                }
                if let Some((text, error)) = &self.note {
                    ui.add_space(10.0);
                    let said = ui.label(RichText::new(text).color(if *error { RED } else { GREEN }));
                    if self.note != self.noted {
                        said.scroll_to_me(None); // below the fold nobody would see it
                    }
                }
                self.noted = self.note.clone();
            });
        });
    }

    /// Guided edge loops: draw strokes on the model; the result gets an edge loop along each one.
    fn loops_section(&mut self, ui: &mut egui::Ui, idle: bool) {
        section(ui, "Edge loops");
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal(|ui| {
                let label = if self.drawing { "Drawing loops" } else { "Draw loops" };
                if ui.selectable_label(self.drawing, label).on_hover_text("Drag on the model to draw where an edge loop must run: round an eye or the mouth, along a joint, across a panel. Right-drag turns the view while this is on. Click again to stop drawing.").clicked() {
                    self.drawing = !self.drawing;
                }
                if ui.add_enabled(!self.strokes.is_empty(), egui::Button::new("Remove last")).on_hover_text("Take the last stroke away.").clicked() {
                    self.strokes.pop();
                }
                if ui.add_enabled(!self.strokes.is_empty(), egui::Button::new("Clear")).on_hover_text("Take every stroke away.").clicked() {
                    self.strokes.clear();
                }
            });
        });
        let words = match self.strokes.len() {
            0 => "None drawn. Retopologize follows the strokes you draw.".to_string(),
            1 => "1 stroke: the result gets an edge loop along it.".to_string(),
            n => format!("{n} strokes: the result gets an edge loop along each."),
        };
        ui.label(RichText::new(words).small().color(MUTED));
    }

    fn model_section(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        section(ui, "Model");
        let Some(model) = &self.model else { return };
        let name = model.path.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
        ui.add(egui::Label::new(RichText::new(name).strong()).truncate()).on_hover_text(model.path.display().to_string());
        ui.label(RichText::new(format!("{} faces, {} points", thousands(model.mesh.faces()), thousands(model.mesh.points.len() / 3))).color(MUTED).small());
        if ui.add_enabled(self.running.is_none(), egui::Button::new("Open another model")).on_hover_text("Choose a different file. You can also drop one on the window.").clicked() {
            self.pick(ctx);
        }
    }

    // ------------------------------------------------------------------------------------------ a batch

    fn batch_panel(&mut self, ctx: &egui::Context) {
        egui::SidePanel::left("batch_controls").exact_width(SIDE).resizable(false).frame(side_frame()).show(ctx, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                section(ui, "Settings for every model");
                let idle = !self.batch.running();
                self.settings_ui(ui, idle, false, true);
                ui.add_space(12.0);
                if idle {
                    let n = self.batch.items.len();
                    let ready = n > 0 && self.batch.out_dir.is_some();
                    let button = egui::Button::new(RichText::new(format!("Run batch ({n})")).size(16.0).strong().color(SLATE)).fill(AMBER).corner_radius(8.0);
                    let tip = if ready { "Retopologize every model in the list, one after another." } else { "Add models and choose an output folder first." };
                    let response = ui.add_enabled_ui(ready, |ui| ui.add_sized([ui.available_width(), 40.0], button)).inner.on_hover_text(tip).on_disabled_hover_text(tip);
                    if response.clicked() {
                        let settings = self.prefs.choices.settings(false);
                        // a person chose the folder and may run the list again; an agent has to say that it means to
                        if !gui_agent::running() || may_replace(&self.batch.outputs(&settings)) {
                            self.batch.start(settings, ctx);
                        }
                    }
                } else {
                    let button = egui::Button::new(RichText::new(if self.batch.cancelled() { "Stopping" } else { "Stop" }).size(16.0).strong()).stroke(Stroke::new(1.5, RED)).corner_radius(8.0);
                    if ui.add_enabled_ui(!self.batch.cancelled(), |ui| ui.add_sized([ui.available_width(), 40.0], button)).inner.on_hover_text("End the batch now. The model in progress keeps its best result so far, and finished results stay saved.").clicked() {
                        self.batch.cancel();
                    }
                }
            });
        });
    }

    fn batch_view(&mut self, ctx: &egui::Context) {
        let mut action = None;
        egui::CentralPanel::default().frame(egui::Frame::new().fill(SLATE).inner_margin(egui::Margin::symmetric(20, 14))).show(ctx, |ui| {
            action = self.batch.ui(ui);
        });
        match action {
            Some(gui_batch::Action::OpenResult(n)) => self.open_result(n, ctx),
            Some(gui_batch::Action::ShowInFolder(path)) => gui_batch::show_in_folder(&path),
            None => {}
        }
    }

    fn result_section(&mut self, ui: &mut egui::Ui) {
        let Some(made) = self.result.clone() else { return };
        let finished = &made.finished;
        let source_faces = self.model.as_ref().map_or(0, |m| m.mesh.faces());
        let limit = self.prefs.choices.detail();
        let (quads, faces, loss, bad, seconds, spots) = (finished.check.quads, finished.check.faces, finished.loss, finished.check.bad, finished.seconds, finished.check.spots.len());
        let rows: Vec<(String, f64)> = finished.check.spots.iter().take(100).map(|s| {
            let kinds: Vec<String> = issues::KINDS.iter().zip(s.kinds).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{n} {}", plural(k, n))).collect();
            (kinds.join(", "), s.score)
        }).collect();
        if let Some((card, files)) = &finished.ready {
            section(ui, "Game-ready");
            let color = match card.answer {
                game_ready::Answer::Yes => GREEN,
                game_ready::Answer::Check => AMBER,
                game_ready::Answer::NotYet => RED,
            };
            ui.label(RichText::new(card.title()).size(17.0).strong().color(color));
            for reason in &card.reasons {
                ui.add(egui::Label::new(RichText::new(reason).small().color(color)).wrap());
            }
            for file in files {
                ui.add(egui::Label::new(RichText::new(file).small().color(MUTED)).wrap());
            }
        }
        section(ui, "Result");
        let use_name = gui_prefs::uses().into_iter().find(|u| u.0 == self.prefs.choices.preset).map_or("", |u| u.1);
        let is_light = finished.light.is_some(); // asked for by size, and its bad faces are the model's own
        let asked = (!self.prefs.choices.aim_for_count && !is_light).then_some(limit);
        let bad_spots = finished.check.spots.iter().filter(|s| s.kinds[0] + s.kinds[1] > 0).count();
        let (level, title) = verdict(if self.prefs.choices.preset == CUSTOM { "" } else { use_name }, faces, loss, asked, bad, bad_spots);
        // A rough scan can need nearly every face to stay within the limit: say so instead of calling it good.
        let nearly_all = level == Level::Good && kept_nearly_all(faces, source_faces);
        let (level, title) = if nearly_all { (Level::Check, "Kept nearly every face".to_string()) } else { (level, title) };
        let (status, color, next) = match level {
            Level::Good => ("status_good", GREEN, "Save it, or drag the line across the model to compare first."),
            Level::Check if nearly_all => ("status_check", AMBER, KEPT_NEARLY_ALL),
            Level::Check => ("status_check", AMBER, "Click a spot below to look at it before you save."),
            Level::Bad => ("status_bad", RED, "Look at the spots below, or try Scan Cleanup or more faces."),
        };
        let texture = icon(ui.ctx(), status);
        egui::Frame::new().fill(Color32::from_rgb(44, 46, 53)).stroke(Stroke::new(1.0, color)).corner_radius(8.0).inner_margin(egui::Margin::symmetric(10, 8)).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.add(egui::Image::new(&texture).fit_to_exact_size(Vec2::splat(30.0)));
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(RichText::new(&title).size(17.0).strong().color(color));
                    ui.add(egui::Label::new(RichText::new(next).small().color(MUTED)).wrap());
                });
            });
        });
        ui.add_space(4.0);
        ui.label(RichText::new(format!("{} {}", thousands(faces), if quads == faces { "quads" } else { "faces" })).size(28.0).strong());
        let ratio = source_faces as f64 / faces.max(1) as f64;
        let fewer = if ratio >= 2.0 { format!(", {ratio:.0}× fewer") } else if ratio > 1.05 { format!(", {ratio:.1}× fewer") } else { String::new() };
        ui.label(RichText::new(format!("from {} faces{fewer}", thousands(source_faces))).color(MUTED));
        ui.add_space(6.0);
        egui::Grid::new("numbers").num_columns(2).spacing([16.0, 6.0]).show(ui, |ui| {
            ui.label(RichText::new("View change").color(MUTED));
            let fits = is_light || self.prefs.choices.aim_for_count || loss <= limit * 1.1;
            ui.label(RichText::new(format!("{loss:.1}%")).color(if fits { GREEN } else { AMBER })).on_hover_text("Share of the model's outline, depth and surface direction that differs, seen from six sides.");
            ui.end_row();
            ui.label(RichText::new("Bad faces").color(MUTED));
            ui.label(RichText::new(bad.to_string()).color(if bad == 0 { GREEN } else { RED })).on_hover_text("Faces on broken edges, flipped, duplicated, or quads bent past 60 degrees or concave.");
            ui.end_row();
            ui.label(RichText::new("Time").color(MUTED));
            ui.label(format!("{seconds:.1} s"));
            ui.end_row();
        });
        if let Some(line) = &finished.tidy {
            ui.label(RichText::new(line).small().color(MUTED));
        }
        if let Some(f) = finished.follow {
            ui.label(RichText::new(curiomesh::strokes::follow_text(f)).small().color(STROKE)).on_hover_text("How far, along each stroke, the nearest edge of the result is: on average and at the worst point.");
        }
        for note in &finished.stroke_notes {
            ui.label(RichText::new(note).small().color(AMBER));
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.add(egui::Button::new(RichText::new("Save model").strong()).stroke(Stroke::new(1.0, AMBER))).on_hover_text("Save the new mesh as a file for the engine you chose (OBJ, or GLB for Unreal, Godot and glTF).").clicked() {
                self.save();
            }
            if ui.button("Save issue report").on_hover_text("Save the numbers and the list of spots as a JSON file.").clicked() {
                self.save_report();
            }
        });
        section(ui, if spots == 0 { "Nothing to look at".to_string() } else { format!("Spots to look at ({spots})") }.as_str());
        if !is_light {
            self.fix_buttons(ui);
        }
        if spots == 0 {
            ui.label(RichText::new("No poles, slivers or folds were found.").small().color(MUTED));
            return;
        }
        ui.label(RichText::new("Worst first. Click one to see it.").small().color(MUTED));
        for (i, (kinds, score)) in rows.iter().enumerate() {
            let picked = self.picked_spot == Some(i);
            let text = RichText::new(format!("{}.  {kinds}", i + 1)).color(if picked { AMBER } else { TEXT });
            if ui.selectable_label(picked, text).on_hover_text(format!("Score {score:.1}: the heavier its kinds and the more faces, the higher")).clicked() {
                self.picked_spot = if picked { None } else { Some(i) };
                self.focus_spot();
            }
        }
    }

    /// Fix the picked spot: Redo, Keep original (its faces shown and asked about first) and Put back.
    fn fix_buttons(&mut self, ui: &mut egui::Ui) {
        if let Some((pending, _)) = &self.pending {
            let (after, before) = (pending.faces_after, pending.faces_before);
            let more = if after >= before { format!("adds {} faces", after - before) } else { format!("takes away {} faces", before - after) };
            ui.add(egui::Label::new(RichText::new(format!("Keep original {more} here ({before} -> {after}, lit up on the model). Apply it?")).color(AMBER)).wrap());
            let (mut apply, mut cancel) = (false, false);
            ui.horizontal(|ui| {
                apply = ui.button("Apply").clicked();
                cancel = ui.button("Cancel").clicked();
            });
            if apply {
                let (done, _) = self.pending.take().unwrap();
                self.apply_fix(done);
            } else if cancel {
                self.pending = None;
            }
            return;
        }
        let picked = self.picked_spot.filter(|_| self.running.is_none());
        let idle = self.running.is_none();
        let (mut redo, mut keep, mut back) = (false, false, false);
        ui.horizontal_wrapped(|ui| {
            if picked.is_some() {
                redo = ui.button("Redo this spot").on_hover_text("Remake the faces round this spot with smaller quads that follow the original closely. The rest stays as it is.").clicked();
                keep = ui.button("Keep original here").on_hover_text("Put the original's own faces back round this spot, as quads. Shows how many faces it adds before it is applied.").clicked();
            }
            if idle && self.history.now().is_some_and(|s| s.label == SPOT_FIXED) {
                back = ui.button("Put back").on_hover_text("Undo the last spot fix.").clicked();
            }
        });
        match (picked, redo, keep, back) {
            (Some(i), true, _, _) => self.fix_spot(i, false),
            (Some(i), _, true, _) => self.fix_spot(i, true),
            (_, _, _, true) => {
                self.undo();
                self.note = Some(("Put back as it was before the last fix.".into(), false));
            }
            _ => {}
        }
    }

    fn focus_spot(&mut self) {
        let (Some(i), Some(Made { finished, .. }), Some(camera)) = (self.picked_spot, self.result.as_deref(), &mut self.camera) else { return };
        self.preview = None; // the spots are the result's
        let spot = &finished.check.spots[i];
        camera.focus = spot.center.map(|x| x as f32);
        camera.zoom = (camera.radius / (spot.radius as f32 * 4.0).max(camera.radius * 0.02)).clamp(1.0, 40.0);
        self.show = Show::Result;
    }

    fn viewport(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().frame(egui::Frame::new().fill(SLATE)).show(ctx, |ui| {
            let rect = ui.max_rect();
            let response = named(ui.allocate_rect(rect, Sense::click_and_drag()), "Model view");
            let Some(model) = &self.model else {
                ui.painter().text(rect.center() - Vec2::new(0.0, 14.0), Align2::CENTER_CENTER, "Open a model from Home", FontId::proportional(24.0), TEXT);
                ui.painter().text(rect.center() + Vec2::new(0.0, 18.0), Align2::CENTER_CENTER, "CurioMesh keeps how it looks and gives you clean quads", FontId::proportional(15.0), MUTED);
                return;
            };
            let camera = self.camera.as_mut().unwrap();
            let split_x = rect.left() + self.split * rect.width();
            let handle = Rect::from_center_size(Pos2::new(split_x, rect.center().y), Vec2::new(16.0, rect.height()));
            let has_result = self.result.is_some() || self.preview.is_some();
            let on_handle = has_result && self.show == Show::Split && response.hover_pos().is_some_and(|p| handle.contains(p));
            // Draw loops: the left button draws on the model, the right one turns the view.
            if ui.input(|i| i.pointer.any_pressed()) {
                self.on_line = has_result && self.show == Show::Split && ui.input(|i| i.pointer.press_origin()).is_some_and(|p| handle.contains(p));
            }
            let started_on_handle = self.on_line;
            let draws = self.drawing && self.running.is_none() && !started_on_handle;
            if draws && response.drag_started_by(egui::PointerButton::Primary) && !self.drawing_now {
                self.strokes.push(Vec::new());
                self.drawing_now = true;
            }
            if self.drawing_now {
                if let (Some(at), Some(stroke)) = (response.interact_pointer_pos(), self.strokes.last_mut()) {
                    if let Some(p) = camera.pick(&model.drawable, at, rect) {
                        let gap = 0.004 * camera.radius as f64 / camera.zoom as f64; // about a pixel or two apart
                        if stroke.last().is_none_or(|q| (0..3).map(|k| (p[k] - q[k]).powi(2)).sum::<f64>().sqrt() > gap) {
                            stroke.push(p);
                        }
                    }
                }
                if !response.dragged_by(egui::PointerButton::Primary) {
                    self.drawing_now = false;
                    if self.strokes.last().is_some_and(|s| s.len() < 2) {
                        self.strokes.pop();
                    }
                }
            } else if response.dragged() && !(draws && response.dragged_by(egui::PointerButton::Primary)) {
                if started_on_handle {
                    self.split = ((response.interact_pointer_pos().map_or(split_x, |p| p.x) - rect.left()) / rect.width()).clamp(0.02, 0.98);
                } else {
                    let d = response.drag_delta();
                    camera.yaw += d.x * 0.008;
                    camera.pitch = (camera.pitch + d.y * 0.008).clamp(-1.5, 1.5);
                }
            }
            if response.hovered() {
                let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                if scroll != 0.0 {
                    camera.zoom = (camera.zoom * (scroll * 0.0025).exp()).clamp(0.2, 60.0);
                }
            }
            if response.double_clicked() {
                *camera = Camera { up: camera.up, ..Camera::of(model) };
                self.picked_spot = None;
            }
            if on_handle {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            let camera = self.camera.as_ref().unwrap();
            let mut highlight: Option<&[usize]> = self.picked_spot.and_then(|i| self.result.as_ref().map(|r| r.finished.check.spots[i].faces.as_slice()));
            let mut shown = self.result.as_ref().map(|r| &r.drawable);
            if let Some(size) = &self.preview {
                (shown, highlight) = (Some(&size.drawable), None);
            }
            if let Some((pending, drawable)) = &self.pending {
                (shown, highlight) = (Some(drawable), Some(pending.new_faces.as_slice())); // the faces Keep original would add
            }
            let painter = ui.painter_at(rect);
            match (shown, self.show) {
                (Some(result), Show::Split) => {
                    painter.with_clip_rect(Rect::from_min_max(rect.min, Pos2::new(split_x, rect.max.y))).add(draw(&model.drawable, camera, rect, None, None));
                    painter.with_clip_rect(Rect::from_min_max(Pos2::new(split_x, rect.min.y), rect.max)).add(draw(result, camera, rect, Some(AMBER), highlight));
                    painter.line_segment([Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())], Stroke::new(2.0, TEXT));
                    painter.circle(Pos2::new(split_x, rect.center().y), 13.0, SLATE, Stroke::new(2.0, TEXT));
                    painter.text(Pos2::new(split_x, rect.center().y), Align2::CENTER_CENTER, "↔", FontId::proportional(14.0), TEXT);
                    painter.text(Pos2::new(split_x - 14.0, rect.top() + 18.0), Align2::RIGHT_TOP, "Original", FontId::proportional(14.0), MUTED);
                    painter.text(Pos2::new(split_x + 14.0, rect.top() + 18.0), Align2::LEFT_TOP, "CurioMesh", FontId::proportional(14.0), AMBER);
                }
                (Some(result), Show::Result) => {
                    painter.add(draw(result, camera, rect, Some(AMBER), highlight));
                }
                _ => {
                    painter.add(draw(&model.drawable, camera, rect, None, None));
                }
            }
            for stroke in &self.strokes {
                let line: Vec<Pos2> = stroke.iter().map(|p| camera.project(p.map(|x| x as f32), rect).0).collect();
                painter.add(Shape::line(line, Stroke::new(3.0, STROKE)));
            }
            let hint = if self.drawing { "Drag on the model to draw a loop, right-drag to turn, scroll to zoom" } else { "Drag to turn, scroll to zoom, double-click to frame the model" };
            painter.text(rect.left_bottom() + Vec2::new(18.0, -16.0), Align2::LEFT_BOTTOM, hint, FontId::proportional(12.5), MUTED);
            let mut show = self.show;
            let mut turn = false;
            let has_result = self.result.is_some() || self.preview.is_some();
            egui::Area::new(egui::Id::new("show")).anchor(Align2::RIGHT_TOP, Vec2::new(-14.0, 60.0)).show(ctx, |ui| {
                egui::Frame::new().fill(PANEL).corner_radius(8.0).inner_margin(4.0).stroke(Stroke::new(1.0, LINE)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if has_result {
                            ui.selectable_value(&mut show, Show::Split, "Side by side").on_hover_text("Original on the left, new quads on the right. Drag the line to compare.");
                            ui.selectable_value(&mut show, Show::Original, "Original").on_hover_text("Only the original model.");
                            ui.selectable_value(&mut show, Show::Result, "Result").on_hover_text("Only the new quads.");
                            ui.separator();
                        }
                        turn = ui.button("Upright").on_hover_text("Tip the model a quarter turn. Click until it stands upright. Only the view turns, not your file").clicked();
                    });
                });
            });
            self.show = show;
            if turn {
                if let Some(camera) = &mut self.camera {
                    camera.up = (camera.up + 1) % 4;
                }
            }
        });
    }

    fn screenshot(&mut self, ctx: &egui::Context) {
        let Some(path) = self.shot.clone() else { return };
        self.frames += 1;
        let batch_done = !self.batch_demo || (!self.batch.running() && self.batch.done_count() == self.batch.items.len());
        let ready = self.frames > 12 && batch_done && (self.screen != Screen::Model || self.result.is_some());
        if !ready {
            ctx.request_repaint();
            return;
        }
        // CURIOMESH_FIX=keep:N or redo:N fixes spot N first, to show the Fix step.
        if let Some((keep, n)) = std::env::var("CURIOMESH_FIX").ok().as_deref().and_then(|s| s.split_once(':')).and_then(|(how, n)| Some((how == "keep", n.parse::<usize>().ok()?.checked_sub(1)?))) {
            if self.picked_spot.is_none() && self.pending.is_none() && self.note.is_none() && self.result.as_ref().is_some_and(|r| n < r.finished.check.spots.len()) {
                self.picked_spot = Some(n);
                self.focus_spot();
                self.fix_spot(n, keep);
                self.frames = 0; // let the screen settle again
                ctx.request_repaint();
                return;
            }
        }
        if !self.shot_asked {
            self.shot_asked = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            return;
        }
        let image = ctx.input(|i| i.events.iter().find_map(|e| if let egui::Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None }));
        if let Some(image) = image {
            let rgba: Vec<u8> = image.pixels.iter().flat_map(|c| c.to_array()).collect();
            let _ = image::save_buffer(&path, &rgba, image.size[0] as u32, image.size[1] as u32, image::ColorType::Rgba8);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        ctx.request_repaint();
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Level {
    Good,
    Check,
    Bad,
}

// The add-on's verdict (verdict.py), with its first-guess thresholds, so both say the same about the same result.
use game_ready::{CHECK_CHANGE, CHECK_PER_1000, GOOD_CHANGE};

/// (level, title) for a result: `asked` is the detail asked for (None for a face count), `bad` the bad faces and
/// `bad_spots` the spots they sit in.
fn verdict(use_name: &str, faces: usize, loss: f64, asked: Option<f64>, bad: usize, bad_spots: usize) -> (Level, String) {
    let ratio = asked.map_or(0.0, |a| loss / a);
    let rate = 1000.0 * bad as f64 / faces.max(1) as f64;
    let where_ = format!("{bad_spots} spot{}", if bad_spots == 1 { "" } else { "s" });
    if rate > CHECK_PER_1000 {
        (Level::Bad, format!("{where_} with bad faces left"))
    } else if ratio > CHECK_CHANGE {
        (Level::Bad, "Changed far more than asked".into())
    } else if bad > 0 {
        (Level::Check, format!("Check {where_}"))
    } else if ratio > GOOD_CHANGE {
        (Level::Check, "Changed a little more than asked".into())
    } else if use_name.is_empty() {
        (Level::Good, "Good".into())
    } else {
        (Level::Good, format!("Good for {}", use_name.to_lowercase()))
    }
}

/// A result with this share of the source's faces or more reduced nothing worth having.
const NEARLY_ALL: f64 = 0.9;
const KEPT_NEARLY_ALL: &str = "Its rough surface needs most of its faces to change this little. If you will bake a normal map, turn on Judge as baked under More options; Low Poly, a higher limit or a face count also reduce it.";

fn kept_nearly_all(faces: usize, source_faces: usize) -> bool {
    faces as f64 >= NEARLY_ALL * source_faces as f64
}

fn plural(kind: &str, n: usize) -> String {
    let word = match kind {
        "broken" => "broken face",
        "bent" => "bent quad",
        "sliver" => "sliver",
        "pole" => "face at a pole",
        other => other,
    };
    if n == 1 { word.to_string() } else if word == "face at a pole" { "faces at poles".to_string() } else { format!("{word}s") }
}

/// One mesh as flat-shaded triangles, back to front so nearer faces cover farther ones, with its face outlines drawn
/// along with each face when `wire` is given. Faces in `highlight` are filled red.
fn draw(d: &Drawable, camera: &Camera, rect: Rect, wire: Option<Color32>, highlight: Option<&[usize]>) -> Shape {
    let screen: Vec<(Pos2, f32)> = d.points.iter().map(|&p| camera.project(p, rect)).collect();
    let step = d.tris.len().div_ceil(MOST_DRAWN).max(1);
    let marked: std::collections::HashSet<u32> = highlight.map(|h| h.iter().map(|&f| f as u32).collect()).unwrap_or_default();
    // Farthest first. Back faces are kept: an open model shows its inside, and nearer faces cover them anyway.
    let mut order: Vec<(f32, usize)> = (0..d.tris.len()).step_by(step).map(|t| {
        let [a, b, c] = d.tris[t].map(|v| screen[v as usize].1);
        ((a + b + c) / 3.0, t)
    }).collect();
    order.sort_by(|x, y| x.0.total_cmp(&y.0));
    let light = {
        let l = [0.35f32, 0.75, 0.55];
        let n = (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt();
        [l[0] / n, l[1] / n, l[2] / n]
    };
    let (sy, cy) = camera.yaw.sin_cos();
    let (sp, cp) = camera.pitch.sin_cos();
    let to_view = |v: [f32; 3]| {
        let x = cy * v[0] - sy * v[2];
        let z = sy * v[0] + cy * v[2];
        [x, cp * v[1] - sp * z, sp * v[1] + cp * z]
    };
    let base = if wire.is_some() { [118.0f32, 124.0, 138.0] } else { [158.0, 162.0, 170.0] };
    let mut mesh = egui::Mesh::default();
    let wire_width = 1.1f32;
    let mut done_face = u32::MAX;
    for (_, t) in order {
        let [a, b, c] = d.tris[t];
        let (pa, pb, pc) = (d.points[a as usize], d.points[b as usize], d.points[c as usize]);
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-20);
        let nv = to_view(camera.upright([n[0] / length, n[1] / length, n[2] / length]));
        let shade = 0.28 + 0.72 * (nv[0] * light[0] + nv[1] * light[1] + nv[2] * light[2]).abs();
        let face = d.face_of[t];
        let color = if marked.contains(&face) {
            Color32::from_rgb(200, 62, 66)
        } else {
            Color32::from_rgb((base[0] * shade) as u8, (base[1] * shade) as u8, (base[2] * shade) as u8)
        };
        let i = mesh.vertices.len() as u32;
        for v in [a, b, c] {
            mesh.colored_vertex(screen[v as usize].0, color);
        }
        mesh.add_triangle(i, i + 1, i + 2);
        // The face's outline right after its fill, so faces in front cover the lines behind them.
        if let Some(color) = wire {
            if face != done_face {
                done_face = face;
                let first = d.face_of.partition_point(|&f| f < face);
                let mut corners: Vec<u32> = Vec::new();
                for k in first..d.tris.len() {
                    if d.face_of[k] != face {
                        break;
                    }
                    if corners.is_empty() {
                        corners.push(d.tris[k][0]);
                        corners.push(d.tris[k][1]);
                    }
                    corners.push(d.tris[k][2]);
                }
                for k in 0..corners.len() {
                    let (p, q) = (screen[corners[k] as usize].0, screen[corners[(k + 1) % corners.len()] as usize].0);
                    let dir = (q - p).normalized().rot90() * wire_width * 0.5;
                    let j = mesh.vertices.len() as u32;
                    for v in [p + dir, p - dir, q - dir, q + dir] {
                        mesh.colored_vertex(v, color);
                    }
                    mesh.add_triangle(j, j + 1, j + 2);
                    mesh.add_triangle(j, j + 2, j + 3);
                }
            }
        }
    }
    Shape::mesh(mesh)
}

fn flag(name: &str) -> bool {
    std::env::args_os().any(|a| a == name)
}

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/curiomesh.png")).ok();
    // CURIOMESH_SIZE=1280x720 opens at that size, to check the layout.
    let size = std::env::var("CURIOMESH_SIZE").ok().and_then(|s| s.split_once('x').and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?]))).unwrap_or([1360.0, 840.0]);
    let mut viewport = egui::ViewportBuilder::default().with_title("CurioMesh").with_inner_size(size).with_min_inner_size([900.0, 560.0]);
    if flag("--agent") && flag("--background") {
        // Off every screen: a hidden window would not draw, and an agent could get no picture of it.
        viewport = viewport.with_position([-20000.0, -20000.0]).with_active(false).with_taskbar(false);
    }
    if let Some(icon) = icon {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    eframe::run_native("CurioMesh", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdicts_match_the_addon() {
        assert_eq!(verdict("Animation", 6000, 1.5, Some(1.5), 0, 0), (Level::Good, "Good for animation".to_string()));
        assert_eq!(verdict("Game Asset", 1000, 1.0, Some(6.0), 2, 1).0, Level::Check);
        assert_eq!(verdict("Game Asset", 1000, 1.0, Some(6.0), 20, 4).0, Level::Bad);
        assert_eq!(verdict("Game Asset", 5000, 13.0, Some(6.0), 0, 0).0, Level::Bad);
        assert_eq!(verdict("Game Asset", 5000, 9.0, None, 0, 0).0, Level::Good); // a face count asks no detail
    }

    #[test]
    fn picking_finds_the_front_surface_under_the_pointer() {
        // Two squares one behind the other: the pick lands on the one nearer the eye, at the point under the pointer.
        let mut mesh = io::Mesh { indptr: vec![0], ..Default::default() };
        for z in [0.0, 1.0] {
            mesh.points.extend([-1.0, -1.0, z, 1.0, -1.0, z, 1.0, 1.0, z, -1.0, 1.0, z]);
            let base = if z == 0.0 { 0 } else { 4 };
            mesh.flat.extend([base, base + 1, base + 2, base + 3]);
            mesh.indptr.push(mesh.flat.len() as i64);
            mesh.material.push(0);
        }
        let mut camera = Camera::framing(&mesh.points);
        (camera.yaw, camera.pitch, camera.up) = (0.0, 0.0, 0);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(400.0));
        let target = [0.3f32, -0.2, 1.0];
        let at = camera.project(target, rect).0;
        let p = camera.pick(&Drawable::of(&mesh), at, rect).unwrap();
        assert!((0..3).all(|k| (p[k] - target[k] as f64).abs() < 1e-4), "{p:?}");
        assert!(camera.pick(&Drawable::of(&mesh), Pos2::new(1.0, 1.0), rect).is_none(), "off the model");
    }

    // ------------------------------------------------------------------ the whole app, run without a window

    struct Rig {
        app: App,
        ctx: egui::Context,
        time: f64,
    }

    use std::time::Instant;

    impl Rig {
        fn new() -> Rig {
            let ctx = egui::Context::default();
            style(&ctx);
            let mut app = App::blank(Prefs { tour_done: true, ..Default::default() });
            (app.prefs.choices.gpu, app.tour) = (false, None);
            Rig { app, ctx, time: 0.0 }
        }

        fn with(&mut self, events: Vec<egui::Event>) -> egui::FullOutput {
            self.time += 0.1;
            let modifiers = events.iter().find_map(|e| if let egui::Event::Key { modifiers, .. } = e { Some(*modifiers) } else { None }).unwrap_or_default();
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1360.0, 1600.0))), time: Some(self.time), modifiers, events, ..Default::default() };
            let (ctx, mut input) = (self.ctx.clone(), input);
            self.app.agent_input(&ctx, &mut input);
            ctx.run(input, |ctx| self.app.frame(ctx))
        }

        fn frame(&mut self) {
            self.with(vec![]);
        }

        fn key_z(&mut self, shift: bool) {
            let modifiers = if shift { egui::Modifiers::COMMAND | egui::Modifiers::SHIFT } else { egui::Modifiers::COMMAND };
            self.with(vec![egui::Event::Key { key: egui::Key::Z, physical_key: None, pressed: true, repeat: false, modifiers }]);
            self.with(vec![egui::Event::Key { key: egui::Key::Z, physical_key: None, pressed: false, repeat: false, modifiers }]);
        }

        /// Click the button that says `text`.
        fn click(&mut self, text: &str) {
            let out = self.with(vec![]);
            let at = out.shapes.iter().find_map(|s| find_text(&s.shape, text)).unwrap_or_else(|| panic!("no {text:?} on screen"));
            let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
            self.with(vec![egui::Event::PointerMoved(at)]);
            self.with(vec![button(true)]);
            self.with(vec![button(false)]);
            self.with(vec![egui::Event::PointerGone]);
        }

        fn finish(&mut self) {
            while self.app.running.is_some() {
                std::thread::sleep(std::time::Duration::from_millis(5));
                self.frame();
            }
            self.frame();
        }

        fn bust() -> Rig {
            let mut rig = Rig::new();
            rig.frame();
            let ctx = rig.ctx.clone();
            rig.app.open(bust_file(), &ctx);
            rig.frame();
            assert!(rig.app.model.is_some(), "{:?}", rig.app.note);
            rig
        }
    }

    fn find_text(shape: &Shape, text: &str) -> Option<Pos2> {
        match shape {
            Shape::Text(t) if t.galley.text() == text => Some(t.visual_bounding_rect().center()),
            Shape::Vec(all) => all.iter().find_map(|s| find_text(s, text)),
            _ => None,
        }
    }

    /// The CC0 marble bust when CURIOMESH_BUST names it, else a bumpy ball written to the temp folder.
    fn bust_file() -> PathBuf {
        if let Some(p) = std::env::var_os("CURIOMESH_BUST") {
            return p.into();
        }
        static BALL: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
        BALL.get_or_init(|| {
            let n = 60;
            let mut m = io::Mesh { indptr: vec![0], materials: vec!["m".into()], ..Default::default() };
            for i in 0..=n {
                for j in 0..n {
                    let (t, p) = (std::f64::consts::PI * (i as f64 + 0.01) / (n as f64 + 0.02), std::f64::consts::TAU * j as f64 / n as f64);
                    let d = [t.sin() * p.cos(), t.cos(), t.sin() * p.sin()];
                    m.points.extend(d.map(|x| x * (1.0 + 0.1 * (6.0 * d[0] + 4.0 * d[1]).sin())));
                }
            }
            for i in 0..n {
                for j in 0..n {
                    m.flat.extend([i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j].map(|v| v as i64));
                    m.indptr.push(m.flat.len() as i64);
                    m.material.push(0);
                }
            }
            let path = std::env::temp_dir().join(format!("curiomesh_gui_ball_{}.obj", std::process::id()));
            io::write_obj(&m, &path).unwrap();
            path
        }).clone()
    }

    /// Every byte of the result, with the options and loops.
    fn bytes(app: &App) -> Vec<u8> {
        let mut out = format!("{:?} {:?}", app.prefs.choices, app.strokes).into_bytes();
        if let Some(r) = &app.result {
            let m = &r.finished.mesh;
            m.points.iter().for_each(|x| out.extend(x.to_bits().to_le_bytes()));
            m.uv.iter().flatten().for_each(|x| out.extend(x.to_bits().to_le_bytes()));
            m.flat.iter().chain(&m.indptr).chain(&m.material).for_each(|x| out.extend(x.to_le_bytes()));
        }
        out
    }

    #[test]
    fn ten_changes_undone_and_redone_are_the_same_bytes() {
        let mut rig = Rig::bust();
        let mut seen = vec![bytes(&rig.app)];
        let first = rig.app.history.steps().len();
        for n in 0..10 {
            let ctx = rig.ctx.clone();
            match n {
                0 | 2 | 6 => rig.app.start(&ctx),
                1 => rig.app.prefs.choices.pick("low-poly"),
                3 => rig.app.strokes.push(vec![[0.0; 3], [1.0, 0.0, 0.0]]),
                4 => rig.app.strokes.clear(),
                5 => (rig.app.prefs.choices.preset, rig.app.prefs.choices.custom_detail) = (CUSTOM.into(), 3.0),
                7 => rig.app.prefs.choices.rows ^= true,
                8 => {
                    rig.app.start_sizes(false, &ctx);
                    rig.finish();
                    let last = rig.app.sizes_now().unwrap().stops().pop().unwrap();
                    rig.app.preview = Some(last);
                    rig.click("Use this size");
                }
                _ => rig.app.start(&ctx),
            }
            rig.finish();
            seen.push(bytes(&rig.app));
            assert_eq!(rig.app.history.steps().len(), first + n + 1, "change {n} is one step");
            assert_ne!(seen[n], seen[n + 1], "change {n}");
        }
        for want in seen.iter().rev().skip(1) {
            rig.key_z(false);
            assert!(bytes(&rig.app) == *want);
        }
        for want in &seen[1..] {
            rig.key_z(true);
            assert!(bytes(&rig.app) == *want);
        }
        assert!(!rig.app.history.can_redo());
        // looking at frames adds nothing, and a new change after an undo keeps the undone step in the list
        let steps = rig.app.history.steps().len();
        rig.key_z(false);
        rig.app.prefs.choices.tidy = 0.5;
        rig.frame();
        assert_eq!(rig.app.history.steps().len(), steps + 1);
        rig.click("Undo");
        rig.click("Redo");
        assert_eq!(rig.app.prefs.choices.tidy, 0.5);
    }

    #[test]
    fn upright_tips_a_quarter_turn_and_reframing_keeps_it() {
        let mut rig = Rig::bust();
        let was = rig.app.camera.as_ref().unwrap().up;
        rig.click("Upright");
        assert_eq!(rig.app.camera.as_ref().unwrap().up, (was + 1) % 4, "slow click");
        // press and release in one frame, as a quick click arrives
        let at = rig.with(vec![]).shapes.iter().find_map(|s| find_text(&s.shape, "Upright")).unwrap();
        let button = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        rig.with(vec![egui::Event::PointerMoved(at), button(true), button(false)]);
        rig.frame();
        assert_eq!(rig.app.camera.as_ref().unwrap().up, (was + 2) % 4, "quick click");
        let model = rig.app.model.clone().unwrap();
        let glb = Loaded { path: "a.GLB".into(), mesh: model.mesh.clone(), drawable: Drawable::of(&model.mesh) };
        assert_eq!(Camera::of(&glb).up, 0, "glTF is Y-up");
        let mut camera = Camera::of(&glb);
        let seen: Vec<_> = (0..4).map(|k| { camera.up = k; camera.upright([0.0, 1.0, 0.0]) }).collect();
        assert_eq!(seen, [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]);
        let at = Pos2::new(900.0, 700.0); // double-click on the view
        let press = |pressed| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
        rig.with(vec![egui::Event::PointerMoved(at)]);
        rig.app.camera.as_mut().unwrap().zoom = 3.0;
        for pressed in [true, false, true, false] {
            rig.with(vec![press(pressed)]);
        }
        let camera = rig.app.camera.as_ref().unwrap();
        assert_eq!((camera.zoom, camera.up), (1.0, (was + 2) % 4), "reframed, still upright");
    }

    #[test]
    fn an_agent_uses_the_app_by_name() {
        let mut rig = Rig::bust();
        let (send, calls) = mpsc::channel();
        let (say, heard) = mpsc::channel();
        rig.app.listen(gui_agent::Agent::new(calls, move |text| say.send(text).unwrap()));
        let mut ask = |tool: &str, args: serde_json::Value| -> (bool, String) {
            send.send(gui_agent::Call { id: 1.into(), tool: tool.into(), args }).unwrap();
            let text = (0..5000).find_map(|_| { rig.frame(); std::thread::sleep(std::time::Duration::from_millis(1)); heard.try_recv().ok() }).expect("an answer");
            let v: serde_json::Value = serde_json::from_str(&text).unwrap();
            (v["result"]["isError"] == false, v["result"]["content"][0]["text"].as_str().unwrap().to_string())
        };
        let json = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        use serde_json::json;
        let (ok, before) = ask("look", json!({}));
        assert!(ok);
        let (ok, after) = ask("click", json!({"name": "Upright"}));
        assert!(ok && json(&after)["view"]["turned"] == (json(&before)["view"]["turned"].as_u64().unwrap() + 1) % 4, "{after}");
        let (ok, why) = ask("click", json!({"name": "No such button"}));
        assert!(!ok && why.contains("Upright"), "it says what there is: {why}");
        assert!(!ask("click", json!({"name": "Undo", "nth": 2})).0);
        ask("click", json!({"name": "Reduce for Games"}));
        ask("click", json!({"name": "By distance"}));
        ask("set", json!({"name": "By size"})); // not a number box: refused, nothing changes
        assert!(ask("click", json!({"name": "By size"})).0);
        assert!(ask("click", json!({"name": "Make lighter copy"})).0);
        let made = json(&ask("wait", json!({})).1);
        assert!(made["busy"] == false && made["result"]["applied"] == false, "{made}");
        let line = ask("look", json!({})).1;
        let at = json(&line)["controls"].as_array().unwrap().iter().find(|c| c["name"] == "Model view").unwrap()["at"].clone();
        let moved = json(&ask("drag", json!({"from": at, "to": [at[0].as_f64().unwrap() + 200.0, at[1]]})).1);
        assert!(moved["view"]["line"].as_f64().unwrap() > 0.6 && moved["view"]["yaw"] == json(&line)["view"]["yaw"], "the line follows, the model stays: {}", moved["view"]);
        assert!(ask("click", json!({"name": "Apply"})).0);
        assert_eq!(json(&ask("key", json!({"key": "Ctrl+Z"})).1).get("result"), None);
        assert_eq!(json(&ask("key", json!({"key": "Ctrl+Shift+Z"})).1)["result"]["applied"], true);
        let dir = std::env::temp_dir().join(format!("curiomesh_agent_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (ok, why) = ask("click", json!({"name": "Save as LOD set"}));
        assert!(!ok && why.contains("path"), "{why}");
        for (replace, want) in [(false, true), (false, false), (true, true)] {
            let (ok, why) = ask("click", json!({"name": "Save as LOD set", "path": dir, "replace": replace}));
            assert_eq!(ok, want, "{why}");
            ask("wait", json!({}));
        }
        assert!(std::fs::read_dir(&dir).unwrap().count() >= 2);
        ask("click", json!({"name": "Apply"}));
        std::fs::write(dir.join("mine.mtl"), "kept").unwrap();
        for (file, word) in [("mine.obj", "replace"), ("mine.bat", ".obj")] {
            let (ok, why) = ask("click", json!({"name": "Save model", "path": dir.join(file)}));
            assert!(!ok && why.contains(word) && !dir.join(file).exists(), "{file}: {why}");
        }
        assert_eq!(std::fs::read_to_string(dir.join("mine.mtl")).unwrap(), "kept");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_lighter_copy_is_shown_applied_undone_and_saved() {
        let mut rig = Rig::bust();
        let before = bytes(&rig.app);
        let steps = rig.app.history.steps().len();
        rig.click("Reduce for Games");
        for _ in 0..10 {
            rig.frame(); // the section opens over a few frames
        }
        rig.click("Make lighter copy");
        rig.finish();
        assert!(bytes(&rig.app) == before && rig.app.preview.is_some(), "nothing changes until Apply: {:?}", rig.app.note);
        rig.click("Cancel");
        assert!(rig.app.preview.is_none());
        rig.app.lighter.percent = 25.0;
        rig.click("Make lighter copy");
        rig.finish();
        rig.click("Apply");
        rig.frame();
        let faces = rig.app.result.as_ref().unwrap().finished.check.faces;
        let all: usize = rig.app.model.as_ref().unwrap().mesh.indptr.windows(2).map(|w| w[1] as usize - w[0] as usize - 2).sum();
        assert!(faces.abs_diff(all / 4) <= all / 100, "{faces} of {all}");
        assert_eq!(rig.app.history.steps().len(), steps + 1);
        let applied = bytes(&rig.app);
        rig.key_z(false);
        assert!(bytes(&rig.app) == before);
        rig.key_z(true);
        assert!(bytes(&rig.app) == applied);
        let dir = std::env::temp_dir().join(format!("curiomesh_gui_lighter_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = rig.ctx.clone();
        rig.app.save_lighter_set(dir.clone(), &ctx);
        rig.finish();
        let stem = bust_file().file_stem().unwrap().to_str().unwrap().to_string();
        let read: Vec<usize> = ladder::lod_paths(&dir, &stem, 3, &rig.app.settings()).iter().map(|p| io::read(p).unwrap().faces()).collect();
        assert!(read[0] == faces && read[1].abs_diff(faces / 2) < 20 && read[2].abs_diff(faces / 4) < 20, "{read:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn game_ready_saves_a_set_shows_its_card_and_is_one_undo_step() {
        let mut rig = Rig::bust();
        rig.app.prefs.choices.bake_size = 256;
        rig.frame(); // an option change is a step of its own
        let before = bytes(&rig.app);
        let steps = rig.app.history.steps().len();
        let dir = std::env::temp_dir().join(format!("curiomesh_gui_ready_{}", std::process::id()));
        let ctx = rig.ctx.clone();
        rig.app.start_ready(dir.clone(), &ctx);
        rig.finish();
        rig.frame();
        let result = rig.app.result.clone().unwrap();
        let (card, files) = result.finished.ready.as_ref().unwrap_or_else(|| panic!("{:?}", rig.app.note));
        println!("{card:?} {files:?}");
        assert_eq!(files.len(), rig.app.lod_levels + 1);
        for n in 0..rig.app.lod_levels {
            assert!(!io::read(&dir.join(format!("{}_LOD{n}.glb", rig.app.model.as_ref().unwrap().stem()))).unwrap().uv.is_empty());
        }
        let shown = rig.with(vec![]);
        assert!(shown.shapes.iter().any(|s| find_text(&s.shape, card.title()).is_some()), "the card is on screen");
        assert_eq!(rig.app.history.steps().len(), steps + 1);
        rig.key_z(false);
        assert!(bytes(&rig.app) == before);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stop_gives_the_window_back_and_loses_nothing() {
        let mut rig = Rig::bust();
        rig.click("Retopologize");
        rig.finish();
        let before = bytes(&rig.app);
        rig.click("Retopologize");
        assert!(rig.app.running.is_some());
        rig.click("Stop");
        let pressed = Instant::now();
        rig.finish();
        assert!(pressed.elapsed().as_secs_f64() < 1.0);
        assert!(rig.app.note.as_ref().is_some_and(|(text, _)| text.starts_with("Stopped")), "{:?}", rig.app.note);
        if bytes(&rig.app) != before {
            assert!(rig.app.result.as_ref().unwrap().finished.stopped);
            rig.key_z(false);
            assert!(bytes(&rig.app) == before);
        }
    }

    #[test]
    fn the_slider_is_quick_and_its_lods_are_what_is_saved() {
        let mut rig = Rig::bust();
        rig.click("Retopologize");
        rig.finish();
        let before = bytes(&rig.app);
        rig.click("Work out sizes");
        rig.finish();
        assert!(bytes(&rig.app) == before, "working out sizes changes nothing");
        let stops = rig.app.sizes_now().unwrap().stops();
        assert!(stops.len() > 2);
        let mut worst = 0.0f64;
        for size in &stops {
            rig.app.preview = Some(size.clone());
            let t = Instant::now();
            let out = rig.with(vec![]);
            let drawn = rig.ctx.tessellate(out.shapes, out.pixels_per_point);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            assert!(!drawn.is_empty());
            println!("{} faces: {ms:.1} ms", size.finished.check.faces);
            worst = worst.max(ms);
        }
        println!("slowest step {worst:.1} ms");
        assert!(worst < 100.0, "{worst:.1} ms");
        rig.click("Cancel");
        assert!(bytes(&rig.app) == before);

        rig.app.preview = Some(stops[0].clone());
        let shown: Vec<usize> = rig.app.lod_set().iter().map(|m| m.finished.check.faces).collect();
        assert_eq!(shown[0], stops[0].finished.check.faces);
        let dir = std::env::temp_dir().join(format!("curiomesh_gui_lods_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = rig.ctx.clone();
        rig.app.save_lods(dir.clone(), &ctx);
        rig.finish();
        let stem = bust_file().file_stem().unwrap().to_str().unwrap().to_string();
        let paths = ladder::lod_paths(&dir, &stem, shown.len(), &rig.app.settings());
        let read: Vec<usize> = paths.iter().map(|p| io::read(p).unwrap().faces()).collect();
        println!("LODs {read:?}");
        assert_eq!(read, shown);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
