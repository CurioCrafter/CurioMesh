// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! CurioMesh, the desktop app: drop a model in, pick what it is for, and compare the original with the new quads side
//! by side. The work is the same as `curiomesh` on the command line (`retopo`, `issues`).

#![cfg_attr(windows, windows_subsystem = "windows")] // no console window behind the app

mod gui_batch;
mod gui_guide;
mod gui_prefs;

use curiomesh::settings::{self, Mirror};
use curiomesh::{export, fix, io, issues, retopo};
use gui_batch::Batch;
use gui_prefs::{Prefs, CUSTOM};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, StrokeKind, TextStyle, Vec2};
use std::path::PathBuf;
use std::sync::mpsc;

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
    z_up: bool, // Blender and many CAD exports stand on Z; glTF and most game files on Y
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
        Camera { yaw: 0.6, pitch: 0.35, zoom: 1.0, focus, radius, z_up }
    }

    /// A direction in the model turned so that its up axis points up on screen.
    fn upright(&self, v: [f32; 3]) -> [f32; 3] {
        if self.z_up { [v[0], v[2], -v[1]] } else { v }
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
    Done(Result<Finished, String>),
}

struct Finished {
    mesh: io::Mesh,
    loss: f64,
    seconds: f64,
    check: issues::Check,
    tidy: Option<String>, // what Tidy Up did
    follow: Option<(f64, f64)>, // how closely the drawn loops were followed
    stroke_notes: Vec<String>,
}

struct Loaded {
    path: PathBuf,
    mesh: io::Mesh,
    drawable: Drawable,
}

#[derive(Clone, Copy, PartialEq)]
enum Screen {
    Home,
    Model,
    Batch,
}

struct App {
    screen: Screen,
    prefs: Prefs,
    saved: String, // the prefs as last written, to save only on a change
    model: Option<Loaded>,
    result: Option<(Finished, Drawable)>,
    running: Option<mpsc::Receiver<Message>>,
    last_line: String,
    note: Option<(String, bool)>, // (message, is an error)
    camera: Option<Camera>,
    show: Show,
    split: f32,
    picked_spot: Option<usize>,
    fixes: Vec<(io::Mesh, f64)>, // the result (and its view change) before each spot fix, for Put back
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
    fn new(cc: &eframe::CreationContext) -> App {
        style(&cc.egui_ctx);
        let prefs = Prefs::load();
        let env = |k: &str| std::env::var(k).unwrap_or_default();
        let mut app = App {
            screen: Screen::Home,
            saved: prefs.to_json().to_string(),
            tour: (!prefs.tour_done).then_some(0),
            tour_forget: true,
            prefs,
            model: None,
            result: None,
            running: None,
            last_line: String::new(),
            note: None,
            camera: None,
            show: Show::Split,
            split: 0.5,
            picked_spot: None,
            fixes: Vec::new(),
            pending: None,
            batch: Batch::default(),
            guide_open: false,
            guide_topic: 0,
            shot: std::env::var_os("CURIOMESH_SHOT").map(PathBuf::from),
            shot_asked: false,
            frames: 0,
            batch_demo: false,
            strokes: Vec::new(),
            drawing: false,
            drawing_now: false,
        };
        let files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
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
                self.camera = Some(Camera::framing(&mesh.points));
                self.prefs.choices.count = (mesh.faces() / 8).max(100);
                self.prefs.remember(&path);
                self.model = Some(Loaded { drawable: Drawable::of(&mesh), path, mesh });
                self.result = None;
                self.picked_spot = None;
                (self.fixes, self.pending) = (Vec::new(), None);
                self.note = None;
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
                let drawable = Drawable::of(&mesh);
                self.result = Some((Finished { check: issues::check(&mesh), mesh, loss: row.loss, seconds: row.seconds, tidy: None, follow: None, stroke_notes: vec![] }, drawable));
                (self.fixes, self.pending) = (Vec::new(), None);
            }
            Err(e) => self.note = Some((format!("Couldn't read the result. {e}"), true)),
        }
    }

    fn start(&mut self, ctx: &egui::Context) {
        let Some(model) = &self.model else { return };
        let source = model.mesh.clone();
        let mut settings = self.prefs.choices.settings(true);
        settings.strokes = self.strokes.clone();
        let (send, receive) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let log = |line: &str| {
                let _ = send.send(Message::Log(line.trim().to_string()));
                ctx.request_repaint();
            };
            let done = gui_batch::retopo_checked(&source, &settings, log).map(|(out, check)| Finished { check, mesh: out.mesh, loss: out.loss, seconds: out.seconds, tidy: out.tidy, follow: out.follow, stroke_notes: out.stroke_notes });
            let _ = send.send(Message::Done(done));
            ctx.request_repaint();
        });
        self.running = Some(receive);
        self.last_line = "Reading the model".into();
        self.note = None;
        self.picked_spot = None;
    }

    fn poll(&mut self) {
        let Some(receive) = &self.running else { return };
        while let Ok(message) = receive.try_recv() {
            match message {
                Message::Log(line) => self.last_line = line,
                Message::Done(Ok(finished)) => {
                    let drawable = Drawable::of(&finished.mesh);
                    self.result = Some((finished, drawable));
                    (self.fixes, self.pending) = (Vec::new(), None);
                    self.running = None;
                    self.show = Show::Split;
                    return;
                }
                Message::Done(Err(e)) => {
                    self.note = Some((format!("Retopology stopped: {e}"), true));
                    self.running = None;
                    return;
                }
            }
        }
    }

    fn save(&mut self) {
        let (Some(model), Some((finished, _))) = (&self.model, &self.result) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        let settings = self.prefs.choices.settings(true);
        let target = settings.export.clone();
        let ext = target.format.ext();
        let mut dialog = rfd::FileDialog::new().add_filter(ext, &[ext]).set_file_name(format!("{stem}_curiomesh.{ext}"));
        if let Some(folder) = model.path.parent() {
            dialog = dialog.set_directory(folder);
        }
        if let Some(path) = dialog.save_file() {
            // ponytail: a bake runs here on the window's thread (a few seconds at 2048); move it to a worker if that's too long.
            let mut said = Vec::new();
            let saved = settings::write(&model.mesh, &finished.mesh, &path, &settings, &mut |line| said.push(line.trim().to_string()));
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
        let (Some(model), Some((finished, _))) = (&self.model, &self.result) else { return };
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
        let (Some(model), Some((finished, _))) = (&self.model, self.result.take()) else { return };
        // ponytail: the view change is measured on this thread; a few seconds on a model of millions of faces.
        let settings = self.prefs.choices.settings(true);
        let loss = retopo::measure(&model.mesh, &done.mesh, settings.pixels, settings.gpu, settings.baked);
        self.note = Some((format!("Spot fixed: {} faces there now, {} before. Bad faces {} -> {}.", done.faces_after, done.faces_before, done.bad_before, done.bad_after), false));
        self.fixes.push((finished.mesh, finished.loss));
        let drawable = Drawable::of(&done.mesh);
        self.result = Some((Finished { check: issues::check(&done.mesh), mesh: done.mesh, loss, seconds: finished.seconds, tidy: None, follow: None, stroke_notes: vec![] }, drawable));
        (self.picked_spot, self.pending) = (None, None);
    }

    /// Put back: the result as it was before the last spot fix.
    fn put_back(&mut self) {
        let (Some((mesh, loss)), Some((finished, _))) = (self.fixes.pop(), &self.result) else { return };
        let seconds = finished.seconds;
        let drawable = Drawable::of(&mesh);
        self.result = Some((Finished { check: issues::check(&mesh), mesh, loss, seconds, tidy: None, follow: None, stroke_notes: vec![] }, drawable));
        (self.picked_spot, self.pending) = (None, None);
        self.note = Some(("Put back as it was before the last fix.".into(), false));
    }

    fn save_report(&mut self) {
        let (Some(model), Some((finished, _))) = (&self.model, &self.result) else { return };
        let stem = model.path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
        if let Some(path) = rfd::FileDialog::new().add_filter("JSON", &["json"]).set_file_name(format!("{stem}_issues.json")).save_file() {
            let report = serde_json::json!({"source_faces": model.mesh.faces(), "faces": finished.check.faces, "loss": finished.loss, "seconds": finished.seconds, "check": finished.check.to_json(200)});
            self.note = Some(match std::fs::write(&path, serde_json::to_string_pretty(&report).unwrap()) {
                Ok(()) => (format!("Saved {}", path.display()), false),
                Err(e) => (format!("Couldn't save: {e}"), true),
            });
        }
    }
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
        self.poll();
        self.batch.poll();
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
        let now = self.prefs.to_json().to_string();
        if now != self.saved {
            self.prefs.save();
            self.saved = now;
        }
        self.screenshot(ctx);
    }
}

const SIDE: f32 = 336.0;

fn side_frame() -> egui::Frame {
    egui::Frame::new().fill(PANEL).inner_margin(egui::Margin { left: 24, right: 18, top: 8, bottom: 16 })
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
        if let Some(path) = rfd::FileDialog::new().add_filter("3D models", &curiomesh::batch::READABLE).pick_file() {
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
            if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                self.batch.add([dir]);
                self.screen = Screen::Batch;
            }
        }
        let (rect, response) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 74.0), Sense::hover());
        ui.painter().rect_stroke(rect, 8.0, Stroke::new(1.0, LINE), StrokeKind::Inside);
        ui.painter().text(rect.center() - Vec2::new(0.0, 9.0), Align2::CENTER_CENTER, "or drop files or a folder here", FontId::proportional(15.0), TEXT);
        ui.painter().text(rect.center() + Vec2::new(0.0, 12.0), Align2::CENTER_CENTER, "OBJ, glTF, GLB, PLY.  One file opens. Several go to a batch.", FontId::proportional(12.5), MUTED);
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
                egui::ComboBox::from_id_salt("preset").width(ui.available_width() - 8.0).selected_text(c.label()).show_ui(ui, |ui| {
                    for (key, label, words) in gui_prefs::uses() {
                        if ui.selectable_label(c.preset == key, label).on_hover_text(words).clicked() {
                            c.pick(key);
                        }
                    }
                }).response.on_hover_text("What the model is for. This sets how much of the view may change.");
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
                if response.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("{words}. Click to use it.")).clicked() {
                    c.pick(key);
                }
                ui.add_space(-2.0);
            }
            if c.preset == CUSTOM {
                ui.add(egui::Slider::new(&mut c.custom_detail, 0.5..=15.0).suffix("% may change").step_by(0.5)).on_hover_text("The most the view may change. Lower keeps more faces and detail.");
            }
            section(ui, "Options");
            if count_ok {
                ui.checkbox(&mut c.aim_for_count, "Aim for a face count instead").on_hover_text("Ask for about this many faces and ignore the view-change limit. Good for a fixed budget.");
                if c.aim_for_count {
                    ui.add(egui::DragValue::new(&mut c.count).range(24..=5_000_000).speed(50.0).suffix(" faces")).on_hover_text("About how many faces the result should have.");
                }
            } else {
                ui.label(RichText::new("A fixed face count suits one model, so a batch uses the limit above.").small().color(MUTED));
            }
            ui.horizontal(|ui| {
                ui.label("Tidy Up");
                ui.label(RichText::new("More detail").small().color(MUTED));
                ui.add(egui::Slider::new(&mut c.tidy, 0.0..=1.0).step_by(0.5).show_value(false)).on_hover_text("Tidy Up: fewer poles at about the same faces. Messy patches round poles are redrawn as plain grids, and kept only if the view changes at most 1 point more. Off at the left, one round in the middle, two rounds and spun edges at the right.");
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
                    } else {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.add(egui::Label::new(RichText::new(&self.last_line).color(MUTED).small()).truncate());
                        });
                    }
                    self.result_section(ui);
                }
                if let Some((text, error)) = &self.note {
                    ui.add_space(10.0);
                    ui.label(RichText::new(text).color(if *error { RED } else { GREEN }));
                }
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
                if ui.add_enabled(!self.strokes.is_empty(), egui::Button::new("Undo")).on_hover_text("Take the last stroke away.").clicked() {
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
                        self.batch.start(settings, ctx);
                    }
                } else {
                    let button = egui::Button::new(RichText::new("Cancel").size(16.0).strong()).stroke(Stroke::new(1.5, RED)).corner_radius(8.0);
                    if ui.add_sized([ui.available_width(), 40.0], button).on_hover_text("Stop after the model in progress. Finished results stay saved.").clicked() {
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
        let Some((finished, _)) = &self.result else { return };
        let source_faces = self.model.as_ref().map_or(0, |m| m.mesh.faces());
        let limit = self.prefs.choices.detail();
        let (quads, faces, loss, bad, seconds, spots) = (finished.check.quads, finished.check.faces, finished.loss, finished.check.bad, finished.seconds, finished.check.spots.len());
        let rows: Vec<(String, f64)> = finished.check.spots.iter().take(100).map(|s| {
            let kinds: Vec<String> = issues::KINDS.iter().zip(s.kinds).filter(|(_, n)| *n > 0).map(|(k, n)| format!("{n} {}", plural(k, n))).collect();
            (kinds.join(", "), s.score)
        }).collect();
        section(ui, "Result");
        let use_name = gui_prefs::uses().into_iter().find(|u| u.0 == self.prefs.choices.preset).map_or("", |u| u.1);
        let asked = (!self.prefs.choices.aim_for_count).then_some(limit);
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
            let fits = self.prefs.choices.aim_for_count || loss <= limit * 1.1;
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
        self.fix_buttons(ui);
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
        let picked = self.picked_spot;
        let (mut redo, mut keep, mut back) = (false, false, false);
        ui.horizontal_wrapped(|ui| {
            if picked.is_some() {
                redo = ui.button("Redo this spot").on_hover_text("Remake the faces round this spot with smaller quads that follow the original closely. The rest stays as it is.").clicked();
                keep = ui.button("Keep original here").on_hover_text("Put the original's own faces back round this spot, as quads. Shows how many faces it adds before it is applied.").clicked();
            }
            if !self.fixes.is_empty() {
                back = ui.button("Put back").on_hover_text("Undo the last spot fix.").clicked();
            }
        });
        match (picked, redo, keep, back) {
            (Some(i), true, _, _) => self.fix_spot(i, false),
            (Some(i), _, true, _) => self.fix_spot(i, true),
            (_, _, _, true) => self.put_back(),
            _ => {}
        }
    }

    fn focus_spot(&mut self) {
        let (Some(i), Some((finished, _)), Some(camera)) = (self.picked_spot, &self.result, &mut self.camera) else { return };
        let spot = &finished.check.spots[i];
        camera.focus = spot.center.map(|x| x as f32);
        camera.zoom = (camera.radius / (spot.radius as f32 * 4.0).max(camera.radius * 0.02)).clamp(1.0, 40.0);
        self.show = Show::Result;
    }

    fn viewport(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().frame(egui::Frame::new().fill(SLATE)).show(ctx, |ui| {
            let rect = ui.max_rect();
            let response = ui.allocate_rect(rect, Sense::click_and_drag());
            let Some(model) = &self.model else {
                ui.painter().text(rect.center() - Vec2::new(0.0, 14.0), Align2::CENTER_CENTER, "Open a model from Home", FontId::proportional(24.0), TEXT);
                ui.painter().text(rect.center() + Vec2::new(0.0, 18.0), Align2::CENTER_CENTER, "CurioMesh keeps how it looks and gives you clean quads", FontId::proportional(15.0), MUTED);
                return;
            };
            let camera = self.camera.as_mut().unwrap();
            let split_x = rect.left() + self.split * rect.width();
            let handle = Rect::from_center_size(Pos2::new(split_x, rect.center().y), Vec2::new(16.0, rect.height()));
            let on_handle = self.result.is_some() && self.show == Show::Split && response.hover_pos().is_some_and(|p| handle.contains(p));
            // Draw loops: the left button draws on the model, the right one turns the view.
            let started_on_handle = self.result.is_some() && self.show == Show::Split && ui.input(|i| i.pointer.press_origin()).is_some_and(|p| handle.contains(p));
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
                *camera = Camera::framing(&model.mesh.points);
                self.picked_spot = None;
            }
            if on_handle {
                ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
            let camera = self.camera.as_ref().unwrap();
            let mut highlight: Option<&[usize]> = self.picked_spot.and_then(|i| self.result.as_ref().map(|(f, _)| f.check.spots[i].faces.as_slice()));
            let mut shown = self.result.as_ref().map(|(_, d)| d);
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
            let has_result = self.result.is_some();
            egui::Area::new(egui::Id::new("show")).anchor(Align2::RIGHT_TOP, Vec2::new(-14.0, 60.0)).show(ctx, |ui| {
                egui::Frame::new().fill(PANEL).corner_radius(8.0).inner_margin(4.0).stroke(Stroke::new(1.0, LINE)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if has_result {
                            ui.selectable_value(&mut show, Show::Split, "Side by side").on_hover_text("Original on the left, new quads on the right. Drag the line to compare.");
                            ui.selectable_value(&mut show, Show::Original, "Original").on_hover_text("Only the original model.");
                            ui.selectable_value(&mut show, Show::Result, "Result").on_hover_text("Only the new quads.");
                            ui.separator();
                        }
                        turn = ui.button("Upright").on_hover_text("Stand the model on its other axis, if it lies on its side").clicked();
                    });
                });
            });
            self.show = show;
            if turn {
                if let Some(camera) = &mut self.camera {
                    camera.z_up = !camera.z_up;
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
            if self.picked_spot.is_none() && self.pending.is_none() && self.fixes.is_empty() && self.note.is_none() && self.result.as_ref().is_some_and(|(f, _)| n < f.check.spots.len()) {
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
const GOOD_CHANGE: f64 = 1.2; // view change up to this many times the detail asked is still good
const CHECK_CHANGE: f64 = 2.0; // past this it is a real problem
const CHECK_PER_1000: f64 = 5.0; // bad faces per 1,000 faces: below is "check", above a real problem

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

fn main() -> eframe::Result {
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/curiomesh.png")).ok();
    // CURIOMESH_SIZE=1280x720 opens at that size, to check the layout.
    let size = std::env::var("CURIOMESH_SIZE").ok().and_then(|s| s.split_once('x').and_then(|(w, h)| Some([w.parse().ok()?, h.parse().ok()?]))).unwrap_or([1360.0, 840.0]);
    let mut viewport = egui::ViewportBuilder::default().with_title("CurioMesh").with_inner_size(size).with_min_inner_size([900.0, 560.0]);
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
        (camera.yaw, camera.pitch, camera.z_up) = (0.0, 0.0, false);
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::splat(400.0));
        let target = [0.3f32, -0.2, 1.0];
        let at = camera.project(target, rect).0;
        let p = camera.pick(&Drawable::of(&mesh), at, rect).unwrap();
        assert!((0..3).all(|k| (p[k] - target[k] as f64).abs() < 1e-4), "{p:?}");
        assert!(camera.pick(&Drawable::of(&mesh), Pos2::new(1.0, 1.0), rect).is_none(), "off the model");
    }
}
