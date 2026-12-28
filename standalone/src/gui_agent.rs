// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
//! Lets an AI agent or a script use the app: `curiomesh-gui --agent` is an MCP server on standard input and output, one
//! JSON-RPC message per line (modelcontextprotocol.io). An agent sees the buttons by name and gets the same clicks and
//! keys a person sends, inside this window only: the computer's own mouse and keyboard are never touched. Nothing
//! listens on the network, and without `--agent` none of this runs.

use crate::{App, Screen, Show};
use eframe::egui::accesskit::{Action, ActionData, ActionRequest, NodeId, Role, Toggled};
use eframe::egui::{self, Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2};
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;

const SETTLE: f64 = 0.35; // seconds: sections open and lists scroll over a few frames

// ---------------------------------------------------------------------------------------- the file windows, answered

/// What the agent said to answer the next file window with. Taken by the first one that asks.
#[derive(Default)]
struct Answers {
    paths: Vec<PathBuf>,
    replace: bool,
    refused: Option<String>, // why a window was closed without an answer
}

thread_local! { static ANSWERS: RefCell<Option<Answers>> = const { RefCell::new(None) }; } // Some: an agent runs the app

fn answered(what: &str) -> Option<Option<Vec<PathBuf>>> {
    ANSWERS.with_borrow_mut(|a| {
        let a = a.as_mut()?;
        if a.paths.is_empty() {
            a.refused = Some(format!("This button asks for {what}. Send it again with \"path\"."));
            return Some(None);
        }
        Some(Some(std::mem::take(&mut a.paths)))
    })
}

fn first(paths: Option<Vec<PathBuf>>) -> Option<PathBuf> {
    paths.and_then(|p| p.into_iter().next())
}

pub fn pick_file(dialog: rfd::FileDialog) -> Option<PathBuf> {
    answered("a file to open").map(first).unwrap_or_else(|| dialog.pick_file())
}

pub fn pick_files(dialog: rfd::FileDialog) -> Option<Vec<PathBuf>> {
    answered("files to open").unwrap_or_else(|| dialog.pick_files())
}

pub fn pick_folder(dialog: rfd::FileDialog) -> Option<PathBuf> {
    let Some(given) = answered("a folder") else { return dialog.pick_folder() };
    first(given).filter(|dir| {
        let there = dir.is_dir();
        if !there {
            refuse(format!("There is no folder {}.", dir.display()));
        }
        there
    })
}

pub fn save_file(dialog: rfd::FileDialog, ext: &str) -> Option<PathBuf> {
    let Some(given) = answered("a file name to save as") else { return dialog.save_file() };
    let path = first(given)?;
    if !path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)) {
        refuse(format!("Nothing saved: this saves a .{ext} file, so the path must end in .{ext}."));
        return None;
    }
    let there = curiomesh::export::already_there(&path);
    (there == 0 || may_replace(there) == Some(true)).then_some(path)
}

pub fn running() -> bool {
    ANSWERS.with_borrow(Option::is_some)
}

/// Whether the agent allowed writing over files that are there. None when a person runs the app, who is asked.
pub fn may_replace(there: usize) -> Option<bool> {
    let yes = ANSWERS.with_borrow(|a| a.as_ref().map(|a| a.replace))?;
    if !yes {
        refuse(format!("Nothing saved: {there} of these files are there already. Send it again with \"replace\": true to write over them."));
    }
    Some(yes)
}

fn refuse(why: String) {
    ANSWERS.with_borrow_mut(|a| if let Some(a) = a { a.refused = Some(why) });
}

// ------------------------------------------------------------------------------------------------- what is on screen

struct Seen {
    id: egui::Id,
    name: String,
    role: Role,
    value: Option<String>,
    on: Option<bool>,
    enabled: bool,
    rect: Rect,
    shown: Rect, // the part of it inside its scroll area
    layer: egui::LayerId,
    takes_clicks: bool,
}

impl Seen {
    fn visible(&self) -> bool {
        self.shown.is_positive() && self.shown.contains(self.rect.center())
    }

    fn to_json(&self) -> Value {
        let at = self.rect.center();
        let mut v = json!({"name": self.name, "kind": format!("{:?}", self.role), "at": [at.x.round(), at.y.round()]});
        if let Some(value) = &self.value {
            v["value"] = json!(value);
        }
        if let Some(on) = self.on {
            v["on"] = json!(on);
        }
        if !self.enabled {
            v["disabled"] = json!(true);
        }
        if !self.visible() {
            v["scrolled_away"] = json!(true); // click and set bring it into view first
        }
        v
    }
}

/// Every control and every line of text of the frame just built, top to bottom.
fn seen(ctx: &egui::Context) -> (Vec<Seen>, Vec<String>) {
    let mut all: Vec<Seen> = ctx.viewport(|v| {
        let Some(state) = &v.this_pass.accesskit_state else { return Vec::new() };
        state.nodes.iter().filter_map(|(id, node)| {
            let w = v.this_pass.widgets.get(*id)?;
            let number = node.numeric_value().map(|x| format!("{}", (x * 1e4).round() / 1e4));
            Some(Seen {
                id: *id,
                name: node.label().unwrap_or("").to_string(),
                role: node.role(),
                value: node.value().map(str::to_string).or(number),
                on: node.toggled().map(|t| t == Toggled::True),
                enabled: w.enabled && !node.is_disabled(),
                rect: w.rect,
                shown: w.interact_rect,
                layer: w.layer_id,
                takes_clicks: w.sense.interactive(),
            })
        }).collect()
    });
    all.sort_by(|a, b| (a.rect.top().round(), a.rect.left()).partial_cmp(&(b.rect.top().round(), b.rect.left())).unwrap());
    let words = all.iter().filter_map(|s| match s.role {
        Role::Label => s.value.clone(),
        Role::ProgressIndicator => Some(s.name.clone()), // how far each model of a batch is
        _ => None,
    }).filter(|w| !w.is_empty()).collect();
    let (labels, mut controls): (Vec<Seen>, Vec<Seen>) = all.into_iter().partition(|s| s.role == Role::Label);
    for c in controls.iter_mut().filter(|c| c.name.is_empty()) {
        // No name of its own: the words on it, or else the nearest words before it on its line.
        let words = |l: &&Seen| l.value.as_deref().is_some_and(|v| !v.is_empty()) && l.layer == c.layer;
        let on_it = labels.iter().filter(words).find(|l| c.rect.contains(l.rect.center()));
        let before = || labels.iter().filter(words).filter(|l| l.rect.right() <= c.rect.left() + 1.0 && l.rect.y_range().contains(c.rect.center().y)).max_by(|a, b| a.rect.right().total_cmp(&b.rect.right()));
        c.name = on_it.or_else(before).and_then(|l| l.value.clone()).unwrap_or_default();
    }
    controls.retain(|c| c.takes_clicks && (!matches!(c.role, Role::Unknown | Role::GenericContainer | Role::Window | Role::Pane | Role::ScrollView) || c.name == "Model view"));
    (controls, words)
}

// ---------------------------------------------------------------------------------------------------------- the calls

pub struct Call {
    pub id: Value,
    pub tool: String,
    pub args: Value,
}

struct Doing {
    call: Call,
    frames: VecDeque<Vec<Event>>, // what to send, a frame at a time
    drop: Vec<PathBuf>,
    planned: bool,
    at: Vec<Rect>, // where the controls were a frame ago
    scrolling: bool,
    tries: usize, // how often it was scrolled for
    since: Option<f64>, // when the last of it was sent
    began: f64,
    asked_picture: bool,
}

pub struct Agent {
    calls: mpsc::Receiver<Call>,
    reply: Box<dyn Fn(String)>,
    now: Option<Doing>,
}

const TOOLS: [&str; 8] = ["look", "click", "set", "key", "drag", "scroll", "open", "wait"];

impl Agent {
    pub fn new(calls: mpsc::Receiver<Call>, reply: impl Fn(String) + 'static) -> Agent {
        ANSWERS.set(Some(Answers::default()));
        Agent { calls, reply: Box::new(reply), now: None }
    }

    /// Serve standard input and output. The app closes when the agent does.
    pub fn serve(ctx: &egui::Context) -> Agent {
        let (send, calls) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            for line in std::io::stdin().lock().lines() {
                let Ok(line) = line else { break };
                if line.trim().is_empty() {
                    continue;
                }
                match incoming(&line) {
                    Incoming::Answer(text) => say(&text),
                    Incoming::Call(call) => {
                        if send.send(call).is_err() {
                            return;
                        }
                        ctx.request_repaint();
                    }
                    Incoming::Nothing => {}
                }
            }
            drop(send);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            ctx.request_repaint();
        });
        Agent::new(calls, |text| say(&text))
    }
}

fn say(text: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{text}").and_then(|_| out.flush());
}

enum Incoming {
    Answer(String),
    Call(Call),
    Nothing,
}

fn incoming(line: &str) -> Incoming {
    let fail = |id: Value, code: i32, message: &str| Incoming::Answer(json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}).to_string());
    let Ok(m) = serde_json::from_str::<Value>(line) else { return fail(Value::Null, -32700, "not JSON") };
    let Some(id) = m.get("id").cloned() else { return Incoming::Nothing }; // a notification
    let done = |result: Value| Incoming::Answer(json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string());
    match m["method"].as_str().unwrap_or("") {
        "initialize" => {
            let known = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
            let version = known.into_iter().find(|v| m["params"]["protocolVersion"] == *v).unwrap_or("2025-06-18");
            done(json!({"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": {"name": "CurioMesh", "version": env!("CARGO_PKG_VERSION")},
                "instructions": "Runs the CurioMesh app. Start with look. open a model, click buttons by name, wait for long work, and look with picture: true to see the model."}))
        }
        "ping" => done(json!({})),
        "tools/list" => done(json!({"tools": tools()})),
        "tools/call" => {
            let tool = m["params"]["name"].as_str().unwrap_or("").to_string();
            if !TOOLS.contains(&tool.as_str()) {
                return fail(id, -32602, &format!("no tool named {tool:?}"));
            }
            Incoming::Call(Call { id, tool, args: m["params"]["arguments"].clone() })
        }
        other => fail(id, -32601, &format!("no method named {other:?}")),
    }
}

fn tools() -> Value {
    let picture = json!({"type": "boolean", "description": "Also send a picture of the window"});
    let name = json!({"type": "string", "description": "The control's name, as look gives it"});
    let nth = json!({"type": "integer", "description": "Which one, from 1, when several have that name"});
    let at = json!({"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "[x, y] in the window, as look gives them"});
    let tool = |name: &str, words: &str, mut props: Value, need: &[&str]| {
        props["picture"] = picture.clone();
        json!({"name": name, "description": format!("{words} Answers with what is on screen afterwards."), "inputSchema": {"type": "object", "properties": props, "required": need}})
    };
    json!([
        tool("look", "See the window: its controls, words, the open model, its result, and whether work is running.", json!({}), &[]),
        tool("click", "Click a control by name, or a place. A button that opens a file window needs path, the file or folder to answer it with.",
            json!({"name": name, "nth": nth, "at": at, "double": {"type": "boolean"}, "right": {"type": "boolean"},
                "path": {"type": ["string", "array"], "items": {"type": "string"}, "description": "Full path (or several) for the file window this opens"},
                "replace": {"type": "boolean", "description": "Write over files that are there already. Without it nothing is written over."}}), &[]),
        tool("set", "Set a slider or number box by name.", json!({"name": name, "nth": nth, "value": {"type": ["number", "string"]}}), &["name", "value"]),
        tool("key", "Press a key, such as Ctrl+Z, Ctrl+Shift+Z or Escape.", json!({"key": {"type": "string"}}), &["key"]),
        tool("drag", "Drag from one place to another, to turn the model, move the compare line or draw a loop.", json!({"from": at, "to": at, "right": {"type": "boolean"}}), &["from", "to"]),
        tool("scroll", "Turn the wheel at a place: over the model it zooms.", json!({"at": at, "by": {"type": "number", "description": "Up is positive; 100 is about two notches"}}), &["at", "by"]),
        tool("open", "Open a model, or put several files or a folder in the batch, as if dropped on the window.", json!({"path": {"type": ["string", "array"], "items": {"type": "string"}}}), &["path"]),
        tool("wait", "Wait until the work that is running is done.", json!({"seconds": {"type": "number", "description": "At most this long; 600 when left out"}}), &[]),
    ])
}

fn place(v: &Value) -> Option<Pos2> {
    Some(Pos2::new(v.get(0)?.as_f64()? as f32, v.get(1)?.as_f64()? as f32))
}

fn paths(v: &Value) -> Vec<PathBuf> {
    match v {
        Value::String(s) => vec![s.into()],
        Value::Array(all) => all.iter().filter_map(|p| p.as_str()).map(PathBuf::from).collect(),
        _ => Vec::new(),
    }
}

fn button(pos: Pos2, which: PointerButton, pressed: bool) -> Event {
    Event::PointerButton { pos, button: which, pressed, modifiers: Modifiers::NONE }
}

fn press(key: Key, modifiers: Modifiers) -> Vec<Vec<Event>> {
    [true, false].map(|pressed| vec![Event::Key { key, physical_key: None, pressed, repeat: false, modifiers }]).into()
}

fn request(id: egui::Id, action: Action, data: Option<ActionData>) -> Vec<Event> {
    vec![Event::AccessKitActionRequest(ActionRequest { action, target: NodeId(id.value()), data })]
}

enum Plan {
    Send(Vec<Vec<Event>>),
    ScrollTo(Vec<egui::Id>), // the control, then its neighbours, nearest first
}

fn find<'a>(args: &Value, controls: &'a [Seen]) -> Result<&'a Seen, String> {
    let name = args["name"].as_str().ok_or("Say which control: \"name\", or \"at\" for a place.")?.trim();
    let mut hits: Vec<&Seen> = controls.iter().filter(|c| c.name == name).collect();
    if hits.is_empty() {
        hits = controls.iter().filter(|c| c.name.eq_ignore_ascii_case(name)).collect();
    }
    let nth = args["nth"].as_u64().map(|n| n.max(1) as usize);
    match (hits.len(), nth) {
        (0, _) => Err(format!("Nothing named {name:?} is on screen. There is: {}", controls.iter().map(|c| c.name.as_str()).filter(|n| !n.is_empty()).collect::<Vec<_>>().join(", "))),
        (1, None) => Ok(hits[0]),
        (n, None) => Err(format!("{n} controls are named {name:?}: say which with \"nth\".")),
        (n, Some(k)) => hits.get(k - 1).copied().ok_or(format!("Only {n} controls are named {name:?}.")),
    }
}

fn plan(call: &Call, ctx: &egui::Context) -> Result<Plan, String> {
    let args = &call.args;
    let which = if args["right"] == true { PointerButton::Secondary } else { PointerButton::Primary };
    let target = |controls: &[Seen]| -> Result<Result<(Pos2, egui::Id, Role), Vec<egui::Id>>, String> {
        let c = find(args, controls)?;
        if !c.enabled {
            return Err(format!("{:?} is greyed out now.", c.name));
        }
        if !c.visible() {
            // A list inside a scrolled panel only scrolls itself for its own items, so the neighbours bring the panel along.
            let mut near: Vec<&Seen> = controls.iter().filter(|o| o.layer == c.layer && o.name != "Model view").collect();
            near.sort_by(|a, b| { let far = |s: &Seen| (s.rect.center().y - c.rect.center().y).abs(); far(a).total_cmp(&far(b)) });
            return Ok(Err(std::iter::once(c.id).chain(near.into_iter().map(|o| o.id).filter(|id| *id != c.id)).take(12).collect()));
        }
        let at = c.rect.center();
        if let Some(over) = ctx.layer_id_at(at).filter(|l| *l != c.layer) {
            return Err(format!("{:?} is covered by {}.", c.name, over.short_debug_format()));
        }
        Ok(Ok((at, c.id, c.role)))
    };
    Ok(Plan::Send(match call.tool.as_str() {
        "click" => {
            let at = match place(&args["at"]) {
                Some(at) => at,
                None => match target(&seen(ctx).0)? {
                    Ok((at, ..)) => at,
                    Err(ids) => return Ok(Plan::ScrollTo(ids)),
                },
            };
            let mut frames = vec![vec![Event::PointerMoved(at)]];
            if args["double"] == true {
                frames.extend(vec![vec![button(at, which, true), button(at, which, false)]; 2]); // both within its time, however slow a frame is
            } else {
                frames.extend([vec![button(at, which, true)], vec![button(at, which, false)]]);
            }
            frames.push(vec![Event::PointerGone]);
            frames
        }
        "set" => {
            let (at, id, role) = match target(&seen(ctx).0)? {
                Ok(t) => t,
                Err(ids) => return Ok(Plan::ScrollTo(ids)),
            };
            let text = args["value"].as_str().map(str::to_string).unwrap_or_else(|| args["value"].to_string());
            match role {
                Role::Slider => {
                    let x: f64 = text.trim().parse().map_err(|_| format!("{text:?} is not a number."))?;
                    vec![request(id, Action::SetValue, Some(ActionData::NumericValue(x)))]
                }
                Role::SpinButton | Role::TextInput => {
                    let mut frames = vec![vec![Event::PointerMoved(at)], vec![button(at, which, true)], vec![button(at, which, false)], vec![Event::PointerGone]];
                    frames.extend(press(Key::A, Modifiers::COMMAND | Modifiers::CTRL));
                    frames.push(vec![Event::Text(text)]);
                    frames.extend(press(Key::Enter, Modifiers::NONE));
                    frames
                }
                _ => return Err("That is not a slider or a number box: click it.".into()),
            }
        }
        "key" => {
            let (mut modifiers, mut key) = (Modifiers::NONE, None);
            for part in args["key"].as_str().unwrap_or("").split('+').map(str::trim) {
                match part.to_ascii_lowercase().as_str() {
                    "ctrl" | "cmd" | "command" => modifiers = modifiers | Modifiers::COMMAND | Modifiers::CTRL,
                    "shift" => modifiers = modifiers | Modifiers::SHIFT,
                    "alt" => modifiers = modifiers | Modifiers::ALT,
                    _ => key = Key::from_name(part).or_else(|| Key::from_name(&part.to_ascii_uppercase())),
                }
            }
            press(key.ok_or("Say a key, such as \"Ctrl+Z\".")?, modifiers)
        }
        "drag" => {
            let (from, to) = place(&args["from"]).zip(place(&args["to"])).ok_or("Say \"from\" and \"to\", each [x, y].")?;
            let mut frames = vec![vec![Event::PointerMoved(from)], vec![button(from, which, true)]];
            frames.extend((1..=12).map(|k| vec![Event::PointerMoved(from + (to - from) * (k as f32 / 12.0))]));
            frames.extend([vec![button(to, which, false)], vec![Event::PointerGone]]);
            frames
        }
        "scroll" => {
            let at = place(&args["at"]).ok_or("Say \"at\", [x, y].")?;
            let by = args["by"].as_f64().ok_or("Say \"by\", a number.")? as f32;
            vec![vec![Event::PointerMoved(at)], vec![Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: Vec2::new(0.0, by), modifiers: Modifiers::NONE }]]
        }
        "open" => {
            let all = paths(&args["path"]);
            if let Some(missing) = all.iter().find(|p| !p.exists()) {
                return Err(format!("There is no {}.", missing.display()));
            }
            if all.is_empty() {
                return Err("Say \"path\", the file to open.".into());
            }
            Vec::new()
        }
        _ => Vec::new(), // look and wait send nothing
    }))
}

fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    bytes.chunks(3).flat_map(|c| {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        (0..4).map(move |k| if k <= c.len() { ABC[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' })
    }).collect()
}

fn png(image: &egui::ColorImage) -> Option<String> {
    let rgb: Vec<u8> = image.pixels.iter().flat_map(|c| [c.r(), c.g(), c.b()]).collect();
    let mut out = std::io::Cursor::new(Vec::new());
    image::write_buffer_with_format(&mut out, &rgb, image.size[0] as u32, image.size[1] as u32, image::ColorType::Rgb8, image::ImageFormat::Png).ok()?;
    Some(base64(&out.into_inner()))
}

impl App {
    pub fn listen(&mut self, agent: Agent) {
        self.tour = None; // it covers the window, and is for a person
        self.agent = Some(agent);
    }

    /// Before a frame: put the agent's next clicks and keys in, in place of the mouse's.
    pub fn agent_input(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        let Some(agent) = &mut self.agent else { return };
        ctx.enable_accesskit(); // the list of controls `seen` reads
        let Some(doing) = agent.now.as_mut().filter(|d| d.planned) else { return };
        raw.events.retain(|e| !matches!(e, Event::PointerMoved(_) | Event::PointerGone | Event::PointerButton { .. } | Event::MouseMoved(_) | Event::MouseWheel { .. }));
        for path in doing.drop.drain(..) {
            raw.dropped_files.push(egui::DroppedFile { path: Some(path), ..Default::default() });
        }
        if let Some(events) = doing.frames.pop_front() {
            raw.modifiers = events.iter().find_map(|e| if let Event::Key { modifiers, .. } = e { Some(*modifiers) } else { None }).unwrap_or_default();
            raw.events.extend(events);
        }
    }

    /// After a frame: start the next call, or answer the one that is done.
    pub fn agent_turn(&mut self, ctx: &egui::Context) {
        let Some(mut agent) = self.agent.take() else { return };
        let time = ctx.input(|i| i.time);
        if agent.now.is_none() {
            if let Ok(call) = agent.calls.try_recv() {
                agent.now = Some(Doing { call, frames: VecDeque::new(), drop: Vec::new(), planned: false, at: Vec::new(), scrolling: false, tries: 0, since: None, began: time, asked_picture: false });
            }
        }
        if let Some(doing) = &mut agent.now {
            ctx.request_repaint();
            if let Some((content, error)) = self.agent_step(doing, ctx, time) {
                (agent.reply)(json!({"jsonrpc": "2.0", "id": doing.call.id, "result": {"content": content, "isError": error}}).to_string());
                agent.now = None;
            }
        }
        self.agent = Some(agent);
    }

    /// The answer's content and whether it is an error, once there is one.
    fn agent_step(&mut self, doing: &mut Doing, ctx: &egui::Context, time: f64) -> Option<(Value, bool)> {
        let text = |s: String| json!([{"type": "text", "text": s}]);
        if !doing.planned {
            if ctx.viewport(|v| v.this_pass.accesskit_state.is_none()) {
                return None; // the first frame has no list of controls yet
            }
            // A panel still scrolling to a result or a message would carry the button away from the click.
            let at: Vec<Rect> = seen(ctx).0.iter().map(|c| c.rect).collect();
            if at != doing.at && time - doing.began < 5.0 {
                doing.at = at;
                return None;
            }
            match plan(&doing.call, ctx) {
                Err(why) => return Some((text(why), true)),
                Ok(Plan::ScrollTo(ids)) if doing.tries < ids.len() => {
                    doing.frames = [request(ids[doing.tries], Action::ScrollIntoView, None)].into();
                    (doing.scrolling, doing.tries) = (true, doing.tries + 1);
                }
                Ok(Plan::ScrollTo(_)) => return Some((text("That control can't be brought into view: the window may be too small.".into()), true)),
                Ok(Plan::Send(frames)) => {
                    (doing.scrolling, doing.frames) = (false, frames.into());
                    let (given, args) = (paths(&doing.call.args["path"]), &doing.call.args);
                    if doing.call.tool == "open" {
                        doing.drop = given;
                    } else {
                        ANSWERS.set(Some(Answers { paths: given, replace: args["replace"] == true, refused: None }));
                    }
                }
            }
            (doing.planned, doing.since) = (true, None);
            return None;
        }
        if !doing.frames.is_empty() || !doing.drop.is_empty() {
            return None;
        }
        if time - *doing.since.get_or_insert(time) < SETTLE {
            return None;
        }
        if doing.scrolling {
            doing.planned = false; // it is in view now: click it
            return None;
        }
        let busy = self.running.is_some() || self.batch.running();
        if doing.call.tool == "wait" && busy && time - doing.began < doing.call.args["seconds"].as_f64().unwrap_or(600.0) {
            doing.since = Some(time); // and once it is done, let the panel scroll to the result
            return None;
        }
        let mut image = None;
        if doing.call.args["picture"] == true {
            if !doing.asked_picture {
                doing.asked_picture = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                return None;
            }
            image = Some(ctx.input(|i| i.events.iter().find_map(|e| if let Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None }))?);
        }
        let refused = ANSWERS.with_borrow_mut(|a| std::mem::take(a.get_or_insert_default())).refused;
        let mut content = text(self.agent_view(ctx).to_string());
        if let Some(why) = &refused {
            content[0]["text"] = json!(why);
        }
        if let Some(data) = image.and_then(|i| png(&i)) {
            content.as_array_mut().unwrap().push(json!({"type": "image", "data": data, "mimeType": "image/png"}));
        }
        Some((content, refused.is_some()))
    }

    fn agent_view(&self, ctx: &egui::Context) -> Value {
        let (controls, words) = seen(ctx);
        let name = |p: &Path| p.display().to_string();
        let job = self.running.is_some() || self.batch.running();
        let mut v = json!({
            "screen": match self.screen { Screen::Home => "Home", Screen::Model => "Model", Screen::Batch => "Batch" },
            "busy": job,
            "controls": controls.iter().map(Seen::to_json).collect::<Vec<_>>(),
            "words": words,
        });
        if job && !self.last_line.is_empty() {
            v["doing"] = json!(self.last_line);
        }
        if let Some((note, error)) = &self.note {
            v["note"] = json!({"text": note, "error": error});
        }
        if let Some(m) = &self.model {
            v["model"] = json!({"path": name(&m.path), "faces": m.mesh.faces()});
        }
        if let Some(shown) = self.preview.as_ref().or(self.result.as_ref()) {
            v["result"] = json!({"faces": shown.finished.check.faces, "view_change": shown.finished.loss, "applied": self.preview.is_none()});
        }
        if let Some(c) = &self.camera {
            v["view"] = json!({"show": match self.show { Show::Split => "Side by side", Show::Original => "Original", Show::Result => "Result" }, "turned": c.up, "zoom": c.zoom, "yaw": c.yaw, "pitch": c.pitch, "line": self.split});
        }
        v["history"] = json!({"steps": self.history.steps().len(), "now": self.history.now().map(|s| s.label.clone())});
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_standard() {
        for (bytes, want) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foobar", "Zm9vYmFy")] {
            assert_eq!(base64(bytes.as_bytes()), want);
        }
    }

    #[test]
    fn messages_are_answered_as_mcp() {
        let answer = |line: &str| match incoming(line) { Incoming::Answer(a) => serde_json::from_str::<Value>(&a).unwrap(), _ => panic!("{line}") };
        assert_eq!(answer(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#)["result"]["protocolVersion"], "2025-03-26");
        let listed = answer(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        let names: Vec<&str> = listed["result"]["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, TOOLS);
        assert_eq!(answer("not json")["error"]["code"], -32700);
        assert_eq!(answer(r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"rm"}}"#)["error"]["code"], -32602);
        assert!(matches!(incoming(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#), Incoming::Nothing));
    }
}
