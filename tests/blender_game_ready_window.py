# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Make Game-Ready Asset in a real Blender window (a background Blender has no undo stack and no panel). Run with
bench/rough/lowblender_window.sh <log> tests/blender_game_ready_window.py <shot folder>

On a made-up sphere at bake size 1024: the Stop button mid-bake, then the whole run as the button does it (modal, in
slices), a screenshot of the 3D view with the panel and dashboard while it bakes and another when it is done, then
Ctrl+Z and Ctrl+Shift+Z. Quits Blender at the end; exits 1 on any failure.
"""

import faulthandler
import importlib
from pathlib import Path
import sys
import tempfile
import time
import traceback

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
_STACK = open(Path(sys.argv[sys.argv.index('--') + 1]) / 'stack.txt', 'w')
faulthandler.dump_traceback_later(60, repeat=True, file=_STACK)  # a stall shows its Python stack there
addon = importlib.import_module(REPO.name)
bpy.context.preferences.view.show_splash = False  # it covers half the picture
addon.register()
guided = importlib.import_module(REPO.name + ".guided")
game_ready = importlib.import_module(REPO.name + ".game_ready")
sliced = importlib.import_module(REPO.name + ".sliced")

SHOTS = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else Path(tempfile.mkdtemp())
SHOTS.mkdir(parents=True, exist_ok=True)
FAILS = []
S = {"phase": "setup", "ticks": 0, "seen": False, "shot1": False, "out": Path(tempfile.mkdtemp())}


_tick = sliced.tick


def _logged_tick(stage, fraction=None):  # what the dashboard is told, with the time, so a stall shows where
    _tick(stage, fraction)
    if sliced.JOB is not None and sliced.JOB.stage != S.get("last"):
        S["last"] = sliced.JOB.stage
        print("STAGE", round(time.time() - T0, 1), sliced.JOB.stage, round(sliced.JOB.fraction, 2), flush=True)


sliced.tick = _logged_tick
T0 = time.time()


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def lods():
    return sorted(o.name for o in bpy.data.objects if "curiomesh_lod" in o)


def window_area():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return win, area, next(r for r in area.regions if r.type == "WINDOW")


def override():
    win, area, region = window_area()
    return bpy.context.temp_override(window=win, area=area, region=region)


def scroll_panel(pixels):
    win, area, _region = window_area()
    ui = next(r for r in area.regions if r.type == "UI")
    with bpy.context.temp_override(window=win, area=area, region=ui):
        bpy.ops.view2d.scroll_down(deltay=pixels)


def shot(name):
    with override():
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)  # draw the window now, so the picture is not of a half-built frame
    with override():
        bpy.ops.screen.screenshot_area(filepath=str(SHOTS / name))
    print("SHOT", SHOTS / name, flush=True)


def setup():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0)
    obj = bpy.context.active_object
    obj.name = obj.data.name = "Rock"
    rng = np.random.default_rng(1)
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) * (1 + 0.03 * rng.standard_normal((len(co) // 3, 1)))
    obj.data.vertices.foreach_set("co", co.ravel())
    mat = bpy.data.materials.new("Red")
    mat.use_nodes = True
    next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.8, 0.1, 0.1, 1)
    obj.data.materials.append(mat)
    gs = bpy.context.scene.curiomesh_guided
    gs.bake_size, gs.auto_profile = "1024", "GAME"
    guided.state["no_ask"] = True
    _win, area, region = window_area()
    area.spaces.active.show_region_ui = True
    importlib.import_module(REPO.name + ".ui").apply_category("Item")  # the tab the sidebar opens on
    win = bpy.context.window_manager.windows[0]
    win.cursor_warp(300, 300)  # any mouse move closes the splash screen
    win.cursor_warp(320, 340)
    importlib.import_module(REPO.name + ".overlay")._settings().hud_enabled = True  # the dashboard, with its bar and Stop
    with override():
        bpy.ops.view3d.view_selected()
        bpy.ops.ed.undo_push(message="start")


def start(name):
    print("START", name, "active object:", bpy.context.object, "JOB:", sliced.JOB, flush=True)
    game_ready._ASKED["ui"] = True  # the button was pressed: run in slices, in this window
    with override():
        print("poll:", bpy.ops.curiomesh.game_ready.poll(), flush=True)
        bpy.ops.curiomesh.game_ready("EXEC_DEFAULT", filepath=str(S["out"] / name), engine="GODOT")
    print("STARTED", name, flush=True)


def tick():
    try:
        phase = S["phase"]
        job = sliced.JOB
        if phase == "setup":
            setup()
            start("stopped.glb")
            S["phase"], S["ticks"] = "stop_run", 0
        elif phase == "stop_run":
            if job is not None and "Baking the BaseColor" in job.stage:
                with override():
                    bpy.ops.curiomesh.guided_stop_work()  # the dashboard's Stop button
                S["phase"] = "stop_wait"
            elif job is None and S["ticks"] > 4:
                ok(False, "the run ended before the colour map")
                S["phase"] = "quit"
            S["ticks"] += 1
        elif phase == "stop_wait":
            if job is None:
                ok(lods() == [] and not list(S["out"].iterdir()), f"Stop between maps: no LOD objects, no files ({lods()}, {[p.name for p in S['out'].iterdir()]})")
                ok("Rock" in bpy.data.objects, "your original is still there")
                start("rock.glb")
                S["phase"], S["ticks"] = "run", 0
        elif phase == "run":
            if job is not None:
                S["seen"] = True
                if "Baking" in job.stage and not S["shot1"]:
                    S["ticks"] += 1
                    if S["ticks"] >= 3:
                        S["stage"] = job.stage
                        scroll_panel(-2000)
                        scroll_panel(360)
                        shot("panel_running.png")
                        S["shot1"] = True
            elif S["seen"]:
                ok(S["shot1"], f"the readout showed a stage while it ran: {S.get('stage')}")
                ok(lods() == ["Rock_LOD0", "Rock_LOD1", "Rock_LOD2"], f"three LODs: {lods()}")
                ok(sorted(p.name for p in S["out"].iterdir()) == ["rock.glb", "rock_check.png", "rock_check_close.png"], f"files: {sorted(p.name for p in S['out'].iterdir())}")
                for area in bpy.context.window_manager.windows[0].screen.areas:
                    area.tag_redraw()
                S["phase"], S["ticks"] = "settle", 0
        elif phase == "settle":
            S["ticks"] += 1
            if S["ticks"] >= 12:  # the picture previews are made in the background
                scroll_panel(-2000)
                for _ in range(4):  # the sidebar can only scroll to the end of what it has drawn: draw, scroll again
                    scroll_panel(700)
                    with override():
                        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
                shot("panel_done.png")
                with override():
                    bpy.ops.ed.undo()
                ok(lods() == [], f"Ctrl+Z removes the LOD objects: {lods()}")
                ok((S["out"] / "rock.glb").exists(), "the files stay")
                with override():
                    bpy.ops.ed.redo()
                ok(lods() == ["Rock_LOD0", "Rock_LOD1", "Rock_LOD2"], f"Ctrl+Shift+Z brings them back: {lods()}")
                S["phase"] = "quit"
        if S["phase"] == "quit":
            print("FAILS:", FAILS, flush=True)
            bpy.ops.wm.quit_blender()
            return None
    except Exception:
        traceback.print_exc()
        FAILS.append("exception")
        print("FAILS:", FAILS, flush=True)
        bpy.ops.wm.quit_blender()
        return None
    return 0.5


bpy.app.timers.register(tick, first_interval=3.0)
