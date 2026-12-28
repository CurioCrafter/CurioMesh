# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Reduce for Games in a real Blender window (a background Blender has no timers and no panel). Run with
bench/rough/lowblender_window.sh <log> tests/blender_game_reduce_window.py <shot folder>

On a made-up textured sheet: Preview works from its timer while Blender keeps drawing (the longest pause is printed), a
picture of the panel, card and markers; a size change with Ctrl+Z and Ctrl+Shift+Z; Ctrl+Z past Preview and back; Apply
from its button with one Ctrl+Z and Ctrl+Shift+Z; the panel after Apply. Quits Blender at the end; exits 1 on any failure.
"""

import importlib
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent), str(REPO / "tests")]
addon = importlib.import_module(REPO.name)
bpy.context.preferences.view.show_splash = False  # it covers half the picture
addon.register()
R, overlay = (importlib.import_module(f"{REPO.name}.{n}") for n in ("game_reduce", "overlay"))
from test_gamelod import islands  # noqa: E402

SHOTS = Path(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv and len(sys.argv) > sys.argv.index("--") + 1 else Path(tempfile.mkdtemp())
SHOTS.mkdir(parents=True, exist_ok=True)
FAILS = []
beat = {"last": time.perf_counter(), "longest": 0.0, "on": False}


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def override(region_type="WINDOW"):
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return bpy.context.temp_override(window=win, area=area, region=next(r for r in area.regions if r.type == region_type))


def do(op, *args, **kw):
    with override():
        return op(*args, **kw)


def shot(name):
    do(bpy.ops.wm.redraw_timer, type="DRAW_WIN_SWAP", iterations=2)
    do(bpy.ops.screen.screenshot_area, filepath=str(SHOTS / name))
    print("SHOT", SHOTS / name, flush=True)


def ts():
    return bpy.context.scene.curiomesh_game


def previews():
    return [o for o in bpy.data.objects if overlay.is_preview(o, R.KIND)]


def settled():
    s = R.live["session"]
    return s is not None and s.steps is None and s.shown is not None and s.shown[1] == s.want(ts())[1][R._shown(ts())]


def matches(what):
    """Panel, preview and objects say the same."""
    s, shown = R.live["session"], previews()
    tris = sum(len(p.vertices) - 2 for p in shown[0].data.polygons) if shown else 0
    ok(len(shown) == 1 and tris == s.result(ts())["size"]["triangles"] and bpy.data.objects["Sheet"].hide_get(), f"{what}: one preview, {tris} triangles, as the card says; the source hidden")


def story():
    """Yields a condition to wait for."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    co, tris, layers = islands(256, 4)
    mesh = bpy.data.meshes.new("Sheet")
    mesh.from_pydata(co.tolist(), [], tris.tolist())
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", layers["uv:UVMap"].astype(np.float32).ravel())
    obj = bpy.data.objects.new("Sheet", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    win = bpy.context.window_manager.windows[0]
    next(a for a in win.screen.areas if a.type == "VIEW_3D").spaces.active.show_region_ui = True
    importlib.import_module(REPO.name + ".ui").apply_category("Item")
    R.CURIOMESH_PT_game_reduce.bl_options = set()
    bpy.utils.unregister_class(R.CURIOMESH_PT_game_reduce)
    bpy.utils.register_class(R.CURIOMESH_PT_game_reduce)  # drawn open
    win.cursor_warp(300, 300)
    win.cursor_warp(320, 340)
    do(bpy.ops.view3d.view_selected)
    ts().first.triangles = 4000
    do(bpy.ops.ed.undo_push, message="start")

    beat.update(last=time.perf_counter(), longest=0.0, on=True)
    do(bpy.ops.curiomesh.game_reduce, "INVOKE_DEFAULT", True)  # True: with its undo step, as a click has
    yield settled
    beat["on"] = False
    print("LONGEST PAUSE", round(beat["longest"], 2), "s", flush=True)
    ok(beat["longest"] < 1.0, "Blender kept going while the first run worked")
    matches("Preview")
    shot("preview.png")

    ts().first.triangles = 1000
    do(bpy.ops.ed.undo_push, message="Triangles")
    yield settled
    matches("a new size")
    do(bpy.ops.ed.undo)
    ok(ts().first.triangles == 4000, "Ctrl+Z puts the size back")
    yield settled
    matches("after Ctrl+Z")
    do(bpy.ops.ed.redo)
    ok(ts().first.triangles == 1000, "Ctrl+Shift+Z brings the new size")
    yield settled
    matches("after Ctrl+Shift+Z")

    do(bpy.ops.ed.undo)
    do(bpy.ops.ed.undo)
    ok(R.live["session"] is None and not previews() and not bpy.data.objects["Sheet"].hide_get(), "Ctrl+Z past Preview closes it and shows the source")
    do(bpy.ops.ed.redo)
    yield settled
    matches("Ctrl+Shift+Z opens it again")

    do(bpy.ops.curiomesh.game_apply, "INVOKE_DEFAULT", True)  # True: with its undo step, as a click has
    yield lambda: R.live["session"] is None
    ok("Sheet_Light" in bpy.data.objects and not previews() and bpy.data.objects["Sheet"].hide_get(), "Apply keeps the lighter mesh")
    yield lambda: True
    shot("applied.png")
    do(bpy.ops.ed.undo)
    ok("Sheet_Light" not in bpy.data.objects, "one Ctrl+Z takes Apply back")
    yield settled
    matches("and the preview is open again")
    do(bpy.ops.ed.redo)
    yield lambda: True
    ok("Sheet_Light" in bpy.data.objects and not previews() and R.live["session"] is None and bpy.data.objects["Sheet"].hide_get(), "Ctrl+Shift+Z applies it again")
    ok(not overlay.LAST_DRAW_ERROR, f"nothing failed while drawing {overlay.LAST_DRAW_ERROR}")


def heartbeat():
    now = time.perf_counter()
    if beat["on"]:
        beat["longest"] = max(beat["longest"], now - beat["last"])
    beat["last"] = now
    return 0.02


steps = story()
waiting = {"for": lambda: True, "until": 0.0}


def drive():
    try:
        if not waiting["for"]():
            if time.time() > waiting["until"]:
                raise TimeoutError("waited 120 s")
            return 0.2
        waiting.update({"for": next(steps), "until": time.time() + 120})
        return 0.3
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        FAILS.append("exception")
    print("FAILS:", FAILS, flush=True)
    sys.stdout.flush()
    os._exit(1 if FAILS else 0)


bpy.app.timers.register(heartbeat)
bpy.app.timers.register(drive, first_interval=3.0)
