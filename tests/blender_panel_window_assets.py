# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The "What is it?" row and the Ready card in a real Blender window. Run with
bench/rough/lowblender_window.sh <log> tests/blender_panel_window_assets.py <shot folder> [<report.json row file> <picture png>]

Picks a tile (settings change), Ctrl+Z puts them back (checked; redo is only reported), then two large screenshots of the sidebar: the row,
and the card with a picture (a real card and picture from a batch report when given, a made-up card otherwise). Quits itself."""

import importlib
import json
from pathlib import Path
import sys
import traceback

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
bpy.context.preferences.view.show_splash = False  # it covers half the picture
addon.register()
guided = importlib.import_module(REPO.name + ".guided")
args = sys.argv[sys.argv.index("--") + 1:]
SHOTS = Path(args[0])
SHOTS.mkdir(parents=True, exist_ok=True)
FAILS = []
S = {"phase": 0, "n": 0}


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def area_and_regions():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return win, area, {r.type: r for r in area.regions}


def override(region="WINDOW"):
    win, area, regions = area_and_regions()
    return bpy.context.temp_override(window=win, area=area, region=regions[region])


def draw():
    with override():
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)


def scroll(pixels):
    with override("UI"):
        bpy.ops.view2d.scroll_down(deltay=pixels)


def shot(name):
    draw()
    with override("UI"):
        bpy.ops.screen.screenshot_area(filepath=str(SHOTS / name))
    print("SHOT", SHOTS / name, flush=True)


def settings(_old=None):
    gs = bpy.context.scene.curiomesh_guided  # fetched fresh: Undo replaces the scene data, an old reference crashes Blender
    return gs.auto_profile, gs.bake_detail, gs.asset_kind


def tick():
    try:
        gs = bpy.context.scene.curiomesh_guided
        if S["phase"] == 0:
            for o in list(bpy.data.objects):
                bpy.data.objects.remove(o)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
            bpy.context.active_object.name = "Rock"
            gs.auto_profile, gs.bake_detail = "GAME", "OFF"
            _win, area, _r = area_and_regions()
            area.spaces.active.show_region_ui = True
            importlib.import_module(REPO.name + ".ui").apply_category("Item")
            bpy.context.window_manager.windows[0].cursor_warp(300, 300)
            bpy.context.window_manager.windows[0].cursor_warp(320, 340)
            with override():
                bpy.ops.ed.undo_push(message="start")
            S["phase"] = 1
        elif S["phase"] == 1:
            before = settings()
            with override():
                bpy.ops.curiomesh.pick_asset(kind="PROP")
            ok(settings() == ("HARD", "NORMAL", "PROP"), f"Game prop sets the Use and the Bake: {settings()}")
            with override():
                bpy.ops.ed.undo()
            ok(settings() == before, f"one Ctrl+Z puts the old settings back: {settings()}")
            S["phase"] = 15
        elif S["phase"] == 15:  # redo: in this scripted window the existing Use tiles do not come back on redo either (checked 2026-12-07), so it is only reported
            with override():
                bpy.ops.ed.redo()
            print("INFO after redo:", settings(), flush=True)
            with override():
                bpy.ops.curiomesh.pick_asset(kind="PROP")  # pressed in, for the picture
            S["phase"] = 2
        elif S["phase"] == 2:
            scroll(-2000)
            shot("panel_tiles.png")
            if len(args) >= 3:
                card = json.loads(Path(args[1]).read_text())
                image = bpy.data.images.load(args[2])
                names, shown = [image.name], card
            else:
                names = []
                shown = {"level": "CHECK", "title": "Fit for a game prop: check 2 spots", "reasons": ["Check 2 spots"], "line": "Outline 98% the same · 2,140 faces"}
            guided.state["game_ready_done"] = {"lines": ["Game-ready: Rock_LOD0 written (rock.glb)", "Left: your original. Right: the game-ready result with its normal map."], "pictures": names, "folder": ".", "paths": [], "ready": dict(shown, asset="PROP", numbers={})}
            S["phase"] = 3
        elif S["phase"] == 3:
            S["n"] += 1
            draw()  # a real draw every half second: Blender slides panels to their new places over time, and only real draws move them
            if S["n"] >= 8:  # the picture preview is made in the background
                scroll(-2000)
                for _ in range(12):
                    scroll(700)
                    draw()
                shot("panel_ready_card.png")
                S["phase"] = 4
        if S["phase"] == 4:
            print("FAILS:", FAILS, flush=True)
            bpy.ops.wm.quit_blender()
            return None
    except Exception:
        traceback.print_exc()
        print("FAILS: exception", flush=True)
        bpy.ops.wm.quit_blender()
        return None
    return 0.5


bpy.app.timers.register(tick, first_interval=3.0)
