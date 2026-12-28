# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Review Parts in a real Blender window: the split preview under the mouse, K and J, dragging one part onto another, Esc in a drag,
Blender's own Ctrl+Z and Ctrl+Shift+Z, and a picture of each. The mouse and keys are handed to the mode's own code (Blender takes
made-up events only when started for it), so the feel of a real drag still needs a hand.
Run with bench/rough/lowblender_window.sh <log> tests/blender_part_tools_window.py <shot folder>. Quits itself."""

import importlib
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
bpy.context.preferences.view.show_splash = False
addon.register()
G, segments, goals, seglive, history, overlay, ui = (importlib.import_module(f"{REPO.name}.{n}") for n in ("guided", "segments", "segment_goals", "seglive", "history", "overlay", "ui"))
SHOTS = Path(sys.argv[sys.argv.index("--") + 1])
SHOTS.mkdir(parents=True, exist_ok=True)
seg, OPS, FAILS = segments.seg, bpy.ops.curiomesh, []
Review = type("Review", (), {k: v for k, v in goals.CURIOMESH_OT_seg_review.__dict__.items() if k in {"modal", "_look", "_end", "_spots_key"}})
mode = Review()
mode.next_look, mode.gap, mode.press = 0.0, 0.0, None


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def view(region="WINDOW"):
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return bpy.context.temp_override(window=win, area=area, region=next(r for r in area.regions if r.type == region))


def send(kind, at=None, value="PRESS", **keys):
    """One event for the review mode. `at`: a pixel in the 3D view."""
    with view():
        region = bpy.context.region
        send.at = at or send.at
        mode.next_look = 0.0
        event = SimpleNamespace(type=kind, value=value, mouse_x=region.x + send.at[0], mouse_y=region.y + send.at[1], **{k: keys.get(k, False) for k in ("shift", "ctrl", "alt", "oskey")})
        return mode.modal(bpy.context, event)


send.at = (10, 10)


def pixel(part):
    """A pixel where this part is what you see, or None."""
    res, preview = G.state["res"], G.preview_object()
    with view():
        region, rv3d = bpy.context.region, bpy.context.region_data
        for face in np.flatnonzero(seg["piece"] == part).tolist():
            at = view3d_utils.location_3d_to_region_2d(region, rv3d, preview.matrix_world @ Vector(np.asarray(res["co"])[list(res["faces"][face])].mean(axis=0).tolist()))
            if at is None or not (5 < at.x < region.width - 350 and 5 < at.y < region.height - 5):
                continue
            if segments._part_at(bpy.context, region, SimpleNamespace(mouse_x=region.x + at.x, mouse_y=region.y + at.y)) == part:
                return int(at.x), int(at.y)
    return None


def shot(name):
    for _ in range(3):
        with view():
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
    with view():
        bpy.ops.screen.screenshot_area(filepath=str(SHOTS / f"{name}.png"))
    error = getattr(overlay, "LAST_DRAW_ERROR", "")  # the Blender-site build keeps none
    ok(not error, f"{name}: no draw error {error}")


def look():
    return seg["src"].copy(), seg["piece"].copy(), [r["name"] for r in seg["parts"]]


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def run():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_monkey_add()
    bpy.context.object.modifiers.new("s", "SUBSURF").levels = 2
    bpy.ops.object.modifier_apply(modifier="s")
    with view():
        bpy.context.area.spaces.active.show_region_ui = True
        ui.apply_category("CurioMesh")
        bpy.ops.view3d.view_axis(type="FRONT")
        bpy.ops.view3d.view_selected()
        bpy.ops.ed.undo_push(message="start")
        OPS.guided_auto_start("EXEC_DEFAULT")
    yield
    end = time.time() + 240
    while time.time() < end and not (G.state["work"] is None and segments.ready() and seg["src"] is not None):
        yield
    with view():
        G.preview_object().select_set(True)
        bpy.ops.view3d.view_selected()
        seg["reviewing"] = True
        goals._set_mode(bpy.context, "PARTS")
    yield
    part = next(p for p in np.argsort([-r["after"] for r in seg["parts"]]).tolist() if not goals.cut_here(p)["why"] and pixel(p))
    start = look()
    send("MOUSEMOVE", pixel(part))
    ok(seg["hover"] == part, "hover: the part under the mouse")
    yield
    shot("1_hover_two_tints")
    print("CARD", segments.info_lines(part) + goals.card_lines(part), flush=True)
    counts = goals.cut_here(part)["counts"]
    send("K")
    ok(len(seg["parts"]) == len(start[2]) + 1 and int((seg["piece"] == len(start[2])).sum()) == counts[1], "K splits where the tints were")
    split = look()
    yield
    shot("2_after_K_next_cut")
    send("J", pixel(len(start[2])) or send.at)
    ok(np.array_equal(seg["src"], start[0]), "J goes back up")
    yield
    shot("3_after_J")
    for name, want in (("Ctrl+Z", split), ("Ctrl+Z", start), ("Ctrl+Shift+Z", split)):
        ok(send("Z", ctrl=True, shift="Shift" in name) == {"PASS_THROUGH"}, f"{name} is left to Blender")
        with view():
            (bpy.ops.ed.redo if "Shift" in name else bpy.ops.ed.undo)()
        yield
        ok(same(look(), want), f"{name}: exactly the parts of that step")
    a, b = next((p, q) for p, q in sorted(goals._near()) if pixel(p) and pixel(q))
    before = look()
    for cancel in (True, False):
        send("LEFTMOUSE", pixel(a))
        ok(seg["sel"] == {a} and seg["drag"] is None, "pressing still picks the part")
        send("MOUSEMOVE", pixel(b))
        ok(seg["drag"] == a and seg["hover"] == b, "moving with the button down drags it")
        print("CARD", goals.card_lines(b), flush=True)
        yield
        shot("4_drag")
        if cancel:
            send("ESC")
            send("LEFTMOUSE", value="RELEASE")
            ok(seg["reviewing"] and seg["drag"] is None and same(look(), before), "Esc ends the drag only, nothing merged")
        else:
            send("LEFTMOUSE", value="RELEASE")
            ok(len(seg["parts"]) == len(before[2]) - 1, "letting go merges them")
    yield
    shot("5_merged")
    with view():
        bpy.ops.ed.undo()
    yield
    ok(same(look(), before), "one Ctrl+Z takes the drag back")
    print("HISTORY", [r.name for r in history.steps.entries], flush=True)
    send("ESC")
    ok(not seg["reviewing"], "Esc leaves the mode")
    shot("6_left")


STEPS = run()


def tick():
    try:
        next(STEPS)
        return 0.4
    except StopIteration:
        pass
    except Exception:
        traceback.print_exc()
        FAILS.append("exception")
    print("FAILS:", FAILS, flush=True)
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=3.0)
