# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The guided path in a real Blender window: every step, Ctrl+Z on each kind of change, and a screenshot of each step in
the dark and the light theme. Run with bench/rough/lowblender_window.sh <log> tests/blender_guided_path_window.py <shot folder>
Quits itself."""

import importlib
import sys
import time
import traceback
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
bpy.context.preferences.view.show_splash = False  # it covers the view and takes the mouse
addon.register()
G, flow, segments, ui = (importlib.import_module(f"{REPO.name}.{n}") for n in ("guided", "flow", "segments", "ui"))
SHOTS = Path(sys.argv[sys.argv.index("--") + 1])
SHOTS.mkdir(parents=True, exist_ok=True)
FAILS = []
OPS = bpy.ops.curiomesh


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def view(region="WINDOW"):
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return bpy.context.temp_override(window=win, area=area, region=next(r for r in area.regions if r.type == region))


def step():
    return flow.step(bpy.context)


def go(to):
    with view():
        OPS.flow_go("EXEC_DEFAULT", True, to=to)


def undo():
    with view():
        bpy.ops.ed.undo()


def shot(name):
    with view("UI"):
        bpy.context.region.active_panel_category = "CurioMesh"
        ok(bpy.context.region.active_panel_category == "CurioMesh", f"{name}: the CurioMesh tab is the one in the picture")
    for _ in range(12):  # panels slide to their place only while drawing
        with view("UI"):
            try:
                bpy.ops.view2d.scroll_up(deltay=4000)
            except RuntimeError:
                pass
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)
    with view("UI"):
        region = bpy.context.region
        print(f"SHOT {name} sidebar {region.width} px, scale {bpy.context.preferences.system.ui_scale:.2f}, at {region.x - bpy.context.area.x},{region.y - bpy.context.area.y}", flush=True)
        bpy.ops.screen.screenshot_area(filepath=str(SHOTS / f"{name}.png"))
    error = getattr(importlib.import_module(REPO.name + ".overlay"), "LAST_DRAW_ERROR", "")  # the Blender-site build keeps none
    ok(not error, f"{name}: no draw error {error}")


def light():
    path = next(p for folder in bpy.utils.preset_paths("interface_theme") for p in Path(folder).glob("*ight.xml"))
    bpy.ops.script.execute_preset(filepath=str(path), menu_idname="USERPREF_MT_interface_theme_presets")


def wait(until, seconds=240):
    end = time.time() + seconds
    while not until() and time.time() < end:
        yield
    ok(until(), "finished in time")


def shots(theme):
    """Every step before a search."""
    for at, name in ((1, "1_what"), (3, "3_methods"), (4, "4_make")):
        go(at)
        yield
        shot(f"{theme}_{name}")
    go(2)
    yield
    shot(f"{theme}_2_parts")


def run():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    with view():
        bpy.context.area.spaces.active.show_region_ui = True
        ui.apply_category("CurioMesh")
    yield
    shot("dark_0_none")
    bpy.ops.mesh.primitive_monkey_add()
    bpy.context.object.modifiers.new("s", "SUBSURF").levels = 2
    bpy.ops.object.modifier_apply(modifier="s")
    bpy.context.object.name = "Monkey"
    with view():
        bpy.ops.view3d.view_selected()
        bpy.ops.ed.undo_push(message="start")
    yield
    ok(step() == 1, "a mesh picked: step 1")
    yield from shots("dark")
    # Find Parts: one Ctrl+Z
    with view():
        OPS.flow_find_parts("INVOKE_DEFAULT", True)
    yield from wait(lambda: flow.sliced.JOB is None and flow.parts_of(bpy.context.object) > 0, 60)
    found = flow.parts_of(bpy.context.object)
    print("PARTS", found, flush=True)
    yield
    shot("dark_2_parts_found")
    undo()
    yield
    ok(flow.parts_of(bpy.context.object) == 0 and step() == 2, "one Ctrl+Z takes Find Parts back and stays on step 2")
    with view():
        OPS.flow_find_parts("EXEC_DEFAULT", True)
    # a step change and a method: one Ctrl+Z each
    go(3)
    with view():
        OPS.flow_method("EXEC_DEFAULT", True, key="ROWS")
    ok(bpy.context.scene.curiomesh_guided.auto_style == "ROWS", "a method button picks it")
    undo()
    ok(bpy.context.scene.curiomesh_guided.auto_style == "DETAIL" and step() == 3, "one Ctrl+Z puts the method back")
    undo()
    ok(step() == 2, f"one Ctrl+Z goes back a step: {step()}")
    # make it
    with view():
        OPS.guided_auto_start("EXEC_DEFAULT")
    yield
    ok(step() == 4, "a search shows step 4")
    shot("dark_4_working")
    yield from wait(lambda: flow.phase(bpy.context) == "result" and segments.ready() and not importlib.import_module(REPO.name + ".autofix_live").busy())
    ok(step() == 5, "a result shows step 5")
    print("PARTS on the result", len(segments.seg["parts"]), "found before", found, flush=True)
    yield
    shot("dark_5_check")
    go(2)
    yield
    shot("dark_2_parts_result")
    # Smallest Part: one Ctrl+Z puts the number and the parts back
    seg, kept = bpy.data.objects["Monkey"].curiomesh_seg, len(segments.seg["parts"])
    seg.least = 0
    with view():
        bpy.ops.ed.undo_push(message="Smallest Part")  # what a drag in the panel does by itself
    yield from wait(lambda: segments.ready() and segments.seg.get("live") is None and len(segments.seg["parts"]) > kept, 60)
    undo()
    yield from wait(lambda: segments.ready() and segments.seg.get("live") is None and len(segments.seg["parts"]) == kept, 60)
    ok(bpy.data.objects["Monkey"].curiomesh_seg.least == 60 and step() == 2, "one Ctrl+Z puts Smallest Part back, and its parts")
    yield from wait(lambda: G.state["work"] is None, 60)
    ok(segments.seglive.live["keep"].asked is None, "the parts that came back are not searched for again")
    ok("failed" not in G.state["message"], f"nothing failed after that Ctrl+Z: {G.state['message']!r}")
    go(4)
    yield
    shot("dark_4_again")
    go(6)
    yield
    shot("dark_6_finish")
    light()
    yield
    shot("light_6_finish")
    go(5)
    yield
    shot("light_5_check")
    go(6)
    with view():
        OPS.guided_apply("EXEC_DEFAULT", True)
    yield
    ok(step() == 6 and flow.applied(bpy.context), f"after Apply: step 6, {G.state['applied']}")
    shot("light_6_applied")
    kept = G.state["applied"]
    G.state["applied"] = kept + ". Bake failed: no room left on the graphics card | Stopped: the UVs are a plain copy from your mesh"
    yield
    shot("light_6_bake_failed")
    G.state["applied"] = kept
    undo()
    yield
    ok(not flow.applied(bpy.context), "Ctrl+Z after Apply: no longer called applied")
    print(f"INFO after undoing Apply: step {step()}, phase {flow.phase(bpy.context)}, objects {[o.name for o in bpy.data.objects]}", flush=True)
    shot("light_after_undo")
    with view():
        OPS.guided_stop()
    monkey = bpy.data.objects["Monkey"]
    bpy.context.view_layer.objects.active = monkey
    monkey.select_set(True)
    yield
    yield from shots("light")
    shot("light_2_parts_found" if flow.parts_of(monkey) else "light_2_parts_again")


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
