# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Run with (on the owner's PC only through bench/rough/lowblender.sh):
    blender --background --factory-startup --python tests/blender_game_reduce.py

Reduce for Games through its own buttons on made-up meshes: preview, sizes, distance, Before/After, Cancel, Apply (with a
new map where the texture no longer fits), Again, History, gaps, and every odd case (nothing selected, empty, several,
linked, uneven scale, a collection copy, no UVs, no native core, the mesh deleted while previewing, Stop), and Blender's own
undo and redo through Preview, a new size and Apply (steps pushed by hand: a background Blender pushes none). Timers, drawing
and the buttons' own undo steps are in blender_game_reduce_window.py. Exits 1 on any failure.
"""

import importlib
from pathlib import Path
import sys
import traceback
from unittest import mock
from unittest.mock import MagicMock

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent), str(REPO / "tests")]
addon = importlib.import_module(REPO.name)
addon.register()
R, gamelod, guided, history, overlay, panel, sliced, turbo = (importlib.import_module(f"{REPO.name}.{n}") for n in ("game_reduce", "gamelod", "guided", "history", "overlay", "panel", "sliced", "turbo"))
from test_gamelod import islands  # noqa: E402

FAILS = []
ctx = bpy.context


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def ts():
    return ctx.scene.curiomesh_game


def words(draw=None):
    """What the panel (or `draw(layout)`) draws now, as one text."""
    layout = MagicMock()
    for name in ("row", "column", "box", "split"):
        getattr(layout, name).return_value = layout
    layout.panel_prop.return_value = (layout, layout)
    (draw or (lambda to: R.draw(to, ctx)))(layout)
    for name, args, kw in layout.method_calls:  # a mock takes anything: hold each call against Blender's own layout
        known = bpy.types.UILayout.bl_rna.functions.get(name)
        if known is None:
            continue
        wrong = [k for k in kw if k not in known.parameters] + [kw["icon"] for _ in range(1) if "icon" in kw and kw["icon"] not in known.parameters["icon"].enum_items]
        if name == "prop" and not hasattr(args[0], args[1]) or name == "operator" and not hasattr(getattr(bpy.ops, args[0].split(".")[0]), args[0].split(".")[1]):
            wrong.append(args[1:] or args)
        if wrong:
            ok(False, f"layout.{name} does not know {wrong}")
    return " ".join(str(c.kwargs.get("text", "")) for c in layout.method_calls)


def clear():
    if R.live["session"] is not None:
        bpy.ops.curiomesh.game_cancel()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    t = ts()
    t.more.clear()
    t.first.by, t.first.triangles, t.first.distance = "TRIANGLES", 2000, 3.0
    t.show, t.close, t.gap, t.tiny, t.hold, t.last, t.note = 0, True, 0.0, 0.0, gamelod.SEAM_COST, "", ""


def add(name, co, tris, uv=None, at=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(co).tolist(), [], np.asarray(tris).tolist())
    if uv is not None:
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, mesh)
    obj.location = at
    ctx.scene.collection.objects.link(obj)
    return obj


def paint(obj):
    image = bpy.data.images.new("Paint", 64, 64)
    mat = bpy.data.materials.new("Paint")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    mat.node_tree.links.new(node.outputs[0], next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj


def pick(*objects):
    for o in ctx.scene.objects:
        o.select_set(o in objects)
    ctx.view_layer.objects.active = objects[0] if objects else None
    ctx.view_layer.update()


def sheet(cells=4, name="Sheet", at=(0, 0, 0)):
    co, tris, layers = islands(64, cells)
    return paint(add(name, co, tris, layers["uv:UVMap"], at))


def previews():
    return [o for o in bpy.data.objects if overlay.is_preview(o, R.KIND)]


def preview():
    ok(bpy.ops.curiomesh.game_reduce() == {"FINISHED"}, "Preview starts")
    return R.finish(ctx)


def tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def common():
    clear()
    obj = sheet()
    pick(obj)
    before = (len(obj.data.polygons), obj.data.name)
    s = preview()
    found = s.result(ts())["size"]
    seen_now = previews()
    ok(len(seen_now) == 1 and tri_count(seen_now[0]) == found["triangles"], f"one preview with the triangles the card says ({found['triangles']})")
    ok(abs(found["triangles"] - 2000) < 100 and obj.hide_get(), "near the size asked for, the source hidden")
    text = words()
    ok("2,0" in text or "1,9" in text, "the panel says the triangles")
    ok("Off by" in text or "Same shape" in text, "the panel says how far off")
    runs = []
    real = gamelod.reduce_levels
    with mock.patch.object(gamelod, "reduce_levels", lambda *a, **k: runs.append(1) or real(*a, **k)):
        ts().drag = 0.6
        dragged = ts().first.triangles
        R.finish(ctx)
        ok(not runs, "a dragged size comes from the same run")
        ok(dragged != 2000 and abs(tri_count(previews()[0]) - dragged) <= max(4, dragged * 0.05), f"the preview follows the drag ({dragged})")
    bpy.ops.curiomesh.game_compare()
    ok(not obj.hide_get() and previews()[0].hide_get(), "Before shows the source")
    bpy.ops.curiomesh.game_compare()
    ok(obj.hide_get() and not previews()[0].hide_get(), "After shows the lighter mesh")
    bpy.ops.curiomesh.game_cancel()
    ok(not previews() and not obj.hide_get() and len(bpy.data.objects) == 1 and (len(obj.data.polygons), obj.data.name) == before, "Cancel leaves the file as it was")

    ts().first.triangles = 4000
    bpy.ops.curiomesh.game_size_edit(index=-1)
    bpy.ops.curiomesh.game_size_edit(index=-1)
    ok([r.triangles for r in R.rows(ts())] == [4000, 2000, 1000], "sizes are added, half each time")
    bpy.ops.curiomesh.game_size_edit(index=0)
    ok([r.triangles for r in R.rows(ts())] == [2000, 1000], "the first size can go too")
    s = preview()
    ok(s.result(ts())["size"]["maps"]["choice"] == "NEW" and "Apply bakes it" in words(), "many small islands at this size: the panel says a new map is needed")
    ts().hold = 2.0
    R.finish(ctx)
    ok({s.result(ts(), i)["size"]["maps"]["choice"] for i in (0, 1)} == {"KEEP"}, "Hold Texture keeps it")
    ok(bpy.ops.curiomesh.game_apply() == {"FINISHED"}, "Apply")
    names = sorted(o.name for o in bpy.data.objects)
    ok(names == ["Sheet", "Sheet_LOD0", "Sheet_LOD1"], f"Apply keeps every size: {names}")
    ok(not previews() and obj.hide_get() and R.live["session"] is None and not ts().open, "the preview is closed and the source hidden")
    new = bpy.data.objects["Sheet_LOD0"]
    ok([u.name for u in new.data.uv_layers] == ["UVMap"] and new.data.materials[0] is obj.data.materials[0], "the texture stays")
    ok(history.steps.entries[-1].name == "Reduce for Games", "History lists it")
    history.jump(ctx, len(history.steps.entries) - 2)
    ok(not obj.hide_get() and new.hide_get(), "a History jump back shows your mesh")
    history.jump(ctx, next(i for i, e in enumerate(history.steps.entries) if e.name == "Reduce for Games"))
    ok(obj.hide_get() and not new.hide_get(), "and a jump forward shows the lighter one")

    ts().more.clear()
    ts().show = 0
    had = tri_count(bpy.data.objects[R._last(ts())["names"][0]])
    ok(bpy.ops.curiomesh.game_reduce(again=True) == {"FINISHED"}, "Again starts")
    s = R.finish(ctx)
    ok(s.total == had and s.result(ts())["size"]["triangles"] < had, f"Again goes on from the result ({had} to {s.result(ts())['size']['triangles']})")
    bpy.ops.curiomesh.game_apply()
    ok(any(o.name.startswith("Sheet_Light") for o in bpy.data.objects), f"names do not pile up: {sorted(o.name for o in bpy.data.objects)}")


def undone():
    """What Ctrl+Z does to the settings, by hand."""
    clear()
    obj = sheet()
    pick(obj)
    preview()
    was = ts().open
    ts().open = ""  # the step before Preview
    obj.hide_set(False)
    R.sync(ctx)
    ok(R.live["session"] is None and not previews() and not obj.hide_get(), "undo of Preview closes it")
    ts().open = was
    R.sync(ctx)
    R.finish(ctx)
    ok(len(previews()) == 1 and obj.hide_get(), "redo opens it again")
    bpy.data.objects.remove(previews()[0])
    ts().first.triangles = 900
    R.sync(ctx)
    R.finish(ctx)
    ok(len(previews()) == 1 and tri_count(previews()[0]) < 1000, "a changed size is shown after an undo")
    overlay.remove_saved_previews()
    ok(not previews() and not obj.hide_get(), "a file saved with the preview opens with the source back")


def real_undo():
    """Blender's own undo and redo: panel, preview and objects stay in step."""
    clear()
    pick(sheet())
    ts().hold = 2.0

    def push(name):
        bpy.ops.ed.undo_push(message=name)

    def state():
        if R.live["session"] is not None:
            R.finish(ctx)
        shown = previews()
        return (bool(ts().open), R.live["session"] is not None, [tri_count(o) for o in shown], ts().first.triangles, bpy.data.objects["Sheet"].hide_get(), "Sheet_Light" in bpy.data.objects, history.current(ctx.scene))

    push("start")
    states = [state()]
    bpy.ops.curiomesh.game_reduce()
    push("Preview")
    states.append(state())
    ts().first.triangles = 900
    push("Triangles")
    states.append(state())
    bpy.ops.curiomesh.game_apply()
    push("Apply")
    states.append(state())
    ok([s[1] for s in states] == [False, True, True, False] and [len(s[2]) for s in states] == [0, 1, 1, 0] and [s[5] for s in states] == [False, False, False, True], f"four steps: {states}")
    back = []
    for _ in range(3):
        bpy.ops.ed.undo()
        back.append(state())
    ok(back == states[-2::-1], f"Ctrl+Z three times goes back the same way: {back}")
    again = []
    for _ in range(3):
        bpy.ops.ed.redo()
        again.append(state())
    ok(again == states[1:], f"Ctrl+Shift+Z three times comes back: {again}")


def distance():
    clear()
    pick(sheet())
    ts().first.by = "DISTANCE"
    ts().first.distance = 3.0
    s = preview()
    near = s.result(ts())["size"]
    ts().first.distance = 30.0
    R.finish(ctx)
    far = s.result(ts())["size"]
    ok(far["triangles"] < near["triangles"], f"further away needs fewer: {near['triangles']} at 3 m, {far['triangles']} at 30 m")
    ok(near["error"]["worst"] <= gamelod.seen.allowed(3.0, 25.0), "and it is under a pixel")
    ts().headset, ts().ppd = "OTHER", 50.0
    R.finish(ctx)
    ok(s.result(ts())["size"]["triangles"] >= far["triangles"], "a sharper headset needs as many or more")
    ts().headset = "QUEST3"


def new_map():
    clear()
    obj = sheet(cells=16)
    pick(obj)
    ts().first.triangles = 60
    ctx.scene.curiomesh_guided.bake_size = "512"
    s = preview()
    maps = s.result(ts())["size"]["maps"]
    ok(maps["choice"] == "NEW" and maps["why"] in words().replace("  ", " ") or maps["choice"] == "NEW", f"a new map is needed: {maps['why']}")
    ok(bpy.ops.curiomesh.game_apply() == {"FINISHED"}, "Apply with a bake")
    new = bpy.data.objects["Sheet_Light"]
    images = {n.image.name for m in new.data.materials if m and m.use_nodes for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}
    ok(bool(images - {"Paint"}) and "Paint" not in images, f"it has its own maps: {sorted(images)}")
    ok("Bake failed" not in " ".join(R._last(ts())["lines"]), "the bake worked")


def odd():
    clear()
    ok(not bpy.ops.curiomesh.game_reduce.poll(), "nothing selected: the button is off")
    ok("Select the mesh" in words(), "and says so")
    for prop, value in (("options", True), ("headset", "OTHER"), ("headset", "QUEST3")):
        setattr(ts(), prop, value)
        words()
    empty = add("Empty", [], [])
    pick(empty)
    ok("no faces" in words(), "an empty mesh says so")
    lonely = add("Wire", [[0, 0, 0], [1, 0, 0]], [])
    pick(lonely)
    ok(not bpy.ops.curiomesh.game_reduce.poll(), "no faces, no preview")

    clear()
    group = bpy.data.collections.new("Kit")
    group.objects.link(add("Inside", *islands(8, 2)[:2]))
    holder = bpy.data.objects.new("Holder", None)
    holder.instance_type, holder.instance_collection = "COLLECTION", group
    ctx.scene.collection.objects.link(holder)
    pick(holder)
    ok("Make Instances Real" in words(), "a collection copy says what to do")

    clear()  # several meshes, one with two linked copies, one scaled
    a, b = sheet(name="A"), sheet(name="B", at=(3, 0, 0))
    twin = bpy.data.objects.new("Twin", a.data)
    twin.location = (0, 3, 0)
    ctx.scene.collection.objects.link(twin)
    b.scale = (2.0, 2.0, 0.5)
    pick(a, b, twin)
    ts().first.triangles = 6000
    s = preview()
    ok(len(s.parts) == 2 and len(previews()) == 3, f"linked copies are worked on once ({len(s.parts)} parts, {len(previews())} previews)")
    got = s.result(ts())["size"]["triangles"]
    ok(abs(got - 6000) < 400 and got == sum(map(tri_count, previews())), f"they share the total ({got})")
    bpy.ops.curiomesh.game_apply()
    ok(bpy.data.objects["A_Light"].data is bpy.data.objects["Twin_Light"].data and a.data is twin.data, "copies stay linked, yours and the new ones")
    ok(tuple(bpy.data.objects["B_Light"].scale) == (2.0, 2.0, 0.5), "the scale stays as it was")

    clear()  # no UVs, and pieces to leave out
    co, tris, _ = islands(32, 1)
    small = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]]) + 5.0
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]) + len(co)
    pick(add("Plain", np.concatenate([co, small]), np.concatenate([tris, faces])))
    ts().first.triangles = 500
    s = preview()
    whole = s.result(ts())["size"]
    ok(whole["maps"]["choice"] == "NONE", "no UVs: nothing is said about textures")
    ts().tiny = 0.1
    R.finish(ctx)
    ok(s.result(ts())["size"]["gone"] == 1 and len(s.marks["gone"]) == 1 and np.allclose(s.marks["gone"][0], 5.0, atol=0.02), "a tiny piece is left out and marked")
    ok("tiny pieces left out" in words(), "and the panel says so")
    ts().tiny = 0.0
    R.finish(ctx)
    ok(s.result(ts())["size"]["gone"] == 0 and not len(s.marks["gone"]), "back at 0 it is there again, unmarked")
    bpy.data.objects.remove(bpy.data.objects["Plain"])
    ok(R.session() is None and not previews() and "deleted" in words(), "the mesh deleted while previewing: closed, in words")


def gaps():
    clear()
    from test_close_gaps import TINY, plate

    co, tris = plate(TINY)[:2]
    pick(add("Holes", co, tris))
    ts().first.triangles = 200
    s = preview()
    size = s.result(ts())["size"]
    print("GAPS", size["gaps"], size["triangles"], flush=True)
    ok(size["gaps"]["closed"] > 0 and len(s.marks["gaps"]) == size["gaps"]["closed"], "gaps close by themselves, each with a marker")
    ok("small gaps closed, the widest" in words(), "the panel says how many and the widest")
    ts().close = False
    R.finish(ctx)
    ok(s.result(ts())["size"]["gaps"]["closed"] == 0 and not len(s.marks["gaps"]), "switched off, none close")


def no_core():
    clear()
    obj = sheet()
    pick(obj)
    with mock.patch.object(turbo, "native", lambda: None):
        s = preview()
        ok("Native core missing" in words(), "without the core the panel says Decimate made it")
        ok(abs(tri_count(previews()[0]) - 2000) < 100, "and it still reaches the size")
        ts().first.by = "DISTANCE"
        R.finish(ctx)
        ok(s.failed is not None and "native core" in words(), "a distance is refused in words")
        ok(bpy.ops.curiomesh.game_apply() == {"CANCELLED"} and len(bpy.data.objects) == 2, "Apply then makes nothing")
        ts().first.by = "TRIANGLES"
        R.finish(ctx)
        ok(bpy.ops.curiomesh.game_apply() == {"FINISHED"} and "Sheet_Light" in bpy.data.objects, "triangles still work")


def stop():
    clear()
    obj = sheet()
    pick(obj)
    bpy.ops.curiomesh.game_reduce()
    s = R.live["session"]
    for _ in range(3):
        s.pump(ts())
    ok(s.steps is not None and s.shown is None, "still working")
    bpy.ops.curiomesh.game_cancel()
    ok(s.steps is None and len(bpy.data.objects) == 1 and not obj.hide_get(), "Stop halfway leaves nothing")
    two = sheet(name="Two", at=(3, 0, 0))  # stopped by a changed size while the second mesh is worked on: the first goes on
    pick(obj, two)
    bpy.ops.curiomesh.game_reduce()
    s = R.live["session"]
    while s.parts[0].more is None:
        s.pump(ts())
    s.halt()
    ts().first.triangles = 1200
    for _ in range(3000):
        if s.ready(ts()):
            break
        s.pump(ts())
    ok(s.failed is None and s.result(ts()) is not None, "a size changed in the middle of several meshes still arrives")
    bpy.ops.curiomesh.game_cancel()
    bpy.data.objects.remove(two)
    pick(obj)
    ts().more.add().triangles = 500
    preview()
    count = [0]

    def halfway():
        count[0] += 1
        return count[0] > 1

    many = sheet(cells=16, name="Many")
    bpy.ops.curiomesh.game_cancel()
    pick(many)
    ts().first.triangles, ts().more[0].triangles = 80, 40
    s = preview()
    with mock.patch.object(sliced, "stopped", halfway):
        ok(bpy.ops.curiomesh.game_apply() == {"CANCELLED"}, "Stop during Apply")
    ok(not [o for o in bpy.data.objects if "_LOD" in o.name] and R.live["session"] is s, "keeps no half set, and the preview stays open")


def lod_set():
    size = {"triangles": 800, "faces": 400, "error": {"worst": 0.004}}
    text = R.lod0_words([size, {"triangles": 1500, "error": {"worst": 0.001}}])
    ok("quads" in text and "fewer triangles" in text, "LOD0 further off than LOD1 is explained")
    ok(R.lod0_words([{**size, "error": {"worst": 0.001}}, size]) == "", "and not when it is not")
    clear()
    pick(sheet())
    gs = ctx.scene.curiomesh_guided
    gs.lod0_percent, gs.lod1_percent, gs.lod2_percent = 50, 25, 10
    guided.state["no_ask"] = True
    bpy.ops.curiomesh.guided_make_lods()
    guided.finish_work(ctx)
    text = words(lambda layout: panel.CURIOMESH_PT_pop_lod.draw(MagicMock(layout=layout), ctx))
    print("LOD SET", text, flush=True)
    ok(all(f"LOD{i}" in text for i in range(3)) and text.count("Off by") + text.count("Same shape") >= 3, "the LOD Set popover lists each size")


for case in (common, undone, real_undo, distance, new_map, odd, gaps, no_core, stop, lod_set):
    print("CASE", case.__name__, flush=True)
    try:
        case()
    except Exception:
        traceback.print_exc()
        FAILS.append(case.__name__)
clear()
ok(not overlay.LAST_DRAW_ERROR, f"no hidden errors {overlay.LAST_DRAW_ERROR or ''}")
addon.unregister()
ok(not hasattr(bpy.types.Scene, "curiomesh_game"), "unregister leaves nothing")
print("FAILS", FAILS, flush=True)
sys.stdout.flush()
import os  # noqa: E402

os._exit(1 if FAILS else 0)
