# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Smallest Part at 60 and at 0 on Blender's monkey: the parts kept, the live preview, going back, a clean result with no new
holes, and a redo of every tiny part. blender -b --factory-startup --python tests/blender_smallest_part.py"""

import importlib
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
addon = importlib.import_module(ROOT.name)
addon.register()
guided, segments, seglive, goals, S = (importlib.import_module(f"{ROOT.name}.{n}") for n in ("guided", "segments", "seglive", "segment_goals", "triadq.segment"))
FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def finish():
    """Drive the work queue by hand: a background Blender runs no timers."""
    for _ in range(80):
        work = guided.state["work"]
        if work is None:
            return
        while work["runner"].busy:
            work["runner"].step(0.04)
        guided._collect_work(bpy.context)
        if guided.state["work"] is work:
            return


def settle():
    """Tick the live preview until the parts are found for real. Returns the count the preview showed."""
    shown, end = None, time.time() + 60
    while time.time() < end:
        busy = seglive._tick()
        if segments.seg.get("live") is not None:
            shown = segments.seg["live_count"]
        if busy is None:
            break
        time.sleep(0.02)
    finish()
    return shown


def health(name):
    """Open edges, edges with 3+ faces, faces with no area, faces turned away from your mesh."""
    out = guided.state["auto_base"]["out"]
    co, faces = np.asarray(out["co"], dtype=float), out["faces"]
    normal, area, centre = S.face_frames(co, faces)
    src = guided._source_data(guided.state_source())
    bvh = guided._bvh(src)
    turned = sum(float(np.dot(n, bvh.find_nearest(c.tolist())[1])) < 0 for n, c in zip(normal, centre))
    edges = {}
    for f in faces:
        for a, b in zip(f, (*f[1:], f[0])):
            edges[(min(a, b), max(a, b))] = edges.get((min(a, b), max(a, b)), 0) + 1
    got = {"faces": len(faces), "open": sum(n == 1 for n in edges.values()), "shared3": sum(n > 2 for n in edges.values()), "no_area": int((area < 1e-9 * area.sum()).sum()), "turned": int(turned)}
    print("HEALTH", name, len(segments.seg["parts"]), "parts", got, flush=True)
    return got


def kept():
    """The parts saved on the mesh: (text, number per face), or None before the first hand edit, when nothing is written on it."""
    attribute = obj.data.attributes.get(goals.ATTRIBUTE)
    if attribute is None:
        return None
    values = np.zeros(len(obj.data.polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)
    return obj[goals.SAVED], values


def put(saved):
    attribute = obj.data.attributes.get(goals.ATTRIBUTE)
    if saved is None:
        if attribute is not None:
            obj.data.attributes.remove(attribute)
            del obj[goals.SAVED]
        return
    if attribute is None:
        attribute = obj.data.attributes.new(goals.ATTRIBUTE, "INT", "FACE")
    attribute.data.foreach_set("value", saved[1])
    obj[goals.SAVED] = saved[0]


def no_worse(new, old):
    return all(new[k] <= old[k] for k in ("open", "shared3", "no_area", "turned"))


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bpy.ops.mesh.primitive_monkey_add()
obj = bpy.context.object
obj.modifiers.new("s", "SUBSURF").levels = 2
bpy.ops.object.modifier_apply(modifier="s")
bpy.context.scene.curiomesh_guided.auto_update = False
st = obj.curiomesh_seg
ok(st.least == 60, "Smallest Part starts at 60")
bpy.ops.curiomesh.guided_auto_start()
finish()
segments.ensure()
at60, kept60 = health("60"), len(segments.seg["parts"])
ok(segments.seg["found"][0] > kept60 and "Lower Smallest Part" in seglive.joined_note(), f"60: the panel says so: {seglive.joined_note()}")
old_state = kept()

st.least = 0
shown = settle()
at0, kept0 = health("0"), len(segments.seg["parts"])
ok(shown == kept0, f"0: the live preview showed {shown}, {kept0} kept")
ok(kept0 == segments.seg["found"][0], f"0: every part found is kept: {segments.seg['found']}, note {seglive.joined_note()!r}")
ok(no_worse(at0, at60), "0: no new holes, doubled, empty or turned faces")
print("PARTS at 0", [(r["name"], r["after"]) for r in segments.seg["parts"]], flush=True)

# Ctrl+Z on the setting: the real one where this Blender keeps an undo stack, else the state Blender would bring back, put back by hand
real = bpy.ops.ed.undo.poll()
print("UNDO stack here:", real, flush=True)
st["least"] = 60
put(old_state)
seglive._on_undo()
settle()
ok(st.least == 60 and len(segments.seg["parts"]) == kept60, f"back at 60: {len(segments.seg['parts'])} parts")
st["least"] = 0  # redo: the setting comes back with the parts of 60 still saved beside it
seglive._on_undo()
settle()
ok(len(segments.seg["parts"]) == kept0, f"forward to 0 again: {len(segments.seg['parts'])} parts")

worse = {"tiny": [], "big": []}  # the big parts are the control: is it being tiny that breaks a redo, or the redo itself?
for p in [k for k, r in enumerate(segments.seg["parts"]) if not r["whole"]]:
    record = segments.seg["parts"][p]
    name, before = record["name"], record["after"]
    for goal in ("REDUCE", "ANIMATION"):
        goals.redo_parts(bpy.context, [p], goal, 0.7, "AUTO")
        runner = guided.state["work"] and guided.state["work"]["runner"]
        finish()
        got = health(f"redo {name} ({before} faces) {goal}, said {getattr(runner, 'warnings', None)}")
        ok(got["open"] <= at60["open"] and got["shared3"] <= at60["shared3"], f"redo {name} for {goal}: no hole")
        if not no_worse(got, at60):
            worse["tiny" if before < 60 else "big"].append((name, goal, before, segments.seg["parts"][p]["after"], got["turned"]))
        segments.use_try(bpy.context, p, 0)  # back, so each redo is looked at alone
    ok(no_worse(health(f"{name} put back"), at60), f"{name}: put back as it was")
print("TURNED after a redo:", worse, flush=True)
finish()  # the last whole-object check
done = bpy.ops.curiomesh.guided_apply()
made = bpy.context.object
ok(done == {"FINISHED"} and not made.data.validate(verbose=False), f"written: {len(made.data.polygons)} faces, valid")
print("FAILS:", FAILS, flush=True)
