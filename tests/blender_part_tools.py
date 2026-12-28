# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Split in Two, Join Back and Merge on parts: what the preview says is what the click does, each edit is one step that goes back and
forward exactly, edits survive the Finder sliders, and nothing breaks on nothing.
blender -b --factory-startup --python tests/blender_part_tools.py"""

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
guided, segments, seglive, goals, history, issue_panel = (importlib.import_module(f"{ROOT.name}.{n}") for n in ("guided", "segments", "seglive", "segment_goals", "history", "issue_panel"))
seg, ops, FAILS = segments.seg, bpy.ops.curiomesh, []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def finish():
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
    end = time.time() + 90
    while time.time() < end and seglive._tick() is not None:
        time.sleep(0.02)
    finish()


def look():
    return {"src": seg["src"].copy(), "piece": seg["piece"].copy(), "names": [r["name"] for r in seg["parts"]], "locks": [bool(r.get("locked")) for r in seg["parts"]]}


def same(a, b):
    return np.array_equal(a["src"], b["src"]) and np.array_equal(a["piece"], b["piece"]) and a["names"] == b["names"] and a["locks"] == b["locks"]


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


def scene():
    """What Blender's own undo keeps: the step number, the Finder settings and the parts saved on the mesh."""
    st = obj.curiomesh_seg
    return history.current(), {k: getattr(st, k) for k in ("detail", "least")}, kept()


def bring_back(was):
    """Ctrl+Z or Ctrl+Shift+Z: a background Blender has no undo stack, so put the scene back by hand and run both undo handlers."""
    step, sliders, saved = was
    history._set_step(bpy.context.scene, step)
    for k, v in sliders.items():
        obj.curiomesh_seg[k] = v
    put(saved)
    history._curiomesh_history_undo()
    seglive._on_undo()


# nothing there
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
empty = bpy.data.objects.new("Empty mesh", bpy.data.meshes.new("Empty mesh"))
bpy.context.collection.objects.link(empty)
for active in (None, empty):
    bpy.context.view_layer.objects.active = active
    for name in ("seg_halve", "seg_join_back", "seg_merge", "seg_undo", "seg_lock"):
        ok(not getattr(ops, name).poll(), f"{name} is grey with {'an empty mesh' if active else 'no object'}")
bpy.data.objects.remove(empty)

bpy.ops.mesh.primitive_monkey_add()
obj = bpy.context.object
obj.modifiers.new("s", "SUBSURF").levels = 3
bpy.ops.object.modifier_apply(modifier="s")
gs = bpy.context.scene.curiomesh_guided
gs.auto_update = False
ops.guided_auto_start()
finish()
segments.ensure()
ok(seg["src"] is not None and len(seg["parts"]) > 2, f"{len(seg['parts'])} parts")
for p in range(len(seg["parts"])):  # an eye and a piece of the head: parts of two loose pieces can be one
    q = next((q for q in range(p) if not goals._apart([p, q]) and (q, p) not in goals._near() and not (seg["parts"][p]["whole"] and seg["parts"][q]["whole"])), None)
    if q is not None:
        history.before(bpy.context)
        was, both = scene(), (seg["src"] == p) | (seg["src"] == q)
        old = look()
        segments.select([p, q])
        ops.seg_merge()
        ok(np.array_equal(seg["src"] == next(iter(seg["sel"])), both), "merged parts of two loose pieces keep all their faces")
        bring_back(was)
        ok(same(look(), old), "and Ctrl+Z takes it back")
        break
segments.select([])
ok(not ops.seg_halve.poll() and not ops.seg_join_back.poll() and not ops.seg_merge.poll(), "nothing picked: the buttons are grey")
seg.update(reviewing=True, review_mode="PARTS")

states, scenes = [], []


def keep():
    states.append(look())
    scenes.append(scene())


history.before(bpy.context)
keep()
for n in range(4):  # Again: the new part each time, while it has something inside
    p = int(np.argmax([r["after"] for r in seg["parts"]])) if n == 0 else next(iter(seg["sel"]))
    segments.select([p])
    cut, lines = goals.cut_here(p), goals.card_lines(p)
    print("CARD", segments.name_of(p), lines, flush=True)
    before = look()
    done = ops.seg_halve()
    if cut["why"]:
        ok(done == {"CANCELLED"} and same(look(), before), f"split {n}: refused, nothing changed: {cut['why']}")
        break
    new = next(iter(seg["sel"]))
    ok(done == {"FINISHED"} and tuple(int((seg["piece"] == q).sum()) for q in (p, new)) == cut["counts"], f"split {n}: the halves are the {cut['counts']} faces the preview showed")
    ok(np.array_equal(np.flatnonzero(seg["src"] == new), cut["side"]), f"split {n}: and the same faces of your mesh")
    keep()
    ops.seg_join_back()
    ok(np.array_equal(seg["src"], before["src"]) and np.array_equal(seg["piece"], before["piece"]), f"split {n}: Join Back gives the parts from before")
    keep()
    segments.select([p])
    ops.seg_halve()
    keep()
a, b = next(iter(sorted(goals._near())))
segments.select([a, b])
ok(ops.seg_merge() == {"FINISHED"}, "merge two that touch")
keep()
segments.select([0])
ops.seg_lock()
keep()
ops.seg_rename(name="Ear")
keep()
if ops.seg_undo.poll():
    ops.seg_undo()
    keep()
far = next(((p, q) for p in range(len(seg["parts"])) for q in range(p) if goals._apart([p, q])), None)
if far:
    before = look()
    segments.select(far)
    ok(ops.seg_merge() == {"CANCELLED"} and same(look(), before), f"two parts that do not touch: refused, {guided.state['message']!r}")
steps = [s[0] for s in scenes]
ok(len(set(steps)) == len(steps), f"one step number per edit: {steps}")
print("HISTORY", [(r.name, r.numbers) for r in history.steps.entries], flush=True)
ok(len(history.steps.entries) >= len(steps), "every edit is in the History list")
wrong = []
for k in [*range(len(steps) - 2, -1, -1), *range(1, len(steps))]:  # all the way back, all the way forward
    bring_back(scenes[k])
    if not same(look(), states[k]) or seglive.live["keep"].asked is not None:
        now = look()
        wrong.append((k, [x for x in now if not np.array_equal(now[x], states[k][x])]))
ok(not wrong, f"back {len(steps) - 1} steps and forward again: exactly the earlier parts (wrong: {wrong})")

# edits against the Finder sliders
edited = {k: (np.flatnonzero(seg["src"] == k), np.flatnonzero(seg["piece"] == k)) for k, r in enumerate(seg["parts"]) if r.get("locked")}
at = (look(), scene())
for prop, value in (("least", 0), ("detail", 0.85), ("detail", 0.4), ("least", 200)):
    setattr(obj.curiomesh_seg, prop, value)
    settle()
    held, told = 0, []
    for name, (src, res) in edited.items():
        k, r = seg["src"][src[0]], seg["piece"][res[0]]
        now_src, now_res = np.flatnonzero(seg["src"] == k), np.flatnonzero(seg["piece"] == r)
        held += k == r and np.array_equal(now_src, src) and np.array_equal(now_res, res)
        told.append((name, int(k), int(r), len(src), len(np.setxor1d(now_src, src)), len(res), len(np.setxor1d(now_res, res))))
    ok(held == len(edited) and not seg["lost"], f"{prop} {value}: {held} of {len(edited)} edited parts kept face for face, {len(seg['parts'])} parts; (part, now, on the result, faces, changed, result faces, changed): {told}")
print("HISTORY", [(r.name, r.numbers) for r in history.steps.entries][-5:], flush=True)
bring_back(at[1])
ok(same(look(), at[0]) and seglive.live["keep"].asked is None, "Ctrl+Z on the sliders: exactly the edited parts again")

# an edit the next result has no faces for
segments.select([])
gs.auto_detail = 40.0
ops.guided_auto_start()
finish()
segments.ensure()
settle()
held = sum(bool(r.get("locked")) for r in seg["parts"])
print("COARSER", len(guided.state["res"]["faces"]), "faces,", held, "edited parts left, lost", seg["lost"], repr(seglive.joined_note()), flush=True)
ok(bool(seg["lost"]) == ("you edited" in seglive.joined_note()), "an edit that could not stay is said in the panel")
print("FAILS:", FAILS, flush=True)
