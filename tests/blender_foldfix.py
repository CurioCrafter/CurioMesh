# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix Folds in background Blender: a result with a corner pulled over its neighbours, the tool's preview, Apply,
Ctrl+Z, Ctrl+Shift+Z, Cancel, nothing selected and nothing to fix. Makes its own test mesh (a subdivided monkey).

    blender -b --factory-startup --python tests/blender_foldfix.py -- --addon <folder of the add-on>

On the owner's PC start Blender only through bench/rough/lowblender.sh. Exits 1 on any failure.
"""

import importlib
import os
import sys
import time

import bpy
import numpy as np

ARGV = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
ADDON = os.path.abspath(ARGV[ARGV.index("--addon") + 1]) if "--addon" in ARGV else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ADDON))
pkg = importlib.import_module(os.path.basename(ADDON))
pkg.register()
guided, H, TL = pkg.guided, pkg.history, pkg.tidylive
FF = importlib.import_module(pkg.__name__ + ".triadq.foldfix")
TT = importlib.import_module(pkg.__name__ + ".tidytools")
FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def res_co():
    return np.asarray(guided.state["res"]["co"], dtype=np.float64)


def step():
    return H.current(bpy.context.scene)


def bad_now():
    s = TL.Session(bpy.context, FF.FixFolds(), {}, "WHOLE")
    while s.base is None and not s.error:
        s.pump(TL.BUDGET)
    found = importlib.import_module(pkg.__name__ + ".triadq.types").drain(FF._found(s.base, s.base.co))
    return int((found.folded_over | found.inward).sum())


def session():
    s = TL.Session(bpy.context, FF.FixFolds(), {}, "WHOLE")
    t0 = time.perf_counter()
    while not s.ready_to_keep() and not (s.cand is not None and s.cand.refusal) and time.perf_counter() - t0 < 120:
        s.pump(TL.BUDGET)
    return s


for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.mesh.primitive_monkey_add()
src = bpy.context.object
src.name = "Monkey"
mod = src.modifiers.new("sub", "SUBSURF")
mod.levels = 2
bpy.ops.object.modifier_apply(modifier=mod.name)
gs = bpy.context.scene.curiomesh_guided
gs.scope, gs.auto_update = "AUTO", False
ok(bpy.ops.curiomesh.guided_auto_start() == {"FINISHED"}, "Start")
for _ in range(60):
    work = guided.state["work"]
    if work is None:
        break
    while work["runner"].busy:
        work["runner"].step(0.05)
    guided._collect_work(bpy.context)
    if guided.state["work"] is work or guided.state["work"] is None or not guided.state["work"]["runner"].busy:
        break
ok(guided.state["res"] is not None, f"a result: {guided.state['message']}")

bpy.ops.ed.undo_push(message="probe")
bpy.ops.mesh.primitive_cube_add()
probe = bpy.context.object.name
try:
    bpy.ops.ed.undo()
    can = probe not in bpy.data.objects
except RuntimeError:
    can = False
for o in list(bpy.data.objects):
    if o.name.startswith("Cube"):
        bpy.data.objects.remove(o, do_unlink=True)
print(f"INFO Blender undo in this run: {can}", flush=True)

# --- nothing selected: the tool says why and does not open
ts = H.settings(bpy.context.scene)
ts.tool_scope = "SELECTION"
ok(TT.why_not(bpy.context).startswith("Nothing selected"), f"nothing selected: {TT.why_not(bpy.context)!r}")
ts.tool_scope = "WHOLE"

# --- a fold: one inner corner pulled across the corner opposite it in one of its quads
co = res_co()
faces = guided.state["res"]["faces"]
users = {}
for f, face in enumerate(faces):
    for v in face:
        users.setdefault(v, []).append(f)
v = next(v for v, ids in sorted(users.items()) if len(ids) == 4 and all(len(faces[f]) == 4 for f in ids) and v > len(co) // 2)
quad = faces[users[v][0]]
far = quad[(quad.index(v) + 2) % 4]
co[v] = co[far] + 0.8 * (co[far] - co[v])
guided.state["res"]["co"] = co
H.steps.clear()
H.settings()["step"] = 0
bpy.ops.ed.undo_push(message="test start")
before = res_co()
had = bad_now()
ok(had > 0, f"the pulled corner makes bad faces ({had})")

# --- preview, then Cancel: nothing changes
s = session()
ok(s.ready_to_keep(), f"the preview is ready: {TL.card_lines(s)}")
s.closed = True
TL.close("")
ok(np.allclose(res_co(), before), "Cancel leaves the result as it was")

# --- Apply, then Ctrl+Z and Ctrl+Shift+Z
s = session()
kept = TL.commit(bpy.context, s.cand, s.trial.name, TL.numbers_text(s.cand, s.trial), push=True)
after = res_co()
ok(kept and not np.allclose(after, before), "Apply changed the result")
ok(len(guided.state["res"]["faces"]) == len(faces), "no faces added or removed")
left = bad_now()
ok(left < had, f"fewer bad faces after Apply ({had} -> {left})")
ok(step() == 1, f"Apply is one History step (step {step()})")
if can:
    bpy.ops.ed.undo()
else:
    H.settings()["step"] = 0
    H._curiomesh_history_undo(bpy.context.scene)
ok(np.allclose(res_co(), before), "Ctrl+Z brings back the folded result")
if can:
    bpy.ops.ed.redo()
else:
    H.settings()["step"] = 1
    H._curiomesh_history_undo(bpy.context.scene)
ok(np.allclose(res_co(), after), "Ctrl+Shift+Z brings the fix back")

# --- Again on the fixed result: nothing left there, or a refusal in words, never a crash
s = session()
ok(s.ready_to_keep() or (s.cand is not None and bool(s.cand.refusal)), f"Again opens: {TL.card_lines(s)}")
TL.close("")

pkg.unregister()
print("RESULT", "FAIL" if FAILS else "PASS", len(FAILS), flush=True)
sys.exit(1 if FAILS else 0)
