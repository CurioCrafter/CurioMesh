# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The recipe agent commands (agentops_recipes.py) in background Blender, on a UV sphere, through agentcmd.run (so the
argument check runs too): empty scene and no result answers, recipes.list, check_marks, preview (nothing changes), apply
(one History step, kept marks), tools.again after a recipe, undo and redo (faces, kept marks, vertex hash), recipes.again,
forget and its undo, a missing mark.

    blender -b --factory-startup --python tests/blender_agent_recipes.py -- [--addon <add-on folder>]

On the owner's PC start Blender only through bench/rough/lowblender.sh. Exits 1 on any failure.
"""

import hashlib
import importlib
import os
import sys

import bpy
import numpy as np

ARGV = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def arg(name, default=None):
    return ARGV[ARGV.index(name) + 1] if name in ARGV else default


ADDON = os.path.abspath(arg("--addon", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(ADDON))
pkg = importlib.import_module(os.path.basename(ADDON))
pkg.register()
guided, H = pkg.guided, pkg.history
agentcmd = importlib.import_module(pkg.__name__ + ".agentcmd")
for mod in ("agentops_recipes", "agentops_view"):  # the lead adds it to HANDLER_MODULES; here it is added if it is not there yet
    if mod not in agentcmd.HANDLER_MODULES:
        agentcmd.HANDLER_MODULES = tuple(agentcmd.HANDLER_MODULES) + (mod,)
agentcmd.commands(reload=True)
FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def run(name, **args):
    return agentcmd.run(name, args, bpy.context)


def code(reply):
    return None if reply["ok"] else reply["error"]["code"]


def res_co():
    return np.asarray(guided.state["res"]["co"], dtype=np.float64).copy()


def vhash():
    return hashlib.sha1(np.ascontiguousarray(res_co()).tobytes()).hexdigest()[:12]


def faces_n():
    return len(guided.state["res"]["faces"])


def step():
    return H.current(bpy.context.scene)


def entries():
    return len(H.steps.entries)


def kept_names():
    return sorted(run("recipes.kept")["result"]["kept"])


def start(src):
    bpy.context.view_layer.objects.active = src
    src.select_set(True)
    gs = bpy.context.scene.curiomesh_guided
    gs.scope, gs.auto_update = "AUTO", False
    r = bpy.ops.curiomesh.guided_auto_start()
    for _ in range(200):
        work = guided.state["work"]
        if work is None:
            break
        runner = work["runner"]
        while runner.busy:
            runner.step(0.05)
        guided._collect_work(bpy.context)
        if guided.state["work"] is work or guided.state["work"] is None or not guided.state["work"]["runner"].busy:
            break
    return r


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def walk_to(target):
    """History undo or redo until the step number is `target` (headless: History's own step_to)."""
    for _ in range(20):
        if step() == target:
            return True
        r = run("history.undo" if step() > target else "history.redo")
        if not r["ok"]:
            print(f"INFO history walk stopped: {r['error']}", flush=True)
            return False
    return step() == target


# --- an empty scene: nothing to work on
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
CENTRE = unit([0.2, -1.0, 0.3])
SIDE = unit(np.cross(CENTRE, [0.0, 0.0, 1.0]))


def rr_marks(length):
    """Rings Round marks on the unit sphere: a centre and a point `length` away along the surface."""
    reach = unit(CENTRE + SIDE * length)
    return {"centre": CENTRE.tolist(), "reach": reach.tolist()}


c = code(run("recipes.preview", recipe="rings_round", marks=rr_marks(0.4)))
ok(c in ("NO_OBJECT", "NO_RESULT"), f"empty scene: recipes.preview says {c}")

bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
src = bpy.context.object
src.name = "Source"
for name, args in (("recipes.preview", dict(recipe="rings_round", marks=rr_marks(0.4))), ("recipes.apply", dict(recipe="rings_round", marks=rr_marks(0.4))), ("recipes.again", dict(recipe="rings_round")), ("recipes.forget", dict(recipe="rings_round"))):
    ok(code(run(name, **args)) == "NO_RESULT", f"no result yet: {name} says NO_RESULT")
ok(code(run("recipes.preview", recipe="nonsense", marks={})) == "NOT_FOUND", "an unknown recipe is NOT_FOUND")

# --- Auto on the sphere
start(src)
ok(guided.state["res"] is not None, f"Auto made a result: {faces_n()} faces")
H.steps.clear()
H.settings()["step"] = 0
bpy.ops.ed.undo_push(message="test start")

# --- recipes.list
r = run("recipes.list")
listed = {x["recipe"]: x for x in r["result"]["recipes"]} if r["ok"] else {}
ok("face_layout" in listed and "rings_round" in listed, f"recipes.list: {sorted(listed)}")
rr = listed.get("rings_round", {})
ok([m["name"] for m in rr.get("marks", [])] == ["centre", "reach"] and all(m["ask"] and m["words"] for m in rr.get("marks", [])), "recipes.list: Rings Round marks in order with their words")
ok(rr and not any(s["name"] in ("centre", "reach", "marks") for s in rr["settings"]) and any(s["name"] == "keep_going" for s in rr["settings"]), "recipes.list: settings leave out the pick numbers")
ok(len(listed.get("face_layout", {}).get("marks", [])) == 7 and listed.get("face_layout", {}).get("help"), "recipes.list: Face Layout has seven marks and its help")

# --- check_marks (nothing changes)
co0, step0, n0, hash0, faces0 = res_co(), step(), entries(), vhash(), faces_n()
r = run("recipes.check_marks", recipe="rings_round", marks=rr_marks(0.4))
nums = r["result"]["numbers"] if r["ok"] else {}
ok(r["ok"] and abs(nums["reach_length"] - 0.4) < 0.05 and set(nums["distance_to_original"]) == {"centre", "reach"}, f"recipes.check_marks rings_round: {nums} warnings {r['result']['warnings'] if r['ok'] else r}")
fm = {k: unit([x * 0.3, 1.0, z * 0.3]).tolist() for k, (x, z) in {"eye_R": (0.5, 0.0), "eye_L": (-0.5, 0.0), "nose_tip": (0.0, -0.35), "mouth_R": (0.25, -0.73), "mouth_L": (-0.25, -0.73), "chin": (0.0, -1.06), "bridge": (0.0, 0.12)}.items()}
r = run("recipes.check_marks", recipe="face_layout", marks=fm)
ok(r["ok"] and "eye_distance" in r["result"]["numbers"], f"recipes.check_marks face_layout: warnings {[w['text'] for w in r['result']['warnings']] if r['ok'] else r}")
ok(np.allclose(res_co(), co0) and step() == step0, "check_marks changed nothing")

# --- a mark missing or unknown
bad = run("recipes.preview", recipe="rings_round", marks={"centre": CENTRE.tolist()})
ok(code(bad) == "BAD_ARGS" and "edge of the rings" in bad["error"]["message"], f"a missing mark is BAD_ARGS naming it: {bad.get('error', {}).get('message')}")
ok(code(run("recipes.preview", recipe="rings_round", marks=dict(rr_marks(0.4), middle=[0, 0, 0]))) == "BAD_ARGS", "an unknown mark name is BAD_ARGS")
ok(code(run("recipes.apply", recipe="rings_round", marks={"centre": CENTRE.tolist(), "reach": [1, 2]})) == "BAD_ARGS" and step() == step0, "a bad point is BAD_ARGS and the step stays")

# --- preview: which variant the sphere accepts
variants = [(0.4, False), (0.4, True), (0.25, False), (0.25, True)]
chosen = None
for length, kg in variants:
    pv = run("recipes.preview", recipe="rings_round", marks=rr_marks(length), settings={"keep_going": True} if kg else {})
    if not pv["ok"]:
        print(f"INFO reach {length} keep_going {kg}: error {pv['error']}", flush=True)
        continue
    p = pv["result"]
    print(f"INFO reach {length} keep_going {kg}: faces {p['faces']} per100 {p['per100']} look {p['look_change_pct']} cap {p['most_detail_loss']} would_keep {p['would_keep']} problem {p['problem']} guards {p['guards']} note {p['note']!r}", flush=True)
    if chosen is None:
        ok(pv["step"] == step0 and np.allclose(res_co(), co0) and entries() == n0, "recipes.preview leaves the step, History and the result alone")
        ok(isinstance(p["faces"], list) and len(p["faces"]) == 2 and p["faces"][0] == faces0, f"recipes.preview: faces {p['faces']}")
        ok(p["would_keep"] or (p["problem"] and p["problem"]["reason"] in ("marks", "build", "fold", "cross", "long", "look", "worse", "no_better")), "recipes.preview: kept, or a problem with a stable reason")
        if p["would_keep"]:
            ok(isinstance(p["per100"], list) and len(p["per100"]) == 2, f"recipes.preview: per100 {p['per100']}")
    if p["would_keep"] and chosen is None:
        chosen = (length, kg)
WORSE = False  # a sphere's result is already clean: a ring adds poles. The button keeps it anyway (the person's call), with a warning
if chosen is None and p["problem"] and p["problem"]["reason"] == "worse":
    chosen, WORSE = variants[0], True
    print("INFO every variant is worse on this clean sphere: apply keeps it with a warning, as the button does", flush=True)
ok(chosen is not None, f"the sphere accepts Rings Round in some variant: {chosen}")

if chosen is not None:
    length, kg = chosen
    marks = rr_marks(length)
    # --- apply: one History step, the marks are kept
    ap = run("recipes.apply", recipe="rings_round", marks=marks, keep_going=kg)
    if WORSE:
        ok(ap["ok"] and ap["result"]["would_keep"] is False and "would not keep" in ap["result"]["warning"].lower(), f"a worse recipe is kept with the warning: {ap['result'].get('warning') if ap['ok'] else ap['error']}")
    applied_faces, applied_hash, step_a = faces_n(), vhash(), step()
    ok(ap["ok"] and step_a == step0 + 1 and ap["step"] == step_a, f"recipes.apply: step {step0} -> {step_a}, faces {faces0} -> {applied_faces}" + ("" if ap["ok"] else f" ({ap['error']})"))
    ok(ap["ok"] and set(ap["result"]["kept_marks"]) == {"centre", "reach"}, "recipes.apply returns the kept marks")
    kept = run("recipes.kept")["result"]
    ok(list(kept["kept"]) == ["rings_round"] and kept["kept"]["rings_round"]["name"] == "Rings Round", f"recipes.kept has Rings Round: join {kept['kept'].get('rings_round', {}).get('join')}")
    km = kept["kept"].get("rings_round", {}).get("marks", {})
    ok(all(abs(np.linalg.norm(v) - 1.0) < 0.05 for v in km.values()) and len(km) == 2, "the kept marks lie on your original")

    # --- tools.again after a recipe is no longer NOT_FOUND (plan A1)
    ta = run("tools.again")
    ok(code(ta) != "NOT_FOUND", f"tools.again after a recipe: {code(ta) or 'ok'} (step {step()})")
    ok(walk_to(step_a), f"back on the applied step {step_a}")
    ok(vhash() == applied_hash, "the applied result is back after that")

    # --- undo and redo
    ok(walk_to(step0), f"history.undo back to step {step0}")
    ok(faces_n() == faces0 and vhash() == hash0, f"undo: faces {faces_n()} == {faces0} and the vertex hash {vhash()} == {hash0}")
    ok(kept_names() == [], "undo: recipes.kept is empty")
    ok(walk_to(step_a), "history.redo to the applied step")
    ok(faces_n() == applied_faces and vhash() == applied_hash, f"redo: faces {faces_n()} == {applied_faces}")
    ok(kept_names() == ["rings_round"], "redo: recipes.kept is back")

    # --- again
    s_before = step()
    ag = run("recipes.again")
    if ag["ok"]:
        ratio = faces_n() / max(applied_faces, 1)
        ok(0.85 <= ratio <= 1.15 and step() == s_before + 1, f"recipes.again: faces {applied_faces} -> {faces_n()} (step {s_before} -> {step()})")
        walk_to(s_before)
    else:
        ok(False, f"recipes.again: {ag['error']['code']} {ag['error']['message']}")
    ok(code(run("recipes.again", recipe="face_layout")) == "NOT_FOUND", "recipes.again for a recipe with nothing kept is NOT_FOUND")

    # --- forget, and its undo
    s_f = step()
    fg = run("recipes.forget", recipe="rings_round")
    ok(fg["ok"] and step() == s_f + 1 and kept_names() == [], f"recipes.forget: kept {kept_names()}, step {s_f} -> {step()}")
    ok(code(run("recipes.forget", recipe="rings_round")) == "NOT_FOUND" and step() == s_f + 1, "forgetting twice is NOT_FOUND and the step stays")
    ok(walk_to(s_f) and kept_names() == ["rings_round"], "history.undo after forget brings the marks back")
    ok(walk_to(s_f + 1) and kept_names() == [], "history.redo forgets them again")

# ---- the live preview headless, pictures and points, region numbers
sh = run("recipes.show", recipe="rings_round", marks=rr_marks(0.4))
ok(code(sh) == "NEEDS_WINDOW" and "recipes.preview" in sh["error"]["hint"], f"recipes.show headless: {code(sh)}")
ok(code(run("recipes.live")) == "NOT_FOUND", "recipes.live with no preview open is NOT_FOUND")
s_v = step()
pics = run("view.pictures", of="both", toward="front", pixels=64, wire=True, marks=rr_marks(0.4))
files = pics["result"]["files"] if pics["ok"] else {}
sizes = []
for f in files.values():
    with open(f, "rb") as fh:
        head = fh.read(24)
    sizes.append((int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")))
ok(pics["ok"] and len(files) == 2 and all(sz == (64, 64) for sz in sizes) and step() == s_v, f"view.pictures: {sizes} {pics.get('error')}")
if pics["ok"]:
    px = pics["result"]["marks"]["centre"]["pixel"]
    pts = run("view.points", view=pics["result"]["view"], pixels=[px, [0, 0]])
    got = pts["result"]["points"] if pts["ok"] else None
    ok(pts["ok"] and got[0] is not None and np.linalg.norm(np.asarray(got[0]) - CENTRE) < 0.1 and got[1] is None, f"view.points: centre back as {got}")
m = run("result.measure", centre=[50.0, 50.0, 50.0], radius=0.01)
ok(m["ok"] and m["result"]["faces"] == 0, f"result.measure on an empty region: {m['result'] if m['ok'] else m['error']}")
w = run("result.measure")
ok(w["ok"] and w["result"]["faces"] == faces_n(), f"result.measure whole: faces {w['result'].get('faces') if w['ok'] else w['error']}, poles per 100 {w['result'].get('poles_per_100') if w['ok'] else ''}")

print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
sys.exit(1 if FAILS else 0)
