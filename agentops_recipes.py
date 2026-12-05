# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
# main-only: agent tools (not in the extensions.blender.org build)
"""Agent commands for the recipes (Face Layout, Rings Round, Ring Stack when shown): plan v13 A3.

An agent gives the marks as named 3D points. Every command builds the recipe's settings (the `marks` setting holds the
points as JSON, as the buttons keep them) and calls the same code the buttons and `tools.*` call (`agentops_tools`).
Nothing is built twice. `recipes.check_marks` is the one new piece: plain NumPy measurements of the marks, so an
agent can catch a swapped eye or a mark off the surface before it spends a preview.

COMMANDS = {name: {"fn": f(context, **args), "args": json-schema, "help": str, "edits": bool}}, as `agentcmd` reads it.
No bpy at import (the helpers are plain Python and unit tested); every command imports the add-on modules when it runs.

Reason codes of `problem.reason` (same names for good): marks, build, fold, cross, long, look, worse, no_better.
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace

import numpy as np

try:
    from . import agentops_tools as A
    from .triadq import faceskeleton as FS
    from .triadq import ringfamily as RF
except ImportError:  # the unit tests import this module on its own
    import agentops_tools as A
    from triadq import faceskeleton as FS
    from triadq import ringfamily as RF

ToolError = A.ToolError

# the recipes an agent may name: key, tool id. Ring Stack is offered only when `faceflow.TOOLS` lists it (its button is shown)
RECIPES = (("face_layout", "recipe_face"), ("ring_stack", "recipe_ring_stack"), ("rings_round", "recipe_rings_round"))

OFF_TOL = 0.1  # a mark further than this from your original (in shares of the eye distance, the reach, the span) is "off the surface"
MIRROR_TOL = 0.25  # left and right marks further apart than this after mirroring (in eye distances) are not mirrored. Hand-placed marks on a real carved bust were 0.2 off, so 0.15 warned on good marks
MOUTH_BAND = (0.6, 1.8)  # mouth width over eye distance may be this many times the stored layout's before it is odd
CHUNK = 50000  # triangles measured at a time (memory only: every triangle is measured)


# --------------------------------------------------------------------------- plain helpers (no bpy)


def resolve(name, available) -> tuple:
    """(key, tool id) for 'face_layout', 'recipe_face' or 'curiomesh.recipe_face'. `available` lists the tool ids shown
    ('recipe_face', ...). Unknown or not shown: NOT_FOUND with the names there are."""
    short = str(name).rpartition(".")[2]
    shown = [(k, t) for k, t in RECIPES if t in available]
    for key, tool in shown:
        if short in (key, tool):
            return key, tool
    raise ToolError("NOT_FOUND", f"no recipe called {name!r}", "recipes.list shows them", {"recipes": [k for k, _ in shown], "tools": [t for _, t in shown]})


def marks_to_setting(marks, picks, words, asks=None) -> str:
    """The `marks` setting (JSON text) from {name: [x, y, z]}. Unknown names, a missing mark or a bad point are BAD_ARGS."""
    if not isinstance(marks, dict):
        raise ToolError("BAD_ARGS", "marks must be an object of name: [x, y, z]", details={"argument": "marks", "allowed": list(picks)})
    unknown = [k for k in marks if k not in picks]
    if unknown:
        raise ToolError("BAD_ARGS", f"unknown mark {unknown[0]!r}", "Use only the marks this recipe asks for", {"argument": "marks", "unknown": unknown, "allowed": list(picks)})
    missing = [k for k in picks if k not in marks]
    if missing:
        ask = (asks or {}).get(missing[0], "")
        raise ToolError("BAD_ARGS", f"missing mark {missing[0]}: the {words.get(missing[0], missing[0])}", ask and f"{ask[:1].upper()}{ask[1:]}", {"argument": "marks", "missing": missing, "allowed": list(picks)})
    out = {}
    for k in picks:
        v = _point(marks[k], k)
        out[k] = v
    return json.dumps(out)


def _point(value, name) -> list:
    try:
        p = [float(x) for x in value]
    except (TypeError, ValueError):
        p = []
    if len(p) != 3 or not all(math.isfinite(x) for x in p):
        raise ToolError("BAD_ARGS", f"mark {name} must be three numbers [x, y, z]", details={"argument": "marks", "mark": name})
    return p


def setting_to_marks(text) -> dict:
    """{name: [x, y, z]} from the `marks` setting; {} when empty or damaged."""
    try:
        got = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return {str(k): [float(x) for x in v] for k, v in got.items() if isinstance(v, (list, tuple)) and len(v) == 3} if isinstance(got, dict) else {}


def reason_code(words, proposal_reason="") -> str:
    """The stable reason (marks, build, fold, cross, long, look, worse, no_better) from the refusal words and the
    proposal's reason ("look", "worse", "bad faces", "no better"). "" when there is nothing to explain."""
    if proposal_reason == "look":
        return "look"
    if proposal_reason in ("worse", "bad faces"):
        return "worse"
    if proposal_reason == "no better":
        return "no_better"
    t = str(words or "").lower()
    if not t:
        return ""
    for key, needles in (
        ("marks", ("mark first", "or set it in the redo panel")),
        ("fold", ("would fold",)),
        ("cross", ("pass through",)),
        ("long", ("stretched",)),
        ("look", ("most detail loss", "look would change")),
        ("worse", ("get worse", "bad faces")),
        ("no_better", ("no better",)),
    ):
        if any(n in t for n in needles):
            return key
    return "build"  # "Kept as it was: <the layout's own words>", or any other refusal that is not a guard


def per100_from_numbers(numbers):
    """(before, after) poles per 100 from the card's own number ("poles 3.1 -> 1.2 per 100"), or None."""
    for n in numbers or ():
        if n.get("key") == "per100":
            m = re.search(r"poles\s+([0-9.]+)\s*->\s*([0-9.]+)", str(n.get("text", "")))
            if m:
                return float(m.group(1)), float(m.group(2))
    return None


def look_change(numbers):
    """The card's look change in percent, or None."""
    for n in numbers or ():
        if n.get("key") == "look" and isinstance(n.get("value"), (list, tuple)) and len(n["value"]) == 2:
            return float(n["value"][1]) - float(n["value"][0])
    return None


def kept_all(text) -> dict:
    """{recipe label: kept settings} from `recipe_marks`."""
    try:
        got = json.loads(text or "{}")
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in got.items() if isinstance(v, dict)} if isinstance(got, dict) else {}


def kept_entry(kept: dict) -> dict:
    """One kept recipe as an agent reads it: marks as points, the join, every other setting."""
    join = {"blend": kept["join_blend"], "size": kept["join_size"]} if "join_blend" in kept and "join_size" in kept else None
    rest = {k: v for k, v in kept.items() if k not in ("marks", "join_blend", "join_size")}
    return {"marks": setting_to_marks(kept.get("marks")), "settings": rest, "join": join}


# --------------------------------------------------------------------------- check_marks (NumPy only)


def closest_on_original(src_co, src_tris, points):
    """(closest points, distances, triangle numbers) of each point on the original's triangles. Every triangle is measured, a chunk at a time."""
    co = np.asarray(src_co, dtype=np.float64)
    tris = np.asarray(src_tris, dtype=np.int64).reshape(-1, 3)
    q = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    best_d = np.full(len(q), np.inf)
    best_p = q.copy()
    best_t = np.zeros(len(q), dtype=np.int64)
    for s in range(0, len(tris), CHUNK):
        t = tris[s : s + CHUNK]
        p, d2 = RF._closest_on_triangles(q, co[t[:, 0]][None], co[t[:, 1]][None], co[t[:, 2]][None])
        j = d2.argmin(axis=1)
        d = d2[np.arange(len(q)), j]
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_p = np.where(better[:, None], p[np.arange(len(q)), j], best_p)
        best_t = np.where(better, s + j, best_t)
    return best_p, np.sqrt(best_d), best_t


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else None


def _warn(out, mark, text):
    out.append({"mark": mark, "text": text})


def check_marks(recipe, marks, src_co, src_tris) -> dict:
    """Measure marks ({name: [x, y, z]}) against your original. Returns {"numbers": {...}, "warnings": [{"mark", "text"}]}.
    Nothing is changed. Marks are taken as given: a mark off the surface is moved onto it by the recipe, which is
    usually not what was meant, so it is reported."""
    m = {k: np.asarray(v, dtype=np.float64).reshape(3) for k, v in marks.items()}
    names = list(m)
    _p, dist, tri = closest_on_original(src_co, src_tris, [m[k] for k in names])
    off = {k: float(d) for k, d in zip(names, dist)}
    numbers = {"distance_to_original": off}
    warnings: list = []
    if recipe == "face_layout":
        _face(m, off, tri, names, src_co, src_tris, numbers, warnings)
    elif recipe == "rings_round":
        reach = float(np.linalg.norm(m["reach"] - m["centre"]))
        numbers["reach_length"] = reach
        if reach <= 1e-12:
            _warn(warnings, "reach", "The edge mark is on the centre mark, so the rings would have no size. Put it where the rings should end.")
        elif off["centre"] > OFF_TOL * reach:
            _warn(warnings, "centre", f"The centre mark is {off['centre']:.3g} away from your original ({off['centre'] / reach:.0%} of the reach). It will be moved onto the surface. Click on the surface.")
        if reach > 1e-12 and off["reach"] > OFF_TOL * reach:
            _warn(warnings, "reach", f"The edge mark is {off['reach']:.3g} away from your original ({off['reach'] / reach:.0%} of the reach). It will be moved onto the surface.")
    else:  # ring_stack: two ends
        span = float(np.linalg.norm(m["end_b"] - m["end_a"]))
        numbers["span"] = span
        if span <= 1e-12:
            _warn(warnings, "end_b", "Both ends are the same point, so there is no tube between them.")
        for k in names:
            if span > 1e-12 and off[k] > OFF_TOL * span:
                _warn(warnings, k, f"The {k} mark is {off[k]:.3g} away from your original. It will be moved onto the surface.")
    return {"numbers": numbers, "warnings": warnings}


def _face(m, off, tri, names, src_co, src_tris, numbers, warnings):
    eyes = float(np.linalg.norm(m["eye_L"] - m["eye_R"]))
    numbers["eye_distance"] = eyes
    if eyes <= 1e-12:
        _warn(warnings, "eye_L", "Both eye marks are on the same point. Put one on each eye.")
        return
    for k in names:
        if off[k] > OFF_TOL * eyes:
            _warn(warnings, k, f"The {k} mark is {off[k]:.3g} away from your original ({off[k] / eyes:.0%} of the eye distance). It will be moved onto the surface.")
    # up: nose bridge minus chin. Forward: the way the original faces over the face (outward normals of its triangles at the marks)
    up = _unit(m["bridge"] - m["chin"])
    if up is None:
        _warn(warnings, "chin", "The chin mark and the nose bridge mark are on the same point. Put the chin at the front of the chin.")
        return
    co = np.asarray(src_co, dtype=np.float64)
    t = np.asarray(src_tris, dtype=np.int64).reshape(-1, 3)[tri]
    normals = np.cross(co[t[:, 1]] - co[t[:, 0]], co[t[:, 2]] - co[t[:, 0]])
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    fwd = normals.sum(axis=0)
    fwd = _unit(fwd - up * float(fwd @ up))
    if fwd is not None:
        right = np.cross(fwd, up)  # facing +forward with +up above: the model's right hand is forward x up
        numbers["model_right"] = [float(x) for x in right]
        for pair, label in ((("eye_R", "eye_L"), "eye"), (("mouth_R", "mouth_L"), "mouth")):
            side = float((m[pair[0]] - m[pair[1]]) @ right)
            numbers.setdefault("right_is_on_models_right", {})[label] = side > 0
            if side <= 0:
                what = "right eye" if label == "eye" else "right mouth corner"
                _warn(warnings, pair[0], f"The {what} mark is on the model's left. Swap {pair[0]} and {pair[1]} (the model's right is on your left when it faces you).")
    # left and right marks mirrored about the plane through bridge, nose tip and chin
    n = np.cross(m["nose_tip"] - m["bridge"], m["chin"] - m["bridge"])
    scale = float(np.linalg.norm(m["nose_tip"] - m["bridge"]) * np.linalg.norm(m["chin"] - m["bridge"]))
    if float(np.linalg.norm(n)) <= 1e-9 * max(scale, 1e-300):
        _warn(warnings, "nose_tip", "The bridge, nose tip and chin are in a line, so the middle of the face cannot be found. Check the nose tip.")
    else:
        n = n / np.linalg.norm(n)
        mirror = {}
        for left, right_name, label in (("eye_L", "eye_R", "eyes"), ("mouth_L", "mouth_R", "mouth")):
            p = m[left] - 2.0 * float((m[left] - m["bridge"]) @ n) * n
            err = float(np.linalg.norm(p - m[right_name])) / eyes
            mirror[label] = err
            if err > MIRROR_TOL:
                _warn(warnings, left, f"The {label} marks are not mirror images across the middle of the face (off by {err:.0%} of the eye distance). Move {left} or {right_name}.")
        numbers["mirror_error"] = mirror
    # top to bottom
    h = {"bridge": float(m["bridge"] @ up), "eyes": float((m["eye_L"] + m["eye_R"]) @ up) / 2, "nose_tip": float(m["nose_tip"] @ up), "mouth": float((m["mouth_L"] + m["mouth_R"]) @ up) / 2, "chin": float(m["chin"] @ up)}
    numbers["height_along_up"] = h
    for (a, b), mark in ((("bridge", "eyes"), "bridge"), (("eyes", "nose_tip"), "nose_tip"), (("nose_tip", "mouth"), "nose_tip"), (("mouth", "chin"), "chin")):
        if h[a] <= h[b]:
            _warn(warnings, mark, f"From the top the face should run bridge, eyes, nose tip, mouth, chin, but the {a.replace('_', ' ')} is not above the {b.replace('_', ' ')}. Check the {mark.replace('_', ' ')} mark.")
    # mouth width over eye distance against the stored layout
    lm = FS.load_skeleton()["landmarks"]
    stored = float(np.linalg.norm(np.subtract(lm["mouth_L"], lm["mouth_R"])) / np.linalg.norm(np.subtract(lm["eye_L"], lm["eye_R"])))
    ratio = float(np.linalg.norm(m["mouth_L"] - m["mouth_R"])) / eyes
    numbers["mouth_over_eyes"], numbers["mouth_over_eyes_stored"] = ratio, stored
    if not MOUTH_BAND[0] * stored <= ratio <= MOUTH_BAND[1] * stored:
        _warn(warnings, "mouth_L", f"The mouth is {ratio:.2f} times the eye distance wide; the stored face layout has {stored:.2f}. Check the mouth corner marks.")


# --------------------------------------------------------------------------- gates and lookups (need the add-on)


def _available() -> list:
    from . import faceflow

    return [t.idname.partition(".")[2] for t in faceflow.TOOLS]


def _recipe(name):
    """(key, tool id, curiomesh tool, trial class) of a recipe an agent named."""
    from . import faceflow

    key, tool = resolve(name, _available())
    t = next(t for t in faceflow.TOOLS if t.idname.partition(".")[2] == tool)
    return SimpleNamespace(key=key, short=tool, idname=t.idname, label=t.label, trial=A._op_class(t.idname).trial)


def _gate(context, object=None):
    """Every edit and preview: the object named is the one on screen, a mesh is there, a result is on screen, nothing is working."""
    A._object(object)
    if not any(o.type == "MESH" for o in context.scene.objects):
        raise ToolError("NO_OBJECT", "There is no mesh in the scene", "Add or import a mesh, then start Auto")
    return A._need(context)


def _marks_setting(r, marks) -> str:
    return marks_to_setting(marks, r.trial.picks, r.trial.mark_words, r.trial.asks)


def _ts(context):
    from . import history

    return history.settings(context.scene)


def _kept(context) -> dict:
    ts = _ts(context)
    return kept_all(getattr(ts, "recipe_marks", "") if ts is not None else "")


# --------------------------------------------------------------------------- recipes.*

_SETTINGS = A._SETTINGS
_MARKS = {"type": "object", "description": "Marks by name as [x, y, z] points on or near your original, in its own space. recipes.list gives each recipe's mark names and what to click"}


def recipes_list(context, object=None):
    """Each shipped recipe with what it is for, its marks in order (with the words a person is asked) and its settings."""
    from . import faceflow

    A._object(object)
    out = []
    for t in faceflow.TOOLS:
        cls = A._op_class(t.idname)
        if cls is None:
            continue
        trial = cls.trial
        key = next(k for k, tool in RECIPES if tool == t.idname.partition(".")[2])
        schema = [e for e in A._schema_of(t.idname) if e["name"] not in trial.picks and e["name"] != "marks"]  # agents pass points, not corner numbers
        out.append({"recipe": key, "tool": t.idname.partition(".")[2], "label": t.label, "help": cls.bl_description, "marks": [{"name": k, "words": trial.mark_words[k], "ask": trial.asks[k]} for k in trial.picks], "settings": schema})
    return {"recipes": out}


def recipes_preview(context, recipe, marks, settings=None, object=None):
    """The card for these marks as numbers. Nothing changes."""
    from . import guided, tidylive

    r = _recipe(recipe)
    given = dict(settings or {}, marks=_marks_setting(r, marks))
    _gate(context, object)
    store = getattr(A, "LAST", None)  # agentops_tools.tools_preview leaves its Session here (the guards are read from its trial)
    if isinstance(store, dict):
        store.pop("session", None)
    card = A.tools_preview(context, r.short, given)
    s = store.get("session") if isinstance(store, dict) else None
    before_faces = card["faces"][0]
    per = None
    if s is not None and s.cand is not None and s.cand.co is not None and s.cand.faces is not None:
        from .triadq import recipes as TR

        res = guided.state["res"]
        per = [TR.per100(res["co"], res["faces"]), TR.per100(s.cand.co, s.cand.faces)]
    elif per100_from_numbers(card["numbers"]):
        per = list(per100_from_numbers(card["numbers"]))
    look = look_change(card["numbers"])
    if look is None and s is not None and s.proposal is not None and s.proposal.after.look is not None and s.proposal.before.look is not None:
        look = float(s.proposal.after.look) - float(s.proposal.before.look)
    pr = card["problem"]
    proposal_reason = (pr["details"] or {}).get("reason", "") if pr else ""
    problem = None if pr is None else {"code": pr["code"], "reason": reason_code(pr["message"], proposal_reason), "message": pr["message"]}
    lj = getattr(s.trial, "last_join", None) if s is not None else None
    guards = None if not lj else {"long_used": lj["long_used"], "long_allowed": lj["long_allowed"], "joins_tried": lj["tries"], "blend": lj["blend"], "size": lj["size"]}
    return A._py({
        "recipe": r.key,
        "faces": [before_faces, card["faces"][1]],
        "per100": per,
        "look_change_pct": look,
        "most_detail_loss": (s.cap if s is not None else tidylive._cap(context)),
        "note": card["note"],
        "would_keep": card["would_keep"],
        "problem": problem,
        "guards": guards,
        "step": card["step"],
    })


def recipes_apply(context, recipe, marks, settings=None, keep_going=False, object=None):
    """Keep it: one History step. keep_going is the recipe's own Keep Going (widens Blend Width, tries several joins).
    The button's rule: a run that is not better is still kept (it is the person's call), with Auto Fix's words as a
    warning and would_keep false; only a real refusal (a guard, the layout, Most Detail Loss) keeps nothing."""
    r = _recipe(recipe)
    given = dict(settings or {}, marks=_marks_setting(r, marks))
    if keep_going:
        given["keep_going"] = True  # the recipe's own setting; tools_run's keep_going would also repeat whole passes
    _gate(context, object)
    reply = A.tools_run(context, r.short, given, allow_worse=True)
    kept = _kept(context).get(r.label)
    return dict(_warned(reply), recipe=r.key, step=A._step(context), kept_marks=kept_entry(kept)["marks"] if kept else {})


def _warned(reply) -> dict:
    """would_keep and the warning of a kept recipe run, at the top of the reply."""
    warning = next((p.get("warning") for p in reply.get("passes", ()) if p.get("warning")), "")
    return dict(reply, would_keep=not warning, warning=warning)


def recipes_again(context, recipe=None, keep_going=False, object=None):
    """Build the kept marks again on the result as it is now, the kept join first."""
    avail = _available()
    ts = _ts(context)
    _gate(context, object)
    if recipe is not None:
        r = _recipe(recipe)
    else:
        last = getattr(ts, "last_tool", "") if ts is not None else ""
        hit = [k for k in avail if "curiomesh." + k == last]
        if not hit:
            raise ToolError("NOT_FOUND", "The last tool was not a recipe", "Pass recipe, or use recipes.kept to see what is kept", {"recipes": avail})
        r = _recipe(hit[0])
    kept = _kept(context).get(r.label)
    if kept is None and ts.last_tool == r.idname:  # the Again button's own source: the last tool's settings (an undo past its Apply keeps them)
        kept = json.loads(ts.last_settings or "{}")
    if ts.last_tool == r.idname and not keep_going:
        reply = A.tools_again(context, False, True)
    elif not kept:
        raise ToolError("NOT_FOUND", f"Nothing is kept for {r.label}", "Keep it first with recipes.apply", {"kept": sorted(_kept(context))})
    else:
        known = {e["name"] for e in A._schema_of(r.idname)}
        given = {k: v for k, v in kept.items() if k in known}
        if keep_going:
            given["keep_going"] = True
        plan = A._plan(context, r.short, given)
        plan.settings.update({k: kept[k] for k in ("join_blend", "join_size") if k in kept})  # the kept join is built first, as tools_again does
        reply = A._run(context, plan, False, True, None)
    return dict(_warned(reply), recipe=r.key, step=A._step(context))


def recipes_kept(context, object=None):
    """The marks and settings kept for each recipe (they are what Again and Auto Fix use)."""
    from . import faceflow

    A._object(object)
    ts = _ts(context)
    have = _kept(context)
    out = {}
    for t in faceflow.TOOLS:
        if t.label in have:
            out[next(k for k, tool in RECIPES if tool == t.idname.partition(".")[2])] = dict(kept_entry(have[t.label]), name=t.label)
    return {"kept": out, "last_tool": getattr(ts, "last_tool", "") if ts is not None else ""}


def recipes_forget(context, recipe, object=None):
    """Remove one recipe's kept marks, so Auto Fix stops placing it again. One History step: Ctrl+Z brings the marks back."""
    from . import history

    r = _recipe(recipe)
    _gate(context, object)
    ts = _ts(context)
    have = _kept(context)
    if r.label not in have:
        raise ToolError("NOT_FOUND", f"Nothing is kept for {r.label}", "recipes.kept lists what is kept", {"kept": sorted(have)})
    history.before(context)
    del have[r.label]
    ts.recipe_marks = json.dumps(have)
    step = history.record(context, f"Forget marks: {r.label}", push=True)
    return {"forgot": r.key, "kept": sorted(have), "step": step}


def recipes_check_marks(context, recipe, marks, object=None):
    """Measure marks against your original: distances, and for a face the eye distance, mirror error, order and sides. Nothing changes."""
    from . import tidylive

    A._object(object)
    r = _recipe(recipe)
    marks_to_setting(marks, r.trial.picks, r.trial.mark_words, r.trial.asks)
    co, faces = tidylive._source()
    if co is None:
        raise ToolError("NO_RESULT", "Your original mesh is not there to measure against", "Start Auto first (auto.start)")
    from .triadq import faceskeleton as fs

    out = check_marks(r.key, marks, co, fs.triangles_of(faces))
    out["recipe"] = r.key
    out["ok"] = not out["warnings"]
    return A._py(out)


_RECIPE = {"type": "string", "description": "face_layout or rings_round (or the tool id recipe_face, recipe_rings_round)"}
_RUN = {"keep_going": {"type": "boolean", "description": "The recipe's own Keep Going: widen Blend Width and try several joins"}}

# --------------------------------------------------------------------------- live preview (recipes.show, live, move, close)
# The person's own Look First preview, opened with an agent's marks: the same operator a click opens, its ghost, card
# and draggable marks. The agent reads it and moves marks on request; Apply stays the person's (Enter), or the agent's
# recipes.close {keep: true} when the person says so, which keeps through tools.run (the same commit as headless).


def _window_view(context):
    """(window, 3D view area, its main region) of a live window, or NEEDS_WINDOW."""
    import bpy

    if bpy.app.background:
        raise ToolError("NEEDS_WINDOW", "The live preview needs a Blender window", "Headless: use recipes.preview for the card and view.pictures to see the marks")
    windows = ([context.window] if getattr(context, "window", None) is not None else []) + list(context.window_manager.windows)
    for w in windows:
        for area in w.screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                if region is not None:
                    return w, area, region
    raise ToolError("NEEDS_WINDOW", "No 3D view is open to draw the preview in", "Open a 3D view, or use recipes.preview and view.pictures")


def _open_session():
    """The open recipe preview's Session, or NOT_FOUND."""
    from . import tidylive
    from .triadq import recipes as TR

    s = tidylive.live["session"]
    if s is None or s.closed or not isinstance(s.trial, TR.Recipe):
        raise ToolError("NOT_FOUND", "No recipe preview is open", "Open one with recipes.show")
    return s


def _session_recipe(s):
    from . import faceflow

    t = next(t for t in faceflow.TOOLS if t.label == s.trial.name)
    return _recipe(t.idname)


def _marks_now(s) -> dict:
    """Where each mark is now (after the person's drags), as points on your original."""
    pts = s.trial.on_source(s.base, s.settings) if s.base is not None else {k: np.asarray(v) for k, v in setting_to_marks(s.settings.get("marks")).items()}
    return {k: [float(x) for x in p] for k, p in pts.items()}


def recipes_show(context, recipe, marks, settings=None, object=None):
    """Open the normal Look First preview with these marks placed: the person sees the ghost and the card and can drag any mark."""
    import bpy

    r = _recipe(recipe)
    text = _marks_setting(r, marks)
    window, area, region = _window_view(context)
    _gate(context, object)
    schema = A._schema_of(r.idname)
    given = A.check_settings([e for e in schema if e["name"] not in r.trial.picks], dict(settings or {}))
    op = getattr(bpy.ops.curiomesh, r.short)
    with context.temp_override(window=window, area=area, region=region):
        done = op("INVOKE_DEFAULT", **dict(given, marks=text))
    if "RUNNING_MODAL" not in done:
        raise ToolError("NOT_READY", f"{r.label} did not open: {', '.join(sorted(done))}", "Ask the person to press the button: the marks are kept on its Marks setting", {"returned": sorted(done)})
    return dict(recipes_live(context), opened=True)


def recipes_live(context, object=None):
    """The open preview: which recipe, where each mark is now, what it is doing, the card and why it would not keep."""
    from . import guided, tidylive

    A._object(object)
    s = _open_session()
    r = _session_recipe(s)
    working = s.work is not None or s.stale()
    card = A._info(s, len(guided.state["res"]["faces"])) if guided.state["res"] is not None else {}
    why = "" if working else tidylive.why_not_kept(s)
    return A._py({
        "recipe": r.key,
        "marks": _marks_now(s),
        "status": s.status,
        "waiting_for": s.waiting(),
        "working": working,
        "ready_to_keep": s.ready_to_keep(),
        "faces": card.get("faces"),
        "note": card.get("note", ""),
        "readout": card.get("readout", ""),
        "numbers": card.get("numbers", []),
        "problem": None if not why else {"reason": reason_code(why, s.proposal.reason if s.proposal is not None else ""), "message": why},
    })


def recipes_move(context, mark, to, object=None):
    """Move one mark of the open preview to a new point; the other marks stay where they are and it is worked out again."""
    A._object(object)
    s = _open_session()
    if mark not in s.trial.picks:
        raise ToolError("BAD_ARGS", f"no mark called {mark!r}", "recipes.live lists the marks", {"argument": "mark", "allowed": list(s.trial.picks)})
    now = _marks_now(s)
    now[mark] = _point(to, mark)
    s.set_line(marks=json.dumps(now), **{mark: -1})  # a dragged corner would win over the point: let it go
    return recipes_live(context)


def recipes_close(context, keep, object=None):
    """Close the open preview. keep false is Esc (nothing changes); keep true keeps it with the marks as they are now."""
    from . import tidylive

    A._object(object)
    s = _open_session()
    if not keep:
        tidylive.close("")
        return {"closed": True, "kept": False}
    r = _session_recipe(s)
    marks = _marks_now(s)
    known = {e["name"] for e in A._schema_of(r.idname)} - set(r.trial.picks) - {"marks"}
    settings = {k: v for k, v in s.settings.items() if k in known}
    tidylive.close("")
    return dict(recipes_apply(context, r.key, marks, settings), closed=True)


COMMANDS = {
    "recipes.list": A._cmd(recipes_list, "Each recipe (Face Layout, Rings Round): what it is for, its marks in order with the words a person is asked, and its settings."),
    "recipes.preview": A._cmd(recipes_preview, "Work out a recipe on marks and return the card as numbers: faces, poles per 100, look change, Most Detail Loss, would_keep, the problem with a stable reason (marks, build, fold, cross, long, look, worse, no_better) and the guard numbers. Nothing changes.", {"recipe": _RECIPE, "marks": _MARKS, "settings": _SETTINGS}, ["recipe", "marks"]),
    "recipes.apply": A._cmd(recipes_apply, "Keep a recipe on these marks: one History step. keep_going is the recipe's own Keep Going. A refused change keeps nothing.", {"recipe": _RECIPE, "marks": _MARKS, "settings": _SETTINGS, **_RUN}, ["recipe", "marks"], True),
    "recipes.again": A._cmd(recipes_again, "Build the kept marks again on the result as it is now, the kept join first. recipe may be left out when the last tool was a recipe.", {"recipe": _RECIPE, **_RUN}, edits=True),
    "recipes.kept": A._cmd(recipes_kept, "The marks (as [x, y, z]) and settings kept for each recipe."),
    "recipes.forget": A._cmd(recipes_forget, "Forget one recipe's kept marks, so Auto Fix stops placing it again. One History step: undo brings them back.", {"recipe": _RECIPE}, ["recipe"], True),
    "recipes.show": A._cmd(recipes_show, "Live window only: open the recipe's normal preview with these marks placed, so the person sees the new quads and the card and can drag any mark. Nothing is kept until they press Enter (or you call recipes.close keep true when they say so). Headless: NEEDS_WINDOW.", {"recipe": _RECIPE, "marks": _MARKS, "settings": _SETTINGS}, ["recipe", "marks"]),
    "recipes.live": A._cmd(recipes_live, "The open recipe preview: where each mark is now (after the person's drags), whether it is still working, the card's numbers and why it would not keep."),
    "recipes.move": A._cmd(recipes_move, "Move one mark of the open preview to [x, y, z]; the others stay. It is worked out again.", {"mark": {"type": "string"}, "to": {"type": "array", "items": {"type": "number"}}}, ["mark", "to"]),
    "recipes.close": A._cmd(recipes_close, "Close the open recipe preview. keep false is Esc. keep true keeps it with the marks as they are now: one History step, the same as recipes.apply.", {"keep": {"type": "boolean"}}, ["keep"], True),
    "recipes.check_marks": A._cmd(recipes_check_marks, "Measure marks without changing anything: distance of each to your original, and for Face Layout eye distance, mirror error, top-to-bottom order, mouth width and whether right is on the model's right. Returns numbers and plain warnings, each with the mark it is about.", {"recipe": _RECIPE, "marks": _MARKS}, ["recipe", "marks"]),
}
