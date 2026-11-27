# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The live recipe commands in a real Blender window, driven from a timer as the mailbox drives them: recipes.show
opens Rings Round's own preview with an agent's marks, recipes.live reads it, recipes.move moves a mark, recipes.close
keep false is Esc, keep true keeps it (one step), then Blender's own Ctrl+Z and Ctrl+Shift+Z.

    blender --factory-startup --python tests/blender_agent_recipes_live.py -- [--addon <add-on folder>]

Needs a window (no --background). On the owner's PC only through bench/rough/lowblender_window.sh. Quits by itself;
the exit code is 1 on any failure.
"""

import importlib
import os
import sys
import time

import bpy
import numpy as np

ARGV = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
ADDON = os.path.abspath(ARGV[ARGV.index("--addon") + 1] if "--addon" in ARGV else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(ADDON))
pkg = importlib.import_module(os.path.basename(ADDON))
pkg.register()
guided, H = pkg.guided, pkg.history
agentcmd = importlib.import_module(pkg.__name__ + ".agentcmd")
agentcmd.commands(reload=True)
FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def run(name, **args):
    r = agentcmd.run(name, args, bpy.context)
    print(f"INFO {name}: {'ok' if r['ok'] else r['error']['code'] + ' ' + r['error']['message']} step {r['step']}", flush=True)
    return r


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


CENTRE = unit([0.2, -1.0, 0.3])
SIDE = unit(np.cross(CENTRE, [0.0, 0.0, 1.0]))
MARKS = {"centre": CENTRE.tolist(), "reach": unit(CENTRE + SIDE * 0.4).tolist()}
MOVED = unit(CENTRE + SIDE * 0.3).tolist()


def faces_n():
    return len(guided.state["res"]["faces"])


def wait_live(limit=120.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        r = agentcmd.run("recipes.live", {}, bpy.context)
        if not r["ok"] or not r["result"]["working"]:
            return r
        yield
    return agentcmd.run("recipes.live", {}, bpy.context)


def window_op(op):
    w = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=w):
        op()


def script():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
    src = bpy.context.object
    gs = bpy.context.scene.curiomesh_guided
    gs.scope, gs.auto_update = "AUTO", False
    bpy.ops.curiomesh.guided_auto_start()
    while guided.state["work"] is not None:
        work = guided.state["work"]
        while work["runner"].busy:
            work["runner"].step(0.05)
            yield
        guided._collect_work(bpy.context)
        if guided.state["work"] is work:
            break
    t0 = time.time()  # in a window Auto's later work (other sizes, the issue check) runs on timers: wait for it, as job.wait does
    while (guided.progress_info("AUTO") is not None or pkg.tidylive.busy()) and time.time() - t0 < 600:
        yield
    print(f"INFO waited {time.time() - t0:.0f} s for Auto's timers", flush=True)
    ok(guided.state["res"] is not None and src is not None, f"Auto made a result: {faces_n()} faces")
    H.steps.clear()
    H.settings()["step"] = 0
    window_op(lambda: bpy.ops.ed.undo_push(message="test start"))
    faces0, step0 = faces_n(), H.current()

    sh = run("recipes.show", recipe="rings_round", marks=MARKS)
    ok(sh["ok"] and sh["result"]["opened"], "recipes.show opened the preview from a timer")
    if not sh["ok"]:
        return
    live = yield from wait_live()
    ok(live["ok"] and set(live["result"]["marks"]) == {"centre", "reach"} and live["step"] == step0, f"recipes.live: marks placed, card {live['result'].get('readout') if live['ok'] else live}")
    mv = run("recipes.move", mark="reach", to=MOVED)
    ok(mv["ok"], "recipes.move")
    live = yield from wait_live()
    got = np.asarray(live["result"]["marks"]["reach"]) if live["ok"] else np.zeros(3)
    ok(live["ok"] and np.linalg.norm(got - MOVED) < 0.05 and np.linalg.norm(np.asarray(live["result"]["marks"]["centre"]) - CENTRE) < 0.05, f"recipes.live after the move: reach {got.round(3).tolist()}, centre stayed")
    print(f"INFO card after the move: {live['result'].get('readout')} problem {live['result'].get('problem')}", flush=True)
    es = run("recipes.close", keep=False)
    yield
    ok(es["ok"] and faces_n() == faces0 and H.current() == step0 and agentcmd.run("recipes.live", {}, bpy.context)["error"]["code"] == "NOT_FOUND", "recipes.close keep false: nothing changed, preview gone")

    run("recipes.show", recipe="rings_round", marks=MARKS)
    yield from wait_live()
    kept = run("recipes.close", keep=True, allow_worse=True)
    faces1 = faces_n()
    ok(kept["ok"] and H.current() == step0 + 1, f"recipes.close keep true: step {step0} -> {H.current()}, faces {faces0} -> {faces1}")
    yield
    window_op(bpy.ops.ed.undo)
    yield
    ok(faces_n() == faces0 and H.current() == step0 and not run("recipes.kept")["result"]["kept"], f"Ctrl+Z: faces {faces_n()}, kept marks gone")
    window_op(bpy.ops.ed.redo)
    yield
    ok(faces_n() == faces1 and H.current() == step0 + 1 and "rings_round" in run("recipes.kept")["result"]["kept"], f"Ctrl+Shift+Z: faces {faces_n()}, kept marks back")


GEN = script()
T0 = time.time()


def tick():
    try:
        next(GEN)
        if time.time() - T0 < 900:
            return 0.05
        ok(False, "the live test ran past 15 minutes")
    except StopIteration:
        pass
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        ok(False, f"error: {exc!r}")
    print("FAILED: " + "; ".join(FAILS) if FAILS else "ALL PASSED", flush=True)
    os._exit(1 if FAILS else 0)


bpy.app.timers.register(tick, first_interval=1.0)
