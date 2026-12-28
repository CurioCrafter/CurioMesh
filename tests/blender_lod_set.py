# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Run with (on the owner's PC only through bench/rough/lowblender.sh):
    blender --background --factory-startup --python tests/blender_lod_set.py

Make LOD Set on a made-up bumpy sheet with two materials, a texture cut in 256 tiles and an uneven scale: LOD0 in quads, the
others triangles at the size asked for, one plain dict per size, the texture kept where it fits and a new map where not
(Bake Detail is off); Stop halfway; and `gamelod.make_lods` on empty, one-triangle and broken meshes, by distance, and
without the native core. Exits 1 on any failure.
"""

import importlib
from pathlib import Path
import sys
import traceback
from unittest import mock

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent), str(REPO / "tests")]
addon = importlib.import_module(REPO.name)
addon.register()
guided, gamelod, turbo, seen = (importlib.import_module(f"{REPO.name}.{name}") for name in ("guided", "gamelod", "turbo", "triadq.seen"))
from test_gamelod import islands  # noqa: E402

FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def add(name, co, tris, uv=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(np.asarray(co).tolist(), [], np.asarray(tris).tolist())
    if uv is not None:
        mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sheet():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    co, tris, layers = islands(64, 4)
    obj = add("Sheet", co, tris, layers["uv:UVMap"])
    image = bpy.data.images.new("Paint", 256, 256)
    image.pixels.foreach_set(np.tile(np.array([0.8, 0.5, 0.2, 1.0], np.float32), 256 * 256))
    for name in ("Left", "Right"):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.links.new(node.outputs[0], next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
        obj.data.materials.append(mat)
    obj.data.polygons.foreach_set("material_index", (co[tris].mean(axis=1)[:, 0] > 0.5).astype(np.int32))
    obj.scale = (2.0, 2.0, 1.0)
    bpy.context.view_layer.update()
    for o in bpy.context.scene.objects:
        o.select_set(o is obj)
    bpy.context.view_layer.objects.active = obj
    return obj


def refused(words, *args, **kw):
    try:
        gamelod.make_lods(*args, **kw)
        ok(False, f"should refuse: {words}")
    except ValueError as exc:
        ok(words in str(exc), f"refused in words: {exc}")


try:
    gs = bpy.context.scene.curiomesh_guided
    guided.state["no_ask"] = True
    gs.bake_size = "512"
    gs.lod0_percent, gs.lod1_percent, gs.lod2_percent = 30.0, 20.0, 0.6
    op = bpy.ops.curiomesh.guided_make_lods
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    ok(not op.poll(), "nothing selected: the button is greyed out")

    src = sheet()
    ok(op() == {"FINISHED"}, "Make LOD Set starts")
    guided.finish_work(bpy.context)
    lods = [bpy.data.objects.get(f"Sheet_LOD{i}") for i in range(3)]
    ok(all(lods) and guided.state["lod"] is None and guided.state["work"] is None, f"three objects, nothing left running: {guided.state['message']}")
    sizes = guided.state["lod_sizes"]
    for size in sizes:
        print("SIZE", {k: v for k, v in size.items() if k != "gaps"}, "closed", size["gaps"]["closed"], flush=True)
    print("REPORT", guided.state["lod_report"], flush=True)
    counts = [len(o.data.loop_triangles) or (o.data.calc_loop_triangles() or len(o.data.loop_triangles)) for o in lods]
    ok(sum(len(p.vertices) == 4 for p in lods[0].data.polygons) > 0.5 * len(lods[0].data.polygons), "LOD0 is quads")
    want = [round(p / 100 * 8192) * 2 for p in (20.0, 0.6)]
    ok(all(abs(got - asked) <= max(2, 0.01 * asked) for got, asked in zip(counts[1:], want)), f"triangles {counts[1:]}, asked {want}")
    ok(len(sizes) == 3 and all({"name", "triangles", "asked", "reached", "error", "seen_from", "gaps", "maps", "reasons", "baked"} <= set(s) and "object" not in s for s in sizes), "one plain dict per size")
    ok(sizes[1]["error"]["worst"] < sizes[2]["error"]["worst"], "the smaller size is further off")
    ok([s["maps"]["choice"] for s in sizes[1:]] == ["KEEP", "NEW"], f"maps: {[s['maps']['choice'] for s in sizes[1:]]}")
    ok([m.name for m in lods[1].data.materials] == ["Left", "Right"] and len({p.material_index for p in lods[1].data.polygons}) == 2, "LOD1 keeps both materials")
    baked = [n.image for m in lods[2].data.materials for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]
    ok(any("BaseColor" in i.name for i in baked) and "Bake failed" not in guided.state["lod_report"], f"LOD2 has its own new map: {[i.name for i in baked]}")
    ok("You can see it closer than" in guided.state["lod_report"], "the report gives a distance")

    src = sheet()  # Stop while the smaller sizes are made
    op()
    for _ in range(100_000):
        work = guided.state["work"]
        if work is None or isinstance(work["runner"], guided.LodRun):
            break
        work["runner"].wait()
        guided._collect_work(bpy.context)
    ok(guided.state["work"] is not None and guided.progress_info() is not None, f"progress shows: {guided.progress_info()}")
    guided.state["work"]["runner"].step(0.01)
    bpy.ops.curiomesh.guided_stop_work()
    ok(guided.state["work"] is None and guided.state["lod"] is None and [o.name for o in bpy.data.objects if "_LOD" in o.name] == ["Sheet_LOD0"], f"Stop leaves the finished size only: {[o.name for o in bpy.data.objects]}")

    refused("is not a mesh object", None, [100])
    refused("no faces", add("Empty", np.zeros((0, 3)), np.zeros((0, 3), int)), [100])
    refused("above 0", src, [0])
    refused("above 0", src, [float("nan")])
    refused("above 0", src, [gamelod.Within(0.0)])
    one = gamelod.make_lods(add("One", np.eye(3), [[0, 1, 2]]), [5])["levels"][0]
    ok(one["triangles"] == 1 and one["error"]["max"] < 1e-6, "one triangle")
    co, tris, _ = islands(16, 4)
    broken = add("Broken", co, tris)
    broken.data.vertices[40].co.x = float("nan")
    report = gamelod.make_lods(broken, [100], keep_seams=False)
    ok(report["levels"][0]["triangles"] <= 102 and any("not at a real position" in n for n in report["notes"]), f"a point that is nowhere: {report['notes']}")
    above = gamelod.make_lods(src, [10**6])["levels"][0]
    ok(above["triangles"] == 8192 and not above["reached"] and above["maps"]["choice"] == "KEEP", f"above the source: {above['reasons']}")

    error = seen.allowed(8.0)
    near = gamelod.make_lods(src, [gamelod.Within(error)], names=["near"])["levels"][0]
    ok(near["reached"] and near["error"]["worst"] <= error and near["seen_from"] <= 8.0 and near["triangles"] < 8192, f"from 8 m: {gamelod.size_words(near)}")
    flat = gamelod.make_lods(src, [1000], names=["one_x"])["levels"][0]
    src.scale = (4.0, 4.0, 2.0)
    bpy.context.view_layer.update()
    twice = gamelod.make_lods(src, [1000], names=["two_x"])["levels"][0]
    ok(abs(twice["error"]["worst"] / flat["error"]["worst"] - 2.0) < 0.05, "twice the scale, twice the error")

    with mock.patch.object(turbo, "native", lambda: None):  # the Blender-site build
        report = gamelod.make_lods(sheet(), [2000], names=["site"])
        size = report["levels"][0]
        ok(report["engine"] == "DECIMATE" and size["reached"] and size["error"]["worst"] > 0 and size["maps"]["choice"] in {"KEEP", "NEW"}, f"without the core: {gamelod.size_words(size)}, {size['maps']}")
        refused("needs the native core", bpy.data.objects["Sheet"], [gamelod.Within(0.01)])
    before = set(bpy.data.objects.keys())
    steps = gamelod.lod_steps(bpy.data.objects["Sheet"], [500], stopped=lambda: True)
    ok(gamelod.sliced.finish(steps) is None and set(bpy.data.objects.keys()) == before, "stopped: nothing left behind")
except Exception:
    traceback.print_exc()
    FAILS.append("crashed")
print(f"{len(FAILS)} failed" if FAILS else "ALL OK", flush=True)
sys.stdout.flush()
importlib.import_module("os")._exit(1 if FAILS else 0)
