# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Run with (on the owner's PC only through bench/rough/lowblender.sh):
    blender --background --factory-startup --python tests/blender_game_ready.py

Make Game-Ready Asset on a made-up noised, coloured sphere at bake size 512: the button's greyed-out cases, Apply (three
LODs, UVs, maps, .glb, two check pictures, face budget kept), Ctrl+Z and Ctrl+Shift+Z, Stop during the search and Stop
mid-bake (no objects, no files). Exits 1 on any failure.
"""

import importlib
from pathlib import Path
import sys
import tempfile
import traceback

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
addon.register()
guided = importlib.import_module(REPO.name + ".guided")
game_ready = importlib.import_module(REPO.name + ".game_ready")
sliced = importlib.import_module(REPO.name + ".sliced")

FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def lods():
    return sorted(o.name for o in bpy.data.objects if "curiomesh_lod" in o)


def make_source():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1.0)
    obj = bpy.context.active_object
    obj.name = obj.data.name = "Rock"
    rng = np.random.default_rng(1)
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) * (1 + 0.03 * rng.standard_normal((len(co) // 3, 1)))
    obj.data.vertices.foreach_set("co", co.ravel())
    mat = bpy.data.materials.new("Red")
    mat.use_nodes = True
    next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.8, 0.1, 0.1, 1)
    obj.data.materials.append(mat)
    for o in bpy.context.scene.objects:
        o.select_set(o is obj)
    bpy.context.view_layer.objects.active = obj
    return obj


def drive(steps, on_step=None):
    """Run a step generator the way SlicedOp would, with a Job that Stop can end."""
    sliced.JOB = sliced.Job("test")
    try:
        while True:
            try:
                next(steps)
            except StopIteration as end:
                return end.value
            if on_step is not None:
                on_step(sliced.JOB)
    finally:
        sliced.JOB = None


try:
    gs = bpy.context.scene.curiomesh_guided
    gs.lod0_percent, gs.lod1_percent, gs.lod2_percent = 90.0, 45.0, 22.0
    gs.bake_size = "512"
    gs.auto_profile = "GAME"
    gs.game_faces = 400
    guided.state["no_ask"] = True
    op = bpy.ops.curiomesh.game_ready

    # greyed out: nothing selected, a mesh with no faces
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    ok(not op.poll(), "nothing selected: the button is greyed out")
    empty = bpy.data.objects.new("Empty", bpy.data.meshes.new("Empty"))
    bpy.context.scene.collection.objects.link(empty)
    bpy.context.view_layer.objects.active = empty
    ok(not op.poll(), "a mesh with no faces: the button is greyed out")
    bpy.data.objects.remove(empty)

    # Apply
    src = make_source()
    faces = len(src.data.polygons)
    bpy.ops.ed.undo_push(message="start")  # background Blender starts with undo off
    out = Path(tempfile.mkdtemp())
    result = op(filepath=str(out / "rock.glb"), engine="GODOT", bake_color=True)
    ok(result == {"FINISHED"}, f"Apply finished: {result}")
    ok(lods() == ["Rock_LOD0", "Rock_LOD1", "Rock_LOD2"], f"three LOD objects: {lods()}")
    lod0 = bpy.data.objects.get("Rock_LOD0")
    images = [n.image.name for m in lod0.data.materials if m for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image] if lod0 else []
    ok(lod0 is not None and len(lod0.data.uv_layers) >= 1, "LOD0 has a UV layer")
    ok(any("Normal" in i for i in images) and any("BaseColor" in i for i in images), f"LOD0 has a normal map and a colour map: {images}")
    ok(lod0 is not None and len(lod0.data.polygons) <= 400 * 1.25, f"LOD0 held to the face budget (400 asked, {len(lod0.data.polygons) if lod0 else None} made, source {faces})")
    ok((out / "rock.glb").exists() and (out / "rock_check.png").exists() and (out / "rock_check_close.png").exists(), f"files written: {sorted(p.name for p in out.iterdir())}")
    ok(guided.state["game_ready"] is None and gs.bake_detail == "OFF" and guided.state["lod"] is None, "chain state put back (bake setting, state)")
    ok(guided.state["game_ready_done"] is not None and len(guided.state["game_ready_done"]["pictures"]) == 2, "the panel has the done line and two pictures")
    ok("Game-ready" in guided.state["applied"], guided.state["applied"][:140])
    ok(not [s for s in bpy.data.scenes if s.name.startswith("CurioMesh_Check")], "the temporary check scene is gone")
    # the file opens with its textures
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(out / "rock.glb"))
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    ok(len(new) == 3 and all(any(n.type == "TEX_IMAGE" and n.image for m in o.data.materials if m for n in m.node_tree.nodes) for o in new), f"the .glb opens with 3 meshes and their textures ({len(new)})")
    for o in new:
        bpy.data.objects.remove(o)

    # Ctrl+Z, Ctrl+Shift+Z: undo needs a window in the context, and a background Blender has one that is never drawn
    window = bpy.context.window_manager.windows[0] if len(bpy.context.window_manager.windows) else None
    if window is None:
        print("INFO no window in this background Blender for undo; see blender_game_ready_window.py", flush=True)
    else:
        with bpy.context.temp_override(window=window):
            for o in [o for o in bpy.data.objects if "curiomesh_lod" in o]:
                bpy.data.objects.remove(o)
            bpy.ops.mesh.primitive_cube_add()  # older work, which undo must not touch
            bpy.context.active_object.name = "Older"
            src = bpy.data.objects["Rock"]
            for o in bpy.context.scene.objects:
                o.select_set(o is src)
            bpy.context.view_layer.objects.active = src
            bpy.ops.ed.undo_push(message="older work")
            before = {o.name: len(o.data.vertices) for o in bpy.data.objects}
            settings = (gs.auto_profile, gs.game_faces, gs.bake_size, gs.bake_detail)
            ok(op("EXEC_DEFAULT", True, filepath=str(out / "rock.glb"), engine="GODOT", bake_color=True) == {"FINISHED"}, "made again, as one undo step")
            ok(lods() == ["Rock_LOD0", "Rock_LOD1", "Rock_LOD2"], f"three LOD objects: {lods()}")
            bpy.ops.ed.undo()
            after = {o.name: len(o.data.vertices) for o in bpy.data.objects}
            ok(after == before, f"one Ctrl+Z removes the new objects and nothing older: {after}")
            gs = bpy.context.scene.curiomesh_guided  # undo rebuilds the scene
            ok((gs.auto_profile, gs.game_faces, gs.bake_size, gs.bake_detail) == settings, "...and the settings are as before the button")
            ok((out / "rock.glb").exists(), "the files stay")
            bpy.ops.ed.redo()
            ok(lods() == ["Rock_LOD0", "Rock_LOD1", "Rock_LOD2"], f"one Ctrl+Shift+Z brings them back: {lods()}")
            maps = [n.image for m in bpy.data.objects["Rock_LOD0"].data.materials for n in m.node_tree.nodes if n.type == "TEX_IMAGE"]
            ok(maps and all(i is not None and i.packed_file is not None for i in maps), "...with their baked maps")
            gs = bpy.context.scene.curiomesh_guided

    # Stop during the search: nothing made, nothing written
    src = make_source()
    out2 = Path(tempfile.mkdtemp())
    res = {}
    drive(game_ready.chain_steps(bpy.context, "GODOT", str(out2 / "a.glb"), True, result=res), lambda job: job.stop() if job.stage.startswith("1 of 5") else None)
    ok(res["stopped"] and not res["ok"] and lods() == [] and not list(out2.iterdir()), f"Stop during the search: nothing made, nothing written ({res['message']})")
    ok(guided.state["game_ready"] is None and guided.state["lod"] is None and guided.state["work"] is None and gs.bake_detail == "OFF", "...and the state is clean")

    # Stop mid-bake: after the normal map, before the colour map of the first LOD (a pass itself can't be cut short)
    src = make_source()
    out3 = Path(tempfile.mkdtemp())
    res = {}
    seen = []
    drive(game_ready.chain_steps(bpy.context, "GODOT", str(out3 / "b.glb"), True, result=res), lambda job: (seen.append(job.stage), job.stop() if "Baking the BaseColor" in job.stage else None))
    ok(any(s.startswith("3 of 5 Baking") for s in seen), f"the readout said where it was: {sorted({s[:44] for s in seen})[:6]}")
    ok(res["stopped"] and not res["ok"] and lods() == [] and not list(out3.iterdir()), f"Stop mid-bake: no LOD objects, no files ({res['message']})")
    ok(src.name in bpy.data.objects and len(src.data.polygons) == faces, "your original is untouched")
except Exception:
    traceback.print_exc()
    FAILS.append("exception")

print("FAILS:", FAILS, flush=True)
sys.exit(1 if FAILS else 0)
