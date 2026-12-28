# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Run with (on the owner's PC only through bench/rough/lowblender.sh):
    blender --background --factory-startup --python tests/blender_game_bake.py

The game-ready bake fixes of 1.1: a multi-mesh glTF loads as one mesh (cm_agent.load_mesh); a metal source bakes its
base colour (not black), roughness and metallic, and its material is left as it was; a normal-only bake on a mesh whose
colour textures belong to old UVs bakes the colour too. Exits 1 on any failure.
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
sys.path.insert(0, str(REPO / "skills" / "curiomesh-retopo" / "scripts"))
addon = importlib.import_module(REPO.name)
addon.register()
textures = importlib.import_module(REPO.name + ".textures")
import cm_agent  # noqa: E402

FAILS = []


def ok(cond, what):
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def sphere(name, sub, noise=0.0):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=sub, radius=1.0)
    obj = bpy.context.active_object
    obj.name = obj.data.name = name
    if noise:
        rng = np.random.default_rng(1)
        co = np.empty(len(obj.data.vertices) * 3)
        obj.data.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        co *= (1 + noise * rng.standard_normal(len(co)))[:, None]
        obj.data.vertices.foreach_set("co", co.ravel())
    return obj


def mean(image):
    px = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    lit = px[:, :3].max(1) > 0.01  # texels the bake wrote (the rest is the black page)
    return px[lit, :3].mean(0) if lit.any() else np.zeros(3)


try:
    # 1. multi-mesh glTF -> one mesh, no crash on the meshes the join removed
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    a, b = sphere("A", 1), sphere("B", 1)
    b.location.x = 3
    bpy.ops.object.empty_add()
    path = str(Path(tempfile.mkdtemp()) / "two.glb")
    bpy.ops.export_scene.gltf(filepath=path)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    obj = cm_agent.load_mesh(path, "Two")
    ok(obj.name == "Two" and [o.type for o in bpy.data.objects] == ["MESH"], "multi-mesh glTF loads as one mesh")
    bpy.data.objects.remove(obj)

    # 2. metal source: colour, roughness and metallic all baked; the source material untouched
    src = sphere("Src", 5, noise=0.01)
    mat = bpy.data.materials.new("Metal")
    mat.use_nodes = True
    p = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (0.8, 0.1, 0.1, 1)
    p.inputs["Metallic"].default_value = 1.0
    p.inputs["Roughness"].default_value = 0.3
    src.data.materials.append(mat)
    low = sphere("Low", 2)
    images = textures.bake_detail(src, low, with_color=True, resolution=256, cage=0.08, new_uvs=True)
    names = [i.name for i in images]
    ok(len(images) == 4 and names[2].endswith("Roughness") and names[3].endswith("Metallic"), f"normal, colour, roughness, metallic baked: {names}")
    col = mean(images[1])
    ok(abs(col[0] - 0.906) < 0.03 and abs(col[1] - 0.349) < 0.03, f"metal keeps its base colour (0.8, 0.1, 0.1 linear = 0.906, 0.349 sRGB), not black: {col.round(3)}")
    ok(abs(mean(images[2])[0] - 0.3) < 0.05, f"roughness read: {mean(images[2]).round(3)}")
    ok(mean(images[3])[0] > 0.9, f"metallic read: {mean(images[3]).round(3)}")
    ok(p.inputs["Emission Strength"].default_value == 0.0 and not p.inputs["Emission Color"].is_linked, "source material put back")
    baked = low.data.materials[0]
    q = next(n for n in baked.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    ok(q.inputs["Metallic"].is_linked and q.inputs["Roughness"].is_linked, "baked material uses roughness and metallic maps")
    ok(q.inputs["Base Color"].links[0].from_node == baked.node_tree.nodes.active, "the texture view shows the colour, not the normal map")

    # 3. normal only, but the mesh's colour texture belongs to its old UVs: the colour is baked too
    low2 = sphere("Low2", 2)
    low2.data.uv_layers.new(name="Old")
    tmat = bpy.data.materials.new("Painted")
    tmat.use_nodes = True
    tex = tmat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.new("paint", 8, 8)
    tmat.node_tree.links.new(tex.outputs["Color"], next(n for n in tmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    low2.data.materials.append(tmat)
    images = textures.bake_detail(src, low2, with_color=False, resolution=256, cage=0.08, new_uvs=True)
    ok(any(i.name.endswith("BaseColor") for i in images), f"old colour textures are rebaked on new UVs: {[i.name for i in images]}")
    ok(len(low2.data.uv_layers) == 1, "one UV map left for the engine")
except Exception:
    traceback.print_exc()
    FAILS.append("exception")

print("FAILS:", FAILS, flush=True)
sys.exit(1 if FAILS else 0)
