# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""gamelod.make_lods in background Blender: every channel a game mesh carries comes out on every LOD.

    blender -b --factory-startup --python tests/blender_gamelod.py

The mesh is a subdivided monkey with a UV map, a second UV layer of flat ids (one per side), a corner colour layer, a
point colour layer, two vertex groups and custom normals. Checks: sizes, names, layers and their kinds, ids never
blended, colours and weights in range and near the source's, the source untouched, plain errors for bad input, the
Decimate engine, Close Small Gaps, and the same result twice. Exits 1 on any failure.
"""

import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gamelod  # noqa: E402
import turbo  # noqa: E402

FAILS = []


def check(ok, words):
    print(("ok   " if ok else "FAIL ") + words, flush=True)
    if not ok:
        FAILS.append(words)


def monkey():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_monkey_add()
    obj = bpy.context.object
    mod = obj.modifiers.new("s", "SUBSURF")
    mod.levels = 3
    bpy.ops.object.modifier_apply(modifier="s")
    bpy.ops.object.shade_smooth()
    mesh = obj.data
    n = len(mesh.loops)
    vertex = np.empty(n, np.int32)
    mesh.loops.foreach_get("vertex_index", vertex)
    co = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    ids = mesh.uv_layers.new(name="ids")
    middle = np.array([p.center[0] for p in mesh.polygons])  # one id per face, as limb ids are
    ids.data.foreach_set("uv", np.stack((np.where(np.repeat(middle, 4) > 0, 0.75, 0.25), np.full(n, 0.5)), axis=1).astype(np.float32).ravel())
    wind = mesh.color_attributes.new("wind", "BYTE_COLOR", "CORNER")
    wind.data.foreach_set("color", np.stack((np.clip(co[vertex, 2] * 0.5 + 0.5, 0, 1), np.zeros(n), np.ones(n), np.ones(n)), axis=1).astype(np.float32).ravel())
    tint = mesh.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
    tint.data.foreach_set("color", np.stack((np.clip(co[:, 1] * 0.5 + 0.5, 0, 1), np.ones(len(co)), np.zeros(len(co)), np.ones(len(co))), axis=1).astype(np.float32).ravel())
    up, down = obj.vertex_groups.new(name="up"), obj.vertex_groups.new(name="down")
    for i, z in enumerate(co[:, 2].tolist()):
        w = min(max(z * 0.5 + 0.5, 0.0), 1.0)
        up.add([i], w, "REPLACE")
        down.add([i], 1.0 - w, "REPLACE")
    if hasattr(mesh, "calc_normals_split"):  # before Blender 4.1, where corner_normals can be there but empty
        mesh.calc_normals_split()
    normals = np.empty(n * 3, np.float32)
    (mesh.corner_normals if hasattr(mesh, "corner_normals") else mesh.loops).foreach_get("vector" if hasattr(mesh, "corner_normals") else "normal", normals)
    mesh.normals_split_custom_set(normals.reshape(-1, 3).tolist())
    return obj


def main():
    obj = monkey()
    before = (len(obj.data.vertices), len(obj.data.polygons))
    report = gamelod.make_lods(obj, [0.5, 4000], quest=1500, far=300)
    levels = report["levels"]
    check([lv["name"] for lv in levels] == ["Suzanne_LOD0", "Suzanne_LOD1", "Suzanne_Quest", "Suzanne_Far"], "names: _LOD0, _LOD1, _Quest, _Far")
    check(all(abs(lv["triangles"] - lv["asked"]) <= 2 for lv in levels), f"sizes as asked: {[lv['triangles'] for lv in levels]}")
    check((len(obj.data.vertices), len(obj.data.polygons)) == before, "the source is untouched")
    check(report["engine"] == ("NATIVE" if turbo.native() is not None else "DECIMATE"), f"engine {report['engine']}")
    src = gamelod._read(obj)
    for lv in levels:
        out, mesh = lv["object"], lv["object"].data
        tag = out.name
        check([u.name for u in mesh.uv_layers] == [u.name for u in obj.data.uv_layers], f"{tag}: both UV layers, same names and order")
        check([(c.name, c.data_type, c.domain) for c in mesh.color_attributes] == [(c.name, c.data_type, c.domain) for c in obj.data.color_attributes], f"{tag}: colour layers keep name, type and domain")
        check([g.name for g in out.vertex_groups] == ["up", "down"], f"{tag}: vertex groups")
        check(mesh.has_custom_normals == (lv["triangles"] >= 0.5 * report["source_triangles"]), f"{tag}: the source's normals only where the LOD is fine enough for them")
        check(len(mesh.materials) == len(obj.data.materials), f"{tag}: materials")
        data = gamelod._read(out)
        ids = data["layers"]["uv:ids"][..., 0]
        check(bool(np.isin(np.round(ids, 6), (0.25, 0.75)).all()), f"{tag}: ids are 0.25 or 0.75, never between")
        uv = data["layers"]["uv:UVMap"]
        check(bool((uv >= -0.05).all() and (uv <= 1.05).all()), f"{tag}: UVs in or just beside the square")
        weights = data["layers"]["weights"]
        check(bool(np.abs(weights.sum(axis=2) - 1.0).max() < 0.02), f"{tag}: weights still add up to 1")
        z = data["co"][data["tris"]][..., 2]
        check(bool(np.abs(weights[..., 0] - np.clip(z * 0.5 + 0.5, 0, 1)).max() < 0.08), f"{tag}: weights follow the surface")
        check(bool(np.abs(data["layers"]["col:wind"][..., 0] - np.clip(z * 0.5 + 0.5, 0, 1)).max() < 0.1), f"{tag}: corner colours follow the surface")
        pairs = gamelod.edge_pairs(data["tris"], len(data["co"]))
        check(pairs["crowded"] == 0, f"{tag}: no edge with three faces")
    if turbo.native() is not None:
        again = gamelod.make_lods(obj, [0.5, 4000], quest=1500, far=300, names=["a", "b", "c", "d"])
        same = all(np.array_equal(gamelod._read(x["object"])["co"], gamelod._read(y["object"])["co"]) for x, y in zip(levels, again["levels"]))
        check(same, "the same in, the same out")
        check(src["layers"].keys() == gamelod._read(levels[0]["object"])["layers"].keys(), "every source layer is on the LOD")
    dec = gamelod.make_lods(obj, [4000, 1000], engine="DECIMATE", names=["dec0", "dec1"])
    check([abs(lv["triangles"] - lv["asked"]) <= 2 for lv in dec["levels"]] == [True, True] and len(dec["levels"][0]["object"].data.uv_layers) == 2, "Decimate engine: sizes and UV layers")
    check("CurioMeshLOD_welded" not in bpy.data.objects, "Decimate engine leaves no helper object")
    for bad, kw in (((obj, []), {}), ((obj, [0]), {}), (("nothing here", [100]), {}), ((obj, [100]), {"engine": "FAST"}), ((obj, [100, 50]), {"names": ["one"]})):
        try:
            gamelod.make_lods(*bad, **kw)
            check(False, f"bad input {bad[1]} {kw} should raise")
        except ValueError as exc:
            check(str(exc).startswith("gamelod: "), f"plain error: {exc}")
    big = gamelod.make_lods(obj, [10**7], names=["whole"])
    check(big["levels"][0]["triangles"] == big["source_triangles"] and any("as it is" in n for n in big["notes"]), "a size above the mesh gives the mesh, and says so")
    if turbo.closes_gaps():
        from test_close_gaps import TINY, plate

        points, tris = plate(TINY)  # 36 tunnels 1/24 wide, in an object at twice the size
        mesh = bpy.data.meshes.new("plate")
        mesh.from_pydata(points.tolist(), [], tris.tolist())
        holes = bpy.data.objects.new("plate", mesh)
        bpy.context.collection.objects.link(holes)
        holes.scale = (2, 2, 2)
        bpy.context.view_layer.update()
        for close, name, some in ((0, "open", False), ("AUTO", "auto", True), (0.02, "narrow", False), (0.2, "wide", True)):
            lv = gamelod.make_lods(holes, [200], keep_sharp=False, close_gaps=close, names=[name])["levels"][0]
            gaps = lv["gaps"]
            check((lv["triangles"] <= 200) == some and (gaps["closed"] > 0) == some and len(gaps["at"]) == gaps["closed"], f"close_gaps={close}: {lv['triangles']} triangles, {gaps['closed']} closed, widest {gaps['widest']:.3f}")
        try:
            gamelod.make_lods(holes, [200], close_gaps=-1)
            check(False, "close_gaps=-1 should raise")
        except ValueError as exc:
            check(str(exc).startswith("gamelod: "), f"plain error: {exc}")
    print(f"{len(FAILS)} failed" if FAILS else "ALL OK", flush=True)
    sys.exit(1 if FAILS else 0)


main()
