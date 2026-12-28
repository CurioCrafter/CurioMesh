# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Time gamelod on a model and measure what each LOD lost, next to Blender's Decimate at the same triangle counts.

blender -b --factory-startup --python scripts/gamelod_bench.py -- IN --tris 20000,8000,2500 --quest 3400 --far 600 --engine NATIVE --out FOLDER [--texture COLOUR.jpg]

Run it once per --engine (NATIVE, DECIMATE): the peak memory is the whole process's. Writes FOLDER/<engine>.json and
FOLDER/<engine>_<level>.png (and source.png). Per level: seconds, triangles, points a game engine draws, shape error
both ways (share of the diagonal), outline error from 4 sides, texture error (the colour texture read through the
LOD's UVs against the source's, on a 1K copy), stretched and flipped UV triangles, normal error in degrees, open and
crowded edges.
"""

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "skills" / "curiomesh-retopo" / "scripts"))
import cm_agent as cm  # noqa: E402
import gamelod  # noqa: E402
import turbo  # noqa: E402

SAMPLES = 200_000


def peak_mb() -> float:
    if sys.platform != "win32":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")]

    c = Counters()
    c.cb = ctypes.sizeof(c)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(ctypes.windll.kernel32.GetCurrentProcess()), ctypes.byref(c), c.cb)
    return c.peak / 2**20


def tree_of(co, tris):
    return turbo.native().FaceLookup(np.ascontiguousarray(co.reshape(-1)), np.arange(0, 3 * len(tris) + 1, 3, dtype=np.int64), np.ascontiguousarray(tris.reshape(-1)))


def nearest(tree, points):
    at, face, away = tree.nearest(np.ascontiguousarray(points.reshape(-1)), turbo.native().StopFlag())
    return np.asarray(at).reshape(-1, 3), np.asarray(face), np.asarray(away)


def read_at(data, face, points, layer):
    """A layer of `data` at `points` on its faces `face`."""
    c = data["tris"][face]
    w = gamelod.bary_nearest(points, data["co"][c[:, 0]], data["co"][c[:, 1]], data["co"][c[:, 2]])
    return (data["layers"][layer][face] * w[:, :, None]).sum(axis=1)


def surface_samples(data, count, rng):
    tris = data["co"][data["tris"]]
    area = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    face = rng.choice(len(area), count, p=area / area.sum())
    r = np.sqrt(rng.random(count))
    s = rng.random(count)
    w = np.stack((1 - r, r * (1 - s), r * s), axis=1)
    return face, w, (tris[face] * w[:, :, None]).sum(axis=1)


def texture_small(image) -> np.ndarray:
    """The image as (1024, 1024, 3) at most, block averaged."""
    w, h = image.size
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[:, :, :3]
    k = max(1, w // 1024)
    return px[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))


def sample(texture, uv):
    h, w = texture.shape[:2]
    x = np.clip(np.floor((uv[:, 0] % 1.0) * w).astype(int), 0, w - 1)
    y = np.clip(np.floor((uv[:, 1] % 1.0) * h).astype(int), 0, h - 1)
    return texture[y, x]


def measure(src, src_tree, out, texture, uv_name, rng) -> dict:
    diag = float(np.linalg.norm(np.ptp(src["co"], axis=0)))
    m = {"triangles": len(out["tris"])}
    # shape, both ways
    face, w, points = surface_samples(out, SAMPLES, rng)
    at, src_face, away = nearest(src_tree, points)
    m["shape_out_to_src_mean"], m["shape_out_to_src_max"] = float(away.mean() / diag), float(away.max() / diag)
    _, _, back_points = surface_samples(src, SAMPLES, rng)
    _, _, back = nearest(tree_of(out["co"], out["tris"]), back_points)
    m["shape_src_to_out_mean"], m["shape_src_to_out_max"] = float(back.mean() / diag), float(back.max() / diag)
    # texture: the colour the LOD shows at a spot against the colour the source shows at the nearest spot
    if uv_name:
        uv_out = (out["layers"][uv_name][face] * w[:, :, None]).sum(axis=1)
        uv_src = read_at(src, src_face, at, uv_name)
        if texture is not None:
            d = np.abs(sample(texture, uv_out) - sample(texture, uv_src)).mean(axis=1) * 255.0
            m["texture_error_mean_255"], m["texture_wrong_pct"] = float(d.mean()), float((d > 32).mean() * 100)
        m["uv_off_px_4k_median"] = float(np.median(np.linalg.norm(uv_out - uv_src, axis=1)) * 4096)
        # stretch: texels per metre of each LOD triangle against the source face under its middle
        def density(d, f):
            p, t = d["co"][d["tris"][f]], d["layers"][uv_name][f]
            area3 = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            signed = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
            return np.sqrt(np.abs(signed) / np.maximum(area3, 1e-30)), np.sign(signed)

        every = np.arange(len(out["tris"]))
        _, under, _ = nearest(src_tree, out["co"][out["tris"]].mean(axis=1))
        (d_out, s_out), (d_src, s_src) = density(out, every), density(src, under)
        ratio = d_out / np.maximum(d_src, 1e-30)
        # the share of the surface whose texel size is over 4x off the mesh's median
        p = out["co"][out["tris"]]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        real = area > 1e-9
        per = d_out[real] ** 2
        middle = np.sort(per)[len(per) // 2] or 1e-12
        m["smear_share_pct"] = float(area[real][(per > middle * 16) | (per < middle / 16)].sum() / max(area[real].sum(), 1e-30) * 100)
        m["uv_stretched_pct"] = float(((ratio > 2) | (ratio < 0.5)).mean() * 100)
        m["uv_flipped_pct"] = float((s_out * s_src < 0).mean() * 100)
    # normals at the LOD's corners against the source's at the nearest spot
    corner = out["co"][out["tris"]].reshape(-1, 3)
    at, src_face, _ = nearest(src_tree, corner)
    want = read_at(src, src_face, at, "normal")
    have = out["layers"]["normal"].reshape(-1, 3)
    cos = (want * have).sum(axis=1) / np.maximum(np.linalg.norm(want, axis=1) * np.linalg.norm(have, axis=1), 1e-30)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    m["normal_error_deg_mean"], m["normal_error_deg_p95"] = float(angle.mean()), float(np.percentile(angle, 95))
    pairs = gamelod.edge_pairs(out["tris"], len(out["co"]))
    m["open_edges"], m["crowded_edges"] = pairs["open"], pairs["crowded"]
    # points a game engine draws: a point splits wherever its corners differ in UV or normal
    key = np.concatenate([out["tris"].reshape(-1, 1).astype(np.float64)] + [np.round(v.reshape(len(corner), -1), 4) for k, v in out["layers"].items() if k.split(":")[0] in ("uv", "normal")], axis=1)
    m["drawn_points"] = int(len(np.unique(key, axis=0)))
    return m


def stage(objects, show, centre, size, direction, path, flat: bool, pixels=(640, 480)):
    scene = bpy.context.scene
    for o in objects:
        o.hide_render = o is not show
    cam = scene.camera
    cam.data.ortho_scale = size * 1.15
    cam.location = centre + Vector(direction).normalized() * size * 5
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x, scene.render.resolution_y = pixels
    scene.display.shading.light = "FLAT" if flat else "STUDIO"
    scene.display.shading.color_type = "SINGLE" if flat else "TEXTURE"
    scene.display.shading.single_color = (1, 1, 1)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def mask(path) -> np.ndarray:
    image = bpy.data.images.load(str(path))
    px = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(px)
    bpy.data.images.remove(image)
    return px.reshape(-1, 4)[:, 0] > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--tris", required=True)
    ap.add_argument("--quest", type=float)
    ap.add_argument("--far", type=float)
    ap.add_argument("--engine", default="NATIVE", help="NATIVE, DECIMATE, or PLAIN (NATIVE with no seams or hard edges kept)")
    ap.add_argument("--close-gaps", action="store_true", help="let small gaps close, as Make LOD Set does (NATIVE)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--texture", default=None, help="the colour texture, when the file does not carry it")
    args = ap.parse_args(cm.script_args())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    started = time.perf_counter()
    src_obj = cm.load_mesh(args.input, "m")
    load = time.perf_counter() - started
    image = bpy.data.images.load(args.texture) if args.texture else next((n.image for mat in src_obj.data.materials if mat and mat.node_tree for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image and n.outputs[0].is_linked), None)
    if args.texture:  # one plain material that shows it
        mat = bpy.data.materials.new("bench")
        mat.use_nodes = True
        node = mat.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        mat.node_tree.nodes.active = node
        src_obj.data.materials.clear()
        src_obj.data.materials.append(mat)
    engine, keep = ("NATIVE", False) if args.engine == "PLAIN" else (args.engine, True)
    started = time.perf_counter()
    report = gamelod.make_lods(src_obj, [float(x) for x in args.tris.split(",")], quest=args.quest, far=args.far, engine=engine, keep_seams=keep, keep_sharp=keep, close_gaps="AUTO" if args.close_gaps else 0.0, progress=lambda a, b: print("GAMELOD", a, b, flush=True))
    wall = time.perf_counter() - started
    result = {"input": args.input, "engine": report["engine"], "load_seconds": round(load, 2), "lod_seconds": round(wall, 2), "seconds": report["seconds"], "peak_mb": round(peak_mb()), "notes": report["notes"],
              "source_triangles": report["source_triangles"], "working_triangles": report.get("working_triangles"), "kept_edges": report.get("kept_edges"), "levels": {}}  # fmt: skip
    src = gamelod._read(src_obj)
    src_tree = tree_of(src["co"], src["tris"])
    uv_name = next((k for k in src["layers"] if k.startswith("uv:")), None)
    texture = texture_small(image) if image is not None else None
    # pictures: 4 outlines for the outline error, one lit and textured for the sheet
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.world = bpy.data.worlds.new("black")
    scene.world.color = (0, 0, 0)
    scene.display.render_aa = "OFF"
    scene.view_settings.view_transform = "Standard"
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.type, cam.data.clip_end = "ORTHO", 1e6
    scene.collection.objects.link(cam)
    scene.camera = cam
    objects = [src_obj] + [level["object"] for level in report["levels"]]
    bpy.context.view_layer.update()  # the bounding box of a just-imported mesh is a frame behind
    corners = [src_obj.matrix_world @ Vector(c) for c in src_obj.bound_box]
    centre = sum(corners, Vector()) / 8
    size = max((a - b).length for a in corners for b in corners)
    sides = [(math.cos(math.radians(a)), math.sin(math.radians(a)), 0.27) for a in (30, 120, 210, 300)]
    outlines = {}
    for obj in objects:
        outlines[obj.name] = []
        for i, side in enumerate(sides):
            path = out_dir / f"_outline_{args.engine}_{obj.name}_{i}.png"
            stage(objects, obj, centre, size, side, path, True, (384, 384))
            outlines[obj.name].append(mask(path))
            path.unlink()
        stage(objects, obj, centre, size, (0.8, -1.0, 0.45), out_dir / ("source.png" if obj is src_obj else f"{args.engine}_{obj.name.split('_')[-1]}.png"), False)
    rng = np.random.default_rng(0)
    for level in report["levels"]:
        obj = level["object"]
        m = measure(src, src_tree, gamelod._read(obj), texture, uv_name, rng)
        m["outline_error_pct"] = float(np.mean([(a ^ b).sum() / max(a.sum(), 1) for a, b in zip(outlines[src_obj.name], outlines[obj.name])]) * 100)
        m["kept_edges"] = level["kept_edges"]
        m.update({k: level[k] for k in ("asked", "reached", "error", "seen_from", "maps", "seams", "reasons")})
        result["levels"][obj.name.split("_")[-1]] = m
    (out_dir / f"{args.engine}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("BENCH " + json.dumps(result))


if __name__ == "__main__":
    main()
