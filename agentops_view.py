# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
# main-only: agent tools (not in the extensions.blender.org build)
"""Agent commands that let an agent see the mesh and measure a spot (plan v13, A4).

`view.pictures` writes grey PNG pictures of the original and/or the result, drawn with the same function the add-on's own
checks use (`autoretopo.pictures`: the native core when it is there, rays otherwise), looking from any side. `view.points`
turns a pixel of such a picture into a 3D point, `view.pixel` does the reverse, so an agent can place marks from a picture
and check where they land. `result.measure` reads the numbers of a region of the result. Nothing here edits the scene.

COMMANDS = {name: {"fn": f(context, **args), "args": json-schema, "help": str, "edits": bool}}, as `agentcmd` reads it.
No bpy at import: the plain functions (PNG writer, directions, pixel and point maths, dots and lines, region choice) are unit
tested outside Blender; the commands import the add-on modules when they run.
"""

from __future__ import annotations

import importlib
import math
import struct
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

try:
    from .agentcmd import AgentError as ToolError
except ImportError:  # the unit tests import this module on its own
    from agentcmd import AgentError as ToolError

DEFAULT_PIXELS = 512
MIN_PIXELS = 16
KEEP_VIEWS = 12  # pictures kept at once; the oldest go first (a picture set can be large, so this guards memory)
FRAME_PAD = 1.05  # the frame is the original's bounding sphere times this
BACKGROUND = (245, 245, 245)
WIRE = (15, 15, 15)
LIGHT = np.array([-0.35, 0.45, 1.0]) / np.linalg.norm([-0.35, 0.45, 1.0])  # in the picture: from the upper left, in front
COLOURS = (("red", (230, 30, 30)), ("green", (20, 190, 60)), ("blue", (40, 80, 240)), ("yellow", (245, 215, 20)), ("magenta", (220, 40, 200)), ("cyan", (20, 200, 220)), ("orange", (250, 130, 20)), ("purple", (130, 60, 200)))

# Camera sides: the direction from the model's middle to where the camera stands.
NAMES = {"front": (0.0, -1.0, 0.0), "back": (0.0, 1.0, 0.0), "right": (1.0, 0.0, 0.0), "left": (-1.0, 0.0, 0.0), "top": (0.0, 0.0, 1.0), "bottom": (0.0, 0.0, -1.0)}


def _mod(name):
    return importlib.import_module("." + name, __package__) if __package__ else importlib.import_module(name)


def _tools():
    t = _mod("agentops_tools")
    return t._need, t._object


def _bad(message, argument, hint=""):
    return ToolError("BAD_ARGS", message, hint, {"argument": argument})


# --------------------------------------------------------------------------- plain helpers (no bpy)


def write_png(path, rgb) -> None:
    """A small PNG writer: `rgb` is height x width x 3 of 0..255; 8 bits, no filter."""
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = a.shape
    raw = np.concatenate((np.zeros((h, 1), np.uint8), a.reshape(h, w * 3)), axis=1).tobytes()

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    blob = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    Path(path).write_bytes(blob)


def direction(toward) -> tuple[np.ndarray, str]:
    """(unit vector from the model to the camera, its name or "custom") for a side name or [x, y, z]."""
    if isinstance(toward, str):
        if toward not in NAMES:
            raise _bad(f"toward must be one of {sorted(NAMES)} or [x, y, z]", "toward")
        return np.array(NAMES[toward]), toward
    if not (isinstance(toward, (list, tuple)) and len(toward) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in toward)):
        raise _bad("toward must be a side name or three numbers [x, y, z]", "toward")
    d = np.asarray(toward, dtype=np.float64)
    size = float(np.linalg.norm(d))
    if size < 1e-12:
        raise _bad("toward must not be [0, 0, 0]", "toward")
    return d / size, "custom"


def view_basis(d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(u, v, d): u to the right in the picture, v up, d toward the camera, right-handed. Up is +Z (+Y when looking along Z),
    so a front picture stands upright."""
    d = np.asarray(d, dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0]) if abs(d[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    v = up - (up @ d) * d
    v /= np.linalg.norm(v)
    return np.cross(v, d), v, d


def make_record(center, half, d, pixels, hit, depth) -> dict:
    """What a picture keeps so pixels and points can be converted. `hit` and `depth` are indexed [i, j]: i along u, j along v
    (so the PNG is the transposed array, flipped upside down). Depth is the distance from a camera 2 * half in front."""
    u, v, d = view_basis(d)
    return {"center": np.asarray(center, dtype=np.float64), "half": float(half), "u": u, "v": v, "d": d, "pixels": int(pixels), "hit": np.asarray(hit, dtype=bool), "depth": np.asarray(depth, dtype=np.float64)}


def screen(rec, points):
    """(x, y, depth) of 3D points in a picture. Pixel coordinates are the PNG's: (0, 0) is the top left pixel's middle."""
    q = np.asarray(points, dtype=np.float64).reshape(-1, 3) - rec["center"]
    n, h = rec["pixels"], rec["half"]
    x = (q @ rec["u"] / h + 1.0) / 2.0 * n - 0.5
    y = n - 1 - ((q @ rec["v"] / h + 1.0) / 2.0 * n - 0.5)
    return x, y, 2.0 * h - q @ rec["d"]


def _cells(rec, x, y):
    """Integer picture cell (i, j), and whether it is inside the picture, for pixel coordinates."""
    n = rec["pixels"]
    col, row = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inside = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    return np.clip(col, 0, n - 1), np.clip(n - 1 - row, 0, n - 1), inside


def pixels_to_points(rec, xy) -> list:
    """For each [x, y] pixel: the 3D point it shows, or None where the pixel is empty or outside the picture."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    i, j, inside = _cells(rec, xy[:, 0], xy[:, 1])
    ok = inside & rec["hit"][i, j]
    n, h = rec["pixels"], rec["half"]
    a, b, z = ((i + 0.5) / n * 2 - 1) * h, ((j + 0.5) / n * 2 - 1) * h, 2.0 * h - rec["depth"][i, j]
    pts = rec["center"] + a[:, None] * rec["u"] + b[:, None] * rec["v"] + z[:, None] * rec["d"]
    return [pts[k].tolist() if ok[k] else None for k in range(len(xy))]


def points_to_pixels(rec, points) -> list:
    """For each 3D point: {"pixel": [x, y], "inside": in the picture, "visible": its depth is within one pixel size of the
    picture's depth there (else something is in front of it, or nothing is there)}."""
    x, y, dep = screen(rec, points)
    i, j, inside = _cells(rec, x, y)
    size = 2.0 * rec["half"] / rec["pixels"]
    seen = inside & rec["hit"][i, j] & (np.abs(dep - rec["depth"][i, j]) <= size)
    return [{"pixel": [round(float(x[k]), 3), round(float(y[k]), 3)], "inside": bool(inside[k]), "visible": bool(seen[k])} for k in range(len(x))]


def to_image(grey_ij, hit_ij):
    """The PNG array (rows top to bottom, columns left to right) from [i, j] arrays: 0..1 grey and which pixels are filled."""
    img = np.empty(hit_ij.shape + (3,), np.uint8)
    img[...] = (70.0 + 150.0 * np.clip(grey_ij, 0.0, 1.0))[..., None].astype(np.uint8)
    img[~hit_ij] = BACKGROUND
    return img.transpose(1, 0, 2)[::-1].copy()


def draw_disc(img, x, y, radius, colour) -> None:
    """A filled dot on a PNG array, centred on pixel coordinates (x, y)."""
    h, w = img.shape[:2]
    r = int(math.ceil(radius))
    for row in range(int(round(y)) - r, int(round(y)) + r + 1):
        for col in range(int(round(x)) - r, int(round(x)) + r + 1):
            if 0 <= row < h and 0 <= col < w and (col - x) ** 2 + (row - y) ** 2 <= radius * radius:
                img[row, col] = colour


def draw_segments(img, rec, a, b, colour=WIRE, block=20000) -> None:
    """Dark lines from 3D points `a` to `b` (m x 3) on a PNG array, only where they are not hidden behind the surface."""
    n, size = rec["pixels"], 2.0 * rec["half"] / rec["pixels"]
    ax, ay, ad = screen(rec, a)
    bx, by, bd = screen(rec, b)
    for s in range(0, len(ax), block):
        e = slice(s, s + block)
        steps = np.maximum(np.maximum(np.abs(bx[e] - ax[e]), np.abs(by[e] - ay[e])), 1.0).astype(np.int64) + 1
        edge = np.repeat(np.arange(len(steps)), steps)
        t = (np.arange(len(edge)) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps - 1, steps)
        x = ax[e][edge] + t * (bx[e] - ax[e])[edge]
        y = ay[e][edge] + t * (by[e] - ay[e])[edge]
        dep = ad[e][edge] + t * (bd[e] - ad[e])[edge]
        i, j, inside = _cells(rec, x, y)
        ok = inside & rec["hit"][i, j] & (np.abs(dep - rec["depth"][i, j]) <= 1.5 * size)
        img[n - 1 - j[ok], i[ok]] = colour


def edges_of(faces) -> tuple[np.ndarray, np.ndarray]:
    """Every distinct edge of the faces as two vertex arrays."""
    if not len(faces):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    a = np.fromiter((v for f in faces for v in f), dtype=np.int64)
    b = np.fromiter((f[(k + 1) % len(f)] for f in faces for k in range(len(f))), dtype=np.int64)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = np.unique(lo << 32 | hi)
    return key >> 32, key & 0xFFFFFFFF


def face_centres(co, faces) -> np.ndarray:
    if not len(faces):
        return np.zeros((0, 3))
    flat = np.fromiter((v for f in faces for v in f), dtype=np.int64)
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    start = np.cumsum(sizes) - sizes
    return np.add.reduceat(np.asarray(co, dtype=np.float64)[flat], start, axis=0) / sizes[:, None]


def select_faces(co, faces, centre=None, radius=None, ids=None) -> np.ndarray:
    """Sorted face numbers of a region: the faces named in `ids`, those whose middle is within `radius` of `centre`, both
    when both are given; every face when neither is. An empty region is an empty array, not an error."""
    keep = np.ones(len(faces), dtype=bool)
    if ids is not None:
        keep[:] = False
        for k in ids:
            if not 0 <= k < len(faces):
                raise _bad(f"face {k} is not in the result (0 to {len(faces) - 1})", "faces")
            keep[k] = True
    if centre is not None:
        keep &= np.linalg.norm(face_centres(co, faces) - np.asarray(centre, dtype=np.float64), axis=1) <= radius
    return np.flatnonzero(keep)


def strip_numbers(st, walk, region) -> dict:
    """Closed rings (side counts), and strips shorter than 4 quads, among the strips that pass through the region's quads."""
    elements = {}
    for f in region:
        row = st.row_of.get(int(f))
        if row is not None:
            for e in (2 * row, 2 * row + 1):
                elements.setdefault(int(st.labels[e]), e)
    sides, short = {}, 0
    for label, e in elements.items():
        short += int(st.sizes[label] < 4)
        w = walk(e)
        if w["closed"]:
            sides[len(w["rows"])] = sides.get(len(w["rows"]), 0) + 1
    return {"closed_rings": sum(sides.values()), "ring_sides": {str(k): sides[k] for k in sorted(sides)}, "strips_shorter_than_4": short}


def measure_region(co, faces, region, strips=None, bad=None) -> dict:
    """The region's numbers. `strips`: (Strips, walk function) of the result or None; `bad`: per-face flags or None."""
    n = len(region)
    out = {"faces": n, "quads": 0, "quad_pct": 0.0, "poles_per_100": 0.0, "poles_by_edges": {}, "closed_rings": 0, "ring_sides": {}, "strips_shorter_than_4": 0, "loop_quality": None, "loop_quality_of": "region", "long_quad_share": 0.0, "bad_faces": None, "notes": []}
    if bad is not None and len(bad) == len(faces):
        out["bad_faces"] = int(np.asarray(bad, dtype=bool)[region].sum()) if n else 0
    else:
        out["notes"].append("bad faces: the result carries no per-face flags, so none are counted")
    if not n:
        return out
    co = np.asarray(co, dtype=np.float64)
    part = [tuple(int(v) for v in faces[k]) for k in region]
    quads = [f for f in part if len(f) == 4]
    out.update(quads=len(quads), quad_pct=round(100.0 * len(quads) / n, 1))
    recipes, patterns, loopscore = (_mod("triadq." + m) for m in ("recipes", "patterns", "loopscore"))
    out["poles_per_100"] = round(recipes.per100(co, part), 2)
    topo = patterns.Topology(co, [tuple(f) for f in faces])
    verts = np.unique(np.fromiter((v for f in part for v in f), dtype=np.int64))
    poles = verts[topo.poles[verts]]
    codes, counts = np.unique(topo.code[poles], return_counts=True)
    out["poles_by_edges"] = {str(int(c)): int(k) for c, k in zip(codes, counts)}
    if quads:
        aspect, _ = recipes.stretch(co, quads)
        out["long_quad_share"] = round(float((aspect > recipes.STRETCH_ASPECT).mean()), 4)
    if strips is not None:
        out.update(strip_numbers(strips[0], strips[1], region))
    whole = n == len(faces)
    try:
        out["loop_quality"] = round(float(loopscore.loop_quality(co, part)["quality"]), 1)
    except Exception as exc:  # noqa: BLE001 - a region too small to score is not an error
        out["notes"].append(f"loop quality could not be read here: {exc}")
    out["loop_quality_of"] = "whole result" if whole else "region"
    return out


# --------------------------------------------------------------------------- pictures kept per view id

VIEWS: dict = {}
_count = [0]


def _original(context):
    """(points, faces) of the original: the one Auto is working on, else the active mesh; (None, None) when there is none."""
    try:
        co, faces = _mod("tidylive")._source()
        if co is not None:
            return np.asarray(co, dtype=np.float64), faces
    except Exception:  # noqa: BLE001 - no Auto session yet
        pass
    obj = getattr(context, "object", None)
    if obj is None or obj.type != "MESH" or not len(obj.data.polygons):
        return None, None
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return co.reshape(-1, 3), [tuple(p.vertices) for p in me.polygons]


def _key(context):
    co, _ = _original(context)
    return id(_mod("guided").state.get("res")), 0 if co is None else len(co)


def _get(context, view):
    rec = VIEWS.get(view)
    if rec is None:
        raise ToolError("NOT_FOUND", f"no picture set {view!r}", "Make one with view.pictures; the id comes back in its reply", {"kept": list(VIEWS)})
    if rec["key"] != _key(context):
        VIEWS.pop(view, None)
        raise ToolError("NOT_FOUND", f"picture set {view!r} is out of date: the result or the mesh changed", "Make new pictures with view.pictures")
    return rec


def _drop_stale(context) -> None:
    key = _key(context)
    for k in [k for k, r in VIEWS.items() if r["key"] != key]:
        del VIEWS[k]


def _draw(context, co, faces, center, half, pixels, d):
    """(hit, depth) as [i, j] arrays and the shaded grey, for one mesh seen from `d`. The six-view function draws all six sides
    of the turned mesh and one is kept (the same trick as `uvsight._turned_pictures`); the grey is `autoretopo.shaded`."""
    ar = _mod("autoretopo")
    u, v, d = view_basis(d)
    turned = np.ascontiguousarray((co - center) @ np.stack((u, v, d), axis=1))
    found = ar.pictures(turned, faces, np.zeros(3), half, pixels)
    if hasattr(found, "__next__"):
        while True:
            try:
                next(found)
            except StopIteration as done:
                found = done.value
                break
    hit, normal, depth, face = found[4]  # the +z picture: the camera looks down +z, pixel [i, j] = (u, v)
    n = pixels
    one = (np.asarray(hit).reshape(n, n), np.asarray(normal).reshape(n, n, 3), np.asarray(depth, dtype=np.float64).reshape(n, n), np.asarray(face).reshape(n, n))
    none = (np.zeros((n, n), bool), np.zeros((n, n, 3)), np.zeros((n, n)), np.zeros((n, n), np.int64))
    shade = ar.shaded([none] * 4 + [one, none], turned, faces, np.zeros(3), half, pixels)[4]
    grey = np.abs(shade @ LIGHT)
    return one[0], one[2], grey


def view_pictures(context, of="both", toward="front", pixels=DEFAULT_PIXELS, wire=False, marks=None, folder=None, object=None):
    _need, _object = _tools()

    _object(object)
    if of not in ("original", "result", "both"):
        raise _bad("of must be original, result or both", "of")
    if int(pixels) < MIN_PIXELS:
        raise _bad(f"pixels must be at least {MIN_PIXELS}", "pixels")
    d, name = direction(toward)
    marks = {} if marks is None else marks
    if not isinstance(marks, dict) or any(not (isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(x, (int, float)) for x in p)) for p in marks.values()):
        raise _bad("marks must be {name: [x, y, z]}", "marks")
    res = _need(context) if of != "original" else None
    t0 = time.time()
    src_co, src_faces = _original(context)
    if of != "result" and src_co is None:
        raise ToolError("NO_OBJECT", "There is no mesh to take pictures of", "Select a mesh object first")
    drawn = {"original": (src_co, src_faces)} if of != "result" else {}
    if of != "original":
        drawn["result"] = (np.asarray(res["co"], dtype=np.float64), res["faces"])
    frame_co, frame_faces = drawn.get("original") or drawn["result"]
    center, radius = _mod("triadq.uvsight").frame(frame_co, np.fromiter((v for f in frame_faces for v in f), dtype=np.int64))
    half, n = radius * FRAME_PAD, int(pixels)
    folder = Path(folder) if folder else Path(tempfile.gettempdir()) / "curiomesh_agent_views"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError("FILE", f"can't make the folder {folder}: {exc}") from exc
    _count[0] += 1
    view = f"v{_count[0]}"
    files, kept, surface = {}, None, "original" if "original" in drawn else "result"
    palette = {k: COLOURS[i % len(COLOURS)] for i, k in enumerate(marks)}
    try:
        for what, (co, faces) in drawn.items():
            hit, depth, grey = _draw(context, co, faces, center, half, n, d)
            rec = make_record(center, half, d, n, hit, depth)
            img = to_image(grey, hit)
            if wire and what == "result":
                ea, eb = edges_of(faces)
                draw_segments(img, rec, co[ea], co[eb])
            if marks:
                x, y, _ = screen(rec, list(marks.values()))
                for k, name_ in enumerate(marks):
                    draw_disc(img, x[k], y[k], max(3.0, n / 100.0), palette[name_][1])
            path = folder / f"{view}_{what}.png"
            try:
                write_png(path, img)
            except OSError as exc:
                raise ToolError("FILE", f"can't write {path}: {exc}") from exc
            files[what] = str(path)
            if what == surface:
                kept = rec
    except MemoryError as exc:
        raise _bad("these pictures do not fit in memory", "pixels", "Use fewer pixels") from exc
    _drop_stale(context)
    kept["key"], kept["surface"] = _key(context), surface
    VIEWS[view] = kept
    while len(VIEWS) > KEEP_VIEWS:
        del VIEWS[next(iter(VIEWS))]
    where = points_to_pixels(kept, list(marks.values())) if marks else []
    return {
        "view": view,
        "files": files,
        "pixels": n,
        "pixel_size_m": 2.0 * half / n,
        "direction": {"toward": d.tolist(), "name": name},
        "basis": {"centre": center.tolist(), "half": half, "u": kept["u"].tolist(), "v": kept["v"].tolist(), "d": kept["d"].tolist()},
        "image": "top-left pixel is (0, 0); x goes right along u, y goes down (against v); pixel middles are whole numbers",
        "points_on": surface,
        "marks": {k: {"colour": palette[k][0], "rgb": list(palette[k][1]), "pixel": w["pixel"], "visible": w["visible"]} for k, w in zip(marks, where)},
        "seconds": round(time.time() - t0, 2),
    }


def view_points(context, view, pixels, object=None):
    _object = _tools()[1]

    _object(object)
    rec = _get(context, view)
    if any(not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(x, (int, float)) for x in p)) for p in pixels):
        raise _bad("pixels must be [[x, y], ...]", "pixels")
    return {"view": view, "points": pixels_to_points(rec, pixels), "points_on": rec["surface"]}


def view_pixel(context, view, points, object=None):
    _object = _tools()[1]

    _object(object)
    rec = _get(context, view)
    if any(not (isinstance(p, (list, tuple)) and len(p) == 3 and all(isinstance(x, (int, float)) for x in p)) for p in points):
        raise _bad("points must be [[x, y, z], ...]", "points")
    return {"view": view, "pixels": points_to_pixels(rec, points)}


def result_measure(context, centre=None, radius=None, faces=None, object=None):
    _need, _object = _tools()

    _object(object)
    if centre is not None and len(centre) != 3:
        raise _bad("centre must be [x, y, z]", "centre")
    if (centre is None) != (radius is None):
        raise _bad("centre and radius go together: give both or neither", "radius" if centre is not None else "centre")
    if radius is not None and radius < 0:
        raise _bad("radius must not be negative", "radius")
    res = _need(context)
    co, fs = np.asarray(res["co"], dtype=np.float64), res["faces"]
    region = select_faces(co, fs, centre, radius, faces)
    strips = None
    if len(region):
        fl = _mod("faceloops")
        strips = (fl.strips(res), lambda e: fl.walk(res, e))
    out = measure_region(co, fs, region, strips, res.get("bad"))
    out["region"] = "whole result" if len(region) == len(fs) and centre is None and faces is None else "region"
    return out


# --------------------------------------------------------------------------- the commands

_OBJECT = {"type": "string"}
_POINT = {"type": "array", "items": {"type": "number"}}


def _cmd(fn, help, props=None, required=()):
    return {"fn": fn, "help": help, "edits": False, "args": {"type": "object", "properties": dict(props or {}, object=_OBJECT), "required": list(required)}}


COMMANDS = {
    "view.pictures": _cmd(
        view_pictures,
        "Write grey shaded PNG pictures of the original and/or the result seen from one side, framed the same so they line up pixel for pixel. "
        "toward is where the camera stands: front, back, left, right, top, bottom, or [x, y, z]. Front looks from -Y toward +Y (Blender's own front view: +X right, +Z up); "
        "right looks from +X, top from +Z. wire draws the result's edges (hidden ones left out). marks {name: [x, y, z]} draws one coloured dot per name; the reply says which colour is which. "
        "pixels is the picture's width and height (default 512; higher can take longer). Pixel (0, 0) is the top left of the PNG. Reply: view id, file paths, pixel size in metres, the direction and the picture's basis. "
        "Only the last 12 picture sets are kept. Nothing in the scene changes.",
        {"of": {"type": "string", "enum": ["original", "result", "both"]}, "toward": {"type": ["array", "string"], "items": {"type": "number"}}, "pixels": {"type": "integer", "minimum": MIN_PIXELS}, "wire": {"type": "boolean"}, "marks": {"type": "object"}, "folder": {"type": "string"}},
        ["of"],
    ),
    "view.points": _cmd(view_points, "Each pixel [x, y] of a picture just made (pixel (0, 0) is the top left of the PNG) as the 3D point it shows on the surface, or null where the pixel is empty.", {"view": {"type": "string"}, "pixels": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}, ["view", "pixels"]),
    "view.pixel": _cmd(view_pixel, "The reverse of view.points: where each 3D point [x, y, z] lands in a picture (pixel (0, 0) is the top left), whether it is inside the picture, and whether it is visible (in front) or hidden.", {"view": {"type": "string"}, "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}, ["view", "points"]),
    "result.measure": _cmd(
        result_measure,
        "Numbers for one region of the result (the whole result when none is given): faces, quad percent, poles per 100 corners and poles by edge count, closed rings through the region with their side counts, strips shorter than 4 quads, "
        "Loop Quality, share of long quads, bad faces. Region: centre and radius together (faces whose middle is within radius), and/or faces (face numbers). An empty region gives zeros. Read only.",
        {"centre": _POINT, "radius": {"type": "number", "minimum": 0}, "faces": {"type": "array", "items": {"type": "integer"}}},
    ),
}
