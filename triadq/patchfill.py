# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Quads for a placed face layout: plain four-sided grids and ring stacks, all on the source.

Every layout edge is cut into its count of pieces at equal length on the surface, once, so two patches that share a
side share its points. A four-sided patch is filled by transfinite interpolation of its four sides (Coons 1967; Gordon
and Hall 1973) on the flat chart. A ring patch joins its inner loop to its outer loop with spokes and puts its rows
between them, spaced by a steady growth where the patch asks for it (rings finest at the lid or lip). Points go back to
the source through the chart, so nothing leaves the surface. A light smoothing (Taubin 1995's umbrella step, the normal
part dropped as in Botsch and Kobbelt 2004) evens the grids; it moves points in the chart, so they stay on the source.

A ring patch marked "aligned" is cut at facing nodes on both loops, so its spokes run node to node. A patch whose fill
crossed itself in the chart is solved again as a Tutte map with its border held, then any quad still turned at a sharp
corner gets its free corners nudged. A ring patch may ask for the ring-family block (`"block": "ringfamily"`,
triadq.ringfamily) instead of the straight-spoke rows here; on the marble bust that was worse over the eyes (more view
change and more folded quads), so the stored layout does not ask for it yet.
Plain NumPy.
"""

from __future__ import annotations

import numpy as np

from .faceskeleton import Placed
from .refill import grid_points

RELAX_ROUNDS = 12
RELAX_STEP = 0.5
SLIDE_ROUNDS = 12
FIT_ROUNDS = 4


class FaceMesh:
    def __init__(self):
        self.uv: list[np.ndarray] = []
        self.role: list[str] = []
        self.faces: list[tuple[int, int, int, int]] = []
        self.face_patch: list[str] = []
        self.face_row: list[int] = []
        self.moving: list[bool] = []

    def add(self, uv, role: str, moving: bool = False) -> int:
        self.uv.append(np.asarray(uv, dtype=np.float64))
        self.role.append(role)
        self.moving.append(moving)
        return len(self.uv) - 1


def _sample(placed: Placed, path: np.ndarray, n: int) -> np.ndarray:
    """n + 1 flat points along `path`, at equal steps of length on the surface."""
    p3 = placed.chart.to3d(path)
    s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(p3, axis=0), axis=1))))
    want = np.linspace(0.0, s[-1], n + 1)
    return np.stack((np.interp(want, s, path[:, 0]), np.interp(want, s, path[:, 1])), axis=1)


def _chain(mesh: FaceMesh, ids: dict, side: list[str]) -> list[int]:
    out: list[int] = []
    for item in side:
        run = ids[item.lstrip("-")]
        run = run[::-1] if item.startswith("-") else run
        out.extend(run if not out else run[1:])
    return out


def _ring_block(placed: Placed, iu: np.ndarray, ou: np.ndarray, rows: int, t: np.ndarray):
    """Rows from the ring-family block (triadq.ringfamily, stage 1): rings as level lines of surface distance from the
    inner loop. Returned as flat rows (rows + 1, n, 2) lined up with our loops
    (spoke i starts at inner point i), or None when the block stops short or cannot line up, and the stand-in is used."""
    from . import ringfamily

    chart = placed.chart
    a, b = chart.to3d(iu), chart.to3d(ou)
    n = len(iu)
    reach = float(np.mean(np.min(np.linalg.norm(a[:, None] - b[None], axis=2), axis=1)))
    steps = np.diff(t)
    growth = float((steps[-1] / steps[0]) ** (1.0 / max(rows - 1, 1))) if rows > 1 and steps[0] > 0 else 1.0
    try:
        fam = ringfamily.build(chart.src_co, chart.src_tris, ringfamily.Seed("curve", a), n, rows, growth=growth, reach=reach)
    except Exception:  # a seed it cannot lay or a level line it cannot follow: the stand-in fills this patch
        return None
    if fam.rings < rows or fam.stop:
        return None
    pts = fam.points.reshape(rows + 1, n, 3)
    flat = np.stack([np.asarray([chart.uv_of_point(p) for p in ring]) for ring in pts])
    # Same turning sense as our loops, then the turn of the index that best matches our inner loop.
    def area(q):
        return float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    if area(flat[0]) * area(iu) < 0:
        flat = flat[:, ::-1]
    shift = int(np.argmin([((np.roll(flat[0], -s, axis=0) - iu) ** 2).sum() for s in range(n)]))
    flat = np.roll(flat, -shift, axis=1)
    if ((flat[-1] - ou) ** 2).sum(1).mean() > ((ou - iu) ** 2).sum(1).mean():  # its outer ring is not ours
        return None
    return flat


def _growth(inner: np.ndarray, outer: np.ndarray, rows: int) -> np.ndarray:
    """Row places 0..1 between the loops: each row wider than the one inside it by the ratio that takes the inner
    loop's piece length to the outer's, so quads stay about as tall as they are wide."""
    perim = [float(np.linalg.norm(np.diff(np.vstack((p, p[:1])), axis=0), axis=1).sum()) for p in (inner, outer)]
    g = (perim[1] / max(perim[0], 1e-30)) ** (1.0 / max(rows - 1, 1))
    if rows <= 1 or abs(g - 1.0) < 1e-6:
        return np.linspace(0.0, 1.0, rows + 1)
    return (g ** np.arange(rows + 1) - 1.0) / (g ** rows - 1.0)


def build(placed: Placed, counts: dict, relax_rounds: int = RELAX_ROUNDS) -> dict:
    """The face as quads: {'co', 'faces', 'uv', 'role', 'face_patch', 'face_row'}."""
    data = placed.data
    mesh = FaceMesh()
    used_block: list[str] = []
    node: dict[str, int] = {}
    ids: dict[str, list[int]] = {}
    uv3d: dict[str, np.ndarray] = {}
    for name, e in data["edges"].items():
        n = counts[e["n"]]
        pts = _sample(placed, placed.edges[name], n)
        run = []
        for k, p in enumerate(pts):
            if k in (0, n):
                key = e["from"] if k == 0 else e["to"]
                if key not in node:
                    node[key] = mesh.add(p, "node:" + key)
                run.append(node[key])
            else:
                run.append(mesh.add(p, "edge:" + name))
        ids[name] = run
        uv3d[name] = pts
    # Ring-family blocks first: they may move the loops they share with the grids round them.
    for name, p in sorted(data["patches"].items(), key=lambda kv: kv[1].get("block") != "ringfamily"):
        if "grid" in p:
            sides = [_chain(mesh, ids, side) for side in p["grid"]]
            a, b = len(sides[0]) - 1, len(sides[1]) - 1
            uvs = [np.asarray([mesh.uv[v] for v in s]) for s in sides]
            grid = grid_points(uvs)
            vid = np.full((a + 1, b + 1), -1, dtype=np.int64)
            vid[:, 0] = sides[0]
            vid[a, :] = sides[1]
            vid[:, b] = sides[2][::-1]
            vid[0, :] = sides[3][::-1]
            for i in range(1, a):
                for j in range(1, b):
                    vid[i, j] = mesh.add(grid[i, j], "grid:" + name, moving=True)
            for i in range(a):
                for j in range(b):
                    mesh.faces.append((int(vid[i, j]), int(vid[i + 1, j]), int(vid[i + 1, j + 1]), int(vid[i, j + 1])))
                    mesh.face_patch.append(name)
                    mesh.face_row.append(-1)
        else:
            inner = _chain(mesh, ids, p["ring"][0])[:-1]
            outer = _chain(mesh, ids, p["ring"][1])[:-1]
            n, rows = len(inner), counts[p["rows"]]
            iu = np.asarray([mesh.uv[v] for v in inner])
            ou = np.asarray([mesh.uv[v] for v in outer])
            if not p.get("aligned"):
                shift = int(np.argmin([((iu - np.roll(ou, -s, axis=0)) ** 2).sum() for s in range(n)]))
                outer, ou = outer[shift:] + outer[:shift], np.roll(ou, -shift, axis=0)
            t = _growth(placed.chart.to3d(iu), placed.chart.to3d(ou), rows) if p.get("grow") else np.linspace(0.0, 1.0, rows + 1)
            fam = _ring_block(placed, iu, ou, rows, t) if p.get("block") == "ringfamily" else None
            layers = [inner]
            if fam is not None:  # the ring-family block's rings; its first and last ring move the loops it replaces
                for i in range(n):
                    if not mesh.role[inner[i]].startswith("node:"):
                        mesh.uv[inner[i]] = fam[0][i]
                    if not mesh.role[outer[i]].startswith("node:"):
                        mesh.uv[outer[i]] = fam[-1][i]
                used_block.append(name)
            for k in range(1, rows):
                at = fam[k] if fam is not None else iu + t[k] * (ou - iu)
                layers.append([mesh.add(at[i], f"ring:{name}:{k}", moving=fam is None) for i in range(n)])
            layers.append(outer)
            for k in range(rows):
                lo, hi = layers[k], layers[k + 1]
                for i in range(n):
                    j = (i + 1) % n
                    mesh.faces.append((lo[i], hi[i], hi[j], lo[j]))
                    mesh.face_patch.append(name)
                    mesh.face_row.append(k)
    uv = np.asarray(mesh.uv)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    moving = np.asarray(mesh.moving)
    patch = np.asarray(mesh.face_patch)
    uv = untangle(uv, faces, moving, patch)
    uv = relax(placed, uv, faces, moving, relax_rounds)
    uv = _square_up(uv, faces, moving)
    uv = slide(placed, uv, faces, mesh.role, ids)
    fit = np.isin(np.asarray(mesh.face_patch), [n for n, p in data["patches"].items() if p.get("fit")])
    if fit.any():
        uv = fit_shape(placed, uv, faces, fit, mesh.role, ids)
    co = placed.chart.to3d(uv)
    faces = _outward(placed, co, uv, faces)
    return {"co": co, "faces": [tuple(int(v) for v in f) for f in faces], "uv": uv, "role": mesh.role, "face_patch": mesh.face_patch, "face_row": mesh.face_row, "nodes": node, "edge_ids": ids, "ring_block": used_block}


def _turned(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Quads that turn over or go concave in the chart (all are laid counter-clockwise there)."""
    p = uv[faces]
    bad = np.zeros(len(faces), bool)
    for k in range(4):
        a, b, c = p[:, k], p[:, (k + 1) % 4], p[:, (k + 2) % 4]
        bad |= (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0]) <= 0.0
    return bad


def untangle(uv: np.ndarray, faces: np.ndarray, moving: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """A patch whose straight spokes or transfinite fill crossed (uneven loops, a concave side): its free points are
    solved again as the barycentric (Tutte) map with its border held, one solve per patch (Tutte 1963)."""
    from .patch import tutte_embedding

    uv = uv.copy()
    bad = _turned(uv, faces)
    for name in np.unique(patch[bad]).tolist():
        mine = faces[patch == name]
        verts = np.unique(mine)
        local = {int(v): k for k, v in enumerate(verts.tolist())}
        lf = [tuple(local[int(v)] for v in f) for f in mine.tolist()]
        hold = np.flatnonzero(~moving[verts])
        if not len(hold) or len(hold) == len(verts):
            continue
        uv[verts] = tutte_embedding(len(verts), lf, hold, uv[verts[hold]])
    return _square_up(uv, faces, moving)


def _corner_score(uv: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """Per quad: the smallest corner sine in the chart (negative where it turns over or goes concave)."""
    p = uv[quads]
    out = np.full(len(quads), np.inf)
    for k in range(4):
        a, b, c = p[:, k], p[:, (k + 1) % 4], p[:, (k + 2) % 4]
        u, v = b - a, c - b
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        out = np.minimum(out, cross / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30))
    return out


def _square_up(uv: np.ndarray, faces: np.ndarray, moving: np.ndarray, passes: int = 30) -> np.ndarray:
    """Quads still turned at a sharp patch corner: try small moves of their free corners in the chart and keep the
    one that leaves the worst corner of the quads round it largest."""
    users = [[] for _ in range(len(uv))]
    for i, f in enumerate(faces.tolist()):
        for v in f:
            users[v].append(i)
    steps = np.array([(x, y) for x in np.linspace(-0.5, 0.5, 7) for y in np.linspace(-0.5, 0.5, 7)])
    for _ in range(passes):
        bad = np.flatnonzero(_corner_score(uv, faces) <= 0.0)
        if not len(bad):
            break
        for v in np.unique(faces[bad]).tolist():
            if not moving[v]:
                continue
            mine = faces[users[v]]
            size = float(np.linalg.norm(uv[mine] - uv[v], axis=2).max())
            here = uv[v].copy()
            best, best_s = here, _corner_score(uv, mine).min()
            for d in steps:
                uv[v] = here + d * size
                s = _corner_score(uv, mine).min()
                if s > best_s:
                    best, best_s = uv[v].copy(), s
            uv[v] = best
    return uv


def slide(placed: Placed, uv: np.ndarray, faces: np.ndarray, role: list, ids: dict, rounds: int = SLIDE_ROUNDS, reach: float = 0.45) -> np.ndarray:
    """Quads that fold or bend past 60 degrees on the surface (across a sharp crease): slide each free corner along
    the mesh lines through it (a corner on a layout edge only along that edge) to the spot where the worst of its quads
    is best, within `reach` of the way to its neighbour. The idea of the ring-family block's unfold step, on any patch.
    Stops when nothing folds or a round moves nothing."""
    from .patch import quad_quality

    chart = placed.chart
    users = [[] for _ in range(len(uv))]
    nbrs = [set() for _ in range(len(uv))]
    for i, f in enumerate(faces.tolist()):
        for k, v in enumerate(f):
            users[v].append(i)
            nbrs[v].update((f[k - 1], f[(k + 1) % 4]))
    along = {}
    for run in ids.values():
        for k in range(1, len(run) - 1):
            along[run[k]] = (run[k - 1], run[k + 1])
    t = np.linspace(0.05, reach, 9)
    uv = uv.copy()
    co = chart.to3d(uv)
    for _ in range(rounds):
        bad = quad_quality(co[faces]) <= 0.0
        if not bad.any():
            break
        moved = False
        for v in np.unique(faces[bad]).tolist():
            if role[v].startswith("node:"):
                continue
            mine = faces[users[v]]
            best_uv, best_q = uv[v].copy(), float(quad_quality(co[mine]).min())
            start = uv[v].copy()
            for w in along.get(v, sorted(nbrs[v])):
                cand = start[None] + t[:, None] * (uv[w] - start)[None]
                c3 = chart.to3d(cand)
                keep = co[v].copy()
                for c2, p3 in zip(cand, c3):
                    co[v] = p3
                    q = float(quad_quality(co[mine]).min())
                    if q > best_q + 1e-9:
                        best_uv, best_q = c2.copy(), q
                co[v] = keep
            if not np.array_equal(best_uv, uv[v]):
                uv[v] = best_uv
                co[v] = chart.to3d(best_uv[None])[0]
                moved = True
        if not moved:
            break
    return uv


def _bend_cost(chart, uv: np.ndarray, quads: np.ndarray) -> float:
    """How far the quads' two triangles turn from the source under them (1 - cos, summed over a few spots each)."""
    p = chart.to3d(uv[quads])
    cost = 0.0
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        n = np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a])
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        spots = np.concatenate([(uv[quads][:, [a, b, c]] * np.asarray(w)[None, :, None]).sum(1) for w in ((1 / 3, 1 / 3, 1 / 3), (0.6, 0.2, 0.2), (0.2, 0.6, 0.2), (0.2, 0.2, 0.6))])
        t, _w = chart.locator.locate(spots)
        q = chart.points[chart.tris[t]]
        m = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        m /= np.maximum(np.linalg.norm(m, axis=1), 1e-30)[:, None]
        cost += float((1.0 - np.abs((np.tile(n, (4, 1)) * m).sum(1))).sum())
    return cost


def fit_shape(placed: Placed, uv: np.ndarray, faces: np.ndarray, fit: np.ndarray, role: list, ids: dict, rounds: int = FIT_ROUNDS, reach: float = 0.4) -> np.ndarray:
    """Slide the free corners of the patches marked `fit` (the eyes) along their mesh lines to where their quads turn
    least from the source under them, never folding a quad: rings settle onto the lid edge and the socket rim by
    themselves instead of being told where the creases are."""
    from .patch import quad_quality

    chart = placed.chart
    users = [[] for _ in range(len(uv))]
    nbrs = [set() for _ in range(len(uv))]
    for i, f in enumerate(faces.tolist()):
        for k, v in enumerate(f):
            users[v].append(i)
            nbrs[v].update((f[k - 1], f[(k + 1) % 4]))
    along = {}
    for run in ids.values():
        for k in range(1, len(run) - 1):
            along[run[k]] = (run[k - 1], run[k + 1])
    verts = [v for v in np.unique(faces[fit]).tolist() if not role[v].startswith("node:")]
    t = np.linspace(0.08, reach, 5)
    uv = uv.copy()
    for _ in range(rounds):
        moved = 0
        for v in verts:
            mine = faces[users[v]]
            start = uv[v].copy()
            best, best_c = start, _bend_cost(chart, uv, mine)
            for w in along.get(v, sorted(nbrs[v])):
                for s in t:
                    uv[v] = start + s * (uv[w] - start)
                    if quad_quality(chart.to3d(uv[mine])).min() <= 0.0:
                        continue
                    c = _bend_cost(chart, uv, mine)
                    if c < best_c - 1e-12:
                        best, best_c = uv[v].copy(), c
            uv[v] = best
            moved += not np.array_equal(best, start)
        if not moved:
            break
    return uv


def relax(placed: Placed, uv: np.ndarray, faces: np.ndarray, moving: np.ndarray, rounds: int) -> np.ndarray:
    """Umbrella steps on the surface for the `moving` points, taken back into the chart so they stay on the source."""
    if not rounds or not moving.any():
        return uv
    edges = np.unique(np.sort(np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)]), axis=1), axis=0)
    count = len(uv)
    deg = np.bincount(edges.ravel(), minlength=count).astype(np.float64)
    move = np.flatnonzero(moving)
    for _ in range(rounds):
        co = placed.chart.to3d(uv)
        mean = np.zeros_like(co)
        for a, b in ((0, 1), (1, 0)):
            for axis in range(3):
                mean[:, axis] += np.bincount(edges[:, a], co[edges[:, b], axis], count)
        mean /= np.maximum(deg, 1.0)[:, None]
        step = RELAX_STEP * (mean[move] - co[move])
        nrm = _vertex_normals(co, faces)[move]
        step -= nrm * (step * nrm).sum(1)[:, None]
        before = uv
        uv = uv.copy()
        uv[move] += placed.chart.pull(uv[move], step)
        worse = (_corner_score(uv, faces) <= 0.0) & (_corner_score(before, faces) > 0.0)
        back = np.zeros(len(uv), bool)
        back[faces[worse]] = True
        uv[back] = before[back]  # a move that would turn a quad over is not taken
    return uv


def _vertex_normals(co: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.cross(co[faces[:, 2]] - co[faces[:, 0]], co[faces[:, 3]] - co[faces[:, 1]])
    out = np.zeros_like(co)
    for k in range(4):
        for axis in range(3):
            out[:, axis] += np.bincount(faces[:, k], n[:, axis], len(co))
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-30)[:, None]


def _outward(placed: Placed, co: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Wind the quads like the source triangles under them."""
    chart = placed.chart
    t, _b = chart.locator.locate(uv[faces].mean(axis=1))
    p = chart.points[chart.tris[t]]
    src = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    n = np.cross(co[faces[:, 2]] - co[faces[:, 0]], co[faces[:, 3]] - co[faces[:, 1]])
    return faces[:, ::-1] if np.median((n * src).sum(1)) < 0 else faces
