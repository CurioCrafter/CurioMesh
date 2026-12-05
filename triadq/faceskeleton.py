# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Face layout from a stored skeleton: lay the source near the face flat, place the stored layout on it by a few
landmarks, and choose whole counts for every side from a face budget. `patchfill` makes the quads.

The flat map: the faces within a surface distance of the face's middle (Dijkstra 1959 over the edges) are laid flat by a
least-squares conformal map with a free border (Levy, Petitjean, Ray and Maillot 2002); if that turns triangles over, a
Tutte map (Tutte 1963; Floater 1997) with cotangent weights (Pinkall and Polthier 1993, floored positive) on a circle.
Holes (open eyes, a mouth) are closed with a fan point for the map only. `Chart.to3d` takes flat points back onto the
source by the triangle they land in; `Chart.pull` turns a move on the surface into a move on the map.

The layout (`face_skeleton.json`) is stored in a frame set by the eye centres. Its curves are centripetal Catmull-Rom
splines (Catmull and Rom 1974) through stored points, bent onto the target by a thin-plate spline (Bookstein 1989) that
takes the stored landmark places to the target's; the warp is smooth, so curves that do not cross in the store do not
cross on the target. Counts: every side carries a named count; shared sides share names and the remaining relations
(opposite sides of a grid, the two loops of a ring) are stored as sums, so any choice of the free names fits. The free
names are chosen by a small whole-number search towards the sizes the budget asks for. Plain NumPy.
"""

from __future__ import annotations

import heapq
import json
import math
import os

import numpy as np

from .patch import _cg, _Locator, _unique_edges, boundary_loops, circle_boundary, tutte_embedding

COT_FLOOR = 0.02
FLIPS_OK = 0.005  # share of chart triangles the free-border map may turn over (slivers) before the one-to-one map is used  # share of the median cotangent weight an edge keeps at least


def triangles_of(faces) -> np.ndarray:
    """Fan-split polygons into triangles."""
    out = []
    for f in faces:
        f = list(f)
        out.extend((f[0], f[k], f[k + 1]) for k in range(1, len(f) - 1))
    return np.asarray(out, dtype=np.int64).reshape(-1, 3)


def _adjacency(count: int, tris: np.ndarray, co: np.ndarray):
    e = np.concatenate((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    e = np.unique(np.sort(e, axis=1), axis=0)
    both = np.concatenate((e, e[:, ::-1]))
    order = np.argsort(both[:, 0], kind="stable")
    both = both[order]
    start = np.searchsorted(both[:, 0], np.arange(count + 1))
    length = np.linalg.norm(co[both[:, 0]] - co[both[:, 1]], axis=1)
    return start, both[:, 1], length


def geodesic(co: np.ndarray, tris: np.ndarray, seeds, limit: float = math.inf, start=None) -> np.ndarray:
    """Shortest distance along the source's edges from any seed vertex (inf past `limit`)."""
    co = np.asarray(co, dtype=np.float64)
    start, to, length = start if start is not None else _adjacency(len(co), np.asarray(tris), co)
    dist = np.full(len(co), math.inf)
    heap = []
    for s in np.atleast_1d(seeds):
        dist[int(s)] = 0.0
        heap.append((0.0, int(s)))
    heapq.heapify(heap)
    to_l, len_l, start_l = to.tolist(), length.tolist(), start.tolist()
    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v] or d > limit:
            continue
        for k in range(start_l[v], start_l[v + 1]):
            w, nd = to_l[k], d + len_l[k]
            if nd < dist[w]:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))
    return dist


def cotan_weights(co: np.ndarray, tris: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Cotangent weight per edge row of `edges`, floored to a small positive share of the median."""
    w = {}
    p = co[tris]
    for k in range(3):
        i, j, o = tris[:, (k + 1) % 3], tris[:, (k + 2) % 3], k
        u, v = p[:, (k + 1) % 3] - p[:, o], p[:, (k + 2) % 3] - p[:, o]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-30)
        for a, b, c in zip(np.minimum(i, j).tolist(), np.maximum(i, j).tolist(), cot.tolist()):
            w[(a, b)] = w.get((a, b), 0.0) + 0.5 * c
    out = np.asarray([w.get((int(a), int(b)), 0.0) for a, b in edges], dtype=np.float64)
    floor = COT_FLOOR * max(float(np.median(out[out > 0])) if np.any(out > 0) else 1.0, 1e-30)
    return np.maximum(out, floor)


def conformal_map(points: np.ndarray, tris: np.ndarray, border: np.ndarray, iterations: int = 20000) -> np.ndarray:
    """Least-squares conformal map with a free border (Levy, Petitjean, Ray and Maillot 2002), solved by conjugate
    gradients on the normal equations. Two far-apart border points are pinned; unused points stay at 0."""
    p = points[tris]
    e1 = p[:, 1] - p[:, 0]
    n = np.cross(e1, p[:, 2] - p[:, 0])
    area2 = np.maximum(np.linalg.norm(n, axis=1), 1e-30)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1), 1e-30)[:, None]
    e2 = np.cross(n / area2[:, None], e1)
    q = np.stack([((p[:, k] - p[:, 0]) * e1).sum(1) + 1j * ((p[:, k] - p[:, 0]) * e2).sum(1) for k in range(3)], 1)
    w = np.stack([q[:, (k + 2) % 3] - q[:, (k + 1) % 3] for k in range(3)], 1) / np.sqrt(area2)[:, None]
    count = len(points)
    far = np.linalg.norm(points[border][:, None] - points[border][None], axis=2)
    a, b = np.unravel_index(int(np.argmax(far)), far.shape)
    pin = np.array([border[a], border[b]])
    pin_uv = np.array([[0.0, 0.0], [float(far[a, b]), 0.0]])
    # Unknowns x = (u, v); row pair per triangle: Re and Im of sum_k w_k (u_k + i v_k).
    rows = np.repeat(np.arange(len(tris)), 3)
    cols = tris.reshape(-1)
    wr, wi = w.real.reshape(-1), w.imag.reshape(-1)

    def apply(u, v):
        return np.bincount(rows, wr * u[cols] - wi * v[cols], len(tris)), np.bincount(rows, wi * u[cols] + wr * v[cols], len(tris))

    def apply_t(re, im):
        return np.bincount(cols, wr * re[rows] + wi * im[rows], count), np.bincount(cols, -wi * re[rows] + wr * im[rows], count)

    free = np.ones(count, bool)
    free[pin] = False
    used = np.zeros(count, bool)
    used[np.unique(tris)] = True
    free &= used
    u0, v0 = np.zeros(count), np.zeros(count)
    u0[pin], v0[pin] = pin_uv[:, 0], pin_uv[:, 1]
    re, im = apply(u0, v0)
    bu, bv = apply_t(-re, -im)
    rhs = np.concatenate((bu[free], bv[free]))
    diag_u = np.bincount(cols, wr * wr + wi * wi, count)
    diag = np.concatenate((diag_u[free], diag_u[free]))
    nf = int(free.sum())

    def matvec(x):
        u, v = np.zeros(count), np.zeros(count)
        u[free], v[free] = x[:nf, 0], x[nf:, 0]
        r, i = apply(u, v)
        tu, tv = apply_t(r, i)
        return np.concatenate((tu[free], tv[free]))[:, None]

    start = np.concatenate((points[free] @ np.array([1.0, 0, 0]), points[free] @ np.array([0, 1.0, 0])))[:, None] * 0.0
    x = _cg(matvec, rhs[:, None], np.maximum(diag, 1e-30), start, iterations=iterations, tol=1e-10)[:, 0]
    uv = np.zeros((count, 2))
    uv[pin] = pin_uv
    uv[free, 0], uv[free, 1] = x[:nf], x[nf:]
    return uv


def _piece_with(tris: np.ndarray, ids: np.ndarray, vertex: int) -> np.ndarray:
    """The triangles of `ids` connected (through shared edges) to a triangle at `vertex`."""
    local = tris[ids]
    owner = {}
    for k, t in enumerate(local.tolist()):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            owner.setdefault((min(a, b), max(a, b)), []).append(k)
    seen = np.zeros(len(ids), bool)
    stack = np.flatnonzero((local == vertex).any(axis=1)).tolist()
    seen[stack] = True
    while stack:
        t = local[stack.pop()].tolist()
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            for m in owner[(min(a, b), max(a, b))]:
                if not seen[m]:
                    seen[m] = True
                    stack.append(m)
    return ids[seen]


class Chart:
    """The source near the face, laid flat. `vertices` are source ids; points past them are hole-fill fans."""

    def __init__(self, co, tris, centre: int, radius: float):
        co = np.asarray(co, dtype=np.float64)
        tris = np.asarray(tris, dtype=np.int64)
        adjacency = _adjacency(len(co), tris, co)
        self.adjacency = adjacency
        self.src_co, self.src_tris = co, tris
        dist = geodesic(co, tris, [centre], 1.05 * radius, adjacency)
        ids = _piece_with(tris, np.flatnonzero(np.any(dist[tris] <= radius, axis=1)), centre)
        for _ in range(64):  # a vertex the region only touches at a corner: take its fan in too
            _loops, pinched = boundary_loops([tuple(t) for t in tris[ids].tolist()], np.arange(len(ids)))
            if not pinched:
                break
            ids = np.union1d(ids, np.flatnonzero(np.isin(tris, pinched).any(axis=1)))
        local = tris[ids]
        verts = np.unique(local)
        index = np.full(len(co), -1, dtype=np.int64)
        index[verts] = np.arange(len(verts))
        lt = index[local]
        self.tri_ids = ids  # source triangles in the chart
        self.vertices = verts
        points = co[verts]
        loops, _ = boundary_loops([tuple(t) for t in lt.tolist()], np.arange(len(lt)))
        lengths = [float(np.linalg.norm(points[np.roll(lp, -1)] - points[lp], axis=1).sum()) for lp in loops]
        outer = loops[int(np.argmax(lengths))]
        fans = []
        extra = []
        for lp in loops:
            if lp is outer:
                continue
            fan = len(points) + len(extra)
            extra.append(points[lp].mean(axis=0))
            fans.extend((lp[(k + 1) % len(lp)], lp[k], fan) for k in range(len(lp)))
        real_tris = lt
        if extra:
            points = np.vstack((points, np.asarray(extra)))
            lt = np.vstack((lt, np.asarray(fans, dtype=np.int64)))
        self.points, self.tris, self.real = points, lt, len(verts)
        self.outer = np.asarray(outer, dtype=np.int64)
        self.uv = conformal_map(points, real_tris, self.outer)
        for lp, fan in zip([lp for lp in loops if lp is not outer], range(self.real, len(points))):
            self.uv[fan] = self.uv[lp].mean(axis=0)
        self.flipped = self._flips()
        if self.flipped > FLIPS_OK * len(self.tri_ids):  # the free-border map folded: the one-to-one map instead
            edges = _unique_edges([tuple(t) for t in lt.tolist()])
            weights = cotan_weights(points, real_tris, edges)  # fan edges get the floor: holes keep their own shape
            self.uv = tutte_embedding(len(points), [tuple(t) for t in lt.tolist()], self.outer, circle_boundary(points[self.outer]), weights=weights)
            self.flipped = self._flips()
        self.locator = _Locator(self.uv, lt)
        self.distance = dist[verts]

    def _flips(self) -> int:
        p = self.uv[self.tris[: len(self.tri_ids)]]
        area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
        return int(min(np.count_nonzero(area <= 0.0), np.count_nonzero(area >= 0.0)))

    def to3d(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64)
        shape = uv.shape[:-1]
        t, b = self.locator.locate(uv.reshape(-1, 2))
        return np.einsum("ij,ijk->ik", b, self.points[self.tris[t]]).reshape(shape + (3,))

    def uv_of_vertex(self, source_vertex: int) -> np.ndarray:
        at = np.flatnonzero(self.vertices == int(source_vertex))
        if not len(at):
            raise ValueError("vertex outside the face chart")
        return self.uv[int(at[0])]

    def uv_of_point(self, p) -> np.ndarray:
        """Flat point under a 3D point near the surface: the closest chart triangle, by its barycentric weights."""
        p = np.asarray(p, dtype=np.float64)
        near = np.argsort(np.linalg.norm(self.points[: self.real] - p, axis=1))[:8]
        cand = np.flatnonzero(np.isin(self.tris, near).any(axis=1))
        best, best_uv = math.inf, self.uv[near[0]]
        for t in cand.tolist():
            a, b, c = self.points[self.tris[t]]
            e0, e1, d = b - a, c - a, p - a
            m = np.array([[e0 @ e0, e0 @ e1], [e0 @ e1, e1 @ e1]])
            try:
                s, r = np.linalg.solve(m, [d @ e0, d @ e1])
            except np.linalg.LinAlgError:
                continue
            s, r = min(max(s, 0.0), 1.0), min(max(r, 0.0), 1.0)
            if s + r > 1.0:
                s, r = s / (s + r), r / (s + r)
            q = a + s * e0 + r * e1
            dd = float(np.linalg.norm(p - q))
            if dd < best:
                ua, ub, uc = self.uv[self.tris[t]]
                best, best_uv = dd, ua + s * (ub - ua) + r * (uc - ua)
        return np.asarray(best_uv)

    def pull(self, uv: np.ndarray, move3d: np.ndarray) -> np.ndarray:
        """Flat moves for surface moves: each through the 3D-to-flat map of the triangle the point lies in."""
        t, _b = self.locator.locate(uv)
        P = self.points[self.tris[t]]
        U = self.uv[self.tris[t]]
        e = np.stack((P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=2)  # (n, 3, 2)
        f = np.stack((U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]), axis=2)  # (n, 2, 2)
        g = np.einsum("nki,nkj->nij", e, e)
        det = g[:, 0, 0] * g[:, 1, 1] - g[:, 0, 1] * g[:, 1, 0]
        det = np.where(np.abs(det) > 1e-300, det, 1e-300)
        inv = np.stack((np.stack((g[:, 1, 1], -g[:, 0, 1]), 1), np.stack((-g[:, 1, 0], g[:, 0, 0]), 1)), 1) / det[:, None, None]
        coef = np.einsum("nij,nkj,nk->ni", inv, e, move3d)  # move in the triangle's edge basis
        return np.einsum("nij,nj->ni", f, coef)


# --------------------------------------------------------------------------- the stored layout

SKELETON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_skeleton.json")
SPAN_SAMPLES = 12  # curve samples per stretch between two stored points
LEAST = 1  # a side or a ring stack keeps at least one quad


def _mirror_name(name: str) -> str:
    return name[:-2] + "_R" if name.endswith("_L") else name


def _flip(item: str) -> str:
    return item[1:] if item.startswith("-") else "-" + item


def _mirror_item(item: str) -> str:
    sign = "-" if item.startswith("-") else ""
    return sign + _mirror_name(item.lstrip("-"))


def _mirror_cycle(sides: list[list[str]]) -> list[list[str]]:
    """A boundary walk seen in a mirror runs the other way: reverse the walk and every piece of it."""
    return [[_flip(_mirror_item(e)) for e in reversed(side)] for side in reversed(sides)]


def load_skeleton(path: str | None = None) -> dict:
    """The stored face layout with every _L element mirrored to _R."""
    with open(path or SKELETON, encoding="utf-8") as f:
        data = json.load(f)
    for key in ("landmarks", "points"):
        for name, (x, y) in list(data[key].items()):
            if name.endswith("_L"):
                data[key][_mirror_name(name)] = [-x, y]
    for key in ("loops", "lines"):
        for name, pts in list(data[key].items()):
            if name.endswith("_L"):
                data[key][_mirror_name(name)] = [_mirror_name(p) for p in pts]
    edges = {}
    for name, (curve, a, b, n) in data["edges"].items():
        edges[name] = {"curve": curve, "from": a, "to": b, "n": n, "back": False}
        if name.endswith("_L"):
            # A mirrored curve of its own keeps its order; a curve on the middle line comes back reversed.
            edges[_mirror_name(name)] = {"curve": _mirror_name(curve), "from": _mirror_name(a), "to": _mirror_name(b), "n": n, "back": not curve.endswith("_L")}
    data["edges"] = edges
    patches = {}
    for name, p in data["patches"].items():
        patches[name] = dict(p)
        if name.endswith("_L"):
            q = dict(p)
            if "grid" in p:
                q["grid"] = _mirror_cycle(p["grid"])
            else:
                q["ring"] = [_mirror_cycle([loop])[0] for loop in p["ring"]]
            if "feature" in q:
                q["feature"] = _mirror_name(q["feature"])
            patches[_mirror_name(name)] = q
    data["patches"] = patches
    return data


def skeleton_numbers(path: str | None = None) -> dict:
    """How much the stored layout holds."""
    with open(path or SKELETON, encoding="utf-8") as f:
        raw = json.load(f)
    names = {e[3] for e in raw["edges"].values()} | {p["rows"] for p in raw["patches"].values() if "rows" in p}
    return {
        "stored places (x, y pairs, one half and the middle)": len(raw["points"]) + len(raw["landmarks"]),
        "count names": len(names),
        "chosen from the budget": len(names) - len(raw["derived"]),
        "fixed by shared sides": len(raw["derived"]),
        "size and ring-shape factors": sum(len(p["size"]) if isinstance(p["size"], list) else 1 for p in raw["patches"].values()) + sum(1 for p in raw["patches"].values() if "aspect" in p),
        "patches (one half and the middle)": len(raw["patches"]),
    }


def _catmull(points: np.ndarray, closed: bool) -> np.ndarray:
    """Centripetal Catmull-Rom spline through the points (Catmull and Rom 1974); SPAN_SAMPLES per stretch."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    ext = np.vstack((p[-1:], p, p[:2])) if closed else np.vstack((2 * p[0] - p[1], p, 2 * p[-1] - p[-2]))
    out = []
    spans = n if closed else n - 1
    for i in range(spans):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t0 = 0.0
        t1 = t0 + max(float(np.linalg.norm(p1 - p0)), 1e-9) ** 0.5
        t2 = t1 + max(float(np.linalg.norm(p2 - p1)), 1e-9) ** 0.5
        t3 = t2 + max(float(np.linalg.norm(p3 - p2)), 1e-9) ** 0.5
        for t in np.linspace(t1, t2, SPAN_SAMPLES, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    if not closed:
        out.append(p[-1])
    return np.asarray(out)


# --------------------------------------------------------------------------- placing it


class Warp:
    """Thin-plate spline from the stored landmark places to the target's (Bookstein 1989), lightly smoothed."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, smooth: float = 1e-3):
        self.src = np.asarray(src, dtype=np.float64)
        n = len(self.src)
        k = self._kernel(self.src, self.src) + smooth * np.eye(n)
        p = np.hstack((np.ones((n, 1)), self.src))
        a = np.zeros((n + 3, n + 3))
        a[:n, :n], a[:n, n:], a[n:, :n] = k, p, p.T
        rhs = np.zeros((n + 3, 2))
        rhs[:n] = dst
        self.coef = np.linalg.lstsq(a, rhs, rcond=None)[0]

    @staticmethod
    def _kernel(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return np.where(r2 > 1e-30, 0.5 * r2 * np.log(np.maximum(r2, 1e-30)), 0.0)

    def __call__(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        shape = q.shape
        q = q.reshape(-1, 2)
        n = len(self.src)
        out = self._kernel(q, self.src) @ self.coef[:n] + self.coef[n] + q @ self.coef[n + 1:]
        return out.reshape(shape)


class Placed:
    """The stored layout laid on a target chart: every edge as a flat polyline (chart coordinates)."""

    def __init__(self, data: dict, chart: Chart, landmarks: dict, mirror: bool = True):
        self.data, self.chart = data, chart
        uv = {k: chart.uv_of_point(p) for k, p in landmarks.items() if k in data["landmarks"]}
        if "eye_L" not in uv or "eye_R" not in uv:
            raise ValueError("the face layout needs both eye centres")
        a, b = uv["eye_R"], uv["eye_L"]
        d = b - a
        s = 1.0 / float(np.linalg.norm(d))
        c, si = d[0] * s, d[1] * s
        self.rot = np.array([[c, si], [-si, c]]) * s
        self.mid = (a + b) / 2
        canon = {k: (v - self.mid) @ self.rot.T for k, v in uv.items()}
        # A chart can come out mirrored: the mouth, chin and nose must be below the eyes.
        below = [canon[k][1] for k in ("mouth_L", "mouth_R", "chin", "nose_tip") if k in canon]
        self.flip = bool(below) and float(np.mean(below)) > 0.0
        if self.flip:
            canon = {k: v * np.array([1.0, -1.0]) for k, v in canon.items()}
        if mirror:  # the model's middle plane: pairs averaged across it, middle points put on it
            for k in list(canon):
                if k.endswith("_L") and _mirror_name(k) in canon:
                    m = 0.5 * (canon[k] + canon[_mirror_name(k)] * np.array([-1.0, 1.0]))
                    canon[k], canon[_mirror_name(k)] = m, m * np.array([-1.0, 1.0])
                elif not k.endswith(("_L", "_R")):
                    canon[k] = canon[k] * np.array([0.0, 1.0])
        self.landmarks_canon = canon
        names = sorted(canon)
        self.warp = Warp(np.asarray([data["landmarks"][k] for k in names]), np.asarray([canon[k] for k in names]))
        self.curves = {}
        for key, closed in (("loops", True), ("lines", False)):
            for name, pts in data[key].items():
                dense = _catmull(np.asarray([data["points"][p] for p in pts]), closed)
                at = {p: i * SPAN_SAMPLES for i, p in enumerate(pts)}
                self.curves[name] = (self.to_uv(self.warp(dense)), at, closed)
        self.edges = {name: self._edge(e) for name, e in data["edges"].items()}

    def to_uv(self, canon: np.ndarray) -> np.ndarray:
        q = np.asarray(canon, dtype=np.float64) * (np.array([1.0, -1.0]) if self.flip else 1.0)
        return q @ np.linalg.inv(self.rot).T + self.mid

    def _edge(self, e) -> np.ndarray:
        pts, at, closed = self.curves[e["curve"]]
        i, j = at[e["from"]], at[e["to"]]
        n = len(pts)
        if e["back"]:
            idx = (i - np.arange(((i - j) % n if closed else i - j) + 1)) % n
        else:
            idx = (i + np.arange(((j - i) % n if closed else j - i) + 1)) % n
        return pts[idx]

    def path(self, item: str) -> np.ndarray:
        line = self.edges[item.lstrip("-")]
        return line[::-1] if item.startswith("-") else line

    def length3d(self, item: str) -> float:
        p = self.chart.to3d(self.path(item))
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


# --------------------------------------------------------------------------- counts from a budget


def _sides(patch: dict) -> list[list[str]]:
    return patch["grid"] if "grid" in patch else patch["ring"]


def _sum(counts: dict, data: dict, side: list[str]) -> int:
    return sum(counts[data["edges"][e.lstrip("-")]["n"]] for e in side)


def derive(counts: dict, data: dict) -> dict:
    out = dict(counts)
    for name, terms in data["derived"].items():
        out[name] = sum(k * out[v] for v, k in terms.items())
    return out


def check_counts(counts: dict, data: dict) -> list[str]:
    """Every shared side whole and matching: opposite sides of a grid equal, a ring's two loops equal."""
    bad = []
    for name, p in data["patches"].items():
        s = [_sum(counts, data, side) for side in _sides(p)]
        if "grid" in p and (s[0] != s[2] or s[1] != s[3]):
            bad.append(f"{name}: sides {s}")
        if "ring" in p and s[0] != s[1]:
            bad.append(f"{name}: loops {s}")
    bad += [f"{k} = {v}" for k, v in counts.items() if v < LEAST]
    return bad


def faces_of(counts: dict, data: dict) -> float:
    total = 0.0
    for p in data["patches"].values():
        s = [_sum(counts, data, side) for side in _sides(p)]
        total += s[0] * s[1] if "grid" in p else s[0] * counts[p["rows"]]
    return total


def targets(placed: Placed, h: float) -> tuple[dict, dict]:
    """Wanted count per name (not whole yet) and how much it weighs, for an edge size `h` on the cheek."""
    data = placed.data
    size_at = {}
    for p in data["patches"].values():
        for k, side in enumerate(_sides(p)):
            f = p["size"][min(k, 1)] if isinstance(p["size"], list) else p["size"]
            for e in side:
                size_at.setdefault(e.lstrip("-"), []).append(f)
    want = {}
    for name, e in data["edges"].items():
        want.setdefault(e["n"], []).append(placed.length3d(name) / (h * float(np.mean(size_at.get(name, [1.0])))))
    for p in data["patches"].values():
        if "rows" in p:
            a = placed.chart.to3d(np.vstack([placed.path(e) for e in p["ring"][0]]))
            b = placed.chart.to3d(np.vstack([placed.path(e) for e in p["ring"][1]]))
            width = float(np.mean(np.min(np.linalg.norm(a[:, None] - b[None], axis=2), axis=1)))
            want.setdefault(p["rows"], []).append(width / (p.get("aspect", 1.0) * h * float(np.mean(p["size"]))))
    weight = {k: float(len(v)) for k, v in want.items()}
    want = {k: float(np.mean(v)) for k, v in want.items()}
    for k, (wanted, pull) in data.get("rows_first", {}).items():  # rings the view needs most (the eyes) come first
        if k in want and want[k] < wanted:
            want[k], weight[k] = float(wanted), weight[k] * pull
    return want, weight


def solve_counts(want: dict, weight: dict, data: dict) -> dict:
    """Whole counts closest to `want` (relative squared error) with every shared side matching: start from the
    rounded wishes of the freely chosen names, then single and paired steps while any lowers the error."""
    free = [k for k in want if k not in data["derived"]]

    least = data.get("rows_least", {})

    def cost(c):
        full = derive(c, data)
        if any(v < least.get(k, LEAST) for k, v in full.items()):
            return math.inf
        return sum(weight[k] * ((full[k] - want[k]) / max(want[k], 1.0)) ** 2 for k in want)

    best = {k: max(least.get(k, LEAST), int(round(want[k]))) for k in free}
    best_cost = cost(best)
    def short(c):
        return sum(max(0, least.get(k, LEAST) - v) for k, v in derive(c, data).items())

    while not math.isfinite(best_cost):  # a derived side came out empty: the single step that fills it most
        trial = min(({**best, k: best[k] + s} for k in free for s in (1, -1) if best[k] + s >= least.get(k, LEAST)), key=short)
        if short(trial) >= short(best):
            raise ValueError("face layout counts: no whole counts fill every side")
        best = trial
        best_cost = cost(best)
    moves = [((k, s),) for k in free for s in (1, -1, 2, -2)]
    moves += [((a, sa), (b, sb)) for i, a in enumerate(free) for b in free[i + 1:] for sa in (1, -1) for sb in (1, -1)]
    improved = True
    while improved:
        improved = False
        for m in moves:
            trial = dict(best)
            for k, s in m:
                trial[k] += s
            c = cost(trial)
            if c < best_cost - 1e-12:
                best, best_cost, improved = trial, c, True
    return derive(best, data)


def choose_counts(placed: Placed, budget: int) -> tuple[dict, float]:
    """Counts whose face total is near `budget`; returns (counts, cheek edge size)."""
    data = placed.data
    want, _weight = targets(placed, 1.0)
    h = math.sqrt(faces_of(want, data) / max(budget, 1))
    counts = {}
    for _ in range(6):
        want, weight = targets(placed, h)
        counts = solve_counts(want, weight, data)
        got = faces_of(counts, data)
        if abs(got - budget) <= 0.03 * budget:
            break
        h *= math.sqrt(got / budget)
    bad = check_counts(counts, data)
    if bad:
        raise ValueError("face layout counts do not match: " + "; ".join(bad))
    return counts, h
