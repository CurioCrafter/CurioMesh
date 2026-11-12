# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Ring family: nested closed rings and straight spokes round a seed, laid on the source surface.

The rings are level lines of the distance along the surface from the seed, so they close and nest by construction.
Every ring is resampled to the same N points and point j of every ring sits on spoke j, so the result is an N x K grid
bent into a ring: one spoke count throughout and no pole inside. Band widths grow outward by `growth`, so the family is
finest at the seed (hand-made heads step 1.1 to 1.3 between neighbouring rings, bench/topology_research/HEAD_LAYOUTS.md).

Interface (what stage 2 calls):

    family = build(co, tris, seed, spokes, rings, growth=1.2, reach=None, end=None, smooth=2.0, relax=6, project=None)

    co, tris  the source: (V, 3) points and (T, 3) triangles (triangulate quads first).
    seed      Seed("point", p): a point on (or near) the surface; the N-sided hole inside ring 0 is left open.
              Seed("curve", pts): a closed curve round a feature (points in order); ring 0 is the curve laid on the
              surface, rings go outward only (the side away from the curve's smaller inside).
              Seed("border", p): the open border loop of the source nearest p; ring 0 is that border.
    spokes    N, the points on every ring.
    rings     K, the bands of quads; the family has K + 1 rings and N * K quads.
    growth    each band is this many times wider than the one inside it (1.0: even).
    reach     surface distance from the seed to the last ring. Tube mode: None.
    end       tube mode: a second curve or border seed; the rings run from `seed` (ring 0) to `end` (ring K) along the
              part between them, the same N on every ring.
    smooth    heat-method time in mean edge lengths (t = (smooth h)^2). Higher gives smoother rings on noisy scans.
    relax     rounds of the light relax along the surface (0: none).
    project   callable (M, 3) -> (M, 3) closest points on the source; default plain NumPy on the area used.

    returns Family: points (M, 3) with ring k, spoke j at k * N + j; quads (Q, 4) with quad (k, j) =
    (k, j), (k, j + 1), (k + 1, j + 1), (k + 1, j), turned to face the way the source faces; inner and outer, the
    first and last rings as ordered vertex loops; rings, the bands actually built (fewer than asked when it stopped);
    stop, "" or why it stopped early ("split": a level line fell apart, "border": it ran into an open border or the
    edge of the area searched, "surface": the surface ended before the reach, "fold": a band would fold); per ring
    (K + 1 entries) level, length, closed; per band (K entries) width (mean spoke step) and folded quads; area, per
    source vertex, True between the first and the last ring (what the family covers).

`section(co, tris, point, normal)` gives a closed curve round a tube (the plane cut nearest `point`), for tube ends.

Distance: the heat method (Crane, Weischedel and Wardetzky 2013, "Geodesics in Heat"): one short heat step from the
seed, the normalised gradient, then a Poisson solve; a longer step smooths the distance so level lines do not wobble
with scan noise. Tubes use the share dA / (dA + dB) of the two end distances. Level lines by marching triangles
(Lorensen and Cline 1987, in 2D). Spokes follow the distance's gradient: each spoke point is carried to the nearest
point of the next ring, then the steps along a ring are kept forward and partly evened so spokes never cross.
Plain NumPy.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .checks import folded_quads
from .patch import _cg

EVEN = 0.25  # share of every spoke step pulled toward the even step along its ring
SPLIT = 0.25  # a second level line this long (share of the main one) means the ring fell apart
REGION = 1.5  # the area searched reaches this many times `reach` round the seed (straight-line distance)
MOST_CG = 20000  # solver rounds: only stops a solve that cannot settle from running for ever


@dataclass
class Seed:
    kind: str  # "point", "curve" or "border"
    points: np.ndarray


@dataclass
class Family:
    points: np.ndarray
    quads: np.ndarray
    spokes: int
    rings: int
    inner: np.ndarray
    outer: np.ndarray
    stop: str = ""
    level: list = field(default_factory=list)
    length: list = field(default_factory=list)
    closed: list = field(default_factory=list)
    width: list = field(default_factory=list)
    folded: list = field(default_factory=list)
    area: np.ndarray | None = None  # per source vertex: inside the family (between its first and last ring)


# ------------------------------------------------------------------------------------------------ mesh pieces


def _edges(tris: np.ndarray) -> np.ndarray:
    e = np.sort(np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1)
    return np.unique(e, axis=0)


def _neighbours(count: int, edges: np.ndarray):
    a = np.concatenate((edges[:, 0], edges[:, 1]))
    b = np.concatenate((edges[:, 1], edges[:, 0]))
    order = np.argsort(a, kind="stable")
    start = np.searchsorted(a[order], np.arange(count + 1))
    return start, b[order]


def _components(count: int, edges: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Label of each vertex's connected piece using only edges between kept vertices; -1 where not kept."""
    label = np.where(keep, np.arange(count), -1)
    e = edges[keep[edges[:, 0]] & keep[edges[:, 1]]]
    while True:  # min-label spreading; rounds grow with the piece's width in edges
        low = np.minimum(label[e[:, 0]], label[e[:, 1]])
        new = label.copy()
        np.minimum.at(new, e[:, 0], low)
        np.minimum.at(new, e[:, 1], low)
        new[keep] = new[new[keep]]  # jump to the label's own label
        if np.array_equal(new, label):
            return label
        label = new


def _nearest_vertex(co: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.empty(len(q), np.int64)
    block = max(1, 2_000_000 // max(len(co), 1))  # keeps the distance table near 50 MB
    for s in range(0, len(q), block):
        d = ((q[s:s + block, None, :] - co[None]) ** 2).sum(-1)
        out[s:s + block] = d.argmin(1)
    return out


def _closest_on_triangles(q, a, b, c):
    """Exact closest points of q (M, 3) on triangles a, b, c (M, C, 3); returns (M, C, 3) points."""
    q = q[:, None, :]
    n = np.cross(b - a, c - a)
    nn = np.maximum((n * n).sum(-1, keepdims=True), 1e-300)
    p = q - ((q - a) * n).sum(-1, keepdims=True) / nn * n
    inside = ((np.cross(b - a, p - a) * n).sum(-1) >= 0) & ((np.cross(c - b, p - b) * n).sum(-1) >= 0) & ((np.cross(a - c, p - c) * n).sum(-1) >= 0)
    best, best_d = p, np.where(inside, ((p - q) ** 2).sum(-1), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        uv = v - u
        t = np.clip(((q - u) * uv).sum(-1, keepdims=True) / np.maximum((uv * uv).sum(-1, keepdims=True), 1e-300), 0.0, 1.0)
        s = u + t * uv
        d = ((s - q) ** 2).sum(-1)
        better = d < best_d
        best = np.where(better[..., None], s, best)
        best_d = np.where(better, d, best_d)
    return best, best_d


def projector(co: np.ndarray, tris: np.ndarray):
    """A plain-NumPy `project`: closest point among the triangles round the nearest source vertex."""
    count = len(co)
    owner = np.repeat(np.arange(len(tris)), 3)
    corner = tris.reshape(-1)
    order = np.argsort(corner, kind="stable")
    start = np.searchsorted(corner[order], np.arange(count + 1))
    width = max(int(np.diff(start).max(initial=1)), 1)
    table = np.full((count, width), -1, np.int64)
    rank = np.arange(len(corner)) - start[corner[order]]
    table[corner[order], rank] = owner[order]

    def project(q):
        q = np.asarray(q, np.float64).reshape(-1, 3)
        cand = table[_nearest_vertex(co, q)]
        t = tris[np.maximum(cand, 0)]
        pts, d = _closest_on_triangles(q, co[t[..., 0]], co[t[..., 1]], co[t[..., 2]])
        d = np.where(cand >= 0, d, np.inf)
        return pts[np.arange(len(q)), d.argmin(1)]

    return project


def _vertex_normals(co, tris):
    n = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])
    out = np.zeros_like(co)
    for k in range(3):
        np.add.at(out, tris[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


# ------------------------------------------------------------------------------------------------ distance


def _laplace(co, tris):
    """Cotan weights per edge (the stiffness of linear elements) and lumped vertex areas."""
    rows, cols, vals = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = co[tris[:, j]] - co[tris[:, i]], co[tris[:, k]] - co[tris[:, i]]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-300)
        rows.append(tris[:, j])
        cols.append(tris[:, k])
        vals.append(0.5 * cot)
    a, b, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    area = 0.5 * np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1)
    mass = np.bincount(tris.reshape(-1), np.repeat(area / 3.0, 3), minlength=len(co))
    return a, b, v, mass, area


def _heat_distance(co, tris, sources, smooth):
    """Distance along the surface from the source vertices (Crane, Weischedel and Wardetzky 2013)."""
    n = len(co)
    a, b, w, mass, area = _laplace(co, tris)
    diag_k = np.bincount(a, w, n) + np.bincount(b, w, n)

    def stiff(x):  # K x, K positive semi-definite
        d = (x[a] - x[b]) * w[:, None]
        return np.stack([np.bincount(a, d[:, c], n) - np.bincount(b, d[:, c], n) for c in range(x.shape[1])], 1)

    h = float(np.mean(np.linalg.norm(co[tris[:, 0]] - co[tris[:, 1]], axis=1)))
    t = (smooth * h) ** 2
    rhs = np.zeros((n, 1))
    rhs[sources, 0] = 1.0
    diag = np.maximum(mass + t * diag_k, 0.1 * mass + 1e-30)
    u = _cg(lambda x: mass[:, None] * x + t * stiff(x), rhs, diag, rhs.copy(), MOST_CG, 1e-10)[:, 0]
    # the unit field pointing away from the source, per triangle
    p0, p1, p2 = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    twice = np.maximum(2.0 * area, 1e-300)[:, None]
    grad = (u[tris[:, 0], None] * np.cross(nrm, p2 - p1) + u[tris[:, 1], None] * np.cross(nrm, p0 - p2) + u[tris[:, 2], None] * np.cross(nrm, p1 - p0)) / twice
    x = -grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-300)
    # b_i = integral of X . grad(hat_i): per triangle 0.5 X . (n x opposite edge)
    div = np.zeros(n)
    for i, (e0, e1) in enumerate(((p2, p1), (p0, p2), (p1, p0))):
        np.add.at(div, tris[:, i], 0.5 * (x * np.cross(nrm, e0 - e1)).sum(1))
    free = np.ones(n, bool)
    free[sources] = False

    def stiff_free(y):
        full = np.zeros((n, y.shape[1]))
        full[free] = y
        return stiff(full)[free]

    dist = np.zeros(n)
    if free.any():
        dk = np.maximum(diag_k[free], 1e-12 * max(float(diag_k.max()), 1e-30))
        dist[free] = _cg(stiff_free, div[free][:, None], dk, np.zeros((int(free.sum()), 1)), MOST_CG, 1e-9)[:, 0]
    return dist, h


# ------------------------------------------------------------------------------------------------ level lines


def level_lines(co, tris, f, c):
    """Level lines f = c on a triangle mesh: list of (points (P, 3), closed). Marching triangles."""
    above = f >= c
    count = above[tris].sum(1)
    cut = tris[(count == 1) | (count == 2)]
    if not len(cut):
        return []
    keys, segs = {}, []
    for tri in cut.tolist():
        ends = []
        for i in range(3):
            u, v = tri[i], tri[(i + 1) % 3]
            if above[u] != above[v]:
                ends.append((u, v) if u < v else (v, u))
        s = len(segs)
        segs.append(ends)
        for e in ends:
            keys.setdefault(e, []).append(s)

    def point(e):
        u, v = e
        t = (c - f[u]) / (f[v] - f[u])
        return co[u] + t * (co[v] - co[u])

    used = np.zeros(len(segs), bool)
    out = []
    for s0 in range(len(segs)):
        if used[s0]:
            continue
        # walk both ways from s0
        used[s0] = True
        chain = [segs[s0][0], segs[s0][1]]
        closed = False
        for direction in (1, 0):
            while True:
                e = chain[-1] if direction else chain[0]
                nxt = [s for s in keys[e] if not used[s]]
                if not nxt:
                    if e == (chain[0] if direction else chain[-1]) and len(chain) > 2:
                        closed = True
                    break
                s = nxt[0]
                used[s] = True
                other = segs[s][0] if segs[s][1] == e else segs[s][1]
                if direction:
                    chain.append(other)
                else:
                    chain.insert(0, other)
            if closed:
                break
        if closed and chain[0] == chain[-1]:
            chain = chain[:-1]
        out.append((np.asarray([point(e) for e in chain]), closed))
    return out


def _loop_length(p, closed=True):
    d = np.linalg.norm(np.diff(np.vstack((p, p[:1])) if closed else p, axis=0), axis=1)
    return float(d.sum()), d


def _resample(p, s):
    """Points at arclengths s (any real; wraps) on the closed polyline p."""
    total, d = _loop_length(p)
    cum = np.concatenate(([0.0], np.cumsum(d)))
    s = np.mod(s, total)
    i = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(p) - 1)
    t = (s - cum[i]) / np.maximum(d[i], 1e-300)
    return p[i] + t[:, None] * (p[(i + 1) % len(p)] - p[i])


def _arclength_of(p, q):
    """Arclength on closed polyline p of the closest point to each q."""
    total, d = _loop_length(p)
    a, b = p, np.roll(p, -1, axis=0)
    ab = b - a
    t = np.clip(((q[:, None] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300)[None], 0, 1)
    dist = ((a[None] + t[..., None] * ab[None] - q[:, None]) ** 2).sum(-1)
    k = dist.argmin(1)
    cum = np.concatenate(([0.0], np.cumsum(d)))
    return cum[k] + t[np.arange(len(q)), k] * d[k], total


def _next_ring(prev, loop, spokes):
    """Carry each spoke point of `prev` to the nearest point of `loop`, keep the steps forward and partly even."""
    s, total = _arclength_of(loop, prev)
    steps = np.mod(np.diff(np.append(s, s[0])), total)
    if (steps < 0.5 * total).sum() < spokes / 2:  # the loop runs the other way round
        loop = loop[::-1].copy()
        s, total = _arclength_of(loop, prev)
        steps = np.mod(np.diff(np.append(s, s[0])), total)
    even = total / spokes
    steps = np.clip(steps, 0.25 * even, 4.0 * even)  # a step that went backward (a crossing) is clipped forward
    steps *= total / steps.sum()
    steps = (1.0 - EVEN) * steps + EVEN * even
    at = s[0] + np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    return _resample(loop, at)


# ------------------------------------------------------------------------------------------------ seeds


def _dijkstra(start, goal, co, nb_start, nb):
    best = {start: 0.0}
    back = {}
    heap = [(0.0, start)]
    while heap:
        d, v = heapq.heappop(heap)
        if v == goal:
            break
        if d > best.get(v, np.inf):
            continue
        for u in nb[nb_start[v]:nb_start[v + 1]].tolist():
            nd = d + float(np.linalg.norm(co[u] - co[v]))
            if nd < best.get(u, np.inf):
                best[u], back[u] = nd, v
                heapq.heappush(heap, (nd, u))
    path, v = [goal], goal
    while v != start:
        v = back[v]
        path.append(v)
    return path[::-1]


def _densify(p, step):
    out = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        k = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.extend(a + (b - a) * (i / k) for i in range(k))
    return np.asarray(out)


def _curve_chain(co, curve, nb_start, nb, h):
    """A closed vertex path of the source along the curve (shortest paths between the curve's nearest vertices)."""
    snapped = _nearest_vertex(co, _densify(curve, 0.5 * h))
    keep = np.append(snapped[1:] != snapped[:-1], snapped[-1] != snapped[0])
    snapped = snapped[keep]
    chain = []
    for a, b in zip(snapped, np.roll(snapped, -1)):
        chain.extend(_dijkstra(int(a), int(b), co, nb_start, nb)[:-1])
    return np.unique(np.asarray(chain, np.int64))


def _border_loops(tris):
    e = np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]))
    key = np.sort(e, axis=1)
    _u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    once = e[cnt[inv.reshape(-1)] == 1]
    nxt = {int(a): int(b) for a, b in once}
    loops, seen = [], set()
    for v in nxt:
        if v in seen:
            continue
        loop = [v]
        seen.add(v)
        while nxt.get(loop[-1]) is not None and nxt[loop[-1]] not in seen:
            loop.append(nxt[loop[-1]])
            seen.add(loop[-1])
        loops.append(np.asarray(loop))
    return loops


def section(co, tris, point, normal):
    """The closed plane cut of the source nearest `point` (plane through `point` across `normal`): a tube end."""
    co, tris = np.asarray(co, np.float64), np.asarray(tris, np.int64)
    point, normal = np.asarray(point, np.float64), np.asarray(normal, np.float64)
    lines = [p for p, closed in level_lines(co, tris, (co - point) @ normal, 0.0) if closed]
    if not lines:
        raise ValueError("the plane does not cut a closed loop")
    return min(lines, key=lambda p: float(np.linalg.norm(p - point, axis=1).min()))


def _seed_setup(co, tris, edges, nb_start, nb, seed, h):
    """(seed vertices, ring 0 points or None for a point seed, vertices on the seed's inside)."""
    pts = np.asarray(seed.points, np.float64).reshape(-1, 3)
    inside = np.zeros(len(co), bool)
    if seed.kind == "point":
        return _nearest_vertex(co, pts[:1]), None, inside
    if seed.kind == "border":
        loops = _border_loops(tris)
        if not loops:
            raise ValueError("the source has no open border")
        loop = min(loops, key=lambda lp: float(np.linalg.norm(co[lp] - pts[0], axis=1).min()))
        return loop, co[loop], inside
    if seed.kind != "curve":
        raise ValueError(f"unknown seed kind {seed.kind!r}")
    chain = _curve_chain(co, pts, nb_start, nb, h)
    keep = np.ones(len(co), bool)
    keep[chain] = False
    label = _components(len(co), edges, keep)
    touch = np.zeros(len(co), bool)
    touch[nb[np.isin(np.repeat(np.arange(len(co)), np.diff(nb_start)), chain)]] = True
    pieces = np.unique(label[touch & keep])
    if len(pieces) > 1:  # the outside is the biggest piece next to the curve; the rest is its inside
        sizes = np.asarray([(label == p).sum() for p in pieces])
        for p in pieces[np.argsort(sizes)[:-1]]:
            inside |= label == p
    return chain, pts, inside


# ------------------------------------------------------------------------------------------------ the family


def _sub(co, tris, keep):
    """The triangles with all corners kept, renumbered; (points, triangles, old index of each new point)."""
    t = tris[keep[tris].all(1)]
    used = np.unique(t)
    remap = np.full(len(co), -1, np.int64)
    remap[used] = np.arange(len(used))
    return co[used], remap[t], used


def _levels(kind, rings, growth, reach, h):
    widths = growth ** np.arange(rings, dtype=np.float64)
    if kind == "tube":
        return np.concatenate(([0.0], np.cumsum(widths))) / widths.sum()
    first = 1.0 if kind == "point" else 0.0  # a point seed's ring 0 sits one first-band width out
    w = reach / (first + widths.sum())
    return first * w + np.concatenate(([0.0], np.cumsum(widths))) * w


def _relax(grid, fixed_rows, project, rounds):
    """Even the spokes along each free ring: every point moves halfway to the middle of its two ring neighbours, along
    the ring only (the part across the ring is dropped, so rings keep their level and do not shrink), then onto the
    source. Tangential smoothing as in Botsch and Kobbelt 2004, restricted to the ring."""
    for _ in range(rounds):
        out = grid.copy()
        for k in range(len(grid)):
            if k in fixed_rows:
                continue
            p, before, after = grid[k], np.roll(grid[k], 1, 0), np.roll(grid[k], -1, 0)
            tangent = after - before
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-30)
            move = 0.5 * (0.5 * (before + after) - p)
            out[k] = p + (move * tangent).sum(1, keepdims=True) * tangent
        grid = project(out.reshape(-1, 3)).reshape(grid.shape)
    return grid


def _quads(k1, n):
    k, j = np.meshgrid(np.arange(k1 - 1), np.arange(n), indexing="ij")
    k, j = k.reshape(-1), j.reshape(-1)
    j2 = (j + 1) % n
    return np.stack((k * n + j, k * n + j2, (k + 1) * n + j2, (k + 1) * n + j), 1)


def _main_loop(lines):
    """The ring at one level: (points, why not) where why is "" when it is one closed loop."""
    if not lines:
        return None, "surface"
    lengths = [_loop_length(p, closed)[0] for p, closed in lines]
    order = np.argsort(lengths)[::-1]
    p, closed = lines[order[0]]
    if not closed:
        return None, "border"
    if len(order) > 1 and lengths[order[1]] > SPLIT * lengths[order[0]]:
        return None, "split"
    return p, ""


def build(co, tris, seed: Seed, spokes: int, rings: int, growth: float = 1.2, reach: float | None = None, end: Seed | None = None,
          smooth: float = 2.0, relax: int = 6, project=None) -> Family:
    co, tris = np.asarray(co, np.float64), np.asarray(tris, np.int64).reshape(-1, 3)
    n, rings = int(spokes), int(rings)
    if n < 3 or rings < 1:
        raise ValueError("a ring family needs at least 3 spokes and 1 ring")
    if end is None and not (reach and reach > 0):
        raise ValueError("give `reach` (or `end` for a tube)")
    edges = _edges(tris)
    nb_start, nb = _neighbours(len(co), edges)
    h = float(np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1).mean())
    src, ring0, inside = _seed_setup(co, tris, edges, nb_start, nb, seed, h)

    if end is None:  # the area searched: the piece round the seed within REGION x reach, minus the seed's inside
        near = np.full(len(co), np.inf)
        step = max(1, 2_000_000 // len(co))
        for s in range(0, len(src), step):
            near = np.minimum(near, np.sqrt(((co[:, None] - co[src[s:s + step]][None]) ** 2).sum(-1)).min(1))
        keep = (near <= REGION * reach + 3.0 * h) & ~inside
        label = _components(len(co), edges, keep)
        keep &= np.isin(label, np.unique(label[src]))
        sco, stris, old = _sub(co, tris, keep)
        remap = np.full(len(co), -1, np.int64)
        remap[old] = np.arange(len(old))
        if (remap[src] < 0).all():
            raise ValueError("the seed has no surface round it")
        f, _h = _heat_distance(sco, stris, remap[src][remap[src] >= 0], smooth)
        levels = _levels(seed.kind, rings, growth, reach, h)
    else:  # tube: only the part between the two ends; rings at shares of dA / (dA + dB)
        src_b, ring_k, _inside_b = _seed_setup(co, tris, edges, nb_start, nb, end, h)
        cut = np.ones(len(co), bool)
        cut[src] = cut[src_b] = False
        label = _components(len(co), edges, cut)
        vert = np.repeat(np.arange(len(co)), np.diff(nb_start))
        next_a = np.unique(label[nb[np.isin(vert, src)]])
        next_b = np.unique(label[nb[np.isin(vert, src_b)]])
        between = np.intersect1d(next_a[next_a >= 0], next_b[next_b >= 0])
        if not len(between):
            raise ValueError("the two tube ends are not joined by the surface")
        keep = np.isin(label, between)
        keep[src] = keep[src_b] = True
        sco, stris, old = _sub(co, tris, keep)
        remap = np.full(len(co), -1, np.int64)
        remap[old] = np.arange(len(old))
        da, _h = _heat_distance(sco, stris, remap[src], smooth)
        db, _h = _heat_distance(sco, stris, remap[src_b], smooth)
        f = da / np.maximum(da + db, 1e-300)
        levels = _levels("tube", rings, growth, None, h)
    if project is None:
        project = projector(sco, stris)

    # rings: level lines, each carried spoke by spoke from the one inside it
    grid, stop, lengths, closed = [], "", [], []
    first = 0
    if ring0 is not None:
        r0 = project(ring0)
        total, _d = _loop_length(r0)
        grid.append(_resample(r0, np.arange(n) * total / n))
        first = 1
    for k in range(first, rings + 1):
        if end is not None and k == rings:
            loop, why = project(np.asarray(ring_k)), ""
        else:
            loop, why = _main_loop(level_lines(sco, stris, f, levels[k]))
        if why:
            stop = why
            break
        if not grid:
            total, _d = _loop_length(loop)
            grid.append(_resample(loop, np.arange(n) * total / n))
        else:
            grid.append(_next_ring(grid[-1], loop, n))
    for g in grid:
        lengths.append(_loop_length(g)[0])
        closed.append(True)
    if len(grid) < 2:
        raise ValueError(f"no ring could be built ({stop})")
    grid = np.asarray(grid)
    last = len(grid) - 1
    if relax:
        grid = _relax(grid, {0, last}, project, int(relax))

    # turn the quads to face the way the source faces, then cut off from the first band that folds
    quads = _quads(len(grid), n)
    pts = grid.reshape(-1, 3)
    nrm = _vertex_normals(sco, stris)
    qn = np.cross(pts[quads[:, 2]] - pts[quads[:, 0]], pts[quads[:, 3]] - pts[quads[:, 1]])
    under = nrm[_nearest_vertex(sco, pts[quads].mean(1))]
    if ((qn * under).sum(1) < 0).sum() > len(quads) / 2:
        quads = quads[:, ::-1].copy()
        qn = -qn
    bad = folded_quads(pts, quads.tolist()) | ((qn * under).sum(1) <= 0)
    per_band = bad.reshape(len(grid) - 1, n).sum(1)
    if per_band.any():
        keep_bands = int(np.argmax(per_band > 0))
        if keep_bands == 0:
            keep_bands = len(per_band)  # the first band itself folds: keep everything and report it
        else:
            stop = "fold"
        grid, per_band = grid[: keep_bands + 1], per_band[:keep_bands]
        quads = quads[: keep_bands * n]
        pts = grid.reshape(-1, 3)
    built = len(grid) - 1
    widths = [float(np.linalg.norm(grid[k + 1] - grid[k], axis=1).mean()) for k in range(built)]
    area = np.zeros(len(co), bool)
    area[old] = (f >= levels[0]) & (f <= levels[built])
    return Family(points=pts, quads=quads, spokes=n, rings=built, inner=np.arange(n), outer=built * n + np.arange(n), stop=stop,
                  level=[float(x) for x in levels[: built + 1]], length=lengths[: built + 1], closed=closed[: built + 1], width=widths,
                  folded=[int(x) for x in per_band], area=area)
