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
    features  put rings on the shape's creases and ridges: ring levels go first where the surface bends most across
              the rings, the rest fill in at the growth spacing, and each ring may leave its level line a little to
              follow a nearby crease all the way round (nested, never crossing). Off by default.
    match     how spokes are carried ring to ring: "nearest" (straight away from the seed, across the rings; the default
              without `end`) or "angle" (each spoke keeps its angle round the tube's axis, in a frame carried without
              turning: straight along a tube, no spiral; the default for tubes) or "length" (the order-keeping matching with
              the least total spoke length; straightest on the bust's neck, but it leans toward the short side of a
              tube whose end is cut at a slant).
    unfold    slide the corners of quads that bend past 60 degrees across a sharp crease to where they bend least.
    project   callable (M, 3) -> (M, 3) closest points on the source; default plain NumPy on the area used.

    returns Family: points (M, 3) with ring k, spoke j at k * N + j; quads (Q, 4) with quad (k, j) =
    (k, j), (k, j + 1), (k + 1, j + 1), (k + 1, j), turned to face the way the source faces; inner and outer, the
    first and last rings as ordered vertex loops; rings, the bands actually built (fewer than asked when it stopped);
    stop, "" or why it stopped early ("split": a level line fell apart, "border": it ran into an open border or the
    edge of the area searched, "surface": the surface ended before the reach, "fold": a band would fold); per ring
    (K + 1 entries) level, length, closed; per band (K entries) width (mean spoke step) and folded quads; area, per
    source vertex, True between the first and the last ring (what the family covers); distance, per source vertex,
    the value whose level lines are the rings (NaN outside the area searched).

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
FEATURE = 1.2  # a bend this many times the usual one counts as a crease or ridge worth a ring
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
    distance: np.ndarray | None = None  # per source vertex: the value whose level lines are the rings (NaN: not searched)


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


def _nearest_vertex_all(co: np.ndarray, q: np.ndarray) -> np.ndarray:
    out = np.empty(len(q), np.int64)
    block = max(1, 2_000_000 // max(len(co), 1))  # keeps the distance table near 50 MB
    for s in range(0, len(q), block):
        d = ((q[s:s + block, None, :] - co[None]) ** 2).sum(-1)
        out[s:s + block] = d.argmin(1)
    return out


_OFFSETS = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij"), -1).reshape(-1, 3)


def _nearest_vertex(co: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Index of each query's nearest point of `co`, lowest index on ties: the same answer as measuring every point.
    A uniform grid looks only at the 27 cells round each query; a query whose best distance is not below its distance to
    that block's side (off the surface, or in an empty spot) is measured against every point instead. Measuring every
    point for every query made a scanned original's (80k points) face join run for many minutes."""
    co = np.asarray(co, np.float64)
    q = np.asarray(q, np.float64).reshape(-1, 3)
    if len(q) * len(co) <= 4_000_000 or len(co) < 64:
        return _nearest_vertex_all(co, q)
    lo = co.min(0)
    h = max(float((co.max(0) - lo).max()) / max(2.0, round(len(co) ** (1.0 / 3.0))), 1e-300)
    pc = np.floor((co - lo) / h).astype(np.int64)
    dim = pc.max(0) + 1
    ids = (pc[:, 2] * dim[1] + pc[:, 1]) * dim[0] + pc[:, 0]
    order = np.argsort(ids, kind="stable")
    sid = ids[order]
    out = np.empty(len(q), np.int64)
    step = max(1, 200_000 // 27)
    for s in range(0, len(q), step):
        qq = q[s:s + step]
        qc = np.floor((qq - lo) / h).astype(np.int64)
        nc = qc[:, None, :] + _OFFSETS[None]
        valid = ((nc >= 0) & (nc < dim)).all(-1)
        nid = (nc[..., 2] * dim[1] + nc[..., 1]) * dim[0] + nc[..., 0]
        first = np.searchsorted(sid, nid, side="left")
        n = np.where(valid, np.searchsorted(sid, nid, side="right") - first, 0).reshape(-1)
        qi = np.repeat(np.repeat(np.arange(len(qq)), 27), n)
        at = np.repeat(first.reshape(-1) - (np.cumsum(n) - n), n) + np.arange(int(n.sum()))
        vi = order[at]
        d = ((qq[qi] - co[vi]) ** 2).sum(1)
        pick = np.lexsort((vi, d, qi))
        keep = np.r_[True, qi[pick][1:] != qi[pick][:-1]] if len(pick) else np.zeros(0, bool)
        best_q, best_v, best_d = qi[pick][keep], vi[pick][keep], d[pick][keep]
        margin = np.minimum(qq - (lo + (qc - 1) * h), lo + (qc + 2) * h - qq).min(1)  # to the 3x3x3 block's side
        sure = np.zeros(len(qq), bool)
        sure[best_q] = best_d < np.maximum(margin[best_q], 0.0) ** 2
        part = np.empty(len(qq), np.int64)
        part[best_q] = best_v
        if (~sure).any():
            part[~sure] = _nearest_vertex_all(co, qq[~sure])
        out[s:s + step] = part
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


def _shortest_spokes(prev, loop, start, spokes, per, lo, hi):
    """Dynamic programming over `loop` sampled `per` times per even spoke step: spoke 0 at sample `start`, each next
    spoke 1 + lo .. hi samples on, the last one back round to `start`; least total spoke length. (cost, samples)."""
    m = len(loop)
    idx = (start + np.arange(m)) % m
    dist = np.linalg.norm(loop[idx][None] - prev[:, None], axis=2)  # (spokes, m), sample 0 = start
    big = np.inf
    cost = np.full(m, big)
    cost[0] = dist[0, 0]
    back = np.zeros((spokes, m), np.int64)
    for j in range(1, spokes):
        best, arg = np.full(m, big), np.zeros(m, np.int64)
        for step in range(lo, hi + 1):
            shifted = np.full(m, big)
            shifted[step:] = cost[:m - step]
            better = shifted < best
            best[better], arg[better] = shifted[better], step
        cost = best + dist[j]
        back[j] = arg
    end = np.arange(m)
    ok = (m - end >= lo) & (m - end <= hi)
    last = int(np.argmin(np.where(ok, cost, big)))
    if not np.isfinite(cost[last]):
        return big, None
    pick = [last]
    for j in range(spokes - 1, 0, -1):
        pick.append(pick[-1] - back[j, pick[-1]])
    return float(cost[last]), idx[np.asarray(pick[::-1])]


def _twist_ring(prev, loop, spokes, per=8):
    """Lay `prev`'s spokes on `loop` so that the spokes are as short as they can be in total, in order round the ring
    (each step 0.3 to 3 even steps, so they never cross or bunch) and with no turn carried over from ring to ring:
    spokes run straight along a tube instead of drifting into a spiral."""
    best = None
    for lo_ in (loop, loop[::-1]):
        total, _d = _loop_length(lo_)
        dense = _resample(lo_, np.arange(per * spokes) * total / (per * spokes))
        near = int(np.linalg.norm(dense - prev[0], axis=1).argmin())  # spoke 0's nearest spot, then look round it
        for start in (near + np.arange(-per, per + 1)) % len(dense):
            cost, pick = _shortest_spokes(prev, dense, int(start), spokes, per, max(1, int(0.3 * per)), 3 * per)
            if pick is not None and (best is None or cost < best[0]):
                best = (cost, dense, pick)
    if best is None:
        return _next_ring(prev, loop, spokes)
    _c, dense, pick = best
    m, out = len(dense), dense[pick].copy()
    for j in range(spokes):  # off the sample grid: nearest point of the loop between the neighbours' samples
        a, b = pick[j - 1], pick[(j + 1) % spokes]
        span = (np.arange(1, (b - a) % m) + a) % m
        if len(span) < 2:
            continue
        seg_a, seg_b = dense[span[:-1]], dense[span[1:]]
        ab = seg_b - seg_a
        t = np.clip(((prev[j] - seg_a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-300), 0, 1)
        q = seg_a + t[:, None] * ab
        out[j] = q[np.linalg.norm(q - prev[j], axis=1).argmin()]
    return out


def _middle(loop):
    total, d = _loop_length(loop)
    mids = 0.5 * (loop + np.roll(loop, -1, axis=0))
    return (mids * d[:, None]).sum(0) / max(total, 1e-300)


def _tube_grid(loops, spokes):
    """Spokes straight along a tube: every spoke keeps the angle it has on the first ring, measured round the tube's
    local axis (from the rings' middles) in a frame carried ring to ring without turning (parallel transport). On a
    cylinder the spokes are its straight lines, however the end rings are tilted; nothing drifts into a spiral."""
    mids = np.asarray([_middle(lp) for lp in loops])
    k1 = len(loops)
    axes = np.asarray([mids[min(k + 1, k1 - 1)] - mids[max(k - 1, 0)] for k in range(k1)])
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-300)
    total, _d = _loop_length(loops[0])
    first = _resample(loops[0], np.arange(spokes) * total / spokes)
    ref = first[0] - mids[0]
    grid, angles = [first], None
    for k in range(k1):
        ref = ref - (ref @ axes[k]) * axes[k]
        ref /= max(float(np.linalg.norm(ref)), 1e-300)
        side = np.cross(axes[k], ref)
        if k == 0:
            rel = first - mids[0]
            angles = np.arctan2(rel @ side, rel @ ref)
            continue
        total, _d = _loop_length(loops[k])
        dense = _resample(loops[k], np.arange(16 * spokes) * total / (16 * spokes))
        rel = dense - mids[k]
        theta = np.arctan2(rel @ side, rel @ ref)
        pick = np.abs(np.angle(np.exp(1j * (theta[None] - angles[:, None])))).argmin(1)
        grid.append(dense[pick])
    return grid


# ------------------------------------------------------------------------------------------------ features


def _tri_grad(co, tris, f):
    """Per-triangle gradient of a per-vertex value f (one or more columns): (T, columns, 3)."""
    p0, p1, p2 = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    twice = np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
    nrm = nrm / twice
    f = f.reshape(len(co), -1)
    out = [(f[tris[:, 0], c, None] * np.cross(nrm, p2 - p1) + f[tris[:, 1], c, None] * np.cross(nrm, p0 - p2)
            + f[tris[:, 2], c, None] * np.cross(nrm, p1 - p0)) / twice for c in range(f.shape[1])]
    return np.stack(out, 1)


def _bend_across(co, tris, f):
    """How fast the surface turns going across the rings (along the gradient of f), in radians per unit length: per
    triangle, the triangle areas, and per vertex (area-weighted). Creases and ridges round the seed light up."""
    x = _tri_grad(co, tris, f)[:, 0]
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-300)
    dn = np.einsum("tcj,tj->tc", _tri_grad(co, tris, _vertex_normals(co, tris)), x)
    bend = np.linalg.norm(dn, axis=1)
    area = 0.5 * np.linalg.norm(np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]]), axis=1)
    num = np.bincount(tris.reshape(-1), np.repeat(area * bend, 3), len(co))
    den = np.bincount(tris.reshape(-1), np.repeat(area, 3), len(co))
    return bend, area, num / np.maximum(den, 1e-300)


def _feature_levels(levels, tri_f, tri_bend, tri_area, growth, bins=48):
    """Ring levels on the strongest creases and ridges between the first and the last ring first, the other levels
    spread between them at the growth spacing. The first and last levels stay where they are."""
    k = len(levels) - 1
    if k < 2:
        return levels
    lo, hi = levels[0], levels[-1]
    edges = np.linspace(lo, hi, bins + 1)
    at = np.clip(np.searchsorted(edges, tri_f) - 1, 0, bins - 1)
    ok = (tri_f > lo) & (tri_f < hi)
    num = np.bincount(at[ok], (tri_area * tri_bend)[ok], bins)
    den = np.bincount(at[ok], tri_area[ok], bins)
    prof = num / np.maximum(den, 1e-300)
    prof = np.convolve(np.pad(prof, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    mid = 0.5 * (edges[1:] + edges[:-1])
    usual = float(np.median(prof[den > 0])) if (den > 0).any() else 0.0
    inner, outer = lo + 0.5 * (levels[1] - levels[0]), hi - 0.5 * (levels[-1] - levels[-2])
    peaks = [b for b in range(1, bins - 1) if prof[b] > prof[b - 1] and prof[b] >= prof[b + 1] and prof[b] > FEATURE * usual and inner < mid[b] < outer]
    chosen = []
    for b in sorted(peaks, key=lambda b: -prof[b]):
        if len(chosen) < k - 1 and all(abs(mid[b] - c) > (hi - lo) / (2 * k) for c in chosen):
            chosen.append(float(mid[b]))
    chosen.sort()
    out = np.asarray(levels, float).copy()
    anchors, prev = {0: lo, k: hi}, 0
    for i, c in enumerate(chosen):  # each feature takes the nearest free ring index, in order
        room = np.arange(prev + 1, k - (len(chosen) - i) + 1)
        j = int(room[np.argmin(np.abs(out[room] - c))])
        anchors[j], prev = c, j
    keys = sorted(anchors)
    for a, b in zip(keys[:-1], keys[1:]):
        w = growth ** np.arange(a, b, dtype=float)
        out[a:b + 1] = anchors[a] + np.concatenate(([0.0], np.cumsum(w))) / w.sum() * (anchors[b] - anchors[a])
    return out


def _snap_rings(grid, fixed_rows, project, co, bend, reach=0.4, samples=9, smooth=3):
    """Let each free ring leave its level line toward the strongest crease or ridge near it, spoke by spoke, at most
    `reach` of the way to the neighbouring ring (so rings stay nested and never cross), then smooth the moves round
    the ring so it stays one smooth closed curve."""
    n = grid.shape[1]
    s = np.linspace(-reach, reach, 2 * samples + 1)
    for k in range(len(grid)):
        if k in fixed_rows:
            continue
        p, below, above = grid[k], grid[k - 1], grid[k + 1]
        toward = np.where(s[None, :, None] < 0, (p - below)[:, None], (above - p)[:, None])
        on = project((p[:, None] + s[None, :, None] * toward).reshape(-1, 3)).reshape(n, len(s), 3)
        b = bend[_nearest_vertex(co, on.reshape(-1, 3))].reshape(n, len(s))
        score = b * (1.0 - 0.5 * np.abs(s) / reach)[None]
        pick = np.where(b.max(1) > FEATURE * b[:, samples], s[score.argmax(1)], 0.0)
        for _ in range(smooth):
            pick = 0.25 * np.roll(pick, 1) + 0.5 * pick + 0.25 * np.roll(pick, -1)
        toward = np.where(pick[:, None] < 0, p - below, above - p)
        grid[k] = project(p + pick[:, None] * toward)
    return grid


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


def _unfold(grid, fixed_rows, project, rounds=6, reach=0.45, samples=9):
    """Quads bent past 60 degrees across a sharp crease (an eyelid fold, a socket corner): slide each free corner of
    such a quad along its spoke, then along its ring, to the spot where the worst of its four quads is best, staying
    within `reach` of the way to its neighbours (nested, never crossing). Stops when nothing folds."""
    from .patch import quad_quality

    k1, n = grid.shape[:2]
    quads = _quads(k1, n)
    s = np.linspace(-reach, reach, 2 * samples + 1)
    for _ in range(rounds):
        bad = quad_quality(grid.reshape(-1, 3)[quads]) <= 0.0
        if not bad.any():
            break
        for v in np.unique(quads[bad]).tolist():
            k, j = divmod(v, n)
            if k in fixed_rows:
                continue
            p = grid[k, j].copy()
            around = quads[np.any(quads == v, axis=1)]
            best, best_q = p, quad_quality(grid.reshape(-1, 3)[around]).min()
            for a, b in ((grid[k - 1, j], grid[k + 1, j]), (grid[k, (j - 1) % n], grid[k, (j + 1) % n])):
                toward = np.where(s[:, None] < 0, (p - a)[None], (b - p)[None])
                cand = project(p[None] + s[:, None] * toward)
                for c in cand:
                    grid[k, j] = c
                    q = quad_quality(grid.reshape(-1, 3)[around]).min()
                    if q > best_q + 1e-9:
                        best, best_q = c.copy(), q
                grid[k, j] = best
                p = best.copy()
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
          smooth: float = 2.0, relax: int = 6, project=None, features: bool = False, match: str | None = None,
          unfold: bool = True) -> Family:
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
        # a chain corner whose every triangle crosses to the far side is not in the cut: remap -1, which as an index
        # would make the cut's last point a source of both fields (a wrong distance next to one end)
        sa, sb = remap[src], remap[src_b]
        da, _h = _heat_distance(sco, stris, sa[sa >= 0], smooth)
        db, _h = _heat_distance(sco, stris, sb[sb >= 0], smooth)
        f = da / np.maximum(da + db, 1e-300)
        levels = _levels("tube", rings, growth, None, h)
    if project is None:
        project = projector(sco, stris)
    if features:
        tri_bend, tri_area, bend = _bend_across(sco, stris, f)
        levels = _feature_levels(levels, f[stris].mean(1), tri_bend, tri_area, growth)
    how = match or ("angle" if end is not None else "nearest")
    along_tube = how == "angle"
    carry = _twist_ring if how == "length" else _next_ring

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
        if along_tube:
            grid.append(loop)  # whole loops for now; spokes laid along the tube below
        elif not grid:
            total, _d = _loop_length(loop)
            grid.append(_resample(loop, np.arange(n) * total / n))
        else:
            grid.append(carry(grid[-1], loop, n))
    if along_tube and len(grid) > 1:
        grid = _tube_grid(grid, n)
    for g in grid:
        lengths.append(_loop_length(g)[0])
        closed.append(True)
    if len(grid) < 2:
        raise ValueError(f"no ring could be built ({stop})")
    grid = np.asarray(grid)
    last = len(grid) - 1
    if relax:
        grid = _relax(grid, {0, last}, project, int(relax))
    if features:
        grid = _snap_rings(grid, {0, last}, project, sco, bend)
    if unfold:
        grid = _unfold(grid, {0, last}, project)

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
    distance = np.full(len(co), np.nan)
    distance[old] = f
    return Family(points=pts, quads=quads, spokes=n, rings=built, inner=np.arange(n), outer=built * n + np.arange(n), stop=stop,
                  level=[float(x) for x in levels[: built + 1]], length=lengths[: built + 1], closed=closed[: built + 1], width=widths,
                  folded=[int(x) for x in per_band], area=area, distance=distance)
