# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Put a rebuilt region's quads into a result (the recipe tools' join): Keep Detail builds up to the patch's border.

A recipe (a face layout, a ring stack on a limb, rings round a hole) builds new quads for part of the surface: a
patch with one or more open border loops. `meet` takes out the result faces the patch covers and a collar of faces
round them (Blend Width rings), cuts your original's triangles under the collar out of it, zips the thin gaps to the
patch border and to the kept result with triangles (walking both loops as when joining two outlines, Fuchs, Kedem and
Uselton 1977), reduces those triangles with every border point locked (quadric error metrics with border constraints,
Garland and Heckbert 1997) and pairs them into quads inside the fixed border, the patch's and the result's quads kept
whole and no closing path through them. The change of density is paid in triangles, before pairing.

    joined = meet(co, faces, patch_co, patch_faces, src_co, src_tris, project, blend)
    joined.co, joined.faces    the new result (all quads when it worked)
    joined.parent              per new face: the result face it came from (or the nearest taken-out one)
    joined.patch, joined.seam  per new face: from the patch (and its band) / from the collar
    joined.laid                per new face: one of the recipe's own quads, as built
    joined.why                 "" or what went wrong, in plain words (then co and faces are None)

Plain NumPy, the native reducer and the add-on's pairing; no bpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from .checks import folded_quads
from .patch import boundary_loops

SAMPLE = 0.25  # border samples per result edge length: dense enough that the wall of faces has no gap
LEAK = 0.9  # an "inside" this big a share of the result means the wall leaked: refused
TRACE_IN = 1  # rings of your original the cut under the collar steps back from the traced loop
ZIP_AGAINST = 100.0  # a zip triangle facing against your original costs this much more than its edge


@dataclass
class Joined:
    co: np.ndarray | None = None
    faces: list | None = None
    parent: np.ndarray | None = None
    patch: np.ndarray | None = None
    seam: np.ndarray | None = None
    taken: np.ndarray | None = None  # per old face: taken out (covered by the patch, or the ring round it)
    why: str = ""
    odd: list = field(default_factory=list)
    folded_seam: int = 0
    open_edges: int = 0
    holes: list = field(default_factory=list)  # the cut's loops in the result, one per patch border
    laid: np.ndarray | None = None  # per new face: one of the recipe's own quads as built (not a band or collar face)
    recipe_cut: int = 0  # recipe quads a closing path had to cut (they are collar faces now)
    final: bool = False  # refused for a reason a wider collar cannot change (Keep going stops)
    tried: tuple = ()  # the Blend Widths Keep going tried, first and last
    unbuilt: tuple = ()  # the wider Blend Widths that would not build when Keep going stopped there, first and last


def _centres(co, faces) -> np.ndarray:
    out = np.zeros((len(faces), 3))
    by: dict[int, list[int]] = {}
    for i, f in enumerate(faces):
        by.setdefault(len(f), []).append(i)
    for _n, ids in by.items():
        out[ids] = co[np.asarray([faces[i] for i in ids], dtype=np.int64)].mean(axis=1)
    return out


def _nearest(points, targets) -> np.ndarray:
    out = np.empty(len(points), dtype=np.int64)
    block = max(1, 4_000_000 // max(len(targets), 1))
    for s in range(0, len(points), block):
        d = ((points[s : s + block, None, :] - targets[None]) ** 2).sum(-1)
        out[s : s + block] = d.argmin(1)
    return out


def _edge_table(faces):
    """{(a, b) sorted: [faces]} of every edge."""
    table: dict[tuple[int, int], list[int]] = {}
    for i, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            table.setdefault((a, b) if a < b else (b, a), []).append(i)
    return table


def _pairs(table) -> np.ndarray:
    """(k, 2) faces that share an edge, from an edge table."""
    out = [users[:2] for users in table.values() if len(users) >= 2]
    return np.asarray(out, dtype=np.int64).reshape(-1, 2)


def _components(count, pairs, keep) -> np.ndarray:
    """Label per face: faces joined through shared edges, only among `keep` (others get -1). Labels are spread to the
    smaller one across every shared edge until nothing changes."""
    label = np.arange(count)
    both = pairs[keep[pairs[:, 0]] & keep[pairs[:, 1]]]
    a, b = both[:, 0], both[:, 1]
    while True:
        low = np.minimum(label[a], label[b])
        before = label.copy()
        np.minimum.at(label, a, low)
        np.minimum.at(label, b, low)
        label = label[label]
        if (label == before).all():
            break
    return np.where(keep, label, -1)


def _samples(points, loop, step) -> np.ndarray:
    p = points[loop]
    q = np.roll(p, -1, axis=0)
    out = [p]
    for a, b in zip(p, q):
        n = int(np.linalg.norm(b - a) / step)
        if n > 0:
            t = (np.arange(1, n + 1) / (n + 1))[:, None]
            out.append(a + t * (b - a))
    return np.vstack(out)


def _first_edges(co, tris, count: int = 20000) -> float:
    """Mean length of the first `count` distinct edges in triangle order (what `covered` samples the border by)."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)[: count]  # at least one new edge per triangle up to there
    e = tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    e = np.sort(e, axis=1)
    _u, first = np.unique(e, axis=0, return_index=True)
    e = e[np.sort(first)[:count]]
    return float(np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1).mean())


def covered(co, faces, patch_co, patch_faces, rings: int = 1, edge: float | None = None):
    """(bool per result face the patch takes the place of, the patch's border loops, why). The patch border is traced
    over the result as a wall of faces (the faces nearest to points along it, and the faces round those); the faces the
    wall closes in, on the side of the patch's own middle, are covered too. `edge`: the sampling edge length when the
    faces are a crop of a larger mesh (by default the mean of their first 20,000 edges)."""
    co, patch_co = np.asarray(co, dtype=np.float64), np.asarray(patch_co, dtype=np.float64)
    loops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
    if pinched or not loops:
        return None, [], "The new quads have no clean border to join along."
    centres = _centres(co, faces)
    table = _edge_table(faces)
    if edge is None:
        edge = float(np.mean([np.linalg.norm(co[a] - co[b]) for a, b in list(table)[: 20000]]))
    on_border = np.zeros(len(patch_co), dtype=bool)
    on_border[np.concatenate([np.asarray(lp) for lp in loops])] = True
    middle = np.flatnonzero(~on_border & np.isin(np.arange(len(patch_co)), np.unique(np.concatenate([np.asarray(f) for f in patch_faces]))))
    samples = [_samples(patch_co, lp, SAMPLE * edge) for lp in loops]
    wall = np.zeros(len(faces), dtype=bool)
    for smp in samples:
        wall[_nearest(smp, centres)] = True
    for thick in (False, True):
        if thick:  # long thin faces (a tube's faces stretched along it): the nearest centre is often not the face the
            # border runs over, and the wall leaks; then the faces round each sample's nearest corner join it too
            corner = np.zeros(len(co), dtype=bool)
            for smp in samples:
                corner[_nearest(smp, co)] = True
            wall |= np.asarray([any(corner[v] for v in f) for f in faces], dtype=bool)
        ring = wall.copy()  # and `rings` of faces round the wall: a wall one face thick can leak where the border clips a corner
        for _ in range(int(rings)):
            grown = ring.copy()
            for users in table.values():
                if any(ring[u] for u in users):
                    grown[users] = True
            ring = grown
        label = _components(len(faces), _pairs(table), ~ring)
        if len(middle):
            near = _nearest(patch_co[middle[:: max(1, len(middle) // 200)]], centres)
            seen = label[near]
            seen = seen[seen >= 0]
        else:
            seen = np.zeros(0, dtype=np.int64)
        inside = np.isin(label, np.unique(seen)) if len(seen) else np.zeros(len(faces), dtype=bool)
        if inside.sum() <= LEAK * len(faces):
            return inside | ring, loops, ""
    return None, loops, "The new quads' border does not close round a part of the result."


def _fatness(t: np.ndarray) -> float:
    """Area over the squared longest side: large for a fat triangle, near 0 for a sliver."""
    area = 0.5 * float(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])))
    return area / max(float(max(np.linalg.norm(t[k] - t[(k + 1) % 3]) for k in range(3))) ** 2, 1e-30)


def zip_loops(xyz: np.ndarray, P: list[int], Q: list[int], mode: int) -> list[tuple[int, int, int]]:
    """Triangles that close the gap between two loops that run the same way. Mode 0 takes the shorter diagonal, 1 walks both in step by distance along them, 2 takes the fatter triangle."""
    a, b = len(P), len(Q)
    first = int(np.argmin(np.linalg.norm(xyz[P] - xyz[Q[0]], axis=1)))
    P = P[first:] + P[:first]

    def share(loop):
        p = xyz[loop + loop[:1]]
        at = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))))
        return at / max(at[-1], 1e-30)

    sp, sq = share(P), share(Q)
    out, i, j = [], 0, 0
    while i < a or j < b:
        pi, pn, qj, qn = P[i % a], P[(i + 1) % a], Q[j % b], Q[(j + 1) % b]
        if i >= a:
            turn_q = True
        elif j >= b:
            turn_q = False
        elif mode == 1:
            turn_q = bool(sq[j + 1] < sp[i + 1])
        elif mode == 2:
            turn_q = _fatness(xyz[[pi, qn, qj]]) > _fatness(xyz[[pi, pn, qj]])
        else:
            turn_q = bool(np.linalg.norm(xyz[pi] - xyz[qn]) < np.linalg.norm(xyz[pn] - xyz[qj]))
        out.append((pi, qn, qj) if turn_q else (pi, pn, qj))
        j += int(turn_q)
        i += int(not turn_q)
    return out


def _round_off(pairs, region) -> np.ndarray:
    """The region with its notches filled: a face outside it with two or more sides on its edge joins it, until none
    has. A cut through quads runs in steps; this takes the steps' inner corners, so the edge runs smoother. A piece of
    the rest the region closes round (a tube's tip past a Ring Stack end) is all inner corners and would be taken in
    whole: such a piece is left as it was."""
    before = np.asarray(region, dtype=bool)
    region = before.copy()
    while True:
        cross = pairs[region[pairs[:, 0]] != region[pairs[:, 1]]]
        outside = np.where(region[cross[:, 0]], cross[:, 1], cross[:, 0])
        grow = np.bincount(outside, minlength=len(region)) >= 2
        if not grow.any():
            break
        region |= grow
    label = _components(len(before), pairs, ~before)
    left = np.bincount(label[(label >= 0) & ~region], minlength=int(label.max(initial=-1)) + 1)
    for piece in np.flatnonzero(left == 0):  # pieces round off grows separately (they meet only the region)
        if (label == piece).any():
            region[label == piece] = False
    return region


def _islands_in(pairs, region, want: int) -> np.ndarray:
    """The region with the smallest pieces of the rest it touches taken in, while it touches more pieces than the patch
    has borders (a face or two left inside the cut would need a border of its own)."""
    region = region.copy()
    while True:
        label = _components(len(region), pairs, ~region)
        cross = pairs[region[pairs[:, 0]] != region[pairs[:, 1]]]
        touching = np.unique(label[np.where(region[cross[:, 0]], cross[:, 1], cross[:, 0])])
        if len(touching) <= want:
            return region
        sizes = np.bincount(label[label >= 0], minlength=len(region))[touching]
        region |= label == touching[int(np.argmin(sizes))]


def _open_edges(faces) -> int:
    return sum(1 for users in _edge_table(faces).values() if len(users) == 1)


def _tidy(pairs, region, want: int) -> np.ndarray:
    return _islands_in(pairs, _round_off(pairs, region), want)


def _not_own(loops, own):
    """The loops that are not one of the mesh's own open borders."""
    return [lp for lp in loops if not all(((a, b) if a < b else (b, a)) in own for a, b in zip(lp, lp[1:] + lp[:1]))]


def _zipped(points, a_loop, b_loop, normal_at):
    """Triangles closing the gap between `a_loop` (running with the faces on its side) and `b_loop` (running with the
    faces on the other side). The cheapest way round by dynamic programming over (steps on a, steps on b), as Fuchs,
    Kedem and Uselton 1977 join two outlines: a triangle costs its new edge's length, and much more when it faces
    against your original there (`normal_at`). A few starting pairs are tried."""
    a = list(a_loop)
    b = list(b_loop)[::-1]  # both loops now run the same way round the gap
    na, nb = len(a), len(b)
    pa, pb = points[a], points[b]
    scale = float(np.linalg.norm(np.ptp(np.vstack((pa, pb)), axis=0))) or 1.0
    up_a, up_b = normal_at(pa), normal_at(pb)  # your original's facing at each loop point (a triangle: the sum of its three)

    def against(t0, t1, t2, r):  # the walk makes (t0, t1, t2) running with the loops; the face is (t0, t2, t1)
        return (np.cross(t1 - t0, t2 - t0) * r).sum(axis=-1) > 0.0
    best = None
    for i0 in sorted({0, na // 3, (2 * na) // 3}):
        near = int(np.argmin(np.linalg.norm(pb - pa[i0], axis=1)))
        for shift in (0, 1, -1):
            j0 = (near + shift) % nb
            ia = (i0 + np.arange(na + 1)) % na  # positions along a, from the start, the start again at the end
            jb = (j0 + np.arange(nb + 1)) % nb
            A, B, UA, UB = pa[ia], pb[jb], up_a[ia], up_b[jb]

            # step on a: triangle (a_i, a_i+1, b_j), new edge a_i+1 - b_j; step on b: (a_i, b_j+1, b_j), new edge a_i - b_j+1
            ea = np.linalg.norm(A[1:, None, :] - B[None, :, :], axis=2)  # (na, nb + 1)
            eb = np.linalg.norm(A[:, None, :] - B[None, 1:, :], axis=2)  # (na + 1, nb)
            fa = against(A[:-1, None], A[1:, None], B[None, :], UA[:-1, None] + UA[1:, None] + UB[None, :])
            fb = against(A[:, None], B[None, 1:], B[None, :-1], UA[:, None] + UB[None, 1:] + UB[None, :-1])
            ca = ea / scale + np.where(fa, ZIP_AGAINST, 0.0)
            cb = eb / scale + np.where(fb, ZIP_AGAINST, 0.0)
            total = np.full((na + 1, nb + 1), np.inf)
            move = np.zeros((na + 1, nb + 1), dtype=np.int8)
            total[0, 0] = 0.0
            for i in range(na + 1):
                for j in range(nb + 1):
                    if i == 0 and j == 0:
                        continue
                    x = total[i - 1, j] + ca[i - 1, j] if i else np.inf
                    y = total[i, j - 1] + cb[i, j - 1] if j else np.inf
                    total[i, j], move[i, j] = (x, 0) if x <= y else (y, 1)
            if best is None or total[na, nb] < best[0]:
                tris, i, j = [], na, nb
                while i or j:
                    if move[i, j] == 0:
                        tris.append((a[ia[i - 1]], b[jb[j]], a[ia[i]]))
                        i -= 1
                    else:
                        tris.append((a[ia[i]], b[jb[j - 1]], b[jb[j]]))
                        j -= 1
                best = (total[na, nb], tris)
    tris = best[1]
    t = points[np.asarray(tris)]
    if ((np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * normal_at(t.mean(axis=1))).sum(axis=1) < 0).sum() > len(tris) / 2:
        tris = [(x, z, y) for x, y, z in tris]
    return tris


def _snap(corners, points, choices: int = 8) -> np.ndarray:
    """Per corner, the nearest of `points` no other corner has taken (of its `choices` nearest), so every corner of a
    cut gets its own traced corner; the nearest when all are taken."""
    out = np.empty(len(corners), dtype=np.int64)
    taken: set[int] = set()
    block = max(1, 2_000_000 // max(len(points), 1))
    for s0 in range(0, len(corners), block):
        d = ((corners[s0 : s0 + block, None, :] - points[None]) ** 2).sum(-1)
        few = min(choices, d.shape[1])
        near = np.argpartition(d, few - 1, axis=1)[:, :few]
        near = np.take_along_axis(near, np.argsort(np.take_along_axis(d, near, 1), axis=1), 1)
        for k, row in enumerate(near.tolist()):
            pick = next((v for v in row if v not in taken), row[0])
            taken.add(pick)
            out[s0 + k] = pick
    return out


def _graph(points, tris):
    """(start, to, length) of your original's edges, for `_trace`."""
    from .faceskeleton import _adjacency

    return _adjacency(len(points), np.asarray(tris, dtype=np.int64), points)


def _trace(graph, corners):
    """A closed path along the original's edges through these corners in turn (shortest path between each two), with
    any back-and-forth cut out and, where it still meets a corner twice, the longer of the two closed parts kept; None
    when there is no path or it falls to fewer than three corners."""
    import heapq

    start, to, length = graph
    out: list[int] = []
    for k in range(len(corners)):
        s, t = int(corners[k]), int(corners[(k + 1) % len(corners)])
        if s == t:
            continue
        dist, parent, heap = {s: 0.0}, {}, [(0.0, s)]
        while heap:
            d, v = heapq.heappop(heap)
            if v == t:
                break
            if d > dist[v]:
                continue
            for i in range(int(start[v]), int(start[v + 1])):
                w, nd = int(to[i]), d + float(length[i])
                if nd < dist.get(w, math.inf):
                    dist[w], parent[w] = nd, v
                    heapq.heappush(heap, (nd, w))
        if t not in parent:
            return None
        step = [t]
        while step[-1] != s:
            step.append(parent[step[-1]])
        out += step[::-1][:-1]
    loop = out
    while len(loop) >= 3:
        loop = _no_spurs(loop)
        at: dict[int, int] = {}
        for i, v in enumerate(loop):  # a corner met twice: the walk is two closed parts there; the longer is kept
            if v in at:
                first, second = loop[at[v] : i], loop[i:] + loop[: at[v]]
                loop = first if len(first) >= len(second) else second
                break
            at[v] = i
        else:
            return loop
    return None


def _no_spurs(loop: list[int]) -> list[int]:
    """A closed walk with every there-and-back cut out (`... a, b, a ...` -> `... a ...`), across its end and start too."""
    out: list[int] = []
    for v in loop:
        if out and out[-1] == v:
            continue
        if len(out) >= 2 and out[-2] == v:
            out.pop()
            continue
        out.append(v)
    while len(out) >= 3:
        if out[-1] == out[0]:
            out.pop()
        elif out[-1] == out[1]:  # x, (end) a, x
            out = out[1:-1]
        elif out[-2] == out[0]:  # a, y, (end) a
            out = out[:-2]
        else:
            break
    return out


# --------------------------------------------------------------------------- the collar's triangles, made to pair


def _half_edges(tris):
    """{(u, v): (triangle, its third corner)} for every side as the triangle runs it."""
    return {(t[k], t[(k + 1) % 3]): (i, t[(k + 2) % 3]) for i, t in enumerate(tris) for k in range(3)}


def _inner_pairs(tris):
    """(triangle i, triangle j, quad (third of i, x, third of j, y)) per inner side x-y the two run opposite ways, in
    sorted order; the quad's corners run as the engine's pairing builds them."""
    half = _half_edges(tris)
    out = []
    for (x, y), (i, oi) in sorted(half.items()):
        if x < y and (y, x) in half:
            j, oj = half[(y, x)]
            if i != j and oi != oj:
                out.append((i, j, (oi, x, oj, y)))
    return out


def _angle(co, at, p, q):
    """Angle at `at` between the sides to `p` and `q` (arrays of point ids), in radians."""
    u, w = co[p] - co[at], co[q] - co[at]
    c = (u * w).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(w, axis=-1), 1e-300)
    return np.arccos(np.clip(c, -1.0, 1.0))


def _fold_deg(co, quads):
    """How far the two triangles of each pair quad (third of i, x, third of j, y) fold against each other, degrees."""
    q = co[quads]
    n1 = np.cross(q[:, 1] - q[:, 0], q[:, 3] - q[:, 0])
    n2 = np.cross(q[:, 3] - q[:, 2], q[:, 1] - q[:, 2])
    c = (n1 * n2).sum(1) / np.maximum(np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1), 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def _valid_pairs(co, tris) -> int:
    from .topology import quads_locally_valid

    quads = np.asarray([p[2] for p in _inner_pairs(tris)], dtype=np.int64).reshape(-1, 4)
    return int(quads_locally_valid(co, quads).sum()) if len(quads) else 0


def _turn_edges(co, tris) -> int:
    """Edge turns towards Delaunay (Lawson 1977), in place: an inner side turns when the two angles facing it sum to
    more than 180 degrees, the new side is not there yet, both new triangles face the way the old pair did and the old
    pair folds less than the warp a quad may have. Sweeps in sorted order until one turns nothing. A collar's border
    sides have one triangle, so they never turn."""
    from .topology import MAX_QUAD_WARP_DEGREES

    limit = math.cos(math.radians(MAX_QUAD_WARP_DEGREES))
    turned, seen = 0, set()
    while True:
        state = tuple(sorted(tuple(sorted(t)) for t in tris))
        if state in seen:  # back to an earlier set of triangles: turning further would go round for ever
            return turned
        seen.add(state)
        half = _half_edges(tris)
        used, did = set(), 0
        for (a, b), (i, c) in sorted(half.items()):
            if a > b or (b, a) not in half:
                continue
            j, d = half[(b, a)]
            if i in used or j in used or c == d or (c, d) in half or (d, c) in half:
                continue
            if float(_angle(co, c, a, b) + _angle(co, d, a, b)) <= math.pi + 1e-9:
                continue
            o1, o2 = np.cross(co[b] - co[a], co[c] - co[a]), np.cross(co[a] - co[b], co[d] - co[b])
            if float(o1 @ o2) < limit * float(np.linalg.norm(o1) * np.linalg.norm(o2)):
                continue  # across a crease: kept
            old = o1 + o2
            n1, n2 = np.cross(co[d] - co[a], co[c] - co[a]), np.cross(co[b] - co[d], co[c] - co[d])
            if float(n1 @ old) <= 0.0 or float(n2 @ old) <= 0.0:
                continue
            tris[i], tris[j] = [a, d, c], [d, b, c]
            used |= {i, j}
            did += 1
        turned += did
        if not did:
            return turned


def _smoothed(co, faces, free, project):
    """Each free point half-way toward the middle of its neighbours along the faces' sides, sideways only (its normal
    part taken out), then put back on the original by `project` (tangential smoothing, Botsch and Kobbelt 2004)."""
    co = np.asarray(co, dtype=np.float64)
    a = np.concatenate([np.asarray(f) for f in faces])
    b = np.concatenate([np.roll(np.asarray(f), -1) for f in faces])
    total, count, normal = np.zeros_like(co), np.zeros(len(co)), np.zeros_like(co)
    for u, v in ((a, b), (b, a)):
        np.add.at(total, u, co[v])
        np.add.at(count, u, 1.0)
    for f in faces:
        p = co[list(f)]
        normal[list(f)] += np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    move = free & (count > 0)
    step = total[move] / count[move, None] - co[move]
    n = normal[move] / np.maximum(np.linalg.norm(normal[move], axis=1, keepdims=True), 1e-300)
    out = co.copy()
    out[move] = co[move] + 0.5 * (step - n * (step * n).sum(axis=1, keepdims=True))
    if project is not None and move.any():
        out[move] = project(out[move])
    return out


def _pairable(points, tris, free, project):
    """(points, triangles) of the collar's triangles turned and evened so that more neighbouring pairs make a good quad:
    edge turns, then a smoothing step, round after round while the count of pairs that pass `quads_locally_valid` rises;
    the best round is kept. Only free points move."""
    co = np.asarray(points, dtype=np.float64).copy()
    tris = [list(t) for t in tris]
    best = (_valid_pairs(co, tris), co, [t[:] for t in tris])
    while True:
        _turn_edges(co, tris)
        co = _smoothed(co, tris, free, project)
        n = _valid_pairs(co, tris)
        if n <= best[0]:
            return best[1], best[2]
        best = (n, co.copy(), [t[:] for t in tris])


ROUND_CORNER = 170.0  # degrees: a pair quad's corner this straight counts as roundable when its point may move


def _pair_collar(points, tris, free, project):
    """(points, quads, triangles left) of the collar's triangles paired into quads. A maximum matching over the pairs that
    make a valid quad (Edmonds' blossoms, as the add-on's pairing), then grown over the "roundable" pairs (folded under
    the quad warp limit, every corner of `ROUND_CORNER` degrees or more on a free point); the free points are evened on
    the mixed mesh while more quads pass, and every quad that still fails `quads_locally_valid` goes back to its two
    triangles. Nothing here loosens that check."""
    from .engine import _augment_matching, _min_scaled_jacobians
    from .topology import MAX_QUAD_WARP_DEGREES, quads_locally_valid

    co, tris = _pairable(points, tris, free, project)
    pairs = _inner_pairs(tris)
    if not pairs:
        return co, [], [tuple(t) for t in tris]
    quads = np.asarray([p[2] for p in pairs], dtype=np.int64)
    valid = quads_locally_valid(co, quads)
    corners = np.degrees(np.stack([
        _angle(co, quads[:, 0], quads[:, 1], quads[:, 3]),
        _angle(co, quads[:, 1], quads[:, 0], quads[:, 3]) + _angle(co, quads[:, 1], quads[:, 2], quads[:, 3]),
        _angle(co, quads[:, 2], quads[:, 1], quads[:, 3]),
        _angle(co, quads[:, 3], quads[:, 0], quads[:, 1]) + _angle(co, quads[:, 3], quads[:, 2], quads[:, 1]),
    ], axis=1))
    roundable = ~valid & (_fold_deg(co, quads) < MAX_QUAD_WARP_DEGREES) & ((corners < ROUND_CORNER) | free[quads]).all(axis=1)
    score = _min_scaled_jacobians(co[quads])

    def allowed(mask):
        out: dict[int, list] = {}
        for k in np.flatnonzero(mask).tolist():
            i, j, q = pairs[k]
            out.setdefault(i, []).append((float(score[k]), j, q))
            out.setdefault(j, []).append((float(score[k]), i, q))
        for v in out.values():
            v.sort(key=lambda s: -s[0])
        return out

    order = list(range(len(tris)))
    mate: dict[int, int] = {}
    first = allowed(valid)
    for i in order:  # the best-shaped valid partner first, then a maximum matching, then over the roundable pairs too
        if i not in mate:
            other = next((o for _s, o, _q in first.get(i, ()) if o not in mate), None)
            if other is not None:
                mate[i], mate[other] = other, i
    _augment_matching(mate, first, order)
    _augment_matching(mate, allowed(valid | roundable), order)
    quad_of = {(min(i, j), max(i, j)): q for i, j, q in pairs}
    made = [(min(i, j), max(i, j)) for i, j in mate.items() if i < j]

    def mixed():
        return [quad_of[m] for m in made] + [tuple(tris[i]) for i in order if i not in mate]

    def passing(c):
        return int(quads_locally_valid(c, np.asarray([quad_of[m] for m in made], dtype=np.int64).reshape(-1, 4)).sum()) if made else 0

    best = passing(co)
    while made:  # round the straight corners: even the free points on the mixed mesh while more quads pass
        moved = _smoothed(co, mixed(), free, project)
        n = passing(moved)
        if n <= best:
            break
        co, best = moved, n
    ok = quads_locally_valid(co, np.asarray([quad_of[m] for m in made], dtype=np.int64).reshape(-1, 4)) if made else np.zeros(0, bool)
    for m, good in zip(made, ok.tolist()):
        if not good:  # still fails today's rule: back to its two triangles
            del mate[m[0]], mate[m[1]]
    made = [m for m, good in zip(made, ok.tolist()) if good]
    return co, [quad_of[m] for m in made], [tuple(tris[i]) for i in order if i not in mate]


def meet(co, faces, patch_co, patch_faces, src_co, src_tris, project=None, blend: int = 1) -> Joined:
    """`finish(prepare(...))`: the join at the collar's own number of faces (see `prepare` and `finish`)."""
    prep = prepare(co, faces, patch_co, patch_faces, src_co, src_tris, project, blend)
    return prep if isinstance(prep, Joined) else finish(prep)


def prepare(co, faces, patch_co, patch_faces, src_co, src_tris, project=None, blend: int = 1):
    """Everything of the join up to the reducer run (a Joined that says why when it cannot build, else what `finish`
    reads). The join as a whole: the result with the patch put in, the faces round it built again from your original up to the patch's border.

    The result faces the patch covers and `blend` rings of faces round them (the collar) are taken out. Your original's
    triangles under that collar are cut out of it, the thin gaps to the patch border and to the kept result are zipped
    with triangles, and the native reducer takes them down to about the collar's number of faces with every border point
    locked (they join on them to the last digit). Pairing makes quads (the patch's and the result's quads kept whole,
    no closing path through them), and pole turning tidies the collar. So the change of density is paid in triangles,
    before pairing, and there is no strip between two finished meshes. `project` (points -> nearest points on the
    original) puts a step-down band round a patch border much finer than the cut it meets (`step_band`)."""
    from .topology import _turbo

    co = np.asarray(co, dtype=np.float64)
    faces = [tuple(int(v) for v in f) for f in faces]
    patch_co = np.asarray(patch_co, dtype=np.float64)
    patch_faces = [tuple(int(v) for v in f) for f in patch_faces]
    src_co = np.asarray(src_co, dtype=np.float64)
    src_tris = np.asarray(src_tris, dtype=np.int64).reshape(-1, 3)
    if not faces or not patch_faces or not len(src_tris):
        return Joined(why="Nothing to join: the result, your original or the new quads are empty.", final=True)
    if _turbo is None or not hasattr(getattr(_turbo, "native", lambda: None)(), "Reducer"):  # off (CURIOMESH_TURBO=0) or missing
        return Joined(why="Joining needs the add-on's fast core, which is off or not loaded here.", final=True)
    region, _loops, why = covered(co, faces, patch_co, patch_faces)
    if why:
        return Joined(why=why, final=True)  # the patch and the result alone: the same at any Blend Width
    taken = np.flatnonzero(region)
    near = taken[_nearest(_centres(patch_co, patch_faces), _centres(co, [faces[i] for i in taken.tolist()]))]
    if ((_newell(patch_co, patch_faces) * _newell(co, [faces[i] for i in near.tolist()])).sum(axis=1) < 0).sum() > len(patch_faces) / 2:
        patch_faces = [f[::-1] for f in patch_faces]  # turned to face the way the result does
    ploops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
    if pinched or not ploops:
        return Joined(why="The new quads have no clean border to join along.", final=True)
    table = _edge_table(faces)
    pairs = _pairs(table)
    own = {e for e, users in table.items() if len(users) == 1}
    region = _tidy(pairs, region, len(ploops))
    take = region.copy()
    for _ in range(max(int(blend), 0)):  # the collar: rings of result faces round what the patch covers
        take[pairs[take[pairs[:, 0]] | take[pairs[:, 1]]].ravel()] = True
    take = _tidy(pairs, take, len(ploops))
    if take.sum() > LEAK * len(faces):
        return Joined(why="The cut round the new quads grew over most of the result.", final=True, taken=take)
    kept_ids = np.flatnonzero(~take)
    hloops, pinched = boundary_loops(faces, kept_ids)
    if pinched:
        return Joined(why="The cut round the new quads touches itself; try marks a little further from thin parts.", taken=take)
    hloops = _not_own(hloops, own)
    if 0 < len(hloops) < len(ploops):  # a ring stack ending at a tip the cut took in whole: that end is closed
        hc = np.asarray([co[lp].mean(axis=0) for lp in hloops])
        far = sorted(ploops, key=lambda lp: -float(np.linalg.norm(hc - patch_co[lp].mean(axis=0), axis=1).min()))
        for lp in far[: len(ploops) - len(hloops)]:
            patch_co, cap = cap_grid(patch_co, lp[::-1], project)
            patch_faces = patch_faces + cap
    laid = len(patch_faces)
    if project is not None and hloops:  # a border much finer than the cut it meets: rows that step down to it first
        # the cut it meets, as so many points round each border at the result's own median edge there (the cut's
        # corner count misleads: a wider collar has a longer cut)
        sizes = [np.linalg.norm(co[list(f)] - co[list(f[1:] + f[:1])], axis=1) for f in (faces[i] for i in np.flatnonzero(take).tolist())]
        edge = float(np.median(np.concatenate(sizes)))
        holes = []
        for lp in ploops:
            ring_pts = patch_co[lp]
            length = float(np.linalg.norm(np.roll(ring_pts, -1, axis=0) - ring_pts, axis=1).sum())
            holes.append(ring_pts[np.linspace(0, len(lp), max(int(round(length / max(edge, 1e-30))), 3), endpoint=False).astype(int)])
        band_co, band_faces, band = step_band(patch_co, patch_faces, co, faces, project, holes)
        if band.any():
            patch_co, patch_faces = band_co, band_faces
    ploops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
    if pinched or len(hloops) != len(ploops):
        return Joined(why=f"The new quads have {len(ploops)} border{'s' if len(ploops) != 1 else ''} but the cut in the result has {len(hloops)}.", holes=hloops, taken=take)

    # only your original near the cut is read, in NumPy before any list is made: its triangles in the taken faces' box
    # grown by two collar widths, the pieces of it under the taken faces. Where the join below reaches that crop's own
    # edge the box is grown and it runs again; the whole original is the natural end (then the crop has no edge).
    tf = [faces[i] for i in np.flatnonzero(take).tolist()]
    tco = co[np.unique(np.concatenate([np.asarray(f) for f in tf]))]
    pad = 2 * max(int(blend), 1) * float(np.median(np.concatenate([np.linalg.norm(co[list(f)] - co[list(f[1:] + f[:1])], axis=1) for f in tf])))
    seeds = _centres(co, tf)[:: max(1, len(tf) // 200)]
    s_edge = _first_edges(src_co, src_tris)  # the whole original's, so the crop samples the border as the whole would
    while True:
        s_co, s_tris, rim = _crop(src_co, src_tris, tco.min(axis=0) - pad, tco.max(axis=0) + pad, seeds)
        out = _under(co, faces, patch_co, patch_faces, ploops, hloops, take, region, project, laid, s_co, s_tris, rim, s_edge)
        if out is not None:
            return out
        pad *= 2


def _crop(src_co, src_tris, lo, hi, seeds):
    """(points, triangles, rim) of your original's triangles with a corner in the box lo..hi, only the pieces holding
    the triangles nearest the seeds; points and triangles keep their order. rim: per point, also used by a triangle
    left out (the crop's own edge). An empty box gives the whole original."""
    keep = ((src_co >= lo) & (src_co <= hi)).all(axis=1)[src_tris].any(axis=1)
    if not keep.any():
        keep[:] = True
    ids = np.flatnonzero(keep)
    sub = src_tris[ids]
    label = _components(len(sub), _tri_pairs(sub), np.ones(len(sub), dtype=bool))
    keep[ids[~np.isin(label, label[_nearest(seeds, src_co[sub].mean(axis=1))])]] = False
    used = np.unique(src_tris[keep])
    remap = np.full(len(src_co), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    out = np.zeros(len(src_co), dtype=bool)
    out[src_tris[~keep].ravel()] = True
    return src_co[used], remap[src_tris[keep]], out[used]


def _tri_pairs(tris) -> np.ndarray:
    """(k, 2) triangles that share an edge, in NumPy (for connected pieces only)."""
    e = np.sort(tris[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    key = e[:, 0] * (int(tris.max(initial=0)) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    same = np.flatnonzero(key[order][1:] == key[order][:-1])
    return np.stack((order[same] // 3, order[same + 1] // 3), axis=1)


def _under(co, faces, patch_co, patch_faces, ploops, hloops, take, region, project, laid, src_co, src_tris, rim, s_edge):
    """The rest of `prepare` on a crop of your original (`_crop`); None when it reaches the crop's edge (`rim`)."""
    from .topology import _turbo

    stris = [tuple(t) for t in src_tris.tolist()]
    tri_arr = src_tris
    # your original under the collar: under the taken faces, one triangle in from their edge, less what the patch covers
    s_table = _edge_table(stris)
    s_pairs = _pairs(s_table)
    s_own = {e for e, users in s_table.items() if len(users) == 1}
    inner, _l, why = covered(src_co, stris, patch_co, patch_faces, edge=s_edge)
    if why:
        return None if rim.any() else Joined(why=why, taken=take)
    inner = _tidy(s_pairs, inner, len(ploops))
    if rim[tri_arr[inner]].any():
        return None
    s_centres = _centres(src_co, stris)
    # the kept result's cut, traced on your original's edges: each cut corner's nearest original corner, joined by
    # shortest paths along the original's edges; the triangles between that loop and the patch's cut are the ring
    barrier = set()
    graph = None
    for h in hloops:
        snap = _snap(co[h], src_co)
        graph = graph or _graph(src_co, stris)
        path = _trace(graph, snap.tolist())
        if path is None or rim[path].any():
            return None if rim.any() else Joined(why="The faces round the new quads could not be traced on your original; try a wider Blend Width.", holes=hloops, taken=take)
        barrier |= {(a, b) if a < b else (b, a) for a, b in zip(path, path[1:] + path[:1])}
    ring = ~inner
    keys = list(s_table)
    cut_pairs = np.asarray([s_table[e][:2] for e in keys if len(s_table[e]) >= 2 and e not in barrier], dtype=np.int64).reshape(-1, 2)
    label = _components(len(stris), cut_pairs, ring)
    touch = s_pairs[inner[s_pairs[:, 0]] != inner[s_pairs[:, 1]]]
    near_cut = np.unique(np.where(inner[touch[:, 0]], touch[:, 1], touch[:, 0]))
    ring &= np.isin(label, np.unique(label[near_cut]))
    if rim[tri_arr[ring]].any():
        return None
    edge_of = np.asarray([[a, b] for a, b in barrier], dtype=np.int64).reshape(-1, 2)
    near_trace = np.zeros(len(src_co), dtype=bool)
    near_trace[edge_of.ravel()] = True
    for _ in range(TRACE_IN):  # step back from the traced loop, so the gap to the kept cut is a real strip, not slivers
        off = ring & near_trace[tri_arr].any(axis=1)
        ring &= ~off
        near_trace[tri_arr[off].ravel()] = True
    label = _components(len(stris), s_pairs, ring)
    sizes = np.bincount(label[label >= 0], minlength=len(stris))
    ring &= np.isin(label, np.argsort(-sizes)[: len(ploops)])  # one piece per border; crumbs go
    if not ring.any():
        return Joined(why="Your original has nothing under the faces round the new quads.", taken=take)
    rloops, pinched = boundary_loops(stris, np.flatnonzero(ring))
    rloops = _not_own(rloops, s_own)
    if pinched or len(rloops) != len(ploops) + len(hloops):
        odd = [f"cut: the ring under the collar has {len(rloops)} border loops, {len(ploops) + len(hloops)} wanted" + (" (pinched)" if pinched else "")]
        return Joined(odd=odd, why="The faces round the new quads could not be cut cleanly out of your original; try a wider Blend Width.", holes=hloops, taken=take)
    is_inner = [sum(any(inner[u] for u in s_table[(a, b) if a < b else (b, a)]) for a, b in zip(lp, lp[1:] + lp[:1])) * 2 > len(lp) for lp in rloops]
    ins = [lp for lp, k in zip(rloops, is_inner) if k]
    outs = [lp for lp, k in zip(rloops, is_inner) if not k]
    if len(ins) != len(ploops) or len(outs) != len(hloops):
        odd = [f"cut: {len(ins)} inner and {len(outs)} outer ring loops, {len(ploops)} and {len(hloops)} wanted"]
        return Joined(odd=odd, why="The faces round the new quads could not be cut cleanly out of your original; try a wider Blend Width.", holes=hloops, taken=take)

    # one point list: the original, the patch, the result; zip each gap, lock every border point
    n_s, n_p = len(src_co), len(patch_co)
    allco = np.vstack((src_co, patch_co, co))
    s_normals = np.cross(src_co[tri_arr[:, 1]] - src_co[tri_arr[:, 0]], src_co[tri_arr[:, 2]] - src_co[tri_arr[:, 0]])

    def normal_at(points):
        return s_normals[_nearest(points, s_centres)]

    def matched(loops, others, at):
        oc = np.asarray([at[lp].mean(axis=0) for lp in others])
        return [(lp, others[int(np.argmin(np.linalg.norm(oc - src_co[lp].mean(axis=0), axis=1)))]) for lp in loops]

    tris = [stris[i] for i in np.flatnonzero(ring).tolist()]
    for a_loop, p_loop in matched(ins, ploops, patch_co):
        tris += _zipped(allco, a_loop, [n_s + v for v in p_loop], normal_at)
    for a_loop, h_loop in matched(outs, hloops, co):
        tris += _zipped(allco, a_loop, [n_s + n_p + v for v in h_loop], normal_at)
    seen_t: dict[frozenset, int] = {}
    for t in tris:  # two triangles the merge laid on the same three corners are a fold of zero size: both go
        seen_t[frozenset(t)] = seen_t.get(frozenset(t), 0) + 1
    tris = [t for t in tris if seen_t[frozenset(t)] == 1]
    want = {(min(a, b), max(a, b)) for lp in ploops for a, b in zip([n_s + v for v in lp], [n_s + v for v in lp[1:] + lp[:1]])}
    want |= {(min(a, b), max(a, b)) for lp in hloops for a, b in zip([n_s + n_p + v for v in lp], [n_s + n_p + v for v in lp[1:] + lp[:1]])}
    t_table = _edge_table(tris)
    loose = {e for e, users in t_table.items() if len(users) == 1}
    if loose != want or any(len(users) > 2 for users in t_table.values()):
        odd = [f"cut: the zipped collar has {len(loose - want)} open edges off the borders, {len(want - loose)} border edges closed, "
               f"{sum(len(users) > 2 for users in t_table.values())} edges with more than two faces"]
        return Joined(odd=odd, why="The faces round the new quads could not be cut cleanly out of your original; try a wider Blend Width.", holes=hloops, taken=take)
    used = np.unique(np.asarray(tris).ravel())
    remap = np.full(len(allco), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    locked = np.zeros(len(used), dtype=bool)
    locked[remap[[n_s + v for lp in ploops for v in lp] + [n_s + n_p + v for lp in hloops for v in lp]]] = True
    run = _turbo.reducer(allco[used], [tuple(int(remap[v]) for v in t) for t in tris], locked, 12)
    if run is None:
        return Joined(why="Joining needs the add-on's fast core, which is off or not loaded here.", final=True, taken=take)
    collar = int(take.sum() - region.sum())
    return SimpleNamespace(co=co, faces=faces, patch_co=patch_co, patch_faces=patch_faces, project=project, laid=laid, ploops=ploops,
                           hloops=hloops, take=take, run=run, collar=collar, locked=int(locked.sum()), triangles=len(tris),
                           wanted=max(2 * collar, int(locked.sum())))


def finish(prep, faces_wanted: int | None = None) -> Joined:
    """The join from a `prepare`: the collar's triangles read off the reducer run at `faces_wanted` (by default about
    the collar's own faces again, twice as many triangles), paired into quads round the patch, poles turned, welded.
    The reducer run is only read, so one `prepare` serves any number of `finish` calls."""
    from .chords import RELAX_PASSES, ChordReducer
    from .flatquad import pair_and_close
    from .types import MeshData

    try:
        from ..hardware import weld
    except ImportError:  # triadq on its own (the tests)
        from hardware import weld

    co, faces, patch_co, patch_faces, project = prep.co, prep.faces, prep.patch_co, prep.patch_faces, prep.project
    laid, ploops, hloops, take, n_p = prep.laid, prep.ploops, prep.hloops, prep.take, len(prep.patch_co)
    lco, flat = prep.run.level(int(prep.wanted if faces_wanted is None else faces_wanted))
    lco = np.asarray(lco, dtype=np.float64).reshape(-1, 3)
    ltris = [tuple(t) for t in np.asarray(flat).reshape(-1, 3).tolist()]
    border = {p.tobytes() for p in patch_co[[v for lp in ploops for v in lp]]} | {p.tobytes() for p in co[[v for lp in hloops for v in lp]]}

    # the collar's triangles turned and evened so that most pair into good quads, then paired (border points stay)
    free = np.asarray([p.tobytes() not in border for p in lco], dtype=bool)
    free[[v for e, users in _edge_table(ltris).items() if len(users) == 1 for v in e]] = False
    lco, lquads, ltris = _pair_collar(lco, ltris, free, project)
    lfaces = list(lquads) + list(ltris)

    # pair with the patch and one ring of kept faces round the cut as fixed neighbours; nothing passes through them
    on_cut = {v for lp in hloops for v in lp}
    hold = np.asarray([not take[i] and any(v in on_cut for v in f) for i, f in enumerate(faces)], dtype=bool)
    hold_ids = np.flatnonzero(hold).tolist()
    piece_co = np.vstack((lco, patch_co, co))
    piece = lfaces + [tuple(len(lco) + v for v in f) for f in patch_faces] + [tuple(len(lco) + n_p + v for v in faces[i]) for i in hold_ids]
    piece_co, piece = weld(piece_co, piece, only=np.asarray([p.tobytes() in border for p in piece_co]))
    fixed = frozenset(frozenset(f) for f in piece[len(lfaces) :])
    paired, _report = pair_and_close(MeshData(np.asarray(piece_co), piece, ["0"] * len(piece)), seed_count=2, force_quads=True,
                                     keep_quads=True, join_triangles=True, blocked=fixed)
    p_co = np.asarray(paired.vertices, dtype=np.float64)
    p_faces = [tuple(int(v) for v in f) for f in paired.faces]
    held_at = {_key(co, faces[i]): i for i in hold_ids}
    patch_keys = {_key(patch_co, f) for f in patch_faces}
    recipe_keys = {_key(patch_co, f) for f in patch_faces[:laid]}
    kinds = [2 if _key(p_co, f) in held_at else 1 if _key(p_co, f) in patch_keys else 0 for f in p_faces]

    # pole turning in the collar only (its border corners stay), then everything welded on the shared points
    c_co, c_faces, _u = _compact(p_co, [f for f, k in zip(p_faces, kinds) if k == 0])
    if c_faces:
        turner = ChordReducer(MeshData(c_co, c_faces, ["0"] * len(c_faces)))
        turner.turn_poles()
        turner.relax(RELAX_PASSES)  # even the collar's quads on the surface; its border corners are locked
        evened = turner.result()
        c_co, c_faces = np.asarray(evened.vertices, dtype=np.float64), [tuple(int(v) for v in f) for f in evened.faces]
        if project is not None:  # the closing's new corners lie on the flat collar faces, off a curved original: put back
            # only corners the collar alone uses move: none the patch, the held ring or the kept result has (by position)
            others = {p_co[v].tobytes() for f, k in zip(p_faces, kinds) if k != 0 for v in f} | border
            others |= {p.tobytes() for p in co} | {p.tobytes() for p in patch_co}
            loose = np.asarray([p.tobytes() not in others for p in c_co], dtype=bool)
            if loose.any():
                c_co = c_co.copy()
                c_co[loose] = project(c_co[loose])
    q_co, q_faces, _u = _compact(p_co, [f for f, k in zip(p_faces, kinds) if k == 1])
    held = [held_at[_key(p_co, f)] for f, k in zip(p_faces, kinds) if k == 2]  # the held ring, as it was: the result's own faces
    rest = np.flatnonzero(~take & ~hold)
    out_co = np.vstack((co, q_co, c_co))
    out_faces = [faces[i] for i in rest.tolist()] + [faces[i] for i in held]
    out_faces += [tuple(len(co) + v for v in f) for f in q_faces]
    out_faces += [tuple(len(co) + len(q_co) + v for v in f) for f in c_faces]
    n_kept = len(rest) + len(held)
    # weld only where a new point sits (c_co: corners put back on the original too). The held ring goes out as the result's
    # own faces, so points the result keeps apart on one spot (a seam split for UVs) stay apart unless a new quad meets them
    shared = {p.tobytes() for p in q_co} | {p.tobytes() for p in c_co}
    out_co, out_faces = weld(out_co, out_faces, only=np.asarray([p.tobytes() in shared for p in out_co]))
    out_co, out_faces, _u = _compact(np.asarray(out_co), out_faces)
    is_patch = np.zeros(len(out_faces), dtype=bool)
    is_patch[n_kept : n_kept + len(q_faces)] = True
    seam = np.zeros(len(out_faces), dtype=bool)
    seam[n_kept + len(q_faces) :] = True
    parent = np.empty(len(out_faces), dtype=np.int64)
    parent[: len(rest)] = rest
    parent[len(rest) : n_kept] = held
    t_ids = np.flatnonzero(take | hold)
    parent[n_kept:] = t_ids[_nearest(_centres(out_co, out_faces[n_kept:]), _centres(co, [faces[i] for i in t_ids.tolist()]))]
    j = Joined(out_co, out_faces, parent, is_patch, seam, take)
    j.holes = hloops
    j.laid = np.asarray([is_patch[k] and _key(out_co, f) in recipe_keys for k, f in enumerate(out_faces)], dtype=bool)
    j.recipe_cut = laid - int(j.laid.sum())
    j.folded_seam = int(folded_quads(out_co, [out_faces[k] for k in np.flatnonzero(seam).tolist()]).sum())
    j.open_edges = _open_edges(out_faces) - _open_edges(faces)
    if j.open_edges > 0 or any(len(users) > 2 for users in _edge_table(out_faces).values()):
        j.why = "The join left an opening in the mesh."
    elif not all(len(f) == 4 for f in out_faces):
        j.why = "The faces round the new quads did not all come out as quads."
    return j


def _key(points, face):
    return frozenset(points[v].tobytes() for v in face)


def _compact(points, faces):
    if not faces:
        return np.zeros((0, 3)), [], np.zeros(0, dtype=np.int64)
    used = np.unique(np.concatenate([np.asarray(f) for f in faces]))
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return points[used], [tuple(int(remap[v]) for v in f) for f in faces], used


def _newell(co, faces) -> np.ndarray:
    out = np.zeros((len(faces), 3))
    for i, f in enumerate(faces):
        p = co[list(f)]
        out[i] = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    return out


# --------------------------------------------------------------------------- the step-down band

BAND_CLOSE = 1.5  # a border with more than this many times the points of its cut gets a band
BAND_STEPS = 6  # the band's outer row is walked out in this many short steps on the source
BAND_WIDTH = 1.4  # each band is this many of its outer (coarse) edges wide, as headlayout's band round the face


def step_band(patch_co, patch_faces, co, faces, project, holes):
    """The patch with rows round each border that step its density down to the cut it will meet (headlayout's band:
    two rows, three fine edges into one at the columns that keep the outer row's edges most even along the walked-out
    line, `headlayout.step_units` / `step_down`), band after
    band while a border has more than `BAND_CLOSE` times the points of its cut (`holes`: the cut's point loops from a
    first try of `join`). None when they already match, so the eye and the leg get no band. Returns (points, faces,
    per face True for a band quad). The band lies on the source through `project`."""
    from .headlayout import _Acc, _counts_band, step_down, step_units

    acc = _Acc()
    for q in np.asarray(patch_co, dtype=np.float64):
        acc.add(q, "patch")
    for f in patch_faces:
        acc.quad(*f, "patch")
    while True:
        pts = np.asarray(acc.p)
        loops, pinched = boundary_loops(acc.faces, np.arange(len(acc.faces)))
        if pinched or not loops:
            break
        grew = False
        for lp in loops:
            lp = lp[::-1]  # the border runs with the patch's faces; the band's first row runs against it
            n = len(lp)
            ring = pts[lp]
            length = float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum())
            target = len(min(holes, key=lambda h: float(np.linalg.norm(np.asarray(h).mean(axis=0) - ring.mean(axis=0)))))
            if n <= BAND_CLOSE * target:
                continue
            coarse = length / target
            m = _counts_band(n, length, coarse)
            if m >= n:
                continue
            # outward on the surface: square to the border and to the patch's normal there, away from the patch
            inner = {}
            for face in acc.faces:
                for k in range(4):
                    a, b = face[k], face[(k + 1) % 4]
                    inner.setdefault(a, []).append(b)
                    inner.setdefault(b, []).append(a)
            on = set(lp)
            tang = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
            into = np.asarray([pts[[w for w in inner[v] if w not in on] or [v]].mean(axis=0) for v in lp]) - ring
            normal = np.cross(tang, into)
            out = np.cross(normal, tang)
            out *= np.sign((out * -into).sum(axis=1, keepdims=True) + 1e-30)
            out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)
            off = ring.copy()
            for _ in range(BAND_STEPS):  # walked out in short steps, each put back on the source, so it follows a turn
                off = project(off + (BAND_WIDTH * coarse / BAND_STEPS) * out)
            f, units = step_units(n, m, off)  # units where the walked-out row is crowded, so its edges come out even
            cols = [f[q] % n for q in range(m)]
            b_pts = off[cols]  # each coarse column starts straight out from its first fine point
            c_pts = project(0.5 * (ring[cols] + b_pts))
            b = acc.adds(b_pts, "band")
            c = acc.adds(c_pts, "band")
            step_down(acc, list(lp) + [lp[0]], c + [c[0]], b + [b[0]], units, lambda pa, pc: project((0.5 * (pa + pc))[None])[0], "band")
            grew = True
        if not grew:
            break
    return np.asarray(acc.p), list(acc.faces), np.asarray([part == "band" for part in acc.part], dtype=bool)


def cap_grid(points, ring, project=None):
    """(points, quads) closing a loop of an even number of points with one grid (transfinite, Coons 1967): sides of
    a and b edges, 2a + 2b = len(ring), as near square as the count allows; four 3-poles at its corners. The quads run
    the ring the way it is given; new points go on the source through `project`."""
    from .refill import grid_points

    points = np.asarray(points, dtype=np.float64)
    ring = [int(v) for v in ring]
    n = len(ring)
    if n % 2 or n < 4:
        raise ValueError("an opening with an odd number of corners cannot be closed with quads")
    a = n // 4
    b = n // 2 - a
    cut = [0, a, a + b, 2 * a + b, n]
    sides = [points[[ring[k % n] for k in range(cut[s], cut[s + 1] + 1)]] for s in range(4)]
    grid = grid_points(sides)  # (a + 1, b + 1, 3)
    index = np.full((a + 1, b + 1), -1, dtype=np.int64)
    border = [(i, 0) for i in range(a)] + [(a, j) for j in range(b)] + [(i, b) for i in range(a, 0, -1)] + [(0, j) for j in range(b, 0, -1)]
    for k, (i, j) in enumerate(border):
        index[i, j] = ring[k]
    inner = [(i, j) for i in range(1, a) for j in range(1, b)]
    new = grid[tuple(np.asarray(inner).T)] if inner else np.zeros((0, 3))
    if project is not None and len(new):
        new = project(new)
    for k, (i, j) in enumerate(inner):
        index[i, j] = len(points) + k
    quads = [(int(index[i, j]), int(index[i + 1, j]), int(index[i + 1, j + 1]), int(index[i, j + 1])) for i in range(a) for j in range(b)]
    return np.vstack((points, new)), quads
