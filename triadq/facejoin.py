# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Put a rebuilt region's quads into a result along the region's border (the recipe tools' join).

A recipe (a face layout, a ring stack on a limb, rings round a hole) builds new quads for part of the surface: a
patch with one or more open border loops. `join` finds the result faces the patch covers, takes them out with one ring
of faces round them, so a narrow gap is left between each hole in the result and the patch border it faces, closes
each gap with a strip of triangles (each step goes to the nearer of the two next points, as when joining two outlines
in Fuchs, Kedem and Uselton 1977), and pairs those triangles into quads with the add-on's own pairing, every quad of
the result and of the patch kept whole. The result's corners are not moved and the patch is used as built.

    joined = join(co, faces, patch_co, patch_faces)
    joined.co, joined.faces    the new result (all quads when it worked)
    joined.parent              per new face: the result face it came from (or the nearest taken-out one)
    joined.patch, joined.seam  per new face: from the patch / from the gap strip
    joined.why                 "" or what went wrong, in plain words (then co and faces are None)
    joined.odd                 per patch border loop: True when its gap has an odd number of points (a recipe can
                               rebuild with one spoke more or less)

Plain NumPy and the add-on's pairing; no bpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .checks import folded_quads
from .patch import boundary_loops

SAMPLE = 0.25  # border samples per result edge length: dense enough that the wall of faces has no gap
LEAK = 0.9  # an "inside" this big a share of the result means the wall leaked: refused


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
    old: list = field(default_factory=list)  # the new faces in the numbers of (result corners, then patch corners)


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


def covered(co, faces, patch_co, patch_faces, rings: int = 1):
    """(bool per result face the patch takes the place of, the patch's border loops, why). The patch border is traced
    over the result as a wall of faces (the faces nearest to points along it, and the faces round those); the faces the
    wall closes in, on the side of the patch's own middle, are covered too."""
    co, patch_co = np.asarray(co, dtype=np.float64), np.asarray(patch_co, dtype=np.float64)
    loops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
    if pinched or not loops:
        return None, [], "The new quads have no clean border to join along."
    centres = _centres(co, faces)
    table = _edge_table(faces)
    edge = float(np.mean([np.linalg.norm(co[a] - co[b]) for a, b in list(table)[: 20000]]))
    wall = np.zeros(len(faces), dtype=bool)
    for lp in loops:
        wall[_nearest(_samples(patch_co, lp, SAMPLE * edge), centres)] = True
    ring = wall.copy()  # and `rings` of faces round the wall: a wall one face thick can leak where the border clips a corner
    for _ in range(int(rings)):
        grown = ring.copy()
        for users in table.values():
            if any(ring[u] for u in users):
                grown[users] = True
        ring = grown
    on_border = np.zeros(len(patch_co), dtype=bool)
    on_border[np.concatenate([np.asarray(lp) for lp in loops])] = True
    middle = np.flatnonzero(~on_border & np.isin(np.arange(len(patch_co)), np.unique(np.concatenate([np.asarray(f) for f in patch_faces]))))
    label = _components(len(faces), _pairs(table), ~ring)
    if len(middle):
        near = _nearest(patch_co[middle[:: max(1, len(middle) // 200)]], centres)
        seen = label[near]
        seen = seen[seen >= 0]
    else:
        seen = np.zeros(0, dtype=np.int64)
    inside = np.isin(label, np.unique(seen)) if len(seen) else np.zeros(len(faces), dtype=bool)
    if inside.sum() > LEAK * len(faces):
        return None, loops, "The new quads' border does not close round a part of the result."
    return inside | ring, loops, ""


THIN = 6.0  # a strip quad this many times longer than wide costs extra (10 plus its length over width)
FAN = 0.3  # extra cost of a strip quad with three corners on one loop: a quad with two on each is better


def strip_quads(a_pts, b_pts) -> list[tuple[int, ...]]:
    """Quads closing the gap between two closed loops running the same way (indices into a, then into b offset by
    len(a)), turned to run against the loops (the way the faces beside them do). Each quad takes two steps along the
    loops: one on each (two corners on each loop) or two on one (three corners on it). The cheapest way round is found
    by dynamic programming over (steps on a, steps on b), as Fuchs, Kedem and Uselton 1977 do for triangles; a quad
    costs 1 - its quality (`patch.quad_quality`), plus `FAN` with three corners on one loop, plus 100 when it folds.
    A few starting points round a, each with a few on b near it, are tried. An odd number of points in all has no way round: the
    caller makes them even."""
    from .patch import quad_quality

    na, nb = len(a_pts), len(b_pts)
    moves = ((1, 1), (2, 0), (0, 2))
    ia, jb = np.arange(na + 1), np.arange(nb + 1)
    best = None
    for i0 in sorted({0, na // 3, (2 * na) // 3}):  # the walk must start on a shared edge: three places round a are tried
        a = np.roll(a_pts, -i0, axis=0)
        near = int(np.argmin(np.linalg.norm(b_pts - a[0], axis=1)))
        for shift in (0, 1, -1, 2, -2):
            j0 = (near + shift) % nb
            b = np.roll(b_pts, -j0, axis=0)
            cost_of = []
            for kind, (di, dj) in enumerate(moves):  # the cost of every quad each move could make, all at once
                corners = [a[(ia[:, None] + t) % na] + 0 * jb[None, :, None] for t in range(di + 1)]
                corners += [b[(jb[None, :] + t) % nb] + 0 * ia[:, None, None] for t in range(dj, -1, -1)]
                q = np.stack(corners, axis=2)
                quality = quad_quality(q)
                sides = np.linalg.norm(np.roll(q, -1, axis=2) - q, axis=3)
                thin = sides.max(axis=2) / np.maximum(sides.min(axis=2), 1e-30)  # long thin quads cost too
                cost_of.append((1.0 - quality + (FAN if kind else 0.0) + np.where(quality <= 0.0, 100.0, 0.0) + np.where(thin > THIN, 10.0 + thin, 0.0)).tolist())
            cost = np.full((na + 1, nb + 1), np.inf).tolist()
            move = [[0] * (nb + 1) for _ in range(na + 1)]
            cost[0][0] = 0.0
            for s_ in range(0, na + nb, 2):  # states with i + j = s_, in order
                for i in range(max(0, s_ - nb), min(na, s_) + 1):
                    j = s_ - i
                    here = cost[i][j]
                    if here == float("inf"):
                        continue
                    for kind, (di, dj) in enumerate(moves):
                        if i + di <= na and j + dj <= nb:
                            c = here + cost_of[kind][i][j]
                            if c < cost[i + di][j + dj]:
                                cost[i + di][j + dj], move[i + di][j + dj] = c, kind
            if cost[na][nb] == float("inf"):
                continue
            quads, i, j = [], na, nb
            while i or j:
                di, dj = moves[move[i][j]]
                i, j = i - di, j - dj
                q = [(i0 + i + t) % na for t in range(di + 1)] + [na + (j0 + j + t) % nb for t in range(dj, -1, -1)]
                quads.append(tuple(q[::-1]))
            if best is None or cost[na][nb] < best[0]:
                best = (cost[na][nb], quads)
    return [] if best is None else best[1]


def _round_off(pairs, region) -> np.ndarray:
    """The region with its notches filled: a face outside it with two or more sides on its edge joins it, until none
    has. A cut through quads runs in steps; this takes the steps' inner corners, so the edge runs smoother (on the
    bust, filling only faces with three sides on the edge left 12 strip quads folded, two or more left none)."""
    region = np.asarray(region, dtype=bool).copy()
    while True:
        cross = pairs[region[pairs[:, 0]] != region[pairs[:, 1]]]
        outside = np.where(region[cross[:, 0]], cross[:, 1], cross[:, 0])
        grow = np.bincount(outside, minlength=len(region)) >= 2
        if not grow.any():
            return region
        region |= grow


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


def join(co, faces, patch_co, patch_faces, region=None, project=None, rings: int = 1) -> Joined:
    """The result with the patch put in (see the module note). `region`: bool per result face the patch replaces, when
    the recipe knows it; else `covered` finds it. `project` (points -> nearest points on the source) keeps the strip's
    middle loop on the source."""
    co = np.asarray(co, dtype=np.float64)
    faces = [tuple(int(v) for v in f) for f in faces]
    patch_co = np.asarray(patch_co, dtype=np.float64)
    patch_faces = [tuple(int(v) for v in f) for f in patch_faces]
    if not faces or not patch_faces:
        return Joined(why="Nothing to join: the result or the new quads are empty.")
    if region is None:
        region, _loops, why = covered(co, faces, patch_co, patch_faces, rings)
        if why:
            return Joined(why=why)
    region = np.asarray(region, dtype=bool)
    if not region.any():
        return Joined(why="The new quads do not lie on the result.")
    # patch faces turned to face the way the result faces there
    taken = np.flatnonzero(region)
    near = taken[_nearest(_centres(patch_co, patch_faces), _centres(co, [faces[i] for i in taken.tolist()]))]
    if ((_newell(patch_co, patch_faces) * _newell(co, [faces[i] for i in near.tolist()])).sum(axis=1) < 0).sum() > len(patch_faces) / 2:
        patch_faces = [f[::-1] for f in patch_faces]
    ploops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
    if pinched or not ploops:
        return Joined(why="The new quads have no clean border to join along.")
    table = _edge_table(faces)
    pairs = _pairs(table)
    border = {e for e, users in table.items() if len(users) == 1}
    region = _islands_in(pairs, _round_off(pairs, region), len(ploops))
    if region.sum() > LEAK * len(faces):
        return Joined(why="The cut round the new quads grew over most of the result.")
    # a patch border with nothing of the result beyond it (a ring stack ending at a tip the cut took in whole) is closed
    hloops, _p = boundary_loops(faces, np.flatnonzero(~region))
    holes = [lp for lp in hloops if not all(((a, b) if a < b else (b, a)) in border for a, b in zip(lp, lp[1:] + lp[:1]))]
    if 0 < len(holes) < len(ploops):
        hc = np.asarray([co[lp].mean(axis=0) for lp in holes])
        far = sorted(ploops, key=lambda lp: -float(np.linalg.norm(hc - patch_co[lp].mean(axis=0), axis=1).min()))
        for lp in far[: len(ploops) - len(holes)]:
            patch_co, cap = cap_grid(patch_co, lp[::-1], project)  # against the patch's own run of the border
            patch_faces = patch_faces + cap
        ploops, pinched = boundary_loops(patch_faces, np.arange(len(patch_faces)))
        if pinched or not ploops:
            return Joined(why="The new quads have no clean border to join along.")
    return _lay(co, faces, patch_co, patch_faces, ploops, region, border, project)


def _lay(co, faces, patch_co, patch_faces, ploops, region, border, project=None) -> Joined:
    """One try of the join with this cut: the hole loops matched to the patch borders and the strips laid."""
    kept_ids = np.flatnonzero(~region)
    hloops, pinched = boundary_loops(faces, kept_ids)
    if pinched:
        return Joined(why="The cut round the new quads touches itself; try marks a little further from thin parts.")
    hloops = [lp for lp in hloops if not all(((a, b) if a < b else (b, a)) in border for a, b in zip(lp, lp[1:] + lp[:1]))]
    if len(hloops) != len(ploops):
        return Joined(why=f"The new quads have {len(ploops)} border{'s' if len(ploops) != 1 else ''} but the cut in the result has {len(hloops)}.")
    hc = np.asarray([co[lp].mean(axis=0) for lp in hloops])  # each patch border with the hole nearest to it, one to one
    pairs, used = [], set()
    for lp in sorted(ploops, key=len, reverse=True):
        d = np.linalg.norm(hc - patch_co[lp].mean(axis=0), axis=1)
        k = next(k for k in np.argsort(d).tolist() if k not in used)
        used.add(k)
        pairs.append((hloops[k], lp))
    odd = [(len(h) + len(p)) % 2 == 1 for h, p in pairs]
    if any(odd):
        return Joined(why="A gap round the new quads has an odd number of points, so it cannot be closed with quads alone.", odd=odd, holes=[h for h, _p in pairs])
    base = len(co)
    allco = np.vstack((co, patch_co))
    out = [faces[i] for i in kept_ids.tolist()]
    new = [tuple(base + v for v in f) for f in patch_faces]
    seam_faces = []
    for h, p in pairs:
        ring = [base + v for v in p][::-1]  # the patch border runs against the hole: turned to run with it
        ids = list(h) + ring
        seam_faces += [tuple(ids[v] for v in q) for q in strip_quads(co[h], allco[ring])]
    allf = out + new + seam_faces
    used_v = np.unique(np.concatenate([np.asarray(f) for f in allf]))
    remap = np.full(len(allco), -1, dtype=np.int64)
    remap[used_v] = np.arange(len(used_v))
    nfaces = [tuple(int(remap[v]) for v in f) for f in allf]
    k0, k1 = len(out), len(out) + len(new)
    is_patch = np.zeros(len(nfaces), dtype=bool)
    is_patch[k0:k1] = True
    seam = np.zeros(len(nfaces), dtype=bool)
    seam[k1:] = True
    taken = np.flatnonzero(region)
    nco = allco[used_v]
    parent = np.empty(len(nfaces), dtype=np.int64)
    parent[:k0] = kept_ids
    parent[k0:] = taken[_nearest(_centres(nco, nfaces[k0:]), _centres(co, [faces[i] for i in taken.tolist()]))]
    j = Joined(nco, nfaces, parent, is_patch, seam, region)
    j.old = allf
    j.holes = [h for h, _p in pairs]
    j.folded_seam = int(folded_quads(nco, nfaces[k1:]).sum())
    j.open_edges = _open_edges(nfaces) - _open_edges(faces)
    if j.open_edges:
        j.why = "The join left an opening in the mesh."
    return j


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
    two rows, three fine edges into one at evenly spread columns, `headlayout.step_units` / `step_down`), band after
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
            f, units = step_units(n, m)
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
