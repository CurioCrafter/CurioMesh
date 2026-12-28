# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Game LODs that keep what the mesh already has: every UV layer, vertex colours, normals, materials and vertex
groups. Triangles in, triangles out: no new topology and no bake, so one texture set serves every LOD.

    from <the add-on package> import gamelod
    report = gamelod.make_lods(obj, [20000, 8000, 2500], quest=3400, far=600)

How it works (and why a million triangles take seconds, not minutes):
- One run of the native edge-collapse reducer (`turbo` Reducer / SeamReducer) takes the welded mesh all the way down
  and records every collapse, so every LOD is a prefix of the same run: the LODs are a chain, and each size after the
  first costs a replay. Quadric error metrics: Garland and Heckbert 1997, "Surface Simplification Using Quadric Error
  Metrics".
- UV seams, hard edges and material borders are handed to the reducer as edges to keep (Hoppe 1996, "Progressive
  Meshes": a vertex on a kept edge only slides along it and lands on the other end, so its data stays the source's).
- The reducer moves positions only. Every other channel is read back from the source afterwards, all corners at once:
  each output corner takes the nearest source point on its own side of every seam (its own UV island), so a triangle
  never reads texture from the island next door. That is the part Blender's Decimate cannot do.
- A big mesh is first cut in pieces by place and every piece is reduced on its own core to a working size, with the
  points the pieces share held still so they join again exactly. The one run for the LODs then starts from that.
- Close Small Gaps (`close_gaps`): a model full of tiny gaps and tunnels, as AI models are, can't go below the triangles
  they need, and folds up on the way there. With it on, the run may close them where that costs least (see
  `native/src/gaps.rs`). A size that keeps its seams closes no gaps; the shape error says which of the two it gets.
- A size that can't hold every seam keeps those between large islands first, longest first, as many as fit. How much of its
  surface then still shows the right part of the texture is measured, and says whether the maps can stay or a new one is due.
- Every size says how far it is from the source and from how far away a headset shows that (`triadq/seen.py`).
Nothing here loops over faces in Python.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import threading
import time
from typing import NamedTuple

import numpy as np

try:
    from . import sliced, turbo
    from .triadq import seen, tasks
except ImportError:  # repository checkout (tests put the repo root on sys.path)
    import sliced
    import turbo
    from triadq import seen, tasks

WELD = 1e-6  # of the mesh's size: points nearer than this are one point (glTF and FBX split them at every UV seam)
SAME = {"uv": 1e-5, "col": 2e-3, "normal": 2e-2, "weights": 1e-4}  # two corners hold the same value within this
SHARP_SHARE = 0.5  # more hard edges than this share of all edges: the mesh is faceted, and no edge is special
CARDS_SHARE = 0.1  # more open edges than this: leaves and fronds on cards, where Blender's Decimate keeps more of the shape
NEAR_ENOUGH = 1.01  # a run that stops within 1 % above the size asked for (or 2 triangles, a collapse takes two) counts as reaching it
ISLAND_GAP = 4.0  # islands are moved this many mesh sizes apart for the nearest-face lookup
NUDGE = 0.02  # a corner looks for its side of a seam this far towards the middle of its triangle
SIDE = 0.2  # of its triangle's spread of values: a corner that reads further than this from its point's value is across a seam
BIG = 200_000  # triangles: from here the mesh is first reduced in pieces, on every core
WORKING = 8  # the pieces go down to this many times the biggest size asked for
PIECE = 40_000  # triangles a piece holds at least
SEAM_COST = 0.25  # keeping seams and hard edges may cost a size this much more shape error before it is made without them
PROBES = 20_000  # source points the shape error is measured from
SMEAR = 8.0  # a triangle whose UV area per surface area is this far off its source triangle's (or turned over) is laid out again
OWN_NORMALS = 0.5  # of the source's triangles: below this a LOD is too coarse for the source's normals (they shade it blotchy)
FEWER = 4  # a size that can't hold its seams tries again with this many times fewer of them, the least important left out
FEWEST = 256  # under one in this many seam edges none are kept: so few hold no island in place, and each try is a run of its own
OFF_TEXTURE = 0.004  # of the UV square, 4 pixels of a 1K map: a spot that reads further than this from its own place shows the wrong texture
WRONG_SHARE = 0.05  # of a size's surface showing the wrong texture: over this it needs a new map
CLOSEST = 0.01  # metres: a difference that can only be seen from nearer than this is none
FINE = 1.01  # a size found by its error is within 1 % of the smallest that does it
REACH = 30.0  # past an island's edge a value is carried on at the edge face's own rate, up to this many face sizes out


class Within(NamedTuple):
    """A size asked for by its error instead of its triangles: the smallest that stays this close to the source, in scene
    units. For "can't be seen from 3 m away": `Within(seen.allowed(3.0))`."""

    error: float


# --------------------------------------------------------------------------- arrays only (no Blender until `lod_steps`)


def reaches(got: int, size: int) -> bool:
    """Is a run that stopped at `got` triangles as good as the `size` asked for?"""
    return got <= max(size * NEAR_ENOUGH, size + 2)


def weld(co: np.ndarray, tolerance: float = WELD) -> tuple[np.ndarray, np.ndarray]:
    """(welded points, the welded point each input point is). Points in the same cell of size `tolerance` x the mesh become one."""

    low = co.min(axis=0)
    span = float((co.max(axis=0) - low).max()) or 1.0
    cell = np.floor((co - low) / (span * tolerance) + 0.5).astype(np.int64)  # at most 1/tolerance: 20 bits at the default
    key = cell[:, 0] | (cell[:, 1] << 21) | (cell[:, 2] << 42)
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return co[first], inverse.reshape(-1)


def edge_pairs(tris: np.ndarray, count: int) -> dict:
    """The edges two triangles share: for each, the corners (3 * triangle + k) at its low and high end on both sides."""

    corner = np.arange(tris.size)
    after = (corner.reshape(-1, 3)[:, [1, 2, 0]]).reshape(-1)  # the corner at the other end of the half-edge that starts here
    a = tris.reshape(-1)
    b = a[after]
    low, high = np.where(a < b, corner, after), np.where(a < b, after, corner)
    key = np.minimum(a, b) * np.int64(count) + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    key = key[order]
    start = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    uses = np.diff(np.concatenate((start, [len(key)])))
    two = start[uses == 2]
    h1, h2 = order[two], order[two + 1]
    return {"low1": low[h1], "high1": high[h1], "low2": low[h2], "high2": high[h2], "tri1": h1 // 3, "tri2": h2 // 3,
            "open": int((uses == 1).sum()), "crowded": int((uses > 2).sum()), "edges": len(start)}  # fmt: skip


def joined(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest member of each connected group, per node, for `count` nodes joined by the pairs a-b.

    `triadq.issues.components` with the same answer. That one passes labels along one neighbour a round, which on a
    million triangles took 10 to 25 s a layer; here whole groups are hooked together each round (the bigger root under
    the smaller, then every label jumps to its root), after Shiloach and Vishkin 1982, "An O(log n) parallel
    connectivity algorithm", so the rounds are few."""

    label = np.arange(count)
    while len(a):
        ra, rb = label[a], label[b]
        apart = ra != rb
        if not apart.any():
            break
        a, b, ra, rb = a[apart], b[apart], ra[apart], rb[apart]
        high, low = np.maximum(ra, rb), np.minimum(ra, rb)
        order = np.argsort(high, kind="stable")
        high, low = high[order], low[order]
        start = np.flatnonzero(np.concatenate(([True], high[1:] != high[:-1])))
        label[high[start]] = np.minimum.reduceat(low, start)  # a root, so its label was itself: any lower one is news
        while True:  # jump to the label's own label until it settles
            jumped = label[label]
            if (jumped == label).all():
                break
            label = jumped
    return label


def same_across(pairs: dict, rows: np.ndarray, tolerance: float) -> np.ndarray:
    """Per shared edge: do both ends hold the same `rows` value (one row per corner) on both sides?"""

    def near(x, y):
        return (np.abs(rows[x] - rows[y]) <= tolerance).all(axis=1)

    return near(pairs["low1"], pairs["low2"]) & near(pairs["high1"], pairs["high2"])


def bary_nearest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray, sides: bool = False):
    """Weights (N, 3) of the point of each triangle abc nearest to p. With `sides`: (weights, the side 0..2 the point
    was pulled back to or -1 for inside, the weights of p's own foot on the triangle's plane, not pulled back)."""

    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = d00 * d11 - d01 * d01
        v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    out = np.stack((1.0 - v - w, v, w), axis=1)
    free = out.copy()
    side_of = np.full(len(p), -1)
    off = ~np.isfinite(out).all(axis=1) | (out.min(axis=1) < 0.0)
    if off.any():  # outside the triangle (or the triangle is a sliver): the nearest point is on one of its sides
        q, tri = p[off], (a[off], b[off], c[off])
        best, best_d, best_side = np.zeros((len(q), 3)), np.full(len(q), np.inf), np.zeros(len(q), np.int64)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            side = tri[j] - tri[i]
            t = np.clip(((q - tri[i]) * side).sum(1) / np.maximum((side * side).sum(1), 1e-300), 0.0, 1.0)
            away = ((tri[i] + side * t[:, None] - q) ** 2).sum(1)
            better = away < best_d
            weights = np.zeros((len(q), 3))
            weights[:, i], weights[:, j] = 1.0 - t, t
            best[better], best_d[better], best_side[better] = weights[better], away[better], i
        out[off], side_of[off] = best, best_side
    return (out, side_of, free) if sides else out


class Lookup:
    """One group of source layers (all cut along the same edges), ready to be read at any output corner."""

    def __init__(self, co: np.ndarray, tris: np.ndarray, pairs: dict, same: np.ndarray, rows: np.ndarray, uv_at: tuple = ()):
        self.co, self.tris, self.rows = co, tris, rows  # rows: (triangles, 3, D), a value per source corner
        self.uv_at = uv_at  # the columns of `rows` where a UV layer starts
        self.sided = not bool(same.all())  # no cut at all: every corner at a point reads the same value
        label = joined(len(tris), pairs["tri1"][same], pairs["tri2"][same])
        self.island = np.unique(label, return_inverse=True)[1].reshape(-1)
        self.islands = int(self.island.max()) + 1 if len(tris) else 1
        # Islands are moved apart, so one tree answers "the nearest face of my own island" for all of them at once.
        self.side = int(np.ceil(self.islands ** (1.0 / 3.0)))
        self.gap = ISLAND_GAP * (float((co.max(axis=0) - co.min(axis=0)).max()) or 1.0)
        apart = co[tris] + self._place(self.island)[:, None, :]
        self.tree = seen.tree(apart.reshape(-1, 3), np.arange(3 * len(tris)).reshape(-1, 3))
        # The sides of each face that are the edge of its island (a seam, or the open edge of the mesh).
        self.edge = np.ones(3 * len(tris), bool)
        for low, high in ((pairs["low1"][same], pairs["high1"][same]), (pairs["low2"][same], pairs["high2"][same])):
            first = np.where((high - low) % 3 == 1, low, high)  # side k runs from corner k to corner k + 1
            self.edge[first] = False
        self.edge = self.edge.reshape(-1, 3)

    def _place(self, island):
        return np.stack((island % self.side, (island // self.side) % self.side, island // (self.side * self.side)), axis=1) * self.gap

    def _read(self, near: np.ndarray, island: np.ndarray, at: np.ndarray) -> np.ndarray:
        """The value at `at` on the face of `island` nearest to `near`."""
        face = self.tree.nearest(near + self._place(island))[1]
        corners = self.tris[face]
        weights, side, free = bary_nearest(at, self.co[corners[:, 0]], self.co[corners[:, 1]], self.co[corners[:, 2]], sides=True)
        # A point past the edge of its island (its triangle hangs over a seam that moved) carries the value on at the
        # edge face's own rate instead of stopping at the edge, so the triangle keeps its texel size and does not smear.
        past = (side >= 0) & self.edge[face, np.maximum(side, 0)] & np.isfinite(free).all(axis=1) & (np.abs(free).max(axis=1) <= REACH)
        weights[past] = free[past]
        rows = self.rows[face]
        flat = (rows[:, 0] == rows[:, 1]) & (rows[:, 1] == rows[:, 2])  # one value all over the face (an id) comes back exactly
        return np.where(flat, rows[:, 0], (rows * weights[:, :, None]).sum(axis=1))

    def read(self, out_co: np.ndarray, out_tris: np.ndarray, owner: np.ndarray) -> np.ndarray:
        """(output triangles, 3, D): each output corner's value, from its own island (the island of the source triangle it started as).

        Corners that meet at a point inside an island share one value, to the last digit, so nothing splits there. Where
        an island meets itself along a seam (a tube, a slit) a corner reads its own side instead: the face nearest a spot
        just inside its own triangle."""

        island = self.island[owner]
        wedge, back = np.unique(out_tris * np.int64(self.islands) + island[:, None], return_inverse=True)  # a point, and the island it is seen from
        point = out_co[wedge // self.islands]
        shared = self._read(point, wedge % self.islands, point)[back.reshape(-1)]
        p = out_co[out_tris]
        if not self.sided:
            return self._unsmear(shared.reshape(len(out_tris), 3, -1), p, owner)
        inside = (p + NUDGE * (p.mean(axis=1, keepdims=True) - p)).reshape(-1, 3)
        own = self._read(inside, np.repeat(island, 3), p.reshape(-1, 3))
        tri = own.reshape(len(out_tris), 3, -1)
        spread = np.sqrt(np.maximum.reduce([((tri[:, i] - tri[:, j]) ** 2).sum(axis=1) for i, j in ((0, 1), (1, 2), (2, 0))]))
        across = np.sqrt(((own - shared) ** 2).sum(axis=1)) > SIDE * np.repeat(spread, 3)
        return self._unsmear(np.where(across[:, None], own, shared).reshape(len(out_tris), 3, -1), p, owner)

    def wrong_share(self, level: dict, values: np.ndarray) -> float:
        """Share of a size's surface that shows another part of the texture than the source does there: `values` (what
        `read` gave its corners) against the nearest spot of the same island, for every UV layer."""

        face, weights, points = seen.spread(level["co"], level["tris"], PROBES)
        near = self.tree.nearest(points + self._place(self.island[level["owner"][face]]))[1]
        corners = self.co[self.tris[near]]
        there = (self.rows[near] * bary_nearest(points, corners[:, 0], corners[:, 1], corners[:, 2])[:, :, None]).sum(axis=1)
        here = (values[face] * weights[:, :, None]).sum(axis=1)
        return max((float((np.linalg.norm((here - there)[:, at : at + 2], axis=1) > OFF_TEXTURE).mean()) for at in self.uv_at), default=0.0)

    def _unsmear(self, values: np.ndarray, p: np.ndarray, owner: np.ndarray) -> np.ndarray:
        """Triangles that hang over a seam that moved can come out with their UVs squeezed, stretched or turned over.
        Those are laid out again whole, on the UV plane of the source triangle they started as: the same texel size and
        the same way round as the source, at the price of three corners of their own."""

        def twice_area(x):  # (n, 3, 2) or (n, 3, 3)
            a, b = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
            return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] if x.shape[2] == 2 else np.linalg.norm(np.cross(a, b), axis=1)

        bad = np.zeros(len(values), bool)
        src = self.co[self.tris[owner]]
        with np.errstate(divide="ignore", invalid="ignore"):
            for at in self.uv_at:
                was = twice_area(self.rows[owner][:, :, at : at + 2]) / twice_area(src)
                now = twice_area(values[:, :, at : at + 2]) / twice_area(p)
                ratio = now / was
                bad |= (np.abs(was) > 1e-12) & ~((ratio > 1.0 / SMEAR) & (ratio < SMEAR))
        if bad.any():
            s, rows = src[bad], self.rows[owner[bad]]
            for k in range(3):
                free = bary_nearest(p[bad, k], s[:, 0], s[:, 1], s[:, 2], sides=True)[2]
                ok = np.isfinite(free).all(axis=1) & (np.abs(free).max(axis=1) < 1e4)
                laid = (rows * np.where(ok[:, None], free, np.nan)[:, :, None]).sum(axis=1)
                values[bad, k] = np.where(ok[:, None], laid, values[bad, k])
        return values


def _groups(pairs: dict, layers: dict, nt: int) -> list[dict]:
    """Layers cut along the same edges, together: [{"names", "widths", "same" (per shared edge), "rows" (triangles, 3, D)}]."""

    groups: dict[bytes, dict] = {}
    for name, rows in layers.items():
        rows = rows.reshape(nt, 3, -1)
        same = same_across(pairs, rows.reshape(nt * 3, -1), SAME[name.split(":")[0]])
        group = groups.setdefault(same.tobytes(), {"same": same, "names": [], "parts": []})
        group["names"].append(name)
        group["parts"].append(rows)
    for group in groups.values():
        group["widths"] = [part.shape[2] for part in group["parts"]]
        group["uv_at"] = tuple(int(at) for name, at in zip(group["names"], np.cumsum([0] + group["widths"][:-1])) if name.startswith("uv:"))
        group["rows"] = np.concatenate(group.pop("parts"), axis=2)
    return list(groups.values())


def _kept_edges(pairs: dict, tris: np.ndarray, groups: list[dict], material, keep_seams: bool, keep_sharp: bool, notes: list | None = None, co: np.ndarray | None = None) -> np.ndarray:
    """(E, 2) point pairs: the shared edges the reducer keeps as edges (UV seams, hard edges, material borders). With `co`
    the ones that matter most come first: those between large pieces of surface, then the longer seams."""

    hard = np.zeros(len(pairs["tri1"]), bool)
    for group in groups:
        for name in group["names"]:
            kind = name.split(":")[0]
            if (kind == "uv" and keep_seams) or (kind == "normal" and keep_sharp):
                cut = ~group["same"]
                if kind == "normal" and cut.sum() > SHARP_SHARE * max(len(cut), 1):
                    if notes is not None:
                        notes.append("Hard edges not kept: over half the edges are hard, so the mesh is faceted.")
                else:
                    hard |= cut
    if material is not None and len(material):
        hard |= material[pairs["tri1"]] != material[pairs["tri2"]]
    flat = tris.reshape(-1)
    kept = np.stack((flat[pairs["low1"][hard]], flat[pairs["high1"][hard]]), axis=1)
    if co is None or not len(kept):
        return kept
    region = joined(len(tris), pairs["tri1"][~hard], pairs["tri2"][~hard])  # the pieces of surface these edges bound
    corners = co[tris]
    area = np.bincount(region, np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1), len(tris))
    a, b = region[pairs["tri1"][hard]], region[pairs["tri2"][hard]]
    seam = np.unique(np.minimum(a, b) * np.int64(len(tris)) + np.maximum(a, b), return_inverse=True)[1].reshape(-1)
    length = np.bincount(seam, np.linalg.norm(co[kept[:, 0]] - co[kept[:, 1]], axis=1))
    return kept[np.lexsort((seam, -length[seam], -np.minimum(area[a], area[b])))]


def _reducer(module, co: np.ndarray, tris: np.ndarray, kept: np.ndarray, least: int, locked=None, close: float = 0.0):
    """The native run of these triangles down to `least`: keeping the `kept` edges when the core can, or with gaps up to `close` wide closing."""

    flat_co, flat_tris = np.ascontiguousarray(co.reshape(-1), dtype=np.float64), np.ascontiguousarray(tris.reshape(-1), dtype=np.int64)
    locked = np.zeros(0, bool) if locked is None else np.ascontiguousarray(locked, dtype=bool)
    if len(kept) and hasattr(module, "SeamReducer"):
        return module.SeamReducer(flat_co, flat_tris, locked, np.ascontiguousarray(kept.reshape(-1), dtype=np.int64), int(least))
    return module.Reducer(flat_co, flat_tris, locked, int(least), *((float(close),) if close else ()))


def _pieces(middle: np.ndarray, count: int) -> list[np.ndarray]:
    """Triangle ids in `count` (a power of two) pieces of equal size, cut by place: halved along the longest side each time."""

    pieces = [np.arange(len(middle))]
    while len(pieces) < count:
        halves = []
        for ids in pieces:
            at = middle[ids]
            axis = int(np.argmax(at.max(axis=0) - at.min(axis=0)))
            order = ids[np.argsort(at[:, axis], kind="stable")]
            halves += [order[: len(order) // 2], order[len(order) // 2 :]]
        pieces = halves
    return pieces


def prepass(co: np.ndarray, tris: np.ndarray, kept: np.ndarray, working: int, threads: int, say=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A big mesh at about `working` triangles: (points, triangles, the input triangle each is).

    The mesh is cut in pieces by place and each piece is reduced on its own core. Points that two pieces share are
    held exactly where they are, so the pieces join again on them; the run that follows is free to move them."""

    module = turbo.native()
    nt, nv = len(tris), len(co)
    count = 2
    while count * 2 <= threads and nt // (count * 2) >= PIECE:
        count *= 2
    pieces = _pieces(co[tris].mean(axis=1), count)
    piece_of = np.empty(nt, np.int64)
    for i, ids in enumerate(pieces):
        piece_of[ids] = i
    first, last = np.full(nv, count), np.full(nv, -1)
    np.minimum.at(first, tris.reshape(-1), np.repeat(piece_of, 3))
    np.maximum.at(last, tris.reshape(-1), np.repeat(piece_of, 3))
    shared = first != last
    done = [0]

    def one(ids):
        points, local = np.unique(tris[ids], return_inverse=True)
        local_of = np.full(nv, -1, np.int64)
        local_of[points] = np.arange(len(points))
        mine = local_of[kept] if len(kept) else np.zeros((0, 2), np.int64)
        mine = mine[(mine >= 0).all(axis=1)]
        run = _reducer(module, co[points], local.reshape(-1, 3), mine, 4, shared[points])
        out_co, out_tris, owner = run.level_owned(max(4, int(len(ids) * working / nt)))
        done[0] += 1
        if say:
            say("pieces", f"{done[0]} of {count} pieces reduced")
        return np.asarray(out_co).reshape(-1, 3), np.asarray(out_tris).reshape(-1, 3), ids[np.asarray(owner)]

    with ThreadPoolExecutor(max_workers=max(1, min(threads, count))) as pool:
        parts = list(pool.map(one, pieces))  # in piece order, whichever finishes first: the result never depends on timing
    starts = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    all_co = np.concatenate([p[0] for p in parts])
    all_tris = np.concatenate([p[1] + s for p, s in zip(parts, starts)])
    joined, where = np.unique(all_co, axis=0, return_inverse=True)  # the held points come back to the last digit: join on equal
    return joined, where.reshape(-1)[all_tris], np.concatenate([p[2] for p in parts])


def shape_error(co: np.ndarray, tris: np.ndarray, probes: np.ndarray) -> float:
    """How far the source's `probes` points are from this mesh, on average."""

    tree = turbo.native().FaceLookup(np.ascontiguousarray(co.reshape(-1)), np.arange(0, 3 * len(tris) + 1, 3, dtype=np.int64), np.ascontiguousarray(tris.reshape(-1)))
    return float(np.asarray(tree.nearest(np.ascontiguousarray(probes.reshape(-1)), turbo.native().StopFlag())[2]).mean())


def reduce_levels(co: np.ndarray, tris: np.ndarray, layers: dict, wanted: list, *, material=None, keep_seams: bool = True, keep_sharp: bool = True,
                  seam_cost: float | None = SEAM_COST, close_gaps: float = 0.0, plain: tuple = (), time_budget: float | None = None, progress=None, threads: int | None = None,
                  linear: np.ndarray | None = None, stopped=lambda: False, least: int | None = None, judge=None) -> tuple[list[dict], dict]:  # fmt: skip
    """Welded triangles and their per-corner `layers` ({name: (triangles, 3, D)}) at each size in `wanted` (triangles, or `Within`).

    Returns ([{"co", "tris", "owner", "layers", "kept_edges", "seams", "why", "gaps_at", "gaps_wide", "off", "wrong"} per size], info).
    `plain` lists the sizes (by index) that never keep seams (the far mesh). A size keeps as many seams and hard edges as fit
    in it and cost at most `seam_cost` more shape error than going without (None: as many as fit); "seams" is (kept, all).
    `close_gaps`: the widest gap that may close, in the points' unit (0 none, `math.inf` any where that costs least);
    "gaps_at" and "gaps_wide" are the middle and width of each one closed. "off" is `seen.Judge.errors` and "wrong" the
    share of the surface showing the wrong texture. `linear` (3, 3) turns the points' unit into the one errors are given
    in. `stopped()` True ends it with InterruptedError. `least`: take the run down to this many triangles, below the
    smallest size in `wanted`; `info["more"](size)` then gives any other size from the same run, in a moment. `judge`: a
    `seen.Judge` of the mesh to measure against, when that is not these triangles. Needs the native core."""

    say = progress or (lambda *_: None)
    module = turbo.native()
    if module is None or not hasattr(module, "Reducer"):
        raise RuntimeError(
            "gamelod needs CurioMesh's native core, which this install does not have. Use the GitHub zip for your Blender "
            "version (the Blender-site build is Python only), or call make_lods(..., engine='DECIMATE')."
        )
    took, notes = {}, []
    clock = time.perf_counter()
    nt = len(tris)
    pairs = edge_pairs(tris, len(co))
    groups = _groups(pairs, layers, nt)
    lookups = [Lookup(co, tris, pairs, group["same"], group["rows"], group["uv_at"]) for group in groups]
    kept = _kept_edges(pairs, tris, groups, material, keep_seams, keep_sharp, notes, co)
    if len(kept) and not hasattr(module, "SeamReducer"):
        notes.append("Seams and hard edges not kept: this native core is older than that tool. Install the newest CurioMesh zip.")
        kept = kept[:0]
    if close_gaps and not hasattr(module.Reducer, "level_closed"):
        notes.append("Small gaps not closed: this native core is older than that tool. Install the newest CurioMesh zip.")
        close_gaps = 0.0
    took["seams"] = time.perf_counter() - clock

    def read(level: dict, wrong: bool = False) -> dict:
        out = {}
        for group, lookup in zip(groups, lookups):
            values = lookup.read(level["co"], level["tris"], level["owner"])
            if wrong and lookup.uv_at:
                level["wrong"] = max(level["wrong"], lookup.wrong_share(level, values))
            at = 0
            for name, width in zip(group["names"], group["widths"]):
                out[name] = values[:, :, at : at + width]
                at += width
        return out

    def go_on() -> None:
        if stopped():
            raise InterruptedError("stopped")

    late = threading.Event()

    def too_late() -> None:
        late.set()
        module.stop_running()

    timer = threading.Timer(time_budget, too_late) if time_budget else None
    if timer:
        timer.start()
    try:
        work = {"co": co, "tris": tris, "owner": np.arange(nt), "kept": kept}
        threads = threads or turbo.thread_count()
        sizes = [nt if isinstance(size, Within) else size for size in wanted]  # ponytail: a size found by its error starts from the whole mesh, no pieces; a guess first would save half the wait on a big one
        least = min(4 if isinstance(size, Within) else size for size in wanted) if least is None else least
        working = WORKING * max(sizes)
        if nt >= BIG and nt >= 2 * working and threads >= 2:
            go_on()
            clock = time.perf_counter()
            say("pieces", f"{nt:,} triangles down to about {working:,} in pieces")
            w_co, w_tris, w_owner = prepass(co, tris, kept, working, threads, say)
            work = {"co": w_co, "tris": w_tris, "owner": w_owner, "kept": kept[:0]}
            if len(kept):  # the kept edges of the working mesh: where its own corners still read different values
                w_pairs = edge_pairs(w_tris, len(w_co))
                w_groups = _groups(w_pairs, read(work), len(w_tris))
                work["kept"] = _kept_edges(w_pairs, w_tris, w_groups, None if material is None else material[w_owner], keep_seams, keep_sharp, None, w_co)
            took["pieces"] = time.perf_counter() - clock
        runs: dict[int, object] = {}
        every = len(work["kept"])

        def run(seams: int):
            """The run that keeps the `seams` most important edges."""
            if seams not in runs:
                go_on()
                clock = time.perf_counter()
                say("reduce", f"{len(work['tris']):,} triangles down to {least:,}" + (f", keeping {seams:,} seam and hard edges" if seams else ""))
                runs[seams] = _reducer(module, work["co"], work["tris"], work["kept"][:seams], least, close=0.0 if seams else close_gaps)
                part = "reduce" if seams else "reduce_plain"
                took[part] = took.get(part, 0.0) + time.perf_counter() - clock
                go_on()
            return runs[seams]

        def at(seams: int, size: int) -> dict:
            closing = bool(close_gaps) and not seams
            points, flat, owner, *gaps = run(seams).level_closed(int(size)) if closing else run(seams).level_owned(int(size))
            gaps_at, gaps_wide = gaps or (np.zeros(0), np.zeros(0))
            return {"co": np.asarray(points).reshape(-1, 3), "tris": np.asarray(flat).reshape(-1, 3), "owner": work["owner"][np.asarray(owner)], "kept_edges": seams > 0, "seams": (seams, every),
                    "gaps_at": np.asarray(gaps_at).reshape(-1, 3), "gaps_wide": np.asarray(gaps_wide), "why": "", "wrong": 0.0}  # fmt: skip

        def fewer(seams: int, times: int) -> int:
            return seams // times if seams // times * FEWEST >= every else 0

        def make(size: int, bare: bool) -> dict:
            """This size with the most seams it can hold at a fair price."""
            seams, why, without = 0 if bare else every, "", None
            while seams:
                floor = run(seams).smallest()
                if late.is_set() and not reaches(floor, size):  # no time for another run: what this one got to
                    level = at(seams, size)
                    break
                if not reaches(floor, size):
                    why = "the seams and hard edges alone need more triangles than this size has"
                    seams = fewer(seams, FEWER ** max(1, int(math.log(floor / size, FEWER))))
                    continue
                level = at(seams, size)
                if seam_cost is not None and size < nt:
                    if without is None:
                        without = at(0, size)
                        fair = max(shape_error(without["co"], without["tris"], probes), 1e-300)
                    cost = shape_error(level["co"], level["tris"], probes) / fair - 1.0
                    if cost > seam_cost:
                        why = f"keeping the seams and hard edges cost {cost:.0%} more shape error; Hold Texture allows {seam_cost:.0%}"
                        seams = fewer(seams, FEWER)
                        continue
                break
            else:
                level = without or at(0, size)
            level["why"] = why
            return level

        def find(error: float, bare: bool) -> dict:
            """The smallest size whose worst 1 % is at most `error` off, by halving the range (in ratio)."""
            low, high, best = run(0).smallest(), nt, None
            level = make(low, bare)
            if judge.errors(level["co"] @ linear.T, level["tris"])["worst"] <= error:
                return level
            while high > low * FINE and low + 1 < high and not late.is_set():
                size = min(max(int(math.sqrt(low * high)), low + 1), high - 1)
                go_on()
                level = make(size, bare)
                if judge.errors(level["co"] @ linear.T, level["tris"])["worst"] <= error:
                    high, best = size, level
                else:
                    low = size
                say("level", f"looking for the size: {low:,} to {high:,} triangles")
            return best or make(nt, bare)

        out = []
        probes = co[:: max(1, len(co) // PROBES)]
        linear = np.eye(3) if linear is None else np.asarray(linear, dtype=np.float64)
        clock = time.perf_counter()
        judge = judge or seen.Judge(co @ linear.T, tris)
        took["judge"] = time.perf_counter() - clock

        def more(size, bare: bool = False) -> dict:
            go_on()
            level = find(size.error, bare) if isinstance(size, Within) else make(size, bare)
            level["layers"] = read(level, wrong=True)
            level["off"] = judge.errors(level["co"] @ linear.T, level["tris"])
            return level

        for index, size in enumerate(wanted):
            clock = time.perf_counter()
            level = more(size, index in plain)
            took[f"level_{index}"] = time.perf_counter() - clock
            out.append(level)
            say("level", f"{len(level['tris']):,} triangles")
    finally:
        if timer:
            timer.cancel()
    info = {"seconds": took, "notes": notes, "kept_edges": int(len(kept)), "open_edges": pairs["open"], "edges": pairs["edges"], "late": late.is_set(), "more": more, "working_triangles": len(work["tris"]),
            "uv_seams": max((int((~group["same"]).sum()) for group in groups if group["uv_at"]), default=0),
            "islands": {",".join(group["names"]): lookup.islands for group, lookup in zip(groups, lookups)}}  # fmt: skip
    return out, info


def look(source: dict, meshes: list[dict], linear: np.ndarray) -> list[dict]:
    """"off" and "wrong" (see `reduce_levels`) of meshes made another way. All are as `_read` gives them; "wrong" is 0
    where a mesh lacks the source's UV layers."""

    judge = seen.Judge(source["co"] @ linear.T, source["tris"])
    uvs = {name: rows for name, rows in source["layers"].items() if name.startswith("uv:")}
    pairs = edge_pairs(source["tris"], len(source["co"]))
    groups = [(g["names"], Lookup(source["co"], source["tris"], pairs, g["same"], g["rows"], g["uv_at"])) for g in _groups(pairs, uvs, len(source["tris"]))]
    out = []
    for mesh in meshes:
        placed = mesh["co"] @ linear.T
        level = {**mesh, "owner": judge.nearest(placed[mesh["tris"]].mean(axis=1))}
        wrong = [lookup.wrong_share(level, np.concatenate([mesh["layers"][n] for n in names], axis=2)) for names, lookup in groups if all(n in mesh["layers"] for n in names)]
        out.append({"off": judge.errors(placed, mesh["tris"]), "wrong": max(wrong, default=0.0)})
    return out


def maps_for(triangles: int, wrong: float, uv_seams: int, textured: bool) -> dict:
    """Can this size read the source's textures, or does it need a new map? {"choice": KEEP, NEW or NONE, "why", "wrong_share"}."""

    if not textured:
        choice, why = "NONE", "Your mesh has no textures on a UV map, so there is nothing to keep."
    elif wrong <= WRONG_SHARE:
        choice, why = "KEEP", "Your own textures still fit."
    elif uv_seams > triangles:
        choice, why = "NEW", f"Your texture has {uv_seams:,} seam edges, more than {triangles:,} triangles can hold, so it needs a new map."
    else:
        choice, why = "NEW", f"Your texture would sit wrong on {wrong:.0%} of the surface at this size, so it needs a new map."
    return {"choice": choice, "why": why, "wrong_share": wrong}


def welded(co: np.ndarray, corners: np.ndarray, layers: dict, material: np.ndarray) -> dict:
    """The mesh without what no tool can use: points in the same place joined, triangles with no area or with a point that
    is not at a real position left out ("lost" counts those). `corners` (N, 3) are point ids."""

    real = np.isfinite(co).all(axis=1)
    good = real[corners].all(axis=1)
    if not good.any():
        raise ValueError("gamelod: the mesh has no faces with points at real positions.")
    joined_co, where = weld(np.where(real[:, None], co, co[corners[good][0, 0]]))
    tris = where[corners]
    whole = good & (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    if not whole.any():
        raise ValueError("gamelod: every face of the mesh is flat to a line or a point.")
    return {"co": joined_co, "tris": np.ascontiguousarray(tris[whole]), "layers": {k: v[whole] for k, v in layers.items()}, "material": material[whole], "lost": int((~good).sum())}


# --------------------------------------------------------------------------- Blender


def _read(obj) -> dict:
    """The object's triangles as arrays: welded points, corner layers, per-triangle material."""
    arrays, meta = _raw(obj)
    return {**welded(*arrays), "meta": meta}


def _raw(obj) -> tuple[tuple, dict]:
    """(what `welded` takes, the names and kinds of the layers): the part of `_read` that needs Blender's own thread."""

    import bpy

    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh() if obj.modifiers else obj.data
    mesh.calc_loop_triangles()
    nt, nl, nv = len(mesh.loop_triangles), len(mesh.loops), len(mesh.vertices)
    if not nt:
        raise ValueError(f"gamelod: '{obj.name}' has no faces. Give it a mesh object with faces.")

    def get(items, prop, n, kind=np.float32):
        buffer = np.empty(n, kind)
        items.foreach_get(prop, buffer)
        return buffer

    co = get(mesh.vertices, "co", nv * 3).reshape(-1, 3).astype(np.float64)
    tri_vertex = get(mesh.loop_triangles, "vertices", nt * 3, np.int32).reshape(-1, 3)
    tri_loop = get(mesh.loop_triangles, "loops", nt * 3, np.int32).reshape(-1, 3)
    tri_poly = get(mesh.loop_triangles, "polygon_index", nt, np.int32)
    layers, meta = {}, {"uv": [], "col": [], "groups": [g.name for g in obj.vertex_groups]}
    for uv in mesh.uv_layers:
        layers[f"uv:{uv.name}"] = get(uv.data, "uv", nl * 2).reshape(-1, 2)[tri_loop].astype(np.float64)
        meta["uv"].append((uv.name, uv.active_render))
    for col in getattr(mesh, "color_attributes", ()):
        values = get(col.data, "color", len(col.data) * 4).reshape(-1, 4)
        layers[f"col:{col.name}"] = values[tri_vertex if col.domain == "POINT" else tri_loop].astype(np.float64)
        meta["col"].append((col.name, col.data_type, col.domain))
    if hasattr(mesh, "calc_normals_split"):  # before Blender 4.1, where corner_normals can be there but empty
        mesh.calc_normals_split()
        normals = get(mesh.loops, "normal", nl * 3)
    else:
        normals = get(mesh.corner_normals, "vector", nl * 3)
    layers["normal"] = normals.reshape(-1, 3)[tri_loop].astype(np.float64)
    if meta["groups"]:
        weights = np.zeros((nv, len(meta["groups"])), np.float32)
        for v in mesh.vertices:  # ponytail: Blender has no bulk read of vertex groups; a rigged character is small
            for g in v.groups:
                weights[v.index, g.group] = g.weight
        layers["weights"] = weights[tri_vertex].astype(np.float64)
    material = get(mesh.polygons, "material_index", len(mesh.polygons), np.int32)[tri_poly]
    meta["custom_normals"] = bool(mesh.has_custom_normals)
    if mesh is not obj.data:
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    return (co, tri_vertex, layers, material), meta


def beside(name: str, source, mesh):
    """A new object holding `mesh`, where `source` is: its collections, parent and place."""

    import bpy

    obj = bpy.data.objects.new(name, mesh)
    for collection in [c for c in source.users_collection if c.library is None] or [bpy.context.scene.collection]:  # nothing can be added to a linked file's collection
        collection.objects.link(obj)
    for slot, copy in zip(source.material_slots, obj.material_slots):
        if slot.link == "OBJECT":  # a material kept on the object, not in the mesh
            copy.link, copy.material = "OBJECT", slot.material
    obj.parent, obj.matrix_parent_inverse, obj.matrix_basis = source.parent, source.matrix_parent_inverse, source.matrix_basis  # not matrix_world: it can be a frame behind
    return obj


def _write(name: str, source, level: dict, meta: dict, material: np.ndarray, normals: str, have: int, groups: bool = True):
    """A new object beside `source` holding one level, with the source's layers, materials and (`groups`) vertex groups."""

    import bpy

    tris, layers = level["tris"], level["layers"]
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(level["co"]))
    mesh.vertices.foreach_set("co", level["co"].astype(np.float32).ravel())
    mesh.loops.add(tris.size)
    mesh.loops.foreach_set("vertex_index", tris.astype(np.int32).ravel())
    mesh.polygons.add(len(tris))
    mesh.polygons.foreach_set("loop_start", np.arange(0, tris.size, 3, dtype=np.int32))
    try:
        mesh.polygons.foreach_set("loop_total", np.full(len(tris), 3, np.int32))  # read-only from Blender 4.0, where the starts are enough
    except Exception:
        pass
    for slot in source.data.materials:
        mesh.materials.append(slot)
    mesh.polygons.foreach_set("material_index", material[level["owner"]].astype(np.int32))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
    mesh.update(calc_edges=True)
    for uv_name, active in meta["uv"]:
        uv = mesh.uv_layers.new(name=uv_name)
        uv.data.foreach_set("uv", layers[f"uv:{uv_name}"].astype(np.float32).ravel())
        uv.active_render = active
    for col_name, data_type, domain in meta["col"]:
        col = mesh.color_attributes.new(col_name, data_type, domain)
        rows = layers[f"col:{col_name}"].reshape(-1, 4)
        if domain == "POINT":
            on_points = np.zeros((len(level["co"]), 4), np.float32)
            on_points[tris.ravel()] = rows
            rows = on_points
        col.data.foreach_set("color", rows.astype(np.float32).ravel())
    obj = beside(name, source, mesh)
    if groups and meta["groups"]:
        weights = np.zeros((len(level["co"]), len(meta["groups"])), np.float32)
        weights[tris.ravel()] = layers["weights"].reshape(-1, len(meta["groups"]))
        for g, group_name in enumerate(meta["groups"]):
            group = obj.vertex_groups.new(name=group_name)
            for v in np.flatnonzero(weights[:, g] > 1e-4).tolist():
                group.add([v], float(weights[v, g]), "REPLACE")
        for mod in source.modifiers:
            if mod.type == "ARMATURE":
                obj.modifiers.new(mod.name, "ARMATURE").object = mod.object
    if normals == "SOURCE" or (normals == "AUTO" and meta["custom_normals"] and len(tris) >= OWN_NORMALS * have):
        n = layers["normal"].reshape(-1, 3)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.where(length > 1e-9, n / np.maximum(length, 1e-9), 0.0)
        if hasattr(mesh, "use_auto_smooth"):
            mesh.use_auto_smooth = True  # before Blender 4.1
        mesh.normals_split_custom_set(n.astype(np.float32).tolist())
    elif hasattr(mesh, "set_sharp_from_angle"):
        mesh.set_sharp_from_angle(angle=np.radians(40.0))  # Blender 4.1 and later; older ones shade it all smooth
    return obj


def _textured(source) -> bool:
    """Does a material of `source` show an image through a UV map? A node group counts as one: what is in it is not looked at."""
    materials = [slot.material for slot in source.material_slots if slot.material is not None and slot.material.node_tree is not None]
    nodes = [node for material in materials for node in material.node_tree.nodes]
    return bool(source.data.uv_layers) and any(node.type == "GROUP" or (node.type == "TEX_IMAGE" and node.image is not None) for node in nodes)


def remove(objects) -> None:
    import bpy

    for obj in objects:
        bpy.data.meshes.remove(obj.data)  # and the object with it


def _decimate(source, names: list[str], sizes: list[int], say, out: list):
    """Blender's own Decimate: each size from the welded source (closest to it), or from the size before on a big mesh
    (a run costs about a minute per million triangles). ponytail: seams and hard edges are not kept and custom normals
    are lost; it is here for meshes on cards and for installs without the native core. A generator that yields between
    sizes; the objects go in `out`, in the order asked."""

    import bmesh
    import bpy

    def copy_of(obj, name):
        new = obj.copy()
        new.data = obj.data.copy()
        new.name = new.data.name = name
        for collection in [c for c in source.users_collection if c.library is None] or [bpy.context.scene.collection]:
            collection.objects.link(new)
        return new

    whole = copy_of(source, "CurioMeshLOD_welded")
    try:
        bm = bmesh.new()
        bm.from_mesh(whole.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=WELD * max(whole.dimensions[:] + (1e-9,)))
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.to_mesh(whole.data)
        bm.free()
        chain = len(whole.data.polygons) >= BIG
        for name, size in zip(names, sizes):
            obj = copy_of(out[-1] if chain and out else whole, name)
            out.append(obj)
            have = len(obj.data.polygons)
            if size < have:
                mod = obj.modifiers.new("CurioMeshLOD", "DECIMATE")
                mod.ratio = size / have
                mod.use_collapse_triangulate = True
                with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
            say("level", f"{name}: {len(obj.data.polygons):,} triangles (Decimate)")
            yield
    finally:
        remove([whole])


def size_words(size: dict, metres: float = 1.0, pixels_per_degree: float = seen.PIXELS_PER_DEGREE) -> str:
    """One line for a size of the report. `metres`: how long a scene unit is; `pixels_per_degree`: the headset's. Two spaces
    between its parts: each is translated by itself."""

    words = f"{size['name']}: {size['triangles']:,} triangles{size.get('baked', '')}"
    if not size["reached"] and size["asked"]:
        words += f"  Asked for {size['asked']:,}"
    off = size["error"]["worst"] * metres
    near = seen.seen_from(off, pixels_per_degree)
    words += "  Same shape as your mesh" if near < CLOSEST else f"  Off by {seen.length_words(off)}. You can see it closer than {seen.length_words(near)}"
    if size["gaps"]["closed"]:
        words += f"  At least {size['gaps']['closed']:,} small gaps closed, the widest {seen.length_words(size['gaps']['widest'] * metres)}"
    return words


def pick_engine(pairs: dict, searching: bool, engine: str = "AUTO") -> tuple[str, str]:
    """(NATIVE or DECIMATE, a sentence saying why when that is not the usual one)."""

    native = turbo.native() is not None and hasattr(turbo.native(), "Reducer")
    if engine != "AUTO":
        return engine, ""
    if not native:
        return "DECIMATE", "Native core missing: Blender's Decimate made these, so seams and hard edges were not kept. The GitHub zip for your Blender version has the core."
    if pairs["open"] > CARDS_SHARE * max(pairs["edges"], 1) and not searching:
        return "DECIMATE", "Over a tenth of the edges are open (leaves or fronds on cards): Blender's Decimate made these.  engine='NATIVE' forces the reducer."
    return "NATIVE", ""


def describe(name: str, size, level: dict, have: int, unit: float, close_gaps, uv_seams: int, textured: bool, late: bool = False) -> dict:
    """One size of `make_lods`' report, without its "object". `size`: what was asked for; `have`: the source's triangles."""

    got, by_error = len(level["tris"]), isinstance(size, Within)
    kept, every = level["seams"]
    reasons = []
    if by_error:
        reached = level["off"]["worst"] <= size.error
        if not reached:
            reasons.append("Even your whole mesh, with its triangles as they are, measures further off than that.")
    else:
        reached = abs(got - size) <= max(size * (NEAR_ENOUGH - 1.0), 2)
        if size > have:
            reasons.append(f"Asked for {size:,} triangles but your mesh has {have:,}, so it is your mesh as it is.")
        elif not reached and late:
            reasons.append(f"Stopped at {got:,} triangles, not {size:,}: the time ran out. Give it more time to go on.")
        elif not reached:
            reasons.append(f"Stopped at {got:,} triangles, not {size:,}: the surface can't go lower without folding or tearing." + ("" if close_gaps else " Close Small Gaps may take it lower."))
    if level["why"]:
        reasons.append((f"Kept the {kept:,} most important of {every:,} seam and hard edges: " if kept else "Seams and hard edges were not kept: ") + level["why"] + ".")
    maps = maps_for(got, level["wrong"], uv_seams, textured)
    if maps["choice"] == "NEW":
        reasons.append(maps["why"])
    return {
        "name": name, "triangles": got, "asked": None if by_error else size, "within": size.error if by_error else None, "reached": reached,
        "error": level["off"], "seen_from": seen.seen_from(level["off"]["worst"]), "maps": maps, "seams": level["seams"], "kept_edges": level["kept_edges"],
        "gaps": {"closed": len(level["gaps_wide"]), "widest": float(level["gaps_wide"].max(initial=0.0)) * unit, "at": level["gaps_at"]}, "reasons": reasons}  # fmt: skip


def from_decimate(mesh: dict, looks: dict) -> dict:
    """A mesh Decimate made (as `_read` gives it) with its `look`, as a level of `reduce_levels`."""
    return {**mesh, **looks, "owner": np.arange(len(mesh["tris"])), "kept_edges": False, "seams": (0, 0), "why": "", "gaps_at": np.zeros((0, 3)), "gaps_wide": np.zeros(0)}


def leave_out(data: dict, linear: np.ndarray, across: float) -> tuple[dict, np.ndarray]:
    """`data` without its loose pieces smaller than `across` (corner to corner, in the unit `linear` turns points into),
    and the middle of each piece left out, in the points' own space. The largest piece always stays."""

    co, tris = data["co"], data["tris"]
    label = joined(len(co), tris[:, [0, 1]].reshape(-1), tris[:, [1, 2]].reshape(-1))
    piece = np.unique(label[tris[:, 0]], return_inverse=True)[1].reshape(-1)
    placed, count = co @ linear.T, int(piece.max()) + 1
    low, high = np.full((count, 3), np.inf), np.full((count, 3), -np.inf)
    for k in range(3):
        np.minimum.at(low, piece, placed[tris[:, k]])
        np.maximum.at(high, piece, placed[tris[:, k]])
    size = np.linalg.norm(high - low, axis=1)
    gone = size < min(across, size.max())
    stay = ~gone[piece]
    middle = np.stack([np.bincount(piece, co[tris].mean(axis=1)[:, k], count) for k in range(3)], axis=1) / np.bincount(piece, minlength=count)[:, None]
    return {**data, "tris": np.ascontiguousarray(tris[stay]), "layers": {name: rows[stay] for name, rows in data["layers"].items()}, "material": data["material"][stay]}, middle[gone]


def make_lods(source, targets, *, quest=None, far=None, names=None, engine: str = "AUTO", keep_seams: bool = True, keep_sharp: bool = True,
              seam_cost: float | None = SEAM_COST, close_gaps: float | str = 0.0, normals: str = "AUTO", time_budget: float | None = None, progress=None) -> dict:  # fmt: skip
    """New objects `<name>_LOD0`, `_LOD1`, ... (and `_Quest`, `_Far`) beside `source`, each with the source's UV layers,
    vertex colours, materials, vertex groups and (for scans with their own normals) normals. `source` is not changed.

    targets: triangle counts, shares of the source's triangles (0.25), or `Within(error)`: the smallest size that stays that
        close to the source. For "can't be seen from 3 m away" that is `Within(seen.allowed(3.0))`. quest / far: one more size each, named
        `_Quest` and `_Far`; the far mesh never keeps seams (at that size the outline matters more).
    names: your own names instead, one per size (targets, then quest, then far).
    engine: AUTO (native reducer; Blender's Decimate for meshes on cards or without the native core), NATIVE, DECIMATE.
    keep_seams / keep_sharp: UV seams / hard edges stay edges, so the UVs and normals on them are exactly the source's.
    seam_cost: a size is made without them when they do not fit in it, or when keeping them costs more than this much
        extra shape error (0.25 = a quarter more); the notes say which. None keeps them whenever they fit.
    close_gaps: 0 leaves every gap and tunnel open. "AUTO" lets them close where that costs the least shape, so a model
        full of them can go lower without folding up. A number is the widest one that may close, in scene units.
    normals: AUTO (the source's own normals on a LOD of at least half its triangles when it has custom ones; smaller
        LODs are too coarse for them and are shaded smooth with edges over 40 degrees sharp), SOURCE, SMOOTH.
    time_budget: seconds for the reduction; when it runs out the sizes not reached stop where it got to, and say so.
    progress: called as progress(stage, words).
    Returns {"levels": [one dict per size], "seconds": {...}, "notes": [...], ...}. Each size: "name", "object", "triangles",
    "asked" (None for a `Within`), "within" (its error, else None), "reached" (is it the size asked for?), "error" ({"mean",
    "worst" (all but 1 % of the surface is nearer), "max"}: how far it is from the source, in scene units), "seen_from" (the
    distance where the worst error fills one pixel of a Quest 3; `seen.seen_from` and `seen.pixels` work it out for others;
    `seen.LEAVES_OUT` says what it does not count), "maps" ({"choice": KEEP, NEW or NONE, "why", "wrong_share"}), "seams"
    ((kept, all) edges), "kept_edges", "gaps" ({"closed": how many (at least: in a dense grille some go uncounted), "widest": in
    scene units, "at": (N, 3) in the source object's own space}) and "reasons" (sentences: what did not go as asked).
    The same input and settings always give the same output."""

    return sliced.finish(lod_steps(source, targets, quest=quest, far=far, names=names, engine=engine, keep_seams=keep_seams, keep_sharp=keep_sharp, seam_cost=seam_cost,
                                   close_gaps=close_gaps, normals=normals, time_budget=time_budget, progress=progress))  # fmt: skip


def lod_steps(source, targets, *, quest=None, far=None, names=None, engine: str = "AUTO", keep_seams: bool = True, keep_sharp: bool = True,
              seam_cost: float | None = SEAM_COST, close_gaps: float | str = 0.0, normals: str = "AUTO", time_budget: float | None = None, progress=None,
              also: tuple = (), stopped=lambda: False):  # fmt: skip
    """`make_lods` as timer steps (`sliced`): the slow part runs in the background, so Blender stays usable. Returns its
    report, or None once `stopped()`; then, and when the steps are closed or fail, no object is left behind. `also`: objects
    made from `source` before, to measure the same way: their "error" and "seen_from" come back as report["also"]."""

    import bpy

    say = progress or (lambda *_: None)
    if isinstance(source, str):
        found = bpy.data.objects.get(source)
        if found is None:
            raise ValueError(f"gamelod: no object named '{source}' in this file. For a model file, import it first.")
        source = found
    if getattr(source, "type", None) != "MESH":
        raise ValueError(f"gamelod: '{getattr(source, 'name', source)}' is not a mesh object. Convert it to a mesh first (Object > Convert > Mesh).")
    if engine not in ("AUTO", "NATIVE", "DECIMATE") or normals not in ("AUTO", "SOURCE", "SMOOTH"):
        raise ValueError("gamelod: engine is AUTO, NATIVE or DECIMATE; normals is AUTO, SOURCE or SMOOTH.")
    if close_gaps != "AUTO" and not (isinstance(close_gaps, (int, float)) and close_gaps >= 0):
        raise ValueError("gamelod: close_gaps is 0 (off), 'AUTO', or the widest gap to close in scene units.")
    linear = np.array(source.matrix_world.to_3x3(), dtype=np.float64)
    unit = max(map(abs, source.matrix_world.to_scale())) or 1.0  # the longest axis, so no gap wider than asked closes
    asked = list(targets) + [s for s in (quest, far) if s is not None]
    if not asked or not all((t.error if isinstance(t, Within) else t) > 0 for t in asked):
        raise ValueError("gamelod: give at least one size above 0, as triangle counts ([20000, 8000]) or shares of the source ([0.5, 0.25]).")
    started = clock = time.perf_counter()
    data = _read(source)
    took = {"read": time.perf_counter() - clock}
    have = len(data["tris"])
    sizes = [t if isinstance(t, Within) else max(4, int(round(t * have)) if t <= 1.0 else int(t)) for t in asked]
    searching = any(isinstance(size, Within) for size in sizes)
    labels = [f"{source.name}_LOD{i}" for i in range(len(targets))] + ([f"{source.name}_Quest"] if quest is not None else []) + ([f"{source.name}_Far"] if far is not None else [])
    if names is not None:
        if len(names) != len(sizes):
            raise ValueError(f"gamelod: {len(names)} names for {len(sizes)} sizes. Give one name per size (targets, then quest, then far).")
        labels = list(names)
    notes = []
    if data["lost"]:
        notes.append(f"{data['lost']:,} triangles left out: they have a point that is not at a real position.")
    use, why = pick_engine(edge_pairs(data["tris"], len(data["co"])), searching, engine)
    if why:
        notes.append(why)
    if searching and use == "DECIMATE":
        raise ValueError("gamelod: finding a size by its distance needs the native core. Give triangle counts instead, or use the GitHub zip for your Blender version.")
    if close_gaps and use == "DECIMATE":
        notes.append("Small gaps not closed: Blender's Decimate made these, and it can't.")
    textured, uv_seams = _textured(source), 0
    report = {"source": source.name, "source_triangles": have, "engine": use, "levels": []}
    also_data = [_read(obj) for obj in also]
    made: list = []
    words: list = []

    def tick() -> None:  # the worker's words, passed on from Blender's own thread
        while words:
            say(*words.pop(0))

    def background(work):
        """Steps: `work()` off the main thread. None once stopped; closed or stopped, the native calls end too."""
        done = None
        try:
            done = yield from tasks.run(work, stopped=stopped, tick=tick)
            tick()
        finally:
            if done is None:
                over.set()
                turbo.stop_native()
        return done

    over = threading.Event()
    try:
        late = False
        if use == "DECIMATE":
            clock = time.perf_counter()
            order = sorted(range(len(sizes)), key=lambda i: -sizes[i])  # each from the next bigger one
            for _ in _decimate(source, [labels[i] for i in order], [sizes[i] for i in order], say, made):
                yield
                if stopped():
                    remove(made)
                    return None
            made = [made[order.index(i)] for i in range(len(sizes))]
            took["decimate"] = time.perf_counter() - clock
            clock = time.perf_counter()
            read_back = [_read(obj) for obj in made]
            looks = yield from background(lambda: look(data, read_back + also_data, linear))
            if looks is None:
                remove(made)
                return None
            took["measure"] = time.perf_counter() - clock
            looks, also_looks = looks[: len(made)], looks[len(made) :]
            levels = [from_decimate(mesh, seen_so) for mesh, seen_so in zip(read_back, looks)]
        else:
            plain = (len(sizes) - 1,) if far is not None else ()
            wanted = [size if isinstance(size, Within) else min(size, have) for size in sizes]
            done = yield from background(lambda: reduce_levels(
                data["co"], data["tris"], data["layers"], wanted, material=data["material"], keep_seams=keep_seams, keep_sharp=keep_sharp, seam_cost=seam_cost,
                close_gaps=math.inf if close_gaps == "AUTO" else close_gaps / unit, plain=plain, time_budget=time_budget, progress=lambda *w: words.append(w), linear=linear, stopped=over.is_set))  # fmt: skip
            if done is None:
                return None
            levels, info = done
            also_looks = []
            if also_data:
                also_looks = yield from background(lambda: look(data, also_data, linear))
                if also_looks is None:
                    return None
            took.update(info["seconds"])
            notes += info["notes"]
            uv_seams, late = info["uv_seams"], info["late"]
            report.update(kept_edges=info["kept_edges"], islands=info["islands"], working_triangles=info["working_triangles"])
            clock = time.perf_counter()
            for label, level in zip(labels, levels):
                made.append(_write(label, source, level, data["meta"], data["material"], normals, have))
                yield
            took["write"] = time.perf_counter() - clock
        for obj, size, level in zip(made, sizes, levels):
            told = describe(obj.name, size, level, have, unit, close_gaps, uv_seams, textured, late)
            notes += [f"{obj.name}: {reason}" for reason in told["reasons"]]
            report["levels"].append({**told, "object": obj})
        report["also"] = [{"name": obj.name, "error": so["off"], "seen_from": seen.seen_from(so["off"]["worst"])} for obj, so in zip(also, also_looks)]
    except BaseException:  # closed halfway, or failed: no half set
        remove(made)
        raise
    took["total"] = time.perf_counter() - started
    report.update(seconds={k: round(v, 3) for k, v in took.items()}, notes=notes)
    return report
