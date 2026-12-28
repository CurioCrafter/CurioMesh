# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Surface segments: split a connected mesh into parts a person would name, and join remade parts back on their seams.

Part boundaries run along concave creases (Hoffman and Singh's minima rule; Shamir's 2008 survey) and between thick and
thin parts (Shapira's shape diameter). Plain watershed over-segments (Mangan and Whitaker), so this keeps a merge tree:
small patches of faces, at a scale well above the noise, are merged cheapest first, and Segment Detail only picks how far
down the tree to cut. A marker watershed on the real faces then settles each boundary on the crease nearby.

Plain NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import heapq

import numpy as np

from .engine import RemeshOptions, remesh_mesh
from .flatquad import pair_and_close
from .patch import (
    _arc_parameters,
    _half_edges,
    _labels,
    _Locator,
    _triangulate_component,
    _unique_edges,
    boundary_loops,
    circle_boundary,
    coons_grid,
    fill_loop,
    fit_to_surface,
    mask_components,
    prepare_regions,
    quad_quality,
    remesh_region,
    tutte_embedding,
)
from .topology import _turbo, parity_path_quad_closure
from .types import Cancelled, MeshData, real_points

try:  # the scorer and the grids are features of their own
    from . import patterns
except ImportError:
    patterns = None
try:
    from . import smoothgrid
except ImportError:
    smoothgrid = None
try:
    from . import fieldmesh
except ImportError:
    fieldmesh = None

CELLS = 44  # patches across a loose piece's longest side: coarse enough to see the shape and not the scan noise
MIN_FACES = 200  # a loose piece with fewer faces stays one segment
CONVEX = 0.3  # a convex ridge counts this much against a concave crease of the same angle
BASE = 0.12  # what any border costs, so a smooth surface can still split at necks when asked for much detail
USUAL = 0.8  # share of the bending around a border that it takes for granted
CURVE_STEP = 0.8  # weight of flat meeting curved
NECK = 3.5  # border length over the root of the smaller side's area, where a border stops counting as a neck
THICK_STEP = 0.5  # weight of thick meeting thin, on log thickness
LEAST_CUT = 0.02  # the merge cost Segment Detail reaches at 1
MOST_CUT = 0.3  # and at 0
SMALLEST = 0.004  # of a loose piece's area: a segment smaller than this is noise, at any detail
SNAP_LEVELS = 16
EVEN_ROUNDS = 6  # rounds of rounding off a border where no crease holds it
SEAM_ROUNDS = 4  # passes straightening the result's seams
SEAM_CREASE = 0.6  # radians between the faces either side: a seam this sharp is on a crease and stays
CREASE_DEG, CREASE_LENGTH = 20.0, 0.1  # sharper than this and at least this share of the part's size: a crease worth keeping
CREASE_REACH = 0.6  # edges within which a sheet vertex moves onto a crease
FIELD_TURN = 1.0  # radians across a cell above which rows on a part get finer: eyes and lips hold their shape, for a few more row ends
CAMERA_WEIGHT = 3.0  # how much more of an Animation sheet goes where the camera saw it go wrong
SHEET_RATIO = 1.6  # how fast a row of an Animation sheet may gain or lose vertices
RING_SAMPLES = 128
RING_LEVELS = 96
RING_CHANGE = 0.18  # a row stays the same length until the surface wants this much more or less
RING_GRID = 12  # vertices round the last row at which a grid can finish a disk
SHEET_DETAIL = 0.5  # how much more of the sheet's rows a bumpy area gets, on a smooth one's 1
SHEET_EVEN_ROUNDS = 10  # rounds of evening out its flat map
SHEET_RELAX = 6  # passes settling a sheet on the surface
RING_ROWS = 2  # rows each side of a drawn loop, laid with it
RING_LEAST = 8  # a loop has at least this many vertices
RING_EVEN = 3  # rounds evening out a dragged loop
RING_CLEAR = 0.5  # of a cell: what's this close to the line is neither side yet
RING_LEAST_ROOM = 2.5  # cells across the smaller side for each cell on the line
RING_SPLIT = 0.4  # of a cell: longest edge of the surface these loops are laid on
RING_GAP = 0.3  # of a cell: left free between the last row and what the rows beside it are made from
SHEET_GOOD = 70.0  # a sheet with this topology score needs no flow fill to compare it with


def face_links(faces):
    """Edge-adjacent face pairs with the edge's two vertices: (fa, fb, u, v)."""

    face_of, a, b = _half_edges(faces)
    if not len(a):
        empty = np.zeros(0, np.int64)
        return empty, empty, empty, empty
    span = int(max(a.max(), b.max())) + 1
    low, high = np.minimum(a, b), np.maximum(a, b)
    key = low * span + high
    order = np.argsort(key, kind="stable")
    key, face_of, low, high = key[order], face_of[order], low[order], high[order]
    first = np.concatenate(([True], key[1:] != key[:-1]))
    head = np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
    linked = ~first & (face_of != face_of[head])
    return face_of[head][linked], face_of[linked], low[linked], high[linked]


def face_frames(co, faces):
    """(unit normals, areas, centroids) of polygons of any size."""

    co = np.asarray(co, dtype=np.float64)
    face_of, a, b = _half_edges(faces)
    count = len(faces)
    cross = np.cross(co[a], co[b])
    vector = np.stack([np.bincount(face_of, cross[:, k], count) for k in range(3)], axis=1) * 0.5
    area = np.linalg.norm(vector, axis=1)
    size = np.maximum(np.bincount(face_of, minlength=count), 1)
    centroid = np.stack([np.bincount(face_of, co[a, k], count) for k in range(3)], axis=1) / size[:, None]
    return vector / np.maximum(area, 1e-30)[:, None], area, centroid


@dataclass(slots=True)
class Tree:
    """What cutting at any detail needs."""

    leaf: np.ndarray  # per face: its patch
    shell: np.ndarray  # per face: its loose piece
    merges: np.ndarray  # (kept patch, absorbed patch) in the order they merged
    costs: np.ndarray  # never falling, one per merge
    leaf_area: np.ndarray
    links: tuple  # face_links
    normals: np.ndarray
    centroids: np.ndarray
    areas: np.ndarray
    inputs: dict | None = None  # what the merges were priced from, kept so Crease Strength can merge again without the rest
    creases: float = 1.0  # how much more a crease costs to merge across than at the start
    order: tuple | None = None  # tree_order, made once


def _smooth_normals(normals, areas, fa, fb, rounds: int):
    out = normals * areas[:, None]
    for _ in range(rounds):
        total = out.copy()
        for k in range(3):
            total[:, k] += np.bincount(fa, out[fb, k], len(out)) + np.bincount(fb, out[fa, k], len(out))
        out = total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None] * areas[:, None]
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-30)[:, None]


def _patches(links, normals, centroids, shell, cells: int) -> np.ndarray:
    """Patches: connected faces sharing a cell of a grid and a rough facing direction. One sweep, even on millions of faces."""

    fa, fb = links[0], links[1]
    count = len(normals)
    low = np.full((shell.max() + 1, 3), np.inf)
    high = np.full((shell.max() + 1, 3), -np.inf)
    np.minimum.at(low, shell, centroids)
    np.maximum.at(high, shell, centroids)
    size = np.maximum((high - low).max(axis=1), 1e-30) / cells
    cell = np.floor((centroids - low[shell]) / size[shell][:, None]).astype(np.int64)
    axis = np.argmax(np.abs(normals), axis=1)
    facing = axis * 2 + (normals[np.arange(count), axis] > 0)
    key = cell[:, 0] + (cells + 1) * (cell[:, 1] + (cells + 1) * (cell[:, 2] + (cells + 1) * facing))
    same = (key[fa] == key[fb]) & (shell[fa] == shell[fb])
    return np.unique(_labels(count, fa[same], fb[same]), return_inverse=True)[1].reshape(-1)


def _merge_inputs(leaf, shell, links, co, normals, areas, centroids, log_thick) -> dict:
    """Everything the merges are priced from: the slow part of a tree, worked out once per mesh."""

    fa, fb, u, v = links
    count = int(leaf.max()) + 1 if len(leaf) else 0
    leaf_area = np.bincount(leaf, areas, count)
    weight = np.maximum(leaf_area, 1e-30)[:, None]
    n = np.stack([np.bincount(leaf, normals[:, k] * areas, count) for k in range(3)], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    c = np.stack([np.bincount(leaf, centroids[:, k] * areas, count) for k in range(3)], axis=1) / weight
    shell_of = np.zeros(count, dtype=np.int64)
    shell_of[leaf] = shell
    shell_area = np.bincount(shell, areas)
    across = leaf[fa] != leaf[fb]
    a, b = leaf[fa[across]], leaf[fb[across]]
    a, b = np.minimum(a, b), np.maximum(a, b)
    lengths = np.linalg.norm(co[u[across]] - co[v[across]], axis=1)
    pair, inverse = np.unique(a * count + b, return_inverse=True)
    pair_len = np.bincount(inverse.reshape(-1), lengths)
    pa, pb = pair // max(count, 1), pair % max(count, 1)
    angle = np.arccos(np.clip((n[pa] * n[pb]).sum(axis=1), -1.0, 1.0))
    concave = ((c[pb] - c[pa]) * (n[pa] - n[pb])).sum(axis=1) > 0.0
    ends = np.concatenate((pa, pb))
    # Per patch: how bent its surroundings are. Tells a flat plate from the round rim next to it.
    turned = np.bincount(ends, np.tile(angle * pair_len, 2), count) / np.maximum(np.bincount(ends, np.tile(pair_len, 2), count), 1e-30)
    bent = pair_len * angle
    rows = np.column_stack((pair_len, np.where(concave, bent, 0.0), np.where(concave, 0.0, bent)))
    # the whole model: a small loose piece splits only when much detail is asked for
    return {"count": count, "pa": pa.astype(np.int64), "pb": pb.astype(np.int64), "rows": rows, "leaf_area": leaf_area, "curve": turned * leaf_area, "thick": log_thick * leaf_area, "whole": float(shell_area.sum())}


def _merge_all(inputs: dict, creases: float = 1.0, cancelled=None):
    """Merge cheapest first until every loose piece is one patch. Returns (merges, costs). `creases` scales what bending across a border costs."""

    count, pa, pb, leaf_area = inputs["count"], inputs["pa"], inputs["pb"], inputs["leaf_area"]
    rows = inputs["rows"] if creases == 1.0 else inputs["rows"] * np.array([1.0, creases, creases])
    module = _turbo.native() if _turbo is not None else None
    if module is not None and hasattr(module, "segment_merges"):  # the same merges in the same order
        if cancelled is not None and cancelled():
            raise ValueError("cancelled")
        try:
            merges, costs = _turbo._stoppable(module.segment_merges, count, pa, pb, np.ascontiguousarray(rows).reshape(-1), leaf_area, inputs["curve"], inputs["thick"], inputs["whole"], [CONVEX, USUAL, CURVE_STEP, THICK_STEP, NECK, BASE])
        except Cancelled:
            raise ValueError("cancelled") from None
        return merges.reshape(-1, 2), costs
    near: list[dict] = [{} for _ in range(count)]
    for x, y, row in zip(pa.tolist(), pb.tolist(), rows.tolist()):
        near[x][y] = row
        near[y][x] = row
    area = leaf_area.tolist()
    curve = inputs["curve"].tolist()
    thick = inputs["thick"].tolist()
    whole = inputs["whole"]
    version = [0] * count

    def cost(i, j):
        row = near[i][j]
        ai, aj = max(area[i], 1e-30), max(area[j], 1e-30)
        inside_i, inside_j = curve[i] / ai, curve[j] / aj
        # A crease has to bend more than the surface around it does: on rock or hair every border bends.
        bend = max((row[1] + CONVEX * row[2]) / max(row[0], 1e-30) - USUAL * min(inside_i, inside_j), 0.0)
        step = CURVE_STEP * abs(inside_i - inside_j) + THICK_STEP * abs(thick[i] / ai - thick[j] / aj)
        small = min(ai, aj)
        # A short border for the size of the smaller side is a neck, however smooth. A patch on open surface has about 3.5.
        neck = 1.05 - min(row[0] / (NECK * small**0.5), 1.0)
        return (BASE + bend + step) * (small / max(whole, 1e-30)) ** 0.5 * neck

    heap = [(cost(x, y), x, y, 0, 0) for x, y in zip(pa.tolist(), pb.tolist())]
    heapq.heapify(heap)
    merges, costs = [], []
    top = 0.0
    while heap:
        price, i, j, vi, vj = heapq.heappop(heap)
        if vi != version[i] or vj != version[j] or j not in near[i]:
            continue
        if len(merges) % 512 == 0 and cancelled is not None and cancelled():
            raise ValueError("cancelled")
        top = max(top, price)
        if len(near[i]) < len(near[j]):
            i, j = j, i
        merges.append((i, j))
        costs.append(top)
        near[i].pop(j)
        near[j].pop(i)
        area[i] += area[j]
        curve[i] += curve[j]
        thick[i] += thick[j]
        version[i] += 1
        for k, row in near[j].items():
            del near[k][j]
            mine = near[i].get(k)
            if mine is None:
                near[i][k] = near[k][i] = row
            else:
                near[i][k] = near[k][i] = [mine[0] + row[0], mine[1] + row[1], mine[2] + row[2]]
        near[j] = {}
        for k in near[i]:
            heapq.heappush(heap, (cost(i, k), i, k, version[i], version[k]))
    return np.asarray(merges, dtype=np.int64).reshape(-1, 2), np.asarray(costs, dtype=np.float64)


def crease_factor(strength: float) -> float:
    """Crease Strength 0..1 as how much more a crease costs to merge across: a quarter at 0, the usual at 0.5, four times at 1."""
    return float(4.0 ** (2.0 * min(max(float(strength), 0.0), 1.0) - 1.0))


def remerge(tree: Tree, creases: float, cancelled=None) -> Tree:
    """The same tree with creases priced `creases` times: only the merge loop runs again."""
    if tree.inputs is None or abs(creases - tree.creases) < 1e-9:
        return tree
    merges, costs = _merge_all(tree.inputs, creases, cancelled)
    return replace(tree, merges=merges, costs=costs, creases=float(creases), order=None)


def build(co, faces, thickness=None, cells: int = CELLS, cancelled=None, creases: float = 1.0) -> Tree:
    """The merge tree of a mesh. `thickness(points, normals)` is the local thickness (0 = unknown), or None to go without."""

    if not len(faces):
        raise ValueError("There are no faces to cut into parts.")
    co = real_points(co, faces)
    links = face_links(faces)
    fa, fb = links[0], links[1]
    normals, areas, centroids = face_frames(co, faces)
    shell = np.unique(_labels(len(faces), fa, fb), return_inverse=True)[1].reshape(-1)
    big = np.bincount(shell)[shell] >= MIN_FACES
    leaf = _patches(links, _smooth_normals(normals, areas, fa, fb, 2), centroids, shell, cells)
    # A small loose piece is one patch from the start: nothing to find, and a model can have thousands of them.
    leaf = np.where(big, leaf, leaf.max() + 1 + shell)
    leaf = np.unique(leaf, return_inverse=True)[1].reshape(-1)
    count = int(leaf.max()) + 1
    log_thick = np.zeros(count)
    if thickness is not None:
        weight = np.maximum(np.bincount(leaf, areas, count), 1e-30)
        n = np.stack([np.bincount(leaf, normals[:, k] * areas, count) for k in range(3)], axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
        c = np.stack([np.bincount(leaf, centroids[:, k] * areas, count) for k in range(3)], axis=1) / weight[:, None]
        measured = np.asarray(thickness(c, n), dtype=np.float64)
        known = measured > 0.0
        if known.any():
            log_thick[known] = np.log(measured[known])
            log_thick[~known] = float(np.median(log_thick[known]))
    inputs = _merge_inputs(leaf, shell, links, co, normals, areas, centroids, log_thick)
    merges, costs = _merge_all(inputs, creases, cancelled)
    return Tree(leaf, shell, merges, costs, inputs["leaf_area"], links, normals, centroids, areas, inputs, float(creases))


def _find(parent, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _flatten(parent: np.ndarray) -> np.ndarray:
    while True:
        jumped = parent[parent]
        if np.array_equal(jumped, parent):
            return parent
        parent = jumped


def cut(tree: Tree, detail: float, scale=None, largest: float = 1.0, smallest: float = SMALLEST) -> np.ndarray:
    """Per patch: its segment at this Segment Detail (0 to 1). Instant, so the slider can be live.

    `scale` (per patch, from `patch_scale`) lowers or raises the detail there: under 1 makes smaller segments. A merge
    that would make a segment over `largest` of its loose piece (times the scale there) is left out, and a segment under
    `smallest` joins a neighbour."""

    t = min(max(float(detail), 0.0), 1.0)
    limit = MOST_CUT * (LEAST_CUT / MOST_CUT) ** t
    count = len(tree.leaf_area)
    shell_of = np.zeros(count, dtype=np.int64)
    shell_of[tree.leaf] = tree.shell
    whole = np.bincount(shell_of, tree.leaf_area)
    if scale is None and largest >= 1.0:
        parent = np.arange(count)
        done = int(np.searchsorted(tree.costs, limit, side="right"))
        parent[tree.merges[:done, 1][::-1]] = tree.merges[:done, 0][::-1]
        parent = _flatten(parent)
        area = np.bincount(parent, tree.leaf_area, count)
        rest = tree.merges[done:].tolist()
    else:  # merge by merge: each one asks the size it may reach where it is
        scale = np.ones(count) if scale is None else np.asarray(scale, dtype=np.float64)
        parents = list(range(count))
        area = tree.leaf_area.tolist()
        weight = (tree.leaf_area * scale).tolist()
        cap = (min(largest, 1.0) * whole[shell_of]).tolist()  # red paint also caps the size: at full red 1/SIZE_RANGE of the loose piece
        done = int(np.searchsorted(tree.costs, limit * float(scale.max()), side="right"))
        for (a, b), price in zip(tree.merges[:done].tolist(), tree.costs[:done].tolist()):
            ra, rb = _find(parents, a), _find(parents, b)
            if ra == rb:
                continue
            joined = area[ra] + area[rb]
            here = (weight[ra] + weight[rb]) / max(joined, 1e-30)
            if price > limit * here or joined > cap[ra] * min(here, 1.0):
                continue
            parents[rb] = ra
            area[ra] = joined
            weight[ra] += weight[rb]
        parent = _flatten(np.asarray(parents, dtype=np.int64))
        area = np.bincount(parent, tree.leaf_area, count)
        rest = tree.merges.tolist()
    # A segment under the smallest size joins whichever neighbour the tree merges it with first.
    for a, b in rest:
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb and min(area[ra], area[rb]) < smallest * whole[shell_of[ra]]:
            parent[rb] = ra
            area[ra] += area[rb]
    return _flatten(parent)


def view_kept(before: float, after: float, times: float, more: float) -> bool:
    """A remade segment's camera check against what it had: it may differ `times` as much, or `more` points more."""
    return after <= max(times * before, before + more)


def shape_kept(points, faces, made_points, made_faces, area_share: float = 0.7, extent_share: float = 0.8) -> bool:
    """False when a remake has lost the segment's shape: its surface area or its size along an axis fell far below
    the original's (a round tank crushed into a few flat triangles has much less of both)."""
    area = face_frames(points, faces)[1].sum()
    made = face_frames(made_points, made_faces)[1].sum()
    if not (area_share * area <= made <= area / area_share):
        return False
    points, made_points = np.asarray(points, dtype=np.float64), np.asarray(made_points, dtype=np.float64)
    extent, made_extent = np.ptp(points, axis=0), np.ptp(made_points, axis=0)
    real = extent > 0.01 * float(np.linalg.norm(extent))
    return bool(np.all(made_extent[real] >= extent_share * extent[real]))


SIZE_RANGE = 8.0  # Paint Size at full red or full blue changes the detail there this many times


def face_paint(faces, vertex_weight) -> np.ndarray:
    """Per face: the mean paint of its corners."""
    face_of, a, _b = _half_edges(faces)
    weight = np.asarray(vertex_weight, dtype=np.float64)
    return np.bincount(face_of, weight[a], len(faces)) / np.maximum(np.bincount(face_of, minlength=len(faces)), 1)


def patch_scale(tree: Tree, face_weight) -> np.ndarray:
    """Per patch, for `cut`: paint 0.5 is the slider's own size, 1 (red) smaller segments, 0 (blue) larger ones."""
    weight = np.bincount(tree.leaf, np.asarray(face_weight, dtype=np.float64) * tree.areas, len(tree.leaf_area)) / np.maximum(tree.leaf_area, 1e-30)
    return SIZE_RANGE ** (1.0 - 2.0 * np.clip(weight, 0.0, 1.0))


def keep_locked(labels, old, locked, fa, fb, tidy_up: bool = True) -> np.ndarray:
    """New segments with the locked ones of `old` kept face for face. A new segment a locked one cuts in two becomes two."""
    labels = np.asarray(labels, dtype=np.int64)
    if old is None or not locked or len(old) != len(labels):
        return labels
    held = np.isin(old, list(locked))
    if not held.any():
        return labels
    out = labels.copy()
    out[held] = int(labels.max()) + 1 + np.asarray(old)[held]
    if not tidy_up:  # the live preview: the locked faces are right, the rest settles when it is kept
        return out
    same = out[fa] == out[fb]
    parts = np.unique(_labels(len(out), fa[same], fb[same]), return_inverse=True)[1].reshape(-1)
    tidied = one_piece_each(parts, fa, fb)
    locked_parts = np.unique(parts[held])
    back = ~held & np.isin(tidied, locked_parts)  # a sliver never joins a locked segment
    tidied[back] = parts[back]
    ids, first = np.unique(out[held], return_index=True)  # a locked segment in several pieces (a merge of loose parts) stays one
    tidied[held] = parts[held][first[np.searchsorted(ids, out[held])]]
    return np.unique(tidied, return_inverse=True)[1].reshape(-1)


SLIVER = 0.004  # Split in Two never cuts off less than this share of the loose piece while something bigger is inside


def tree_order(tree: Tree) -> tuple:
    """The patches in an order where everything the tree ever joined lies side by side, so a part can be split or joined back
    without walking the merges again. Worked out once per tree: (place of each patch, patch at each place, the merge that
    joins a place to the next one, per tree node its first place, end and parent, loose piece area at each place, the
    pairs of patches that touch)."""
    if tree.order is not None:
        return tree.order
    n, merges = len(tree.leaf_area), tree.merges.tolist()
    head, tail, after, gap = list(range(n)), list(range(n)), [-1] * n, [FAR] * n
    node, size, up, first = list(range(n)), [1] * n + [0] * len(merges), [-1] * (n + len(merges)), [0] * (n + len(merges))
    for k, (a, b) in enumerate(merges):  # b's run of patches goes behind a's
        after[tail[a]], gap[tail[a]], tail[a] = head[b], k, tail[b]
        up[node[a]] = up[node[b]] = n + k
        size[n + k] = size[node[a]] + size[node[b]]
        first[n + k] = head[a]
        node[a] = n + k
    first[:n] = range(n)
    order = []
    for root in [x for x in range(len(up)) if up[x] < 0]:
        at = first[root]
        while at >= 0:
            order.append(at)
            at = after[at]
    order = np.asarray(order, dtype=np.int64)
    place = np.empty(n, dtype=np.int64)
    place[order] = np.arange(n)
    shell_of = np.zeros(n, dtype=np.int64)
    shell_of[tree.leaf] = tree.shell
    low = place[np.asarray(first, dtype=np.int64)]
    a, b = tree.leaf[tree.links[0]], tree.leaf[tree.links[1]]
    keys = np.unique(np.minimum(a, b)[a != b] * n + np.maximum(a, b)[a != b])
    pairs = (keys // n, keys % n)
    whole = np.bincount(shell_of, tree.leaf_area)[shell_of][order]
    tree.order = (place, order, np.asarray(gap, dtype=np.int64)[order], low, low + np.asarray(size, dtype=np.int64), np.asarray(up, dtype=np.int64), whole, pairs)
    return tree.order


FAR = 1 << 40  # no merge joins these two: different loose pieces


def no_islands(mine, half, fa, fb, weight=None) -> np.ndarray:
    """`half` of `mine` (masks over faces, or over patches with their area as `weight`), with every loose bit of either half
    given to the other half it lies in."""
    inside = mine[fa] & mine[fb]
    at = np.cumsum(mine) - 1  # numbered inside `mine` only: a part is small beside the mesh, and this runs under the mouse
    fa, fb, whole, half = at[fa[inside]], at[fb[inside]], mine, half[mine]
    weight = np.ones(len(half)) if weight is None else weight[mine]
    for _ in range(4):
        same = half[fa] == half[fb]
        if same.all():
            break
        piece = _labels(len(half), fa[same], fb[same])
        size = np.bincount(piece, weight, len(half))
        loose = np.zeros(len(half), dtype=bool)  # pieces that touch the other half
        loose[piece[fa[~same]]] = loose[piece[fb[~same]]] = True
        for which in (False, True):
            of = piece[half == which]
            loose[of[np.argmax(size[of])]] = False  # its biggest piece is the half itself
        if not loose.any():
            break
        half = half ^ loose[piece]
    out = np.zeros(len(whole), dtype=bool)
    out[whole] = half
    return out


def split_in_two(tree: Tree, labels, segment: int, least: float = SLIVER) -> np.ndarray | None:
    """Faces of `segment` that go to its second, smaller half when the merge tree is walked back inside it: one step, or
    as many as it takes until neither half is a sliver (`least` of the loose piece). None when nothing inside is that big."""
    mine = np.flatnonzero(np.asarray(labels) == segment)
    leaf = tree.leaf[mine]
    place, order, join, _low, _high, _up, whole, links = tree_order(tree)
    area = np.bincount(leaf, tree.areas[mine], len(order))
    p = np.sort(place[np.flatnonzero(area > 0.5 * tree.leaf_area)])  # a patch is in the part that has most of it
    if len(p) < 2:
        return None
    gaps = np.maximum.reduceat(join, p)[:-1]  # the last merge between each patch and the part's next one
    total = np.concatenate(([0.0], np.cumsum(area[order[p]])))
    lo, hi = 0, len(p)
    while hi - lo > 1:
        cut = lo + int(np.argmax(gaps[lo:hi - 1])) + 1
        small = (cut, hi) if total[cut] - total[lo] >= total[hi] - total[cut] else (lo, cut)
        if total[small[1]] - total[small[0]] >= least * whole[p[small[0]]]:
            half = np.zeros(len(order), dtype=bool)
            half[order[p[small[0]:small[1]]]] = True
            half = no_islands(area > 0.5 * tree.leaf_area, half, *links, area)  # a sliver left behind may touch only the half that went
            out = np.zeros(len(tree.leaf), dtype=bool)
            out[mine[half[leaf]]] = True
            return out
        lo, hi = (lo, cut) if small[0] == cut else (cut, hi)  # a sliver stays with the rest: go on inside the bigger half
    return None


def keep_whole(labels, fa, fb, shell) -> np.ndarray:
    """`one_piece_each`, but a label may have one piece on every loose piece of the mesh (`shell`, per face): parts of two of them can be one."""
    labels = np.asarray(labels, dtype=np.int64)
    values, dense_ = np.unique(labels * (int(shell.max()) + 1) + shell, return_inverse=True)
    return values[one_piece_each(dense_.reshape(-1), fa, fb, smallest=1)] // (int(shell.max()) + 1)


def touching(tree: Tree, labels) -> set:
    """(a, b) with a < b for every two segments that share an edge."""
    a, b = np.asarray(labels)[tree.links[0]], np.asarray(labels)[tree.links[1]]
    differ = a != b
    count = int(np.max(labels)) + 1
    keys = np.unique(np.minimum(a[differ], b[differ]) * count + np.maximum(a[differ], b[differ]))
    return {divmod(k, count) for k in keys.tolist()}


def join_back(tree: Tree, labels, segment: int, near) -> int | None:
    """The segment out of `near` (those touching it) that the tree joins `segment` to first: one step up. None when it joins none."""
    labels = np.asarray(labels)
    near = sorted(near)
    mine = np.flatnonzero(labels == segment)
    if not near or not len(mine):
        return None
    place, order, _join, low, high, up, _whole, _links = tree_order(tree)
    area = np.bincount(tree.leaf[mine], tree.areas[mine], len(order))
    held = np.flatnonzero(area > 0.5 * tree.leaf_area)
    if not len(held):
        held = np.array([int(np.argmax(area))])
    p = place[held]
    wanted = np.zeros(int(labels.max()) + 1, dtype=bool)
    wanted[near] = True
    others = np.flatnonzero(wanted[labels])
    at, weight = place[tree.leaf[others]], tree.areas[others]
    total = np.concatenate(([0.0], np.cumsum(np.bincount(at, weight, len(order)))))
    first, last, x = int(p.min()), int(p.max()), int(order[p.min()])
    while x >= 0:
        if low[x] <= first and last < high[x] and high[x] - low[x] > len(p) and total[high[x]] > total[low[x]]:
            inside = (at >= low[x]) & (at < high[x])
            return int(np.argmax(np.bincount(labels[others[inside]], weight[inside])))
        x = int(up[x])
    return None


def shrink_into(labels, mask, segment: int, fa, fb) -> np.ndarray:
    """Faces of `segment` under `mask` go to the neighbours they flood in from. Faces no neighbour reaches stay."""
    labels = np.asarray(labels, dtype=np.int64).copy()
    take = np.asarray(mask, dtype=bool) & (labels == segment)
    labels[take] = -1
    while True:
        open_a = (labels[fa] < 0) & (labels[fb] >= 0) & (labels[fb] != segment)
        open_b = (labels[fb] < 0) & (labels[fa] >= 0) & (labels[fa] != segment)
        if not (open_a.any() or open_b.any()):
            break
        labels[fa[open_a]] = labels[fb[open_a]]
        labels[fb[open_b]] = labels[fa[open_b]]
    labels[labels < 0] = segment
    return labels


def snap(tree: Tree, face_labels: np.ndarray, rounds: int = 6, cancelled=None) -> np.ndarray:
    """Marker watershed on the real faces: a band around each boundary floods back in from both sides, creases last."""

    fa, fb = tree.links[0], tree.links[1]
    labels = np.asarray(face_labels, dtype=np.int64).copy()
    count = len(labels)
    band = np.zeros(count, dtype=bool)
    differ = labels[fa] != labels[fb]
    band[fa[differ]] = True
    band[fb[differ]] = True
    if not band.any():
        return labels
    for _ in range(rounds):
        grown = band.copy()
        grown[fa[band[fb]]] = True
        grown[fb[band[fa]]] = True
        band = grown
    # A segment with no face left outside the band keeps its own faces as the marker.
    present = np.bincount(labels[~band], minlength=int(labels.max()) + 1) > 0
    band &= present[labels]
    smooth = _smooth_normals(tree.normals, tree.areas, fa, fb, 1)
    angle = np.arccos(np.clip((smooth[fa] * smooth[fb]).sum(axis=1), -1.0, 1.0))
    concave = ((tree.centroids[fb] - tree.centroids[fa]) * (smooth[fa] - smooth[fb])).sum(axis=1) > 0.0
    strength = np.where(concave, angle, CONVEX * angle)
    touching = band[fa] | band[fb]
    scale = max(float(np.percentile(strength[touching], 98)), 1e-6) if touching.any() else 1.0
    level = np.minimum((strength / scale * SNAP_LEVELS).astype(np.int64), SNAP_LEVELS)
    both = np.concatenate((fa, fb))
    order = np.argsort(both, kind="stable")
    other = np.concatenate((fb, fa))[order].tolist()
    levels = np.concatenate((level, level))[order].tolist()
    start = np.searchsorted(both[order], np.arange(count + 1)).tolist()
    labels[band] = -1
    out = labels.tolist()
    heap: list = []
    serial = 0
    for f in np.unique(np.concatenate((fa[band[fb] & ~band[fa]], fb[band[fa] & ~band[fb]]))).tolist():
        for k in range(start[f], start[f + 1]):
            g = other[k]
            if out[g] < 0:
                heap.append((levels[k], serial, g, out[f]))
                serial += 1
    heapq.heapify(heap)
    popped = 0
    while heap:
        _level, _serial, f, label = heapq.heappop(heap)
        if out[f] >= 0:
            continue
        out[f] = label
        popped += 1
        if popped % 4096 == 0 and cancelled is not None and cancelled():
            raise ValueError("cancelled")
        for k in range(start[f], start[f + 1]):
            g = other[k]
            if out[g] < 0:
                heapq.heappush(heap, (levels[k], serial, g, label))
                serial += 1
    result = np.asarray(out, dtype=np.int64)
    missing = result < 0  # a band cut off from every marker keeps what it had
    result[missing] = np.asarray(face_labels, dtype=np.int64)[missing]
    return result


def one_piece_each(labels, fa, fb, smallest: int = 4) -> np.ndarray:
    """Keep each label's largest connected piece. Its other pieces, and pieces under `smallest` faces, join a neighbour."""

    labels = np.asarray(labels, dtype=np.int64).copy()
    for _ in range(8):
        same = labels[fa] == labels[fb]
        piece = np.unique(_labels(len(labels), fa[same], fb[same]), return_inverse=True)[1].reshape(-1)
        size = np.bincount(piece)
        label_of = np.zeros(len(size), dtype=np.int64)
        label_of[piece] = labels
        winner = np.zeros(int(labels.max()) + 1, dtype=np.int64)
        by_size = np.argsort(size, kind="stable")
        winner[label_of[by_size]] = by_size  # the biggest piece of each label is written last
        extra = (piece != winner[labels]) | ((size[piece] < smallest) & (size[winner[labels]] >= smallest))
        crossing = ~same & (extra[fa] ^ extra[fb]) if extra.any() else np.zeros(0, dtype=bool)
        if not crossing.any():
            return labels
        fx = np.where(extra[fa[crossing]], fa[crossing], fb[crossing])
        fy = np.where(extra[fa[crossing]], fb[crossing], fa[crossing])
        pairs, counts = np.unique(np.stack((piece[fx], labels[fy]), axis=1), axis=0, return_counts=True)
        choice = np.full(len(size), -1, dtype=np.int64)
        for k in np.argsort(counts, kind="stable").tolist():  # the label each piece touches most is written last
            choice[pairs[k, 0]] = pairs[k, 1]
        moved = choice[piece] >= 0
        labels[moved] = choice[piece][moved]
    return labels


def tidy(faces, labels, links, rounds: int = 3, smallest: int = 4) -> np.ndarray:
    """Straighten jagged borders and give every segment one connected piece."""

    fa, fb = links[0], links[1]
    labels = np.asarray(labels, dtype=np.int64).copy()
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    for _ in range(rounds):  # a face with all edges but one on other segments changes sides
        differ = labels[fa] != labels[fb]
        ends = np.concatenate((fa[differ], fb[differ]))
        others = np.concatenate((labels[fb[differ]], labels[fa[differ]]))
        outside = np.bincount(ends, minlength=len(labels))
        spike = outside[ends] >= sizes[ends] - 1
        if not spike.any():
            break
        labels[ends[spike]] = others[spike]
    return one_piece_each(labels, fa, fb, smallest)


def dense(labels) -> np.ndarray:
    """Labels renumbered 0..n-1, biggest first."""

    unique, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    rank = np.empty(len(unique), dtype=np.int64)
    rank[np.argsort(-counts, kind="stable")] = np.arange(len(unique))
    return rank[inverse.reshape(-1)]


def find(tree: Tree, faces, detail: float, cancelled=None, scale=None, largest: float = 1.0, smallest: float = SMALLEST, smooth: float = 0.5) -> np.ndarray:
    """Per face: its segment at this detail, borders settled on the creases. `smooth` 0..1 rounds the borders off less or more."""

    parent = cut(tree, detail, scale, largest, smallest)
    labels = snap(tree, parent[tree.leaf], cancelled=cancelled)
    rounds = int(round(2 * EVEN_ROUNDS * min(max(smooth, 0.0), 1.0)))
    if rounds:
        labels = even_borders(faces, labels, _smooth_normals(tree.normals, tree.areas, tree.links[0], tree.links[1], 1), tree.areas, rounds=rounds)
    return dense(tidy(faces, labels, tree.links))


def even_borders(faces, labels, normals, areas, rounds: int = 2, turned: float = 0.5) -> np.ndarray:
    """Round off the wiggles a border has where no crease holds it. Each face near a border votes with the faces around its vertices; a face turned away has no vote, so creases stay."""

    labels = np.asarray(labels, dtype=np.int64).copy()
    face_of, a, _b = _half_edges(faces)
    if not len(a):
        return labels
    order = np.argsort(a, kind="stable")
    around, corners = face_of[order], a[order]
    start = np.searchsorted(corners, np.arange(int(corners.max()) + 2))
    corner_start = np.searchsorted(face_of, np.arange(len(faces) + 1))
    for _ in range(rounds):
        low = np.full(len(start) - 1, np.iinfo(np.int64).max)
        high = np.full(len(start) - 1, -1)
        np.minimum.at(low, corners, labels[around])
        np.maximum.at(high, corners, labels[around])
        near = np.unique(face_of[(low != high)[a]])
        changes = []
        for f in near.tolist():
            votes: dict[int, float] = {}
            for v in a[corner_start[f] : corner_start[f + 1]].tolist():
                for g in around[start[v] : start[v + 1]].tolist():
                    if float(normals[f] @ normals[g]) > turned:
                        votes[int(labels[g])] = votes.get(int(labels[g]), 0.0) + float(areas[g])
            if votes:
                best = max(votes, key=votes.get)
                if best != labels[f]:
                    changes.append((f, best))
        if not changes:
            break
        for f, best in changes:
            labels[f] = best
    return labels


def open_edges(faces) -> int:
    """How many edges have a face on one side only. A T-junction or a hole adds some."""

    _face, a, b = _half_edges(faces)
    if not len(a):
        return 0
    span = int(max(a.max(), b.max())) + 1
    counts = np.unique(np.minimum(a, b) * span + np.maximum(a, b), return_counts=True)[1]
    return int((counts == 1).sum())


def weld_border(points, faces):
    """Join vertices at exactly the same place on open edges: the seam of a part put back. Returns (points, faces); unused vertices are dropped."""

    points = np.asarray(points, dtype=np.float64)
    _face, a, b = _half_edges(faces)
    span = len(points)
    key = np.minimum(a, b) * span + np.maximum(a, b)
    _u, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    single = counts[inverse.reshape(-1)] == 1
    border = np.unique(np.concatenate((a[single], b[single])))
    target = np.arange(span)
    if len(border):
        _same, first, back = np.unique(points[border], axis=0, return_index=True, return_inverse=True)
        target[border] = border[first[back.reshape(-1)]]
    used, compact = np.unique(target[a], return_inverse=True)
    compact = compact.reshape(-1)
    out, at = [], 0
    for f in faces:
        out.append(tuple(int(v) for v in compact[at : at + len(f)]))
        at += len(f)
    return points[used], out


def side_of_line(points2d, stroke) -> np.ndarray:
    """True for points on the left of a drawn line. Its first and last pieces run on for ever, so the line cuts the whole view."""

    points2d = np.asarray(points2d, dtype=np.float64)
    stroke = np.asarray(stroke, dtype=np.float64)
    start, step = stroke[:-1], np.diff(stroke, axis=0)
    long = np.maximum((step * step).sum(axis=1), 1e-30)
    low = np.where(np.arange(len(step)) == 0, -np.inf, 0.0)
    high = np.where(np.arange(len(step)) == len(step) - 1, np.inf, 1.0)
    out = np.zeros(len(points2d), dtype=bool)
    for at in range(0, len(points2d), 4096):
        chunk = points2d[at : at + 4096, None, :] - start[None]
        t = np.clip((chunk * step[None]).sum(axis=2) / long[None], low, high)
        gap = chunk - t[..., None] * step[None]
        nearest = np.argmin((gap * gap).sum(axis=2), axis=1)
        rows = np.arange(len(nearest))
        out[at : at + 4096] = step[nearest, 0] * chunk[rows, nearest, 1] - step[nearest, 1] * chunk[rows, nearest, 0] > 0.0
    return out


def _nearest_on_cloud(points, cloud, block: int = 512):
    """(index, distance) of the nearest cloud point to each point."""

    index = np.zeros(len(points), dtype=np.int64)
    dist = np.zeros(len(points))
    for at in range(0, len(points), block):
        gap = points[at : at + block, None, :] - cloud[None]
        square = (gap * gap).sum(axis=2)
        index[at : at + block] = np.argmin(square, axis=1)
        dist[at : at + block] = np.sqrt(square[np.arange(square.shape[0]), index[at : at + block]])
    return index, dist


def seam_samples(co, links, labels, most: int = 30_000) -> np.ndarray:
    """Points along the borders between segments of a mesh."""

    fa, fb, u, v = links
    across = labels[fa] != labels[fb]
    a, b = co[u[across]], co[v[across]]
    if not len(a):
        return np.zeros((0, 3))
    points = np.vstack((a, b, 0.5 * (a + b)))
    if len(points) > most:
        points = points[:: len(points) // most + 1]
    return points


def settle_seams(co, faces, labels, samples, reach: float = 1.0):
    """Move the result's seam vertices onto the borders found on your mesh, where that is within `reach` edges and folds no quad."""

    co = np.asarray(co, dtype=np.float64)
    fa, fb, u, v = face_links(faces)
    across = labels[fa] != labels[fb]
    seam = np.unique(np.concatenate((u[across], v[across])))
    if not len(seam) or not len(samples):
        return co
    lengths = np.linalg.norm(co[u] - co[v], axis=1)
    ends = np.concatenate((u, v))
    edge = np.bincount(ends, np.tile(lengths, 2), len(co)) / np.maximum(np.bincount(ends, minlength=len(co)), 1)
    index, dist = _nearest_on_cloud(co[seam], samples)
    move = dist < reach * edge[seam]
    moved = co.copy()
    moved[seam[move]] = samples[index[move]]
    quads = np.asarray([f for f in faces if len(f) == 4], dtype=np.int64).reshape(-1, 4)
    if len(quads):  # any quad this spoils goes back, with all its vertices
        before, after = quad_quality(co[quads]), quad_quality(moved[quads])
        for _ in range(8):
            bad = (after < 0.05) & (after < before)
            if not bad.any():
                break
            moved[quads[bad].ravel()] = co[quads[bad].ravel()]
            after = quad_quality(moved[quads])
    return moved


def straighten_seams(co, faces, labels, project=None, rounds: int = SEAM_ROUNDS):
    """Slide seam vertices towards the line between their seam neighbours, so a seam with no crease under it runs smooth instead of in steps. Corners where three segments meet, seams on a crease, and anything that would fold a quad stay."""

    co = np.asarray(co, dtype=np.float64)
    fa, fb, u, v = face_links(faces)
    across = labels[fa] != labels[fb]
    if not across.any():
        return co
    normals = face_frames(co, faces)[0]
    sharp = np.arccos(np.clip((normals[fa[across]] * normals[fb[across]]).sum(axis=1), -1.0, 1.0)) > SEAM_CREASE
    a, b = u[across], v[across]
    degree = np.bincount(np.concatenate((a, b)), minlength=len(co))
    held = np.zeros(len(co), dtype=bool)
    held[a[sharp]] = True
    held[b[sharp]] = True
    free = np.flatnonzero((degree == 2) & ~held)
    if not len(free):
        return co
    quads = np.asarray([f for f in faces if len(f) == 4], dtype=np.int64).reshape(-1, 4)
    out = co.copy()
    for _ in range(rounds):
        total = np.zeros_like(out)
        np.add.at(total, a, out[b])
        np.add.at(total, b, out[a])
        moved = out.copy()
        moved[free] = 0.5 * out[free] + 0.25 * total[free]
        if project is not None:
            moved[free] = project(moved[free])
        if len(quads):
            before, after = quad_quality(out[quads]), quad_quality(moved[quads])
            for _try in range(8):
                bad = (after < 0.1) & (after < before)
                if not bad.any():
                    break
                moved[quads[bad].ravel()] = out[quads[bad].ravel()]
                after = quad_quality(moved[quads])
        out = moved
    return out


# --------------------------------------------------------------------------- joining a remade part to its seam


def _arc(points):
    steps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    return np.concatenate(([0.0], np.cumsum(steps)[:-1])) / max(float(steps.sum()), 1e-30)


def _match_loop(loop_xyz, seam_xyz):
    """Where along the seam each vertex of a loop lands, never going back. Returns (seam rotation, loop reversed?, positions)."""

    def run(a):
        start = int(np.argmin(np.linalg.norm(seam_xyz - a[0], axis=1)))
        b = np.roll(seam_xyz, -start, axis=0)
        ta, tb = _arc(a), _arc(b)
        at = np.zeros(len(a), dtype=np.int64)
        for k in range(1, len(a)):
            near = np.flatnonzero(np.abs(tb - ta[k]) < 0.15)
            if not len(near):
                near = np.asarray([min(int(np.searchsorted(tb, ta[k])), len(b) - 1)])
            at[k] = near[np.argmin(np.linalg.norm(b[near] - a[k], axis=1))]
        at = np.maximum.accumulate(at)
        return float(np.linalg.norm(b[at] - a, axis=1).mean()), start, at

    forward = run(loop_xyz)
    backward = run(loop_xyz[::-1])
    return (forward[1], False, forward[2]) if forward[0] <= backward[0] else (backward[1], True, backward[2])


def conform(points, faces, seams):
    """Make a remade part's open edges exactly the seams it has to join.

    `seams` are ordered loops of 3D points. Border vertices of the part merge onto the seam vertex nearest along the loop,
    and border edges too long for the seam get the seam vertices in between (the face behind them becomes a fan). Inside
    faces stay as they are. Returns (points, faces, source face per new face, vertex ids per seam). Raises ValueError if the
    borders do not match the seams or the join would not be a clean surface.
    """

    points = np.asarray(points, dtype=np.float64)
    loops, pinched = boundary_loops(faces, range(len(faces)))
    if pinched:
        raise ValueError("the part touches itself at a vertex")
    if len(loops) != len(seams):
        raise ValueError(f"{len(loops)} borders against {len(seams)} seams")
    if not seams:
        return points, [tuple(f) for f in faces], list(range(len(faces))), []
    left = list(range(len(loops)))
    paired = {}
    for s in sorted(range(len(seams)), key=lambda i: -len(seams[i])):  # each seam takes the border running along it
        seam_xyz = np.asarray(seams[s], dtype=np.float64)
        paired[s] = min((float(_nearest_on_cloud(points[loops[k]], seam_xyz)[1].mean()), k) for k in left)[1]
        left.remove(paired[s])
    table = [points]
    offset = len(points)
    target: dict[int, int] = {}
    extras: dict[tuple[int, int], list[int]] = {}
    seam_ids = []
    for s, seam_xyz in enumerate(seams):
        seam_xyz = np.asarray(seam_xyz, dtype=np.float64)
        if len(seam_xyz) < 3:
            raise ValueError("a seam needs three vertices")
        loop = loops[paired[s]]
        start, flipped, at = _match_loop(points[loop], seam_xyz)
        ids = offset + np.roll(np.arange(len(seam_xyz)), -start)
        order = loop[::-1] if flipped else loop
        for k, v in enumerate(order):
            target[v] = int(ids[at[k]])
            after = order[(k + 1) % len(order)]
            stop = int(at[k + 1]) if k + 1 < len(order) else len(seam_xyz)
            between = [int(ids[j]) for j in range(int(at[k]) + 1, stop)]
            if between:
                extras[(v, after)] = between
                extras[(after, v)] = between[::-1]
        table.append(seam_xyz)
        seam_ids.append(offset + np.arange(len(seam_xyz)))
        offset += len(seam_xyz)
    all_points = np.vstack(table)
    out: list = []
    origin = []
    seen: dict[tuple, int] = {}
    for index, face in enumerate(faces):
        polygon = []
        split = False
        for k, v in enumerate(face):
            polygon.append(target.get(v, v))
            more = extras.get((v, face[(k + 1) % len(face)]))
            if more:
                polygon += more
                split = True
        clean = [p for k, p in enumerate(polygon) if p != polygon[k - 1]]
        if len(clean) < 3:
            continue
        if split or len(clean) > 4:
            hub = next((k for k, p in enumerate(clean) if p < len(points)), 0)
            spun = clean[hub:] + clean[:hub]
            new = [(spun[0], spun[k], spun[k + 1]) for k in range(1, len(spun) - 1)]
        else:
            new = [tuple(clean)]
        for f in new:
            key = tuple(sorted(f))
            if key in seen:  # two faces collapsed onto each other: neither is surface any more
                out[seen[key]] = None
                continue
            seen[key] = len(out)
            out.append(f)
            origin.append(index)
    keep = [i for i, f in enumerate(out) if f is not None]
    out, origin = [out[i] for i in keep], [origin[i] for i in keep]
    uses: dict[tuple[int, int], int] = {}
    for f in out:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            key = (a, b) if a < b else (b, a)
            uses[key] = uses.get(key, 0) + 1
    if any(n > 2 for n in uses.values()):
        raise ValueError("the join would fold over itself")
    wanted = set()
    for ids in seam_ids:
        for a, b in zip(ids.tolist(), np.roll(ids, -1).tolist()):
            wanted.add((a, b) if a < b else (b, a))
    if {key for key, n in uses.items() if n == 1} != wanted:
        raise ValueError("the join left a gap")
    final_points, final = _local_mesh(all_points, out)
    used = np.unique(np.asarray([v for f in out for v in f], dtype=np.int64))
    return final_points, final, origin, [np.searchsorted(used, ids) for ids in seam_ids]


def pair_on_seams(points, faces, kinds, seams, *, quads: bool = True, guide_edges=(), project=None, seeds: int = 2):
    """A reduced part joined to its seams: all quads when ParityPath can close it, every second seam vertex taking the others as frozen midpoints.

    Bent seams can leave a face no valid template; it takes the first anyway and the shape is repaired with the seam held.
    `guide_edges` (pairs of vertices) are edges the quads must keep. `project` lays repaired vertices back on your surface.
    Returns (points, faces, materials). Falls back to quads and a few triangles on the full seam only if closure can't finish, and gives triangles with `quads` off.
    """

    points = np.asarray(points, dtype=np.float64)
    wanted = points[np.asarray(guide_edges, dtype=np.int64).reshape(-1, 2)]

    def pairing(new_points):
        at = {p.tobytes(): k for k, p in enumerate(new_points)}
        keep = [(at[x.tobytes()], at[y.tobytes()]) for x, y in wanted if x.tobytes() in at and y.tobytes() in at]  # conforming renumbers, so edges are found by place
        return RemeshOptions(target_faces=max(1, len(faces) // 2), seed_count=seeds, force_quads=False, max_pairing=True, guide_edges=tuple(keep))

    if not seams and quads:
        made = pair_and_close(MeshData(points, faces, kinds), seed_count=seeds, guide_edges=tuple(guide_edges))[0]
        return np.asarray(made.vertices, dtype=np.float64), [tuple(f) for f in made.faces], list(made.face_materials)
    if quads and sum(len(s) for s in seams) % 2 == 0 and all(len(s) >= 6 for s in seams):  # two odd borders are fine: all quads only needs an even total
        try:
            p, f, origin, ids = conform(points, faces, [np.asarray(s, dtype=np.float64)[::2] for s in seams])
            at = len(p)
            extra, frozen = [], {}
            for seam, loop in zip(seams, ids):
                for k, middle in enumerate(np.asarray(seam, dtype=np.float64)[1::2]):  # an odd border's last edge has no middle and stays whole
                    a, b = int(loop[k]), int(loop[(k + 1) % len(loop)])
                    frozen[(a, b) if a < b else (b, a)] = at
                    extra.append(middle)
                    at += 1
            whole = np.vstack((p, extra))
            paired = remesh_mesh(MeshData(whole, f, [kinds[i] for i in origin]), pairing(whole))[0]
            try:
                closed = parity_path_quad_closure(paired, frozen_midpoints=frozen)
                final = np.asarray(closed.vertices, dtype=np.float64)
            except ValueError:
                closed = parity_path_quad_closure(paired, frozen_midpoints=frozen, allow_invalid=True)
                pinned = np.zeros(len(closed.vertices), dtype=bool)
                pinned[[v for loop in ids for v in loop.tolist()] + list(frozen.values())] = True
                final = fit_to_surface(np.asarray(closed.vertices, dtype=np.float64), closed.faces, pinned, project, 1, 0.5)
            return final, [tuple(x) for x in closed.faces], list(closed.face_materials)
        except ValueError:  # closure could not finish: quads and some triangles, on the full seam
            pass
    p, f, origin, _ids = conform(points, faces, seams)
    mats = [kinds[i] for i in origin]
    if quads:
        paired = remesh_mesh(MeshData(p, f, mats), pairing(p))[0]
        return np.asarray(paired.vertices, dtype=np.float64), [tuple(x) for x in paired.faces], list(paired.face_materials)
    return p, f, mats


# --------------------------------------------------------------------------- filling a part on its seams


def topology_score(points, faces) -> float | None:
    """0-100: how tidy the quads are against hand-made meshes. None with nothing to judge, or without the scorer."""

    if patterns is None or not any(len(f) == 4 for f in faces):
        return None
    try:
        return float(patterns.score(patterns.measure(points, faces))["score"])
    except (OSError, ValueError, KeyError, IndexError):  # OSError: the scorer's data file isn't there
        return None


def _local_mesh(co, faces):
    used, compact = np.unique(np.asarray([v for f in faces for v in f], dtype=np.int64), return_inverse=True)
    compact = compact.reshape(-1)
    out, at = [], 0
    for f in faces:
        out.append(tuple(int(v) for v in compact[at : at + len(f)]))
        at += len(f)
    return np.asarray(co)[used], out


def sheet_importance(points, tris, focus=None) -> np.ndarray:
    """Per vertex of a disk: how much finer its rows should be. Bumpy places get more, and places near `focus`, the points where the camera saw a difference."""

    q = points[tris]
    normals = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-30)[:, None]
    fa, fb, _u, _v = face_links([tuple(t) for t in tris.tolist()])
    bend = np.arccos(np.clip((normals[fa] * normals[fb]).sum(axis=1), -1.0, 1.0))
    bent = np.bincount(np.concatenate((fa, fb)), np.tile(bend, 2), len(tris)) / 3.0
    bumpy = np.bincount(tris.ravel(), np.repeat(bent, 3), len(points)) / np.maximum(np.bincount(tris.ravel(), minlength=len(points)), 1)
    importance = 1.0 + SHEET_DETAIL * np.minimum(bumpy / max(float(np.median(bumpy)), 1e-6), 4.0)
    if focus is not None and len(focus):
        hits = np.bincount(_nearest_on_cloud(np.asarray(focus, dtype=np.float64), points)[0], minlength=len(points)).astype(np.float64)
        edges = _unique_edges(tris)
        for _ in range(2):  # a miss says "around here"
            total = hits + np.bincount(edges[:, 0], hits[edges[:, 1]], len(points)) + np.bincount(edges[:, 1], hits[edges[:, 0]], len(points))
            hits = total / (1.0 + np.bincount(edges.ravel(), minlength=len(points)))
        importance *= 1.0 + CAMERA_WEIGHT * np.minimum(hits / max(float(np.percentile(hits, 90)), 1e-9), 1.0)
    return importance


def even_embedding(points, tris, border, circle, importance=None, rounds: int = SHEET_EVEN_ROUNDS, graded: bool = False) -> np.ndarray:
    """A flat map of a disk where equal areas stay about equal, so a grid laid on it comes out even on the surface.

    A plain Tutte map squeezes the far end of a dome into the middle. Edge weights are lowered where the map stretches
    (Yoshizawa, Belyaev and Seidel 2004), keeping them symmetric and positive, so the map stays one-to-one. The least stretched map found wins;
    `graded`: stretch is judged against `importance`, so the map that spreads out most evenly against it wins.
    """

    edges = _unique_edges(tris)
    i, j = edges[:, 0], edges[:, 1]
    weights = 1.0 / np.maximum(np.linalg.norm(points[i] - points[j], axis=1), 1e-30)
    q = points[tris]
    area3 = np.maximum(0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1), 1e-30)
    importance = sheet_importance(points, tris) if importance is None else importance
    best, best_stretch, uv = None, np.inf, None
    for k in range(rounds):
        uv = tutte_embedding(len(points), tris, border, circle, points, weights, uv, 1e-7 if k < rounds - 1 else 1e-9)
        s, t = uv[tris][:, :, 0], uv[tris][:, :, 1]
        double = (s[:, 1] - s[:, 0]) * (t[:, 2] - t[:, 0]) - (s[:, 2] - s[:, 0]) * (t[:, 1] - t[:, 0])
        double = np.where(np.abs(double) < 1e-14, 1e-14, double)[:, None]
        ds = (q[:, 0] * (t[:, 1] - t[:, 2])[:, None] + q[:, 1] * (t[:, 2] - t[:, 0])[:, None] + q[:, 2] * (t[:, 0] - t[:, 1])[:, None]) / double
        dt = (q[:, 0] * (s[:, 2] - s[:, 1])[:, None] + q[:, 1] * (s[:, 0] - s[:, 2])[:, None] + q[:, 2] * (s[:, 1] - s[:, 0])[:, None]) / double
        gamma = 0.5 * ((ds * ds).sum(axis=1) + (dt * dt).sum(axis=1))
        stretch = float(np.sqrt((area3 * gamma).sum() / area3.sum()))
        if graded:  # how unevenly the map spreads against what's wanted: 1 when it follows `importance` exactly
            judged = gamma * importance[tris].mean(axis=1) ** 2
            stretch = float(np.sqrt((area3 * judged * judged).sum() / area3.sum())) / max(float((area3 * judged).sum() / area3.sum()), 1e-30)
        if stretch < best_stretch:
            best, best_stretch = uv, stretch
        corner = np.repeat(area3, 3)
        weight_sum = np.bincount(tris.ravel(), corner, len(points))
        vertex = np.sqrt(np.bincount(tris.ravel(), corner * np.repeat(gamma, 3), len(points)) / np.maximum(weight_sum, 1e-30))
        vertex = np.maximum(vertex * importance / np.median(vertex * importance), 1e-3)
        weights = weights / np.sqrt(vertex[i] * vertex[j])
        weights /= float(np.median(weights))
    return best


def long_creases(points, faces, degrees: float = CREASE_DEG, share: float = CREASE_LENGTH) -> np.ndarray:
    """Points along the long creases of a part (eyelids, lips, panel lines): connected sharp edges reaching `share` of its size. Short ones are scan noise."""

    points = np.asarray(points, dtype=np.float64)
    normals = face_frames(points, faces)[0]
    fa, fb, u, v = face_links(faces)
    sharp = (normals[fa] * normals[fb]).sum(axis=1) <= np.cos(np.radians(degrees))
    if not sharp.any():
        return np.zeros((0, 3))
    a, b = u[sharp], v[sharp]
    line = _labels(len(points), a, b)[a]
    lengths = np.linalg.norm(points[a] - points[b], axis=1)
    _values, which = np.unique(line, return_inverse=True)
    total = np.bincount(which.reshape(-1), lengths)
    keep = total[which.reshape(-1)] >= share * float(np.ptp(points, axis=0).max())
    return np.vstack((points[a[keep]], 0.5 * (points[a[keep]] + points[b[keep]]))) if keep.any() else np.zeros((0, 3))


def snap_to_creases(xyz, quads, pinned, creases, edge: float):
    """Move sheet vertices close to a crease onto it, so lids and lips stay cut into the rows. A vertex stays if that would spoil a quad."""

    if not len(creases):
        return xyz
    free = np.flatnonzero(~pinned)
    index, dist = _nearest_on_cloud(xyz[free], creases)
    move = dist < CREASE_REACH * edge
    moved = xyz.copy()
    moved[free[move]] = creases[index[move]]
    faces = np.asarray([f for f in quads if len(f) == 4], dtype=np.int64).reshape(-1, 4)
    before, after = quad_quality(xyz[faces]), quad_quality(moved[faces])
    for _ in range(8):
        bad = (after < 0.1) & (after < before)
        if not bad.any():
            break
        moved[faces[bad].ravel()] = xyz[faces[bad].ravel()]
        after = quad_quality(moved[faces])
    return moved


def _ring_plan(uv, tris, points, edge: float, seam_count: int, importance):
    """How rows should run inside a flattened disk: (radius of each row, vertices on it). Rows are `edge` apart on the surface and have quads about `edge` long.

    Lengths count `importance` times, so rows bunch up where detail is, with the budget kept by `edge` growing to match.
    A row keeps its count until the surface asks for clearly more or fewer, so most rows run clean all the way round.
    """

    locator = _Locator(uv, tris)
    angles = np.linspace(0.0, 2.0 * np.pi, RING_SAMPLES, endpoint=False)
    radii = np.linspace(1.0, 0.02, RING_LEVELS)
    flat = np.stack((np.outer(radii, np.cos(angles)).ravel(), np.outer(radii, np.sin(angles)).ravel()), axis=1)
    tri, weights = locator.locate(flat)
    rings = np.einsum("ij,ijk->ik", weights, points[tris[tri]]).reshape(len(radii), len(angles), 3)
    weight = np.einsum("ij,ij->i", weights, importance[tris[tri]]).reshape(len(radii), len(angles))
    corners = points[tris]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    edge = edge * np.sqrt(float((area * (importance[tris] ** 2).mean(axis=1)).sum() / max(float(area.sum()), 1e-30)))
    around = (np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2) * weight).sum(axis=1)
    inwards = np.concatenate(([0.0], np.cumsum((np.linalg.norm(rings[1:] - rings[:-1], axis=2) * 0.5 * (weight[1:] + weight[:-1])).mean(axis=1))))
    rows = int(inwards[-1] / max(edge, 1e-30))
    out_radii, counts = [], []
    current = seam_count
    for k in range(1, rows + 1):
        radius = float(np.interp(k * edge, inwards, radii))
        wanted = float(np.interp(k * edge, inwards, around)) / max(edge, 1e-30)
        if abs(wanted - current) > RING_CHANGE * current:
            current = int(np.clip(wanted, current / SHEET_RATIO, current * SHEET_RATIO))
            current = max(8, current - current % 2)
        if radius < 0.03 or (current <= 2.0 * RING_GRID and k > 1 and wanted < current):
            break
        out_radii.append(radius)
        counts.append(current)
    if not counts:  # too small for a row: one row just inside the seam, and the grid
        out_radii, counts = [0.7], [max(8, seam_count)]
    counts[-1] = max(8, 4 * max(2, int(round(counts[-1] / 4.0))))
    if len(counts) > 1 and (counts[-2] - counts[-1]) % 2:
        counts[-1] += 2
    return out_radii, counts


def _sheet(co, faces, comp, edge, project, focus=None, creases=None):
    """Rows round a disk with a small grid at the far end, the even sheet an animator lays by hand: (points, quads, seam loop) or None.

    Four poles sit where the rows meet the grid, and a row gains or loses vertices through smoothgrid's strips only where the surface widens or narrows.
    """

    loops, pinched = boundary_loops(faces, comp)
    if smoothgrid is None or pinched or len(loops) != 1 or len(loops[0]) % 2 or len(loops[0]) < 8:
        return None
    vertex_ids, tris, _source, _uv = _triangulate_component(faces, comp)
    points = co[vertex_ids]
    loop = np.asarray(loops[0], dtype=np.int64)
    border = np.searchsorted(vertex_ids, loop)
    loop_xyz = points[border]
    count = len(border)
    circle = circle_boundary(loop_xyz)
    importance = sheet_importance(points, tris, focus)
    uv = even_embedding(points, tris, border, circle, importance)
    ring_radii, ring_counts = _ring_plan(uv, tris, points, edge, count, importance)
    counts = [count] + ring_counts
    rows = len(ring_counts)
    table = [np.arange(count)]
    phases = [_arc_parameters(loop_xyz)]
    at = count
    new_uv = []
    for r in range(rows):
        angle = 2.0 * np.pi * np.arange(counts[r + 1]) / counts[r + 1]
        new_uv.append(ring_radii[r] * np.stack((np.cos(angle), np.sin(angle)), axis=1))
        table.append(at + np.arange(counts[r + 1]))
        phases.append(np.arange(counts[r + 1]) / counts[r + 1])
        at += counts[r + 1]
    quads, middles = [], []
    for r in range(rows):
        if counts[r] >= counts[r + 1]:
            strip, added = smoothgrid._strip(table[r], table[r + 1], at + len(middles), phases[r], phases[r + 1])
        else:  # the row inside has more vertices: the same strip seen from inside, wound the other way
            strip, added = smoothgrid._strip(table[r + 1], table[r], at + len(middles), phases[r + 1], phases[r])
            strip = [q[::-1] for q in strip]
        quads += strip
        middles += added
    if middles:
        known = np.concatenate([circle] + new_uv)
        pairs = np.asarray(middles, dtype=np.int64)
        new_uv = new_uv + [0.5 * (known[pairs[:, 0]] + known[pairs[:, 1]])]
        at += len(middles)
    first = counts[-1] // 4
    nodes, ids = coons_grid(new_uv[rows - 1], (0, first, 2 * first, 3 * first))
    free = ids < 0
    ids[~free] = table[-1][ids[~free]]
    ids[free] = at + np.arange(int(free.sum()))
    new_uv.append(nodes[free])
    for i in range(ids.shape[0] - 1):
        for j in range(ids.shape[1] - 1):
            quads.append((int(ids[i, j]), int(ids[i + 1, j]), int(ids[i + 1, j + 1]), int(ids[i, j + 1])))
    new_uv = np.concatenate(new_uv)
    tri, weights = _Locator(uv, tris).locate(new_uv)
    xyz = np.vstack((loop_xyz, project(np.einsum("ij,ijk->ik", weights, points[tris[tri]]))))
    pinned = np.zeros(len(xyz), dtype=bool)
    pinned[:count] = True
    settled = fit_to_surface(xyz, quads, pinned, project, iterations=SHEET_RELAX, guard=False)
    if (quad_quality(settled[np.asarray(quads, dtype=np.int64)]) <= 0.0).any():  # the repair is slow, so only when something folded
        settled = fit_to_surface(settled, quads, pinned, project, iterations=1)
    if creases is not None:
        settled = snap_to_creases(settled, quads, pinned, creases, edge)
    return settled, quads, loop


def fill_part(co, faces, ids, goal: str, edge: float, project=None, topology=None, cancelled=None, passes: int = 3, focus=None, creases=None):
    """Rebuild a part of the result on its own seams. Returns (points, faces, warnings); seam vertices stay exactly where they were.

    Animation tries a row-and-grid sheet and a flow fill on each disk and keeps the better topology score. Subdivision is the flow fill.
    """

    co = np.asarray(co, dtype=np.float64)
    mask = np.zeros(len(faces), dtype=bool)
    mask[ids] = True
    comps, warnings = prepare_regions(co, faces, mask, min_island=1, max_hole=0, smooth=0, split_rings=True, frozen=~mask, topology=topology)
    done = np.zeros(len(faces), dtype=bool)
    all_points, out_faces = [co], []
    offset = len(co)
    for comp in comps:
        if cancelled is not None and cancelled():
            raise ValueError("cancelled")
        options = []
        if goal == "ANIMATION":
            grid = _sheet(co, faces, comp, edge, project or (lambda p: p), focus, creases)
            if grid is not None:
                xyz, quads, loop = grid
                new = xyz[len(loop) :]
                remap = np.concatenate((loop, len(co) + np.arange(len(new))))
                made = [tuple(int(remap[v]) for v in q) for q in quads]
                options.append((topology_score(*_local_mesh(np.vstack((co, new)), made)) or 0.0, new, made))
        good = options and options[0][0] >= SHEET_GOOD
        result = None if good else remesh_region(co, faces, comp, target_length=edge, strategy="FLOW", falloff=2.5 * edge, max_faces=40_000, cancelled=cancelled)
        if good:
            pass
        elif result.ok:
            pts = result.points
            if project is not None and passes > 0 and len(pts):
                seam = sorted({v for face in result.faces for v in face if v < result.base})
                local = {v: k for k, v in enumerate(seam)}
                both = np.vstack((co[seam], pts))
                plain = [tuple(local[v] if v < result.base else len(seam) + v - result.base for v in face) for face in result.faces]
                pts = fit_to_surface(both, plain, np.arange(len(both)) < len(seam), project, passes, 0.5)[len(seam) :]
            options.append((topology_score(*_local_mesh(np.vstack((co, pts)), result.faces)) or 0.0, pts, result.faces))
        elif not options:
            warnings.append(f"A piece of {len(comp)} faces stayed as it was: {result.message}")
        if options:
            _score, new, made = max(options, key=lambda row: row[0])
            all_points.append(new)
            out_faces += [tuple(v if v < len(co) else v + offset - len(co) for v in face) for face in made]
            offset += len(new)
            done[comp] = True
    out_faces += [faces[i] for i in np.flatnonzero(mask & ~done).tolist()]
    points, final = _local_mesh(np.vstack(all_points), out_faces)
    return points, final, warnings


def _bridge(points, field_loop, seam_ids, next_id, faces=()):
    """All quads between a loop of the field's mesh and a seam, both running the part's way round. One triangle if their counts differ by an odd number. Returns (faces, new vertices as pairs to average)."""

    start = int(np.argmin(np.linalg.norm(points[seam_ids] - points[field_loop[0]], axis=1)))
    seam = np.roll(seam_ids, -start)
    if len(field_loop) >= len(seam):
        first, second, flip = np.asarray(field_loop), seam, True  # strips run from the longer row to the shorter, seen from the outside
    else:
        first, second, flip = seam, np.asarray(field_loop), False
    extra_face = []
    if (len(first) - len(second)) % 2:
        k = len(first) // 2
        extra_face = [(int(first[k - 1]), int(first[k]), int(first[k + 1]))]
        first = np.delete(first, k)
    if len(first) > 3 * len(second):
        raise ValueError(f"the seam and the part differ too much in density for one row to join them: {len(first)} and {len(second)} vertices")
    strip, middles = smoothgrid._strip(first, second, next_id, _arc(points[first]), _arc(points[second]))
    faces = strip + extra_face
    return ([tuple(f[::-1]) for f in faces] if flip else [tuple(f) for f in faces]), middles


def _crowded_edges(faces) -> int:
    _face, a, b = _half_edges(faces)
    uses = np.unique(np.minimum(a, b) * (int(max(a.max(), b.max())) + 1) + np.maximum(a, b), return_counts=True)[1]
    return int((uses > 2).sum())


def _peel(faces, count: int, wanted: int):
    """Take the field mesh's rough last row off until what's left has one clean border per seam: (faces, border loops). Stray islands and corners that touch go too."""

    loops, pinched = boundary_loops(faces, range(len(faces)))
    if len(loops) == wanted and not pinched and len(mask_components(faces, np.ones(len(faces), dtype=bool))) == 1:
        return faces, sorted(loops, key=len, reverse=True)  # clean as it is: a small hole's border would only break up
    for _ in range(6):
        face_of, a, b = _half_edges(faces)
        _keys, inverse, uses = np.unique(np.minimum(a, b) * count + np.maximum(a, b), return_inverse=True, return_counts=True)
        single = uses[inverse.reshape(-1)] == 1
        rim = np.zeros(count, dtype=bool)
        rim[a[single]] = True
        rim[b[single]] = True
        faces = [f for f in faces if not any(rim[v] for v in f)]
        if not faces:
            break
        for _tidy in range(4):
            pieces = mask_components(faces, np.ones(len(faces), dtype=bool))
            if len(pieces) > wanted:  # the biggest are the part, the rest crumbs
                faces = [faces[i] for piece in pieces[:wanted] for i in piece.tolist()]
            loops, pinched = boundary_loops(faces, range(len(faces)))
            if not pinched:
                break
            touching = set(pinched)
            faces = [f for f in faces if not touching.intersection(f)]
        else:
            continue
        if len(loops) >= wanted:  # the longest are the border; any others are holes for the caller to fill
            return faces, sorted(loops, key=len, reverse=True)
    raise ValueError(f"the rows' border does not match the {wanted} seam(s)")


def _drop_crowded(faces) -> list:
    """Faces on an edge shared by more than two go: the mesh is only sure of what it joined cleanly. The hole they leave is filled later."""

    face_of, a, b = _half_edges(faces)
    keys, inverse, uses = np.unique(np.minimum(a, b) * (int(max(a.max(), b.max())) + 1) + np.maximum(a, b), return_inverse=True, return_counts=True)
    bad = uses[inverse.reshape(-1)] > 2
    if not bad.any():
        return faces
    gone = np.zeros(len(faces), dtype=bool)
    gone[face_of[bad]] = True
    return [f for f, g in zip(faces, gone.tolist()) if not g]


def _fill_holes(co, faces, holes):
    """Quads over each hole, or a fan round its middle where the count is odd. Returns (points, faces)."""

    for loop in holes:
        done = None
        if len(loop) % 2 == 0 and len(loop) >= 4:
            made = fill_loop(co, loop[::-1])
            if made.ok:
                co = np.vstack((co, made.points)) if len(made.points) else co
                done = list(made.faces)
        if done is None:
            hub = len(co)
            co = np.vstack((co, co[loop].mean(axis=0, keepdims=True)))
            done = [(b, a, hub) for a, b in zip(loop, loop[1:] + loop[:1])]
        faces = list(faces) + done
    return co, faces


def field_on_seams(points, polys, seams, target: float, project=None, lines=None, settle=None, mesher=None, bridge=None):
    """Rows from the field mesher (or `mesher`, called the same way), joined to the seams (by `_bridge`, or `bridge`): its last row comes off and one row of quads ties what's left to the seam's own vertices. Returns (points, faces). Raises ValueError where it can't."""

    if fieldmesh is None or smoothgrid is None:
        raise ValueError("no field mesher")
    co, faces = (mesher or fieldmesh.field_quads)(np.asarray(points, dtype=np.float64), polys, max(target, fieldmesh.SMALLEST_TARGET), turn=FIELD_TURN, lines=lines)
    co = np.asarray(co, dtype=np.float64)
    faces = _drop_crowded(faces)
    if seams:
        faces, loops = _peel(faces, len(co), len(seams))
        co, faces = _fill_holes(co, faces, loops[len(seams) :])
        loops = loops[: len(seams)]
        all_points = [co]
        offset = len(co)
        seam_at = []
        for seam in seams:
            all_points.append(np.asarray(seam, dtype=np.float64))
            seam_at.append(offset + np.arange(len(seam)))
            offset += len(seam)
        known = np.vstack(all_points)
        left = list(range(len(loops)))
        pieces = list(faces)
        new_points = []
        for ids, seam in zip(seam_at, seams):
            k = min(left, key=lambda i: float(_nearest_on_cloud(co[loops[i]], np.asarray(seam, dtype=np.float64))[1].mean()))
            left.remove(k)
            made, middles = (bridge or _bridge)(known, loops[k], ids, offset + len(new_points), faces)
            pieces += made
            new_points += [0.5 * (known[x] + known[y]) for x, y in middles]
        co = np.vstack([known] + ([np.asarray(new_points)] if new_points else []))
        faces = pieces
        pinned_ids = np.concatenate(seam_at)
    else:
        loops, _pinched = boundary_loops(faces, range(len(faces)))
        co, faces = _fill_holes(co, faces, loops)
        pinned_ids = np.zeros(0, dtype=np.int64)
    if any(len(f) != 4 for f in faces):
        mesh = MeshData(co, faces, ["0"] * len(faces))
        try:
            closed = parity_path_quad_closure(mesh, allow_invalid=True)
            co, faces = np.asarray(closed.vertices, dtype=np.float64), [tuple(f) for f in closed.faces]
        except ValueError:  # the certificate wants every quad flat and convex first: a handful of triangles stay
            faces = fieldmesh.pair_by_paths(co, faces, 4000)
    pinned = np.zeros(len(co), dtype=bool)
    pinned[pinned_ids] = True
    co = fit_to_surface(co, faces, pinned, project, 2, 0.5)
    if settle is not None:  # drawn lines: edges of the result are laid along them
        co = settle(co, faces, pinned)
    if seams and open_edges(faces) != sum(len(s) for s in seams):
        raise ValueError("the join left a gap")
    if _crowded_edges(faces):
        raise ValueError(f"{_crowded_edges(faces)} edges have more than two faces")
    return _local_mesh(co, faces)


def _around_loop(stroke, spacing: float) -> np.ndarray:
    """A closed polyline at even steps."""

    stroke = np.asarray(stroke, dtype=np.float64)
    if np.linalg.norm(stroke[0] - stroke[-1]) > 1e-12:
        stroke = np.vstack((stroke, stroke[:1]))
    steps = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    run = np.concatenate(([0.0], np.cumsum(steps)))
    count = max(RING_LEAST, int(round(run[-1] / max(spacing, 1e-30))))
    at = np.linspace(0.0, run[-1], count, endpoint=False)
    return np.stack([np.interp(at, run, stroke[:, k]) for k in range(3)], axis=1)


def _ring_step(ring, normals_at, sign, step, on_side):
    """The ring moved `step` sideways along the surface, as a person drags a loop, kept even and on that side."""

    along = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    sideways = np.cross(normals_at(ring), along)
    sideways /= np.maximum(np.linalg.norm(sideways, axis=1, keepdims=True), 1e-30)
    out = on_side(ring + sign * step * sideways)
    for _ in range(RING_EVEN):
        out = on_side(out + 0.5 * (0.5 * (np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)) - out))
    return out


def _ring_band(pts, tris, stroke, cell: float, rows: int):
    """Rows of quads round a closed line: its own loop and `rows` each side, all with the same count, so every one is a true edge loop.

    Returns (points as (rows, count, 3), per fine point its side 0 or 1, per fine point its distance from the line, rows on each side). Raises ValueError where the line doesn't part the surface in two.
    """

    a, b, _edge_of, _uses = fieldmesh._edges(tris, len(pts))
    length = np.linalg.norm(pts[a] - pts[b], axis=1)
    normals = fieldmesh._normals_areas(pts, tris)[2]
    samples = _around_loop(stroke, 0.2 * cell)
    no_facing = np.zeros_like(samples)
    seeds = np.unique(fieldmesh.nearest_points(pts, samples, cell, normals, no_facing))
    distance = fieldmesh.graph_reach(len(pts), a, b, length, seeds)[1]
    apart = distance > RING_CLEAR * cell
    keep = apart[a] & apart[b]
    labels = _labels(len(pts), a[keep], b[keep])
    counts = np.bincount(labels[apart], minlength=len(pts))
    two = np.argsort(counts)[-2:]
    if counts[two[0]] < RING_LEAST:
        raise ValueError("A drawn loop has to go all the way round: it doesn't part this surface in two.")
    known = np.flatnonzero((labels == two[0]) | (labels == two[1]))
    owner = fieldmesh.graph_reach(len(pts), a, b, length, known)[0]
    side = (labels[known] == two[1]).astype(np.int64)[owner]
    reach = [float(distance[side == k].max()) for k in (0, 1)]
    step = min(cell, min(reach) / RING_LEAST_ROOM)
    ring = _around_loop(stroke, step)
    if len(ring) % 2:  # all quads on a side can only meet an even border
        ring = _around_loop(stroke, step * len(ring) / (len(ring) + 1.0))
    each = [max(1, min(rows, int(reach[k] / step) - 1)) for k in (0, 1)]

    def nearest(ids):
        return lambda asked: fieldmesh.nearest_points(pts[ids], asked, step, normals[ids], np.zeros_like(asked))

    def on(ids):
        finder = nearest(ids)

        def onto(asked):  # onto the tangent plane there: the nearest point of the split copy alone makes a loop wobble by its edge length
            found = ids[finder(asked)]
            return asked - normals[found] * ((asked - pts[found]) * normals[found]).sum(axis=1, keepdims=True)

        return onto

    everywhere = np.arange(len(pts))
    ring = on(everywhere)(ring)
    normals_at = lambda asked: normals[nearest(everywhere)(asked)]  # noqa: E731
    sign = 1.0  # which way sideways is side 0
    along = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
    trial = nearest(everywhere)(ring + 0.5 * step * np.cross(normals_at(ring), along) / np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-30))
    if side[trial].mean() > 0.5:
        sign = -1.0
    chains = {0: [], 1: []}
    for k, way in ((0, sign), (1, -sign)):
        ids = np.flatnonzero(side == k)
        now = ring
        for _ in range(each[k]):
            now = _ring_step(now, normals_at, way, step, on(ids))
            chains[k].append(now)
    all_rows = np.stack(chains[1][::-1] + [ring] + chains[0])
    return all_rows, side, distance, each, step


def _band_quads(rows: np.ndarray, normals_at) -> list:
    """The quads between rows, facing as the surface does. The first and last rows then run so a neighbour's seam reads them forward or back: see the caller."""

    count = rows.shape[1]
    quads = []
    for r in range(rows.shape[0] - 1):
        for i in range(count):
            j = (i + 1) % count
            quads.append((r * count + i, r * count + j, (r + 1) * count + j, (r + 1) * count + i))
    flat = rows.reshape(-1, 3)
    corners = np.asarray(quads, dtype=np.int64)
    facing = np.cross(flat[corners[:, 2]] - flat[corners[:, 0]], flat[corners[:, 3]] - flat[corners[:, 1]])
    flip = float((facing * normals_at(flat[corners].mean(axis=1))).sum()) < 0.0
    return [q[::-1] for q in quads] if flip else quads, flip


def _cap_disk(seam, points, normals, step: float):
    """What's inside a small drawn loop, too small for rows of its own: the loop drawn in on itself, with the poles at the middle."""

    seam = np.asarray(seam, dtype=np.float64)
    middle = seam.mean(axis=0)
    count = len(seam)
    many = max(1, int(float(np.linalg.norm(seam - middle, axis=1).mean()) / step))
    rows = [seam]
    for k in range(1, many + 1):
        pulled = seam + (middle - seam) * (k / (many + 1.0))
        found = fieldmesh.nearest_points(points, pulled, step, normals, np.zeros_like(pulled))
        rows.append(pulled - normals[found] * ((pulled - points[found]) * normals[found]).sum(axis=1, keepdims=True))
    co = np.vstack(rows)
    faces = [(r * count + i, r * count + (i + 1) % count, (r + 1) * count + (i + 1) % count, (r + 1) * count + i) for r in range(many) for i in range(count)]
    loops = [loop for loop in boundary_loops(faces, range(len(faces)))[0] if min(loop) >= many * count]
    return _fill_holes(co, faces, loops)


def field_with_rings(points, polys, rings, seams, target: float, project=None, lines=None, settle=None, rows: int = RING_ROWS, mesher=None, bridge=None):
    """Rows from the field mesher with each closed line as a true edge loop: Loop Select follows it all the way round.

    Each line gets rows of the same count on both sides, laid first. The field mesher fills what's left and is tied to the
    outermost rows, so its poles stay outside. Returns (points, faces). Raises ValueError where a line can't be done.
    """

    if not rings:
        return field_on_seams(points, polys, seams, target, project, lines, settle, mesher, bridge)
    points = np.asarray(points, dtype=np.float64)
    tris = fieldmesh.triangulate(polys)[0]
    area = float(fieldmesh._normals_areas(points, tris)[1].sum())
    cell = float(np.sqrt(area / max(target, 1.0)))
    pts, tris, _sizes, _carried = fieldmesh.split_long_edges(points, tris, np.full(len(points), cell), RING_SPLIT)
    band, side, distance, each, step = _ring_band(pts, tris, rings[0], cell, rows)
    normals = fieldmesh._normals_areas(pts, tris)[2]
    normals_at = lambda asked: normals[fieldmesh.nearest_points(pts, asked, step, normals, np.zeros_like(asked))]  # noqa: E731
    quads, flipped = _band_quads(band, normals_at)
    all_points, all_faces = [band.reshape(-1, 3)], list(quads)
    offset = len(all_points[0])
    fine_area = fieldmesh._normals_areas(pts, tris)[1]
    left = max(target - len(quads), 0.0)
    total = max(float(fine_area.sum()), 1e-30)
    # Row 0 borders side 1 and the last row side 0. A side's seam runs against the band's own edges on that row.
    for k, row, forward in ((1, band[0], flipped), (0, band[-1], not flipped)):
        keep = (side == k) & (distance > (each[k] + RING_GAP) * step)
        inside = keep[tris].all(axis=1)
        if not inside.any():
            raise ValueError("No room beside a drawn loop.")
        used, flat = np.unique(tris[inside], return_inverse=True)
        here_tris = flat.reshape(-1, 3)
        here = pts[used]
        side_of = lambda p: side[fieldmesh.nearest_points(pts, p[None], step, normals, np.zeros((1, 3)))[0]]  # noqa: E731
        side_rings = [r for r in rings[1:] if side_of(np.asarray(r, dtype=np.float64)[0]) == k]
        side_seams = [s for s in seams if side_of(np.asarray(s, dtype=np.float64)[0]) == k] + [row if forward else row[::-1]]
        share = float(fine_area[inside].sum()) / total
        try:
            made = field_with_rings(here, [tuple(t) for t in here_tris.tolist()], side_rings, side_seams, share * left, project, lines, settle, rows, mesher, bridge)
        except ValueError:
            if side_rings or len(side_seams) != 1:
                raise
            made = _cap_disk(side_seams[0], here, normals[used], step)
        all_points.append(made[0])
        all_faces += [tuple(v + offset for v in f) for f in made[1]]
        offset += len(made[0])
    return weld_border(np.vstack(all_points), all_faces)


def seam_loops(co, faces, ids) -> list[np.ndarray]:
    """A part's open borders in the result, as ordered loops of points. Raises ValueError where it touches itself."""

    loops, pinched = boundary_loops(faces, ids)
    if pinched:
        raise ValueError("the part touches itself at a vertex")
    return [np.asarray(co)[loop] for loop in loops]


def next_in_order(order, current, step: int) -> int | None:
    """The next item to look at, wrapping round. From nothing, the first one going forward and the last going back."""

    if not len(order):
        return None
    if current not in order:
        return order[0] if step > 0 else order[-1]
    return order[(order.index(current) + step) % len(order)]
