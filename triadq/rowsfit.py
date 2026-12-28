# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Fit a finished layout of rows to the source by averaging, instead of putting each corner on its nearest point. Plain NumPy.

Alternates closest points, both ways, with one linear solve: squared distances to the source's planes plus a * |mean of
neighbours - v|^2. The idea of fitting a coarse surface to many samples of a fine one is that of displaced subdivision
surfaces (Lee, Moreton, Hoppe 2000); point-to-plane distances are Chen and Medioni 1992. The layout never changes.
"""

from __future__ import annotations

import numpy as np

from .checks import FaceTree, nearest_steps
from .fit import _crossings, _unit, untangled
from .patch import quad_quality

ROUNDS = 12
STIFF_FIRST, STIFF_LAST = 1.0, 0.06  # weight of the smoothness term against one corner's share of the samples
PER_FACE = 12  # source samples per face of the rows
FACING = 0.2  # a sample whose nearest surface is turned further than this is the far side of a thin wall
TIE = 0.02  # a little point-to-point pull, so corners on a flat area don't drift
HOLD = 6.0  # a face the solve folds gets its corners this much stiffer in the next round
SOLVE_STEPS = 60  # conjugate gradient steps per round; each round starts from the last one's answer, so few are needed
EVEN_OUT, PUT_BACK = 8, 12  # turns of each step that puts right what the fit folded
WIDE_OUT, WIDEN = 24, 6  # the longer way: this many turns, one more ring round the spot every so many
FOLD_COS = np.cos(np.radians(150.0))

_AT = np.array([(u, v) for u in (1 / 6, 0.5, 5 / 6) for v in (1 / 6, 0.5, 5 / 6)])
_SPREAD = np.stack([(1 - _AT[:, 0]) * (1 - _AT[:, 1]), _AT[:, 0] * (1 - _AT[:, 1]), _AT[:, 0] * _AT[:, 1], (1 - _AT[:, 0]) * _AT[:, 1]], axis=1)  # 9 places in a quad, as shares of its corners


def _add(index: np.ndarray, values: np.ndarray, count: int) -> np.ndarray:
    """Sum rows of `values` into `count` rows by `index`."""
    return np.stack([np.bincount(index, values[:, k], count) for k in range(values.shape[1])], axis=1)


def edges(quads: np.ndarray):
    """(edges, faces on each, first face, second face of every shared edge). A triangle is a quad with its last corner twice."""
    pairs = np.sort(np.stack([quads, np.roll(quads, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    face = np.repeat(np.arange(len(quads)), 4)
    real = pairs[:, 0] != pairs[:, 1]
    pairs, face = pairs[real], face[real]
    found, inverse, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    same = np.flatnonzero(np.diff(inverse.reshape(-1)[order]) == 0)
    return found, count, face[order[same]], face[order[same + 1]]


def folded(points: np.ndarray, quads: np.ndarray, links=None) -> np.ndarray:
    """Faces with a corner turned against their own normal, or over 150 degrees from a neighbour's."""
    p = points[quads]
    normal = _unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
    bad = np.zeros(len(quads), dtype=bool)
    for k in range(4):
        bad |= (np.cross(p[:, (k + 1) % 4] - p[:, k], p[:, k - 1] - p[:, k]) * normal).sum(axis=1) < 0.0
    first, second = edges(quads)[2:] if links is None else links
    turned = (normal[first] * normal[second]).sum(axis=1) < FOLD_COS
    bad[first[turned]] = bad[second[turned]] = True
    return bad


def shares(p, a, b, c) -> np.ndarray:
    """Barycentric shares of `p`, already on its triangle, one triangle per point."""
    e0, e1, d = b - a, c - a, p - a
    g00, g01, g11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    h0, h1 = (d * e0).sum(1), (d * e1).sum(1)
    det = g00 * g11 - g01**2
    safe = np.where(det > 1e-12 * np.maximum(g00 * g11, 1e-300), det, np.inf)  # a sliver counts as its first corner
    v, w = np.clip((g11 * h0 - g01 * h1) / safe, 0, 1), np.clip((g00 * h1 - g01 * h0) / safe, 0, 1)
    over = np.maximum(v + w, 1.0)
    return np.stack([1 - (v + w) / over, v / over, w / over], axis=1)


def _frames(points, tris):
    cross = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    size = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(size, 1e-30)[:, None], size / 2


def corner_normal(points, tris) -> np.ndarray:
    """Smooth normal per vertex, by area."""
    normal, area = _frames(points, tris)
    return _unit(sum(_add(tris[:, k], normal * area[:, None], len(points)) for k in range(3)))


def _solve(apply, x, right, scale, steps: int):
    """Generator, a slice every few steps: conjugate gradients with a diagonal preconditioner, starting from `x`."""
    r = right - apply(x)
    z = r / scale
    d, rz = z.copy(), float((r * z).sum())
    stop = 1e-12 * float((right * right / scale).sum())
    for step in range(steps):
        if rz <= stop:
            break
        if step % 8 == 7:
            yield
        ad = apply(d)
        bend = float((d * ad).sum())
        if bend <= 0.0:
            break
        x = x + (rz / bend) * d
        r = r - (rz / bend) * ad
        z = r / scale
        rz, old = float((r * z).sum()), rz
        d = z + (rz / old) * d
    return x


def tangled(points, quads, links, known=None):
    """(faces folded, bent across a diagonal or, past the `known` ones, crossing another; the crossings)."""
    crossing = _crossings(points, quads)
    bad = folded(points, quads, links) | ((quads[:, 2] != quads[:, 3]) & (quad_quality(points[quads]) <= 0.0))
    if known is not None:
        new = crossing[~np.isin(crossing, known)]
        bad[new // len(quads)] = bad[new % len(quads)] = True
    return bad, crossing


def mended(before, after, quads, edge, free, links, turns: int = EVEN_OUT, widen: int = EVEN_OUT):
    """Generator, a slice per turn: `after` with only the faces the fit tangled put right: their corners evened out with their neighbours, one more ring
    round them every `widen` turns, then, where that is not enough, put back to `before` together with a ring around them
    that widens until nothing new is tangled."""
    x = after.copy()
    was, known = tangled(before, quads, links)
    i, j = np.concatenate([edge, edge[:, ::-1]]).T
    degree = np.maximum(np.bincount(i, minlength=len(x)), 1)[:, None]
    for turn in range(turns + PUT_BACK):
        yield
        bad = tangled(x, quads, links, known)[0] & ~was
        if not bad.any():
            break
        near = np.zeros(len(x), dtype=bool)
        near[quads[bad]] = True
        for _ in range(turn // widen if turn < turns else (turn - turns) // 2):
            near[quads[near[quads].any(axis=1)]] = True
        if turn < turns:
            near &= free
            x[near] = (_add(i, x[j], len(x)) / degree)[near]
        else:
            x[near] = before[near]
    return x


def fit_row_steps(points, faces, source, tris, tree_of=lambda points, tris: FaceTree(points, tris.tolist()), rounds: int = ROUNDS):
    """Generator: (points, note) of quads and triangles `faces`, fitted to the source triangles. The note is empty when the fit was used.

    `tree_of(points, triangles)` gives something with `nearest(queries) -> (closest points, triangle, distance)`. Corners on
    an open border stay where they are, so seams with a mirrored half or with the rest of a mesh still meet. The result
    never has more folded faces than what came in: if it would, the points come back as they were and the note says why.
    """
    before = np.asarray(points, dtype=np.float64)
    source, tris = np.asarray(source, dtype=np.float64), np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if not len(faces) or not len(tris):
        return before, "there was nothing to fit"
    if any(len(f) not in (3, 4) for f in faces):
        return before, "it has faces with more than four sides"
    quads = np.asarray([(*f, f[-1]) if len(f) == 3 else tuple(f) for f in faces], dtype=np.int64)
    count = len(before)
    edge, uses, first, second = edges(quads)
    rim = np.zeros(count, dtype=bool)
    rim[edge[uses != 2]] = True
    free = np.zeros(count, dtype=bool)
    free[quads] = True
    free &= ~rim
    if not free.any():
        return before, "every corner is on an open border"
    i, j = np.concatenate([edge, edge[:, ::-1]]).T
    degree = np.maximum(np.bincount(i, minlength=count), 1)[:, None]

    normal, area = _frames(source, tris)
    tris, normal, area = tris[area > 0.0], normal[area > 0.0], area[area > 0.0]
    if not len(tris):
        return before, "the source has no area"
    smooth = corner_normal(source, tris)
    random = np.random.default_rng(1)
    samples = PER_FACE * len(quads)
    pick = np.searchsorted(np.cumsum(area) / area.sum(), (np.arange(samples) + random.random(samples)) / samples).clip(0, len(tris) - 1)
    u, v = random.random((2, samples))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    share = np.stack([1 - u - v, u, v], axis=1)[:, :, None]
    cloud = (source[tris[pick]] * share).sum(axis=1)
    cloud_normal = _unit((smooth[tris[pick]] * share).sum(axis=1))
    tree = tree_of(source, tris)
    halves = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    owner = np.tile(np.arange(len(quads)), 2)
    corner_of = np.repeat([[0, 1, 2], [0, 2, 3]], len(quads), axis=0)
    solid = halves[:, 1] != halves[:, 2]  # the second half of a triangle is empty
    halves, owner, corner_of = halves[solid], owner[solid], corner_of[solid]
    spread, face_of = np.tile(_SPREAD, (len(quads), 1)), np.repeat(np.arange(len(quads)), 9)
    held, x = np.ones(count), before.copy()

    for turn in range(rounds):
        yield
        stiff = STIFF_FIRST * (STIFF_LAST / STIFF_FIRST) ** (turn / max(rounds - 1, 1)) * held
        p = x[quads]
        own = _unit(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]))
        # From places on the rows to the source.
        place = (p[face_of] * spread[:, :, None]).sum(axis=1)
        at, hit, _away = yield from nearest_steps(tree, place)
        near = _unit((smooth[tris[hit]] * shares(at, *(source[tris[hit, k]] for k in range(3)))[:, :, None]).sum(axis=1))
        ok = np.isfinite(at).all(axis=1) & ((normal[hit] * own[face_of]).sum(axis=1) > FACING)
        # From places on the source to the rows.
        on, half, _away = yield from nearest_steps(tree_of(x, halves), cloud)
        yield
        ok_cloud = np.isfinite(on).all(axis=1) & ((_frames(x, halves[half])[0] * cloud_normal).sum(axis=1) > FACING)
        part = np.zeros((samples, 4))
        np.put_along_axis(part, corner_of[half], shares(on, *(x[halves[half, k]] for k in range(3))), axis=1)
        w = np.concatenate([np.full(int(ok.sum()), 0.5 * count / len(place)), np.full(int(ok_cloud.sum()), 0.5 * count / samples)])
        if not len(w):
            return before, "it lies too far from the source"
        f = np.concatenate([face_of[ok], owner[half[ok_cloud]]])
        c = np.concatenate([spread[ok], part[ok_cloud]])
        n = np.concatenate([near[ok], cloud_normal[ok_cloud]])
        to = np.concatenate([at[ok], cloud[ok_cloud]])
        # Per face, one 12 x 12 matrix of its four corners: the solve then touches faces, not samples.
        planes = (c[:, :, None] * n[:, None, :]).reshape(-1, 12)
        a_part, b_part = np.triu_indices(12)
        packed = _add(f, w[:, None] * planes[:, a_part] * planes[:, b_part], len(quads))
        yield
        block = np.zeros((len(quads), 12, 12))
        block[:, a_part, b_part] = packed
        block[:, b_part, a_part] = packed
        a4, b4 = np.triu_indices(4)
        pull = _add(f, TIE * w[:, None] * c[:, a4] * c[:, b4], len(quads))
        for k in range(3):
            block[:, a4 * 3 + k, b4 * 3 + k] += pull
            off = a4 != b4
            block[:, b4[off] * 3 + k, a4[off] * 3 + k] += pull[:, off]
        load = _add(f, w[:, None] * planes * (n * to).sum(axis=1)[:, None] + TIE * w[:, None] * (c[:, :, None] * to[:, None, :]).reshape(-1, 12), len(quads))
        gather = quads.reshape(-1)

        def apply(y, block=block, stiff=stiff):
            y = np.where(free[:, None], y, 0.0)
            out = _add(gather, np.einsum("fij,fj->fi", block, y[quads].reshape(-1, 12)).reshape(-1, 3), count)
            lean = stiff[:, None] * (_add(i, y[j], count) / degree - y) * inside
            out += _add(j, (lean / degree)[i], count) - lean
            return np.where(free[:, None], out, 0.0)

        inside = free[:, None]  # smoothness is asked of free corners only; held ones still count as their neighbours
        fixed = np.where(free[:, None], 0.0, x)
        right = _add(gather, (load - np.einsum("fij,fj->fi", block, fixed[quads].reshape(-1, 12))).reshape(-1, 3), count)
        lean = stiff[:, None] * (_add(i, fixed[j], count) / degree) * inside
        right -= _add(j, (lean / degree)[i], count) - lean
        right = np.where(free[:, None], right, 0.0)
        scale = _add(gather, np.einsum("fii->fi", block).reshape(-1, 3), count) + (stiff + np.bincount(j, (stiff[:, None] / degree**2)[i, 0], count))[:, None] + 1e-12
        x = np.where(free[:, None], (yield from _solve(apply, np.where(free[:, None], x, 0.0), right, scale, SOLVE_STEPS)), x)
        if not np.isfinite(x).all():
            return before, "the solve broke down"
        held[np.unique(quads[folded(x, quads, (first, second))])] *= HOLD
    links = first, second
    real = np.asarray([len(set(q)) == 4 for q in quads.tolist()])
    back = untangled(before, x, quads[real]) if real.any() else x
    was, best, least, more = int(folded(before, quads, links).sum()), None, np.inf, None
    # Three ways to put right what the fit tangled. None is best on every shape: going back to the laid rows leaves a step
    # where those were far off, evening out rounds small features off. The one that ends closest to the source stays.
    for start, turns, widen in ((back, EVEN_OUT, EVEN_OUT), (x, EVEN_OUT, EVEN_OUT), (x, WIDE_OUT, WIDEN)):
        yield
        made = yield from mended(before, start, quads, edge, free, links, turns, widen)
        extra = int(folded(made, quads, links).sum()) - was
        if extra > 0:
            more = extra if more is None else min(more, extra)
            continue
        away = float((np.asarray((yield from nearest_steps(tree_of(made, halves), cloud))[2]) ** 2).mean())
        if away < least:
            best, least = made, away
    if best is None:
        return before, f"it folded {more} more faces"
    return best, ""
