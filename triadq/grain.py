# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""The grain of a scan: how much of its finest bump is measuring noise, and the surface with only that taken off.

Noise differs from shape in one way that needs no size limit: a noisy vertex says nothing about its neighbours. On a
smooth surface, a ridge or a crease, a vertex that stands out from the mean of its neighbours has neighbours that stand
out the same way; with noise they stand out the other way. `noise_level` reads the noise height per vertex from that,
and it is zero on a clean model however fine its detail is.

`shape` then smooths each vertex as far as the noise there explains the change and no further: of a ladder of levels it
takes the smoothest one that still agrees with every finer one within the noise (Lepski 1990, "On a problem of adaptive
estimation in Gaussian white noise"). At a ridge or a crack the levels disagree by more than the noise, so it stays.
The smoothing is umbrella smoothing made unbiased by Tukey's twicing (Tukey 1977, "Exploratory Data Analysis"). Reading
the noise from neighbours that disagree, and its use on a mesh to be reduced, is our own.
"""

from __future__ import annotations

import numpy as np

ROUNDS = (1, 2, 4, 8, 16, 32)  # smoothing rounds of each level of the ladder
AREA_ROUNDS = 12  # the noise is read over about this many rounds of neighbours (a disk some seven edges across)
COHERENT = 1.0 / 3.0  # of shape: how much a vertex's bump is shared by its neighbours, at the least (a crease one edge wide)
NOISY_SHARE = 0.5  # a mesh is a grainy scan when at least this share of its vertices show noise at all: clean models stay under 0.3
SMALLEST = 1e-3  # of the length of an edge: noise below this is only the rounding of the coordinates
FEWEST = 2000  # vertices: a smaller mesh has no fine bumps to tell from its shape
AGREES = 1.5  # two levels agree while they differ by at most this many times what the noise explains, over an area...
AGREES_AT = 3.0  # ...and at the vertex itself
CREASE = 0.95  # where the normals round a vertex average to less than this once lightly smoothed (two sides about 36 degrees apart), there is a ridge or a crack, and it stays
CREASE_LEVEL = 3  # the level that is looked at on


class _Links:
    """The mean over each vertex's neighbours, for whole arrays."""

    def __init__(self, count: int, tris: np.ndarray):
        a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()
        keys, uses = np.unique(np.minimum(a, b) * count + np.maximum(a, b), return_counts=True)
        low, high = keys // count, keys % count
        self.held = np.zeros(count, dtype=bool)  # on an open edge or one with three faces: such a vertex never moves
        self.held[low[uses != 2]] = True
        self.held[high[uses != 2]] = True
        source, sink = np.concatenate((low, high)), np.concatenate((high, low))
        order = np.argsort(sink, kind="stable")
        self.source = source[order]
        self.count = np.bincount(sink, minlength=count)
        self.some = np.flatnonzero(self.count)
        self.starts = np.concatenate(([0], np.cumsum(self.count)[:-1]))[self.some]
        self.degree = np.maximum(self.count, 1).astype(np.float64)

    def mean(self, values: np.ndarray) -> np.ndarray:
        out = values.copy()  # a vertex with no neighbours keeps its own
        if len(self.some):
            total = np.add.reduceat(values[self.source], self.starts, axis=0)
            out[self.some] = total / (self.degree[self.some] if values.ndim == 1 else self.degree[self.some][:, None])
        return out

    def spread(self, values: np.ndarray, rounds: int) -> np.ndarray:
        for _ in range(rounds):
            values = (values + self.mean(values)) / 2.0
        return values


def vertex_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted unit normals."""

    face = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    out = np.stack([np.bincount(tris.ravel(), weights=np.repeat(face[:, k], 3), minlength=len(points)) for k in range(3)], axis=1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-30)


def _noise(points: np.ndarray, tris: np.ndarray, links: _Links) -> np.ndarray:
    normal = vertex_normals(points, tris)
    bump = ((points - links.mean(points)) * normal).sum(axis=1)
    bump[links.held] = 0.0
    # Plain noise of height s gives bumps of s^2 (1 + 1/d) and, between neighbours with two others in common, s^2 (2/d^2 - 2/d).
    own, shared = 1.0 + 1.0 / links.degree, 2.0 / links.degree**2 - 2.0 / links.degree
    parts = np.stack((bump * bump, bump * links.mean(bump), own, shared), axis=1)
    parts[links.held] = 0.0
    parts = links.spread(parts, AREA_ROUNDS)
    size, together, own, shared = parts.T
    # Shape gives at least COHERENT of its own size between neighbours, so what is left over is noise.
    level = np.sqrt(np.maximum(size - together / COHERENT, 0.0) / np.maximum(own - shared / COHERENT, 1e-30))
    edge = float(np.linalg.norm(points[tris[:, 0]] - points[tris[:, 1]], axis=1).mean())
    return np.where(level > SMALLEST * edge, level, 0.0)


def noise_level(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Height of the noise at each vertex, in the mesh's own units: 0 where the bumps belong together."""

    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    return _noise(points, tris, _Links(len(points), tris))


def shape(points: np.ndarray, tris: np.ndarray, stopped=lambda: False) -> tuple[np.ndarray, np.ndarray] | None:
    """(the points with the grain taken off, noise height per vertex), or None for a mesh that is not a grainy scan."""

    points = np.asarray(points, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(points) < FEWEST or not len(tris):
        return None
    links = _Links(len(points), tris)
    level = _noise(points, tris, links)
    if (level > 0.0).mean() < NOISY_SHARE:
        return None
    # The mesh's own answer to noise of height 1 runs along as a fourth column: what each level leaves of it, on these very triangles.
    start = np.column_stack((points, np.random.default_rng(0).standard_normal(len(points))))
    levels, probes, run, done = [points], [start[:, 3]], start, 0
    for rounds in ROUNDS:
        if stopped():
            return None
        run = links.spread(run, rounds - done)
        done = rounds
        twiced = 2.0 * run - links.spread(run, rounds)
        normal = vertex_normals(twiced[:, :3], tris)
        moved = points + ((twiced[:, :3] - points) * normal).sum(axis=1)[:, None] * normal  # no sliding over the surface
        moved[links.held] = points[links.held]
        levels.append(moved)
        probes.append(twiced[:, 3])
    smooth = np.linalg.norm(links.spread(vertex_normals(levels[CREASE_LEVEL], tris), 2), axis=1) >= CREASE
    pick = np.zeros(len(points), dtype=np.int64)
    for k in range(1, len(levels)):
        if stopped():
            return None
        agrees = smooth & (pick == k - 1)
        normal = vertex_normals(levels[k], tris)
        for j in range(k):
            away = ((levels[k] - levels[j]) * normal).sum(axis=1)
            explained = level * float(np.sqrt(np.mean((probes[k] - probes[j]) ** 2)))
            agrees &= np.abs(away) <= AGREES_AT * explained
            agrees &= links.spread(away * away, 3) <= (AGREES * explained) ** 2
        pick[agrees] = k
    for _ in range(len(levels)):  # neighbours never more than one level apart
        lowest = pick.copy()
        np.minimum.at(lowest, np.repeat(np.arange(len(points)), links.count), pick[links.source] + 1)
        if np.array_equal(lowest, pick):
            break
        pick = lowest
    return np.stack(levels)[pick, np.arange(len(points))], level


__all__ = ["noise_level", "shape", "vertex_normals"]
