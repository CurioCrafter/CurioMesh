# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""How far a lighter mesh is from its source, and from how far away a viewer can see that.

The distance is taken both ways, source to result and result to source, from points spread evenly over each surface (as
Cignoni, Rocchini and Scopigno 1998, "Metro: Measuring Error on Simplified Surfaces"). It becomes pixels with the angle it
fills: an error e seen from d away covers degrees(e / d) x the pixels the headset shows per degree.

What the number leaves out: LEAVES_OUT. Arrays only; the faster core is used when there is one.
"""

from __future__ import annotations

import math

import numpy as np

from .topology import _turbo
from .types import FlatFaces

PIXELS_PER_DEGREE = 25.0  # Meta's figure for Quest 3 at the middle of the lens; the average over the whole view is about 19, so this is the careful one
POINTS = 50_000  # on each surface
WORST = 99.0  # percent: "the worst 1 %" is the distance only 1 % of the surface goes over
LEAVES_OUT = "This counts shape only. Changes in shading and texture can be seen from further away."


def _positive(value, words: str) -> float:
    if not (isinstance(value, (int, float, np.number)) and math.isfinite(value) and value > 0):
        raise ValueError(f"{words} must be a number above 0.")
    return float(value)


def allowed(distance: float, pixels_per_degree: float = PIXELS_PER_DEGREE) -> float:
    """The error that fills one pixel from `distance` away, in the same unit."""
    return math.radians(_positive(distance, "The distance") / _positive(pixels_per_degree, "Pixels per degree"))


def pixels(error: float, distance: float, pixels_per_degree: float = PIXELS_PER_DEGREE) -> float:
    """How many pixels an `error` fills from `distance` away."""
    return error / allowed(distance, pixels_per_degree)


def seen_from(error: float, pixels_per_degree: float = PIXELS_PER_DEGREE) -> float:
    """The distance at which `error` fills one pixel: closer than this it can be seen."""
    return error / allowed(1.0, pixels_per_degree)


def spread(co: np.ndarray, tris: np.ndarray, count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`count` points spread evenly by area: (triangle, weights of its corners (N, 3), point)."""

    corners = co[tris]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    area = area if area.sum() > 0 else np.ones(len(tris))
    rng = np.random.default_rng(seed)
    ends = np.cumsum(area)
    face = np.searchsorted(ends, (np.arange(count) + rng.random(count)) / count * ends[-1], side="right").clip(0, len(tris) - 1)  # one point in each equal share of the area
    r, s = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.stack((1.0 - r, r * (1.0 - s), r * s), axis=1)
    return face, weights, (corners[face] * weights[:, :, None]).sum(axis=1)


def tree(co: np.ndarray, tris: np.ndarray):
    """`nearest(points)` -> (closest points, triangle, distance): the faster core's, Blender's own, or NumPy."""

    faces = FlatFaces(np.arange(0, 3 * len(tris) + 1, 3), tris.reshape(-1))
    fast = _turbo.face_tree(co, faces) if _turbo is not None else None
    if fast is not None:
        return fast
    from .uvkeep import _PolyTree

    return _PolyTree(co, faces)


class Judge:
    """A source mesh, ready to have any number of lighter meshes measured against it."""

    def __init__(self, co: np.ndarray, tris: np.ndarray, points: int = POINTS, seed: int = 0):
        self.points, self.seed = points, seed
        self._tree = tree(co, tris)
        self._probes = spread(co, tris, points, seed)[2]

    def nearest(self, points: np.ndarray) -> np.ndarray:
        """The source triangle nearest to each point."""
        return self._tree.nearest(points)[1]

    def errors(self, co: np.ndarray, tris: np.ndarray) -> dict:
        """{"mean", "worst" (all but 1 % of the surface is nearer), "max"}, each the larger of the two ways, in the points' unit."""

        there = tree(co, tris).nearest(self._probes)[2]
        back = self._tree.nearest(spread(co, tris, self.points, self.seed + 1)[2])[2]
        return {name: max(float(of(there)), float(of(back))) for name, of in (("mean", np.mean), ("worst", lambda d: np.percentile(d, WORST)), ("max", np.max))}


def length_words(metres: float) -> str:
    """'1.4 mm', '3.2 cm', '2.05 m': three digits at most."""
    for unit, size in (("m", 1.0), ("cm", 0.01), ("mm", 0.001)):
        if metres >= size or unit == "mm":
            value = metres / size
            return f"{value:.{0 if value >= 100 else 1 if value >= 10 else 2}f} {unit}"
