# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq.grain import _Links, _noise, shape_steps, vertex_normals  # noqa: E402
from triadq.types import drain  # noqa: E402


def shape(points, tris):
    return drain(shape_steps(points, tris))


def cube(n=40):
    """(points, triangles) of a cube of side 2, `n` squares along each edge."""

    line = np.linspace(-1.0, 1.0, n + 1)
    u, v = (x.ravel() for x in np.meshgrid(line, line, indexing="ij"))
    one = np.ones_like(u)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    a = i * (n + 1) + j
    side = np.vstack((np.stack((a, a + n + 1, a + n + 2), 1), np.stack((a, a + n + 2, a + 1), 1)))
    points = np.vstack([np.stack(p, 1) for p in ((one, u, v), (-one, v, u), (v, one, u), (u, -one, v), (u, v, one), (v, u, -one))])
    tris = np.vstack([side + k * len(u) for k in range(6)])
    _, first, back = np.unique(np.round(points * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return points[first], back.reshape(-1)[tris]


def ball(n=40):
    points, tris = cube(n)
    points = np.tan(points * np.pi / 4.0)
    return points / np.linalg.norm(points, axis=1, keepdims=True), tris


def noisy(points, tris, height, seed=1):
    return points + vertex_normals(points, tris) * np.random.default_rng(seed).normal(0.0, height, len(points))[:, None]


class GrainTests(unittest.TestCase):
    def test_a_clean_mesh_is_left_alone_edges_and_all(self):
        for points, tris in (cube(), ball()):
            self.assertIsNone(shape(points, tris))
            self.assertIsNone(shape(points.astype(np.float32), tris))  # rounding is not noise

    def test_the_noise_height_is_read_right(self):
        points, tris = ball()
        for height in (0.004, 0.012):
            self.assertAlmostEqual(float(np.median(_noise(noisy(points, tris, height), tris, _Links(len(points), tris)))) / height, 1.0, delta=0.15)

    def test_noise_comes_off_and_the_size_stays(self):
        points, tris = ball()
        rough = noisy(points, tris, 0.008)
        smooth, _level = shape(rough, tris)
        before, after = (np.linalg.norm(p, axis=1) for p in (rough, smooth))
        self.assertLess(after.std(), before.std() / 2.0)
        self.assertAlmostEqual(after.mean(), 1.0, delta=0.001)

    def test_a_cubes_edges_stay_sharp(self):
        points, tris = cube()
        rough = noisy(points, tris, 0.008)
        smooth, _level = shape(rough, tris)
        edge = np.sort(np.abs(points), axis=1)[:, 1] > 1.0 - 1e-9
        self.assertLess(np.linalg.norm(smooth - points, axis=1)[edge].mean(), 1.2 * np.linalg.norm(rough - points, axis=1)[edge].mean())

    def test_open_borders_stay_and_odd_input_does_not_crash(self):
        points, tris = ball()
        tris = tris[(points[tris][:, :, 2] > -0.5).all(axis=1)]  # open, with unused points left behind
        rough = noisy(points, tris, 0.008)
        smooth, _level = shape(rough, tris)
        a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()
        keys, uses = np.unique(np.minimum(a, b) * len(points) + np.maximum(a, b), return_counts=True)
        rim = np.unique(np.concatenate((keys[uses == 1] // len(points), keys[uses == 1] % len(points))))
        np.testing.assert_array_equal(smooth[rim], rough[rim])
        self.assertTrue(np.isfinite(smooth).all())
        self.assertIsNone(shape(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)))
        self.assertIsNone(shape(np.zeros((5000, 3)), np.zeros((9000, 3), dtype=np.int64)))


if __name__ == "__main__":
    unittest.main()
