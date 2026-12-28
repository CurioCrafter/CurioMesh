# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The flat end of a rebuilt bar has no triangle without area: pairing throws those away, which left a hole at each end."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakebpy  # noqa: E402


def setUpModule():
    global A, drain, special
    A = fakebpy.load("autoretopo")
    from cm.triadq import special
    from cm.triadq.types import drain


def areas(shape, tris):
    a, b, c = (shape[np.asarray(tris)[:, k]] for k in range(3))
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


class CapHoles(unittest.TestCase):
    ANGLE = np.array([(0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0.4, 4.0), (0, 3.0)], dtype=float)  # an odd, bent outline

    def test_points_on_straight_sides(self):
        for extra in ([(2.0, 0.0)], [(1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], [(3.9, 0.0)]):
            shape = np.vstack([self.ANGLE[:1], extra, self.ANGLE[1:]])
            for way in (shape, shape[::-1]):
                tris = special._clip_ears(way)
                got = areas(way, tris)
                self.assertEqual(len(tris), len(way) - 2)
                self.assertTrue((got > 1e-6).all() if way is shape else (got < -1e-6).all())
                self.assertAlmostEqual(abs(got.sum()), abs(areas(self.ANGLE, special._clip_ears(self.ANGLE)).sum()))

    def test_corners_in_line_across_the_hollow(self):  # a shelf's angle post: its inner corner lines up with two others
        shape = np.array([(4.2, 0.0), (4.0, 6.0), (5.0, 6.0), (5.0, 7.0), (0.0, 7.0), (0.0, 6.0), (3.0, 6.0), (3.2, 0.0)])
        for k in range(len(shape)):
            turned = np.roll(shape, k, axis=0)
            got = areas(turned, special._clip_ears(turned))
            self.assertEqual(len(got), 6)
            self.assertTrue((got > 1e-6).all(), (k, got))

    def test_random_outlines_stay_closed_when_paired(self):
        rng = np.random.default_rng(0)
        for _ in range(25):
            k = int(rng.integers(2, 6)) * 2 + 1
            turn = np.sort(rng.random(k)) * 2.0 * np.pi
            ring = rng.uniform(0.4, 1.0, k)
            shape = np.column_stack([ring * np.cos(turn), ring * np.sin(turn)])
            side = int(np.argmax(np.linalg.norm(np.roll(shape, -1, axis=0) - shape, axis=1)))
            shape = np.insert(shape, side + 1, 0.5 * (shape[side] + shape[(side + 1) % k]), axis=0)
            n = len(shape)
            points = np.vstack([np.column_stack([shape, np.full(n, z)]) for z in (0.0, 10.0)])
            faces = [(j, (j + 1) % n, n + (j + 1) % n, n + j) for j in range(n)]
            faces += [tuple(reversed(f)) for f in special._cap(list(range(n)), shape)] + special._cap(list(range(n, 2 * n)), shape)
            out = drain(A.make_pure_steps(A.MeshData(points, faces, ["0"] * len(faces)), "AUTO", "QUADS", [], keep_quads=True, join_triangles=True))[1]
            edges = Counter(tuple(sorted((f[i], f[i - 1]))) for f in out for i in range(len(f)))
            self.assertNotIn(1, edges.values())


if __name__ == "__main__":
    unittest.main()
