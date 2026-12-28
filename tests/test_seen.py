# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""triadq/seen.py: errors both ways, the headset's pixels and back, with and without the faster core."""

import math
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import seen  # noqa: E402


def sheet(n: int = 8, height: float = 0.0):
    """A unit square of 2 n n triangles at `height`."""
    x, y = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n, indexing="ij")
    co = np.stack((x.ravel(), y.ravel(), np.full(x.size, height)), axis=1)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    a, b, c, d = i * (n + 1) + j, (i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1
    return co, np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))


class PixelTests(unittest.TestCase):
    def test_quest_3_at_three_metres(self):
        self.assertAlmostEqual(seen.allowed(3.0), 0.0021, places=4)  # 1/25 of a degree at 3 m
        self.assertAlmostEqual(seen.allowed(10.0), 0.0070, places=4)
        self.assertAlmostEqual(seen.pixels(seen.allowed(3.0), 3.0), 1.0)

    def test_there_and_back(self):
        for distance, headset in ((0.5, 25.0), (3.0, 20.0), (40.0, 57.0)):
            self.assertAlmostEqual(seen.seen_from(seen.allowed(distance, headset), headset), distance)

    def test_bad_numbers_are_refused_in_words(self):
        for bad in (0, -1.0, math.nan, math.inf, None, "3"):
            with self.assertRaisesRegex(ValueError, "must be a number above 0"):
                seen.allowed(bad)
            with self.assertRaisesRegex(ValueError, "must be a number above 0"):
                seen.seen_from(1.0, bad)

    def test_lengths_in_words(self):
        self.assertEqual([seen.length_words(x) for x in (0.0014, 0.032, 2.05, 150.0, 0.0)], ["1.40 mm", "3.20 cm", "2.05 m", "150 m", "0.00 mm"])


class ErrorTests(unittest.TestCase):
    def both_ways(self, check):
        check()
        with mock.patch.object(seen, "_turbo", None):  # the Blender-site build: no faster core
            check()

    def test_a_lifted_sheet_is_off_by_its_height(self):
        def check():
            off = seen.Judge(*sheet(), points=2000).errors(*sheet(3, 0.25))
            self.assertTrue(all(abs(off[k] - 0.25) < 1e-6 for k in ("mean", "worst", "max")), off)

        self.both_ways(check)

    def test_what_is_missing_counts_too(self):
        def check():
            co, tris = sheet()
            half = tris[co[tris][:, :, 0].max(axis=1) <= 0.5]  # every point of the half lies on the source, but not the other way round
            off = seen.Judge(co, tris, points=4000).errors(co, half)
            self.assertAlmostEqual(off["max"], 0.5, delta=0.01)
            self.assertAlmostEqual(off["mean"], 0.125, delta=0.01)
            self.assertAlmostEqual(off["worst"], 0.49, delta=0.01)

        self.both_ways(check)

    def test_one_triangle_and_no_area(self):
        co, tris = np.eye(3), np.array([[0, 1, 2]])
        self.assertLess(seen.Judge(co, tris, points=100).errors(co, tris)["max"], 1e-6)
        flat = np.zeros((3, 3))
        self.assertLess(seen.Judge(flat, tris, points=100).errors(flat, tris)["max"], 1e-6)

    def test_points_are_spread_by_area(self):
        co = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [8, 0, 0], [5, 3, 0]])  # areas 0.5 and 4.5
        face, weights, _ = seen.spread(co, np.array([[0, 1, 2], [3, 4, 5]]), 1000)
        self.assertAlmostEqual((face == 0).mean(), 0.1, delta=0.002)
        self.assertTrue(np.allclose(weights.sum(axis=1), 1.0) and (weights >= 0).all())


if __name__ == "__main__":
    unittest.main()
