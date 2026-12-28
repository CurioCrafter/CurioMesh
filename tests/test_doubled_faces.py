# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A part whose faces are all stored twice, as some models have them, is reduced like the part it looks like."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import fakebpy  # noqa: E402
from triadq.types import doubled  # noqa: E402


class DoubledFaces(unittest.TestCase):
    def test_only_the_same_corners_wound_the_same_way_count(self):
        faces = [(0, 1, 2), (1, 2, 0), (2, 1, 0), (3, 4, 5, 6), (0, 1, 3), (5, 6, 3, 4), (3, 5, 4, 6), (2, 0, 1)]
        self.assertEqual(np.flatnonzero(doubled(faces)).tolist(), [1, 5, 7])
        self.assertEqual(len(doubled([])), 0)

    def test_a_doubled_part_is_handed_on_once(self):
        auto = fakebpy.load("autoretopo")
        points = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=float)
        job = auto.AutoJob.__new__(auto.AutoJob)
        faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
        job.co, job.faces, job.materials, job._doubled = points, faces + [(c, a, b) for a, b, c in faces], ["0"] * 2 * len(faces), None
        _co, polys, kinds = job._piece_arrays(np.arange(len(job.faces)))
        self.assertEqual([tuple(p) for p in polys], faces)
        self.assertEqual(len(kinds), len(faces))


if __name__ == "__main__":
    unittest.main()
