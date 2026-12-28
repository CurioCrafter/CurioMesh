# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A part whose faces are all stored twice, as some models have them, is reduced like the part it looks like."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import fakebpy  # noqa: E402
import turbo  # noqa: E402
from test_cut_borders import edges, torus  # noqa: E402
from triadq.types import doubled  # noqa: E402


class DoubledFaces(unittest.TestCase):
    def test_only_the_same_corners_wound_the_same_way_count(self):
        faces = [(0, 1, 2), (1, 2, 0), (2, 1, 0), (3, 4, 5, 6), (0, 1, 3), (5, 6, 3, 4), (3, 5, 4, 6), (2, 0, 1)]
        self.assertEqual(np.flatnonzero(doubled(faces)).tolist(), [1, 5, 7])
        self.assertEqual(len(doubled([])), 0)

    @unittest.skipUnless(hasattr(turbo.native(), "Reducer"), "native module without the reducer")
    def test_a_doubled_part_still_reduces_and_stays_closed(self):
        auto = fakebpy.load("autoretopo")
        points, tris = torus(24, 12)
        job = auto.AutoJob.__new__(auto.AutoJob)
        faces = [tuple(f) for f in tris.tolist()]
        job.co, job.faces, job.materials, job._doubled = points, faces + [(c, a, b) for a, b, c in faces], ["0"] * 2 * len(faces), None
        co, polys, kinds = job._piece_arrays(np.arange(len(job.faces)))
        self.assertEqual((len(polys), len(kinds)), (len(faces), len(faces)))
        _co, flat = turbo.reducer(co, polys, None, 100).level(100)
        self.assertLessEqual(len(flat.reshape(-1, 3)), 100)
        self.assertTrue((edges(flat.reshape(-1, 3))[1] == 2).all())


if __name__ == "__main__":
    unittest.main()
