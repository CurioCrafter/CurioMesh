# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""guided._source_data, the one place the add-on reads a source mesh, on broken meshes (a stand-in for Blender's mesh)."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakebpy import load  # noqa: E402

guided = load("guided")
SQUARE = [(0.0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]


class Rows(list):
    def foreach_get(self, name, out):
        out[:] = np.asarray([row[name] for row in self]).reshape(-1)


def read(co, faces):
    starts = np.cumsum([0] + [len(f) for f in faces])
    mesh = SimpleNamespace(
        vertices=Rows({"co": p} for p in co),
        loops=Rows({"vertex_index": v} for f in faces for v in f),
        polygons=Rows({"loop_start": int(s), "loop_total": len(f), "material_index": k} for k, (s, f) in enumerate(zip(starts, faces))),
        as_pointer=lambda: 1,
    )
    guided.state["src"] = None
    try:
        return guided._source_data(SimpleNamespace(name="Broken", data=mesh))
    finally:
        guided.state["src"] = None


class SourceData(unittest.TestCase):
    def test_a_face_with_a_corner_that_is_not_a_number_is_left_out(self):
        for faces in ([(0, 1, 4), (0, 1, 2), (0, 2, 3)], [(0, 1, 4), (0, 1, 2, 3)]):
            src = read(SQUARE + [(np.nan, 0, 0)], faces)
            self.assertTrue(np.isfinite(src["co"]).all())
            self.assertEqual((len(src["faces"]), src["lost"]), (len(faces) - 1, 1))
            self.assertEqual(src["keep"].tolist(), list(range(1, len(faces))))  # still the numbers of the source's own faces
            self.assertEqual(src["mat"].tolist(), list(range(1, len(faces))))

    def test_a_stray_point_far_away_does_not_weld_the_mesh_shut(self):
        src = read(SQUARE + [(1e7, 0, 0)], [(0, 1, 2, 3)])
        self.assertEqual((len(src["faces"]), len(src["faces"][0])), (1, 4))

    def test_an_empty_mesh(self):
        for co in ([], SQUARE):
            self.assertEqual(len(read(co, [])["faces"]), 0)


if __name__ == "__main__":
    unittest.main()
