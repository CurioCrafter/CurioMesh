# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A big piece cut into regions for the helpers comes back without a band of slivers along the cut.
The joining is AutoJob's real code, run against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402
import turbo  # noqa: E402


def torus(around: int, across: int):
    u, v = np.meshgrid(np.arange(around) * 2 * np.pi / around, np.arange(across) * 2 * np.pi / across, indexing="ij")
    points = np.stack([(3 + np.cos(v)) * np.cos(u), (3 + np.cos(v)) * np.sin(u), np.sin(v)], axis=-1).reshape(-1, 3)
    a = np.arange(around * across).reshape(around, across)
    b, c, d = np.roll(a, -1, 0), np.roll(np.roll(a, -1, 0), -1, 1), np.roll(a, -1, 1)
    return points, np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


def edges(faces):
    f = np.asarray(faces)
    return np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0, return_counts=True)


@unittest.skipUnless(hasattr(turbo.native(), "Reducer"), "native module without the reducer")
class CutBorders(unittest.TestCase):
    def joined(self, polygons=False):
        """(points, faces, materials, owner, corners on the cut) of a torus cut in two regions, each reduced to 2 % and joined."""
        auto = fakebpy.load("autoretopo")
        points, tris = torus(160, 80)
        pieces = auto.hardware.split_chunks(points[tris].mean(axis=1), len(tris) // 2)
        label = np.empty(len(tris), dtype=np.int64)
        for k, ids in enumerate(pieces):
            label[ids] = k
        job = auto.AutoJob.__new__(auto.AutoJob)
        job.co, job.faces, job.materials, job.pieces = points, [tuple(f) for f in tris.tolist()], ["0"] * len(tris), pieces
        job.locked = auto.hardware.border_vertices(job.faces, label, len(points))
        job._doubled, job._at_cut, job.chunks, job.twins, job.tuned, job._unmeasured = None, None, 0, {}, {}, {}
        job.sizes, job.first, job.picked, job.ready = [], [], [0] * len(pieces), [[False]] * len(pieces)
        for ids in pieces:
            co, polys, kinds = job._piece_arrays(ids)
            if polygons and not job.sizes:  # this region stays as the source, two triangles to a quad
                start = {f[:2]: f for f in polys}
                pairs = [(f, start[f[0], f[2]]) for f in polys if (f[0], f[2]) in start]
                gone = {f for pair in pairs for f in pair}
                polys = [(*a, b[2]) for a, b in pairs] + [f for f in polys if f not in gone]
            else:
                co, flat = turbo.reducer(co, polys, job._piece_lock(ids), 256).level(256)
                co, polys = co.reshape(-1, 3), [tuple(t) for t in flat.reshape(-1, 3).tolist()]
            job.sizes.append([(co, polys, ["0"] * len(polys))])
        return (*job._combined(False, join=True, firsts=True), points[job.locked])

    def test_no_slivers_follow_the_cut(self):
        points, faces, kinds, owner, cut = self.joined()
        pairs, uses = edges(faces)
        self.assertTrue((uses == 2).all())  # still one closed surface
        self.assertEqual(len(points) - len(pairs) + len(faces), 0)  # and still a torus
        self.assertEqual((len(kinds), len(owner)), (len(faces), len(faces)))
        lengths = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
        middles = points[pairs].mean(axis=1)
        near = np.linalg.norm(middles[:, None] - cut[None], axis=2).min(axis=1) < 0.15
        self.assertGreater(np.median(lengths[near]), 0.5 * np.median(lengths[~near]))

    def test_a_part_kept_as_polygons_still_joins_at_the_cut(self):
        points, faces, _kinds, owner, cut = self.joined(polygons=True)
        pairs = np.sort([(f[k - 1], f[k]) for f in faces for k in range(len(f))], axis=1)
        self.assertTrue((np.unique(pairs, axis=0, return_counts=True)[1] == 2).all())
        self.assertIn(4, {len(f) for f in faces})

    def test_only_regions_of_a_cut_piece_count_as_cut(self):
        auto = fakebpy.load("autoretopo")
        job = auto.AutoJob.__new__(auto.AutoJob)
        job.faces, job.locked, job.chunks, job._at_cut = [(0, 1, 2), (1, 3, 2), (4, 5, 6)], np.array([False, True, True, False, False, False, False]), 2, None
        self.assertEqual([job._cut(np.array([k])) for k in range(3)], [True, True, False])  # a whole piece keeps its rebuilds and repair


if __name__ == "__main__":
    unittest.main()
