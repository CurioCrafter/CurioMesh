# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Result faces are given to the source part they lie on, also when a part with many more corners stands close by."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]

import fakebpy  # noqa: E402
from brute_tree import BlenderLike  # noqa: E402

from triadq.types import drain  # noqa: E402


def grid(count: int, size: float, at):
    """`count` x `count` quads as triangles, `size` across, its middle at `at`."""
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, count + 1), np.linspace(-0.5, 0.5, count + 1), indexing="ij")
    points = np.stack([x, y, 0 * x], axis=-1).reshape(-1, 3) * size + at
    a = (np.arange(count)[:, None] * (count + 1) + np.arange(count)).ravel()
    return points, [tuple(f) for f in np.concatenate([np.stack([a, a + count + 1, a + count + 2], 1), np.stack([a, a + count + 2, a + 1], 1)]).tolist()]


def _tree_steps(points, faces):
    return BlenderLike(points, faces)
    yield


def loaded():
    auto = fakebpy.load("autoretopo")
    auto._face_tree, auto._face_tree_steps = BlenderLike, _tree_steps  # the mocked Blender has no search tree
    return auto


class PartLabels(unittest.TestCase):
    def test_a_panel_is_not_taken_by_the_dense_part_beside_it(self):
        auto = loaded()
        panel, strut = grid(1, 1.0, (0, 0, 0)), grid(12, 0.4, (0, 0, 0.05))
        finer = grid(4, 1.0, (0, 0, 0))  # the panel as it comes back: more corners than the source has
        job = auto.AutoJob.__new__(auto.AutoJob)
        job.co = np.vstack([panel[0], strut[0]])
        job.faces = panel[1] + [tuple(v + len(panel[0]) for v in f) for f in strut[1]]
        job.pieces = [np.arange(len(panel[1])), np.arange(len(panel[1]), len(job.faces))]
        job._kd = job._samples = job._kd_owner = None
        points = np.vstack([finer[0], strut[0]])
        faces = finer[1] + [tuple(v + len(finer[0]) for v in f) for f in strut[1]]
        self.assertEqual(job._vote(points, faces).tolist(), [0] * len(finer[1]) + [1] * len(strut[1]))

    def test_a_bolt_is_not_taken_by_the_plate_its_end_lies_on(self):
        auto = loaded()
        def bolt(end):  # a box with one end cut fine, so most of its faces are on that end
            top, (x, y) = grid(3, 1.0, (0, 0, end)), (0.5, 0.5)
            corners = np.array([(-x, -y, end), (x, -y, end), (x, y, end), (-x, y, end), (-x, -y, end + 1), (x, -y, end + 1), (x, y, end + 1), (-x, y, end + 1)])
            ring = [0, 4, 8, 12, 13, 14, 15, 11, 7, 3, 2, 1]  # the rim of the 4 x 4 grid
            return np.vstack([top[0], corners[4:]]), top[1] + [tuple(16 + v for v in (0, 1, 2, 3))] + [(ring[i], ring[(i + 1) % 12], 16 + (i // 3 + 1) % 4 if i % 3 == 2 else 16 + i // 3) for i in range(12)]
        plate, source, made = grid(1, 8.0, (0, 0, 0.0)), bolt(0.1), bolt(0.04)  # the made one's end is nearer to the plate than to its source
        job = auto.AutoJob.__new__(auto.AutoJob)
        job.co = np.vstack([plate[0], source[0]])
        job.faces = plate[1] + [tuple(v + len(plate[0]) for v in f) for f in source[1]]
        job.materials = ["0"] * len(job.faces)
        job.pieces = [np.arange(len(plate[1])), np.arange(len(plate[1]), len(job.faces))]
        job._kd = job._samples = job._kd_owner = job._doubled = None
        points = np.vstack([plate[0], made[0]])
        self.assertEqual(job._vote(points, job.faces).tolist(), [0] * len(plate[1]) + [1] * len(made[1]))


class Repairs(unittest.TestCase):
    def test_one_size_up_never_looks_worse(self):
        auto = loaded()
        job = auto.AutoJob.__new__(auto.AutoJob)
        job.levels = [[auto.Level(n, loss) for n, loss in ((20, 5.0), (102, 0.9), (128, 0.0), (151, 70.0), (252, 0.0), (260, 70.0))]]
        steps = []
        for job.picked in ([0], [1], [2], [4]):
            steps.append(job._size_up(0))
        self.assertEqual(steps, [1, 2, 4, None])

    def test_a_strip_folded_over_itself_is_found_but_not_in_the_body(self):
        auto = loaded()
        strip = np.array([[x, y, 0.0] for x in range(11) for y in (0, 1)])
        quads = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(10)]
        job = auto.AutoJob.__new__(auto.AutoJob)
        job._samples = None
        job.co = np.vstack([strip + (0, 50 * k, 0) for k in range(5)])
        job.faces, job._shell = [tuple(v + 22 * k for v in f) for k in range(5) for f in quads], np.repeat(np.arange(5), 10)
        self.assertEqual(drain(job._folds(auto.MeshData(job.co, job.faces, ["0"] * 50))), [])
        folded = job.co.copy()
        folded[8:10] = [[2.5, 0, 0.01], [2.5, 1, 0.01]]
        self.assertTrue({8, 9} <= set(drain(job._folds(auto.MeshData(folded, job.faces, ["0"] * 50)))))
        self.assertEqual(drain(job._folds(auto.MeshData(folded[:22], quads, ["0"] * 10))), [])  # one part is all there is


if __name__ == "__main__":
    unittest.main()
