# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2025-2026 Andrew Rainsberger and CurioMesh contributors

"""Live segment editing: the size controls, painted size, locks, split in two, shrink and the debounce."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import parallel  # noqa: E402
from triadq import segment  # noqa: E402
from test_segment import dumbbell, grid  # noqa: E402


def count(labels) -> int:
    return len(np.unique(labels))


class SizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.co, cls.faces = dumbbell(sides=32, rings=60)
        cls.tree = segment.build(cls.co, cls.faces, cells=24)

    def test_plain_cut_is_unchanged(self):
        ones = np.ones(len(self.tree.leaf_area))
        np.testing.assert_array_equal(np.unique(segment.cut(self.tree, 0.7), return_inverse=True)[1], np.unique(segment.cut(self.tree, 0.7, scale=ones), return_inverse=True)[1])

    def test_red_paint_makes_more_segments(self):
        plain = count(segment.cut(self.tree, 0.5))
        red = segment.patch_scale(self.tree, np.ones(len(self.faces)))
        blue = segment.patch_scale(self.tree, np.zeros(len(self.faces)))
        self.assertGreater(count(segment.cut(self.tree, 0.5, scale=red)), plain)
        self.assertLessEqual(count(segment.cut(self.tree, 0.5, scale=blue)), plain)

    def test_paint_only_changes_where_painted(self):
        _n, _a, centre = segment.face_frames(self.co, self.faces)
        weight = np.full(len(self.faces), 0.5)
        weight[centre[:, 2] > 1.4] = 1.0  # red on one ball only
        parent = segment.cut(self.tree, 0.4, scale=segment.patch_scale(self.tree, weight))
        labels = parent[self.tree.leaf]
        top, bottom = labels[centre[:, 2] > 1.5], labels[centre[:, 2] < 0.5]
        self.assertGreater(count(top), count(bottom))

    def test_largest_caps_the_segment(self):
        whole = count(segment.cut(self.tree, 0.0))
        capped = segment.cut(self.tree, 0.0, largest=0.3)
        self.assertGreater(count(capped), whole)
        area = np.bincount(capped, self.tree.leaf_area)
        self.assertLessEqual(area.max(), 0.3 * self.tree.leaf_area.sum() + 1e-9)

    def test_smallest_joins_small_ones(self):
        self.assertLessEqual(count(segment.cut(self.tree, 1.0, smallest=0.2)), count(segment.cut(self.tree, 1.0, smallest=0.0)))

    def test_crease_strength_merges_again(self):
        stronger = segment.remerge(self.tree, segment.crease_factor(1.0))
        self.assertEqual(len(stronger.merges), len(self.tree.merges))
        self.assertTrue(np.all(np.diff(stronger.costs) >= 0))
        self.assertIs(segment.remerge(self.tree, 1.0), self.tree)
        self.assertAlmostEqual(segment.crease_factor(0.5), 1.0)

    def test_face_paint_is_corner_mean(self):
        co, faces = grid(2, 1)
        weight = np.zeros(len(co))
        weight[[0, 3]] = 1.0  # the left edge of the first quad
        np.testing.assert_allclose(segment.face_paint(faces, weight), [0.5, 0.0])


class EditTests(unittest.TestCase):
    def test_locked_segment_survives_a_new_cut(self):
        co, faces = grid(10, 10)
        fa, fb, _u, _v = segment.face_links(faces)
        old = np.zeros(len(faces), dtype=np.int64)
        old[[0, 1, 10, 11]] = 3  # a locked corner
        new = np.zeros(len(faces), dtype=np.int64)
        new[50:] = 1
        out = segment.keep_locked(new, old, {3}, fa, fb)
        corner = out[[0, 1, 10, 11]]
        self.assertEqual(len(set(corner.tolist())), 1)
        self.assertEqual(int((out == corner[0]).sum()), 4)
        self.assertEqual(count(out), 3)

    def test_locked_segment_in_two_pieces_stays_one(self):
        co, faces = grid(10, 10)
        fa, fb, _u, _v = segment.face_links(faces)
        old = np.zeros(len(faces), dtype=np.int64)
        old[[0, 99]] = 3  # merged from two places that don't touch
        out = segment.keep_locked(np.zeros(len(faces), dtype=np.int64), old, {3}, fa, fb)
        self.assertEqual(out[0], out[99])
        self.assertEqual(int((out == out[0]).sum()), 2)

    def test_lock_cutting_a_segment_makes_two(self):
        co, faces = grid(10, 1)
        fa, fb, _u, _v = segment.face_links(faces)
        old = np.zeros(10, dtype=np.int64)
        old[4:6] = 1
        out = segment.keep_locked(np.zeros(10, dtype=np.int64), old, {1}, fa, fb)
        self.assertEqual(count(out), 3)

    def test_split_in_two_halves_the_dumbbell(self):
        co, faces = dumbbell()
        tree = segment.build(co, faces, cells=20)
        labels = np.zeros(len(faces), dtype=np.int64)
        side = segment.split_in_two(tree, labels, 0)
        self.assertIsNotNone(side)
        self.assertTrue(side.any() and not side.all())
        _n, _a, centre = segment.face_frames(co, faces)
        self.assertNotEqual(side[centre[:, 2] < 0.3].mean() > 0.5, side[centre[:, 2] > 1.7].mean() > 0.5)

    def test_join_back_undoes_a_split(self):
        co, faces = dumbbell()
        tree = segment.build(co, faces, cells=20)
        labels = np.zeros(len(faces), dtype=np.int64)
        for k in range(1, 4):  # again and again, always the part made last
            labels[segment.split_in_two(tree, labels, k - 1, least=0.0)] = k
            near = {a if b == k else b for a, b in segment.touching(tree, labels) if k in (a, b)}
            self.assertEqual(segment.join_back(tree, labels, k, near), k - 1)
        self.assertIsNone(segment.join_back(tree, labels, 3, set()))

    def test_a_split_leaves_no_islands(self):
        co, faces = grid(10, 1)
        fa, fb, _u, _v = segment.face_links(faces)
        mine, half = np.ones(10, dtype=bool), np.array([0, 1, 0, 0, 0, 1, 1, 0, 1, 1], dtype=bool)
        mine[0] = False
        out = segment.no_islands(mine, half, fa, fb)
        self.assertFalse(out[0])
        self.assertEqual(int((out[1:-1] != out[2:]).sum()), 1)

    def test_a_part_may_lie_on_two_loose_pieces(self):
        co, faces = grid(10, 1)
        fa, fb, _u, _v = segment.face_links(faces)
        cut = (np.maximum(fa, fb) != 5)  # faces 0-4 and 5-9 are two loose pieces
        labels = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
        out = segment.keep_whole(labels, fa[cut], fb[cut], np.array([0] * 5 + [1] * 5))
        np.testing.assert_array_equal(out, labels)

    def test_a_split_never_peels_off_a_sliver(self):
        co, faces = dumbbell()
        tree = segment.build(co, faces, cells=20)
        labels = np.zeros(len(faces), dtype=np.int64)
        side = segment.split_in_two(tree, labels, 0, least=0.3)
        if side is not None:
            self.assertGreaterEqual(tree.areas[side].sum(), 0.3 * tree.areas.sum())
        self.assertIsNone(segment.split_in_two(tree, labels, 0, least=0.51))
        self.assertIsNone(segment.split_in_two(tree, labels, 7))

    def test_shrink_gives_faces_to_the_neighbour(self):
        co, faces = grid(10, 1)
        fa, fb, _u, _v = segment.face_links(faces)
        labels = np.array([0] * 5 + [1] * 5)
        mask = np.zeros(10, dtype=bool)
        mask[2:5] = True
        out = segment.shrink_into(labels, mask, 0, fa, fb)
        np.testing.assert_array_equal(out, [0, 0, 1, 1, 1, 1, 1, 1, 1, 1])

    def test_shrink_with_no_neighbour_keeps_faces(self):
        co, faces = grid(4, 1)
        fa, fb, _u, _v = segment.face_links(faces)
        out = segment.shrink_into(np.zeros(4, dtype=np.int64), np.ones(4, dtype=bool), 0, fa, fb)
        np.testing.assert_array_equal(out, 0)


def tank(sides=24, rings=10, radius=1.0, length=4.0):
    """An open cylinder along x, as quads."""
    co = np.array([(length * r / rings, radius * np.cos(2 * np.pi * i / sides), radius * np.sin(2 * np.pi * i / sides)) for r in range(rings + 1) for i in range(sides)])
    faces = [(r * sides + i, r * sides + (i + 1) % sides, (r + 1) * sides + (i + 1) % sides, (r + 1) * sides + i) for r in range(rings) for i in range(sides)]
    return co, faces


class CrushedShapeTests(unittest.TestCase):
    def test_a_fair_reduce_keeps_its_shape(self):
        co, faces = tank()
        fewer = tank(sides=12, rings=4)
        self.assertTrue(segment.shape_kept(co, faces, *fewer))
        self.assertTrue(segment.view_kept(4.0, 7.5, 1.5, 4.0))

    def test_a_crushed_tank_is_refused(self):
        co, faces = tank()
        wedge = (np.array([(0, 1, 0), (4, 1, 0), (4, -1, 0), (0, -1, 0), (0, 0, 1), (4, 0, 1)], dtype=float), [(0, 1, 5, 4), (3, 4, 5, 2), (0, 3, 2, 1)])
        self.assertFalse(segment.shape_kept(co, faces, *wedge))
        flat = co.copy()
        flat[:, 2] *= 0.1  # squashed
        self.assertFalse(segment.shape_kept(co, faces, flat, faces))
        self.assertFalse(segment.view_kept(4.0, 30.0, 1.5, 4.0))


class DebounceTests(unittest.TestCase):
    def test_waits_for_quiet_and_newest_wins(self):
        d = parallel.Debounce(0.2)
        self.assertFalse(d.due(0.0))
        d.poke(1.0)
        d.poke(1.1)
        self.assertFalse(d.due(1.25))
        self.assertTrue(d.due(1.35))
        ticket = d.take()
        self.assertFalse(d.due(5.0))
        self.assertEqual(ticket, d.serial)
        d.poke(1.4)
        self.assertNotEqual(ticket, d.serial)

    def test_a_long_drag_still_runs(self):
        d = parallel.Debounce(0.05, most=0.1)
        for k in range(5):
            d.poke(k * 0.016)
        self.assertFalse(d.due(0.07))
        d.poke(0.1)
        self.assertTrue(d.due(0.11))


if __name__ == "__main__":
    unittest.main()
