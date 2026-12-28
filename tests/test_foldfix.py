# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import autofix, checks, foldfix, repair  # noqa: E402
from triadq import trial as T  # noqa: E402

NATIVE = checks._turbo is not None and checks._turbo.available()


def grid(n=5, x0=0.0):
    """An n x n corner grid of quads on the plane z = 0, starting at x0."""
    co = np.array([(x0 + i, j, 0.0) for j in range(n) for i in range(n)])
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(n - 1) for i in range(n - 1)]
    return co, faces


def plane(where):
    where = np.asarray(where, dtype=np.float64).reshape(-1, 3)
    return np.column_stack((where[:, 0], where[:, 1], np.zeros(len(where)))), np.tile((0.0, 0.0, 1.0), (len(where), 1))


def near(_part, where):
    return plane(where)


def folded(co, faces):
    """A defects stand-in without the source: inward by the plane's normal, folded over an edge, bent quads."""
    pad = checks.corner_table(faces)
    normal = checks._normals(co, pad)[0]
    edge = checks._edge_faces(pad)
    fold = np.zeros(len(faces), bool)
    fold[edge[(normal[edge[:, 0]] * normal[edge[:, 1]]).sum(axis=1) < checks.FOLD].ravel()] = True
    empty = np.zeros(len(faces), bool)
    return checks.Defects(normal[:, 2] < checks.FACING, empty.copy(), empty.copy(), fold, checks.folded_quads(co, faces), empty.copy(), empty.copy(), empty.copy(), np.zeros((0, 2), np.int64), empty.copy())


class FixFoldsTests(unittest.TestCase):
    def pulled(self):
        co, faces = grid()
        co[12] = (3.5, 3.5, 0.0)  # the middle corner pulled past its upper right neighbour: the faces round it turn over
        return co, faces

    def test_one_fold_is_fixed_and_faces_stay(self):
        co, faces = self.pulled()
        found = folded(co, faces)
        self.assertTrue((found.inward | found.folded_over).any())
        out, report = repair.fix_folds(co, faces, np.zeros(len(faces), int), found, near, check=lambda p: folded(p, faces))
        after = folded(out, faces)
        self.assertFalse((after.inward | after.folded_over | after.bent).any())
        self.assertEqual(report["kept"], 1)
        self.assertEqual(len(out), len(co))

    def test_a_spot_that_cannot_be_fixed_is_put_back_exactly(self):
        co, faces = self.pulled()
        co2, faces2 = grid(x0=10.0)
        co2[12] = (13.5, 3.5, 0.0)
        both = np.vstack([co, co2])
        faces_both = faces + [tuple(v + len(co) for v in f) for f in faces2]
        stay = np.zeros(len(both), bool)
        stay[len(co):] = True  # the second spot's corners are held: it cannot get better
        found = folded(both, faces_both)
        out, report = repair.fix_folds(both, faces_both, np.zeros(len(faces_both), int), found, near, stay=stay, check=lambda p: folded(p, faces_both))
        self.assertTrue(np.array_equal(out[len(co):], both[len(co):]))
        after = folded(out, faces_both)
        self.assertFalse((after.inward | after.folded_over)[: len(faces)].any())
        self.assertEqual(report["kept"], 1)

    def test_nothing_to_do(self):
        co, faces = grid()
        for mesh in ((co, faces), (np.zeros((0, 3)), [])):
            found = folded(*mesh) if mesh[1] else None
            out, report = repair.fix_folds(mesh[0], mesh[1], np.zeros(len(mesh[1]), int), found, near)
            self.assertTrue(np.array_equal(out, mesh[0]))
            self.assertEqual(report["spots"], [])

    def test_again_changes_nothing_once_clean(self):
        co, faces = self.pulled()
        once, _ = repair.fix_folds(co, faces, np.zeros(len(faces), int), folded(co, faces), near)
        twice, report = repair.fix_folds(once, faces, np.zeros(len(faces), int), folded(once, faces), near)
        self.assertTrue(np.array_equal(once, twice))
        self.assertEqual(report["spots"], [])

    @unittest.skipUnless(NATIVE, "needs the native core")
    def test_with_the_real_checks(self):
        co, faces = self.pulled()
        src, src_faces = grid(9, -2.0)
        src[:, 1] -= 2.0
        found = checks.defects(co, faces, src, src_faces)
        self.assertTrue((found.inward | found.folded_over).any())
        out, report = repair.fix_folds(co, faces, np.zeros(len(faces), int), found, near, check=lambda p: checks.defects(p, faces, src, src_faces))
        after = checks.defects(out, faces, src, src_faces)
        self.assertFalse((after.inward | after.folded_over | after.crossing).any())


class FixFoldsToolTests(unittest.TestCase):
    def base(self, co, faces, source=True):
        return T.make_base(co, faces, project=(lambda w: plane(w)[0]) if source else None, facing=(lambda w: plane(w)[1]) if source else None)

    def test_the_tool_fixes_the_spot_and_keeps_the_faces(self):
        co, faces = grid()
        co[12] = (3.5, 3.5, 0.0)
        base = self.base(co, faces)
        spots = T.finish(foldfix.FixFolds().spots(base))
        self.assertEqual(len(spots), 1)
        self.assertGreater(spots[0].bad, 0)
        cand = T.finish(foldfix.FixFolds().run(base, {}))
        self.assertFalse(cand.refusal)
        self.assertEqual(cand.faces, None)
        self.assertEqual(foldfix.FixFolds().own_number(base, cand.co, faces, spots[0]), 0.0)
        self.assertEqual(cand.numbers["folded"][1], 1)

    def test_the_tool_refuses_without_a_source_or_a_fold(self):
        co, faces = grid()
        self.assertEqual(T.finish(foldfix.FixFolds().run(self.base(co, faces, source=False), {})).refusal, foldfix.NEEDS_SOURCE)
        self.assertEqual(T.finish(foldfix.FixFolds().run(self.base(co, faces), {})).refusal, foldfix.NOTHING_HERE)
        self.assertEqual(T.finish(foldfix.FixFolds().spots(self.base(np.zeros((0, 3)), []))), [])

    @unittest.skipUnless(NATIVE, "needs the native core")
    def test_the_tool_uses_the_real_checks_when_it_has_your_original(self):
        co, faces = grid()
        co[12] = (3.5, 3.5, 0.0)
        src, src_faces = grid(9, -2.0)
        src[:, 1] -= 2.0

        def facing(w):
            return plane(w)[1]

        facing.source = (src, src_faces)
        base = T.make_base(co, faces, project=lambda w: plane(w)[0], facing=facing)
        cand = T.finish(foldfix.FixFolds().run(base, {}))
        after = checks.defects(cand.co, faces, src, src_faces)
        self.assertFalse((after.inward | after.folded_over | after.crossing).any())

    def test_a_button_of_its_own_not_in_auto_fix(self):
        names = [cls.__name__ for cls, _k in autofix.plan(set(autofix.GROUPS))]
        self.assertNotIn("FixFolds", names)

    def test_the_card_counts_only_what_changed(self):
        before = np.array([1, 1, 1, 0, 0], bool)  # face 2 stays bad: it was like that (the source's own, or left as it was)
        after = np.array([0, 0, 1, 1, 0], bool)
        self.assertEqual(foldfix.change_words("crossing", before, after), ("Crossing faces: 2 fixed, 1 new", 1))
        self.assertEqual(foldfix.change_words("folded", before, before), ("Folded faces: 0 fixed", 0))


if __name__ == "__main__":
    unittest.main()
