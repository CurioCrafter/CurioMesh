# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Face Flow's recipes without Blender: what Undo, Again and the guards rest on. Nothing changes before Apply; the
marks survive Apply as points (so Again and a History jump back can open on them); moving one mark keeps the rest;
an empty result, no original mesh and no marks never crash. Ctrl+Z, Ctrl+Shift+Z and a History jump themselves run in
Blender: bench/headlayout/stage1_gate.py (the Stage 1 gate)."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(1, str(Path(__file__).resolve().parent))

from triadq import recipes as R  # noqa: E402
from triadq import ringfamily as RF  # noqa: E402
from triadq import trial as T  # noqa: E402
from test_facejoin import quad_sphere  # noqa: E402


def sphere_base(source=True):
    co, faces = quad_sphere(8)
    sco, sf = quad_sphere(24)
    stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
    return T.make_base(co, faces, project=RF.projector(sco, stris), pick={"source": (sco, stris)} if source else {})


class Guards(unittest.TestCase):
    def test_empty_result(self):
        base = T.make_base(np.zeros((0, 3)), [], pick={"source": (np.zeros((0, 3)), np.zeros((0, 3), int))})
        for trial in (R.FaceLayout(), R.RingStack(), R.RingsRound()):
            self.assertTrue(trial.check(base))

    def test_no_original_mesh(self):
        self.assertIn("original mesh", R.RingsRound().check(sphere_base(source=False)))

    def test_no_marks_waits_and_does_not_run(self):
        base, trial = sphere_base(), R.FaceLayout()
        self.assertEqual(trial.waiting(dict(trial.defaults)), "eye_R")
        cand = T.finish(trial.run(base, dict(trial.defaults)))
        self.assertTrue(cand.refusal)
        self.assertIsNone(cand.co)

    def test_bad_marks_json_is_no_marks(self):
        trial = R.RingStack()
        self.assertEqual(trial.waiting(dict(trial.defaults, marks="{not json")), "end_a")


class Source(unittest.TestCase):
    def test_corners_split_at_a_seam_are_joined(self):
        co = np.asarray([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], float)  # 3, 4 copy 1, 2
        base = T.make_base(co, [(0, 1, 2)], pick={"source": (co, np.asarray([(0, 1, 2), (3, 5, 4)]))})
        src_co, tris = R._source(base)
        self.assertTrue(np.array_equal(src_co, co))
        self.assertEqual(tris.tolist(), [[0, 1, 2], [1, 5, 2]])


class MarksAndUndo(unittest.TestCase):
    def test_marks_survive_apply_and_one_moves_alone(self):
        base, trial = sphere_base(), R.RingsRound()
        corners = np.argsort(-base.co[:, 2])
        settings = dict(trial.defaults, centre=int(corners[0]), reach=int(corners[40]))
        self.assertEqual(trial.waiting(settings), "")
        before = base.co.copy()
        cand = T.finish(trial.run(base, settings))
        self.assertEqual(cand.refusal, "")
        self.assertTrue(np.array_equal(base.co, before))  # nothing changed before Apply
        kept = trial.kept_settings(base, settings)
        self.assertNotIn("centre", kept)  # the clicked corners are gone after Apply...
        points = json.loads(kept["marks"])
        self.assertEqual(set(points), {"centre", "reach"})  # ...the marks are kept as points
        again = dict(trial.defaults, **kept)
        self.assertEqual(trial.waiting(again), "")
        moved = dict(again, reach=int(corners[60]))  # drag one mark
        marks = trial.mark_points(base, moved)
        self.assertTrue(np.allclose(marks["centre"], points["centre"]))
        self.assertTrue(np.allclose(marks["reach"], base.co[corners[60]]))
        redo = T.finish(trial.run(base, again))  # Again on the same marks gives the same result
        self.assertEqual(redo.refusal, "")
        self.assertEqual(len(redo.faces), len(cand.faces))

    @unittest.expectedFailure  # the join's greedy steps (reducer, pairing, pole turning) and its guards flip on tiny moves
    def test_a_tiny_mark_move_builds_the_same(self):
        # a 1e-6 move of a Rings Round mark gives 24 or 32 ring sides and 437 to 566 faces: the sides are chosen the same
        # (24), but the first join passes or fails its guards by one quad and the retry takes the cut's 32
        base, trial = sphere_base(), R.RingsRound()
        corners = np.argsort(-base.co[:, 2])
        points = trial.on_source(base, dict(trial.defaults, centre=int(corners[0]), reach=int(corners[40])))
        built = []
        for nudge in (0.0, 1e-6):
            moved = {k: (p + (nudge if k == "reach" else 0.0)).tolist() for k, p in points.items()}
            cand = T.finish(trial.run(base, dict(trial.defaults, marks=json.dumps(moved))))
            built.append((cand.refusal, cand.note, None if cand.faces is None else len(cand.faces)))
        self.assertEqual(built[0], built[1])


if __name__ == "__main__":
    unittest.main()
