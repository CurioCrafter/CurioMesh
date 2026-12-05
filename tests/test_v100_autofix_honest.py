# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 2: Auto Fix keeps only fixes that make the result better, counts crossing faces, and says so when nothing was kept.
The panel and the commit are the real code, run against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402
from triadq import autofix, checks, trial  # noqa: E402
from triadq.trial import Candidate, Spot  # noqa: E402
import _nobvh  # noqa: E402,F401  (no BVH outside Blender)


def _grid(n=4):
    co = np.array([(x, y, 0.0) for y in range(n + 1) for x in range(n + 1)], dtype=np.float64)
    faces = [(y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x) for y in range(n) for x in range(n)]
    return co, faces


class AutoFixHonesty(unittest.TestCase):
    def test_a_fix_that_gains_nothing_is_not_kept(self):
        S = autofix.Scores
        spot = Spot("bent", np.array([0]), np.zeros(3), 1.0)
        same = autofix.Proposal(Candidate(np.zeros((1, 3))), fixed=[spot], before=S(30.0, 20.0, 5, 0), after=S(30.01, 20.0, 5, 0), judged=True)
        self.assertEqual(autofix.verdict(trial.Trial(), same), "no better")
        better = autofix.Proposal(Candidate(np.zeros((1, 3))), fixed=[spot], before=S(30.0, 20.0, 5, 0), after=S(30.0, 20.0, 4, 0), judged=True)
        self.assertEqual(autofix.verdict(trial.Trial(), better), "")
        manual = autofix.Proposal(Candidate(np.zeros((1, 3))), before=S(30.0, 20.0, 5, 0), after=S(30.0, 20.0, 5, 0))
        self.assertEqual(autofix.verdict(trial.Trial(), manual), "")  # the manual path (no spots given) is not judged by spots

    def test_crossing_faces_are_bad_faces(self):
        co, faces = _grid(2)
        base = trial.make_base(co, faces)

        def crossing(*found):  # `checks.crossing_slices` answering these pairs, one call after another
            answers = iter(found)

            def steps(co, faces):
                yield
                return np.asarray(next(answers), dtype=np.int64).reshape(-1, 2)

            return steps

        with mock.patch.object(checks, "crossing_slices", crossing([(0, 1)])):
            bad = trial.finish(trial.bad_faces_steps(base, co))
        self.assertEqual(int(bad.sum()), 2)
        cand = Candidate(co.copy())
        with mock.patch.object(checks, "crossing_slices", crossing([], [(0, 1)])):
            trial.finish(trial.measure(base, cand, ("bad",)))
        self.assertEqual(cand.numbers["bad"], (0, 2))  # a fix that adds crossings is put back by the "bad faces" rule

    def test_a_run_with_nothing_kept_says_so(self):
        class Cosmetic(trial.Trial):
            name, handles, defaults, blendable, stages = "Cosmetic", (), {}, False, ("move",)
            kinds = (("bent", "bent corner", "bent corners"),)

            def spots(self, base):
                yield 1.0
                return [Spot("bent", np.array([0]), base.co[0].copy(), 1.0)]

            def own_number(self, base, co, faces, spot):
                return 0.0 if np.abs(co - base.co).sum() else 1.0  # the spot's own number gets better ...

            def run(self, base, settings, rough=False):
                yield 0.5
                return Candidate(base.co + 1e-4, exact=True)  # ... but the mesh as a whole does not

        co, faces = _grid(3)
        base = trial.make_base(co, faces)
        events = list(autofix.run(lambda: base, [(Cosmetic, None)]))
        self.assertNotIn("kept", [e.kind for e in events])
        self.assertEqual(events[-1].kind, "done")
        self.assertEqual(events[-1].words, autofix.NOTHING_KEPT)

    def test_summary_line_never_says_tidiness_30_to_30(self):
        al = fakebpy.load("autofix_live")
        S = autofix.Scores
        p = autofix.Proposal(Candidate(np.zeros((1, 3))), fixed=[Spot("bent", np.array([0]), np.zeros(3), 1.0)], before=S(30.0, 20.0, 10, 0), after=S(30.1, 20.0, 8, 0))
        rep = {"passes": [{"kept": True, "proposal": p}], "words": ""}
        text = al.head_words(rep)
        self.assertNotIn("Tidiness", text)
        self.assertIn("2 poles gone", text)
        rep = {"passes": [{"kept": False, "proposal": p}], "words": ""}
        self.assertEqual(al.head_words(rep), autofix.NOTHING_KEPT)


if __name__ == "__main__":
    unittest.main()
