# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Join Time (triadq/recipes.py): Keep going's look for a join stops when its time runs out, shows the best so far, and
goes on from the very try it stopped at; the card's words move with the tries."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import recipes as R  # noqa: E402
from triadq import trial as T  # noqa: E402


class _FakeJoin:
    """facejoin.prepare/finish and the guards stood in for: every collar size refuses, fewer crossing faces at first."""

    def __init__(self):
        self.made = []

    def prepare(self, *_a):
        return SimpleNamespace(wanted=100, collar=50, locked=60, triangles=140)

    def finish(self, _prep, wanted):
        self.made.append(wanted)
        return SimpleNamespace(taken=None, final=False, holes=[], why="")

    def guarded(self, _base, j):
        n = max(2, 9 - len(self.made))
        return None, n, f"The new quads would pass through {n} other faces."


class JoinTime(unittest.TestCase):
    def setUp(self):
        self.fake = _FakeJoin()
        self.saved = (R.facejoin.prepare, R.facejoin.finish, R._guarded)
        R.facejoin.prepare, R.facejoin.finish, R._guarded = self.fake.prepare, self.fake.finish, self.fake.guarded
        self.base = SimpleNamespace(co=np.zeros((0, 3)), faces=[], project=None, pick={"source": (np.zeros((3, 3)), np.array([[0, 1, 2]]))})

    def tearDown(self):
        R.facejoin.prepare, R.facejoin.finish, R._guarded = self.saved

    def test_paused_sweep_goes_on_from_where_it_stopped(self):
        whole = R.joined(self.base, None, None, 1, True)
        sizes = list(self.fake.made)
        self.fake.made.clear()
        ctl, out = {}, {"pause": True}
        gen = R.sweep(self.base, None, None, 1, True, None, lambda: False, lambda: out["pause"] and ctl.get("tries", 0) >= 3, ctl)
        next(gen)  # the time ran out after three tries
        self.assertEqual(ctl["tries"], 3)
        self.assertEqual(R.progress_words(ctl), "tried 3 joins, best so far: 6 crossing faces")
        self.assertIn("ran out after 3 joins; best so far: 6 crossing faces. Click Keep going", R.paused_words(ctl, 600.0))
        out["pause"] = False
        with self.assertRaises(StopIteration) as done:
            next(gen)
        cand, j, _w = done.exception.value
        self.assertIsNone(cand)
        self.assertEqual(self.fake.made, sizes)  # every size once, none tried again
        self.assertEqual((j.tries, j.why), (whole[1].tries, whole[1].why))

    def test_run_pauses_and_keep_going_resumes(self):
        class Fake(R.RingsRound):
            def patch(self, *_a):
                return np.zeros((0, 3)), [], {"rings": 1, "spokes": 8}

        co = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
        base = T.make_base(co, [(0, 1, 2, 3)], pick={"source": (co, np.array([[0, 1, 2], [0, 2, 3]]))})
        tr = Fake()
        settings = dict(tr.defaults, marks=json.dumps({"centre": [0.5, 0.5, 0.0], "reach": [0.9, 0.5, 0.0]}), keep_going=True, join_seconds=1e-9)
        first = T.finish(tr.run(base, settings))
        self.assertIn("Join Time (1e-09 s) ran out after 1 join", first.refusal)
        self.assertTrue(tr.goes_on(base, settings, "keep_going"))
        again = T.finish(tr.run(base, dict(settings, join_seconds=0.0)))  # 0: no time limit; on from the second size
        self.assertIn("Kept as it was", again.refusal)
        self.assertEqual(sorted(self.fake.made), sorted(set(self.fake.made)))  # each size once: none tried again
        self.assertEqual(len(self.fake.made), 9)
        self.assertFalse(tr.goes_on(base, settings, "keep_going"))


if __name__ == "__main__":
    unittest.main()
