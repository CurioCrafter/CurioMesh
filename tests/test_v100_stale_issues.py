# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 1: the verdict and bad spots describe the mesh after a commit (tidylive.refresh_issues).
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
from triadq import issues  # noqa: E402
from triadq.trial import Candidate  # noqa: E402
from triadq.types import drain  # noqa: E402
import _nobvh  # noqa: E402  (no BVH outside Blender)


def _grid(n=4):
    co = np.array([(x, y, 0.0) for y in range(n + 1) for x in range(n + 1)], dtype=np.float64)
    faces = [(y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x) for y in range(n) for x in range(n)]
    return co, faces


class StaleIssues(unittest.TestCase):
    def test_commit_recounts_the_bad_spots_of_the_new_mesh(self):
        tl = fakebpy.load("tidylive")
        organize = fakebpy.load("organize")
        g = tl._g()
        co, faces = _grid()
        old = {"co": co, "faces": faces, "issues": {"totals": {"inward": 9}, "spots": []}, "issue_spots": [{"kinds": {"inward": 9}, "faces": [0], "center": (0, 0, 0), "radius": 1.0}]}
        saved = dict(g.state)
        g.state.update(auto_base={"out": old}, res=old, applied=False)
        try:
            no_bvh = mock.patch.multiple(fakebpy.load("triadq.checks"), crossing_pairs=_nobvh.checks.crossing_pairs, _overlapping_steps=_nobvh.checks._overlapping_steps, source_steps=_nobvh.checks.source_steps)  # no BVH outside Blender
            with no_bvh, mock.patch.object(tl.history, "before"), mock.patch.object(tl.history, "record"), mock.patch.object(organize, "cancel"), mock.patch.object(g, "state_source", return_value=None), mock.patch.object(tl, "_source", return_value=(None, None)):
                self.assertTrue(tl.commit(mock.MagicMock(), Candidate(co + (0.0, 0.0, 0.1), exact=True), "Square Up"))
            new = g.state["res"]
            self.assertIsNot(new, old)
            self.assertNotIn("issues_stale", new)  # background Blender: counted at once
            self.assertNotIn("inward", new["issues"]["totals"])  # the old mesh's count is gone
            self.assertFalse(any("inward" in s["kinds"] for s in new["issue_spots"]))
        finally:
            g.state.clear()
            g.state.update(saved)

    def test_stale_result_has_no_old_spots_while_it_is_counted(self):
        tl = fakebpy.load("tidylive")
        co, faces = _grid()
        res = {"co": co, "faces": faces, "issues": {"totals": {"crossing": 3}}, "issue_spots": [{"kinds": {"crossing": 3}}]}
        with mock.patch.object(tl.bpy.app, "background", False), mock.patch.object(tl.bpy.app.timers, "register"):
            tl.refresh_issues(res)
        self.assertTrue(res["issues_stale"])
        self.assertIsNone(res["issues"])
        self.assertNotIn("issue_spots", res)

    def test_recount_finds_what_is_wrong_now(self):
        co, faces = _grid()
        faces[5] = (faces[5][0], faces[5][1], faces[5][2], faces[5][2])  # a face with a repeated corner: flat
        spots, record = drain(issues.recount_steps(co, faces))
        self.assertTrue(spots)
        self.assertEqual(record["meta"]["faces"], len(faces))


if __name__ == "__main__":
    unittest.main()
