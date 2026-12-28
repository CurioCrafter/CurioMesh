# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Where recipes meet Auto Fix and History: a face with no parent takes no "recipe" mark from the last face, and a
History jump brings back the kept marks of that step. Real code against mocked bpy (tests/fakebpy.py)."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402
from triadq.trial import Candidate  # noqa: E402
from test_v100_stale_issues import _grid  # noqa: E402


class RecipeState(unittest.TestCase):
    def test_new_face_without_parent_is_not_a_recipe_quad(self):
        tl = fakebpy.load("tidylive")
        organize = fakebpy.load("organize")
        g = tl._g()
        co, faces = _grid()
        recipe = np.zeros(len(faces), dtype=bool)
        recipe[-1] = True  # the last face is one of a recipe's quads
        old = {"co": co, "faces": faces, "recipe": recipe}
        saved = dict(g.state)
        g.state.update(auto_base={"out": old}, res=old, applied=False)
        try:
            parent = np.arange(len(faces))
            parent[0] = -1  # Auto Fix's new face: no parent
            with mock.patch.object(tl.history, "before"), mock.patch.object(tl.history, "record"), mock.patch.object(organize, "cancel"), mock.patch.object(g, "state_source", return_value=None), mock.patch.object(tl, "_source", return_value=(None, None)), mock.patch.object(tl, "refresh_issues"):
                self.assertTrue(tl.commit(mock.MagicMock(), Candidate(co, faces=list(faces), parent=parent, exact=True), "Rows"))
            got = g.state["res"]["recipe"]
            self.assertFalse(got[0])
            self.assertTrue(got[-1])
        finally:
            g.state.clear()
            g.state.update(saved)

    def test_history_jump_brings_back_the_kept_marks(self):
        hist = fakebpy.load("history")
        ts = types.SimpleNamespace(recipe_marks='{"Face Layout": {}}')
        scene = types.SimpleNamespace(curiomesh_tools=ts, curiomesh_guided=None, get=lambda k, d=None: d)
        context = types.SimpleNamespace(scene=scene)
        g = hist._g()
        saved = dict(g.state)
        g.state.update(auto_base=None, res=None)
        try:
            with mock.patch.object(g, "state_source", return_value=None):
                snap = hist.snapshot(context)
                self.assertEqual(snap["recipe_marks"], '{"Face Layout": {}}')
                ts.recipe_marks = '{"Face Layout": {}, "Rings Round": {}}'  # a later Apply kept more marks
                hist.restore(context, snap, sliders=True)  # a History jump back
            self.assertEqual(ts.recipe_marks, '{"Face Layout": {}}')
        finally:
            g.state.clear()
            g.state.update(saved)


if __name__ == "__main__":
    unittest.main()
