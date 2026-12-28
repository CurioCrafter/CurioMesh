# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 4: the step on screen matches what is happening: a search shows step 4 and no line telling you to press Start.
The panel and the commit are the real code, run against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402


class StepHints(unittest.TestCase):
    def test_hint_matches_what_is_happening(self):
        pn = fakebpy.load("panel")
        ctx = SimpleNamespace(object=None, scene=SimpleNamespace(curiomesh_flow="", curiomesh_guided=SimpleNamespace(use_auto=True)))
        state = {"applied": "", "applied_to": {}, "auto_base": None, "res": None}

        def words():
            layout = mock.MagicMock()
            with mock.patch.object(pn.overlay, "wrap_label") as said, mock.patch.object(pn.flow, "_compact", return_value=False):
                pn.flow.draw_strip(layout, ctx)
            return " ".join(call.args[1] for call in said.call_args_list)

        with mock.patch.dict(pn.G.state, state), mock.patch.object(pn.G, "_source_mesh", return_value=SimpleNamespace(name="A", type="NONE")), mock.patch.object(pn.G, "progress_info", return_value=None):
            self.assertEqual(pn.flow.step(ctx), pn.flow.ASSET)
            self.assertIn("Pick what your model is", words())
        with mock.patch.dict(pn.G.state, state), mock.patch.object(pn.G, "_source_mesh", return_value=SimpleNamespace(name="A", type="NONE")), mock.patch.object(pn.G, "progress_info", return_value=(0.4, "x")):
            self.assertEqual(pn.flow.step(ctx), pn.flow.MAKE)
            self.assertEqual(words(), "")  # the progress box says what is happening


if __name__ == "__main__":
    unittest.main()
