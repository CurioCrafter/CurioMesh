# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 4: the step strip hint matches what is happening.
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
        ctx = SimpleNamespace(scene=SimpleNamespace(curiomesh_guided=SimpleNamespace(use_auto=True)))
        state = {"applied": False, "auto_base": None, "res": None}
        with mock.patch.dict(pn.G.state, state), mock.patch.object(pn.G, "_source_mesh", return_value=object()), mock.patch.object(pn.G, "progress_info", return_value=None):
            self.assertEqual(pn.current_step(ctx), 2)  # Auto picked: Start is next, not "pick what it is for"
            self.assertIn("press Start", pn.step_hint(2))
        with mock.patch.dict(pn.G.state, state), mock.patch.object(pn.G, "_source_mesh", return_value=object()), mock.patch.object(pn.G, "progress_info", return_value=(0.4, "x")):
            self.assertEqual(pn.current_step(ctx), 2)
            self.assertNotIn("press Start", pn.step_hint(2))
            self.assertIn("searching", pn.step_hint(2))


if __name__ == "__main__":
    unittest.main()
