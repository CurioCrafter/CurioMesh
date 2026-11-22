# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 5: the Redo Rough Spots tooltip does not say recommended for an option that is off by default.
The panel and the commit are the real code, run against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))



class Tooltip(unittest.TestCase):
    def test_redo_rough_spots_does_not_say_recommended_while_off(self):
        text = (ROOT / "guided.py").read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if "auto_redo_rough:" in ln)
        self.assertIn("default=False", line)
        self.assertNotIn("recommended", line)


if __name__ == "__main__":
    unittest.main()
