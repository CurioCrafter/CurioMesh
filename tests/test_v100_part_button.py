# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Fix 3: Review Parts is a button that is always there, also with no bad spots.
The panel and the commit are the real code, run against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402


class PartEditing(unittest.TestCase):
    def test_review_parts_button_is_always_on(self):
        pn = fakebpy.load("panel")
        layout = mock.MagicMock()
        with mock.patch.dict(pn.segments.seg, {"reviewing": False}), mock.patch.object(pn, "tr", lambda text: text):
            pn.draw_review_button(layout, 1.5, 0)
            self.assertFalse(layout.row.return_value.enabled)  # Fix Bad Spots stays greyed out at 0
            layout = mock.MagicMock()
            pn.draw_parts_button(layout)
        row = layout.row.return_value
        self.assertIsNot(row.enabled, False)
        args, kwargs = row.operator.call_args
        self.assertEqual(args[0], "curiomesh.seg_review")
        self.assertEqual(kwargs["text"], "Review Parts")
        self.assertEqual(row.operator.return_value.mode, "PARTS")


if __name__ == "__main__":
    unittest.main()
