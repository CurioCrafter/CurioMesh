# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2025-2026 Andrew Rainsberger and CurioMesh contributors

import importlib.util
import sys
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("cm_verdict", Path(__file__).resolve().parents[1] / "verdict.py")
V = importlib.util.module_from_spec(_spec)
sys.modules["cm_verdict"] = V
_spec.loader.exec_module(V)


class VerdictTest(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(V.verdict("Animation", 6000, 1.5, 1.5, 0, 0), ("GOOD", "Good for animation"))
        self.assertEqual(V.verdict("Game Asset", 6000, 7.0, 6.0, 0, 0)[0], "GOOD")  # within 1.2 x asked
        self.assertEqual(V.verdict("Game Asset", 6000, 8.0, 6.0, 0, 0)[0], "CHECK")
        self.assertEqual(V.verdict("Game Asset", 6000, 13.0, 6.0, 0, 0)[0], "BAD")
        self.assertEqual(V.verdict("Game Asset", 1000, 1.0, 6.0, 3, 1), ("CHECK", "Check 1 spot"))
        self.assertEqual(V.verdict("Game Asset", 1000, 1.0, 6.0, 6, 2), ("BAD", "2 spots with bad faces left"))

    def test_heavier_than_source_says_so(self):
        self.assertEqual(V.verdict("Game Asset", 3000, 1.0, 6.0, 0, 0, 2500), ("CHECK", V.HEAVIER))
        self.assertEqual(V.verdict("Game Asset", 2000, 1.0, 6.0, 0, 0, 2500)[0], "GOOD")

    def test_face_count_aim_ignores_change(self):
        self.assertEqual(V.verdict("Low Poly", 500, 40.0, None, 0, 0)[0], "GOOD")

    def test_serious_and_bands(self):
        self.assertEqual(V.serious_count({"inward": 2, "folded_over": 1, "sliver": 50}), 3)
        self.assertEqual(V.serious_count(None), 0)
        self.assertEqual(V.tidiness_words(10), "rough")
        self.assertEqual(V.tidiness_words(56), "like a quick hand retopo")
        self.assertEqual(V.tidiness_words(95), "hand-made rows")

    def test_ready_each_class(self):
        good = dict(view_change_pct=1.0, asked=1.5, serious_per_1000=0.0, spots=0, has_uvs=True, has_normal_map=True,
                    shading_share=98.0, hard_edges_kept=True, quad_share=100.0, poles_per_100=0.5, size_spread=0.3)

        def r(a, **kw):
            return V.ready(a, {**good, **kw})

        self.assertEqual(r("scan")[:2], ("YES", "Fit for a scan asset: yes"))
        self.assertEqual(r("scan", spots=2), ("CHECK", "Fit for a scan asset: check", ["Check 2 spots"]))
        self.assertEqual(r("scan", has_normal_map=False), ("NOT_YET", "Fit for a scan asset: not yet. No normal map.", ["No normal map"]))
        self.assertEqual(r("game_prop")[0], "YES")
        self.assertEqual(r("game_prop", shading_share=93.0)[0], "CHECK")
        self.assertEqual(r("game_prop", has_uvs=False)[1], "Fit for a game prop: not yet. No UVs.")
        self.assertEqual(r("ai_export")[0], "YES")
        self.assertEqual(r("ai_export", view_change_pct=2.0)[0], "CHECK")
        self.assertEqual(r("ai_export", serious_per_1000=9.0)[0], "NOT_YET")
        self.assertEqual(r("sculpt")[:2], ("YES", "Fit to sculpt on: yes"))
        self.assertEqual(r("sculpt", poles_per_100=4.0)[0], "CHECK")
        self.assertEqual(r("sculpt", quad_share=80.0)[0], "NOT_YET")

    def test_ready_rock_and_unknowns(self):
        rock = dict(view_change_pct=1.0, asked=1.5, has_uvs=True, shading_share=98.0, hard_edges_kept=True,
                    poles_per_100=30.0, quad_share=40.0)  # bad edge flow, still a fine prop
        self.assertEqual(V.ready("game_prop", rock)[0], "YES")
        self.assertEqual(V.ready("game_prop", {**rock, "has_uvs": None})[0], "CHECK")  # unmeasured is never "yes"
        self.assertEqual(V.ready("scan", {})[0], "CHECK")
        self.assertEqual(V.ready("nonsense", {})[0], "CHECK")
        self.assertLessEqual(len(V.ready("game_prop", {"view_change_pct": 9, "asked": 1, "has_uvs": False, "shading_share": 50})[2]), 2)


if __name__ == "__main__":
    unittest.main()
