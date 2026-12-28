# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The "What is it?" tiles: what each sets, and that Auto's choose() names one for each kind of mesh."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import profiles  # noqa: E402


class Assets(unittest.TestCase):
    def test_each_tile_gives_the_plan_table(self):
        want = {"SCAN": ("SCAN", "NORMAL_COLOR", True, True), "PROP": ("HARD", "NORMAL", True, True),
                "AI": ("GAME", "NORMAL_COLOR", True, True), "SCULPT": ("SCULPT", "OFF", False, False)}
        for key, (use, bake, lods, export) in want.items():
            s = profiles.asset_kind_settings(key)
            self.assertEqual((s["use"], s["bake"], s["lods"], s["export"]), (use, bake, lods, export), key)
            self.assertIn(use, profiles.PROFILES)  # a tile only sets a Use that exists
            self.assertIn(key, profiles.READY_KEY)

    def test_choose_names_a_tile_for_each_kind(self):
        free = 16.0
        cases = {
            "assembly": {"faces": 5000, "parts": 40, "biggest_part": 0.2, "flat": 0.0},
            "hard": {"faces": 5000, "parts": 1, "biggest_part": 1.0, "flat": 0.5},
            "scan": {"faces": 5000, "parts": 1, "biggest_part": 1.0, "flat": 0.01},
            "organic": {"faces": 5000, "parts": 1, "biggest_part": 1.0, "flat": 0.1},
        }
        got = {}
        for kind, facts in cases.items():
            c = profiles.choose(facts, free)
            self.assertEqual(c["kind"], kind)
            self.assertIn(c["asset"], profiles.ASSET_KINDS)
            got[kind] = c["asset"]
        self.assertEqual(got, {"assembly": "PROP", "hard": "PROP", "scan": "SCAN", "organic": "SCULPT"})

    def test_without_a_tile_the_use_decides(self):
        self.assertEqual(profiles.asset_for_use("SCAN"), "SCAN")
        self.assertEqual(profiles.asset_for_use("HARD"), "PROP")
        self.assertEqual(profiles.asset_for_use("ANIMATION"), "PROP")


if __name__ == "__main__":
    unittest.main()
