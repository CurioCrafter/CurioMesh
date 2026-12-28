# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Starting again on the same mesh with other settings never reuses parts measured the old way.
The key a part's sizes are stored under, from a real AutoJob on mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402


def barrel(sides=32, rows=16):
    """A closed, triangulated barrel with two hoops."""
    height = np.linspace(-1.5, 1.5, rows)
    radius = 1.0 - 0.1 * height**2 / 2.25 + 0.08 * (np.abs(np.abs(height) - 0.8) < 0.15)
    turn = np.arange(sides) * 2 * np.pi / sides
    points = [(r * np.cos(t), r * np.sin(t), z) for r, z in zip(radius, height) for t in turn] + [(0, 0, -1.5), (0, 0, 1.5)]
    faces = []
    for k in range(sides):
        n = (k + 1) % sides
        faces += [(len(points) - 2, n, k), (len(points) - 1, (rows - 1) * sides + k, (rows - 1) * sides + n)]
        for r in range(rows - 1):
            a, b = r * sides + k, r * sides + n
            faces += [(a, b, b + sides), (a, b + sides, a + sides)]
    return np.asarray(points, dtype=float), faces


class PieceKeys(unittest.TestCase):
    def setUp(self):
        self.auto = fakebpy.load("autoretopo")
        self.points, self.faces = barrel()

    def job(self, detail=6.0, **settings):
        return self.auto.AutoJob(self.points, self.faces, settings.pop("materials", [0] * len(self.faces)), detail, **settings)

    def test_what_changes_the_sizes_is_in_the_key_and_the_rest_is_not(self):
        ids = np.arange(len(self.faces))
        key = lambda **settings: self.job(**settings)._piece_key(ids, 0)  # noqa: E731
        base = key()
        for same in ({"detail": 3.0}, {"style": "BALANCED"}, {"tidy": True}, {"chords": True}, {"redo_rough": True}, {"tweak": {"rows": 1.0}}, {"parallel": True}):
            self.assertEqual(key(**same), base, same)
        for other in ({"output": "TRIS"}, {"output": "MIXED"}, {"method": "FIELD"}, {"methods": {0: "PAIRING"}}, {"hard": {"panels": True}}, {"hard": {"cylinders": True}}, {"materials": [1] * len(ids)}, {"target_faces": 500}):
            self.assertNotEqual(key(**other), base, other)
        self.assertEqual(key(method="PAIRING"), key(method="PAIRING", output="MIXED", hard={"panels": True}))  # none of these offer rebuilds
        self.assertNotEqual(key(method="FIELD"), key(method="FIELD", detail=3.0))


if __name__ == "__main__":
    unittest.main()
