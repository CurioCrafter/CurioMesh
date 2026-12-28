# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import faceskeleton as FS  # noqa: E402
from triadq import patchfill  # noqa: E402
from triadq.checks import folded_quads  # noqa: E402


def dome(n=61, size=6.0):
    """A gentle dome z = 0.3 cos(...) seen from +z: a stand-in face, eyes 1 apart near the middle."""
    u = np.linspace(-size / 2, size / 2, n)
    x, y = np.meshgrid(u, u, indexing="ij")
    z = 0.3 * np.cos(np.clip(np.hypot(x, y) / size * np.pi, 0, np.pi / 2))
    co = np.stack((x, y, z), -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).reshape(-1)
    tris = np.vstack((np.stack((a, a + n, a + n + 1), 1), np.stack((a, a + n + 1, a + 1), 1)))
    return co, tris


def valence(faces, count):
    seen, border = {}, np.zeros(count, bool)
    for f in faces:
        for k in range(4):
            e = tuple(sorted((f[k], f[(k + 1) % 4])))
            seen[e] = seen.get(e, 0) + 1
    deg = np.zeros(count, int)
    for (a, b), c in seen.items():
        deg[a] += 1
        deg[b] += 1
        if c == 1:
            border[a] = border[b] = True
    return deg, border


class FaceSkeletonTests(unittest.TestCase):
    def test_mirrored_layout_counts_match(self):
        data = FS.load_skeleton()
        self.assertIn("cheek_R", data["patches"])
        want = {k: 7.3 for k in {e["n"] for e in data["edges"].values()} | {p["rows"] for p in data["patches"].values() if "rows" in p}}
        counts = FS.solve_counts(want, {k: 1.0 for k in want}, data)
        self.assertEqual(FS.check_counts(counts, data), [])
        self.assertGreaterEqual(counts["Ke"], 5)  # the eyes get their rings first

    def test_face_on_a_dome(self):
        co, tris = dome()
        marks = {"eye_L": [0.5, 0.0, 0.3], "eye_R": [-0.5, 0.0, 0.3], "nose_tip": [0.0, -0.35, 0.3], "mouth_L": [0.25, -0.73, 0.3],
                 "mouth_R": [-0.25, -0.73, 0.3], "chin": [0.0, -1.06, 0.3]}
        centre = int(np.argmin(np.linalg.norm(co - [0, -0.35, 0.3], axis=1)))
        chart = FS.Chart(co, tris, centre, 2.6)
        placed = FS.Placed(FS.load_skeleton(), chart, marks)
        counts, _h = FS.choose_counts(placed, 900)
        out = patchfill.build(placed, counts)
        faces = out["faces"]
        self.assertTrue(abs(len(faces) - 900) < 200)
        self.assertEqual(int(folded_quads(out["co"], faces).sum()), 0)
        deg, border = valence(faces, len(out["co"]))
        poles = int(((deg != 4) & ~border).sum())
        # 4 per closed middle (2 eyes, mouth) and the 16 named family ends: nothing else.
        self.assertEqual(poles, 12 + 16)
        rows = {(p, r) for p, r in zip(out["face_patch"], out["face_row"]) if p == "eye_L"}
        self.assertEqual(len(rows), counts["Ke"])


if __name__ == "__main__":
    unittest.main()
