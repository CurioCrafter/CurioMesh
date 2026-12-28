# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import headlayout as HL  # noqa: E402
from triadq.checks import folded_quads  # noqa: E402


def post(around=64, rows=40, radius=0.5, height=1.0):
    """A closed, triangulated round post: flat bottom at z = 0, flat top at z = height."""
    t = np.linspace(0, 2 * math.pi, around, endpoint=False)
    z = np.linspace(0, height, rows)
    ring = np.stack((np.cos(t), np.sin(t)), 1) * radius
    co = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, height])]
    for zz in z:
        co.extend(np.column_stack((ring, np.full(around, zz))))
    co = np.asarray(co)
    tris = []
    for k in range(rows - 1):
        for i in range(around):
            a, b = 2 + k * around + i, 2 + k * around + (i + 1) % around
            c, d = a + around, b + around
            tris += [(a, b, d), (a, d, c)]
    for i in range(around):
        tris.append((0, 2 + (i + 1) % around, 2 + i))
        top = 2 + (rows - 1) * around
        tris.append((1, top + i, top + (i + 1) % around))
    return co, np.asarray(tris)


class BodyStack(unittest.TestCase):
    def test_ring_stack_from_a_loop_to_a_bottom_grid(self):
        co, tris = post()
        acc = HL._Acc()
        n = 32
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        top = acc.adds(np.column_stack((0.5 * np.cos(t), 0.5 * np.sin(t), np.full(n, 0.8))), "head")
        spec = {"axis": (0.0, 0.0), "stem_top_z": 0.6, "stem_top_rz": (0.5, 0.6)}
        out = HL.build_body(acc, co, tris, top, spec, 0.06)
        faces = acc.faces
        self.assertTrue(all(len(f) == 4 for f in faces))
        use = {}
        for f in faces:
            for k in range(4):
                e = (min(f[k], f[(k + 1) % 4]), max(f[k], f[(k + 1) % 4]))
                use[e] = use.get(e, 0) + 1
        open_edges = [e for e, c in use.items() if c == 1]
        self.assertEqual(len(open_edges), n)  # only the top loop is open: every ring closed, the bottom capped
        self.assertTrue(all(c <= 2 for c in use.values()))
        self.assertEqual(out["cap"], (8, 8))
        self.assertEqual(int(folded_quads(np.asarray(acc.p), faces).sum()), 0)

    def test_band_units_never_touch(self):
        for n, m in ((26, 14), (32, 18), (20, 12), (9, 6)):
            k = (n - m) // 2
            units = HL._spread(k, m)
            self.assertEqual(len(units), k)
            self.assertTrue(all(b - a >= 2 for a, b in zip(units, units[1:])))
            self.assertTrue(all(1 <= u <= m - 2 for u in units))


if __name__ == "__main__":
    unittest.main()
