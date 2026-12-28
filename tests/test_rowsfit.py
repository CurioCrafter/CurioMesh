# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq.rowsfit import edges, fit_rows, folded, mended  # noqa: E402


class Brute:
    """Nearest point on triangles, the slow way."""

    def __init__(self, points, tris):
        self.a, self.b, self.c = (points[tris[:, k]] for k in range(3))

    def nearest(self, queries):
        at, face = np.empty_like(queries), np.empty(len(queries), dtype=np.int64)
        for start in range(0, len(queries), 200):
            q = queries[start : start + 200, None]
            a, e0, e1 = self.a[None], (self.b - self.a)[None], (self.c - self.a)[None]
            d = q - a
            g00, g01, g11 = (e0 * e0).sum(-1), (e0 * e1).sum(-1), (e1 * e1).sum(-1)
            h0, h1 = (d * e0).sum(-1), (d * e1).sum(-1)
            det = np.maximum(g00 * g11 - g01**2, 1e-30)
            v, w = (g11 * h0 - g01 * h1) / det, (g00 * h1 - g01 * h0) / det
            inside = (v >= 0) & (w >= 0) & (v + w <= 1)
            best = np.where(inside[..., None], a + v[..., None] * e0 + w[..., None] * e1, np.inf)
            away = np.where(inside, ((best - q) ** 2).sum(-1), np.inf)
            for p, r in ((self.a, self.b), (self.b, self.c), (self.c, self.a)):
                e = (r - p)[None]
                s = np.clip(((q - p) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0, 1)
                spot = p + s[..., None] * e
                far = ((spot - q) ** 2).sum(-1)
                closer = far < away
                best, away = np.where(closer[..., None], spot, best), np.where(closer, far, away)
            k = away.argmin(axis=1)
            rows = np.arange(len(k))
            at[start : start + 200], face[start : start + 200] = best[rows, k], k
        return at, face, np.linalg.norm(at - queries, axis=1)


def ball(n: int):
    """A cube of n x n quads a side, blown up to a ball."""
    line = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4)
    points, quads = [], []
    for axis in range(3):
        for side in (-1, 1):
            u, v = np.meshgrid(line, line, indexing="ij")
            p = np.empty((n + 1, n + 1, 3))
            p[..., axis], p[..., (axis + 1) % 3], p[..., (axis + 2) % 3] = side, u, v
            k = np.arange((n + 1) ** 2).reshape(n + 1, n + 1) + len(points) * (n + 1) ** 2
            f = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
            points.append(p.reshape(-1, 3))
            quads.append(f if side > 0 else f[:, ::-1])
    p = np.concatenate(points)
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    _, first, inverse = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    return p[first], inverse.reshape(-1)[np.concatenate(quads)]


def halves(q):
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


class RowsFitTests(unittest.TestCase):
    def test_a_fold_is_put_right_where_it_is(self):
        before, quads = ball(6)
        edge, uses, first, second = edges(quads)
        after = before * 1.1
        after[quads[0][0]] = after[quads[0][2]] * 1.3
        self.assertGreater(int(folded(after, quads).sum()), 0)
        out = mended(before, after, quads, edge, np.ones(len(before), dtype=bool), (first, second))
        self.assertEqual(int(folded(out, quads).sum()), 0)
        self.assertGreater(float((out == after).all(axis=1).mean()), 0.8)

    def test_lands_on_a_lopsided_ball_without_folds(self):
        fine, fine_quads = ball(12)
        fine = fine * [1.0, 1.3, 0.8]
        rows, quads = ball(5)
        out, note = fit_rows(rows * 0.9, [tuple(q) for q in quads], fine, halves(fine_quads), Brute, rounds=6)
        self.assertEqual(note, "")
        self.assertEqual(int(folded(out, quads).sum()), 0)
        off = lambda p: np.abs(np.linalg.norm(p[quads].mean(axis=1) / [1.0, 1.3, 0.8], axis=1) - 1.0).mean()  # noqa: E731
        self.assertLess(off(out), 0.02)

    def test_borders_stay_and_triangles_are_fine(self):
        fine, fine_quads = ball(10)
        rows, quads = ball(4)
        open_quads = quads[rows[quads].mean(axis=1)[:, 2] > -0.1]
        faces = [tuple(q) for q in open_quads[1:]] + [tuple(open_quads[0][[0, 1, 2]]), tuple(open_quads[0][[0, 2, 3]])]
        out, note = fit_rows(rows * 0.95, faces, fine, halves(fine_quads), Brute, rounds=3)
        self.assertEqual(note, "")
        found, uses, _a, _b = edges(open_quads)
        rim = np.unique(found[uses == 1])
        np.testing.assert_array_equal(out[rim], rows[rim] * 0.95)
        self.assertGreater(np.abs(out - rows * 0.95).max(), 0.01)

    def test_a_fit_that_folds_is_repaired_or_not_used(self):
        rows, quads = ball(4)
        import triadq.rowsfit as module

        real, module.untangled = module.untangled, lambda before, after, q: after * [1.0, 1.0, -1.0] * (after[:, :1] > 0) + after * (after[:, :1] <= 0)
        try:
            out, note = fit_rows(rows, [tuple(q) for q in quads], *(lambda p, q: (p, halves(q)))(*ball(6)), Brute, rounds=2)
        finally:
            module.untangled = real
        self.assertEqual(int(folded(out, quads).sum()), 0, note)

    def test_nothing_to_fit(self):
        rows, quads = ball(2)
        self.assertIn("nothing", fit_rows(rows, [], rows, halves(quads), Brute)[1])
        self.assertIn("nothing", fit_rows(rows, [tuple(q) for q in quads], rows, np.zeros((0, 3), int), Brute)[1])


if __name__ == "__main__":
    unittest.main()
