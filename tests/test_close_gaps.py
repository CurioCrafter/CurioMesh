# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Close Small Gaps: the reducer may close tiny tunnels, and only those, and never loses a wall or the whole mesh."""

import hashlib
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gamelod  # noqa: E402
import turbo  # noqa: E402

# The mesh of `plate()` at 300 triangles, as the core made it before gaps could close (int/1.1, 23 Dec 2026).
TODAY = "0fc278d063898f8de5e9b09dc451d2f20a0c5fbc9dd3fb770bf4efc54b81d2b6"


def box(low, high, cells):
    """(points, triangles) of a closed box, `cells` = squares along x, y, z."""
    points, tris = {}, []
    low, high = np.asarray(low, float), np.asarray(high, float)

    def at(p):
        return points.setdefault(tuple(p), len(points))

    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, cells[axis]):
            for i in range(cells[u]):
                for j in range(cells[v]):
                    quad = []
                    for a, b in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = [0, 0, 0]
                        p[axis], p[u], p[v] = side, i + a, j + b
                        quad.append(at(p))
                    a, b, c, d = quad if side else quad[::-1]
                    tris += [(a, b, c), (a, c, d)]
    return low + np.array(list(points), float) / cells * (high - low), np.array(tris)


def plate(holes, xs=None, thick=0.05):
    """A closed flat plate on grid lines `xs` (both ways) with a square tunnel through each cell in `holes`."""
    xs = np.linspace(0, 1, 25) if xs is None else np.asarray(xs, float)
    n, m = len(xs) - 1, len(xs)
    solid = np.ones((n + 2, n + 2), bool)
    solid[[0, -1]] = solid[:, [0, -1]] = False
    for i, j in holes:
        solid[i + 1, j + 1] = False
    points = np.array([(x, y, z) for z in (thick, 0.0) for x in xs for y in xs])
    tris = []
    for i in range(n):
        for j in range(n):
            if not solid[i + 1, j + 1]:
                continue
            a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1
            under = m * m
            tris += [(a, b, c), (a, c, d), (a + under, c + under, b + under), (a + under, d + under, c + under)]
            for di, dj, x, y in ((0, -1, a, b), (1, 0, b, c), (0, 1, c, d), (-1, 0, d, a)):
                if not solid[i + 1 + di, j + 1 + dj]:
                    tris += [(x, x + under, y + under), (x, y + under, y)]
    used, tris = np.unique(np.array(tris), return_inverse=True)
    return points[used], tris.reshape(-1, 3)


TINY = [(i, j) for i in range(2, 23, 4) for j in range(2, 23, 4)]  # 36 tunnels


def level(run, wanted, how="level_owned"):
    points, tris, *rest = getattr(run, how)(wanted)
    return (np.asarray(points).reshape(-1, 3), np.asarray(tris).reshape(-1, 3), *map(np.asarray, rest))


def uses(tris):
    e = np.sort(np.vstack((tris[:, :2], tris[:, 1:], tris[:, [2, 0]])), axis=1)
    return np.unique(e, axis=0, return_counts=True)[1]


def away(points, tris, spots):
    tree = turbo.face_tree(points, [tuple(t) for t in tris.tolist()])
    return tree.nearest(spots)[2]


@unittest.skipUnless(turbo.closes_gaps(), "needs a native core that can close gaps (build native/)")
class CloseGaps(unittest.TestCase):
    def sound(self, points, tris):
        self.assertGreater(len(tris), 0)
        self.assertTrue(np.isfinite(points).all())
        self.assertTrue(((tris >= 0) & (tris < len(points))).all())
        self.assertTrue(((tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])).all())

    def test_off_is_todays_reducer(self):
        run = turbo.reducer(*plate(TINY), None, 4)
        self.assertEqual(hashlib.sha256(b"".join(np.asarray(x).tobytes() for x in run.level_owned(300))).hexdigest(), TODAY)

    def test_tunnels_close_and_the_plate_stays(self):
        points, tris = plate(TINY)
        floor = turbo.reducer(points, tris, None, 4).smallest()
        run = turbo.reducer(points, tris, None, 4, math.inf)
        wanted = floor // 2
        co, out, owner, at, wide = level(run, wanted, "level_closed")
        self.sound(co, out)
        self.assertLessEqual(len(out), wanted)
        self.assertLess(away(co, out, points).max(), 0.01)  # a quarter of a tunnel's width
        self.assertGreater(len(wide), 0)
        self.assertLessEqual(len(wide), len(TINY))
        middles = np.array([((i + 0.5) / 24, (j + 0.5) / 24) for i, j in TINY])
        off = np.linalg.norm(at.reshape(-1, 3)[:, None, :2] - middles[None], axis=2).min(axis=1)
        self.assertLess(off.max(), 1.5 / 24)  # each is where a tunnel was
        self.assertTrue((owner < len(tris)).all())
        again = turbo.reducer(points, tris, None, 4, math.inf)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(run.level_closed(wanted), again.level_closed(wanted))))
        for size in (300, 40, 0):  # every size from the one run
            self.sound(*level(run, size)[:2])

    def test_a_gap_over_the_limit_stays_open(self):
        xs = np.r_[np.linspace(0, 0.3, 13), np.linspace(0.6, 1, 13)]  # one square 0.3 wide between them
        points, tris = plate([(12, 12), (3, 3), (3, 8), (8, 3), (20, 20), (20, 5)], xs)
        run = turbo.reducer(points, tris, None, 4, 0.06)
        co, out, _, at, wide = level(run, 24, "level_closed")
        self.sound(co, out)
        self.assertLessEqual(wide.max(initial=0.0), 0.06)
        self.assertGreater(away(co, out, np.array([[0.45, 0.45, 0.025]]))[0], 0.08)
        self.assertGreater(np.linalg.norm(at.reshape(-1, 3)[:, :2] - 0.45, axis=1).min(initial=1.0), 0.1)
        # nor may tunnels just over the limit shrink a little first and then close
        just_over = plate([(i, j) for i in range(1, 22, 3) for j in range(1, 22, 3)])
        self.assertEqual(len(level(turbo.reducer(*just_over, None, 4, 0.04), 0, "level_closed")[4]), 0)

    def test_a_thin_wall_and_a_near_piece_survive(self):
        points, tris = box((0, 0, 0), (1, 0.01, 1), (8, 1, 8))
        crumb, more = box((1.05, 0, 0), (1.06, 0.01, 0.01), (2, 2, 2))
        co, out = level(turbo.reducer(np.vstack((points, crumb)), np.vstack((tris, more + len(points))), None, 1, math.inf), 12)[:2]
        self.sound(co, out)
        self.assertLess(np.abs(np.ptp(co, axis=0) - (1, 0.01, 1)).max(), 0.02)  # the crumb went, the wall didn't
        # a sheet whose two big triangles lie on a box while the rest stands away from it is not free to drop
        points, tris = box((0, 0, -0.1), (1, 1, 0), (1, 1, 1))
        rows = [((0, 1, 0), (1, 1, 0))] + [((0, 1 + k / 12, k / 12), (1, 1 + k / 12, k / 12)) for k in range(1, 13)]
        sheet = np.array([(0, 0, 0), (1, 0, 0)] + [p for row in rows for p in row], float)
        strip = np.array([t for k in range(13) for t in ((2 * k, 2 * k + 1, 2 * k + 3), (2 * k, 2 * k + 3, 2 * k + 2))])
        co, out = level(turbo.reducer(np.vstack((points, sheet)), np.vstack((tris, strip + len(points))), None, 1, math.inf), 18)[:2]
        self.assertLess(away(co, out, sheet).max(), 0.05)

    def test_clean_surfaces_for_quads(self):
        run = turbo.reducer(*plate(TINY), None, 4, math.inf)
        crowded = 0
        for size in range(120, 400, 40):
            crowded += int((uses(level(run, size)[1]) > 2).sum())
            co, out = level(run, size, "level")
            self.sound(co, out)
            self.assertTrue((uses(out) == 2).all())  # closed in, closed out
        self.assertGreater(crowded, 0)  # or this proves nothing

    def test_locked_points_stay(self):
        points, tris = plate(TINY)
        locked = np.zeros(len(points), bool)
        locked[::40] = True
        found = {tuple(p) for p in level(turbo.reducer(points, tris, locked, 4, math.inf), 100)[0].tolist()}
        self.assertTrue(all(tuple(p) in found for p in points[locked].tolist()))

    def test_uvs_and_materials_come_through(self):
        points, tris = plate(TINY)
        half = len(tris)
        points, tris = np.vstack((points, points + (2, 0, 0))), np.vstack((tris, tris + len(points)))
        material = np.repeat((0, 1), half)
        layers = {"uv:UVMap": points[tris][:, :, :2] * (0.5, 1.0)}
        floor = turbo.reducer(points, tris, None, 4).smallest()
        (one,), info = gamelod.reduce_levels(points, tris, layers, [floor // 2], material=material, close_gaps=math.inf)
        self.assertLessEqual(len(one["tris"]), floor // 2)
        self.assertGreater(len(one["gaps_wide"]), 0)
        corners = one["co"][one["tris"]]
        self.assertLess(np.abs(one["layers"]["uv:UVMap"] - corners[:, :, :2] * (0.5, 1.0)).max(), 0.5 / 24 + 1e-6)  # in a closed tunnel: its rim's UV
        self.assertTrue((material[one["owner"]] == (corners[:, :, 0].mean(axis=1) > 1.5)).all())
        self.assertEqual(info["notes"], [])

    def test_bad_input(self):
        points, tris = plate(TINY)
        for bad in (math.nan, math.inf, 1e200):
            broken = points.copy()
            broken[7, 1] = bad
            with self.assertRaisesRegex(ValueError, "impossible position"):
                turbo.reducer(broken, tris, None, 4, math.inf)
        for wrong in (-1.0, math.nan):
            with self.assertRaisesRegex(ValueError, "0 or more"):
                turbo.reducer(points, tris, None, 4, wrong)
        none = np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        self.assertEqual(len(level(turbo.reducer(*none, None, 4, math.inf), 10)[1]), 0)
        one = np.eye(3), np.array([[0, 1, 2]])
        self.assertEqual(level(turbo.reducer(*one, None, 0, math.inf), 0)[1].tolist(), [[0, 1, 2]])
        flat = np.zeros((3, 3)), np.array([[0, 1, 2]])  # all in one place
        self.assertEqual(len(level(turbo.reducer(*flat, None, 0, math.inf), 0)[1]), 1)
        twice = points, np.vstack((tris, tris))  # every face doubled
        self.sound(*level(turbo.reducer(*twice, None, 1, math.inf), 50)[:2])


if __name__ == "__main__":
    unittest.main()
