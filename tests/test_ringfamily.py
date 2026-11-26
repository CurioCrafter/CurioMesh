# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import ringfamily as RF  # noqa: E402
from triadq.checks import folded_quads  # noqa: E402
from triadq.patterns import Topology  # noqa: E402


def sheet(n=41, size=2.0, height=None):
    """A triangulated square sheet z = height(x, y), centred on the origin."""
    u = np.linspace(-size / 2, size / 2, n)
    x, y = np.meshgrid(u, u, indexing="ij")
    z = np.zeros_like(x) if height is None else height(x, y)
    co = np.stack((x, y, z), -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).reshape(-1)
    tris = np.vstack((np.stack((a, a + n, a + n + 1), 1), np.stack((a, a + n + 1, a + 1), 1)))
    return co, tris


def tube(around=48, along=40, radius=0.5, length=3.0):
    t = np.linspace(0, 2 * np.pi, around, endpoint=False)
    z = np.linspace(0, length, along)
    co = np.stack((radius * np.cos(t)[None].repeat(along, 0), radius * np.sin(t)[None].repeat(along, 0), z[:, None].repeat(around, 1)), -1).reshape(-1, 3)
    tris = []
    for k in range(along - 1):
        for j in range(around):
            a, b, c, d = k * around + j, k * around + (j + 1) % around, (k + 1) * around + (j + 1) % around, (k + 1) * around + j
            tris += [(a, b, c), (a, c, d)]
    return co, np.asarray(tris)


def ball(rings=40, around=64):
    """A UV sphere of radius 1 with poles at z = +-1."""
    pts = [(0, 0, 1)]
    for k in range(1, rings):
        th = np.pi * k / rings
        pts += [(np.sin(th) * np.cos(p), np.sin(th) * np.sin(p), np.cos(th)) for p in np.linspace(0, 2 * np.pi, around, endpoint=False)]
    pts.append((0, 0, -1))
    tris, last = [], len(pts) - 1
    for j in range(around):
        tris.append((0, 1 + j, 1 + (j + 1) % around))
        tris.append((last, 1 + (rings - 2) * around + (j + 1) % around, 1 + (rings - 2) * around + j))
    for k in range(rings - 2):
        for j in range(around):
            a, b = 1 + k * around + j, 1 + k * around + (j + 1) % around
            tris += [(a, a + around, b + around), (a, b + around, b)]
    return np.asarray(pts, float), np.asarray(tris)


class RingFamilyTest(unittest.TestCase):
    def check_grid(self, fam, n, k):
        self.assertEqual(fam.rings, k, fam.stop)
        self.assertEqual(fam.quads.shape, (n * k, 4))
        self.assertTrue(all(fam.closed))
        self.assertEqual(int(np.count_nonzero(folded_quads(fam.points, fam.quads.tolist()))), 0)
        topo = Topology(fam.points, fam.quads.tolist())
        self.assertEqual(int((topo.poles & ~topo.border).sum()), 0)  # no pole inside

    def test_nearest_vertex_grid_matches_measuring_every_point(self):
        rng = np.random.default_rng(3)
        t = rng.uniform(0, 2 * np.pi, (20000, 2))
        co = np.stack([np.cos(t[:, 0]) * (2 + np.cos(t[:, 1])), np.sin(t[:, 0]) * (2 + np.cos(t[:, 1])), np.sin(t[:, 1])], 1)
        co = np.concatenate([co, co[:50]])  # exact twins: the lowest index wins, as before
        q = np.concatenate([co[:300] + rng.normal(0, 0.01, (300, 3)), rng.uniform(-6, 6, (300, 3)), co[20000:20050]])
        self.assertTrue(np.array_equal(RF._nearest_vertex(co, q), RF._nearest_vertex_all(co, q)))

    def test_plane_point_seed_rings_are_circles(self):
        co, tris = sheet()
        fam = RF.build(co, tris, RF.Seed("point", [0.0, 0.0, 0.0]), 16, 4, growth=1.2, reach=0.7)
        self.check_grid(fam, 16, 4)
        radii = np.linalg.norm(fam.points[:, :2], axis=1).reshape(5, 16)
        self.assertLess(float((radii.std(1) / radii.mean(1)).max()), 0.05)  # every ring is a circle
        np.testing.assert_allclose(radii.mean(1)[-1], 0.7, rtol=0.06)
        steps = np.diff(radii.mean(1))
        self.assertTrue(np.all(steps[1:] / steps[:-1] > 1.05))  # bands grow outward

    def test_cylinder_tube_mode(self):
        co, tris = tube()
        a = RF.section(co, tris, [0.5, 0, 0.5], [0, 0, 1])
        b = RF.section(co, tris, [0.5, 0, 2.5], [0, 0, 1])
        fam = RF.build(co, tris, RF.Seed("curve", a), 12, 8, growth=1.0, end=RF.Seed("curve", b))
        self.check_grid(fam, 12, 8)
        z = fam.points[:, 2].reshape(9, 12)
        self.assertLess(float(z.std(1).max()), 0.03)  # every ring goes straight round the tube
        np.testing.assert_allclose(z.mean(1), np.linspace(0.5, 2.5, 9), atol=0.05)

    def test_tube_spokes_do_not_twist(self):
        co, tris = tube()
        a = RF.section(co, tris, [0.5, 0, 0.5], [0, 0, 1])
        b = RF.section(co, tris, [0.5, 0, 2.5], [0, 0.4, 1])  # an end cut at a slant
        fam = RF.build(co, tris, RF.Seed("curve", a), 12, 8, growth=1.0, end=RF.Seed("curve", b))
        g = fam.points.reshape(fam.rings + 1, 12, 3)
        turn = np.degrees(np.angle(np.exp(1j * (np.arctan2(g[..., 1], g[..., 0]) - np.arctan2(g[:1, :, 1], g[:1, :, 0])))))
        self.assertLess(float(np.abs(turn).max()), 3.0)  # every spoke keeps its angle round the tube

    def test_sphere_cap(self):
        co, tris = ball()
        fam = RF.build(co, tris, RF.Seed("point", [0, 0, 1.0]), 20, 5, growth=1.15, reach=1.2)
        self.check_grid(fam, 20, 5)
        polar = np.arccos(np.clip(fam.points[:, 2], -1, 1)).reshape(6, 20)  # geodesic distance from the top
        self.assertLess(float(polar.std(1).max()), 0.03)
        np.testing.assert_allclose(polar.mean(1)[-1], 1.2, rtol=0.06)

    def test_dimple_curve_seed(self):
        co, tris = sheet(height=lambda x, y: -0.3 * np.exp(-(x * x + y * y) / 0.08))
        t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        curve = np.stack((0.15 * np.cos(t), 0.1 * np.sin(t), np.zeros_like(t)), 1)
        fam = RF.build(co, tris, RF.Seed("curve", curve), 16, 4, growth=1.2, reach=0.5)
        self.check_grid(fam, 16, 4)
        r = np.linalg.norm(fam.points[:, :2], axis=1).reshape(5, 16)
        self.assertTrue(np.all(np.diff(r.mean(1)) > 0))  # rings go outward, away from the curve's inside

    def test_border_seed_and_stop_at_border(self):
        co, tris = sheet()
        keep = np.linalg.norm(co[tris].mean(1)[:, :2], axis=1) > 0.2  # a round hole
        tris = tris[keep]
        fam = RF.build(co, tris, RF.Seed("border", [0.2, 0, 0]), 16, 6, growth=1.2, reach=3.0)
        self.assertEqual(fam.stop, "border")  # runs into the sheet's edge before the reach
        self.assertGreaterEqual(fam.rings, 2)
        self.assertEqual(int(np.count_nonzero(folded_quads(fam.points, fam.quads.tolist()))), 0)


if __name__ == "__main__":
    unittest.main()
