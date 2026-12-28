# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A bar with a hole drilled through it stays as wide at the hole as everywhere else when it is rebuilt along its length."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import special  # noqa: E402
from triadq.types import drain  # noqa: E402


def drilled_bar():
    """A 1 x 0.2 x 20 bar as triangles, with a square hole through its thin side from height 9 to 11."""
    xs, zs = [0.0, 0.3, 0.7, 1.0], [0.0, 3.0, 6.0, 9.0, 11.0, 14.0, 17.0, 20.0]
    solid = {(i, k) for i in range(3) for k in range(7)} - {(1, 3)}
    points, faces = {}, []

    def quad(*corners):
        a, b, c, d = (points.setdefault(p, len(points)) for p in corners)
        faces.extend([(a, b, c), (a, c, d)])

    for i, k in solid:
        x0, x1, z0, z1 = xs[i], xs[i + 1], zs[k], zs[k + 1]
        quad((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1))
        quad((x0, 0.2, z0), (x0, 0.2, z1), (x1, 0.2, z1), (x1, 0.2, z0))
        for (di, dk), side in (((-1, 0), ((x0, 0.0, z0), (x0, 0.0, z1), (x0, 0.2, z1), (x0, 0.2, z0))), ((1, 0), ((x1, 0.0, z0), (x1, 0.2, z0), (x1, 0.2, z1), (x1, 0.0, z1))),
                               ((0, -1), ((x0, 0.0, z0), (x0, 0.2, z0), (x1, 0.2, z0), (x1, 0.0, z0))), ((0, 1), ((x0, 0.0, z1), (x1, 0.0, z1), (x1, 0.2, z1), (x0, 0.2, z1)))):
            if (i + di, k + dk) not in solid:
                quad(*side)
    return np.asarray(list(points)), faces


class DrilledBar(unittest.TestCase):
    def test_no_pinch_at_the_hole(self):
        points, faces = drilled_bar()
        fits = [fit for fit in drain(special.fit_prism_steps(points, faces)) if np.ptp(fit["centres"], axis=0)[2] > 19.0]
        self.assertTrue(fits)
        for fit in fits:
            for size in (fit["wide"], fit["deep"]):
                self.assertGreater(size.min(), 0.99 * size.max())
            built = special.build_tube(fit, 0.06, 0.1)
            self.assertEqual({round(float(x), 6) for x in built[0][:, 0]}, {0.0, 1.0})


class LongerFoot(unittest.TestCase):
    def test_a_post_with_one_leg_longer_at_the_foot_keeps_its_thin_walls(self):
        # An L, 0.1 thick and 20 high, whose one leg is 1.7 long at the foot and 1 from height 1 up.
        def ring(leg, z):
            return [(x, y, z) for x, y in ((0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.1, 0.1), (0.1, leg), (0.0, leg))]
        heights = [0.0, 0.5, 1.0, 5.0, 10.0, 15.0, 20.0]
        points = np.asarray([p for z in heights for p in ring(1.7 if z < 1.0 else 1.0, z)])
        faces = [t for i in range(len(heights) - 1) for j in range(6) for a, b, c, d in ((6 * i + j, 6 * i + (j + 1) % 6, 6 * i + 6 + (j + 1) % 6, 6 * i + 6 + j),) for t in ((a, b, c), (a, c, d))]
        faces += [tuple(reversed(f)) for f in special._clip_ears(points[:6, :2])] + [tuple(36 + v for v in f) for f in special._clip_ears(points[36:, :2])]
        fits = [fit for fit in drain(special.fit_prism_steps(points, faces)) if np.ptp(fit["centres"], axis=0)[2] > 19.0]
        self.assertTrue(fits)
        for fit in fits:
            for section, path in special.PRISMS:
                built = special.build_tube(fit, section, path)
                if built is None:
                    continue
                foot = built[0][built[0][:, 2] < 0.5]
                self.assertLess(special._off_outline(foot[:, :2], points[:6, :2]), 1e-3)  # a hundredth of the wall
                self.assertAlmostEqual(float(foot[:, 1].max()), 1.7, 2)
            self.assertIsNotNone(special.build_tube(fit, *special.PRISMS[0]))


if __name__ == "__main__":
    unittest.main()
