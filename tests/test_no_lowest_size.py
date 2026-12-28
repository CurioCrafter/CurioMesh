# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A dense piece can go as small as the look allows: 1.0.1 never tried under 0.5 % of its triangles."""

import unittest

from fakebpy import load


class NoLowestSize(unittest.TestCase):
    def test_halves_down_to_a_few_triangles(self):
        A = load("autoretopo")
        low = A.smaller_shares(1_000_000, list(A.LEVELS))
        self.assertEqual(low, sorted(low))
        self.assertLess(low[-1], A.LEVELS[0])
        self.assertTrue(A.SMALLEST <= low[0] * 1_000_000 < 2 * A.SMALLEST)

    def test_small_and_empty_pieces_get_none(self):
        A = load("autoretopo")
        self.assertEqual(A.smaller_shares(2_400, list(A.LEVELS)), [])
        self.assertEqual(A.smaller_shares(5, []), [])


if __name__ == "__main__":
    unittest.main()
