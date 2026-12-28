# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""gamelod: LODs that keep UVs, a second UV layer of flat ids and vertex colours, fast, closed in and closed out.

The mesh is a bumpy torus: closed, with one UV island that meets itself along two seams (the hard case for reading UVs
back), a second UV layer that holds one flat id per quarter (like limb ids), and smooth vertex colours (like wind).
"""

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gamelod  # noqa: E402
import turbo  # noqa: E402
from triadq import seen  # noqa: E402

CORE = turbo.native()
SPEED_BUDGET = 20.0  # seconds for 120,000 triangles to three sizes; about 6 s alone on the 2026 dev PC


def torus(around: int, across: int):
    """(points, triangles, layers) of a closed bumpy torus of 2 * around * across triangles."""
    i, j = np.meshgrid(np.arange(around), np.arange(across), indexing="ij")

    def place(u, v):
        theta, phi = 2 * np.pi * u, 2 * np.pi * v
        r = 0.35 + 0.03 * np.sin(7 * theta) * np.sin(5 * phi)
        return np.stack(((1 + r * np.cos(phi)) * np.cos(theta), (1 + r * np.cos(phi)) * np.sin(theta), r * np.sin(phi)), axis=-1)

    co = place(i / around, j / across).reshape(-1, 3)

    def point(a, b):
        return (a % around) * across + (b % across)

    quads = np.stack((point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)), axis=-1).reshape(-1, 4)
    grid = np.stack((np.stack((i, j), -1), np.stack((i + 1, j), -1), np.stack((i + 1, j + 1), -1), np.stack((i, j + 1), -1)), axis=-2).reshape(-1, 4, 2)
    tris = np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    at = np.concatenate((grid[:, [0, 1, 2]], grid[:, [0, 2, 3]])).astype(np.float64)  # the grid place of every corner, unwrapped
    uv = at / (around, across)
    quarter = np.floor(4.0 * at[:, :1, 0] / around).repeat(3, axis=1)  # one id per triangle, by its first corner
    ids = np.stack((quarter / 4.0 + 0.125, np.full_like(quarter, 0.5)), axis=-1)
    theta, phi = 2 * np.pi * uv[..., 0], 2 * np.pi * uv[..., 1]
    colour = np.stack((0.5 + 0.5 * np.sin(theta), 0.5 + 0.5 * np.cos(phi), 0.5 + 0.5 * np.sin(theta + phi), np.ones_like(theta)), axis=-1)
    return co, tris, {"uv:UVMap": uv, "uv:ids": ids, "col:wind": colour}


def uv_of(p):
    """Where a point near the torus sits in its UV square."""
    theta = np.arctan2(p[:, 1], p[:, 0])
    phi = np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]) - 1.0)
    return np.stack((theta, phi), axis=1) / (2 * np.pi) % 1.0


def wrapped(d):
    return np.abs((d + 0.5) % 1.0 - 0.5)


@unittest.skipUnless(CORE is not None and hasattr(CORE, "SeamReducer"), "needs the native core with SeamReducer (build native/)")
class GameLodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.co, cls.tris, cls.layers = torus(300, 200)  # 120,000 triangles
        started = time.perf_counter()
        cls.levels, cls.info = gamelod.reduce_levels(cls.co, cls.tris, cls.layers, [12000, 3000, 600], seam_cost=None, plain=(2,))
        cls.seconds = time.perf_counter() - started

    def test_speed_budget(self):
        self.assertLess(self.seconds, SPEED_BUDGET, f"120,000 triangles to three sizes took {self.seconds:.1f} s")

    def test_sizes(self):
        self.assertEqual([len(level["tris"]) for level in self.levels], [12000, 3000, 600])
        self.assertEqual([level["kept_edges"] for level in self.levels], [True, True, False])

    def test_closed_in_closed_out(self):
        for level in self.levels:
            tris = level["tris"]
            pairs = gamelod.edge_pairs(tris, len(level["co"]))
            self.assertEqual((pairs["open"], pairs["crowded"]), (0, 0))
            self.assertTrue(((tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])).all())
            a, b = tris.reshape(-1), tris[:, [1, 2, 0]].reshape(-1)  # every edge once each way: the faces all face the same side
            self.assertEqual(len(np.unique(a * len(level["co"]) + b)), tris.size)

    def test_uvs_stay_on_the_surface(self):
        for level, most in zip(self.levels[:2], (0.004, 0.008)):
            uv = level["layers"]["uv:UVMap"]
            self.assertLess(np.ptp(uv, axis=1).max(), 0.5, "a triangle reads from both sides of a seam")
            off = wrapped(uv.reshape(-1, 2) - uv_of(level["co"][level["tris"]].reshape(-1, 3)))
            self.assertLess(off.mean(), most)
            self.assertLess(off.max(), 0.05)

    def test_seam_points_keep_their_exact_uvs(self):
        level = self.levels[0]
        uv, at = level["layers"]["uv:UVMap"].reshape(-1, 2), level["co"][level["tris"]].reshape(-1, 3)
        on_seam = (uv[:, 0] == 0.0) | (uv[:, 0] == 1.0)  # only a kept source point can read exactly 0 or 1
        self.assertGreater(on_seam.sum(), 20)
        self.assertLess(wrapped(uv_of(at[on_seam])[:, 0]).max(), 1e-9)

    def test_flat_ids_are_never_blended(self):
        allowed = np.array([0.125, 0.375, 0.625, 0.875])
        for level in self.levels[:2]:
            ids = level["layers"]["uv:ids"]
            self.assertTrue(np.isin(ids[..., 0], allowed).all())
            self.assertTrue((ids[..., 0] == ids[:, :1, 0]).all(), "a triangle holds two ids")

    def test_colours_follow_the_surface(self):
        level = self.levels[1]
        uv = uv_of(level["co"][level["tris"]].reshape(-1, 3))
        theta, phi = 2 * np.pi * uv[:, 0], 2 * np.pi * uv[:, 1]
        want = np.stack((0.5 + 0.5 * np.sin(theta), 0.5 + 0.5 * np.cos(phi), 0.5 + 0.5 * np.sin(theta + phi)), axis=1)
        self.assertLess(np.abs(level["layers"]["col:wind"].reshape(-1, 4)[:, :3] - want).max(), 0.08)

    def test_same_in_same_out(self):
        again, _ = gamelod.reduce_levels(self.co, self.tris, self.layers, [12000, 3000, 600], seam_cost=None, plain=(2,))
        for one, two in zip(self.levels, again):
            self.assertTrue(np.array_equal(one["co"], two["co"]) and np.array_equal(one["tris"], two["tris"]))
            self.assertTrue(all(np.array_equal(one["layers"][k], two["layers"][k]) for k in one["layers"]))

    def test_seams_give_way_to_shape(self):
        levels, _ = gamelod.reduce_levels(self.co, self.tris, self.layers, [600], seam_cost=0.0)
        probes = self.co[::7]
        without = gamelod.shape_error(self.levels[2]["co"], self.levels[2]["tris"], probes)  # the far mesh above never keeps them
        self.assertLessEqual(gamelod.shape_error(levels[0]["co"], levels[0]["tris"], probes), without * 1.0001)

    def test_pieces_join_closed(self):
        kept = gamelod._kept_edges(gamelod.edge_pairs(self.tris, len(self.co)), self.tris, gamelod._groups(gamelod.edge_pairs(self.tris, len(self.co)), self.layers, len(self.tris)), None, True, True)
        co, tris, owner = gamelod.prepass(self.co, self.tris, kept, 30000, 4)
        pairs = gamelod.edge_pairs(tris, len(co))
        self.assertEqual((pairs["open"], pairs["crowded"]), (0, 0))
        self.assertLess(len(tris), 45000)
        self.assertTrue((owner >= 0).all() and (owner < len(self.tris)).all())
        again = gamelod.prepass(self.co, self.tris, kept, 30000, 2)  # other thread counts cut other pieces, but each run repeats itself
        self.assertTrue(np.array_equal(again[1], gamelod.prepass(self.co, self.tris, kept, 30000, 2)[1]))


def islands(n: int = 24, size: int = 4):
    """A bumpy sheet of 2 n n triangles whose UVs are cut in tiles of `size` quads, each tile put somewhere else in the texture."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    i, j = i.ravel(), j.ravel()
    x, y = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n, indexing="ij")
    co = np.stack((x.ravel(), y.ravel(), 0.05 * np.sin(9 * x.ravel()) * np.cos(7 * y.ravel())), axis=1)
    at = np.stack((np.stack((i, j), 1), np.stack((i + 1, j), 1), np.stack((i + 1, j + 1), 1), np.stack((i, j + 1), 1)), axis=1)
    corner = np.concatenate((at[:, [0, 1, 2]], at[:, [0, 2, 3]]))
    tile = np.tile(np.stack((i // size, j // size), 1), (2, 1))
    many = -(-n // size)
    uv = (corner - tile[:, None] * size) / size * 0.9 + (tile * 7 % many)[:, None]  # every tile moved: no two neighbours stay neighbours
    return co, corner[..., 0] * (n + 1) + corner[..., 1], {"uv:UVMap": uv / many}


@unittest.skipUnless(CORE is not None and hasattr(CORE, "SeamReducer"), "needs the native core with SeamReducer (build native/)")
class LodSetTests(unittest.TestCase):
    def test_the_error_is_measured_in_scene_units(self):
        co, tris, layers = torus(60, 40)
        (one,), _ = gamelod.reduce_levels(co, tris, layers, [600])
        stretch = np.diag([2.0, 2.0, 2.0])
        (two,), _ = gamelod.reduce_levels(co, tris, layers, [600], linear=stretch)
        self.assertTrue(all(abs(two["off"][k] - 2.0 * one["off"][k]) < 1e-9 for k in one["off"]))
        self.assertGreater(one["off"]["worst"], one["off"]["mean"])

    def test_a_size_from_a_distance(self):
        co, tris, layers = torus(60, 40)
        error = seen.allowed(20.0)
        (level,), _ = gamelod.reduce_levels(co, tris, layers, [gamelod.Within(error)])
        self.assertLessEqual(level["off"]["worst"], error)
        self.assertLess(len(level["tris"]), len(tris))
        (less,), _ = gamelod.reduce_levels(co, tris, layers, [int(len(level["tris"]) * 0.85)])
        self.assertGreater(less["off"]["worst"], error, "a clearly smaller size would have done")

    def test_the_most_important_seams_stay(self):
        co, tris, layers = islands(24, 2)
        (level,), info = gamelod.reduce_levels(co, tris, layers, [150], seam_cost=None)
        kept, every = level["seams"]
        self.assertTrue(0 < kept < every, (kept, every))
        self.assertIn("alone need more triangles", level["why"])
        self.assertLessEqual(len(level["tris"]), 152)
        self.assertEqual(info["uv_seams"], every)

    def test_maps_stay_where_they_fit(self):
        co, tris, layers = torus(60, 40)
        (level,), _ = gamelod.reduce_levels(co, tris, {"uv:UVMap": layers["uv:UVMap"]}, [2400], seam_cost=None)
        self.assertLess(level["wrong"], gamelod.WRONG_SHARE)
        co, tris, layers = islands()
        (level,), info = gamelod.reduce_levels(co, tris, layers, [60], seam_cost=None)
        self.assertGreater(level["wrong"], gamelod.WRONG_SHARE)
        self.assertEqual(gamelod.maps_for(60, level["wrong"], info["uv_seams"], True)["choice"], "NEW")

    def test_one_triangle(self):
        (level,), _ = gamelod.reduce_levels(np.eye(3), np.array([[0, 1, 2]]), {"uv:UVMap": np.zeros((1, 3, 2))}, [1])
        self.assertEqual((len(level["tris"]), level["wrong"]), (1, 0.0))

    def test_stopping(self):
        co, tris, layers = torus(60, 40)
        with self.assertRaises(InterruptedError):
            gamelod.reduce_levels(co, tris, layers, [600], stopped=lambda: True)


class ArrayTests(unittest.TestCase):
    def test_points_that_are_nowhere_are_left_out(self):
        co = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [np.nan, 0, 0], [0, np.inf, 1]])
        corners = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 4]])
        out = gamelod.welded(co, corners, {"uv:a": np.zeros((3, 3, 2))}, np.array([0, 1, 1]))
        self.assertEqual((len(out["tris"]), out["lost"], out["material"].tolist(), len(out["layers"]["uv:a"])), (1, 2, [0], 1))
        self.assertTrue(np.isfinite(out["co"]).all())
        with self.assertRaisesRegex(ValueError, "no faces with points at real positions"):
            gamelod.welded(co, corners[1:], {}, np.array([1, 1]))
        with self.assertRaisesRegex(ValueError, "flat to a line or a point"):
            gamelod.welded(co, np.array([[0, 0, 1]]), {}, np.array([0]))

    def test_two_materials_border_is_kept(self):
        co, tris, _ = islands()
        kept = gamelod._kept_edges(gamelod.edge_pairs(tris, len(co)), tris, [], (co[tris].mean(axis=1)[:, 0] > 0.5).astype(int), True, True, None, co)
        self.assertEqual(len(kept), 24)
        self.assertTrue(np.allclose(co[kept][:, :, 0], 0.5))

    def test_looked_at_without_the_core(self):
        co, tris, layers = islands(8, 8)
        source = {"co": co, "tris": tris, "layers": layers}
        off = {"co": co, "tris": tris, "layers": {"uv:UVMap": layers["uv:UVMap"] + 0.1}}
        with mock.patch.object(seen, "_turbo", None):
            same, moved = gamelod.look(source, [source, off], np.eye(3))
        self.assertLess(same["off"]["max"], 1e-6)
        self.assertEqual((same["wrong"], moved["wrong"]), (0.0, 1.0))

    def test_one_line_per_size(self):
        size = {"name": "a_LOD1", "triangles": 3000, "asked": 3000, "reached": True, "error": {"worst": 0.0014}, "gaps": {"closed": 0}}
        self.assertEqual(gamelod.size_words(size), "a_LOD1: 3,000 triangles  Off by 1.40 mm. You can see it closer than 2.01 m")
        size.update(reached=False, triangles=3400, gaps={"closed": 12, "widest": 2000.0})
        self.assertEqual(gamelod.size_words(size, 1e-6), "a_LOD1: 3,400 triangles  Asked for 3,000  Same shape as your mesh  At least 12 small gaps closed, the widest 2.00 mm")

    def test_weld_joins_split_points(self):
        co = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        welded, where = gamelod.weld(co)
        self.assertEqual(len(welded), 4)
        self.assertTrue(np.allclose(welded[where], co))

    def test_leave_out_drops_small_pieces_only(self):
        co, tris, layers = islands(8, 1)
        crumb = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]]) + 5.0
        data = {"co": np.concatenate([co, crumb]), "tris": np.concatenate([tris, [[len(co), len(co) + 1, len(co) + 2]]]),
                "layers": {"uv:UVMap": np.concatenate([layers["uv:UVMap"], np.zeros((1, 3, 2))])}, "material": np.zeros(len(tris) + 1, int)}  # fmt: skip
        kept, gone = gamelod.leave_out(data, np.eye(3), 0.1)
        self.assertEqual((len(kept["tris"]), len(kept["material"]), len(kept["layers"]["uv:UVMap"])), (len(tris),) * 3)
        self.assertTrue(np.allclose(gone, crumb.mean(axis=0)))
        self.assertEqual(len(gamelod.leave_out(data, np.eye(3), 0.1)[1]), len(gamelod.leave_out(data, np.eye(3) * 0.5, 0.05)[1]))
        self.assertEqual(len(gamelod.leave_out(data, np.eye(3), 1e9)[0]["tris"]), len(tris))  # the largest always stays

    @unittest.skipUnless(CORE, "needs the native core")
    def test_more_sizes_from_the_same_run(self):
        co, tris, layers = islands(32, 2)
        (first,), info = gamelod.reduce_levels(co, tris, layers, [1000], least=4)
        straight = gamelod.reduce_levels(co, tris, layers, [200], least=4)[0][0]
        later = info["more"](200)
        self.assertGreater(len(first["tris"]), len(later["tris"]))
        self.assertTrue(np.array_equal(later["tris"], straight["tris"]) and np.array_equal(later["co"], straight["co"]))

    def test_nearest_weights(self):
        a, b, c = (np.array([p]) for p in ([0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]))
        self.assertTrue(np.allclose(gamelod.bary_nearest(np.array([[0.25, 0.25, 3.0]]), a, b, c), [[0.5, 0.25, 0.25]]))
        self.assertTrue(np.allclose(gamelod.bary_nearest(np.array([[2.0, -1.0, 0.0]]), a, b, c), [[0, 1, 0]]))
        self.assertTrue(np.allclose(gamelod.bary_nearest(np.array([[0.5, -1.0, 0.0]]), a, b, c), [[0.5, 0.5, 0]]))


if __name__ == "__main__":
    unittest.main()
