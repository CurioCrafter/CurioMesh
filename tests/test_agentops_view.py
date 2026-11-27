# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agentops_view as V  # noqa: E402


def read_png(path):
    blob = Path(path).read_bytes()
    assert blob[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, size = 8, b"", None
    while pos < len(blob):
        n, kind = struct.unpack(">I4s", blob[pos : pos + 8])
        data = blob[pos + 8 : pos + 8 + n]
        assert struct.unpack(">I", blob[pos + 8 + n : pos + 12 + n])[0] == zlib.crc32(kind + data) & 0xFFFFFFFF
        if kind == b"IHDR":
            size = struct.unpack(">IIBBBBB", data)
        idat += data if kind == b"IDAT" else b""
        pos += 12 + n
    w, h = size[:2]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * 3)
    assert not raw[:, 0].any()
    return raw[:, 1:].reshape(h, w, 3)


def sphere_record(toward, pixels=64, half=1.2):
    """A picture of the unit sphere at the origin, made analytically (what the six-view function would return)."""
    u, v, d = V.view_basis(toward)
    grid = ((np.arange(pixels) + 0.5) / pixels * 2 - 1) * half
    a, b = np.meshgrid(grid, grid, indexing="ij")  # [i, j]: i along u, j along v
    r2 = a * a + b * b
    hit = r2 < 1.0
    depth = np.where(hit, 2 * half - np.sqrt(np.maximum(1 - r2, 0.0)), 0.0)
    return V.make_record(np.zeros(3), half, d, pixels, hit, depth)


class Png(unittest.TestCase):
    def test_round_trip(self):
        img = np.random.default_rng(1).integers(0, 256, (7, 11, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            V.write_png(Path(tmp) / "a.png", img)
            self.assertTrue((read_png(Path(tmp) / "a.png") == img).all())


class Maths(unittest.TestCase):
    def test_front_is_blenders_front(self):
        u, v, d = V.view_basis(V.direction("front")[0])
        self.assertTrue(np.allclose(u, (1, 0, 0)) and np.allclose(v, (0, 0, 1)) and np.allclose(d, (0, -1, 0)))
        u, v, d = V.view_basis(V.direction("top")[0])
        self.assertTrue(np.allclose(np.cross(u, v), d))

    def test_pixel_point_pixel_on_sphere(self):
        for toward in ("front", "right", "top", [1, 2, 3]):
            rec = sphere_record(V.direction(toward)[0])
            xy = [[32, 32], [20, 40], [40, 25], [31, 10]]
            pts = V.pixels_to_points(rec, xy)
            self.assertTrue(all(p is not None for p in pts))
            back = V.points_to_pixels(rec, pts)
            for (x, y), w in zip(xy, back):
                self.assertLess(abs(w["pixel"][0] - x), 1.0)
                self.assertLess(abs(w["pixel"][1] - y), 1.0)
                self.assertTrue(w["inside"] and w["visible"])
            # the recovered points are on the sphere, to about a pixel
            size = 2 * rec["half"] / rec["pixels"]
            self.assertTrue(all(abs(np.linalg.norm(p) - 1.0) < size for p in pts))

    def test_empty_pixel_is_null_and_hidden_point_is_not_visible(self):
        rec = sphere_record(V.direction("front")[0])
        self.assertEqual(V.pixels_to_points(rec, [[0, 0], [-5, 3], [100, 100]]), [None, None, None])
        behind = V.points_to_pixels(rec, [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])  # front view looks along +Y: -Y side is the near one
        self.assertTrue(behind[1]["visible"])
        self.assertFalse(behind[0]["visible"])

    def test_dot_and_line(self):
        img = np.zeros((20, 20, 3), np.uint8)
        V.draw_disc(img, 10, 10, 3, (255, 0, 0))
        self.assertTrue((img[10, 10] == (255, 0, 0)).all() and not img[0, 0].any())
        rec = sphere_record(V.direction("front")[0], 64)
        img = np.zeros((64, 64, 3), np.uint8)
        V.draw_segments(img, rec, np.array([[0.5, -1.0, 0.0]]), np.array([[0.8, -1.0, 0.0]]), (9, 9, 9))  # floats in front of the sphere: not drawn
        self.assertEqual(int((img[..., 0] == 9).sum()), 0)
        V.draw_segments(img, rec, np.array([[0.0, -1.0, 0.0]]), np.array([[0.0, -0.98, 0.2]]), (9, 9, 9))  # on the surface: drawn
        self.assertGreater(int((img[..., 0] == 9).sum()), 3)


class Region(unittest.TestCase):
    CO = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [2, 1, 0]], float)
    FACES = [(0, 1, 2, 3), (1, 4, 5, 2)]

    def test_empty_region_gives_zeros(self):
        region = V.select_faces(self.CO, self.FACES, [10, 10, 10], 0.5)
        self.assertEqual(len(region), 0)
        out = V.measure_region(self.CO, self.FACES, region)
        self.assertEqual((out["faces"], out["quads"], out["closed_rings"], out["strips_shorter_than_4"]), (0, 0, 0, 0))
        self.assertEqual(out["poles_per_100"], 0.0)

    def test_regions(self):
        self.assertEqual(V.select_faces(self.CO, self.FACES).tolist(), [0, 1])
        self.assertEqual(V.select_faces(self.CO, self.FACES, [0.5, 0.5, 0], 0.1).tolist(), [0])
        self.assertEqual(V.select_faces(self.CO, self.FACES, ids=[1]).tolist(), [1])

    def test_bad_arguments(self):
        for call in (lambda: V.select_faces(self.CO, self.FACES, ids=[7]), lambda: V.direction("sideways"), lambda: V.direction([0, 0, 0])):
            with self.assertRaises(V.ToolError) as cm:
                call()
            self.assertEqual(cm.exception.agent_code, "BAD_ARGS")
            self.assertIn("argument", cm.exception.details)


if __name__ == "__main__":
    unittest.main()
