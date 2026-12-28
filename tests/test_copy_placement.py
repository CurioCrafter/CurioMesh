# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""A repeated part must be put back the way it stands in the source: a thin tray fits upside down within tolerance."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fakebpy  # noqa: E402


def setUpModule():  # not while the tests are being collected: modules imported after this one would find a stand-in Blender
    global A, refill, special
    A = fakebpy.load("autoretopo")
    from cm.triadq import refill, special


def tray(bumps=0.0):
    """A shelf: a flat top with its rim folded down and a small lip folded in, all rounded corners. Top at z 0.03, open below."""
    rings = []
    for inset, z in ((0.0009, 0.03), (0.0, 0.0291), (0.0, 0.0009), (0.0009, 0.0), (0.0095, 0.0), (0.0104, 0.0009), (0.0104, 0.0013)):
        ring = []
        for sx, sy, start in ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0)):
            for step in (0.0, 45.0, 90.0):
                turn = np.radians(start + step)
                ring.append((sx * (0.443 - inset) + 0.0015 * np.cos(turn), sy * (0.296 - inset) + 0.0015 * np.sin(turn), z))
        rings.append(ring)
    points = np.asarray(rings).reshape(-1, 3)
    points[:12, 2] += bumps
    n = 12
    faces = [(0, k, k + 1) for k in range(1, n - 1)]
    for r in range(len(rings) - 1):
        for k in range(n):
            a, b, c, d = r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k
            faces += [(a, d, c), (a, c, b)]
    return points, faces


def shuffled(points, faces, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(points))
    back = np.argsort(order)
    return points[order], [tuple(int(back[v]) for v in np.roll(f, rng.integers(3))) for f in (faces[k] for k in rng.permutation(len(faces)))]


def placed(points, faces, twin, twin_faces):
    found = A.AutoJob._find_copy([(0, points, faces)], twin, twin_faces, ["0"] * len(twin_faces), lambda _rep: "0")
    return None if found is None else (special.moved(points, found[1]), special.wound(faces, found[1]))


def middles(points, faces):
    t = points[np.asarray(faces)]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return t.mean(axis=1), cross / np.linalg.norm(cross, axis=1)[:, None]


class Placement(unittest.TestCase):
    def assert_right(self, points, faces, move):
        """Every face of the placed copy on the twin's surface, facing the same way, for many vertex orders."""
        for seed in range(12):
            twin, twin_faces = shuffled(points @ move.T + np.array([0.3, -2.0, 0.49]), [f[::-1] for f in faces] if np.linalg.det(move) < 0 else faces, seed)
            out = placed(points, faces, twin, twin_faces)
            self.assertIsNotNone(out, f"order {seed}: not found")
            at, normal = middles(*out)
            _there, there_normal = middles(twin, twin_faces)
            away, nearest = refill._nearest_triangle(at, *np.moveaxis(twin[np.asarray(twin_faces)], 1, 0))  # not the code under test
            self.assertLess(away.max(), 1e-6, f"order {seed}: a face is not where the source has it")
            self.assertGreater((normal * there_normal[nearest]).sum(axis=1).min(), 0.99, f"order {seed}: a face is turned over")

    def test_thin_tray_straight(self):
        self.assert_right(*tray(), np.eye(3))

    def test_thin_tray_turned(self):
        a, b = np.radians(90.0), np.radians(25.0)
        flat = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        tipped = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(b), -np.sin(b)], [0.0, np.sin(b), np.cos(b)]])
        self.assert_right(*tray(), tipped @ flat)
        self.assert_right(*tray(), np.diag([1.0, -1.0, -1.0]))  # one that does stand on its head

    def test_thin_tray_mirrored(self):
        self.assert_right(*tray(), np.diag([1.0, 1.0, -1.0]))

    def test_true_mirror_pair(self):
        points, faces = tray()
        points = points + np.where(points[:, :1] > 0.4, np.where(points[:, 1:2] > 0.2, 0.05, 0.0), 0.0) * np.array([1.0, 0.0, 0.0])  # one corner drawn out: left and right hand differ
        self.assert_right(points, faces, np.diag([-1.0, 1.0, 1.0]))

    def test_surface_that_does_not_fit_is_no_copy(self):
        points, faces = tray()
        moved = [f for f in faces if 0 not in f or max(f) >= 12] + [(12 * 3 + a, 12 * 3 + c, 12 * 3 + b) for a, b, c in faces[:10]]  # the same corners, but the big face closes the underside
        self.assertIsNone(placed(points, faces, points + np.array([0.0, 0.0, 1.0]), moved[: len(faces)]))


class ViewGuard(unittest.TestCase):
    """A result over the view change asked for is brought back, and if it can't be, the notes say so."""

    def job(self, fixable):
        job = A.AutoJob.__new__(A.AutoJob)
        cube = [(0, 1, 2)] * 3
        job.detail, job.max_pixels, job.rough, job.baked, job._stopped = 6.0, 8, False, False, False
        job._view = (None, 1.0, None, None, 1.0)
        job.pieces, job.twins, job.tuned, job.notes, job.timings = [np.arange(3)] * 2, {1: (0, None)}, {}, [], {}
        job.sizes = [[(None, cube[:1], None), (None, cube[:2], None), (None, cube, None)]] * 2
        job.levels = [[A.Level(1, 0.1), A.Level(2, 0.05), A.Level(3, 0.0)]] * 2
        job.picked, job.done = [0, 0], []
        job._cut = lambda ids: False
        job._pictures = lambda *a: iter(())

        def off(work):
            return np.array([1] if job._look_now() > 6.0 else [], dtype=int)
            yield

        def remake(bad, points, faces, mats, piece, to_source):
            for p in bad:
                job.picked[p] += 1
            job.done.append((list(bad), list(job.picked)))
            return points, faces, mats, piece
            yield

        def look(*_a):
            return job._look_now(), 0.0, 0.0
            yield

        job._look_now = lambda: 2.0 if fixable and job.picked[1] == 2 else 28.8  # the copy is wrong at every size but its own faces
        job._slice, job._remake, job._look = off, remake, look
        return job

    def run_guard(self, job):
        work = job._back_inside(None, [], [], np.zeros(0, dtype=int), (28.8, 0.0, 0.0))
        while True:
            try:
                next(work)
            except StopIteration as done:
                return done.value[4]

    def test_a_wrong_copy_goes_straight_to_its_own_faces(self):
        job = self.job(True)
        self.assertEqual(self.run_guard(job)[0], 2.0)
        self.assertEqual((job.done, job.picked, job.notes), ([([1], [0, 2])], [0, 2], []))

    def test_what_can_not_be_brought_back_is_said(self):
        job = self.job(False)
        self.assertEqual(self.run_guard(job)[0], 28.8)
        self.assertEqual(job.picked, [0, 0])
        self.assertIn("28.8%", job.notes[0])


class OwnFacesTests(unittest.TestCase):
    def test_a_face_across_two_pieces_is_never_spun_while_a_piece_has_copies(self):
        """Its first corner says which piece it belongs to: spun, the copies would gain or lose it (air compressor, 1.0)."""
        from types import SimpleNamespace
        from unittest import mock

        def steps(value):
            return value
            yield

        frozen = []
        reducer = SimpleNamespace(freeze=lambda ids, renamed: frozen.append(list(ids)), turn_pole_steps=lambda: steps(0))
        mesh = SimpleNamespace(faces=[(0, 1, 2, 3), (2, 3, 4, 5)])
        owner = np.array([0, 0, 0, 0, 1, 1])
        for twins, wanted in (({9: (0, None)}, [2]), ({}, [])):
            frozen.clear()
            with mock.patch.object(A.ChordReducer, "made_in_steps", lambda _mesh: steps(reducer)):
                work = A.AutoJob._turn_poles(SimpleNamespace(picked=[], ready=[], twins=twins), mesh, owner)
                try:
                    while True:
                        next(work)
                except StopIteration as done:
                    kept = done.value
            self.assertIs(kept, mesh)
            self.assertEqual(sum(frozen, []), wanted)



if __name__ == "__main__":
    unittest.main()
