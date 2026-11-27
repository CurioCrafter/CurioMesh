# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The recipes' join (triadq/facejoin.py, `meet`): the faces round new quads built again from the original up to their
border; the result kept, closed, all quads, 0 folded.

The bust test needs the CC0 marble bust from Poly Haven and its Keep Detail result, which are not in the repo: set
CURIOMESH_BUST to a folder holding source.npz (co, tris), result.npz (co, lens, flat) and marks.json (the 7 hand
marks). Without it that test is skipped; the sphere test always runs."""

import json
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triadq import facejoin as J  # noqa: E402
from triadq import recipes as R  # noqa: E402
from triadq import ringfamily as RF  # noqa: E402
from triadq import trial as T  # noqa: E402
from triadq.checks import folded_quads  # noqa: E402
from triadq.topology import _turbo  # noqa: E402

# the join reduces with the fast core; with CURIOMESH_TURBO=0 (or no core) it refuses in plain words instead
FAST = _turbo is not None and hasattr(_turbo.native(), "Reducer")
NO_FAST = "the join needs the fast core (CURIOMESH_TURBO=0 or no native core): it refuses, see test_no_fast_core_refuses_in_words"


def quad_sphere(n):
    """A closed all-quad sphere: a cube with n x n quads a side, pushed out to radius 1."""
    pts, index, faces = [], {}, []

    def at(p):
        key = tuple(np.round(p, 9))
        if key not in index:
            index[key] = len(pts)
            pts.append(p)
        return index[key]

    u = np.linspace(-1, 1, n + 1)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            grid = np.empty((n + 1, n + 1), dtype=np.int64)
            for i, a in enumerate(u):
                for j, b in enumerate(u):
                    p = np.zeros(3)
                    p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3] = sign, a, b
                    grid[i, j] = at(p)
            for i in range(n):
                for j in range(n):
                    q = (grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])
                    faces.append(q if sign > 0 else q[::-1])
    co = np.asarray(pts)
    return co / np.linalg.norm(co, axis=1, keepdims=True), faces


def closed(faces) -> bool:
    use = {}
    for f in faces:
        for k in range(len(f)):
            e = tuple(sorted((f[k], f[(k + 1) % len(f)])))
            use[e] = use.get(e, 0) + 1
    return all(c == 2 for c in use.values())


class NoFastCore(unittest.TestCase):
    def test_no_fast_core_refuses_in_words(self):
        co, faces = quad_sphere(8)
        sco, sf = quad_sphere(24)
        stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
        project = RF.projector(sco, stris)
        centre, edge = project(np.array([[0.3, 0.2, 1.0], [0.3, 0.7, 0.8]]))
        pc, pf, _info = R.rings_round_patch(sco, stris, centre, float(np.linalg.norm(edge - centre)), 0.25, project=project)
        before = os.environ.get("CURIOMESH_TURBO")
        os.environ["CURIOMESH_TURBO"] = "0"
        try:
            j = J.meet(co, faces, pc, pf, sco, stris, project, 1)
        finally:
            if before is None:
                del os.environ["CURIOMESH_TURBO"]
            else:
                os.environ["CURIOMESH_TURBO"] = before
        self.assertIn("fast core", j.why)
        self.assertTrue(j.final and j.co is None)


@unittest.skipUnless(FAST, NO_FAST)
class SphereJoin(unittest.TestCase):
    def test_rings_round_a_point_joined_into_a_quad_sphere(self):
        co, faces = quad_sphere(8)
        self.assertTrue(closed(faces))
        sco, sf = quad_sphere(24)
        stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
        project = RF.projector(sco, stris)
        centre, edge = project(np.array([[0.3, 0.2, 1.0], [0.3, 0.7, 0.8]]))
        base = T.make_base(co, faces, project=project, pick={"source": (sco, stris)})
        trial = R.RingsRound()
        marks = json.dumps({"centre": centre.tolist(), "reach": edge.tolist()})
        cand = T.finish(trial.run(base, dict(trial.defaults, marks=marks, keep_going=True)))
        self.assertEqual(cand.refusal, "")  # Blend Width 1 leaves two long collar quads on this coarse sphere; 2 is clean
        self.assertTrue(all(len(f) == 4 for f in cand.faces))
        self.assertTrue(closed(cand.faces))
        self.assertEqual(int(folded_quads(cand.co, cand.faces).sum()), 0)
        self.assertEqual(len(cand.parent), len(cand.faces))
        self.assertTrue(np.allclose(base.co, co))  # nothing changed before Apply
        new = (cand.facing != 0).any(axis=1)  # the new quads are judged against the original under them
        self.assertTrue(new.any() and not new.all())
        self.assertEqual(int(T.bad_faces(base, cand.co, cand.faces, cand.parent, facing=cand.facing).sum()), 0)
        flipped = cand.facing.copy()
        flipped[new] *= -1.0
        self.assertEqual(int(T.bad_faces(base, cand.co, cand.faces, cand.parent, facing=flipped).sum()), int(new.sum()))

    def test_ring_stack_on_a_tube_is_kept_closed_all_quads(self):
        stretch = np.array([1.0, 1.0, 4.0])  # a quad sphere pulled along z: a closed rounded tube
        co, faces = quad_sphere(14)
        co = co * stretch
        sco, sf = quad_sphere(24)
        sco = sco * stretch
        stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
        project = RF.projector(sco, stris)
        end_a, end_b = project(np.array([[1.0, 0.0, -2.0], [1.0, 0.0, 2.0]]))  # a little inside each end
        base = T.make_base(co, faces, project=project, pick={"source": (sco, stris)})
        trial = R.RingStack()
        marks = json.dumps({"end_a": end_a.tolist(), "end_b": end_b.tolist()})
        cand = T.finish(trial.run(base, dict(trial.defaults, marks=marks, keep_going=True)))
        self.assertEqual(cand.refusal, "")
        self.assertTrue(all(len(f) == 4 for f in cand.faces))
        self.assertTrue(closed(cand.faces))
        self.assertEqual(int(folded_quads(cand.co, cand.faces).sum()), 0)
        self.assertEqual(len(cand.parent), len(cand.faces))
        self.assertTrue(np.allclose(base.co, co))

    def test_meet_is_finish_of_prepare(self):
        co, faces = quad_sphere(8)
        sco, sf = quad_sphere(24)
        stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
        project = RF.projector(sco, stris)
        centre, edge = project(np.array([[0.3, 0.2, 1.0], [0.3, 0.7, 0.8]]))
        pc, pf, _info = R.rings_round_patch(sco, stris, centre, float(np.linalg.norm(edge - centre)), 0.25, project=project)
        whole = J.meet(co, faces, pc, pf, sco, stris, project, 1)
        prep = J.prepare(co, faces, pc, pf, sco, stris, project, 1)
        halves = J.finish(prep)
        self.assertEqual(whole.faces, halves.faces)
        self.assertTrue(np.array_equal(whole.co, halves.co))
        self.assertEqual(J.finish(prep).faces, halves.faces)  # the reducer run is only read: the same again

    def test_the_crop_joins_as_the_whole_original_does(self):
        co, faces = quad_sphere(8)
        sco, sf = quad_sphere(24)
        stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
        project = RF.projector(sco, stris)
        centre, edge = project(np.array([[0.3, 0.2, 1.0], [0.3, 0.7, 0.8]]))
        pc, pf, _info = R.rings_round_patch(sco, stris, centre, float(np.linalg.norm(edge - centre)), 0.25, project=project)
        sizes, crop = [], J._crop
        J._crop = lambda s, t, lo, hi, seeds: sizes.append(len(crop(s, t, lo, hi, seeds)[1])) or crop(s, t, lo, hi, seeds)
        try:
            cropped = J.meet(co, faces, pc, pf, sco, stris, project, 1)
            J._crop = lambda s, t, lo, hi, seeds: crop(s, t, lo - 1e9, hi + 1e9, seeds)  # the whole original
            whole = J.meet(co, faces, pc, pf, sco, stris, project, 1)
        finally:
            J._crop = crop
        self.assertLess(sizes[-1], len(stris))  # it really read less
        self.assertEqual(cropped.faces, whole.faces)
        self.assertTrue(np.array_equal(cropped.co, whole.co))

    def test_empty_inputs_say_why(self):
        co, faces = quad_sphere(2)
        tris = np.asarray([(f[0], f[1], f[2]) for f in faces] + [(f[0], f[2], f[3]) for f in faces])
        self.assertTrue(J.meet(co, faces, np.zeros((0, 3)), [], co, tris).why)
        self.assertTrue(J.meet(np.zeros((0, 3)), [], co, faces, co, tris).why)


class UnderTheQuad(unittest.TestCase):
    def test_the_original_under_a_quad_not_its_one_closest_triangle(self):
        """A flat grid facing up with one tiny tilted-over triangle pair right under the query, and a sheet facing down
        just below it (a thin wall, not joined): the normal under the quad faces up."""
        n = 9
        g = np.stack(np.meshgrid(np.arange(n, dtype=float), np.arange(n, dtype=float), indexing="ij"), -1).reshape(-1, 2)
        co = np.c_[g, np.zeros(len(g))]
        tris = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
                tris += [(a, b, c), (a, c, d)]
        centre = 4 * n + 4
        co[centre, 2] = -3.0  # the corner under the query pulled far down: its triangles lean steeply
        wall = len(co)
        co = np.r_[co, co[: n * n] - [0.0, 0.0, 0.2]]
        tris += [(wall + a, wall + c, wall + b) for a, b, c in tris[: 2 * (n - 1) ** 2]]
        tris = np.asarray(tris)
        q = np.array([[4.0, 4.0, 0.5]])
        start = int(np.flatnonzero((tris == centre).any(axis=1))[0])
        up = R._under(co, tris, [start], q, np.array([3.0]))[0]
        self.assertGreater(up[2] / np.linalg.norm(up), 0.5)
        lone = np.cross(co[tris[start, 1]] - co[tris[start, 0]], co[tris[start, 2]] - co[tris[start, 0]])
        self.assertLess(lone[2] / np.linalg.norm(lone), 0.5)  # the one closest triangle alone leans far over


class Trace(unittest.TestCase):
    def test_a_spur_at_the_start_gives_the_ring(self):
        # a ring 0..7 with corner 8 hanging off 0: the walk starts at 8, so it leaves by 0 and comes back by 0
        ring = np.asarray([(math.cos(a), math.sin(a), 0.0) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)])
        co = np.vstack((ring, [[1.5, 0.0, 0.0]]))
        edges = sorted([(k, (k + 1) % 8) for k in range(8)] + [((k + 1) % 8, k) for k in range(8)] + [(0, 8), (8, 0)])
        frm, to = np.asarray(edges).T
        graph = (np.searchsorted(frm, np.arange(len(co) + 1)), to, np.linalg.norm(co[frm] - co[to], axis=1))
        self.assertEqual(sorted(J._trace(graph, [8, 2, 4, 6])), list(range(8)))

    def test_spurs_are_cut_across_the_walks_end_too(self):
        self.assertEqual(J._no_spurs([1, 2, 3, 2, 1, 4, 5]), [1, 4, 5])
        self.assertEqual(J._no_spurs([0, 1, 2, 3, 1]), [1, 2, 3])


class PairCollar(unittest.TestCase):
    def test_a_strip_with_a_locked_border_pairs_with_no_triangle_left(self):
        nx, ny = 6, 3
        rng = np.random.default_rng(1)
        inside = [0 < x < nx and 0 < y < ny for x in range(nx + 1) for y in range(ny + 1)]
        co = np.asarray([(x, y, 0.0) for x in range(nx + 1) for y in range(ny + 1)], dtype=float)
        co[inside, :2] += 0.3 * rng.standard_normal((sum(inside), 2))
        tris = []
        for x in range(nx):
            for y in range(ny):
                a, b, c, d = x * (ny + 1) + y, (x + 1) * (ny + 1) + y, (x + 1) * (ny + 1) + y + 1, x * (ny + 1) + y + 1
                tris += [(a, b, c), (a, c, d)]
        free = np.asarray(inside)
        out, quads, left = J._pair_collar(co, tris, free, None)
        self.assertEqual(len(left), 0)
        self.assertEqual(len(quads), len(tris) // 2)
        self.assertTrue(np.array_equal(out[~free], co[~free]))  # the border stays to the last digit
        from triadq.topology import quads_locally_valid
        self.assertTrue(quads_locally_valid(out, np.asarray(quads)).all())


class StepBand(unittest.TestCase):
    def test_units_go_where_the_border_is_dense(self):
        from triadq.headlayout import step_units, _spread
        from triadq.patch import boundary_loops

        self.assertEqual(step_units(58, 30), ([0] + np.cumsum([3 if q in set(_spread(14, 30)) else 1 for q in range(30)]).tolist(), set(_spread(14, 30))))
        # a grid pressed into a disc, 12 short border edges then 9 long on two sides (evenly spread units: 0.20, 10 folded)
        xs = np.concatenate((np.linspace(-1, -0.4, 13)[:-1], np.linspace(-0.4, 1, 10)))
        ys = np.linspace(-1, 1, 9)
        index = {(i, j): i * len(ys) + j for i in range(len(xs)) for j in range(len(ys))}
        co = 6 * np.asarray([(x * (1 - y * y / 2) ** 0.5, y * (1 - x * x / 2) ** 0.5, 0.0) for x in xs for y in ys])
        faces = [(index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]) for i in range(len(xs) - 1) for j in range(len(ys) - 1)]
        flat = lambda p: np.asarray(p, dtype=np.float64) * np.array([1.0, 1.0, 0.0])  # noqa: E731
        hole = [np.zeros(3)] * 27  # the cut it will meet: 27 points
        pts, quads, band = J.step_band(co, faces, None, None, flat, [hole])
        self.assertTrue(band.any())
        self.assertEqual(int(folded_quads(pts, quads).sum()), 0)
        loops, _ = boundary_loops(quads, np.arange(len(quads)))
        ring = pts[loops[0]]
        edges = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
        self.assertGreaterEqual(edges.min(), 0.5 * np.median(edges))


@unittest.skipUnless(os.environ.get("CURIOMESH_BUST"), "set CURIOMESH_BUST to the bust fixture folder")
class BustJoin(unittest.TestCase):
    def test_face_layout_from_the_hand_marks(self):
        folder = os.environ["CURIOMESH_BUST"]
        src = np.load(os.path.join(folder, "source.npz"))
        d = np.load(os.path.join(folder, "result.npz"))
        faces, at = [], 0
        for k in d["lens"].tolist():
            faces.append(tuple(d["flat"][at : at + k].tolist()))
            at += k
        co, tris = np.asarray(src["co"], float), np.asarray(src["tris"])
        marks = json.load(open(os.path.join(folder, "marks.json")))
        project = RF.projector(co, tris)
        base = T.make_base(d["co"], faces, project=project, pick={"source": (co, tris)})
        trial = R.FaceLayout()
        points = {k: np.asarray(v, float) for k, v in marks.items()}
        small = dict(trial.defaults, faces=0)  # the face sized by Detail (about 400 quads); the 2,000-quad default is gated in Blender
        pc, pf, info = trial.patch(co, tris, points, base, small)
        self.assertEqual(info["rings"]["eye_L"], 5)
        cand = T.finish(trial.run(base, dict(small, marks=json.dumps(marks), keep_going=True)))
        self.assertEqual(cand.refusal, "")  # kept: Keep going widens Blend Width until the guards pass
        self.assertTrue(all(len(f) == 4 for f in cand.faces))
        self.assertTrue(closed(cand.faces))
        self.assertEqual(int(folded_quads(cand.co, cand.faces).sum()), 0)
        self.assertFalse(math.isnan(R.per100(cand.co, cand.faces)))


if __name__ == "__main__":
    unittest.main()
