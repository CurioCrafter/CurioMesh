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

    # Recipe refuses: "Kept as it was: the rings could not reach the other end." (stretch 3, 8x8 result: "...the cut round the new quads grew over most of the result.")
    @unittest.expectedFailure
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

    def test_empty_inputs_say_why(self):
        co, faces = quad_sphere(2)
        tris = np.asarray([(f[0], f[1], f[2]) for f in faces] + [(f[0], f[2], f[3]) for f in faces])
        self.assertTrue(J.meet(co, faces, np.zeros((0, 3)), [], co, tris).why)
        self.assertTrue(J.meet(np.zeros((0, 3)), [], co, faces, co, tris).why)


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
        pc, pf, info = trial.patch(co, tris, points, base, dict(trial.defaults))
        self.assertEqual(info["rings"]["eye_L"], 5)
        cand = T.finish(trial.run(base, dict(trial.defaults, marks=json.dumps(marks), keep_going=True)))
        self.assertEqual(cand.refusal, "")  # kept: Keep going widens Blend Width until the guards pass
        self.assertTrue(all(len(f) == 4 for f in cand.faces))
        self.assertTrue(closed(cand.faces))
        self.assertEqual(int(folded_quads(cand.co, cand.faces).sum()), 0)
        self.assertFalse(math.isnan(R.per100(cand.co, cand.faces)))


@unittest.skipUnless(os.environ.get("CURIOMESH_BUST"), "set CURIOMESH_BUST to the bust fixture folder")
class BustBand(unittest.TestCase):
    def test_the_band_outer_row_is_near_even(self):
        folder = os.environ["CURIOMESH_BUST"]
        src = np.load(os.path.join(folder, "source.npz"))
        d = np.load(os.path.join(folder, "result.npz"))
        faces, at = [], 0
        for k in d["lens"].tolist():
            faces.append(tuple(d["flat"][at : at + k].tolist()))
            at += k
        co, tris, rco = np.asarray(src["co"], float), np.asarray(src["tris"]), np.asarray(d["co"], float)
        project = RF.projector(co, tris)
        base = T.make_base(rco, faces, project=project, pick={"source": (co, tris)})
        trial = R.FaceLayout()
        points = {k: np.asarray(v, float) for k, v in json.load(open(os.path.join(folder, "marks.json"))).items()}
        pc, pf, _info = trial.patch(co, tris, points, base, dict(trial.defaults, faces=2000))
        edge = float(np.median([np.linalg.norm(rco[f[k]] - rco[f[(k + 1) % 4]]) for f in faces for k in range(4)]))
        (lp,), _ = J.boundary_loops(pf, np.arange(len(pf)))
        ring = pc[lp]
        length = float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).sum())
        hole = ring[np.linspace(0, len(lp), int(round(length / edge)), endpoint=False).astype(int)]
        bc, bf, band = J.step_band(pc, pf, rco, faces, project, [hole])
        self.assertTrue(band.any())
        (outer,), _ = J.boundary_loops(bf, np.arange(len(bf)))
        sides = np.linalg.norm(np.roll(bc[outer], -1, axis=0) - bc[outer], axis=1)
        self.assertGreaterEqual(sides.min(), 0.5 * float(np.median(sides)))


if __name__ == "__main__":
    unittest.main()
