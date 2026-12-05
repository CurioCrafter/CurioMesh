# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Auto Fix places a recipe again where its marks were kept (plan v10 W4): the same run and the same judgement as the
button, and nothing at all when no marks were kept."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from triadq import autofix as A  # noqa: E402
from triadq import recipes as R  # noqa: E402
from triadq import ringfamily as RF  # noqa: E402
from triadq import trial as T  # noqa: E402
from test_facejoin import FAST, NO_FAST, quad_sphere  # noqa: E402


def sphere_case():
    co, faces = quad_sphere(8)
    sco, sf = quad_sphere(24)
    stris = np.asarray([(f[0], f[1], f[2]) for f in sf] + [(f[0], f[2], f[3]) for f in sf])
    project = RF.projector(sco, stris)
    centre, edge = project(np.array([[0.3, 0.2, 1.0], [0.3, 0.7, 0.8]]))
    kept = dict(R.RingsRound.defaults, marks=json.dumps({"centre": centre.tolist(), "reach": edge.tolist()}), keep_going=True)
    return co, faces, (sco, stris), project, kept


def events(make_base, plan):
    return list(e for e in A.run(make_base, plan) if e.kind != "working")


class AutoMarks(unittest.TestCase):
    @unittest.skipUnless(FAST, NO_FAST)
    def test_kept_marks_run_the_buttons_run_and_judgement(self):
        co, faces, source, project, kept = sphere_case()
        button = T.finish(A.propose(R.RingsRound(), T.make_base(co, faces, project=project, pick={"source": source}), dict(kept)))
        self.assertEqual(button.cand.refusal, "")
        self.assertEqual(button.reason, "worse")  # rings on an already clean sphere add poles: the button warns
        make = lambda: T.make_base(co, faces, project=project, pick={"source": source, "recipes": {"Rings Round": kept}})  # noqa: E731
        evs = events(make, [(R.RingsRound, None)])
        self.assertEqual([e.kind for e in evs], ["left", "done"])  # Auto does not keep what the button warns about
        self.assertEqual(evs[0].proposal.reason, "no better")  # it built (no refusal words)  # its own number, poles per 100, went up as on the card
        self.assertIsNone(evs[0].proposal.cand.faces)  # the result stays as it was

    def test_spot_path_keeps_the_facing_of_new_faces(self):
        co, faces = quad_sphere(4)

        class Flip(T.Trial):  # turns every face over and says which way the new faces should face
            name, changes_faces, stages = "Flip", True, ()

            def run(self, base, settings, rough=False):
                new = [tuple(f[::-1]) for f in base.faces]
                cand = T.Candidate(base.co.copy(), faces=new, parent=np.arange(len(new)))
                cand.facing = T.face_normals(base.co, new)
                cand.region = np.ones(len(new), dtype=bool)  # its own quads, kept out of later passes' Work On
                return cand
                yield

            def own_number(self, base, co, faces, spot):
                return float(faces[0] == base.faces[0])  # 1 before, 0 once turned

        spot = T.Spot("flip", np.arange(len(faces)), np.zeros(3), 1.0)
        base = T.make_base(co, faces)
        out, fixed, _left = T.finish(A._faces(Flip(), base, {}, [spot], False))
        self.assertEqual(len(fixed), 1)
        bad = T.bad_faces(base, out.co, out.faces, out.parent, facing=out.facing)
        self.assertEqual(int(bad.sum()), 0)  # without the facing carried every turned face counts as bad
        self.assertTrue(np.asarray(out.region).all())

    def test_a_recipe_refused_says_its_own_words(self):
        co, faces = quad_sphere(4)  # marks kept, but no original to lay the quads on
        spot = T.Spot("marks", np.arange(len(faces)), np.zeros(3), 1.0, {"marks": "{}"})
        p = T.finish(A.propose(R.RingsRound(), T.make_base(co, faces), {}, [spot]))
        self.assertTrue(p.reason.startswith("Your original mesh is not there") or p.reason.startswith("Place the"), p.reason)

    def test_no_marks_no_spot(self):
        co, faces, source, project, _kept = sphere_case()
        make = lambda: T.make_base(co, faces, project=project)  # noqa: E731
        self.assertEqual(T.finish(R.FaceLayout().spots(make())), [])
        evs = events(make, [(cls, None) for cls in (R.FaceLayout, R.RingStack, R.RingsRound)])
        self.assertEqual([(e.kind, e.words) for e in evs], [("done", A.NOTHING)])
        self.assertEqual(A.plan(set(A.GROUPS))[0][0], R.FaceLayout)  # first: on the result as the search left it

    def test_poles_of_a_recipe_count_per_100_corners(self):
        cand = T.Candidate(np.zeros((1, 3)), faces=[(0, 0, 0, 0)])
        p = A.Proposal(cand, before=A.Scores(poles=100), after=A.Scores(poles=110))
        self.assertEqual(A.verdict(None, p), "worse")
        cand.numbers["per100"] = ("poles 43.2 -> 33.0 per 100", 1)  # more faces, fewer poles per corner
        self.assertEqual(A.verdict(None, p), "")
        cand.numbers["per100"] = ("poles 33.0 -> 43.2 per 100", -1)
        self.assertEqual(A.verdict(None, p), "worse")

    def test_again_asks_for_the_size_the_loop_tried(self):
        from types import SimpleNamespace

        prep = SimpleNamespace(wanted=60, collar=20, locked=60, triangles=1000)  # more locked points than twice the collar
        tried = dict(R._sizes(prep))
        for factor in (1.0, 1.1, 1.3):
            self.assertEqual(next(R._sizes(prep, factor)), (factor, tried[factor]))

    def test_kept_marks_are_not_projected_again(self):
        # Again builds from the kept points as they are: a second projection would move them in the last digit
        import json
        from types import SimpleNamespace

        base = SimpleNamespace(co=np.zeros((3, 3)), project=lambda p: np.asarray(p, dtype=np.float64) + 1e-12)
        trial = R.RingStack()
        kept = {"end_a": [0.1, 0.2, 0.3], "end_b": [0.4, 0.5, 0.6]}
        out = trial.on_source(base, dict(trial.defaults, marks=json.dumps(kept)))
        self.assertTrue(all(np.array_equal(out[k], np.asarray(v)) for k, v in kept.items()))
        out = trial.on_source(base, dict(trial.defaults, marks=json.dumps({"end_b": kept["end_b"]}), end_a=1))
        self.assertFalse(np.array_equal(out["end_a"], base.co[1]))  # a clicked corner is put on your original
        self.assertTrue(np.array_equal(out["end_b"], np.asarray(kept["end_b"])))


if __name__ == "__main__":
    unittest.main()
