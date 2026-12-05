# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""agentops_recipes: the plain parts (marks to settings, reason codes, recipe names, check_marks). No Blender."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agentops_recipes as RC  # noqa: E402

R_SPHERE = 10.0
SCALE = 3.0  # one eye distance, in model units
FACE = {"eye_R": (0.5, 0.0), "eye_L": (-0.5, 0.0), "nose_tip": (0.0, -0.35), "mouth_R": (0.25, -0.73), "mouth_L": (-0.25, -0.73), "chin": (0.0, -1.06), "bridge": (0.0, 0.12)}
PICKS = ("eye_R", "eye_L", "nose_tip", "mouth_R", "mouth_L", "chin", "bridge")
WORDS = {"eye_R": "right eye", "eye_L": "left eye", "nose_tip": "nose tip", "mouth_R": "right mouth corner", "mouth_L": "left mouth corner", "chin": "chin", "bridge": "bridge of the nose"}


def icosphere(radius, levels):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, dtype=float) / np.linalg.norm(p) for p in v]
    for _ in range(levels):
        cache, out = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = v[a] + v[b]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    co = np.asarray(v) * radius
    tris = np.asarray(f)
    a, b, c = co[tris[:, 0]], co[tris[:, 1]], co[tris[:, 2]]
    flip = (np.cross(b - a, c - a) * (a + b + c)).sum(axis=1) < 0  # outward winding
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return co, tris


def on_sphere(x, z):
    """A point of the sphere in front (+y), x to the model's right, z up: the face's flat coordinates laid on it."""
    p = np.array([x * SCALE, R_SPHERE, z * SCALE])
    return (p / np.linalg.norm(p) * R_SPHERE).tolist()


def made_face():
    return {k: on_sphere(*xy) for k, xy in FACE.items()}


SRC = icosphere(R_SPHERE, 4)


class MarksSettings(unittest.TestCase):
    def test_round_trip(self):
        marks = made_face()
        text = RC.marks_to_setting(marks, PICKS, WORDS)
        self.assertEqual(list(json.loads(text)), list(PICKS))  # in the recipe's own order
        back = RC.setting_to_marks(text)
        for k in PICKS:
            self.assertTrue(np.allclose(back[k], marks[k]))
        self.assertEqual(RC.setting_to_marks(""), {})
        self.assertEqual(RC.setting_to_marks("{not json"), {})

    def bad(self, marks):
        with self.assertRaises(RC.ToolError) as cm:
            RC.marks_to_setting(marks, PICKS, WORDS, {"eye_L": "click the left eye"})
        self.assertEqual(cm.exception.agent_code, "BAD_ARGS")
        return cm.exception

    def test_missing_mark_is_named_in_plain_words(self):
        marks = made_face()
        del marks["eye_L"]
        e = self.bad(marks)
        self.assertIn("left eye", str(e))
        self.assertEqual(e.details["missing"], ["eye_L"])

    def test_unknown_and_bad_points(self):
        e = self.bad(dict(made_face(), nose="x"))
        self.assertEqual(e.details["allowed"], list(PICKS))
        self.bad(dict(made_face(), chin=[1, 2]))
        self.bad(dict(made_face(), chin=[1, 2, float("nan")]))
        self.bad("not an object")


class Names(unittest.TestCase):
    AVAILABLE = ["recipe_face", "recipe_rings_round"]

    def test_good_names(self):
        for name in ("face_layout", "recipe_face", "curiomesh.recipe_face"):
            self.assertEqual(RC.resolve(name, self.AVAILABLE), ("face_layout", "recipe_face"))
        self.assertEqual(RC.resolve("rings_round", self.AVAILABLE)[0], "rings_round")

    def test_unknown_and_hidden(self):
        for name in ("nonsense", "ring_stack"):  # Ring Stack is not shown, so it is not there
            with self.assertRaises(RC.ToolError) as cm:
                RC.resolve(name, self.AVAILABLE)
            self.assertEqual(cm.exception.agent_code, "NOT_FOUND")
            self.assertEqual(cm.exception.details["recipes"], ["face_layout", "rings_round"])
        self.assertEqual(RC.resolve("ring_stack", self.AVAILABLE + ["recipe_ring_stack"])[0], "ring_stack")


class Reasons(unittest.TestCase):
    def test_words_to_codes(self):
        cases = [
            ("Place the right eye mark first.", "", "marks"),
            ("Tool: click the middle first (or set it in the redo panel)", "", "marks"),
            ("Kept as it was: 3 of the new quads would fold.", "", "fold"),
            ("Kept as it was: The new quads would pass through 2 other faces.", "", "cross"),
            ("Kept as it was: 5 of the new quads would be stretched far off your original mesh.", "", "long"),
            ("Kept as it was: this changes the look by +2.0% after baking, and Most Detail Loss allows 1%.", "", "look"),
            ("Not kept: the look would change too much", "look", "look"),
            ("Not kept: the quads would get worse", "worse", "worse"),
            ("Not kept: would add bad faces", "bad faces", "worse"),
            ("", "no better", "no_better"),
            ("Kept as it was: the cut grew over most of the result.", "", "build"),
            ("Kept as it was: the layout needs both eye centres.", "", "build"),
            ("", "", ""),
        ]
        for words, proposal, want in cases:
            self.assertEqual(RC.reason_code(words, proposal), want, words)

    def test_card_numbers(self):
        numbers = [{"key": "per100", "text": "poles 3.1 -> 1.2 per 100", "value": ["poles 3.1 -> 1.2 per 100", 1]}, {"key": "look", "value": [0.5, 1.25], "text": "x"}]
        self.assertEqual(RC.per100_from_numbers(numbers), (3.1, 1.2))
        self.assertAlmostEqual(RC.look_change(numbers), 0.75)
        self.assertIsNone(RC.per100_from_numbers([]))

    def test_kept_entry(self):
        kept = {"marks": json.dumps({"centre": [1, 2, 3]}), "blend": 2, "join_blend": 3, "join_size": 0.9}
        e = RC.kept_entry(kept)
        self.assertEqual((e["marks"], e["join"], e["settings"]), ({"centre": [1.0, 2.0, 3.0]}, {"blend": 3, "size": 0.9}, {"blend": 2}))
        self.assertEqual(RC.kept_all('{"Face Layout": {"a": 1}, "x": 5}'), {"Face Layout": {"a": 1}})


class CheckMarks(unittest.TestCase):
    def face(self, marks):
        return RC.check_marks("face_layout", marks, *SRC[:1], SRC[1])

    def test_made_face_passes(self):
        out = self.face(made_face())
        self.assertEqual(out["warnings"], [], out)
        n = out["numbers"]
        self.assertAlmostEqual(n["eye_distance"], SCALE, delta=0.1)
        self.assertLess(max(n["distance_to_original"].values()), 0.1 * n["eye_distance"])
        self.assertLess(max(n["mirror_error"].values()), 0.02)
        self.assertTrue(all(n["right_is_on_models_right"].values()))
        self.assertAlmostEqual(n["mouth_over_eyes"], 0.5, delta=0.05)
        self.assertGreater(n["model_right"][0], 0.9)  # facing +y with +z up: the model's right is +x

    def test_eyes_swapped(self):
        marks = made_face()
        marks["eye_R"], marks["eye_L"] = marks["eye_L"], marks["eye_R"]
        out = self.face(marks)
        hit = [w for w in out["warnings"] if w["mark"] == "eye_R"]
        self.assertEqual(len(hit), 1, out)
        self.assertIn("right eye", hit[0]["text"])
        self.assertIn("model's left", hit[0]["text"])
        self.assertEqual(len(out["warnings"]), 1, out)  # nothing else is wrong

    def test_mark_off_the_surface(self):
        marks = made_face()
        p = np.asarray(marks["nose_tip"])
        marks["nose_tip"] = (p + p / np.linalg.norm(p) * 1.0).tolist()  # one unit out
        out = self.face(marks)
        hit = [w for w in out["warnings"] if w["mark"] == "nose_tip" and "away from your original" in w["text"]]
        self.assertEqual(len(hit), 1, out)
        self.assertAlmostEqual(out["numbers"]["distance_to_original"]["nose_tip"], 1.0, delta=0.1)

    def test_mouth_below_chin_and_lopsided(self):
        marks = made_face()
        marks["mouth_L"] = on_sphere(-0.9, -0.73)  # far from its mirror image
        out = self.face(marks)
        self.assertTrue(any(w["mark"] == "mouth_L" for w in out["warnings"]), out)
        marks = made_face()
        marks["mouth_R"], marks["mouth_L"] = on_sphere(0.25, -1.3), on_sphere(-0.25, -1.3)  # under the chin
        out = self.face(marks)
        self.assertTrue(any("chin" in w["text"] or w["mark"] == "chin" for w in out["warnings"]), out)

    def test_rings_round(self):
        a, b = on_sphere(0, 0), on_sphere(0.5, 0)
        out = RC.check_marks("rings_round", {"centre": a, "reach": b}, *SRC[:1], SRC[1])
        self.assertEqual(out["warnings"], [])
        self.assertAlmostEqual(out["numbers"]["reach_length"], np.linalg.norm(np.subtract(a, b)))
        zero = RC.check_marks("rings_round", {"centre": a, "reach": a}, *SRC[:1], SRC[1])
        self.assertEqual([w["mark"] for w in zero["warnings"]], ["reach"])
        far = (np.asarray(a) * 1.3).tolist()  # 3 units off the surface, reach 1.5
        out = RC.check_marks("rings_round", {"centre": far, "reach": b}, *SRC[:1], SRC[1])
        self.assertIn("centre", [w["mark"] for w in out["warnings"]])

    def test_closest_point_and_triangle(self):
        p, d, t = RC.closest_on_original(*SRC[:1], SRC[1], [[0.0, 0.0, R_SPHERE + 2.0]])
        self.assertAlmostEqual(float(d[0]), 2.0, delta=0.1)
        self.assertTrue(0 <= int(t[0]) < len(SRC[1]))


if __name__ == "__main__":
    unittest.main()
