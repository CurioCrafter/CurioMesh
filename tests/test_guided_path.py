# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The guided path: which step shows when, that a picked step is dropped with the mesh or result it was picked for, and
that every line fits a default sidebar. The real flow.py, against mocked bpy (tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402


def mesh(name):
    return NS(name=name, type="MESH", data=NS(name=name + "_Mesh"))


class Flow(unittest.TestCase):
    def setUp(self):
        self.flow = fakebpy.load("flow")
        fakebpy.load("panel")
        self.G = self.flow.G
        self.ctx = NS(object=mesh("Cube"), scene=NS(curiomesh_flow="", curiomesh_guided=NS(auto_profile="GAME", auto_style="DETAIL")))
        self.busy = None
        for patch in (
            mock.patch.dict(self.G.state, {"applied": "", "applied_to": {}, "auto_base": None, "res": None}),
            mock.patch.object(self.G, "_source_mesh", side_effect=lambda ctx: ctx.object),
            mock.patch.object(self.G, "progress_info", side_effect=lambda kind=None: self.busy),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def result(self, number):
        self.G.state.update(auto_base={"id": number}, res={"faces": []})

    def test_step_follows_what_happens(self):
        flow, ctx = self.flow, self.ctx
        self.assertEqual(flow.step(ctx), flow.ASSET)
        flow.go(ctx, flow.METHODS_STEP)
        self.assertEqual(flow.step(ctx), flow.METHODS_STEP)
        self.busy = (0.4, "x")
        self.assertEqual(flow.step(ctx), flow.MAKE)
        self.busy = None
        self.result(1)
        self.assertEqual(flow.step(ctx), flow.CHECK)
        flow.go(ctx, flow.MAKE)
        self.assertEqual(flow.step(ctx), flow.MAKE)
        self.result(2)  # made again: back to checking it
        self.assertEqual(flow.step(ctx), flow.CHECK)
        ctx.object = None
        self.G.state.update(auto_base=None, res=None)
        self.assertEqual(flow.step(ctx), 0)

    def test_applied_only_for_what_was_written(self):
        flow, ctx = self.flow, self.ctx
        self.G.state.update(applied="9 faces written to Cube", applied_to={"Cube": "Cube_Mesh"})
        self.assertEqual(flow.step(ctx), flow.FINISH)
        ctx.object = mesh("Other")
        self.assertEqual(flow.step(ctx), flow.ASSET)
        ctx.object = NS(name="Cube", type="MESH", data=NS(name="Before"))  # Replace, then Ctrl+Z
        self.assertEqual(flow.step(ctx), flow.ASSET)

    def test_picked_step_belongs_to_its_mesh(self):
        flow, ctx = self.flow, self.ctx
        flow.go(ctx, flow.METHODS_STEP)
        ctx.object = mesh("Other|3")
        self.assertEqual(flow.step(ctx), flow.ASSET)
        flow.go(ctx, flow.PARTS)
        self.assertEqual(flow.step(ctx), flow.PARTS)
        for broken in ("", "|", "setup:Other|9", "x|2", "setup:Other|3|"):
            ctx.scene.curiomesh_flow = broken
            self.assertEqual(flow.step(ctx), flow.ASSET, broken)

    def test_methods_plug_in(self):
        flow, gs = self.flow, self.ctx.scene.curiomesh_guided
        flow.METHODS["ROWS"].use(gs)
        self.assertEqual([k for k, m in flow.METHODS.items() if m.picked(gs)], ["ROWS"])
        with mock.patch.dict(flow.METHODS):
            flow.add_method("NEW", "New One", "Does new things.", "NONE", lambda g: setattr(g, "auto_style", "NEW"), lambda g: g.auto_style == "NEW")
            flow.METHODS["NEW"].use(gs)
            self.assertEqual([k for k, m in flow.METHODS.items() if m.picked(gs)], ["NEW"])
        gs.auto_profile = "BLOCKOUT"
        self.assertFalse(any(m.fits(gs) for m in flow.METHODS.values()))

    def test_a_broken_section_says_so(self):
        flow = self.flow
        with mock.patch.dict(flow.SECTIONS, {}, clear=True), mock.patch.object(flow.overlay, "wrap_label") as said:
            flow.add_section(3, lambda layout, ctx: 1 / 0)
            flow.add_section(3, lambda layout, ctx: True)
            self.assertTrue(flow.draw_sections(mock.MagicMock(), self.ctx, 3))
            self.assertIn("ZeroDivisionError", said.call_args.args[1])

    def test_problems_look_like_problems(self):
        bad = self.G._is_problem
        for text in ("9 faces written to A, Bake failed: no space", "9 faces | Stopped: the UVs are a plain copy", "The parts could not be kept", "Out of memory"):
            self.assertTrue(bad(text), text)
        for text in ("Stopped. Press Start to try again", "1,200 faces (90% fewer)", "9 faces written to A"):
            self.assertFalse(bad(text), text)

    def test_says_when_found_parts_joined(self):
        """Parts too small for the result join a neighbour: the panel says how many were found and kept, never only the smaller number."""
        live = fakebpy.load("seglive")
        seg = live.view.seg
        with mock.patch.dict(seg, {"found": (12, 7, 5), "parts": [{}] * 7, "live": None}):
            self.assertIn("12 parts found, 7 kept", live.joined_note())
            self.assertIn("Lower Smallest Part", live.joined_note())
            seg["found"] = (12, 7, 0)  # at 0 that setting is not the reason, so it is not blamed
            self.assertNotIn("Smallest Part", live.joined_note())
            seg["parts"] = [{}] * 6  # merged by hand since: the numbers no longer hold
            self.assertEqual(live.joined_note(), "")
            seg.update(parts=[{}] * 12, found=(12, 12, 0))
            self.assertEqual(live.joined_note(), "")
            seg["found"] = None
            self.assertEqual(live.joined_note(), "")


if __name__ == "__main__":
    unittest.main()
