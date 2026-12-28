# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Make Game-Ready Asset: the budget, the words of the progress readout, the failure text, and the export function the
button and the Export for Game Engine dialog share (run against mocked bpy, tests/fakebpy.py)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import fakebpy  # noqa: E402
import profiles  # noqa: E402


class Budget(unittest.TestCase):
    def test_default_depends_on_use_and_any_number_is_kept(self):
        self.assertEqual(profiles.game_ready_faces("GAME"), 30_000)
        self.assertEqual(profiles.game_ready_faces("SCAN"), 50_000)
        self.assertEqual(profiles.game_ready_faces("ANIMATION"), 30_000)
        self.assertEqual(profiles.game_ready_faces("GAME", 2_000_000), 2_000_000)  # no hidden cap

    def test_fit_keeps_the_ratios_and_leaves_small_sets_alone(self):
        self.assertEqual(profiles.fit_budget([50000, 25000, 12500], 100000), [50000, 25000, 12500])
        self.assertEqual(profiles.fit_budget([60000, 30000, 15000], 30000), [30000, 15000, 7500])
        self.assertEqual(profiles.fit_budget([60000, 30000, 15000], 0), [60000, 30000, 15000])
        self.assertEqual(profiles.fit_budget([100, 50, 20], 10)[2], 12)  # never so few that nothing is left


class Words(unittest.TestCase):
    def setUp(self):
        self.gr = fakebpy.load("game_ready")
        patch = mock.patch.object(self.gr, "tr", lambda text: text)  # English, whatever the mocked Blender says
        patch.start()
        self.addCleanup(patch.stop)

    def test_stages_follow_the_plan(self):
        gr = self.gr
        self.assertTrue(gr.search_words(0, "", 0.0)[0].startswith("1 of 5 Reducing"))
        self.assertTrue(gr.stage_words(0, "Making the bake UVs", 0.5)[0].startswith("2 of 5 Making UVs"))
        words, share = gr.stage_words(0, "Baking the Normal map (1 of 4)", 0.0)
        self.assertTrue(words.startswith("3 of 5 Baking the Normal map") and "Blender waits here" in words)
        self.assertTrue(gr.stage_words(1, "Baking the Normal map (1 of 4)", 0.0)[0].startswith("4 of 5 Making LODs, LOD1"))
        self.assertTrue(gr.search_words(2, "", 0.5)[0].startswith("4 of 5 Making LODs, LOD2"))

    def test_progress_only_goes_forward(self):
        gr = self.gr
        shares = [gr.search_words(0, "", 0.5)[1], gr.stage_words(0, "Making the bake UVs", 0.5)[1], gr.stage_words(0, "Baking x", 0.5)[1],
                  gr.search_words(1, "", 0.5)[1], gr.stage_words(1, "Baking x", 1.0)[1], gr.stage_words(2, "Baking x", 1.0)[1], gr.overall(3, 0.0)]
        self.assertEqual(shares, sorted(shares))
        self.assertLess(shares[-1], 1.0)  # the files are still to come
        self.assertEqual(gr.overall(3, gr.EXPORT_WEIGHT), 1.0)

    def test_quick_uvs_above_the_switch_over_and_ours_on_request(self):
        gr = self.gr
        gs = SimpleNamespace(auto_profile="GAME", game_faces=0, lod0_percent=50.0)
        mesh = lambda n: SimpleNamespace(data=SimpleNamespace(polygons=range(n)))  # noqa: E731
        with mock.patch.object(gr.uvbake, "MODE", "CURIO"):
            self.assertEqual(gr.uv_method(gs, mesh(60_000)), "PROJECT")
            self.assertEqual(gr.uv_method(gs, mesh(60_000), own_uvs=True), "CURIO")  # at any size
            self.assertEqual(gr.uv_method(gs, mesh(2 * gr.NEW_UVS_FACES)), "CURIO")
            gs.game_faces = gr.NEW_UVS_FACES
            self.assertEqual(gr.uv_method(gs, mesh(60_000)), "CURIO")
        with mock.patch.object(gr.uvbake, "MODE", "SMART"):  # UVs: Off
            self.assertEqual(gr.uv_method(gs, mesh(100)), "PROJECT")

    def test_bake_failure_text(self):
        gr = self.gr
        self.assertIsNone(gr.bake_failure(["", ", 4 textures baked at 2048"]))
        self.assertEqual(gr.bake_failure(["", ". Bake failed: NORMAL bake did not finish"]), "NORMAL bake did not finish")


class Export(unittest.TestCase):
    def run_export(self, engine_key):
        ge = fakebpy.load("game_export")
        material, node, image = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        image.name = "Chest_LOD0_CurioMesh_Normal"
        node.image = image
        context = mock.MagicMock()
        obj = mock.MagicMock()
        with mock.patch.object(ge, "_nodes", lambda objects: iter([(material, node)])), mock.patch.object(ge, "write_png") as write, \
                mock.patch.object(ge, "is_normal_map", return_value=True), mock.patch.object(ge.os, "remove") as remove:
            path, text = ge.export_objects(context, [obj], "out/Chest.fbx", ge.ENGINES[engine_key])
        return ge, path, text, write, remove, node, image

    def test_name_and_directx_flip(self):
        ge, path, text, write, _remove, node, image = self.run_export("UNREAL")
        self.assertTrue(path.endswith("Chest.fbx"))
        self.assertTrue(write.call_args.kwargs["flip"])  # green flipped for a DirectX engine
        self.assertIn("flipped for DirectX", text)
        self.assertIs(node.image, image)  # the material's image is back

    def test_opengl_engine_does_not_flip_and_glb_drops_its_pngs(self):
        ge, path, text, write, remove, node, image = self.run_export("GODOT")
        self.assertTrue(path.endswith("Chest.glb"))
        self.assertFalse(write.call_args.kwargs["flip"])
        self.assertEqual(remove.call_count, 1)  # the textures are inside the .glb
        self.assertIs(node.image, image)


if __name__ == "__main__":
    unittest.main()
