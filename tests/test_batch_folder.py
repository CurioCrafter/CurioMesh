# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Batch a Folder without Blender: the file list, skip-if-done, a failing file and the loop going on, the failed-first
report, the memory wait, the header face count and the time estimate."""

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("cm_batch_report", Path(__file__).resolve().parents[1] / "batch_report.py")
B = importlib.util.module_from_spec(_spec)
sys.modules["cm_batch_report"] = B
_spec.loader.exec_module(B)


def ok_row(rel):
    return {"file": rel, "status": "ready", "ready": {"level": "YES", "title": "Fit for a game prop: yes", "reasons": [], "line": "100 faces"}, "pictures": [f"p/{Path(rel).stem}.png"], "faces_before": 10, "faces_after": 5, "view_change": 1.0, "texture": "512", "seconds": 3}


class Batch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.models, self.out = self.root / "m", self.root / "out"
        for name in ("b.glb", "a.obj", "c/deep.fbx", "notes.txt", "c/tex.png", "z.GLTF"):
            p = self.models / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")

    def tearDown(self):
        self.tmp.cleanup()

    def test_list_is_only_meshes_and_sorted(self):
        self.assertEqual(B.list_models(self.models), ["a.obj", "b.glb", "c/deep.fbx", "z.GLTF"])

    def test_done_files_are_skipped_and_failed_ones_tried_again(self):
        files = B.list_models(self.models)
        B.write_json(B.row_path(self.out, "a.obj"), ok_row("a.obj"))
        B.write_json(B.row_path(self.out, "b.glb"), B.failed_row("b.glb", "old"))
        seen = []

        def run(rel):
            seen.append(rel)
            return ok_row(rel)

        B.run_all(files, self.out, run)
        self.assertEqual(seen, ["b.glb", "c/deep.fbx", "z.GLTF"])

    def test_a_failing_file_is_a_failed_row_and_the_loop_goes_on(self):
        def run(rel):
            if rel == "b.glb":
                raise MemoryError("out of memory")
            return ok_row(rel)

        notes = []
        rows = B.run_all(B.list_models(self.models), self.out, run, lambda **k: notes.append(k))
        self.assertEqual([r["status"] for r in rows], ["ready", "failed", "ready", "ready"])
        self.assertIn("out of memory", rows[1]["reason"])
        self.assertEqual((notes[-1]["state"], notes[-1]["ready"], notes[-1]["failed"]), ("done", 3, 1))
        self.assertEqual(set(B.load_rows(self.out)), {"a.obj", "b.glb", "c/deep.fbx", "z.GLTF"})

    def test_stop_ends_between_files_and_start_again_continues(self):
        calls = []
        rows = B.run_all(B.list_models(self.models), self.out, lambda rel: (calls.append(rel), ok_row(rel))[1], stopped=lambda: len(calls) >= 2)
        self.assertEqual(len(rows), 2)
        again = []
        B.run_all(B.list_models(self.models), self.out, lambda rel: (again.append(rel), ok_row(rel))[1])
        self.assertEqual(again, ["c/deep.fbx", "z.GLTF"])
        self.assertEqual(B.stopped_status({"state": "running", "index": 3, "total": 4})["index"], 2)
        self.assertEqual(B.progress_words({"state": "stopped", "index": 2, "total": 4}), "Stopped after 2 of 4. Start again to continue")

    def test_report_lists_failed_files_first(self):
        rows = [ok_row("a.obj"), B.failed_row("b.glb", "no mesh found"), ok_row("c/deep.fbx")]
        page = B.write_report(self.out, rows).read_text(encoding="utf-8")
        self.assertLess(page.index("b.glb"), page.index("a.obj"))
        self.assertIn("Failed: no mesh found", page)
        self.assertIn("Batch done: 2 ready, 1 failed", page)
        self.assertIn('src="p/a.png"', page)  # relative picture paths
        self.assertEqual([r["file"] for r in json.loads((self.out / "report.json").read_text())][0], "b.glb")
        self.assertEqual(B.done_words(rows), "Batch done: 2 ready, 1 failed. Open the report.")

    def test_memory_wait_says_so_and_can_be_stopped(self):
        free, notes, naps = iter([1.0, 1.0, 5.0]), [], []
        self.assertTrue(B.wait_for_memory(lambda: next(free), 3.0, lambda **k: notes.append(k), sleep=naps.append))
        self.assertEqual((len(naps), notes), (2, [{"state": "waiting", "message": "Waiting for free memory"}]))
        self.assertFalse(B.wait_for_memory(lambda: 0.0, 3.0, lambda **k: None, stopped=lambda: True))
        self.assertGreater(B.floor_gb(2**30), B.floor_gb(0))

    def test_faces_from_the_header_and_the_estimate(self):
        doc = {"accessors": [{"count": 300}, {"count": 90}], "meshes": [{"primitives": [{"indices": 0, "attributes": {"POSITION": 1}}, {"attributes": {"POSITION": 1}}]}]}
        raw = json.dumps(doc).encode()
        raw += b" " * (-len(raw) % 4)
        (self.models / "h.glb").write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(raw)) + struct.pack("<I", len(raw)) + b"JSON" + raw)
        self.assertEqual(B.quick_faces(self.models / "h.glb"), 100 + 30)
        (self.models / "o.obj").write_bytes(b"v 0 0 0\nf 1 1 1\nf 1 1 1\n")
        self.assertEqual(B.quick_faces(self.models / "o.obj"), 2)
        low, high = B.estimate(self.models, ["o.obj", "h.glb"], lambda faces: (faces, 2 * faces))
        self.assertEqual((low, high), (132, 264))


if __name__ == "__main__":
    unittest.main()
