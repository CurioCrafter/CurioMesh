# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Run with: blender --background --factory-startup --python tests/blender_rows.py

Even Rows starts a helper Blender, lays rows on the mesh and stops the helper, with no warning (issue 7: stopping
the helper failed on every run, and no Blender test ran Even Rows).
"""

import importlib
from pathlib import Path
import sys

import bmesh
import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
addon.register()
autoretopo = importlib.import_module(REPO.name + ".autoretopo")

sphere = bmesh.new()
bmesh.ops.create_icosphere(sphere, subdivisions=5, radius=1.0)
co = [tuple(v.co) for v in sphere.verts]
faces = [tuple(v.index for v in f.verts) for f in sphere.faces]
sphere.free()

job = autoretopo.AutoJob(bpy.context, co, faces, [0] * len(faces), 6.0, style="ROWS")
job.wait()
assert not job.warnings, job.warnings
assert job._worker is None, "the helper Blender is still held"
assert job.report and job.report["faces"] > 0, job.report
print("even rows OK", job.report["faces"])
