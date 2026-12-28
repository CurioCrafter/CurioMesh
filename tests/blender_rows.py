# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Run with: blender --background --factory-startup --python tests/blender_rows.py -- <module name>

<module name> is the installed extension, e.g. bl_ext.user_default.curiomesh: the helper's files go into its user folder.

With Background Blender Processes on, Even Rows starts a helper Blender, lays rows on the mesh and stops the helper, with no warning (issue 7: stopping
the helper failed on every run, and no Blender test ran Even Rows).
"""

import importlib
import sys

import addon_utils
import bmesh

MODULE = sys.argv[sys.argv.index("--") + 1]
addon_utils.enable(MODULE, default_set=True)
autoretopo = importlib.import_module(MODULE + ".autoretopo")

sphere = bmesh.new()
bmesh.ops.create_icosphere(sphere, subdivisions=5, radius=1.0)
co = [tuple(v.co) for v in sphere.verts]
faces = [tuple(v.index for v in f.verts) for f in sphere.faces]
sphere.free()

job = autoretopo.AutoJob(co, faces, [0] * len(faces), 6.0, style="ROWS", helpers=True)
while job.busy:
    job.step(1.0)
assert not job.warnings, job.warnings
assert job._worker is None, "the helper Blender is still held"
assert job.report and job.report["faces"] > 0, job.report
print("even rows OK", job.report["faces"])
