# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Run with: blender --background --factory-startup --python-exit-code 1 --python tests/blender_broken.py

The broken meshes of `broken_meshes.py` as real Blender meshes, through the add-on's own reading of them, Auto and the
defect check: a result Blender can hold, or a refusal in words. `-- 200` adds 200 more meshes with several faults each.
"""

import importlib
from pathlib import Path
import sys

import bpy
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO.parent), str(REPO), str(REPO / "tests")]
import broken_meshes  # noqa: E402
from test_broken_meshes import Bad, judge, sound  # noqa: E402

addon = importlib.import_module(REPO.name)
addon.register()
autoretopo = importlib.import_module(REPO.name + ".autoretopo")
checks = importlib.import_module(REPO.name + ".triadq.checks")
guided = importlib.import_module(REPO.name + ".guided")
REFUSALS = ("there are no faces to work on", "not at a real position")


def finished(job):
    job.wait()
    if job.warnings:
        if not any(words in job.warnings[0] for words in REFUSALS):
            raise Bad(f"failed: {job.warnings}")
    else:
        sound(job.output["co"], job.output["faces"], True)


def auto(co, faces, finite):
    finished(autoretopo.AutoJob(bpy.context, co, faces, [0] * len(faces), 6.0))


def add_on(co, faces, finite):
    """As a person has it: a Blender mesh, welded and read by the add-on."""
    mesh = bpy.data.meshes.new("Broken")
    obj = bpy.data.objects.new("Broken", mesh)
    try:
        mesh.from_pydata(co.tolist(), [], faces)
        src = guided._source_data(obj)
        if not np.isfinite(src["co"]).all():
            raise Bad("a point that is not at a real position was let in")
        finished(autoretopo.AutoJob(bpy.context, src["co"], src["faces"], src["mat"], 6.0))
    finally:
        guided.state["src"] = None
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)


def defects(co, faces, finite):
    if finite:
        checks.defects(co, faces)
        checks.defects(co, faces, co, faces)


more = int(sys.argv[sys.argv.index("--") + 1]) if "--" in sys.argv else 0
failed = []
for name, co, faces in broken_meshes.cases(11, more):
    for call in (add_on, defects) + ((auto,) if not np.isfinite(co).all() or not faces else ()):
        wrong = judge(call, co, faces)
        if wrong:
            failed.append(f"{call.__name__} <- {name}: {wrong}")
assert not failed, "\n" + "\n".join(failed)

# Nothing but bow ties, or nothing but flat faces: a refusal in words, not a NumPy error.
square = np.array([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
row = np.array([(float(i), 0.0, 0.0) for i in range(4)])
for co, faces in ((square, [(0, 2, 1, 3)]), (row, [(0, 1, 2, 3)]), (row, [(0, 1, 2), (1, 2, 3)])):
    auto(co, faces, True)

# A stray point far away must not change the result: it used to shrink the mesh to a few pixels for the camera check.
co, faces = broken_meshes.ball(24, 48)
counts = []
for points in (co, np.vstack((co, [(900.0, 0.0, 0.0)]))):
    job = autoretopo.AutoJob(bpy.context, points, faces, [0] * len(faces), 6.0)
    finished(job)
    counts.append(job.report["faces"])
assert counts[0] == counts[1], counts
print("broken meshes OK", counts[0])
