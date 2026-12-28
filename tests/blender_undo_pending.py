"""Undo between a draw and its deferred build must drop the build: it holds objects that undo removed (Blender crashed).

blender -b --factory-startup --python tests/blender_undo_pending.py
"""

import importlib
import os
import sys
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
addon = importlib.import_module(REPO.name)
addon.register()
overlay = importlib.import_module(REPO.name + ".overlay")
bpy.ops.ed.undo_push(message="a")
bpy.ops.mesh.primitive_cube_add()
bpy.ops.ed.undo_push(message="b")
ran = []
bad = []
for what, op in (("undo", bpy.ops.ed.undo), ("redo", bpy.ops.ed.redo)):
    overlay.drawn_arrays("test", what, lambda: ran.append(1))
    op()
    overlay._build_pending()
    if ran:
        bad.append(what)
cube = bpy.context.active_object
overlay.drawn_arrays("test", "removed", lambda: cube.name)
bpy.data.objects.remove(cube)
overlay._build_pending()
if overlay._draw_errors:
    bad.append("a removed object is reported as a draw error")
addon.unregister()
if any("_curiomesh_forget_pending" == f.__name__ for h in overlay.PENDING_HANDLERS for f in h):
    bad.append("handler left after unregister")
print("FAILS:", bad, flush=True)
os._exit(1 if bad else 0)
