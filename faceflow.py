# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Face Flow: the recipe tools (triadq/recipes.py) as Look First tools, with their rows in the Adjust panel.

Each tool asks for a few clicks on the result (marks), shows the new quads as a ghost with their poles and a card
(faces, poles per 100 corners, look change after baking), and changes nothing until Apply: one Undo step and one
History entry, the same way every Tidy Tool does it (`tidylive`). A placed mark can be dragged to a new spot; the
ghost is worked out again when it is let go. Again opens the last one on the same marks.
"""

from __future__ import annotations

import bpy

from . import icons, overlay, tidylive, tidytools
from .translations import tr
from .triadq import faceskeleton as FS
from .triadq import recipes as R

PICK = tidytools.PICK
SHOW_RING_STACK = False  # 1.0: the button ships only if its gate passes; the tool and its tests stay
MARKS_TIP = "The marks kept last time, as points on your original mesh. Empty: click them in the viewport"
BLEND_TIP = "Rings of faces round the new quads that are built again from your original, so they meet the new quads without a seam. Higher can take longer"
GOING_TIP = "When the join is refused, tries again one ring wider while fewer faces are refused, and tries several joins and keeps the best"
TIME_TIP = "How long Keep going looks for a join, in seconds, before it shows the best so far; Keep going then goes on from there. 0 looks until it is done. Higher can take longer"


class _Recipe(tidytools._Tool):
    bl_options = {"REGISTER", "UNDO"}

    def _scope(self, context) -> str:
        return "WHOLE"  # a recipe finds its own region from the marks

    def _pick(self, context) -> dict:
        return source_pick()


def source_pick() -> dict:
    """Your original mesh as triangles: the new quads are laid on it (kept with the source's other lookups)."""
    co, faces = tidylive._source()
    if co is None:
        return {}
    kept = tidylive._source_kept(co)
    if "tris" not in kept:
        kept["tris"] = FS.triangles_of(faces)
    return {"source": (co, kept["tris"])}


def _mark(name: str, words: str):
    return bpy.props.IntProperty(name=name, description=f"The {words} you clicked, as a corner number of the result. -1 asks you to click it in the viewport", default=-1, min=-1, options=PICK)


class CURIOMESH_OT_recipe_face(_Recipe, bpy.types.Operator):
    bl_idname = "curiomesh.recipe_face"
    bl_label = "Face Layout"
    bl_description = "Click the eyes, nose tip, mouth corners, chin and nose bridge to give the face hand-made rows, with rings round the eyes and the mouth. Use it on heads you will animate or show up close"
    trial = R.FaceLayout

    eye_R: _mark("Right Eye", "middle of the right eye")
    eye_L: _mark("Left Eye", "middle of the left eye")
    nose_tip: _mark("Nose Tip", "nose tip")
    mouth_R: _mark("Right Mouth Corner", "right mouth corner")
    mouth_L: _mark("Left Mouth Corner", "left mouth corner")
    chin: _mark("Chin", "chin")
    bridge: _mark("Nose Bridge", "bridge of the nose")
    marks: bpy.props.StringProperty(name="Marks", description=MARKS_TIP, default="")
    detail: bpy.props.FloatProperty(name="Detail", description="How many quads the face gets compared with the result now (1 = the same). Higher gives more rings and can take longer", default=1.0, min=0.05, soft_max=4.0, max=1000.0)
    faces: bpy.props.IntProperty(name="Face Quads", description="How many quads the face gets. 0 uses Detail instead. Higher gives more rings and can take longer", default=R.FACE_QUADS, min=0, soft_max=6000, max=10000000)
    blend: bpy.props.IntProperty(name="Blend Width", description=BLEND_TIP, default=1, min=0, soft_max=8, max=100000)
    keep_going: bpy.props.BoolProperty(name="Keep Going", description=GOING_TIP, default=False)
    join_seconds: bpy.props.FloatProperty(name="Join Time", description=TIME_TIP, default=R.JOIN_SECONDS, min=0.0, soft_max=3600.0, max=1e9)


class CURIOMESH_OT_recipe_ring_stack(_Recipe, bpy.types.Operator):
    bl_idname = "curiomesh.recipe_ring_stack"
    bl_label = "Ring Stack"
    bl_description = "Click both ends of a leg, arm, handle or column to give it even rings, every ring closed. Use it on round parts that bend or should read as a tube"
    trial = R.RingStack

    end_a: _mark("First End", "first end")
    end_b: _mark("Second End", "second end")
    marks: bpy.props.StringProperty(name="Marks", description=MARKS_TIP, default="")
    spokes: bpy.props.IntProperty(name="Sides", description="Corners on every ring. 0 picks them from the quad size of the result. Higher can take longer", default=0, min=0, soft_max=64, max=100000)
    rings: bpy.props.IntProperty(name="Rings", description="Rings between the two ends. 0 picks them from the quad size of the result. Higher can take longer", default=0, min=0, soft_max=100, max=100000)
    blend: bpy.props.IntProperty(name="Blend Width", description=BLEND_TIP, default=1, min=0, soft_max=8, max=100000)
    keep_going: bpy.props.BoolProperty(name="Keep Going", description=GOING_TIP, default=False)
    join_seconds: bpy.props.FloatProperty(name="Join Time", description=TIME_TIP, default=R.JOIN_SECONDS, min=0.0, soft_max=3600.0, max=1e9)


class CURIOMESH_OT_recipe_rings_round(_Recipe, bpy.types.Operator):
    bl_idname = "curiomesh.recipe_rings_round"
    bl_label = "Rings Round"
    bl_description = "Click the middle of an eye, mouth or socket, then where the rings should end, to put nested rings round it. Use it where a round shape should keep its outline"
    trial = R.RingsRound

    centre: _mark("Centre", "middle of the eye, mouth or socket")
    reach: _mark("Edge", "place where the rings end")
    marks: bpy.props.StringProperty(name="Marks", description=MARKS_TIP, default="")
    spokes: bpy.props.IntProperty(name="Sides", description="Corners on every ring, made a multiple of 4. 0 picks them from the quad size of the result. Higher can take longer", default=0, min=0, soft_max=64, max=100000)
    rings: bpy.props.IntProperty(name="Rings", description="Rings round the centre. 0 picks them from the quad size of the result. Higher can take longer", default=0, min=0, soft_max=40, max=100000)
    blend: bpy.props.IntProperty(name="Blend Width", description=BLEND_TIP, default=1, min=0, soft_max=8, max=100000)
    keep_going: bpy.props.BoolProperty(name="Keep Going", description=GOING_TIP, default=False)
    join_seconds: bpy.props.FloatProperty(name="Join Time", description=TIME_TIP, default=R.JOIN_SECONDS, min=0.0, soft_max=3600.0, max=1e9)


CLASSES = (CURIOMESH_OT_recipe_face, CURIOMESH_OT_recipe_ring_stack, CURIOMESH_OT_recipe_rings_round)

# The recipes as `tidytools.Tool` rows, so the agent commands (agentops_tools `tools.*`) find them as they find the
# Tidy Tools. Ring Stack is listed only when its button is shown. The panel does not read this.
TOOLS = [tidytools.Tool("LOOPS", "curiomesh.recipe_face", "Face Layout", "USER", "USER")]
if SHOW_RING_STACK:
    TOOLS.append(tidytools.Tool("LOOPS", "curiomesh.recipe_ring_stack", "Ring Stack", "MESH_CYLINDER", "MESH_CYLINDER"))
TOOLS.append(tidytools.Tool("LOOPS", "curiomesh.recipe_rings_round", "Rings Round", "tool_ring", "MESH_CIRCLE"))


def draw(layout, gs) -> None:
    """The Face Flow rows, under Face Loops in Adjust."""
    col = layout.column(align=True)
    col.label(text="Face Flow", **icons.kw("view_flow", "FORCE_CURVE"))
    if not tidytools.result_ready():
        sub = col.column(align=True)
        sub.active = False
        overlay.wrap_label(sub, "Make a result first with Start. Then click a few marks and a part gets hand-made rows.", width=36, limit=2)
        return
    col.operator("curiomesh.recipe_face", text=tr("Face Layout"), icon="USER")
    row = col.row(align=True)
    if SHOW_RING_STACK:
        row.operator("curiomesh.recipe_ring_stack", text=tr("Ring Stack"), icon="MESH_CYLINDER")
    row.operator("curiomesh.recipe_rings_round", text=tr("Rings Round"), **icons.kw("tool_ring", "MESH_CIRCLE"))


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
