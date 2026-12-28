# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""The guided path: What is it, Find parts, Choose methods, Make it, Check it, Finish.

One step is on screen at a time, with one main button, a line saying what it does, Back and Skip. The step follows
what is happening (a result on screen is step 5), and the numbered strip goes to any step that makes sense now. The
step you picked lives on the scene, so Ctrl+Z takes it back; it is dropped by itself once the situation changes.

A new way of laying out faces adds one button to step 3 with `add_method(...)`. A module with more to show (the Part
Plan: one row per part) draws it itself, at the top of its step, with `add_section(step, draw)`."""

from __future__ import annotations

import json
import time
from collections import namedtuple

import bpy
import numpy as np

from . import guided as G
from . import icons, overlay, profiles, segment_goals, segments, seglive, sliced, tidylive
from .translations import tip, tr
from .triadq import segment as S
from .triadq import tasks

WIDTH = 36
ASSET, PARTS, METHODS_STEP, MAKE, CHECK, FINISH = range(1, 7)
NAMES = {ASSET: "What is it?", PARTS: "Find parts", METHODS_STEP: "Choose methods", MAKE: "Make it", CHECK: "Check it", FINISH: "Finish"}
HINTS = {
    ASSET: "Pick what your model is. It sets good starting values for the next steps.",
    PARTS: "Splits your model into parts, shown in colours, so you can redo one part at a time later. Skip it and CurioMesh finds them for you.",
    METHODS_STEP: "Pick how the new faces are laid out and how much detail to keep.",
    MAKE: "Builds a clean, lighter copy on top of your model.",
    CHECK: "Look at the new mesh. Fix the bad spots if there are any, or change it with the tools below.",
    FINISH: "Writes the new mesh into your scene. Set the options below first if you need them.",
}
DONE_HINT = "All done. Export it, or click another mesh to start again."
CAN_GO = {"none": (), "working": (MAKE,), "setup": (1, 2, 3, 4), "result": (1, 2, 3, 4, 5, 6), "applied": (1, 2, 3, 4, 6)}
STARTS_AT = {"none": 0, "working": MAKE, "setup": ASSET, "result": CHECK, "applied": FINISH}
FOUND = "found"  # in the saved parts: found here before a search, and when (segment_goals.FindJob tidies such parts to the result)


# --------------------------------------------------------------------------- the methods of step 3

Method = namedtuple("Method", ("label", "why", "icon", "use", "picked", "fits"))
METHODS: dict[str, Method] = {}


def add_method(key: str, label: str, why: str, icon: str, use, picked, fits=lambda gs: True) -> None:
    """One more button in step 3. `use(gs)` sets it, `picked(gs)` is True while it is the one in use, `fits(gs)` hides
    it where it can't work. `why` is one short sentence: what the user will get."""
    METHODS[key] = Method(label, why, icon, use, picked, fits)


def _style(key: str):
    return (lambda gs: setattr(gs, "auto_style", key)), (lambda gs: gs.auto_style == key)


def _searches(gs) -> bool:
    return gs.auto_profile not in profiles.BLOCKOUT_USES


add_method("DETAIL", "Fewest Faces", "Keeps the look with the fewest faces. Some faces can look slanted.", "MOD_DECIM", *_style("DETAIL"), _searches)
add_method("BALANCED", "Balanced", "The same look with far fewer messy points, for more faces.", "MOD_REMESH", *_style("BALANCED"), _searches)
add_method("ROWS", "Even Rows", "Even squares in long rows. Small sharp detail gets softer.", "MESH_GRID", *_style("ROWS"), _searches)


SECTIONS: dict[int, list] = {}  # step -> [draw(layout, context)]


def add_section(at: int, draw_it) -> None:
    """`draw_it(layout, context)` is drawn at the top of step `at`, under its hint. It returns True when it drew
    something. In step 3 the buttons for the whole model then sit below it."""
    SECTIONS.setdefault(at, []).append(draw_it)


# --------------------------------------------------------------------------- which step


def _panel():
    from . import panel  # late: panel draws this module

    return panel


def applied(context) -> bool:
    """The active mesh is one the last Apply wrote. False once another mesh is picked or Ctrl+Z took the Apply back."""
    obj = context.object
    made = G.state.get("applied_to") or {}
    return bool(G.state["applied"]) and obj is not None and obj.type == "MESH" and made.get(obj.name) == obj.data.name


def phase(context) -> str:
    if G.progress_info("AUTO") is not None:
        return "working"
    if _panel().result_ready():
        return "result"
    if G._source_mesh(context) is None:
        return "none"
    return "applied" if applied(context) else "setup"


def _token(context, now: str) -> str:
    """What the picked step belongs to: another mesh or another result drops it."""
    if now == "result":
        return now + ":" + str(G.state["auto_base"]["id"])
    obj = G._source_mesh(context)
    return f"{now}:{obj.name if obj is not None else ''}"


def step(context) -> int:
    """The step on screen, 1 to 6, or 0 with no mesh to work on."""
    now = phase(context)
    token, _bar, picked = getattr(context.scene, "curiomesh_flow", "").rpartition("|")
    if picked.isdigit() and int(picked) in CAN_GO[now] and token == _token(context, now):
        return int(picked)
    return STARTS_AT[now]


def go(context, to: int) -> None:
    context.scene.curiomesh_flow = f"{_token(context, phase(context))}|{to}"
    overlay.tag_redraw()


def _why_not(now: str, to: int) -> str:
    if now == "none":
        return "Click a mesh in the 3D view first"
    if now == "working":
        return "Wait for the search to finish, or press Stop"
    return "Make a result first, in step 4"


# --------------------------------------------------------------------------- operators


class CURIOMESH_OT_flow_go(bpy.types.Operator):
    bl_idname = "curiomesh.flow_go"
    bl_label = "Go to Step"
    bl_description = "Shows this step. Nothing on your mesh changes"
    bl_options = {"INTERNAL", "UNDO"}

    to: bpy.props.IntProperty(name="Step", description="The step to show, 1 to 6", default=1, min=1, max=6, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        now = phase(context)
        if properties.to not in CAN_GO[now]:
            return tip(_why_not(now, properties.to))
        return tip(f"{NAMES[properties.to]}: {DONE_HINT if now == 'applied' and properties.to == FINISH else HINTS[properties.to]}")

    @classmethod
    def poll(cls, context):
        return overlay.need(cls, (not tidylive.busy(), "Finish or cancel the open tool."))

    def execute(self, context):
        now = phase(context)
        if self.to not in CAN_GO[now]:
            self.report({"INFO"}, tr(_why_not(now, self.to)))
            return {"CANCELLED"}
        go(context, self.to)
        return {"FINISHED"}


class CURIOMESH_OT_flow_method(bpy.types.Operator):
    bl_idname = "curiomesh.flow_method"
    bl_label = "Use This Method"
    bl_description = "Lay out the new faces this way"
    bl_options = {"INTERNAL", "UNDO"}

    key: bpy.props.StringProperty(name="Method", description="Which method to use", default="", options={"SKIP_SAVE"})

    @classmethod
    def description(cls, context, properties):
        method = METHODS.get(properties.key)
        return tip(method.why if method is not None else cls.bl_description)

    def execute(self, context):
        method = METHODS.get(self.key)
        if method is None:
            return {"CANCELLED"}
        method.use(context.scene.curiomesh_guided)
        overlay.tag_redraw()
        return {"FINISHED"}


_tree = {"key": None, "tree": None}  # the last mesh's merge tree: More Parts and Fewer Parts only cut it again


class CURIOMESH_OT_flow_find_parts(sliced.SlicedOp, bpy.types.Operator):
    bl_idname = "curiomesh.flow_find_parts"
    bl_label = "Find Parts"
    bl_description = "Splits your model into parts and shows them in colours. Your mesh keeps its shape. Ctrl+Z takes it back"
    bl_options = {"INTERNAL", "UNDO"}
    job_name = "Finding the parts"

    more: bpy.props.FloatProperty(name="More", description="How far to move Part Detail first: above 0 for more parts, below 0 for fewer", default=0.0, options={"SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return overlay.need(cls, (G._source_mesh(context) is not None, "Click a mesh in the 3D view first"), (G.progress_info() is None, "Wait for the work running now, or press Stop"))

    def steps(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        obj = G._source_mesh(context)
        st = obj.curiomesh_seg
        if self.more:
            st.detail = min(1.0, max(0.0, st.detail + self.more))
        src = G._source_data(obj)
        if not len(src["faces"]):
            self.report({"WARNING"}, tr("Every face of this mesh is flat to nothing, so there are no parts to find"))
            return {"CANCELLED"}
        yield
        bvh = G._bvh(src)
        yield
        want, paint = seglive.snapshot(obj), seglive.paint_for(obj, src)
        co, faces, halt = src["co"], src["faces"], [False]

        def work():
            stopped = lambda: halt[0]  # noqa: E731
            tree = _tree["tree"] if _tree["key"] == src["sig"] else None
            if tree is None:
                tree = S.build(co, faces, segment_goals._thickness(bvh, float(np.ptp(co, axis=0).max()) or 1.0), cancelled=stopped, creases=want["creases"])
            elif abs(tree.creases - want["creases"]) > 1e-9:
                tree = S.remerge(tree, want["creases"], stopped)
            scale = S.patch_scale(tree, paint) if paint is not None else None
            return tree, S.find(tree, faces, want["detail"], stopped, scale, want["largest"], want["smallest"], want["smooth"])

        try:
            made = yield from tasks.run(work, "CurioMeshParts", stopped=sliced.stopped)
        except Exception as exc:
            self.report({"ERROR"}, tr(f"The parts could not be found ({exc}). Your mesh is as it was. You can skip this step"))
            return {"CANCELLED"}
        finally:
            halt[0] = True
        if made is None:
            self.report({"INFO"}, tr("Stopped. Your mesh is as it was"))
            return {"CANCELLED"}
        _tree.update(key=src["sig"], tree=made[0])
        count = int(made[1].max()) + 1
        names = [f"Part {i + 1}" for i in range(count)]
        if not segment_goals.write_saved(obj, src, made[1], {"names": names, FOUND: time.time_ns()}):
            self.report({"ERROR"}, tr("The parts could not be kept on this mesh: another tool already uses their name on it"))
            return {"CANCELLED"}
        self.report({"INFO"}, tr(f"{count:,} parts found" if count != 1 else "1 part found: try More Parts"))
        return {"FINISHED"}


class CURIOMESH_OT_flow_forget_parts(bpy.types.Operator):
    bl_idname = "curiomesh.flow_forget_parts"
    bl_label = "Forget These Parts"
    bl_description = "Takes the parts off this mesh. CurioMesh finds them again by itself after Start. Ctrl+Z brings them back"
    bl_options = {"INTERNAL", "UNDO"}

    @classmethod
    def poll(cls, context):
        return overlay.need(cls, (parts_of(G._source_mesh(context)) > 0, "This mesh has no parts yet. Press Find Parts"))

    def execute(self, context):
        obj = G._source_mesh(context)
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        attribute = obj.data.attributes.get(segment_goals.ATTRIBUTE)
        if attribute is not None:
            obj.data.attributes.remove(attribute)
        if segment_goals.SAVED in obj:
            del obj[segment_goals.SAVED]
        overlay.tag_redraw()
        return {"FINISHED"}


def _saved(obj) -> dict:
    if obj is None or obj.type != "MESH" or obj.data.attributes.get(segment_goals.ATTRIBUTE) is None:
        return {}
    try:
        return json.loads(obj.get(segment_goals.SAVED) or "{}")
    except ValueError:
        return {}


def parts_of(obj) -> int:
    """How many parts are kept on this mesh (0 = none)."""
    return len(_saved(obj).get("names", ()))


# --------------------------------------------------------------------------- the parts in colour, before there is a result

_batch: dict = {"key": None, "batch": None}


def _draw_parts() -> None:
    context = bpy.context
    try:
        if getattr(context.scene, "curiomesh_guided", None) is None or phase(context) not in {"setup", "applied"} or step(context) != PARTS:
            return
        obj = G._source_mesh(context)
        if obj is None or obj.mode != "OBJECT" or not obj.visible_get() or not parts_of(obj):
            return
        import gpu
        from gpu_extras.batch import batch_for_shader

        shader = gpu.shader.from_builtin("FLAT_COLOR")
        key = (obj.name, obj[segment_goals.SAVED], len(obj.data.polygons), tuple(round(x, 5) for row in obj.matrix_world for x in row))
        if _batch["key"] != key:
            _batch.update(key=key, batch=None)
            mesh = obj.data
            mesh.calc_loop_triangles()
            count = len(mesh.loop_triangles)
            corners, owner = np.empty(count * 3, dtype=np.int32), np.empty(count, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", corners)
            mesh.loop_triangles.foreach_get("polygon_index", owner)
            co, labels = np.empty(len(mesh.vertices) * 3, dtype=np.float32), np.empty(len(mesh.polygons), dtype=np.int32)
            mesh.vertices.foreach_get("co", co)
            mesh.attributes[segment_goals.ATTRIBUTE].data.foreach_get("value", labels)
            colours = segments.part_colours(None, int(labels.max()) + 1, True)
            world = G._world(obj.matrix_world, co.reshape(-1, 3)[corners]).astype(np.float32)
            _batch["batch"] = batch_for_shader(shader, "TRIS", {"pos": world, "color": np.repeat(colours[labels[owner]], 3, axis=0)})
        gpu.state.blend_set("ALPHA")
        gpu.state.depth_mask_set(False)
        gpu.state.depth_test_set("LESS_EQUAL")
        shader.bind()
        _batch["batch"].draw(shader)
        gpu.state.depth_mask_set(True)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
    except Exception as exc:  # a draw handler must never raise at the user
        overlay.LAST_DRAW_ERROR = repr(exc)


# --------------------------------------------------------------------------- drawing


def _compact() -> bool:
    return bool(getattr(overlay.get_prefs(), "compact_mode", False))


def _grey(layout, text: str, limit: int = 5) -> None:
    col = layout.column(align=True)
    col.active = False
    overlay.wrap_label(col, text, width=WIDTH, limit=limit)


def _next(layout, to: int, text: str, scale: float = 1.8, icon: str = "FORWARD") -> None:
    row = layout.row()
    row.scale_y = scale
    row.operator("curiomesh.flow_go", text=tr(text), icon=icon).to = to


def draw_strip(layout, context) -> None:
    """The six steps as numbers (the picked one pressed in, passed ones ticked), then this step's name and what it does."""
    now, at = phase(context), step(context)
    row = layout.row(align=True)
    found = parts_of(G._source_mesh(context)) > 0
    for i in NAMES:
        cell = row.row(align=True)
        cell.enabled = i in CAN_GO[now]
        passed = i < at and (i != PARTS or found or now in {"result", "applied"})  # a skipped step is not ticked
        cell.operator("curiomesh.flow_go", text=str(i), icon="CHECKMARK" if passed or (now == "applied" and i == FINISH) else "NONE", depress=i == at).to = i
    if not at:
        return
    layout.label(text=tr(f"Step {at} of 6: {NAMES[at]}"))
    if not _compact() and now != "working":
        _grey(layout, DONE_HINT if now == "applied" and at == FINISH else HINTS[at])


def _nav(layout, back: int | None, skip: int | None = None, text: str = "Skip") -> None:
    if back is None and skip is None:
        return
    row = layout.row(align=True)
    if back is not None:
        row.operator("curiomesh.flow_go", text=tr("Back"), icon="BACK").to = back
    if skip is not None:
        row.operator("curiomesh.flow_go", text=tr(text), icon="FORWARD").to = skip


def _start_now(layout, gs, again: bool) -> None:
    """Steps 1 to 3: straight to the result with what is picked now."""
    row = layout.row()
    row.enabled = G.progress_info() is None
    row.operator("curiomesh.guided_auto_all" if gs.use_auto else "curiomesh.guided_auto_start", text=tr("Start again now" if again else "Start now"), **icons.kw("step_start", "PLAY"))


def draw_sliced(layout) -> bool:
    """Find Parts or an Apply working in slices: its bar, and Esc (the sidebar takes no clicks meanwhile)."""
    job = sliced.JOB
    if job is None:
        return False
    box = layout.box()
    G.draw_progress(box, job.fraction, job.stage)
    box.label(text=tr("Stopping..." if job.stopped else "Press Esc to stop"), icon="CANCEL")
    return True


def draw_sections(layout, context, at: int) -> bool:
    """What other modules show in this step. One that breaks says so and leaves the rest of the panel working."""
    drew = False
    for draw_it in SECTIONS.get(at, ()):
        try:
            drew = bool(draw_it(layout.column(), context)) or drew
        except Exception as exc:
            overlay.wrap_label(layout, f"This section could not be shown: {exc!r}", icon="ERROR", width=32, limit=6)
    return drew


def _parts_step(layout, context, gs, obj, now: str) -> None:
    if draw_sliced(layout):
        return
    if now == "result":  # the parts of the result, live
        segments.ensure()
        if segments.ready():
            seglive.draw(layout, G.state_source() or obj)
        else:
            overlay.wrap_label(layout.column(align=True), "Parts appear when the search is done", icon="INFO", width=32, limit=3)
        _next(layout, METHODS_STEP, "Next: Choose Methods")
        return
    count = parts_of(obj)
    if not count:
        row = layout.row()
        row.scale_y = 1.8
        row.operator("curiomesh.flow_find_parts", **icons.kw("view_parts", "MOD_EXPLODE"))
        return
    row = layout.row(align=True)
    row.label(text=tr(f"{count:,} parts" if count != 1 else "1 part"), icon="CHECKMARK")
    row.operator("curiomesh.flow_forget_parts", text="", icon="X")
    row = layout.row(align=True)
    row.operator("curiomesh.flow_find_parts", text=tr("Fewer Parts"), icon="REMOVE").more = -0.1
    row.operator("curiomesh.flow_find_parts", text=tr("More Parts"), icon="ADD").more = 0.1
    row = layout.row(align=True)
    row.prop(obj.curiomesh_seg, "detail", slider=True)
    row.operator("curiomesh.flow_find_parts", text=tr("Again"), icon="FILE_REFRESH")
    if obj.curiomesh_seg.least:
        overlay.wrap_label(layout.column(align=True), "In the result, parts with too few faces join the part next to them", icon="INFO", width=32, limit=3)
    _next(layout, METHODS_STEP, "Next: Choose Methods")


def _methods_step(layout, context, gs, obj) -> None:
    if draw_sections(layout, context, METHODS_STEP):
        layout.label(text="Whole model")
    shown = [(key, m) for key, m in METHODS.items() if m.fits(gs)]
    if shown:
        col = layout.column(align=True)
        why = ""
        for key, method in shown:
            on = bool(method.picked(gs))
            why = method.why if on else why
            col.operator("curiomesh.flow_method", text=tr(method.label), icon=method.icon, depress=on).key = key
        if why and not _compact():
            _grey(layout, why, 3)
    else:
        _grey(layout, "This kind makes simple solids, so there is no layout to pick.", 3)
    panel = _panel()
    panel.draw_detail(layout, gs, len(obj.data.polygons))
    row = layout.row(align=True)
    row.popover(panel="CURIOMESH_PT_pop_flow", text="Draw rows...", **icons.kw("tool_pen", "GREASEPENCIL"))
    row.popover(panel="CURIOMESH_PT_pop_options", text="Options...", icon="PREFERENCES")
    _next(layout, MAKE, "Next: Make It")


def _make_step(layout, gs, obj, again: bool) -> None:
    panel = _panel()
    method = next((m.label for m in METHODS.values() if m.fits(gs) and m.picked(gs)), "")
    _grey(layout, tr(panel.setup_words(gs)) + (f", {tr(method)}" if method else ""), 3)
    panel.draw_start(layout, gs, len(obj.data.polygons), again)
    if again and not _compact():
        _grey(layout, "Replaces the result on screen. The old one stays in the History list.", 3)
    layout.popover(panel="CURIOMESH_PT_pop_lod", text="Make 3 sizes for a game...", **icons.kw("lod", "MOD_DECIM"))


def draw_check_next(layout, bad: int, stale: bool) -> None:
    """Under the verdict, always one row at the same place: Apply when the result is clean, else on to step 6."""
    row = layout.row()
    row.scale_y = 1.5
    if bad or stale:
        row.operator("curiomesh.flow_go", text=tr("Go on to Finish"), icon="FORWARD").to = FINISH
    else:
        row.operator("curiomesh.guided_apply", text="Apply", **icons.kw("step_finish", "CHECKMARK"))


def _finish_step(layout, context, now: str) -> None:
    if draw_sliced(layout):
        return
    if now == "applied":
        draw_applied(layout)
        row = layout.row()
        row.scale_y = 1.8
        row.operator("curiomesh.export_game", text="Export for game...", **icons.kw("export", "EXPORT"))
        row = layout.row()
        row.operator("curiomesh.flow_go", text=tr("Run again on this mesh"), icon="FILE_REFRESH").to = ASSET
    else:
        row = layout.row()
        row.scale_y = 1.8
        row.operator("curiomesh.guided_apply", text="Apply", **icons.kw("step_finish", "CHECKMARK"))


def draw_applied(layout) -> None:
    """What Apply wrote, in full. A bake that failed or a stopped UV step is shown as a problem, with what to do."""
    words = G.state["applied"]
    problem = G._is_problem(words)
    box = layout.box()
    box.alert = problem
    for i, chunk in enumerate(words.split(" | ")):
        overlay.wrap_label(box, chunk, icon=("ERROR" if problem else "CHECKMARK") if i == 0 else "BLANK1", width=30, limit=12)
    if problem:
        overlay.wrap_label(box, "The mesh itself is written. To try again: Ctrl+Z, change the option, Apply.", icon="INFO", width=30, limit=4)


def draw(layout, context, obj) -> None:
    """The body of the step on screen (the strip is drawn above it)."""
    gs, now, at = context.scene.curiomesh_guided, phase(context), step(context)
    again = now == "result"
    if at != METHODS_STEP:
        draw_sections(layout, context, at)
    if at == ASSET:
        panel = _panel()
        getattr(panel, "draw_asset_tiles", panel.draw_use_tiles)(layout, gs)
        _next(layout, PARTS, "Next: Find Parts")
        _start_now(layout, gs, again)
    elif at == PARTS:
        _parts_step(layout, context, gs, obj, now)
        _nav(layout, ASSET, METHODS_STEP if now != "result" and not parts_of(obj) else None)
        _start_now(layout, gs, again)
    elif at == METHODS_STEP:
        _methods_step(layout, context, gs, obj)
        _nav(layout, PARTS)
        _start_now(layout, gs, again)
    elif at == MAKE:
        _make_step(layout, gs, obj, again)
        _nav(layout, METHODS_STEP, CHECK if again else None, "Keep this result")
    elif at == FINISH:
        _finish_step(layout, context, now)
        _nav(layout, CHECK if again else None)


CLASSES = (CURIOMESH_OT_flow_go, CURIOMESH_OT_flow_method, CURIOMESH_OT_flow_find_parts, CURIOMESH_OT_flow_forget_parts)
_handle = None


def register() -> None:
    global _handle
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.curiomesh_flow = bpy.props.StringProperty(name="Step", description="The guided step you picked, and what it was picked for", default="", options={"HIDDEN"})
    if _handle is None and not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_parts, (), "WINDOW", "POST_VIEW")


def unregister() -> None:
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _batch.update(key=None, batch=None)
    _tree.update(key=None, tree=None)
    del bpy.types.Scene.curiomesh_flow
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
