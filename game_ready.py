# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Make Game-Ready Asset: one button from your mesh to files for a game engine.

It is a thin chain over what already works: the search for each LOD (`guided._lod_next`), UVs and the bake
(`guided._lod_write_steps`), the export (`game_export.export_objects`) and a check of the result.
It runs as one sliced modal job (`sliced.SlicedOp`): Blender stays usable, the dashboard shows "N of 5", Stop or Esc ends
it, and one Ctrl+Z takes the new objects away. A bake pass itself is Blender's and cannot be cut short, so Stop acts
between the maps (normal, colour, roughness, metallic). Nothing is written to disk until every size is baked.
"""

from __future__ import annotations

import os

import bpy
import numpy as np
from bpy_extras.io_utils import ExportHelper

from . import game_export, guided, overlay, profiles, sliced
from . import verdict as V
from .translations import tr
from .triadq import uvbake

STAGES = 5
EXPORT_WEIGHT = 0.5  # the file writing and the check, against 1.0 for each LOD
SEARCH_SHARE, UV_SHARE = 0.3, 0.15  # inside one LOD: the search, then the UVs, then the bake takes the rest
_ASKED = {"ui": False}  # the button was pressed (not a script): the file dialog ran, so the job runs in slices


# --------------------------------------------------------------------------- words (pure)


def overall(level: int, inner: float) -> float:
    """Share of the whole job done: `level` sizes finished plus `inner` (0 to 1) of the one running."""
    return min(1.0, (level + min(max(inner, 0.0), 1.0)) / (profiles.LOD_LEVELS + EXPORT_WEIGHT))


def _line(number: int, words: str) -> str:
    return "%d of %d %s" % (number, STAGES, words)


def stage_words(level: int, text: str, fraction: float | None) -> tuple[str, float]:
    """(the line for the dashboard, share of the whole job) for a tick from inside the write of LOD `level`."""
    fraction = 0.0 if fraction is None else fraction
    if text.startswith("Making the bake UVs"):
        number, words, inner = 2, tr("Making UVs"), SEARCH_SHARE + UV_SHARE * fraction
    elif text.startswith("Baking"):
        number, words, inner = 3, "%s (%s)" % (text, tr("Blender waits here")), SEARCH_SHARE + UV_SHARE + (1 - SEARCH_SHARE - UV_SHARE) * fraction
    else:
        number, words, inner = 2, text, SEARCH_SHARE
    if level:
        number, words = 4, "%s, LOD%d: %s" % (tr("Making LODs"), level, words)
    return _line(number, words), overall(level, inner)


def search_words(level: int, stage: str, fraction: float) -> tuple[str, float]:
    words = tr("Reducing") + (", " + stage if stage else "")
    if level:
        return _line(4, "%s, LOD%d: %s" % (tr("Making LODs"), level, words)), overall(level, SEARCH_SHARE * fraction)
    return _line(1, words), overall(level, SEARCH_SHARE * fraction)


def done_words(names, folder: str, written: str) -> str:
    return tr(f"Game-ready: {', '.join(names)} written to {folder} ({written}). Ctrl+Z removes the new objects; the files stay.")


def bake_failure(texts) -> str | None:
    """The reason when any size's bake failed ('Bake failed: why' is what `guided._bake_result_steps` reports), else None."""
    for text in texts:
        parts = text.split("Bake failed", 1)  # what guided._bake_result_steps puts in front of the reason
        if len(parts) == 2:
            return parts[1].lstrip(": ").strip()
    return None


def lod0_faces(gs) -> int:
    return profiles.game_ready_faces(gs.auto_profile, gs.game_faces)


NEW_UVS_FACES = 1_000  # New UVs took 71 s for three LODs here, 5 minutes at 5,000 faces; above this, Smart UV Project unless you ask


def uv_method(gs, source, own_uvs: bool = False) -> str:
    """How this button makes UVs (`textures.ensure_target_uvs_steps`): New UVs (CURIO) or Blender's Smart UV Project (PROJECT)."""
    faces = min(lod0_faces(gs), gs.lod0_percent / 100.0 * len(source.data.polygons))
    return "CURIO" if own_uvs or (faces <= NEW_UVS_FACES and uvbake.MODE == "CURIO") else "PROJECT"


# --------------------------------------------------------------------------- Ready or not


def asset_of(gs) -> str:
    """The "What is it?" tile in use, or the one the Use points to when no tile was picked."""
    return gs.asset_kind if gs.asset_kind in profiles.ASSET_KINDS else profiles.asset_for_use(gs.auto_profile)


def ready_numbers_steps(source, lod0, report: dict | None):
    """Generator: the numbers verdict.ready() reads, for LOD0 of a run: what the search measured (`report`) and what is on the object."""
    mesh = lod0.data
    gs = guided._gs(bpy.context)
    values = profiles.preset(gs.auto_profile)
    detail = values[0] if values is not None else gs.auto_detail
    sizes = np.fromiter((p.loop_total for p in mesh.polygons), dtype=np.int64, count=len(mesh.polygons))
    faces = int(len(sizes))
    nodes = [n for m in mesh.materials if m is not None and m.use_nodes for n in m.node_tree.nodes]
    n = {
        "faces": faces,
        "source_faces": len(source.data.polygons),
        "view_change_pct": lod0.get("curiomesh_view_change"),
        "asked": detail,  # a face count decides the size, so the outline is judged against the Detail this Use stands for
        "has_uvs": bool(mesh.uv_layers),
        "has_normal_map": any(x.type == "NORMAL_MAP" for x in nodes),
        "quad_share": 100.0 * float((sizes == 4).sum()) / max(faces, 1),
    }
    if report and report.get("shading") is not None:
        n["shading_share"] = max(0.0, 100.0 - float(report["shading"]))
    if gs.hs_edges == "MARK":  # hard edges are only marked on a Hard Surface Use
        n["hard_edges_kept"] = any(e.use_edge_sharp for e in mesh.edges)
    from .triadq import issues

    src = guided._source_data(source)
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    corners = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corners)
    starts = np.cumsum(np.concatenate(([0], sizes[:-1])))
    result = [tuple(corners[s : s + k]) for s, k in zip(starts.tolist(), sizes.tolist())]
    spots, record = yield from issues.recount_steps(co.reshape(-1, 3), result, src["co"], src["faces"])
    n["serious_per_1000"] = 1000.0 * V.serious_count(record["totals"]) / max(faces, 1)
    n["spots"] = sum(1 for s in spots if any(k in V.SERIOUS for k in s.get("kinds", {})))
    return n


def numbers_line(n: dict) -> str:
    """'Outline 98% the same - shading 97% the same - 2,140 faces', only the parts that were measured."""
    parts = []
    if n.get("view_change_pct") is not None:
        parts.append(f"Outline {max(0.0, 100.0 - float(n['view_change_pct'])):.0f}% the same")
    if n.get("shading_share") is not None:
        parts.append(f"shading {n['shading_share']:.0f}% the same")
    parts.append(f"{n['faces']:,} faces")
    return " \u00b7 ".join(parts)


def ready_card(asset: str, n: dict) -> dict:
    """What the panel shows: the verdict line, up to two reasons and the small numbers line."""
    level, title, reasons = V.ready(profiles.READY_KEY[asset], n)
    return {"level": level, "title": title, "reasons": reasons, "line": numbers_line(n), "asset": asset, "numbers": n}


# --------------------------------------------------------------------------- the chain


def _discard(source_name: str) -> int:
    """Remove the LOD objects this button made for `source_name` (a Stop or a failure leaves no half set). Returns how many."""
    n = 0
    for level in range(profiles.LOD_LEVELS):
        obj = bpy.data.objects.get(profiles.lod_name(source_name, level))
        if obj is not None and "curiomesh_lod" in obj:
            mesh = obj.data
            bpy.data.objects.remove(obj)
            if mesh is not None and mesh.users == 0:
                bpy.data.meshes.remove(mesh)
            n += 1
    return n


def _wait_found(context, ready, level: int):
    """Yield until the search of LOD `level` hands over its result. True when it did, False when stopped or it failed."""
    state = guided.state
    while ready["found"] is None:
        if sliced.stopped():
            return False
        if state["lod"] is None:  # the search failed: guided cleared the set
            return False
        work = state["work"]
        if work is not None:
            runner = work["runner"]
            if runner.busy:
                runner.step(0.04)  # the search's own timer helps in a window; a script call or a headless run has none, so this must work alone
            guided._collect_work(context)
            guided.segments.ensure()  # the panels would build their parts table while drawing, where Blender forbids it
            sliced.tick(*search_words(level, str(getattr(runner, "stage", "") or ""), float(getattr(runner, "fraction", 0.0) or 0.0)))
        yield
    return True


def chain_steps(context, engine_key: str, filepath: str, bake_color: bool = True, own_uvs: bool = False, result: dict | None = None):
    """The whole chain as sliced steps. Fills `result`: ok, stopped, message, names, files. Returns result."""
    result = {} if result is None else result
    result.update(ok=False, stopped=False, message="", names=[], files="")
    gs = guided._gs(context)
    source = guided._source_mesh(context)
    if source is None:
        result["message"] = "Select the mesh you want to make game-ready"
        return result
    job = sliced.JOB
    if job is not None:
        job.stop_bake = True
    saved = (gs.bake_detail,)
    gs.bake_detail = "NORMAL_COLOR" if bake_color else "NORMAL"
    ready = guided.state["game_ready"] = {"found": None, "budget": lod0_faces(gs), "uv_method": uv_method(gs, source, own_uvs)}
    reports = []  # what each size's search measured, for the Ready card
    asset = asset_of(gs)
    name = source.name
    finished = False
    try:
        if job is not None:
            job.relabel = None
        sliced.tick(*search_words(0, "", 0.0))
        yield
        _source, _replaced = guided._lods_begin(context)
        for level in range(profiles.LOD_LEVELS):
            found = yield from _wait_found(context, ready, level)
            if not found:
                result["stopped"] = sliced.stopped()
                result["message"] = "Stopped. Nothing was written" if result["stopped"] else f"Stopped: {guided.state.get('message') or 'the search found no result'}. Nothing was written"
                return result
            report, ready["found"] = ready["found"], None
            reports.append(report)
            if job is not None:
                job.relabel = lambda text, fraction, level=level: stage_words(level, text, fraction)
            yield from guided._lod_write_steps(context, source, report)
            if job is not None:
                job.relabel = None
            if sliced.stopped():
                result.update(stopped=True, message="Stopped. Nothing was written")
                return result
            if level < profiles.LOD_LEVELS - 1:
                guided._lod_next(context, source)
        written = list(guided.state["lod"]["made"])  # turning the preview off (in _lod_end) clears the set
        guided._lod_end(context, source)
        made = [m[0] for m in written]
        result["names"] = made
        why = bake_failure(m[3] for m in written)
        if why is not None:
            finished = True  # the quads stay
            result["message"] = tr(f"The quads are kept, but the bake failed: {why}. Files were not written.")
            return result
        sliced.tick(_line(5, tr("Writing files")), overall(profiles.LOD_LEVELS, 0.0))
        yield
        objects = [bpy.data.objects[n] for n in made if n in bpy.data.objects]
        folder = os.path.dirname(os.path.abspath(filepath))
        os.makedirs(folder, exist_ok=True)
        engine = game_export.ENGINES[engine_key]
        path, text = game_export.export_objects(context, objects, filepath, engine)
        result["files"] = os.path.basename(path)
        yield
        card = None
        sliced.tick(_line(5, tr("Checking the result")), overall(profiles.LOD_LEVELS, 0.9 * EXPORT_WEIGHT))
        yield
        try:
            card = ready_card(asset, (yield from ready_numbers_steps(source, objects[0], reports[0] if reports else None)))
            unchecked = ""
        except Exception as exc:  # the files are written: a check that fails only leaves the card out
            unchecked = " " + tr(f"The check could not run: {exc}")
        result.update(ok=True, message=done_words(made, folder, result["files"]) + unchecked, ready=card)
        guided.state["game_ready_done"] = {"message": result["message"], "ready": card}
        finished = True
        return result
    finally:
        gs.bake_detail = saved[0]
        guided.state["game_ready"] = None
        if job is not None:
            job.relabel = None
        if not finished:  # stopped, failed or closed: no half set
            guided.stop_work()
            guided.state["lod"] = None
            _discard(name)
            gs.enabled = False


# --------------------------------------------------------------------------- the button


class CURIOMESH_OT_game_ready(sliced.SlicedOp, ExportHelper, bpy.types.Operator):
    bl_idname = "curiomesh.game_ready"
    bl_label = "Make Game-Ready Asset"
    bl_description = "Reduces your mesh, makes UVs, bakes a normal map from your original, makes three LODs and writes the files for your game engine. Nothing is written until you pick a folder"
    bl_options = {"UNDO"}

    filename_ext = ".fbx"  # as in the Export for Game Engine dialog: the engine decides the real type
    filter_glob: bpy.props.StringProperty(default="*.fbx;*.glb;*.obj", options={"HIDDEN"})
    engine: bpy.props.EnumProperty(name="Engine", description="Which game engine the files are for. It sets the file type, normal map kind, scale and size limits", items=[(k, e.label, e.words) for k, e in game_export.ENGINES.items() if k != "CUSTOM"], default="GODOT")
    bake_color: bpy.props.BoolProperty(name="Bake color too", description="Also bakes the base color into one new material with new UVs. Use it for scans and AI models whose UVs are messy", default=True)
    own_uvs: bpy.props.BoolProperty(name="CurioMesh's own UVs (slow)", description="Makes the UVs with CurioMesh's own New UVs at any size. No face lies over another, but it is slow and can leave more seams than Blender's Smart UV Project. For the three LODs together, measured on four processor cores: about 1 minute with LOD0 at 1,000 faces, 5 minutes at 5,000, over 15 minutes at 30,000", default=False)

    job_name = "Making a game-ready asset"

    @classmethod
    def poll(cls, context):
        obj = context.object
        if obj is None or obj.type != "MESH" or overlay.is_preview(obj):
            cls.poll_message_set("Select the mesh you want to make game-ready")
            return False
        if not len(obj.data.polygons):
            cls.poll_message_set("This mesh has no faces")
            return False
        if sliced.JOB is not None:
            cls.poll_message_set("Another job is running. Stop it first")
            return False
        return True

    def invoke(self, context, event):
        if not self.filepath:
            obj = context.object
            self.filepath = bpy.path.clean_name(obj.name if obj is not None else "Game Asset") + self.filename_ext
        _ASKED["ui"] = True
        return ExportHelper.invoke(self, context, event)

    def draw(self, context):
        layout, gs = self.layout, context.scene.curiomesh_guided
        layout.prop(self, "engine")
        col = layout.column(align=True)
        col.scale_y = 0.8
        for line in game_export.ENGINES[self.engine].words.split(". "):
            col.label(text=tr(line.rstrip(".")))
        layout.prop(gs, "bake_size", text="Texture Size")
        layout.prop(self, "bake_color")
        layout.prop(self, "own_uvs")
        quick = context.object is not None and uv_method(gs, context.object, self.own_uvs) == "PROJECT"
        overlay.wrap_label(layout, "New UVs: Blender's Smart UV Project, the quick way" if quick else "New UVs: CurioMesh's own. Slower, nothing overlaps", icon="UV", width=44, limit=2)
        col = layout.column(align=True)
        col.label(text=tr("LOD sizes"))
        for name in ("lod0_percent", "lod1_percent", "lod2_percent"):
            col.prop(gs, name)
        row = layout.row(align=True)
        row.prop(gs, "game_faces")
        layout.label(text=tr(f"LOD0 will have about {lod0_faces(gs):,} faces at most" + (" (picked for this Use)" if gs.game_faces <= 0 else "")))
        overlay.wrap_label(layout, "Blender waits while one map bakes; Stop works between maps", icon="TIME", width=44, limit=2)

    def _in_slices(self, context):
        # Not asked of is_repeat(): Blender calls a second press right after the first a repeat, and the job would then freeze Blender
        return getattr(self, "_invoked", False) and not bpy.app.background and context.window is not None

    def execute(self, context):
        self._invoked = _ASKED.pop("ui", False)
        return sliced.SlicedOp.execute(self, context)

    def steps(self, context):
        result = {}
        yield from chain_steps(context, self.engine, self.filepath, self.bake_color, self.own_uvs, result=result)
        if result["ok"]:
            self.report({"INFO"}, result["message"])
            guided.state["applied"] = result["message"]
            return {"FINISHED"}
        self.report({"WARNING"} if result["stopped"] or result["names"] else {"ERROR"}, tr(result["message"]) if result["message"] else tr("Nothing was made"))
        return {"FINISHED"} if result["names"] or result["stopped"] else {"CANCELLED"}


def draw_working(layout, width: int = 36) -> None:
    """The panel while the chain runs: where it is, a bar, and Stop (the dashboard has the same Stop)."""
    box = layout.box()
    box.label(text=tr("Making a game-ready asset"), icon="TIME")
    info = guided.progress_info()
    if info is not None:
        guided.draw_progress(box, *info)
    overlay.wrap_label(box, "Blender waits while one map bakes; Stop works between maps", icon="INFO", width=width, limit=3)
    box.operator("curiomesh.guided_stop_work", icon="CANCEL")


def draw_button(layout, width: int = 36) -> None:
    """The one-click button with a line under it, then the last run's result, in the main panel."""
    col = layout.column(align=True)
    row = col.row()
    row.scale_y = 1.6
    row.operator("curiomesh.game_ready", icon="EXPORT")
    if guided.state["game_ready_done"] is None:
        overlay.wrap_label(col, "Reduce, UVs, normal map, 3 LODs and engine files in one go", icon="INFO", width=width, limit=2)
    draw_result(layout, width)


READY_ICONS = {"YES": "CHECKMARK", "CHECK": "ERROR", "NOT_YET": "CANCEL"}


def draw_ready_card(layout, card, width: int = 36) -> None:
    """The Ready-or-not card: one plain line for what the asset is for, up to two reasons, the numbers small under it."""
    if card is None:
        return
    box = layout.box()
    head = box.column(align=True)
    head.alert = card["level"] == "NOT_YET"
    overlay.wrap_label(head, card["title"], icon=READY_ICONS[card["level"]], width=width, limit=3)
    col = box.column(align=True)
    col.active = False
    for reason in card["reasons"]:
        overlay.wrap_label(col, reason, icon="BLANK1", width=width, limit=2)
    overlay.wrap_label(col, card["line"], icon="BLANK1", width=width, limit=2)
    if card["level"] == "NOT_YET" and any(r in ("No normal map", "No UVs") for r in card["reasons"]):
        box.operator("curiomesh.game_ready", icon="EXPORT")
    overlay.wrap_label(col, "CurioMesh judges a mesh by what it is for. A rock is judged on its outline and its bake, not on edge flow.", icon="INFO", width=width, limit=4)


def draw_result(layout, width: int = 36) -> None:
    """The last run's Ready card and line, for the panel."""
    done = guided.state["game_ready_done"]
    if done is None:
        return
    draw_ready_card(layout, done.get("ready"), width - 2)
    overlay.wrap_label(layout, done["message"], icon="CHECKMARK", width=width, limit=4)


CLASSES = (CURIOMESH_OT_game_ready,)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
