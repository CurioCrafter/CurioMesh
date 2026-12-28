# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Batch a Folder (add-on side, main-only: batch -- helper Blenders are not allowed on the Blender-site build).

Starts ONE background Blender at low priority that runs `scripts/batch_folder.py` over a folder of models, one at a time.
A timer reads its status.json for the panel. Your open scene is never touched, nothing is written outside the output
folder, and there is nothing to undo. If that Blender dies (out of memory, a crash in the search), the file it was on is
listed as failed and a new one carries on with the rest. Stop ends it at once; finished files stay and Start again continues.
The logic that needs no Blender lives in `batch_report.py`."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import bpy

from . import batch_report as B
from . import game_export, hardware, parallel, profiles
from .translations import tr

HERE = Path(__file__).resolve().parent
state = {"proc": None, "out": None, "models": None, "args": None, "message": "", "restarts": 0}
_estimate = {"key": None, "text": ""}


def running() -> bool:
    return state["proc"] is not None


def _start(models: str, out: str, asset: str, engine: str, size: str) -> None:
    command = B.child_command(bpy.app.binary_path, HERE / "scripts" / "batch_folder.py", models, out, asset, engine, size)
    env = B.child_env(os.environ)
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.IDLE_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW  # low priority: the PC stays usable
    else:
        kwargs["preexec_fn"] = lambda: os.nice(19)
    log = open(Path(out) / "batch_log.txt", "ab")
    state["proc"] = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs)
    state.update(out=out, models=models, args=(models, out, asset, engine, size))


def status() -> dict:
    return (B.read_json(Path(state["out"]) / "status.json") if state["out"] else None) or {}


def _tick():
    """Timer: show the child's progress, finish when it ends, replace it when it died on one file."""
    proc = state["proc"]
    if proc is None:
        return None
    st = status()
    code = proc.poll()
    if code is not None:
        out = Path(state["out"])
        state["proc"] = None
        if st.get("state") == "done":
            state["message"] = B.progress_words(st)
        elif st.get("state") == "crashed" or not st.get("current"):
            state["message"] = f"The batch stopped: {st.get('message') or 'Blender ended before it began'}. See batch_log.txt in the output folder"
        else:  # Blender itself died on this file (most likely out of memory): list it, then go on with the rest
            rel = st["current"]
            B.write_json(B.row_path(out, rel), B.failed_row(rel, "Blender stopped while working on this file (most likely out of memory)", asset=state["args"][2]))
            state["restarts"] += 1
            _start(*state["args"])
            return 2.0
    else:
        state["message"] = B.progress_words(st)
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()
    return 2.0 if state["proc"] is not None else None


def estimate_words(models: str, out: str, asset: str, size: str, engine_gs) -> str:
    """'About 7 to 31 minutes for 12 files', from the Game-Ready time constants and the faces each file's header says."""
    key = (models, out, asset, size)
    if _estimate["key"] == key:
        return _estimate["text"]
    text = ""
    if models and Path(models).is_dir():
        files = [f for f in B.list_models(models) if not (out and B.is_done(out, f))]
        values = profiles.asset_kind_settings(asset)
        budget = profiles.game_ready_faces(profiles.ASSET_KINDS[asset][2], engine_gs.game_faces)

        def seconds(faces):
            lods = profiles.fit_budget(profiles.lod_targets((engine_gs.lod0_percent, engine_gs.lod1_percent, engine_gs.lod2_percent), faces), budget)
            return hardware.game_ready_seconds(faces, lods, int(size), values["bake"] == "NORMAL_COLOR")

        low, high = B.estimate(models, files, seconds)
        text = f"About {hardware.range_words(low, high)} for {len(files)} file{'s' if len(files) != 1 else ''}" if files else "No models found there"
    _estimate.update(key=key, text=text)
    return text


class CURIOMESH_OT_batch_folder(bpy.types.Operator):
    bl_idname = "curiomesh.batch_folder"
    bl_label = "Batch a Folder"
    bl_description = "Makes a game-ready asset from every model in a folder, one at a time, in the background at low priority. Your open file is not touched. Writes a picture report when it ends"
    bl_options = {"INTERNAL"}

    models_dir: bpy.props.StringProperty(name="Models folder", description="The folder with your models. Sub-folders are included", subtype="DIR_PATH")
    out_dir: bpy.props.StringProperty(name="Output folder", description="Where the game-ready files, the check pictures and the report go. Nothing is written anywhere else, and no model is changed", subtype="DIR_PATH")
    asset_kind: bpy.props.EnumProperty(name="What is it?", description="Sets the Use, the bake and the checks for every model in the folder", items=profiles.ASSET_ITEMS, default="PROP")
    engine: bpy.props.EnumProperty(name="Engine", description="Which game engine the files are for", items=[(k, e.label, e.words) for k, e in game_export.ENGINES.items() if k != "CUSTOM"], default="GODOT")

    @classmethod
    def poll(cls, context):
        if running():
            cls.poll_message_set("A batch is running. Stop it first")
            return False
        return True

    def invoke(self, context, event):
        gs = context.scene.curiomesh_guided
        if gs.asset_kind in profiles.ASSET_KINDS:
            self.asset_kind = gs.asset_kind
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, context):
        layout, gs = self.layout, context.scene.curiomesh_guided
        for name in ("models_dir", "out_dir", "asset_kind", "engine"):
            layout.prop(self, name)
        layout.prop(gs, "bake_size", text="Texture Size")
        col = layout.column(align=True)
        col.scale_y = 0.8
        words = estimate_words(bpy.path.abspath(self.models_dir), bpy.path.abspath(self.out_dir), self.asset_kind, gs.bake_size, gs)
        if words:
            col.label(text=tr(words), icon="TIME")
        col.label(text=tr("Runs one model at a time at low priority. Stop works any time"))

    def execute(self, context):
        models, out = bpy.path.abspath(self.models_dir), bpy.path.abspath(self.out_dir)
        if not models or not Path(models).is_dir():
            self.report({"ERROR"}, tr("Pick the folder with your models"))
            return {"CANCELLED"}
        if not out:
            self.report({"ERROR"}, tr("Pick an output folder"))
            return {"CANCELLED"}
        if Path(out).resolve() == Path(models).resolve() or Path(models).resolve() in Path(out).resolve().parents:
            self.report({"ERROR"}, tr("The output folder must be outside the models folder, so no model can be overwritten"))
            return {"CANCELLED"}
        if not profiles.asset_kind_settings(self.asset_kind)["export"]:
            self.report({"ERROR"}, tr("Sculpt base makes no game files, so a batch has nothing to write. Pick another kind"))
            return {"CANCELLED"}
        Path(out).mkdir(parents=True, exist_ok=True)
        B.write_json(Path(out) / "status.json", {"state": "running", "total": len(B.list_models(models)), "index": 0, "ready": 0, "failed": 0, "current": ""})
        state.update(restarts=0, message=tr("Starting"))
        _start(models, out, self.asset_kind, self.engine, context.scene.curiomesh_guided.bake_size)
        bpy.app.timers.register(_tick, first_interval=2.0)
        self.report({"INFO"}, tr("Batch started in the background at low priority"))
        return {"FINISHED"}


class CURIOMESH_OT_batch_folder_stop(bpy.types.Operator):
    bl_idname = "curiomesh.batch_folder_stop"
    bl_label = "Stop Batch"
    bl_description = "Ends the batch at once. Finished files stay; press Batch a Folder again to continue"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return running()

    def execute(self, context):
        proc = state["proc"]
        state["proc"] = None  # the timer then ends on its own
        parallel._kill(proc)
        out = Path(state["out"])
        st = B.stopped_status(status())
        B.write_json(out / "status.json", st)
        state["message"] = B.progress_words(st)
        return {"FINISHED"}


class CURIOMESH_OT_batch_folder_open(bpy.types.Operator):
    bl_idname = "curiomesh.batch_folder_open"
    bl_label = "Open Report"
    bl_description = "Open the picture report of the last batch in your browser"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return bool(state["out"]) and (Path(state["out"]) / "report.html").exists()

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=str(Path(state["out"]) / "report.html"))
        return {"FINISHED"}


def draw(layout, width: int = 36) -> None:
    """The panel block: the button, or the status line with Stop, and Open Report when there is one."""
    from . import overlay

    col = layout.column(align=True)
    if running():
        box = col.box()
        box.label(text=tr(state["message"] or "Batch running"), icon="TIME")
        box.operator("curiomesh.batch_folder_stop", icon="CANCEL")
        return
    col.operator("curiomesh.batch_folder", icon="FILE_FOLDER")
    if state["message"]:
        overlay.wrap_label(col, state["message"], icon="INFO", width=width, limit=3)
        col.operator("curiomesh.batch_folder_open", icon="URL")


CLASSES = (CURIOMESH_OT_batch_folder, CURIOMESH_OT_batch_folder_stop, CURIOMESH_OT_batch_folder_open)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    proc = state["proc"]
    if proc is not None:
        state["proc"] = None
        parallel._kill(proc)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
