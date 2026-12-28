# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Batch a Folder, the part that runs inside ONE background Blender (main-only: batch).

blender --background --factory-startup --python scripts/batch_folder.py -- MODELS_DIR OUT_DIR ASSET ENGINE SIZE
(started by folder_batch.py at low priority; on the owner's PC by hand only through bench/rough/lowblender.sh)

Goes through the models one at a time: load, Make Game-Ready Asset with the chosen "What is it?" preset, the Ready card,
one row of numbers. Writes OUT_DIR/status.json after every file and OUT_DIR/report.html at the end. A file that fails is a
failed row and the loop goes on; a file whose row is already done is skipped, so a second run continues. Nothing is written
outside OUT_DIR and no source file is touched."""

import importlib
import sys
import time
import traceback
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO.parent))
sys.path.insert(0, str(REPO / "skills" / "curiomesh-retopo" / "scripts"))
import cm_agent as cm  # noqa: E402  (our own loader: one joined mesh from any mesh file)

addon = importlib.import_module(REPO.name)
addon.register()
sub = lambda name: importlib.import_module(f"{REPO.name}.{name}")  # noqa: E731
guided, profiles, game_ready, batch_report = sub("guided"), sub("profiles"), sub("game_ready"), sub("batch_report")
sub("hardware").checkpoint_dir = lambda *a, **k: None  # no checkpoint files outside the output folder

models, out, asset, engine, size = (Path(sys.argv[sys.argv.index("--") + 1 + i]) for i in range(5))
asset, engine, size = str(asset), str(engine), str(size)
state = {"ready": 0, "failed": 0}


def status(**fields):
    path = out / "status.json"
    now = batch_report.read_json(path) or {}
    now.update(fields)
    batch_report.write_json(path, now)


def clear_scene():
    """Back to an empty scene between files, so memory does not pile up."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.textures):
        for block in list(coll):
            coll.remove(block)
    guided.state["game_ready_done"] = guided.state["game_ready_last"] = None


def run_one(rel: str) -> dict:
    stem = batch_report.stem_of(rel)
    t0 = time.time()
    clear_scene()
    src = cm.load_mesh(str(models / rel), stem)
    cm.select_only(src)
    gs = bpy.context.scene.curiomesh_guided
    gs.scope, gs.auto_update, gs.bake_size = "AUTO", False, size
    gs.asset_kind = asset  # the preset: Use and Bake
    values = profiles.asset_kind_settings(asset)
    if not values["export"]:
        raise RuntimeError("Sculpt base makes no game files, so a batch has nothing to write. Pick another kind")
    target = out / "files" / stem / (stem + ".glb")
    target.parent.mkdir(parents=True, exist_ok=True)
    faces_before = len(src.data.polygons)
    res = bpy.ops.curiomesh.game_ready(filepath=str(target), engine=engine, bake_color=values["bake"] == "NORMAL_COLOR")
    last = guided.state.get("game_ready_last") or {}
    done = guided.state.get("game_ready_done")
    if "FINISHED" not in res or not last.get("ok") or done is None:
        raise RuntimeError(last.get("message") or "Nothing was made")
    lod0 = bpy.data.objects[last["names"][0]]
    card = done.get("ready") or {}
    return {
        "file": rel, "stem": stem, "status": "ready", "asset": asset, "seconds": round(time.time() - t0, 1),
        "faces_before": faces_before, "faces_after": len(lod0.data.polygons), "view_change": lod0.get("curiomesh_view_change"),
        "texture": size, "ready": {k: card.get(k) for k in ("level", "title", "reasons", "line")} if card else None,
        "numbers": card.get("numbers"), "glb": target.relative_to(out).as_posix(), "lods": last["names"],
        "pictures": [Path(p).relative_to(out).as_posix() for p in last.get("pictures", [])],
    }


def main():
    out.mkdir(parents=True, exist_ok=True)
    files = batch_report.list_models(models)
    status(state="running", total=len(files), index=0, ready=0, failed=0, current="", pid=__import__("os").getpid())

    def wait(rel):
        floor = batch_report.floor_gb((models / rel).stat().st_size)
        batch_report.wait_for_memory(profiles.free_memory_gb, floor, status)

    rows = batch_report.run_all(files, out, run_one, status, wait=wait)
    report = batch_report.write_report(out, rows, f"{profiles.ASSET_KINDS[asset][0]} preset, {engine.title()}, {size} px textures")
    status(report=report.name)
    print("DONE", len(rows), "files", flush=True)


try:
    main()
except Exception:
    traceback.print_exc()
    status(state="crashed", message=traceback.format_exc().splitlines()[-1])
    sys.exit(1)
