# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Batch a Folder, the parts that need no Blender: the file list, resume, the loop that goes on after a failure, the
memory wait, the time estimate and the picture report. `scripts/batch_folder.py` (inside a background Blender) and
`folder_batch.py` (the add-on side) call these. No bpy: unit tested."""

from __future__ import annotations

import html
import json
import os
import struct
import time
from pathlib import Path

MESH_EXT = (".glb", ".gltf", ".obj", ".fbx", ".ply", ".stl")
MEMORY_FLOOR_GB = 3.0  # a safety limit (crash and freeze guard), kept; the status line says "Waiting for free memory"
MEMORY_PER_FILE_GB = 8.0  # more free memory is wanted per GB of file


def list_models(folder) -> list[str]:
    """Mesh files under `folder` (sub-folders too, a model often sits with its textures), as sorted relative paths."""
    root = Path(folder)
    found = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.suffix.lower() in MESH_EXT]
    return sorted(found, key=str.lower)


def stem_of(rel: str) -> str:
    """A unique, folder-safe name for a file: 'chest/chest_1k.gltf' -> 'chest__chest_1k'."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in Path(rel).with_suffix("").as_posix().replace("/", "__"))


def row_path(out, rel: str) -> Path:
    return Path(out) / "rows" / (stem_of(rel) + ".json")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)  # a reader never sees half a file


def read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load_rows(out) -> dict[str, dict]:
    """{file: row} for every row written so far."""
    rows = {}
    for p in sorted((Path(out) / "rows").glob("*.json")):
        row = read_json(p)
        if row and "file" in row:
            rows[row["file"]] = row
    return rows


def is_done(out, rel: str) -> bool:
    """A finished file has a 'ready' row in the output folder and is skipped on the next Start. A failed one is tried again."""
    row = read_json(row_path(out, rel))
    return bool(row) and row.get("status") == "ready"


def failed_row(rel: str, reason: str, seconds: float = 0.0, asset: str = "") -> dict:
    return {"file": rel, "stem": stem_of(rel), "status": "failed", "reason": reason, "asset": asset, "seconds": round(seconds, 1), "pictures": []}


def run_all(files, out, run_one, status=lambda **kw: None, stopped=lambda: False, wait=lambda rel: None) -> list[dict]:
    """Go through `files` one at a time. `run_one(rel)` returns a row dict or raises; a raise is a failed row and the loop goes on.
    A file whose row is already done is skipped. `status(**fields)` is told where it is; `stopped()` ends the loop between files."""
    total, ready, failed = len(files), 0, 0
    rows = []
    for i, rel in enumerate(files):
        if stopped():
            status(state="stopped", index=i, total=total, ready=ready, failed=failed, current="")
            return rows
        old = read_json(row_path(out, rel))
        if old and old.get("status") == "ready":
            ready += 1
            rows.append(old)
            continue
        wait(rel)
        status(state="running", index=i + 1, total=total, ready=ready, failed=failed, current=rel)
        t0 = time.time()
        try:
            row = run_one(rel)
        except Exception as exc:  # one bad file never stops the batch
            row = failed_row(rel, f"{type(exc).__name__}: {exc}", time.time() - t0)
        row.setdefault("file", rel)
        row.setdefault("stem", stem_of(rel))
        write_json(row_path(out, rel), row)
        rows.append(row)
        if row["status"] == "ready":
            ready += 1
        else:
            failed += 1
    status(state="done", index=total, total=total, ready=ready, failed=failed, current="")
    return rows


def floor_gb(size_bytes: int) -> float:
    return MEMORY_FLOOR_GB + MEMORY_PER_FILE_GB * size_bytes / 2**30


def wait_for_memory(free_gb, floor: float, status, stopped=lambda: False, sleep=time.sleep, every: float = 5.0) -> bool:
    """Block until `free_gb()` is at least `floor`. Says 'Waiting for free memory' while it waits. False when stopped."""
    shown = False
    while free_gb() < floor:
        if stopped():
            return False
        if not shown:
            status(state="waiting", message="Waiting for free memory")
            shown = True
        sleep(every)
    return True


# --------------------------------------------------------------------------- time estimate


def quick_faces(path) -> int:
    """About how many faces a file holds, read from its header without loading it (glTF accessors, OBJ 'f' lines), else from its size."""
    p = Path(path)
    try:
        ext = p.suffix.lower()
        if ext in (".glb", ".gltf"):
            if ext == ".glb":
                with open(p, "rb") as f:
                    head = f.read(20)
                    length = struct.unpack("<I", head[12:16])[0]
                    doc = json.loads(f.read(length))
            else:
                doc = json.loads(p.read_text(encoding="utf-8"))
            acc, total = doc.get("accessors", []), 0
            for mesh in doc.get("meshes", []):
                for prim in mesh.get("primitives", []):
                    idx = prim.get("indices")
                    count = acc[idx]["count"] if idx is not None else acc[prim["attributes"]["POSITION"]]["count"]
                    total += count // 3
            if total:
                return total
        elif ext == ".obj":
            with open(p, "rb") as f:
                return max(sum(1 for line in f if line.startswith(b"f ")), 1)
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        pass
    try:
        return max(p.stat().st_size // 60, 1)  # a guess: about 60 bytes a face in the mesh formats
    except OSError:
        return 1


def estimate(folder, files, seconds_for) -> tuple[float, float]:
    """(least, most) seconds for the files not done yet: `seconds_for(faces) -> (low, high)` is the Game-Ready estimate of one file."""
    low = high = 0.0
    for rel in files:
        a, b = seconds_for(quick_faces(Path(folder) / rel))
        low, high = low + a, high + b
    return low, high


# --------------------------------------------------------------------------- the picture report


def _card(row: dict) -> str:
    e = html.escape
    if row.get("status") != "ready":
        return f'<div class="card bad"><h3>{e(row["file"])}</h3><p class="why">Failed: {e(str(row.get("reason", "")))}</p></div>'
    ready = row.get("ready") or {}
    pics = "".join(f'<img src="{e(p)}" alt="">' for p in row.get("pictures", []))
    faces = f'{row.get("faces_before", 0):,} faces before, {row.get("faces_after", 0):,} after'
    view = f'view changed {row["view_change"]:.1f}%' if row.get("view_change") is not None else ""
    bits = [faces, view, f'texture {row.get("texture", "")}', f'{row.get("seconds", 0):.0f} seconds']
    level = ready.get("level", "")
    why = "".join(f"<li>{e(r)}</li>" for r in ready.get("reasons", []))
    return (f'<div class="card {level.lower()}"><h3>{e(row["file"])}</h3><p class="verdict">{e(ready.get("title", "No verdict"))}</p>'
            f"<ul>{why}</ul><p class=\"nums\">{e(ready.get('line', ''))}</p><p class=\"nums\">{e(' · '.join(b for b in bits if b))}</p>"
            f'<div class="pics">{pics}</div></div>')


def write_report(out, rows: list[dict], preset: str = "") -> Path:
    """report.json (the rows) and report.html (failed files first, then one card per file with its two check pictures)."""
    out = Path(out)
    rows = sorted(rows, key=lambda r: (r.get("status") == "ready", r["file"].lower()))
    write_json(out / "report.json", rows)
    n_ready = sum(r.get("status") == "ready" for r in rows)
    head = f"Batch done: {n_ready} ready, {len(rows) - n_ready} failed"
    css = ("body{font:15px sans-serif;background:#eef4fb;color:#123;margin:24px}.card{background:#fff;border-radius:10px;padding:12px 16px;margin:14px 0;"
           "border-left:8px solid #8a9}.card.yes{border-color:#2a8}.card.check{border-color:#e90}.card.not_yet,.card.bad{border-color:#c33}.pics img{width:48%;margin:1%}"
           ".nums{color:#567;margin:2px 0}.verdict{font-weight:bold;font-size:17px;margin:4px 0}")
    page = (f'<!doctype html><meta charset="utf-8"><title>CurioMesh batch report</title><style>{css}</style><h1>{html.escape(head)}</h1>'
            f'<p>{html.escape(preset)}</p>' + "".join(_card(r) for r in rows))
    path = out / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


def done_words(rows: list[dict]) -> str:
    ready = sum(r.get("status") == "ready" for r in rows)
    return f"Batch done: {ready} ready, {len(rows) - ready} failed. Open the report."


def progress_words(st: dict) -> str:
    """The status line for a status.json."""
    state = st.get("state")
    if state == "waiting":
        return "Waiting for free memory"
    if state == "stopped":
        return f"Stopped after {st.get('index', 0)} of {st.get('total', 0)}. Start again to continue"
    if state == "done":
        return f"Batch done: {st.get('ready', 0)} ready, {st.get('failed', 0)} failed. Open the report."
    tail = f" · {st['failed']} failed" if st.get("failed") else ""
    return f"{st.get('index', 0)} of {st.get('total', 0)}: {Path(st.get('current', '')).name}{tail}"


def stopped_status(st: dict) -> dict:
    """The status after Stop ended the child: the file it was on is not counted as done."""
    index = st.get("index", 0)
    if st.get("state") in ("running", "waiting"):
        index = max(index - 1, 0)
    return dict(st, state="stopped", index=index, current="")


def child_command(binary: str, script, models: str, out: str, asset: str, engine: str, size: str) -> list[str]:
    """The background Blender that runs `scripts/batch_folder.py` over the folder."""
    return [binary, "--background", "--factory-startup", "--python", str(script), "--", models, out, asset, engine, size]


def child_env(environ) -> dict:
    """Its environment: two helper processes, as the bench runs them, and none of the user's own Python packages."""
    env = {k: v for k, v in environ.items() if k != "PYTHONHOME"}
    env.update(PYTHONNOUSERSITE="1", CURIOMESH_HELPERS="2")
    return env
