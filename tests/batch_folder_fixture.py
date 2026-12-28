# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""The Blender run of Batch a Folder, on made-up meshes (plain Python; the Blender part is the script itself).

  python tests/batch_folder_fixture.py make DIR      three files: rock_a.obj, rock_b.obj and an empty broken.obj
  bash bench/rough/lowblender.sh LOG scripts/batch_folder.py -- DIR/models DIR/out AI GODOT 512
  python tests/batch_folder_fixture.py check DIR     two ready rows, one failed row (listed first in the report), pictures exist

On the owner's PC the Blender run goes only through bench/rough/lowblender.sh."""

import json
import math
import random
import sys
from pathlib import Path


def sphere(path: Path, seed: int, rings: int = 24, sectors: int = 48) -> None:
    rnd = random.Random(seed)
    verts = [(0.0, 0.0, 1.0)] + [(math.sin(math.pi * r / rings) * math.cos(2 * math.pi * s / sectors), math.sin(math.pi * r / rings) * math.sin(2 * math.pi * s / sectors), math.cos(math.pi * r / rings)) for r in range(1, rings) for s in range(sectors)] + [(0.0, 0.0, -1.0)]
    verts = [tuple(c * (1 + 0.04 * rnd.gauss(0, 1)) for c in v) for v in verts]
    ring = lambda r, s: 1 + (r - 1) * sectors + s % sectors  # noqa: E731
    faces = [(0, ring(1, s), ring(1, s + 1)) for s in range(sectors)]
    faces += [(ring(r, s), ring(r + 1, s), ring(r + 1, s + 1), ring(r, s + 1)) for r in range(1, rings - 1) for s in range(sectors)]
    last = len(verts) - 1
    faces += [(last, ring(rings - 1, s + 1), ring(rings - 1, s)) for s in range(sectors)]
    path.write_text("".join(f"v {x:.5f} {y:.5f} {z:.5f}\n" for x, y, z in verts) + "".join("f " + " ".join(str(i + 1) for i in f) + "\n" for f in faces))


def make(root: Path) -> None:
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    sphere(models / "rock_a.obj", 1)
    sphere(models / "rock_b.obj", 2)
    (models / "broken.obj").write_bytes(b"")  # an empty file: must come out as a failed row


def check(root: Path) -> None:
    out = root / "out"
    rows = {r["file"]: r for r in json.loads((out / "report.json").read_text())}
    assert rows["broken.obj"]["status"] == "failed", rows["broken.obj"]
    assert rows["rock_a.obj"]["status"] == rows["rock_b.obj"]["status"] == "ready", rows
    for r in (rows["rock_a.obj"], rows["rock_b.obj"]):
        assert len(r["pictures"]) == 2 and all((out / p).exists() for p in r["pictures"]), r
        assert (out / r["glb"]).exists() and r["ready"]["title"].startswith("Fit for"), r
    page = (out / "report.html").read_text(encoding="utf-8")
    assert page.index("broken.obj") < page.index("rock_a.obj"), "failed files come first"
    st = json.loads((out / "status.json").read_text())
    assert (st["state"], st["ready"], st["failed"]) == ("done", 2, 1), st
    print("PASS batch_folder: 2 ready, 1 failed, report and pictures exist", flush=True)


if __name__ == "__main__":
    {"make": make, "check": check}[sys.argv[1]](Path(sys.argv[2]))
