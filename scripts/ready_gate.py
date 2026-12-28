# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Step 4 gate: python scripts/ready_gate.py rows.json. rows = [{"name", "asset", "numbers": {...}, "mark": "Good|Needs work|Bad"}].
Prints the card's line next to each owner mark. Pass: agrees on >= 13 of 16 and never "yes" on a "Bad". Marks come from the
owner's review board; never invent them. No bpy."""
import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("cm_verdict", Path(__file__).resolve().parents[1] / "verdict.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
AGREE = {"Good": "YES", "Needs work": "CHECK", "Bad": "NOT_YET"}

rows = json.load(open(sys.argv[1], encoding="utf-8"))
hit = wrong_yes = 0
for r in rows:
    level, title, why = V.ready(r["asset"], r["numbers"])
    ok = AGREE.get(r.get("mark")) == level
    hit += ok
    wrong_yes += level == "YES" and r.get("mark") == "Bad"
    print(f"{'ok ' if ok else 'DIFF'} {r['name']}: {title} {why} | owner: {r.get('mark')}")
print(f"agree {hit}/{len(rows)}, wrong yes on Bad: {wrong_yes} -> {'PASS' if hit >= 13 and not wrong_yes else 'FAIL'}")
