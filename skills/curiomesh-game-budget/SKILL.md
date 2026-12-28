---
name: curiomesh-game-budget
description: Use for game-ready targets - a face budget, LODs, keeping the silhouette.
---

# Game budget

Example ask: "game-ready, under 5000 faces, keep the silhouette".

## Steps

1. **Set the Use.** `use.pick {use: "GAME"}`. Read the Most Detail Loss cap with `settings.get` and say its value; it is the person's guard.
2. **Start.** `auto.start`, then `job.wait`. Read `result.numbers`: `faces`, `view_change_pct`.
3. **Fit the budget.** While `faces` is over the budget, give Auto more room to change the look: `size.set {detail: <higher percent>, restart: true}` in small steps (for example up by 1 each time), reading `faces` after each. If `faces` is far under the budget and `view_change_pct` is high, step detail the other way. Stop when `faces` is at or under the budget.
4. **Silhouette.** `view_change_pct` must stay within the cap. Check with `view.pictures {of: "both", toward: "front"}` and the two sides: the outlines must agree. If the budget can only be met by going over the cap, stop and tell the person the numbers; they decide. Do not raise the cap yourself.
5. **Clean up.** `autofix.run`, then `autofix.findings`. Check with `curiomesh-check-result` (G rules).
6. **LODs.** `lod.make {lod0, lod1, lod2}` as percents of the mesh (for example 100, 50, 25). It answers at once; `job.wait` finishes it.
7. **Export.** `export.game {engine, folder}` (Unreal, Unity, Godot, Roblox, glTF, DirectX or Custom; then `form`, `normals`, `tris`, `texture` as the engine needs). Say the folder.

## Report

Faces against the budget, `view_change_pct` against the cap, bad faces, the LOD face counts, the export folder. Every step is a History step: `history.jump` back if a try was worse.

## Only lighter, not remeshed (1.1)

If the mesh already looks right and the person only wants fewer triangles with the same textures, tell them about **Reduce for Games** in the sidebar (Preview, drag, Apply) or use `gamelod.make_lods` (see `curiomesh-batch-and-lods`). It makes triangles, not quads.

## Do not

- Do not cut faces by hand to hit a number if the look changes past the cap.
- Do not raise Most Detail Loss without asking.
