---
name: curiomesh-batch-and-lods
description: Retopologise many model files in one go, make LOD sets (_LOD0, _LOD1, _LOD2) for a game engine, and bake a normal map with CurioMesh in Blender, headless. Use when the user has a folder of meshes to reduce, wants LODs, or wants detail baked to a normal map.
---

# Batch, LODs and baking (CurioMesh)

Uses `curiomesh_run.py` from the sibling skill `curiomesh-retopo` (its `scripts/` folder). Find Blender and the add-on as that skill says. Run one Blender at a time: the user's PC stays usable that way, and CurioMesh already uses helper processes.

## Many files

`curiomesh_run.py` takes one file per run. Loop in your shell, one after the other, never in parallel:

```
for f in models/*.obj; do
  "$BLENDER" -b --factory-startup --python <retopo skill>/scripts/curiomesh_run.py -- "$f" --use GAME --detail 6 --out "out/$(basename "${f%.*}").glb" --report "out/$(basename "${f%.*}").json"
done
```

PowerShell: `Get-ChildItem models\*.obj | ForEach-Object { & $env:BLENDER -b --factory-startup --python ... }`.

Then read every JSON, and give the user one table: file, source faces, faces, quad %, view changed %, defect totals, `verdict.ok`. Retry only the files whose `verdict.ok` is false, following the retry steps of `curiomesh-retopo`. A file that fails (`ok: false`) does not stop the others.

For many jobs that share one Blender (keeping its state, reading numbers between steps), `curiomesh-agent` can serve commands from one headless Blender instead of starting a new one per file.

CurioMesh's own `Batch Remesh Selected` button belongs to the older whole-mesh remesher, not Auto Segments. Do not use it here.

## LOD sets

```
"$BLENDER" -b --factory-startup --python <retopo skill>/scripts/curiomesh_run.py -- model.obj --use GAME --lods 50,25,12.5 --out out/model.glb --report out/lods.json
```

This writes `out/model_LOD0.glb`, `_LOD1`, `_LOD2` (each a share of the source faces; 50, 25 and 12.5 are the defaults). Only LOD0 runs the full search and is quads; LOD1 and LOD2 are triangles, at two triangles per face of their share. The report lists, per level, `faces`, `quads`, `asked`, `reached`, `error` (`mean`, `worst` 1%, `max`, in scene units) and `seen_from`: the distance in metres beyond which the error is under one headset pixel (shape only, not shading). `view_changed_pct` is there for LOD0 only. If `seen_from` is further than the distance where that level will be shown, raise its percent. `reached: false` means the size could not be made; `lod_text` says why.

## Lighter copies that keep the textures (1.1)

When the mesh already looks right and only has to be lighter, do not remesh it. In Blender that is the **Reduce for Games** section: select the meshes, type the triangles (or how near a player gets), Preview, drag between sizes, Apply. From a file:

```
"$BLENDER" -b --factory-startup --python <retopo skill>/scripts/curiomesh_run.py -- model.glb --lighter 20000,5000 --out out/model.glb --report out/light.json
```

One size writes `--out` itself, several write `_LOD0`, `_LOD1`... `--lighter-from 3` finds the size by distance (metres; the file must be at real size) instead. All meshes in the file become one, and rigs are dropped. From your own script use `gamelod`, all triangles, any number of sizes from one run:

```
# installed from the zip the package is bl_ext.user_default.curiomesh
from bl_ext.user_default.curiomesh import gamelod
from bl_ext.user_default.curiomesh.triadq import seen
report = gamelod.make_lods(obj, [20000, 5000, gamelod.Within(seen.allowed(3.0, 25.0))], close_gaps="AUTO")
```

`Within(seen.allowed(distance, pixels_per_degree))` finds the fewest triangles whose shape is off by less than one pixel from that distance (Quest 3: 25). Read `triangles`, `reached`, `error`, `seen_from`, `gaps` and `maps` per level: `maps["choice"] == "NEW"` means the texture no longer fits and a new map must be baked. The numbers are about shape, not shading.

## Baking

Add `--bake normal` (keep materials, add a normal map) or `--bake normal_color` (new UVs and one baked material), and `--bake-size 1024|2048|4096`. It bakes the original's detail onto the result using Cycles on the CPU, so it can take minutes. Export as `.glb` or `.fbx` so textures travel with the file; check that the output folder holds the images. A failed bake leaves the quads as they are and the report notes say "Bake failed".

Low-poly game models: bake, and have the engine triangulate on import.

## Whole folder, game-ready (1.1)

`scripts/batch_folder.py` replaces the shell loop when the goal is game-ready files: `blender -b --factory-startup --python scripts/batch_folder.py -- MODELS_DIR OUT_DIR PROP|SCAN|AI GODOT 2048`. It runs one model at a time through Make Game-Ready Asset, lists failed files (never hidden), skips files already done on a second run, and writes `OUT_DIR/report.html` and `report.json` with the check pictures and the Ready-or-not line per file. In Blender the same thing is the **Batch a Folder** button. The loop above still works for plain batch remeshing.
