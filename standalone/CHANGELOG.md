# CurioMesh Standalone changelog

## 1.1.0 - 2026-12-27

The number now follows the add-on's: the reducer is the one in CurioMesh 1.1.

- **Make Game-Ready.** One button, or `curiomesh ready IN -o FOLDER`: new quads (at most about 30,000 for a game asset
  unless you ask for another number), New UVs, the normal and colour maps baked,
  and three levels (or as many as you ask for), each half as heavy, saved as `NAME_LOD0.glb`, `NAME_LOD1.glb`...
  The levels share the first one's maps; one those no longer fit gets its own. Then it reads the files back and says
  whether they are ready, or what is wrong: a view changed too much, bad faces, UVs that overlap, missing textures.
- **AI agents can use the app.** `curiomesh-gui --agent` is an MCP server: an agent such as Claude Code clicks the buttons
  by name, opens and saves files and looks at the model, without taking your mouse. Off unless started that way.
  Every control now has a name, which screen readers use too.
- **The compare line follows the mouse.** Dragging it moved it a few pixels and then turned the model.
- **The result comes into view.** When a run ends, the side panel scrolls to its numbers, and to any message.
- **Reduce for Games.** Lighter copies of a model that already looks right, as triangles, with its own UVs, materials,
  textures and shading. Ask for a number of triangles, a share, or a distance: the fewest triangles whose shape can't
  be told apart in a headset from that far away. In the app the copy is shown first and Apply keeps it; Save as LOD set
  writes it and smaller ones. Command line: `curiomesh lighter IN -o OUT --sizes 20000,25%,3m`.
- **No bad faces where parts touch.** Parts that share an edge come out whole and small bolts keep some thickness. Of
  ten free test models the two that had bad faces now have none: a drill press (24 before) and an old compressor (220).
  The other eight are the same as before.
- **Kept UVs without flipped faces.** Folded faces next to the seams are repaired: marble bust 29 before, 0 now; horse
  statue 28 and 0; a rat 36 and 1.
- **New UVs fill the page.** When many small islands leave most of the page empty, the gap between them is halved until
  they cover it, and the log says so. The rat's page went from 38% to 60% used, a sailing ship's from 18%
  to 71%, but its 3,300 islands took 290 s instead of 21.
- **Opens STL**, binary and text.
- **Broken files.** Faces with impossible or missing corners are left out with a note, doubled faces no longer matter,
  and a file that can't be used is refused in words, a Draco-compressed .glb too. A model that is lighter than its new
  quads would be is kept as it was, and says so.
- **Stop.** The app's Stop button ends a run at any time and keeps the best result it had by then; in a batch the model
  in progress is saved the same way and marked "stopped early". It also ends New UVs, Keep going, bakes and Quad Size.
  On the command line `--stop-after S` does it after S seconds (one model, `batch` and `sizes`).
- **Undo, redo and History.** Ctrl+Z and Ctrl+Shift+Z go back and forward through everything: opened models, results,
  options, drawn loops, spot fixes and sizes. The History list jumps to any step, and a step that was undone stays in
  it when you do something else. It keeps as many steps as memory holds, or a number you set.
- **Upright** tips the view a quarter turn per click, so a model stored upside down can be stood up too, and double-click keeps it.
  glTF files open the way up they say they are.
- **Quad size slider.** Work out sizes makes the result with smaller and bigger quads; the slider shows each one on
  the model at once, Use this size keeps it, and More sizes in between adds finer steps as often as you like.
- **Save LOD set.** Saves the size on the slider and smaller ones as `NAME_LOD0`, `NAME_LOD1`, `NAME_LOD2` (as many as
  you want), each with about half the faces of the one before. Command line: `curiomesh sizes IN -o FOLDER --lods 3`.

## 0.5.0 - 2026-12-05

Up to date with CurioMesh 0.9.9: the add-on's UV kernels and its reducer are compiled in from the same files.

- **New UVs.** `--new-uvs` (app: More options, New UVs) unwraps the result afresh with the add-on's own pipeline: few
  cuts, put where the camera sees least, the rows of quads kept straight, islands packed by their outlines on whole
  pixels with a gap that stays clean in mip-maps. A model without UVs now gets New UVs whenever UVs are needed, so a
  normal map can be baked for any model. Measured on the Game Asset results of 23 free test models at a 1024 px
  page: no overlaps on any, no flipped faces on 22 (3 of 40,972 on a sailing ship). Space used: marble bust 64%
  (7,038 quads, 36 islands, 4 s), lion head 70%, horse statue 70%, road barrier 67%, fire hydrant 55% (24,777 quads,
  371 islands, 5 s), drill press 55%, chess set 53%, a boulder scan 54% (113,136 quads, 158 s). The verdict is Good
  on 17, Check on 4 and Bad on 2: two sailing ships whose 2,300 and 3,100 small islands fill 22% and 19%.
- **The page.** `--uv-texture N` (the page's size), `--uv-clean N` (the gap keeps islands apart down to this mip
  size), `--uv-hidden P` (surfaces the camera never sees get P% of the pixels, 50 by default),
  `--uv-underside-less`, `--uv-cuts-anywhere`, `--uv-stretch P` (stretch allowed, 120 by default) and
  `--uv-density D` (pixels per unit instead of filling the page). None has an upper end.
- **Keep going.** `--uv-keep-going` (app: Keep going) packs the page again with more effort while a pass still fills
  it better, and stops by itself when one gains nothing. Later passes search much harder, so it also stops at
  `--uv-time` seconds (120 by default, 0 for no limit) and says so when that is why it stopped. On the marble bust
  four passes made the islands 2% bigger.
- **`curiomesh uvs IN -o OUT`** gives any model New UVs as it is, with no retopology and its vertices as they are;
  `--repack` keeps its own islands and only lays the page out again (the add-on's New page layout).
- **Never runs the computer out of memory.** While New UVs work, free memory is watched; if it gets short (under 8%
  of the RAM, or 2 GB) the job ends with a message instead of the program closing. The solver's memory is shared out
  between the threads, since here the islands are flattened side by side.
- **A verdict on the UVs**, the add-on's: every result with UVs gets one line, such as "UVs: Good for baking. 64% of
  the page used, 36 islands, 0 flipped". For UVs kept from the source it counts the faces that cross a seam, the
  texture drift in pixels and flipped faces, judged against the source's own.
- **Seam Fit Exact.** `--keep-uv-seams` (app: Keep every UV seam, under Keep the UVs) keeps every UV seam of the
  source as a line of edges in the result, so no face crosses one. Marble bust: faces across a seam 493 (7.0%) to 0,
  texture drift 1.8 px to 0.8 px, for 7,462 quads instead of 7,038. Rows, evening out, Tidy Up and mirroring are left
  out of such a result for now, because they don't know the seams yet.
- **Reducer.** It now refuses collapses that push one side of a thin part through the other (the add-on's 0.9.9
  reducer). The fire hydrant keeps 7% more faces at the same limit (23,082 to 24,777 quads); the marble bust and the
  road barrier are unchanged (7,038 and 2,277).
- With New UVs the source's own colour texture no longer fits, so it is not named for the result: add a colour bake
  (`--bake color`) to carry it across. The log says so.
- Settings files gain `new_uvs`, `keep_uv_seams`, `uv_stretch`, `uv_texture`, `uv_clean_down_to`,
  `uv_hidden_parts`, `uv_seams_out_of_sight`, `uv_all_sides`, `uv_density`, `uv_keep_going` and `uv_time`.
- Not in this release, from the add-on's 0.9.9: Seam Fit Light, Bake those spots, Cut here / Join here, Tidy Up's
  Fewer Poles with Again and Keep Tidying, the Tidy Tools, Face Loops, Auto Fix and History.

## 0.4.1

- The 0.4.0 features below, released: 0.4.0's Mac build stopped on a test bound too tight for the rounding of ARM
  processors (a loop test landed at 0.0154 of the model's size against 0.015).

## 0.4.0

- **Lands closer to the limit.** The add-on stops searching once a result changes 90% of the detail asked, to keep
  Blender responsive; without Blender a look takes well under a second, so the search now lands within 2% of it.
  Game Asset: a concrete barrier 2,678 -> 2,277 quads, a fire hydrant 25,310 -> 23,082, a lion head 21,312 -> 20,203,
  0 bad faces.
- **Judge as baked**, the add-on's Judge After Baking: a model that will get a normal map baked from the original
  (a scan, a sculpt) is judged as it will look then. Fine bumps the map paints back don't count; moved outlines, a
  surface far from the original and shading still wrong over a few pixels do. Scan Cleanup turns it on; the app has
  it under More options, the command line as `--baked`. Game Asset with it on: a boulder scan 97,964 -> 1,847 quads
  (was 116,974), a cliff scan 1.5 million -> 991, a lion head 47,214 -> 1,708, all 0 bad faces.
- **Keeps the source's UVs.** `--keep-uvs` (app: More options, Keep the UVs) gives the result the UVs of the model
  it came from, so the model's own textures fit it. UVs are read from OBJ, glTF/.glb (`TEXCOORD_0`) and PLY; OBJ
  results get `vt`, smooth `vn` and a .mtl naming the colour textures, .glb results get UVs, normals and the
  textures inside. A face that lands across a UV seam takes the island under its centre, so seams stay clean.
- **Bakes normal and colour maps.** `--bake normal,color` and `--bake-size N` (default 2048) bake a tangent-space
  normal map of the source's surface and its colour texture into the result's UVs, as PNGs next to the result,
  named in the .mtl and packed into the .glb. Islands are padded so mip-maps don't bleed.
- A model without UVs says that UVs and baking need a source with UVs; CurioMesh doesn't unwrap.
- Settings files gain `keep_uvs`, `bake` and `bake_size`.
- Measured on two free test models (Game Asset): a marble bust, 7,038 faces, 0.4% of faces with UV area over 4x
  off, maps baked in 0.7 s; a drill press with many small UV islands, 20,822 faces, 3.3% over 4x off, 1.9 s.
- **Tidy Up**, the add-on's Organize redraw: patches of quads round poles are redrawn as plain grids where one fits
  the outline with fewer poles, new corners on the original surface, hard edges, borders and materials kept. A slider
  under Options ("More detail" to "Tidier", off by default) and `--tidy` on the command line; kept only if the view
  changes at most 1 point more. Game Asset at full Tidy Up: poles on a marble bust 2,521 -> 909, a lion head 8,020 ->
  3,311, a fire hydrant 9,634 -> 7,987, a chess set 1,924 -> 1,640, with 0.2 to 0.9 points more view change, 5 to 21%
  fewer faces and 0 bad faces. On a horse statue it was not kept (the view would have changed 1.2 points more).
- **Fix one spot without redoing the model.** Pick a spot in the list and choose **Redo this spot** (smaller quads
  that follow the original more closely) or **Keep original here** (the original's own faces back there, as quads;
  it shows the faces it adds and asks first). **Put back** undoes the last fix. Only the spot and a ring round it
  change: the edge of the fixed area keeps its corners, so nothing outside moves and no cracks open. Results stay all
  quads, and a fix that would add bad faces is refused with the reason. The numbers, verdict and spot list update.
- **`curiomesh fix SOURCE RESULT --spot N --redo|--keep-original -o OUT`** does the same on the command line.
- **Edge loops you draw**, the add-on's guided loops: draw strokes on the model (app: Draw loops under Edge loops,
  drag on the model, right-drag to turn; Undo and Clear) or give them with `--strokes FILE.json` (a list of
  polylines; settings files take them as `strokes`), and the result gets an edge loop along each. The reduced
  triangles near a stroke are split small, the cheapest chain of edges hugging it is pulled onto it, and no quad is
  paired across it. The line under the result says how closely the loops follow ("Loops followed: mean 0.1%, worst
  0.5% of the model's size"). A stroke off the model or too short is left out with a note. With strokes, rows of quads
  are not offered and evening out and Tidy Up are kept only if the loops stay put. A loop round a marble bust's neck
  (Game Asset): 7,551 quads, 4.85% view change, 0 bad faces, followed mean 0.11%, worst 0.52% (without the stroke
  7,038 quads, 4.82%, and its edges lie mean 0.23%, worst 0.83% from the line); at 1,000 faces, mean 0.25%, worst
  0.88% against 0.50% and 1.83%.

## 0.3.0

The first full release (0.1 and 0.2 were previews).

- **Up to date with CurioMesh 0.9.8.** The add-on's verdict on every result (green, amber or red: "Good for game
  asset", "Check 2 spots", "5 spots with bad faces left") with what to do next, the add-on's own icons for each use,
  and the rarely changed options folded under More options, so Retopologize and the result stay in view.
- **One Mac download.** A single universal app runs on Apple silicon and Intel Macs.
- **Honest about rough scans.** A result that kept nearly every face says so ("Kept nearly every face") with what
  to try instead, on screen and on the command line, instead of calling it good.
- **Checked on 22 free test models** (props, machines, statues, rocks, scans, up to 1.5 million faces) with the Game
  Asset preset: no crashes, 0 bad faces on every one, each within its 6% limit.
- Fixes: the first-run tour no longer sits on top of the open guide; numbered steps in the guide lose their extra
  bullet; "1× fewer" is gone when a result has about as many faces as the model.

## 0.2.0

- **Batch.** `curiomesh batch FILES-OR-FOLDERS -o FOLDER` retopologizes many models with the same settings. A model
  that fails is noted and the rest carry on. A report per model (faces, view change, bad faces, issue spots, time, ok
  or failed) is written as JSON and CSV. `--jobs N` works on several at once, at most half the processor cores.
- **Settings files and presets.** All settings fit in a small JSON file (`--settings FILE.json`). Built-in presets
  follow the Blender add-on's uses: Game Asset, Scan Cleanup, Low Poly, Sculpt Base and Animation.
  `curiomesh preset list | show NAME | save NAME` lists them, prints one as a settings file, or saves your own.
- **Mirror.** `--mirror auto|x|y|z` solves one half, mirrors it and closes the seam, so both sides are identical.
  `auto` finds the mirror plane and only mirrors a symmetric model. Ported from the add-on's Symmetrize.
- **Quad sizes.** `curiomesh sizes MODEL` works out the model at 7 detail values, from small quads to big ones, and
  lists the faces and view change of each. Every size shares one reduction and one set of camera pictures, so the
  extra sizes are quick. Ported from the add-on's Quad Size slider.
- **Export for game engines.** `.glb` output next to OBJ, `--engine unreal|unity|godot|roblox|gltf`, and the
  options under them: `--triangulate`, `--max-tris N` (cut into pieces under a triangle limit, Roblox 20,000),
  `--scale S` and `--up z`.
- **Fix:** a glTF model whose texture files are missing now opens. Only the geometry is read.
- For apps built on the library: `settings::Settings` and `settings::run`, `batch::run` with progress and a cancel
  flag, `ladder::run`, `mirror`, `export::write`, and `retopo::Prepared` for many searches on one model.

## 0.1.1

The first preview: the desktop app and the command line, OBJ, glTF, GLB and PLY in, OBJ out, `curiomesh measure`.
