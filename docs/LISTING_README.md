# CurioMesh

Quad retopology for scans and game assets: CurioMesh turns a dense sculpt, scan or high-poly model into a clean, mostly
all-quad, low-poly mesh, one loose part at a time. A camera check compares the result with your original from six sides
and says how much of the view changed, so you can redo only the parts that still look wrong. Everything runs inside
Blender on your computer.

CurioMesh contains Python code only and no compiled or third-party code.

## Use

1. Select a mesh and open `3D View > Sidebar > CurioMesh`.
2. The panel goes one step at a time: **What is it?**, **Find parts**, **Choose methods**, **Make it**, **Check it** and
   **Finish**. Pick a tile (Scan, Game prop, AI export or Sculpt base, or "Not sure? Pick for me"), and skip any step you
   don't need. **Start** makes the new mesh.
3. Read the verdict in **Check it**, use **Adjust**, **Tools** and **Fix** there, then **Finish**. Nothing changes in your
   scene until **Apply**.

## Features

- **Auto Segments:** reduces each part to the fewest faces that keep the amount of view change you ask for. There are
  three layout styles: Fewest Faces, Balanced and Even Rows. Even Rows fits its rows to your mesh's shape afterwards.
- **Make Game-Ready Asset:** one button that reduces your mesh, makes new UVs, bakes a normal map (and color, roughness and
  metallic when you ask for color), makes three LODs and writes the files for your engine in the folder you pick. A card then says
  whether the result is fit for what you made it for, and why.
- **Leave Out Scan Grain** (off by default): on a noisy scan, faces go to the form and none to the noise. Fine carving and
  rock texture can go with it, so bake a normal map to keep them in the shading.
- **Uses:** Low Poly, Game Asset, Animation, Subdivision, Scan Cleanup, Sculpt Base and Hard Surface.
- **Adjust:** the Quad Size, Rows and Organize sliders, and Tidy Up with its Loop Quality and Loop Flow meters.
- **Fix:** the Issue Finder (faces turned inward, folded over, crossing or sunk), Fix Bad Spots, Review Parts (pick any
  part and redo it, even when there are no bad spots; drag a part onto another to merge them, split one in two or join it
  back), Redo this spot, Keep original here, Fix Folds (moves the corners of folded and crossing faces back onto your
  mesh), and Fix Selection in Edit Mode. After a tool or Auto Fix changes the result, its bad spots are looked for again in short steps; the verdict
  says "Checking..." until they are counted.
- **Tools:** small tidy tools (relax, loops, poles, clean-up, hard edges) that show their change on the mesh first, with
  Apply, Cancel and Before/After; each can run **Again** on its own result or **Keep going** while it still helps.
  **Auto Fix** after Start runs the same tools on the spots they are made for, within Most Detail Loss, and keeps a fix
  only when the quads get better as a whole (faces that cut through each other count as bad faces); when none did,
  it says so and leaves the result as it was.
- **History:** every Apply of a tool, slider and pass is a step you can jump back to, and Ctrl+Z / Ctrl+Shift+Z undo
  and redo them.
- **Help:** a "?" on each step explains it in plain words. The panels are translated into Spanish, Portuguese
  (Brazil), Japanese and Simplified Chinese and follow Blender's interface language (Preferences > Interface >
  Translation); CurioMesh never changes that setting itself.
- **Hard Surface:** Clean Panels, Even Cylinders, and hard edges marked on Apply.
- **Shape the flow:** edge loops, deformation lines, guide curves, Detail Markers, Mirror and Symmetrize, and the Flow
  Editor (experimental, off by default).
- **Finish:** Apply, Bake Detail (normal or normal + color maps), LOD sets, Multires Detail and Export for Game Engine:
  presets for Unreal, Unity, Godot, Roblox, glTF/web and DirectX engines (CryEngine, O3DE), or Custom (FBX, glTF or OBJ).
- **UVs:** the UVs row in the Finish step chooses what the result's UVs are: Auto, Keep source, New or Off. With Keep
  source, **Seam Fit** says how closely the result follows your mesh's UV seams: Light (the default: the seams that
  matter, a few extra faces), Exact (every seam a border, as Keep UV Seams does) or Off. Look opens Seam Fit on the
  result first, and Apply writes the fit that was shown; Auto Fix's UV seams passes move edges onto the seams too.
  On the applied mesh, **New UVs** (nothing overlaps, seams kept out of sight where it can, straight rows), **New page layout**, **Cut here / Join
  here** and **Bake those spots** (faces across a seam get their own island and only those are baked) show their change
  first, with Apply, Cancel, Before/After, Again and Keep going; each Apply is one Ctrl+Z step and a History entry. A
  bake makes its UVs with New UVs (Smart Project when UVs are Off), and Classic Remesh carries UVs over island by island.
- **Job folders:** Export Job writes a folder with a Python script, `run_job.py`, that you run yourself in any
  Blender that has CurioMesh installed (`blender --background --python run_job.py`). Import Result brings the result
  back.
- **Advanced tab** (off by default): Regions (redo a boxed area on a fixed seam, Fill Loop), Blockout volumes and
  Redo Inside Shapes, the Smart Solver (Atlas-Q), remembered fixes you can look for, apply, and export or import as
  JSON files, Materials & UVs and texture sets, the older Classic Remesh, Batch, Classic Guided and QuadriFlow methods,
  the quality heatmap and viewport HUD, Work Live, Import Job Result, Judge After Baking (experimental) and Diagnostics
  (Measure Active Mesh, Check This Computer).

## Notes

- The **Advanced** tab (off by default, in the add-on preferences) holds every setting and the older tools.
- **Background Blender Processes** (add-on preferences, off by default): when you turn it on, CurioMesh may start
  background copies of the same Blender, never any other program. They run only while a job runs and close when it
  ends. Two features use them:
  - **Use Several Cores** (Advanced tab) measures the parts of a big job in several of them at once.
  - The **Even Rows** style runs Blender's own QuadriFlow on whole pieces in one. QuadriFlow can't be interrupted and
    takes long on a full-detail piece, so this keeps your Blender usable and lets **Stop** end it at once. With
    background processes off, Even Rows is not available and the panel says so.
  - The **QuadriFlow** method (and Classic Remesh with QuadriFlow) runs Blender's own QuadriFlow inside your Blender,
    like Remesh > QuadriFlow does, on one reduced part at a time; Blender is busy while each part runs. The
    **Animation** Use is made this way too: expect several seconds per part (about 8 s on a 60,000-face mesh).
- Blender stays usable while Auto, Work Out Other Sizes, the part tools (Redo, Bigger/Smaller Quads, Redo this
  spot), Tidy Up and the Flow Editor run: the work is done in short steps from a timer, most of them well under a
  tenth of a second. The longest Auto steps we measured were about half a second on a 60,000-face mesh with the
  Styles, Methods and Uses we tried (Fewest Faces, Even Rows, Flat Quads, Subdivision, Blockout), and up to about 1.5
  seconds on an 86,000-face mesh or with the Field Rows method. Blender's own Decimate on a whole part is one call
  that can't be cut up; the wait cursor shows while it runs. **Stop** takes effect right after the step that is
  running. **Apply** is available once the job has finished, or after **Stop**. The other sizes for the Quad Size and Rows
  sliders are worked out only when you press **Work Out Other Sizes** under the sliders; neither Auto nor moving a
  slider starts it. While it runs the panel says so. It works in the same short steps and leaves Blender idle at
  least twice as long as each step took, so it uses about a third of Blender's time at most. Working out all the
  sizes can take several minutes; **Stop Working Out Sizes** ends it at any time (the sizes already made stay).
- **Make Game-Ready Asset** takes minutes. On a 60,000-face mesh, at the size it picks by itself (30,000 faces for LOD0), with
  2048 px maps, color baking on and four cores of a busy computer, we measured about 4 minutes: about 2.5 for reducing the
  three LODs and 1.5 for baking their 12 maps. Above 1,000 faces it makes the UVs with Blender's own Smart UV Project, which
  takes under a second. Turn on **CurioMesh's own UVs (slow)** in its dialog to use ours at any size: that adds about 1 minute
  with LOD0 at 1,000 faces, 5 minutes at 5,000 and over 15 minutes at 30,000. Blender stays usable except while a map bakes
  (about 6 to 10 seconds each).
- Seam Fit, the UV tools, the bake's unwrap and the UV work of Apply and Classic Remesh run in the same short steps.
  On a 60,000-face mesh the longest single step we measured was about 0.7 seconds in Auto with Seam Fit Light or
  Exact, about 0.4 seconds in Seam Fit, the UV tools and the bake's unwrap, and about 0.9 seconds in Classic Remesh's
  UV transfer. **Esc** stops Apply's or Classic Remesh's UV work:
  the bake then unwraps with Smart Project, and Classic Remesh uses Blender's own UV transfer; both say so.
- Some tools run in one go, like Blender's own Remesh, with the wait cursor, and Blender is busy until they finish:
  the remesh itself of the Advanced tab's Classic Remesh and Batch (about 10-20 seconds per 20,000-60,000-face mesh;
  Batch reads Esc between meshes), Classic Guided's Whole Mesh and Points Only updates, Lock Faces, Unlock All and Redraw Strip,
  Redo Inside Shapes, Fix Selection, Bake Detail (Blender's own bake, also inside Make Game-Ready Asset, where Stop acts
  between the maps), Add Multires Detail and the Multires Detail step of Apply.
- A Classic Remesh result carries a few CurioMesh custom properties (such as `curiomesh_engine`,
  `curiomesh_elapsed_ms`, `curiomesh_quad_ratio`, `curiomesh_strategy`) that the HUD reads; Debug Console Logs adds a
  few more. Auto's Apply writes none of these.
- The Batch panel's report goes to the extension's user folder. Issue reports, exports and the files of Make Game-Ready
  Asset go where you pick in the file browser.
- Remembered fixes and resume points are kept in the extension's user folder. **Remember This Fix** also saves the fix
  on the mesh, as a custom property `curiomesh_kept`, so it travels with the .blend; **Forget Kept Fixes** removes it. A job's working files go in a folder
  there too (`jobs`) and are deleted when the job ends; folders left by a Blender that quit mid-job are cleared later.
  Resume points of a stopped job are kept for 3 days; **Clear Saved Progress** in the add-on preferences deletes them.
- While a Region or Live preview is shown, the preview is a wireframe object and your mesh is hidden under it. Turning
  the preview off, disabling CurioMesh or opening the .blend with CurioMesh on removes the preview and shows your mesh
  again. If you save with a preview on and open the file without CurioMesh, delete the preview object and unhide your
  mesh (Alt+H).
- The parts **Find Parts** makes in step 2, and parts you edit by hand in a result (merge, split, paint, rename, lock, a Use,
  Bigger/Smaller Quads on a part), are saved on your object, as a face attribute
  `curiomesh_segment` and a custom property `curiomesh_segments`, so the next run and a saved .blend keep them. The parts
  a search finds by itself write nothing on your object. **Forget These Parts** (the X in step 2) takes both off again.
- The dashboard in the 3D view is off until you press **Show Dashboard**. Its timer runs only while the dashboard, the
  heatmap or Live is on.
- History, Auto Fix, hand-edited segments and the UV bake follow Blender's undo: they keep `undo_post`, `redo_post`
  (and for History and Auto Fix `load_post`) handlers that only pick the matching stored result or saved pixels; they
  are removed when CurioMesh is disabled.
- Ideas credited: fitting each source point to its nearest vertex, shading read from the nearest source points, and
  the finite test cases come from ideas by cav3dw3ll3r (https://github.com/cav3dw3ll3r).
- **Report a Problem (opens browser)** (Help Make It Better, and Advanced tab > Issue Reports) opens GitHub's new-issue form in your web browser, with your
  Blender and CurioMesh versions filled in (nothing else about your computer). Filing it needs a GitHub account. The
  add-on itself never connects to the internet.
- Bundled data: `triadq/patterns.json` holds statistics measured on CC0 and public-domain meshes (see
  `docs/PATTERN_SOURCES.md`). `triadq/cases_table.json` holds camera-check results measured on CC0 Poly Haven models. The
  icons are CC0 (`icons/LICENSE.txt`).

License: GPL-3.0-or-later.
