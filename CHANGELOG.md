# Changelog

## 1.1.0 - 2026-12-27

### Fixes
- New quads no longer stop with "operands could not be broadcast together" on models with repeated parts that touch their
  neighbours, such as the air compressor at a set face count.
- Ctrl+Z while the parts of a result are being checked or remade no longer ends in "Remaking the part failed". The work for
  the result you left stops, and the result you went back to is as it was, without a new search for its parts.
- One Ctrl+Z after Make Game-Ready no longer leaves a preview behind, and its bakes take less time.
- A mesh with only flat (zero-area) faces is refused in plain words.
- The panel shows no empty box in the last step, and the lines under Make Game-Ready are no longer cut off.

### Leave Out Scan Grain
- **For noisy scans, off by default.** Faces go to the form of the scan and none to its noise. Clean models come out the same
  with it on. Fine carving, hair and rock texture can go with the noise, so bake a normal map to keep them in the shading.

### Notes on your result
- **Already light?** When new faces come out as more triangles than your mesh had, the result now says so with both numbers
  and points to Reduce for Games, which makes a light mesh lighter and keeps its textures.

### Make Game-Ready Asset
- **One button** (Finish panel and LOD Set popover): reduces your mesh, makes new UVs, bakes a normal map from your original
  (and colour, roughness and metallic when it has them), makes three LODs, writes the files for your engine and shows the
  result next to your original in two check pictures. You pick the engine and folder first; nothing is written before that.
- **It stays usable.** The dashboard says "1 of 5 Reducing" ... "5 of 5 Writing files", Stop or Esc ends it and leaves no
  half set and no files. A bake of one map is Blender's own and cannot be cut short, so Stop acts between the maps.
  One Ctrl+Z removes the new objects.
- **LOD0 Faces** sets how many faces the most detailed LOD gets (0 picks a size for the Use: 30,000 for Game Asset and Hard
  Surface, 50,000 for Scan Cleanup, 10,000 for Low Poly). Type any number: nothing caps it. LOD1 and LOD2 keep their share.
- `curiomesh_run.py --game-ready ENGINE` runs the same chain from a script.

### What is it? and Batch a Folder
- **What is it?** Four tiles above the Use tiles: Scan, Game prop, AI export, Sculpt base. A tile only sets the Use and the Bake;
  both stay editable and Ctrl+Z puts them back. Start with Auto now also records the tile that fits. "Not sure? Pick for me" is Auto.
- **Batch a Folder** makes a game-ready asset from every model in a folder, one at a time, in one background Blender at low
  priority. Your open file is not touched and nothing is written outside the output folder. It waits for free memory, lists
  failed files (also when Blender itself dies on one) instead of hiding them, skips files already done so Start again continues,
  and Stop works at any time. It writes a picture report (`report.html`, failed files first) and says how long it will take first.
- **Ready or not** card under the Game-Ready result: "Fit for a game prop: yes / check / not yet", the reasons, and the numbers
  (outline, shading, faces), judged by what the asset is for.

### Better results everywhere
- **Fix Folds.** A new tool (Tools > Cleanup, and Fix Selection in Edit Mode) finds folded and crossing faces and moves
  their corners back onto your original, one spot at a time, with a preview. A spot that does not get better is left as
  it was, and no faces are added. Auto itself is unchanged.

- **Even Rows follows the shape.** After the rows are laid, their corners are fitted to your original, so outlines, noses and
  ears come out closer with the same faces. A spot the fit would fold is put right by itself; if the whole thing does not look
  better, the rows stay as they were.

### Reduce for Games
- **Lighter copies of meshes that already look right, textures kept.** Select them, type how many triangles you want (or how
  near a player gets) and press **Preview**. The lighter mesh shows in place of yours; drag to go between sizes. The card says
  the triangles, how far off the shape is, from what distance you would see it in a headset, how many small gaps closed
  and how wide, and whether your texture still fits or Apply bakes a new map, and why.
- **As many sizes as you like** in one go. Add sizes to the list and Apply keeps them all (`_LOD0`, `_LOD1` ...; `_Light` for one).
- **Nothing changes until Apply**: your meshes are hidden, never edited. One Ctrl+Z takes Apply back, Before/After compares, Stop
  works while it is still working, History lists it, and **Again** goes on from the result.
- **Options**: Quest 3 or your own pixels per degree, Close Small Gaps (on and automatic, or your own width) with a dot where each
  gap was, Hold Texture, and Leave Out Under for bolts and crumbs (orange dots).
- `curiomesh_run.py --lighter 20000,5000` (or `--lighter-from METRES`) does the same from file to file.
- Several meshes share the triangles, the same percent each; linked copies stay linked. Without the native core Blender's
  Decimate does it and the panel says so.

### Make LOD Set
- The LOD Set popover lists each size with its own numbers, and says why LOD0 (quads) can be further off than LOD1.
- **The size you ask for is the size you get.** LOD0 is still a full quad result. LOD1 and lower are now triangle meshes at
  the percent you set (two triangles count as one face), within 1%, made from your original in seconds instead of a search each. When a size can't be
  reached, the report says how low it got and why.
- **How far off, and from where you would see it.** Each size says how far it is from your original in scene units, and the
  distance at which that drops under one pixel in a headset (25 pixels per degree, or type your own). It counts the shape
  only, not shading, textures or movement.
- **Your textures stay where they still fit.** The seams of the largest texture islands are kept first. A size too small
  for them gets a new map baked from your original, and the report says why.
- Tiny gaps may close when a size needs it; the report says at least how many.

### LODs from scripts (`gamelod.make_lods`; the panel is Reduce for Games)
- **Ask by distance**: `gamelod.Within(error)` instead of a triangle count finds the smallest size that stays that close.
- **Close Small Gaps** (`close_gaps="AUTO"`, or the widest gap in scene units). Models full of tiny gaps and tunnels, as AI
  models often are, could not go below a certain size and folded up on the way there. Now those gaps may close where that
  costs the least shape, so the model goes lower and keeps its form. The report says how many closed (at least; a dense grille
  counts too few), how wide and where.
  Off in scripts unless you ask for it (on in Reduce for Games), and where the old result is as good you still get the old one.
- **LODs that keep your UVs**: triangle LODs with every UV layer, colour, material and vertex group of the original.

### Fixed
- **Faster repair on big meshes.** What a check looks up on the original is built once a run, and finding which faces hang together is up to 17 times faster. Repairs no longer run out of time on some big models before they start.
- **Small bolts stay round.** A bolt whose end touches the part it is screwed into could be pressed flat; each part now goes back to its own source.
- **Ends of thin L-shaped posts** follow the real outline there, so their faces no longer cross through the sheet.
- **Bad Faces** no longer reports good faces on thin sheets with another part pressed against them.
- **Copies of a part land the right way up.** Repeated parts, such as the shelves of a rack, could be put back upside down.
- **Posts and end caps stay whole**: no pinched posts and no small holes at the ends of rebuilt bars, and the repair step
  no longer mistakes a thin rail for the part beside it and removes it.
- **Big one-piece models** no longer get dark bands of sliver faces where they were cut up for the search.
- **Broken models** (doubled faces, points at impossible positions, stray points) are handled or refused in plain words
  instead of stopping with an empty error message.

## 1.0.1 - 2026-12-11

### Fixed
- **Even Rows works again.** Every Even Rows run ended with "Auto Segments failed: 'NoneType' object has no attribute
  'close'" and no result, on every system, in 0.9.9 and 1.0.0: stopping its helper Blender failed. Reported by
  nosebleedcode (issue 7).

## 1.0.0 - 2026-12-05

Across 54 test models, Auto against 0.9.9: Loop Quality rose on 40 and fell by more than 2 points on none (median 15.6 to 17.2),
with the biggest gains on hard surface. Face Flow is new and experimental.

### Better results everywhere
- **The verdict is never stale.** After Auto Fix or a Tidy Tool changes the mesh, the verdict, the bad-spot count, Fix Bad Spots
  and the red overlay are looked for again on the new mesh (in the background, so Blender stays usable). Until that is done
  the panel says "Checking the new result for bad spots..." instead of showing the old numbers.
- **Auto Fix keeps a fix only when the result really gets better.** A fix that made its own spots tidier but left Tidiness, Loop
  Quality, poles and bad faces as they were is now put back, and crossing faces count as bad faces, so a fix can no longer
  add faces that cut through each other. Auto Fix stops by itself when a round gains nothing. When it found nothing worth
  keeping it says so in plain words, and its summary only names the numbers that improved (no more "Tidiness 30 -> 30").
- **Review Parts** is a button that is always there under Fix Bad Spots, so you can pick any part and Redo it, change its quad
  size or Try Every Method even when there are no bad spots.
- **The step strip hint says what is happening**: while the search runs it says it is searching, while Auto Fix runs it says so,
  and with Auto picked it no longer goes back to "pick what it is for".
- **Redo Rough Spots tooltip** no longer says "recommended" for an option that is off by default; it says when to turn it on.
- **HUD On** in the add-on preferences shows or hides the dashboard live in every open scene, and sets it for files you open (off by
  default). Show Dashboard and Hide still work in one scene. Idea and first version by xan2622 (pull request 6).
- **Spinning edges at poles is judged on the whole result.** Auto puts back the turns that make a face fold, cross or
  turn inward, and the whole step when Loop Quality would drop.

### Face Flow (experimental)
- **Face Flow (experimental): Face Layout and Rings Round** under Face Loops in Adjust. Click a few marks on the result
  (the eyes, nose, mouth corners, chin and nose bridge; the middle of an eye or socket and where its rings end) and that
  part gets rows the way an artist would lay them: rings round the eyes and mouth, or nested rings. You see the new quads, their poles and a card (faces, poles per 100 corners, how much
  the look changes after baking) before anything changes; drag a mark and the preview follows. Apply is one Ctrl+Z and
  one History step; Again opens on the same marks. If the new quads would fold, pass through other faces or change the
  look by more than Most Detail Loss after baking, the part stays as it was and the card says why.
- **Keep going tries several joins and keeps the best.** When a face tool joins its new quads to your mesh, Keep going now
  tries the join at several ring widths and keeps the one with the best quads, and says how many it tried. Again opens
  on the kept join.
- **Auto Fix puts a Face Flow part back where your marks were.** When you kept the marks of a face or rings-round part, Auto Fix places it again there first, judged against your original, and its later passes work round it.
- **The fixes of this release:** the join's collar is turned and evened so most of it pairs into quads; kept marks keep
  full precision, so Again gives the same faces you applied; new quads face the way the original does; a held-back part says
  what keeping it would take (look change, faces added, the limit) and follows Most Detail Loss live; the step-down band
  between fine new rows and the coarser rows round it is spaced by length.
- **The face tools show their search.** The card says how many joins it has tried and the best so far ("tried 37 joins,
  best so far: 4 crossing faces"). A new Join Time setting (10 minutes by default; 0 looks until done) stops a long
  search with the best so far, and Keep going carries on from where it stopped.
- **Agents can drive the face tools.** New agent commands place, check and move marks, preview with the card's numbers,
  apply, run Again, forget kept marks, take pictures of the model and turn a picture's pixel into a point on it, and
  measure rings and poles in a region. All of them go through the same code as the buttons and are one Ctrl+Z each.
  Seven new skills teach an agent to turn plain wishes ("loops round the eyes", "under 5k faces") into those commands,
  place the face marks, pick the right tool, read a refusal and try the next thing, and check the result.
- **More join fixes:** a mesh split along its UV seams is no longer stitched shut where the face meets it; Again builds the
  same face from kept marks; Auto Fix judges a new quad by the original under the whole quad; joins on big scans are
  about three times faster.

### Known limits
- Face Layout is made for human faces. Other heads, animals and masks may be refused or need other tools. Some rough scans
  of faces are refused too (the card says why, for example faces that would pass through each other).
- The face count can change when a mark moves, even a little: the join is sensitive to where the cut falls.
- Previews on big scans can take minutes. Stop works at any time.
- On a few models (parts pressed together, some skulls) Auto can leave a few more folded or crossing faces than 0.9.x
  left, while its rows are better. Redo Rough Spots is the next step there.
- Face Flow is experimental and not yet at the level of a hand-made face; only the marked face gets rings, and the join to the
  rest of the head can leave poles and a few crossing faces.
- On the 54 test models the share of poles went up (median 41% to 50%) and folded and crossing faces went up a little (8% and 17%
  in total). Fix Bad Spots finds them.

## 0.9.9 - 2026-11-11

New UVs and Seam Fit, a calmer panel with a "?" on every step, CurioMesh in four more languages, a Help Make It Better
panel, agent tools, Auto Fix, History and the Tidy Tools. Symmetrize and the experiment branches are not in this
release.

### A calmer panel
- **Nothing jumps while it works.** Status lines, Auto Fix progress, the part-edit warning, the ladder and Tidy Up
  notes and the verdict's lines each sit in a fixed slot, so sliders and buttons stay where they are.
- **Fix Bad Spots** is the main action after a result: big, red with the count when there are bad spots, greyed out in
  the same place when there are none. It walks the spots worst first; mark parts and redo them, or keep the original
  there. **Try Every Method** runs every method on a part, one job at a time, as one Ctrl+Z step.
- The clicked part's card sits in the sidebar, with progress, status and Stop in a fixed three-row slot; Back to How
  It Was stays in place, greyed out, after use.
- A **step strip** shows where you are, and a small **?** next to each step explains it in plain words.
- The **Dashboard** in the 3D view (quad count, quality, live progress, Stop, Hide, Collapse) is off until you press
  Show Dashboard.

### Your language
- CurioMesh in **Spanish, Portuguese (Brazil), Japanese and Simplified Chinese**: labels, buttons, tooltips, status
  lines, reports and the dashboard follow Blender's interface language. The language switch in the add-on preferences
  and the Options popover changes all of Blender, and its tooltip says so. The classic Pro tools stay in English.

### Help make it better
- A **Help Make It Better** panel: pick the bad spots, **Send as a Problem** (a zip with the parts, your settings and
  a report, and the issue form opened with your versions filled in), **Share a Fix**, **Report a Bug** and **How to
  Help**. Nothing is uploaded; you attach the zip yourself.
- **Write a Prompt for My AI** copies a ready prompt with your model and settings filled in. Nothing is sent anywhere.

### Fixes from the Blender-site review
- Previews are found by the add-on's own mark, never by name, so an object of yours called like a preview is never
  touched; no preview or spare preview mesh is saved in the .blend, and none survive opening a file.
- Segment edits (Make a Part, Undo Edit, Redo, Multires Detail) are undoable; Make LOD Set replaces its old LODs in one
  undoable step.
- Remove Shape, Remove Guide and Redraw delete only what the add-on made; saving segments never removes an attribute
  of yours with the same name.
- Even Rows no longer keeps a finished job in memory or waits forever on its helper Blender; the Flow Editor timer ends
  when idle; Guided's load handler and Guided Preview survive registering twice and disable / enable.
- Decimate reads Blender's current context; the Use Several Cores note shows only once a helper delivered; Scan and
  Diagnostics show the numbers they measure; tooltips for Paint and Remember This Fix say what they change; messages
  use the panel's style names; five unused fold-out settings removed.
- Tidy Tools: one `lines` field on a tool's proposal for the pink Kept lines (was `kept` in two shapes and `lines`).

### QA bugs
- **register() twice** no longer raises "already registered": the second call unregisters first and starts clean.
- **Selected Faces Only** is switched off in 0.9.8 and hidden in the panel (its seam is not stitched yet); Start now
  ignores a leftover setting instead of storing a selection that did nothing.
- **Base Quads on a mesh of many loose pieces**: when the result is far above Base Quads, the preview line says the
  loose pieces each keep a few quads of their own.
- **Reduce To / LOD set** that cannot reach its size on a mesh of many loose pieces now says so in the result box and the
  LOD report.

### Tooltips
- Plainer tooltips for the Method, PairClosure, Scan Type, Voxel Repair, Keep UV Seams, Bake Margin, Debug Objects,
  Heatmap, Live, Style and Multires settings, the Quality Preset and Detail Marker buttons, and the region volume list
  and Paint mode. Wording only; no names or settings changed.

### Never more faces than the source
- The Quad Size steps skip any size with more faces than your mesh when a lighter one exists, and a heavier size on
  screen is swapped for the lighter one as soon as it is ready. When none is lighter, the verdict says "This mesh is
  already light: the result has more faces than the original. Keep the original or lower Detail."

### Tidy Up
- **Fewer poles**: Tidy Up now walks pole pairs (a corner with three edges next to one with five) along their rows
  until they meet a pole they cancel with, collapses quads with a three on both ends of a diagonal, and spins edges that
  take poles away. Each change is checked after a short relax of the corners it touches (no folded, turned or caved-in
  quad, no corner moved far, and the camera's view trade), and a walk that finds nothing is undone. Cleaning runs three
  times with a short settle in between, because evened-out quads let more patches redraw as grids. Pins on hard edges,
  borders, the mirror seam, guide curves and drawn loops hold as before; Most Detail Loss still caps it.
- **Switches under the slider**: Fewer Poles, Straighter Rows, Even Sizes (on by default) and Square Corners (off: pulls
  each quad toward a rectangle instead of plain evening out) pick which steps run; **Selection Only** tidies only the
  faces of the result selected in Edit Mode and leaves everything else, and the edge of the selection, where it is.
  Changing a switch works the strengths out again from the result as it was.
- Measured at Tidy Up 1, 0.9.8 -> 0.9.9 (Keep Detail 6%): bust poles 722 -> 525, Tidiness 56 -> 65, Loop Quality
  32 -> 33, Issue Finder 170 -> 154, view changed 7.8% -> 8.4% (6.2% before Tidy Up), faces 2,410 -> 2,266.
  Lion head poles 2,194 -> 1,871, Tidiness 55 -> 59, view 7.2% -> 7.6%, faces 7,246 -> 6,953; road barrier poles
  255 -> 194, Tidiness 44 -> 54, Loop Quality 15 -> 17, view 8.0% -> 8.2%. Inward, folded and crossing faces not up.
  Working out the strengths takes about twice as long (bust 7 -> 18 s).
- Tried and left out: moving poles off flat spots toward curved ones with energy-neutral spins (on the bust it moved 4
  of about 38 flat-spot poles and changed nothing else), and longer walks that may raise the energy part way (a few
  more poles for far fewer faces and 2-3x the time). Under about 500 poles on the bust the rest mark where the quad size
  changes, and only a different layout of sizes removes them.

### Hard surface follow-up
- **Even Cylinders no longer pads flat discs.** The compressor's regression with the Hard Surface rebuilds on came from
  Even Cylinders alone (run one at a time on the compressor, Clean Panels alone was level with both off): its "at
  least 16 sides" floor fired on four thin round covers (0.007 thick, 0.22 across), taking them from 19 to 104 faces
  for no visible change and 38 slivers each round their thin rims. A round part thinner than a fifth of its radius is
  now sized by the camera alone.
- **Clean Panels cuts L- and U-shaped panels into rectangles.** A notched flat panel is split by straight cuts from its
  inner corners along its own edges until every piece is convex, and each piece becomes one clean grid, as by hand.
  An L-shaped plate is now 14 quads at the fewest (3 per side) instead of 28, a U-shaped one 22 instead of 40.

### Run tools again
- **Tidy Up is no longer one pass.** **Again** (next to the slider) tidies the result on screen once more, starting from
  where the last pass left it, at the same strength; drag the slider to pick this pass's strength. **Keep Tidying**
  runs pass after pass, showing each with the meter, while a pass still gives fewer poles or more Tidiness or Loop
  Quality without making any of them worse, and stops by itself when one gains nothing (**Stop** ends it any time).
  **Undo Pass** steps back one pass at a time. The meter counts from the result before the first pass, and so does
  Most Detail Loss: all passes together stay within it. Changing a Tidy Up switch redoes only the pass on screen.
  Measured on the marble bust (Keep Detail 6%, 2,731 faces, Tidiness 39, Loop Quality 15, 1,100 poles, view 6.4%):
  Tidy Up 1 gave 67 / 31 / 499 poles / 7.9%; Tidy Again three times 69 / 33 / 462 / 8.2%; Keep Tidying two more
  passes, 70 / 33 / 458 / 8.2%, then stopped by itself. Each later pass took 5 to 8 s.
- **Fewer Poles keeps going while it pays**: its pole walks and grid redraws run round after round until a round takes
  nothing away (they stopped after 6 and 2 rounds), and its clean-and-settle cycles go on past the first 3 while each
  still takes poles away.
- **Redo Rough Spots** runs more rounds while each one still cuts the bad faces (it stopped after 2).
- **Time Limits** (Normal, Longer, No Limit) under Cleanup sets how long Start may spend on repairs, Redraw Messy Quads
  and Redo Rough Spots. When a step stops at its limit, the result line says so and that Longer or No Limit keeps
  going. No Limit also runs Redraw Messy Quads on models of more than 40 loose pieces.
- **Bigger / Smaller Quads on a part have no end**: each press is one more step (they stopped at about 0.4x and 2.5x of
  the part's first size). The Redo Detail slider can be typed past its ends. Quads stop getting smaller at an eighth
  of the part's first size (64 times its faces), so a long run of presses can't run Blender out of memory.
- **Every try of a part is kept** (the oldest was thrown away after 6).
- **Hard maxes became slider ends you can type past**: Most Detail Loss (20%, now up to 100%), point and Detail
  Marker Strength, Loops, Surface Fit Passes, Iterations, Texture Sets, Primitive Sides, Holding Edges distance,
  Attempts, Grow and Suggestions. Hard Edge Angle goes to 180 degrees in both places (it was 150 in one, 170 in the
  other).

### Tidy Tools
- **You can always go back.** Ctrl+Z and Ctrl+Shift+Z now also take back and bring back what CurioMesh keeps outside
  Blender: each Tidy Up slider move, switch, Again, Keep Tidying pass and Undo Pass, each Quad Size and Rows move, a
  new result, and each tool you keep is one step. A **History** list under the result shows every step with its
  numbers; click one to go back to it (Ctrl+Z takes the jump back again). Steps keep references, not copies; only
  when the computer runs short of memory are the oldest let go, and History says how many.
- **Look First**, the preview every Tidy Tool shares: the change is drawn on the mesh before anything is kept (teal
  new edges over the old wire, a purple-to-yellow tint for how far corners move, arrows, poles that go or come, a red
  X where something was held back), with one ring near the middle of the view to drag for strength and a card with
  up to three numbers, Apply (Enter), Cancel (Esc or right-click) and After / Before (B). Dragging shows a blend at
  once and the exact result when the mouse rests; big areas get a quick preview first. The result is not touched
  until Apply, which is one Undo step. Most Detail Loss holds a tool back ("held at 0.45").
- **Tools** section between Adjust and Fix: Work on (Selection, Part, Whole Result), five groups that show only once
  they have a tool, and a Last line with Again and Undo. While a tool is open the Adjust sliders wait.
- Smooth Corners is the small example tool that proves the system (shown with Blender's Developer Extras on).
- **Relax tools**, the first real tools in the Relax group, each with the Look First preview, Again, Keep Going (F9)
  and one Undo step per Apply:
  - **Source Relax** evens out the spacing of the corners by sliding them on your original mesh, so nothing shrinks.
    The first-time button "Even out the roughest patch" opens it on the roughest part, framed in the view.
  - **Keep Lines Relax** does the same while hard edges, the outline, UV seams, part borders and guides stay put;
    corners on them only slide along them. One chip per kind on the card turns it off.
  - **Square Up** turns slanted quads toward square corners and keeps each quad's size and place in its rows.
  - **Relax Toward Detail** moves corners so quads get smaller where your mesh bends and bigger where it is flat, with
    the same faces. Its ring goes from Flat to Detail; the preview tints quads blue where they grew, orange where they
    shrank.
- **Even the Band** (Loops & Strips): click a strip, and it and the strips beside it, out to the next pole or border,
  get the same width. Points slide only along the lines that run across the strips, so no quad turns; the first and
  last strip ease in so the band's edge does not kink. The card shows the width spread before and after.
- **Cancel Pole Pair** (Poles): click a pole (dots show every pole with its edge count), then one of the numbered poles
  of the other kind near it; edges are spun inside their quads to walk the two together until both have four edges,
  with the same face count. Each spin is relaxed and checked like Tidy Up's; if no walk works, nothing changes and the
  card says to try the next one. Esc goes back a click. Reach, Steps and Tries in the redo panel go as high as you like
  (higher can take longer). Not on mirrored results yet.
- **Open Up Poles** (Poles): the edges round every pole in the area turn toward even angles and equal lengths, held on
  your original mesh, and the rings round them ease the change out. It keeps going round by round while the poles
  still open up, so Again only finds more when something changed. The card shows the narrowest angle at the poles
  before and after.
- Tools that need a click first (a strip, a pole) wait for it with the ask in the header and on the card; the thing
  under the mouse lights white and the picked one orange. Again opens the tool for a new click.
- **Preview Tidy** (Cleanup): a report of the problems found in the area, one line each, only those found: corners
  with two edges, doublets, triangle pairs that make quads, slivers and faces facing in. Each line has its count, how
  much its fix would change the look, **Show** (the spots get a dashed ring and the view steps from one to the next)
  and **Fix These** (its ghost shows; Enter keeps it). Each kept line is its own Ctrl+Z step and the list refreshes
  and stays open for the next; Esc closes it. Nothing changes the outline, and no faces are joined across a
  material or UV border.
- **Seal the Middle** (Cleanup): puts every corner near the mirror plane onto it and merges the doubled ones, then
  says what it did ("14 seam vertices put on the plane, 3 merged, 0 gaps left"). The plane shows as a pink grid with
  arrows for the moves, and gaps or faces still crossing it get a red X. Works on a mirrored result, or on one whose
  plane CurioMesh can find. One Ctrl+Z takes it back.
- Look First can now draw dashed Found rings, pink Kept lines and a list of lines on the card, and a tool can stay
  open after Enter. A mirrored result's tools now project onto the whole original, not one half of it, and blockout
  results no longer stop a tool from opening.
- **True Up Edges** (Hard Surface): finds the hard edges of the result and lays each on the crease of your original
  mesh, straight ones on one line and curved ones smooth, evenly spaced, with the quads beside them following. Only
  edges that end up nearer their crease are changed; the card shows how far off the creases they were and are.
- **Press Panels Flat** (Hard Surface): finds the flat panels of your original mesh under the result and lays each
  exactly flat; corners shared by two or three panels go to the point on all of them, so panel borders become clean
  lines. The kept hard edges and panel borders are drawn in pink in the preview.
- **Smaller and Bigger Quads, Redo This Spot, Keep Original Here and Put Reduced Back** now open Look First: the
  part's new faces are drawn teal over the old ones with "this part 412 -> 655 faces", the face count, poles and the
  look change on the card, and Enter keeps it (Keep Original no longer asks first: the card shows the cost). Each is
  one Ctrl+Z step and one History entry, and so is every part try you switch to and every part redone in the
  background when it finishes. Again on the Last line makes the part one step smaller (or bigger) again from the
  result as it is now, with no end. A size not worked out yet is still redone in the background, without a preview.
- **Detail Markers** (Ball + and Ball -) are placed by clicking your mesh instead of at the 3D cursor. Inside the
  ball's ring a sample grid of quads at the size it asks for lies on the surface and follows the small ring (strength,
  new: each ball has its own) and the big ring's edge (reach) live, with "quads here about 2.0x smaller, about +340
  faces" on the card. Enter adds the ball; Esc adds nothing. F9 and scripts still put it at the 3D cursor.
- **Hard Edges**: the eye button next to Hard Edge Angle (and Hard Edges in the Tools section's Hard Surface group)
  shows in pink which edges Apply will mark sharp or hold, while you drag the angle. Enter keeps the angle; nothing on
  the result moves. One Ctrl+Z step; Again opens it on the angle you kept.
- **Fine-tune Tweak sliders, Mirror and Symmetrize** are each a History step that the search they start fills in, so
  one Ctrl+Z goes back to the setting and the result before it together, and undoing no longer starts the search
  again. A Detail Marker you add is a step the same way.
- **Quad Size and Rows**: while the slider moves and for 1.5 s after, the HUD's bottom line says "faces 6,210 ->
  4,880".
- Part records in History are copied (a swap changes them in place), so Ctrl+Z also puts back which try each part card
  shows.
- Opening a tool on a big result no longer stalls Blender: the holds, edges and mean edge are read without a Python
  step per face, your original's lookup and its camera pictures are worked out once per original instead of once per
  tool, and Relax Toward Detail reads your original's bends a chunk at a time.
- Dragging the ring back to where it started shows the exact result again; Enter used to wait forever there.
- Smooth Corners puts back the corners of any face it would turn over. Start on a mesh with no faces says so.
### Face loops
- **Loop Flow shows face loops**: each strip of quads (walk across a quad to the one on its opposite side, and on) is
  drawn as a line in its own colour through the quads it crosses, instead of the edge loops. A strip stops where it
  meets a pole, so it shows one run of rows; poles are still dots.
- **Face Loops** in Adjust, under Tidy Up. **Pick a Strip**: point at the result and the strip under the mouse lights
  up; click to select it. The line under the buttons gives its faces, whether it closes, how much it turns and how
  even its width is. While picking, drag the selected strip to move it sideways, or drag a pole dot to move the pole
  along the surface; the quads round it follow. The header says what each drag does.
- Tools for the selected strip, each one Ctrl+Z step: **Fix This** (picks the fix itself: straightens a wiggly strip,
  else evens out an uneven one, or takes away a short dead end), **Slide** (move the mouse, click), **Straighten**,
  **Even Width**, **Add Strip** (splits the whole strip down the middle; every face stays a quad) and **Remove Strip**
  (joins its two sides; refused where a face next to it would stop being a quad, or where the strip winds back over
  itself). Only the strip and up to three quads each side move, along the lines the quads already run on; folds over
  60 degrees, borders and the mirror seam stay put, the result stays on your mesh, and a mirrored result gets the same
  change on the other side.
- **Face Loops share the History**: every Face Loops edit (strip tools, drags, Fix Every Strip, Ring Round This,
  Redraw in Rows) is a step in the History list and on the same Ctrl+Z as Tidy Up and Look First, with the selected
  strip coming back with it. There is no separate Face Loops undo counter any more.
- **Fix Every Strip**: straightens every wiggly strip of the result and evens out the uneven ones in one step. Places
  where the surface bends stay, and it keeps only as much of the change as costs at most 1 point of the camera check;
  on the marble bust after Tidy Up, Loop Quality 29 -> 33 for 0.8 points.
- **Ring Round This** builds the rings itself now, without the Flow Editor: click an eye, a mouth or a hole (its rim
  is read off your mesh) or drag from its middle out to its edge, then move out to set how far the new faces reach
  (drawn as two ovals) and click. The opening is filled with a small grid of quads, 2 to 4 closed rings go round it,
  and one band joins them to the faces round it with matching edge counts: all quads, and the band's few poles (6 at
  most) sit where the old border turns. Faces past the reach are never touched, so an eye no longer takes the nose.
- **Redraw in Rows**: drag round an area of the result (or click a part, or select faces in Edit Mode on the result
  first) and its quads are laid out again as long straight rows at the same size, tied to the faces round it with the
  same edge count, all quads. The rows run along the surface's bends, the area's long side and any Flow Editor lines
  over it; quads stay finer where they were finer. On the marble bust's face, poles inside the area 37% -> 8% of its
  vertices and a quad's strip runs 20 quads between poles (was 2). It can leave a few folded faces where a lasso cuts
  across the side of the head; the note under the buttons counts them, and Ctrl+Z undoes it. One step, one Undo; other
  tools call `curiomesh.redraw_rows` or `faceloops.redraw_rows(context, face ids)`.

### Auto Fix
- **Auto Fix** (Tidiness row, on by default; Quick turns it off): after the search, each tidy tool finds the spots it
  is made for and fixes them, in rounds that repeat while a round still makes something better. A fix is kept only
  when its spots get better, no bad face is added, Tidiness, Loop Quality and poles are no worse, and the look stays
  within Most Detail Loss (or Auto's own Detail test when that is off). Spots in the parts that changed the look most
  are dropped first, then the strength is halved, until it fits or nothing is left to try.
- Every kept pass is one step in History ("Auto Fix: Square Up") and one Ctrl+Z; **Undo Auto Fix** jumps back to
  "Before Auto Fix" in one step. **Stop** (or Esc, or Ctrl+Z) keeps what it fixed so far.
- Its run time is a new **Time Limits** entry (3 min on Normal, scaled by Longer and No Limit). When it runs out the
  readout says so and offers **Keep going**, which carries on from the next pass.
- The readout gives one line (spots, fixes, Tidiness, look change) with Show and Undo Auto Fix, and folds per-kind
  lines underneath: what was fixed and what was left as it was, and why. Show frames each spot in turn.
- A popover with seven ticks (Leftovers, Mirror seam, Poles, Messy patches, Hard edges, Rows, Quad shape) picks which
  kinds it fixes.
- **Fix every spot like this**: a small button beside each tool that finds its own spots (Tools popovers) runs that
  tool on every spot in Work On, shown first in Look First, with Keep going.
- Tools that find their own spots: Preview Tidy (faces facing in, two-edge corners, doublets, triangle pairs,
  slivers), Seal the Middle, Cancel Pole Pair, Remove Dead End (new), Redraw in Rows on messy patches, True Up Edges,
  Press Panels Flat, Hard Edges (picks the angle where the marks best match the creases of your original),
  Straighten, Even Width, Even the Band, Open Up Poles, Square Up, Relax Toward Detail, Source Relax and Keep Lines
  Relax.
- No made-up limits: Fix Every Strip no longer stops after 3 rounds, at 0.75 of a change or at 1 point of the camera
  check; it uses Keep going and Most Detail Loss like every tool. Preview Tidy's sliver steps and Cancel Pole Pair's
  tries and reach are settings ("Higher can take longer").
- Fitting the look on a mesh of many parts ends quickly: each step that drops the spots of the parts that changed
  most must lower the look change, or the dropping ends, and it runs again only the spots still kept. On the crane
  Remove Dead End's 1,975 spots took over 12 minutes without ending; it now ends in about 4 minutes and keeps 51.
- Measured after Start (Auto Fix with every group on, Normal time limit with Keep going each time it ran out):

  | Model | Tidiness | Loop Quality | Poles | Bad faces | Look change | Passes kept | Time |
  |---|---|---|---|---|---|---|---|
  | Marble bust | 38.8 -> 39.0 | 15.3 -> 15.6 | 1,100 -> 1,100 | 0 -> 0 | -0.02% | 6 of 12 | 35 s |
  | Lion head | 36.8 -> 41.4 | 14.7 -> 16.9 | 3,330 -> 3,067 | 0 -> 0 | +0.17% | 43 of 79 | 695 s |
  | Road barrier | 34.1 -> 40.2 | 6.4 -> 10.1 | 348 -> 309 | 0 -> 0 | +0.24% | 5 of 34 | 52 s |
  | Overhead crane (26k faces) | 46.7 -> 47.2 | 30.2 -> 29.2 | 10,397 -> 10,219 | 0 -> 0 | +0.80% | 36 of 41 | 1,475 s |

### Agent tools (GitHub build only)
- **One command layer for agents.** Every panel action is a command with a plain-words help line, an argument
  schema and a coded error (17 codes, such as `BUSY`, `REFUSED`, `NOT_FOUND`, each with a hint). `commands.list`
  gives them all; a wrong name answers with the closest names, a wrong value with the allowed values or range.
- Three ways in: a folder **mailbox** that a live Blender reads while **Agent** is on (Computer section), the
  headless runner `cm_do.py` (a list of commands, or `--serve` a folder), and an MCP server (`curiomesh_mcp.py`,
  standard library only) that starts its own headless Blender or talks to an open one.
- Commands cover a whole run (Use, Auto, job status and wait, sizes, Tidy Up and Keep going, Apply, LOD, bake,
  export, History jump, undo and redo, every panel setting), the Tidy Tools, Face Loops, the Flow Editor, Auto Fix,
  the issue list and the parts table. Each command calls the same code as its button. A kept edit is one History
  step and one Ctrl+Z; a pass that would make things worse or go past Most Detail Loss answers `REFUSED` and
  changes nothing.
- **Send to Agent** and **Bring Back** (part card): marked parts go to a folder as OBJ files with their border,
  source and neighbours and a `parts.json`; parts made outside come back checked (border points unmoved, no new
  holes, shape kept, camera check within Most Detail Loss), are shown in Look First, and are kept as one
  "From Outside" History step. A part that fails is refused with the reason; the others still come in.
  **Save for a Report** zips the marked parts with the settings and a `report.md`.
- No made-up limits in the agent paths: Keep going stops when a pass gains nothing or its time budget (a setting)
  runs out, and says which. The fix skill no longer stops after 4 rounds, nor the retopo skill after three retries.
- Docs: `docs/AGENTS.md`, `docs/PARTS_EXCHANGE.md` and the `curiomesh-agent` skill.
- Fix (all builds): Ctrl+Z back to "New result" showed the mesh from before the parts were found, not the one
  on screen. That step now keeps the result with its parts.

### UVs
- **New UVs** (UVs row: **New**, or **Auto** when your mesh has no UVs). It makes a fresh unwrap for the active mesh:
  few cuts, put where the camera check sees least, with the quad rows kept straight. It opens in Look First, so
  you see the result before Apply; Enter keeps it, Esc cancels, B shows before and after. The dial is **Stretch
  allowed**; **Again** reruns from your changed setting and keeps what the camera check and the cutting already
  worked out, and **Keep going** repeats while the page fills better.
- Measured on 13 test models at a 1024 px page, against Blender's Smart UV Project: 0 overlaps, 0 flipped faces,
  straight rows 9 of 9, and never more than half as many pieces. Space used is at least 10 points above Smart UV
  Project on 12 of 13 (43.9 % on the pier up to 70.4 % on the horse). The road barrier reaches 95 % of the best
  packing its own pieces allow. The cuts you can see from the camera are at or under half the length of Smart UV
  Project's on 12 of 13; the road barrier is the one over, by 4 px.

  | Model | Space used | Seen cuts, as a share of Smart UV Project's |
  |---|---|---|
  | Chess set | 52.5 % | 0.415 |
  | Road barrier | 67.3 % | 0.505 |
  | Drill press | 56.6 % | 0.312 |
  | Fire hydrant | 55.4 % | 0.412 |
  | Gothic piece | 53.3 % | 0.270 |
  | Horse | 70.4 % | 0.196 |
  | Lion head | 68.3 % | 0.295 |
  | Marble bust | 64.4 % | 0.305 |
  | Pier | 43.9 % | 0.330 |
  | Compressor | 59.6 % | 0.308 |
  | Crane | 52.3 % | 0.480 |
  | Sofa | 66.9 % | 0.306 |
  | Spinning wheel | 55.8 % | 0.255 |
- **The page layout and packing.** Pieces are packed onto the page in whole pixels, with a gap that keeps them apart
  down to a mip size you choose (**Texture size**, **Gap: clean down to**). **Fill the page** gives the pieces as
  many pixels as fit; turn it off to set a **Pixel density** instead. **Hidden parts get** gives surfaces the camera
  never sees fewer pixels (50 % by default), and **Seen from all sides** off counts the underside less.
  **New page layout** packs the islands you already have again; its Keep going tries other orders and keeps the best.
- **Cut here / Join here.** Click an edge to cut the UVs there, click it again to join it back, then New UVs run
  with your cuts.
- **Bake those spots.** Faces that still cross a UV seam each get a small island of their own in the page's free
  space, and the bake fills just those from your original mesh. The rest of the texture is untouched. Keep going
  bakes the new islands of every pass; a failed bake puts the UVs back, your Cycles render device comes back after
  the bake, and Ctrl+Z gives the old pixels back (HDR textures exactly). Normal data goes only into normal maps.
- **Seam Fit: Light / Exact / Look.** For a result that keeps your mesh's UVs. **Light** follows the seams that
  matter and adds few faces (**Extra faces for seams**, **Split faces on seams**); the card says what it could not
  fit. **Exact** keeps every seam as a border, which can cost several times the faces (the old Keep UV Seams is
  this). **Look** opens the tool the UVs choice implies: Seam Fit on a result, New UVs on an applied mesh. Seam Fit
  shows its moves and splits first, and a fit you applied is the one the result's Apply writes. Known limit: on the
  9 test models with source UVs, Light passes its own check on 4 (road barrier, marble bust, lion head, spinning
  wheel).
- **Apply's fit and work-ahead.** With Light on, Apply writes the fit that was shown; if none was run, it makes the
  fit itself, in short steps so Blender stays usable. Once a result is on screen, that fit is worked out ahead in
  short steps, so Apply can write at once; changing a seam setting or the mesh's UVs makes it again.
- **Auto Fix has a UV seams group** (one more tick in its popover): it moves edges onto your mesh's UV seams where
  the look allows, runs Seam Fit and, on a mesh that already has UVs and a texture, runs Bake those spots. Auto also
  snaps edges onto the seams after its own repairs, within Most Detail Loss.
- **Undo and History.** A History jump on a UV step brings back the mesh's UVs and the baked pixels, forward too.
- **Without the fast core.** Every UV feature runs in plain Python as well, in steps short enough that Blender stays
  usable. The page is then packed in boxes instead of outlines.
- Hiding the cuts without the fast core is faster, with exactly the same result: on the lion head that step went
  from about 27 to about 18 minutes, on the marble bust from 457 to 230 s of CPU time, and its longest single step
  from 368 to 41 ms, so Blender stays responsive.
- The UV verdict's limits match what New UVs measures, so a good layout is not called Bad. A layout is Bad
  below 40 % of the page used or with over 80 % of its cuts in sight (most cuts on a closed shape, such as a bust,
  are seen from some side).

## 0.9.8 - 2026-11-06

### Hard surface
- **Hard Surface** use (under More Uses): Game Asset at Detail 5% with the two hard-surface rebuilds on and every hard
  edge marked Sharp and Creased on Apply. The two rebuilds are also switches in Options; they are off in every other use.
- **Clean Panels**: a part made of flat faces (box, plank, plate, bracket, bevel strip) is also offered laid out by
  panels: each convex flat area one grid along its own edges (a rectangle an a x b grid, a round cap a grid with four
  corner poles, never a fan), a flat area round one hole a ring of quads round it, other flat areas cut and split so
  they stay all quads. Every panel border stays an exact edge loop and both sides of it agree, so it is watertight. A
  chamfer strip comes out as one row. The camera keeps a layout only where the view holds; it counts as half its faces
  when weighed against a reduced size.
- **Even Cylinders**: a turned part is also read by the longest path through the tree of its rings, which holds where
  the old ring walk wandered (on the hydrant 16 parts that were 8 to 20% off now fit within about 1%), and a scanned
  tube is read wall by wall so its inside stays hollow. A visibly round part (radius at least 5% of the model) never
  drops below about 16 sides: the scanned concrete pipe that became a 12-sided prism now keeps 192 faces and 3.9% view
  change instead of 111 faces and 5.6%.
- **Round parts at least 16 sides** in every use: a turned part whose radius is a tenth of its size or more is no
  longer swept with 8 or 12 steps, and a hollow profile is never simplified until its walls fold onto each other.
- **Faces lying on each other count as a problem**: the result line says "New problems: 22 faces lying on each other"
  instead of "No new problems".
- **Hard Edges** on Apply (Options): Leave, **Mark Sharp + Crease** (no extra faces, a Subdivision Surface keeps the
  edge), or **Holding Edges**: a loop on both sides of every hard edge at a % of the next face or in millimetres
  (Blender's bevel, two segments, square profile, so the shape does not move).
- Measured (Game Asset, Keep Detail 6%, rebuilds off -> on, same branch): overhead crane Issue Finder total 5,612 ->
  5,392, inward+folded+crossing 481 -> 425, slivers on flat parts 1,084 -> 1,014, Tidiness 40 -> 42; fire hydrant
  inward+folded+crossing 234 -> 145 but poles 872 -> 1,430; old compressor worse (inward+folded+crossing 208 -> 287,
  slivers on flat parts 506 -> 682); treasure chest a little worse; drill press, barrier and four other scans
  (column, stool, barrel, pipe joint) unchanged: the camera turned the rebuilds down. 0 to 25% more time. That is why
  the rebuilds are opt-in.

### A tidier panel
- **One path, in order.** The CurioMesh panel now shows only what the step you are on needs: pick a mesh, **What is
  it for?**, **Start**, then **Adjust**, **Fix** and **Finish**, each appearing when it can do something. Before a
  result the panel has about 20 controls (it had 40 with More Options open); with a result about 25 (it had 97).
- **What is it for?** is eight picture tiles with CurioMesh's own coloured icons: Auto, Game, Low Poly, Animation,
  Subdiv, Scan, Sculpt and Blockout (Hulls is under the small arrow). **Auto** lets Start pick the Use from your mesh
  and says what it picked and why; it no longer resets Mirror.
- **Detail** is one dropdown: Keep Most, Keep a Lot, Balanced, Lighter, Lightest, Custom %, Share of Faces or Exact
  Face Count. Picking one keeps your Use instead of turning it into Custom.
- **Two popovers** hold the rest of the setup: **Shape the flow...** (edge loops, flow lines, joint lines, detail
  markers) and **Options...** (Rows, Cleanup, Multires, UV seams, Output).
- **Cleanup: Quick / Normal / Thorough** replaces the three tidy switches (Normal turns on Redo Rough Spots, Thorough
  also Redraw Messy Quads and Tidy Quads). The switches are still in the Pro tab one by one.
- **A verdict** under the result, with a green, amber or red icon: "Good for game asset", "Check 2 spots" or
  "5 spots with bad faces left", the numbers in grey under it, and the next thing to do. Tidiness gets a word
  ("like a quick hand retopo"). The thresholds are first guesses, kept in one table (`verdict.py`).
- **Adjust**: Quad Size, Rows (was Organization) and Tidy Up (was Organize) with words at both ends, five icon-only
  view switches, and Fine-tune... for the three Tweak sliders and Most Detail Loss. It warns when the sliders would
  replace parts you changed by hand.
- **Fix** walks the bad spots one at a time: **Redo this spot** remakes the part under it with smaller quads, **Keep
  original here** shows the faces it adds, asks first, and **Put reduced back** undoes it. Keep Original on all parts
  also shows its cost and asks. The part list, a short part card, and the hand tools and part finder in two popovers.
- **Finish**: one big Apply, New Object / Replace Mesh, the only Bake row (its size and texture sets behind the gear),
  LOD set... and Discard. Export for game and the star / report buttons after Apply.
- **CurioMesh Pro tab** (the Pro button in the panel header, or the preference): Engine (Style, Method, Output, the
  cleanup switches, what is kept, Multires, Tweak), This Computer, Inside Shapes, Show It How, Issue Reports, Classic
  Guided (Whole Mesh, Points Only, Work Areas), Classic Remesh and Regions. A file saved with a Classic Guided mode
  says so in the main panel, with a button to open it in Pro.
- **Plain tooltips** on every setting and button: what it does, then when to use it or what it costs, in two short
  sentences. "Segment" is "part" everywhere you read it.
- Every operator name and saved setting is unchanged, so scripts, agent skills and older .blend files keep working.
  New: `curiomesh.pick_use`, `curiomesh.issue_redo`, `curiomesh.issue_keep_original`, `curiomesh.issue_put_back`.

### Organize
- **Organize** (a slider under the result, next to Quad Size and Organization): about the same faces, laid out tidier.
  Moving it the first time works out four strengths in the background (a few seconds on a bust, under ten on a
  15,000-face machine); after that dragging only swaps meshes. 0.25 redraws the messy patches around poles as plain
  grids and spins edges to walk the poles left together; higher strengths then let the quads settle into even rows,
  held on your mesh, with hard edges, borders and the mirror seam kept where they are. A mirrored result is organized
  on one half and mirrored again, so the seam stays exact.
- **A meter** under the slider: "Tidiness 38 -> 56, view changed 6.2% -> 7.6%, poles 1,077 -> 722, faces 2,607 ->
  2,410". The Issue Finder and the red bad-face overlay follow the strength on screen, and Apply writes it.
- **Most Detail Loss**: Organize goes no further than this much more of the view changed than at 0 (it says where it
  was held).
- **Loop Flow**: draws the edge loops of the result in a colour each, and its poles as dots (blue: three edges, red:
  five or more).
- Measured at Organize 1 on five free test models: Tidiness up by 12 to 18 points on the bust, lion, horse (with
  Symmetrize) and barrier and by 4 on the compressor; poles down by a third on the organic ones; 4 to 13% fewer faces;
  the view changed by 0.8 to 1.4 points more; Issue Finder totals down on all five, though 7 to 80 bent quads appear
  where there were almost none.
- **Loop Quality**: a 0-100 score of the edge loops the way an artist reads them (straight rows, no zig-zags, evenly
  stacked loops, even quad widths, square corners, few and spread-out poles, few loops that die after a few quads),
  shown in the Tidy Up line: "Loop Quality 16 -> 32 (straight 0 -> 17, even spacing 39 -> 56)" on the bust.
- **Straighter rows at the top of the slider**: 0.5 now settles the quads fully and 0.75 and 1 straighten the loops
  (each corner moves onto the smooth curve through its loop and to the middle of its neighbours along it, held on
  your mesh, with the same guards). Drawn guide curves and edge loops stay where they are. Honest limit: on the bust
  this adds only about 3 Loop Quality points over the settle; with about a third of the corners being poles the loops
  are three or four quads long, so the rows cannot get much straighter without fewer poles.

### Flow Editor (experimental, off by default)
- Turn on **Flow Editor (Experimental)** in the add-on preferences and **Draw on the mesh** appears under Shape the
  flow. Draw on a finished result and the quads around the stroke are redone on their seams; the rest stays as it is.
- **Draw** recognises what you drew: a closed loop becomes a **Ring** (a clean closed edge loop with rows round it),
  a line along a sharp crease an **Edge**, any other line a **Flow** line the rows follow. Change it with one click
  (or F, R, E while drawing). On a test set of 57 drawn shapes (clean and shaky circles, ellipses, open arcs, loops
  with a 5-15% gap, zig-zags, figure-eights, strokes along and across a crease) it was right on all 57.
- **Flow**, **Ring** and **Edge** force a kind; **Place Circle** (drag to size, Shift for an ellipse); **Eye**,
  **Mouth** and **Nose-Mouth** place those shapes where you click; **Erase** and **Erase All**. Strokes are curves in
  the guide list, saved with the .blend and used by Start too; with a mirrored result they work on both sides.
- Not yet measured inside Blender: on the bust outside Blender, a ring round the forehead redid 268 faces into 417 in
  1.6 s with five closed loops round it, and a flow line redid 79 faces in 0.5 s, both with clean seams.

### Fixes
- **The Apply button was missing in 0.9.0 to 0.9.7** for everyone who kept the default sidebar tab: the "5. Apply" panel
  was never registered. The new Finish section has it, and a new test (`tests/blender_registration.py`) checks that every
  panel and button CurioMesh defines is registered and gone again after disabling.
- **A crash in Blender 5.2** (inside Blender's attribute carry-over after QuadriFlow) is avoided: CurioMesh only asks
  for it when the mesh has colours or vertex groups to keep.
- **From the Blender Extensions review:** background work runs through one task runner; helper Blenders get the add-on
  folder from their own environment instead of a `sys.path` change; no saved data uses pickle; the computer's graphics
  card is read from Blender instead of running `nvidia-smi`; the depsgraph handlers are gone (the overlay and paint
  watch check cheaply when they draw or only while painting); saved fixes and resume points live in the extension's own
  user folder. "TRIAD-Q Lite" is now just "TRIAD-Q". The GitHub zips keep the native core and its speed.
- A feature tour for testing in Blender (`tests/blender_feature_tour.py`), with an inventory of every button.

### Auto Segments
- **Reduction no longer pushes a thin ring or flange through the part it sits on.** The native reducer now refuses a
  collapse that makes its new triangles pass through other triangles of the piece (more crossings than before the
  collapse). Taken alone at the same sizes, the crane's ringed post went from 37-39 crossing pairs to none and the
  drill press flange from 22-55 to none. The test only runs where a surface facing the other way is near (thin
  rods, rings, plates, parts close together), and each nearby triangle is measured once per collapse; taking a whole
  model down is still about 2.5-3 times slower than before (crane 1.1 to 2.7 s, ship pinnace 2.7 to 8 s).
- **Repair remakes parts one size up before filling crossings spot by spot**, and parts still turned inward or folded
  over after untangling are remade too; a size up is kept only if it leaves fewer such faces. The fills used to spend
  the whole 30 s on spots they could not clear before any part was remade: on the chess set the knight head went from
  47 inward and 20 crossing faces to none, and the run from 50 to 16 s. Giving the fills more time (up to 120 s) was
  tried and cleared no more parts on four of the six test models, so remakes and fills share the 30 s, counted from
  after the source is checked.
- Measured on six hard-surface test models (Game Asset, Keep Detail, 6%): serious faces (inward, folded, crossing)
  went from 1,969 to 1,775 in all (chess set 71 to 0, compressor 246 to 221, pinnace 579 to 466,
  chest 246 to 233; crane 430 to 451 and drill press 397 to 404 barely moved), at the same face count overall (crane
  +5%), measured with the repair taking 30 s for remakes and 30 s more for fills (pinnace 202 s instead of 134 s;
  with the shared 30 s it took 163 s for the same counts). Most of what is left sits where a part is thinner than its
  faces or touches another part back to back.

### Issue Finder
- **Touching parts** is a kind of its own: a face on its own part's surface with another part pressed against it back
  to back was counted as turned inward. It now is "touching parts", a note that does not count as a bad face, is not
  painted red and is not repaired. A face really turned inside out (the same part on both sides of it) stays inward.
  On the test results 5-20% of the inward faces were touching parts (drill press 34 of 202, crane 18 of 203).

## 0.9.7 - 2026-11-05

### Auto Segments
- **Fewer long thin quads on flat areas** (Keep Detail; Balanced uses the same step): before pairing, flat areas that reduction left as
  long thin triangles get a few points inside, graded from small at their edges to large in the middle, so flat
  plates get far fewer fans of thin spokes from bolts and corners. Their outline stays exactly where it was. On four
  test models the face count stayed within 2%, thin quads on flat areas dropped by a third or more on two of them (the
  other two barely changed), and the Issue Finder total went down or stayed level.

### Symmetrize, Detail Markers and Tweak
- **Symmetrize** (next to Mirror): mirrors even when the two sides differ, as on scans and sculpts. The result is built
  on one side (Keep Side: Auto, + or -) and mirrored, so it is exactly symmetric. **Set Plane** puts the plane at an
  offset you type instead of finding it. The panel says how far apart the sides were ("the sides differ by up to
  38.8 mm") and, with a result, how clean the seam is.
- **A cleaner mirror seam**: a vertex that strayed over the plane goes back, seam vertices closer than a tenth of an
  edge are merged, and faces left without area or lying in the plane are dropped. The Issue Finder's seam counts on a
  horse statue: 4 faces crossing the plane and 2 concave faces before, none after; no open, non-manifold or duplicate
  seam edges on it or a bust, at every Quad Size.
- **Detail Markers** (was Paint Density): paint **More** or **Less Detail** in Weight Paint, or add marker balls at the
  3D cursor and scale them. They steer where the faces go at every Quad Size: on a bust, a ball on the mouth and one
  on the hair doubled the faces per area in the mouth against the hair at all three sizes measured. With Mirror,
  markers on either side count.
- With markers, the search now also tries sizes in between its steps, so it lands closer to the Detail.
- **Tweak** (a fold under the result): **Rows on Round Areas** (how readily round, smooth areas become rows of quads
  that follow their curve), **Flat Area Size** (how big the quads inside flat areas may get) and **Avoid Poles** (spin
  edges at poles, Keep Detail). Each reruns the search with Auto-Update; what was measured is kept, so it takes
  seconds on a bust. On a sofa Rows on Round Areas gave 1,741 / 1,682 / 1,866 faces at 0 / 0.5 / 1; Avoid Poles off
  left 22% more poles on a bust.

### Know the cost before you press Start
- **Cost tags** in the panel: Bake Detail, LOD Set, Clean Rows / Field Rows / QuadriFlow and Multires say "Slow" or
  "Heavy" with the time they add on this computer, and whether they block Blender.
- **A fuller time estimate** before Start: it now counts the style's slowdown and the bake ("plus about 1 minute of
  baking that blocks Blender").
- **Start, Make LOD Set and Auto ask first** when the job is rated large or expected to take over 10 minutes, and Apply
  asks when its bake alone takes over 2 minutes. The dialog says the time here and the cheaper ways (Effort Light, Keep
  Detail, a smaller bake, Export Job). "Don't ask again this session" is in it.
- **A small-PC notice** in This Computer (4 cores or fewer, 8 GB or less, or no graphics card for Cycles).

### Quad Size and Organization sliders
- **Quad Size**, under the result: smaller quads to the left, bigger to the right. Each step is a whole result of the
  search at another Detail, so it holds its own amount of change and puts the faces where the shape needs them. The
  sizes are worked out in the background once the search is done, reusing what it measured, so most take seconds;
  until they are ready the nearest finished one is shown, with a note.
- **Organization**: fewest faces (Keep Detail) to the left, Balanced in the middle, even rows (Clean Rows) to the
  right. In between, loose pieces change over one at a time, smallest first, and the whole object is looked at again.
- Dragging either slider is a live preview: each size keeps its own preview mesh, so a step is a mesh swap (about
  1 ms on a 17,000 face bust), at most ten times a second. The segments of the result are found once the slider
  rests, and the sizes still being worked out wait while you drag.
- A size that another one beats on both faces and change is skipped, so the face count only ever goes one way.
- **Bigger Quads / Smaller Quads** for the selected parts only, the rest stays: a whole loose piece takes its faces
  from the next size, a segment of a bigger piece is remade for Reduce at a lower or higher Detail and kept only if it
  really has fewer (or more) faces.

## 0.9.6 - 2026-11-05

### Game engines
- **Texture Sets** on the bake (1 to 16): Normal + Color onto several sets of maps, each its own material, with whole
  parts kept together in sets of about equal area. Lit in Godot, three 1024 sets shade like one.
- **More engines in Export for Game Engine:** Roblox (FBX unit scale, tangents, 20,000 triangles per mesh, 1024
  textures), Web and glTF (.glb for three.js, Babylon.js, Bevy, Sketchfab), CryEngine and O3DE (DirectX normal maps),
  and **Custom**: FBX, .glb or OBJ, OpenGL or DirectX normal maps, a triangle limit and a largest texture size.
- **Auto-split:** a mesh over the engine's triangle limit is written as pieces under it, cut along texture sets and
  parts. FBX and OBJ files now point at their PNG maps, so engines link the textures on import.

### README
- The star chart is drawn from GitHub's own star dates, as a quad mesh (`scripts/star_chart.py`).

## 0.9.5 - 2026-11-05

### Game engines
- **Export for Game Engine** (File > Export > CurioMesh Game Asset, and a button after Apply): the selected meshes and
  their baked maps for Unreal (FBX, PNG maps, normal map green flipped for DirectX), Unity (FBX turned and scaled for
  Unity, PNG maps) or Godot (.glb with the textures inside). The bake's triangles are kept, and your images are not changed.
- Baking is now tested in Unreal 5.7, Unity 6 and Godot 4.7, lit from 8 sides next to the source, not only by
  re-importing in Blender. Imported with default settings, the exported files came closest to the source in all three. A hand-made export
  lost out: Unreal needed Flip Green set by hand, a plain glTF export let Godot choose other triangles, and a plain FBX
  export carried no textures.

## 0.9.4 - 2026-11-04

### Skills for AI agents
- **Agent skills** in `skills/`: `curiomesh-retopo`, `curiomesh-fix-bad-faces`, `curiomesh-batch-and-lods` and
  `curiomesh-blender-mcp`. An agent can retopologise a file headless, read a JSON report (faces, quads, view changed,
  Issue Finder totals per part), fix bad faces in a measure-fix-measure loop that keeps a change only when it lowers the
  bad-face count, make LOD sets and batch many files.
- Two headless scripts, `curiomesh_run.py` (Auto Segments to a .glb/.fbx/.obj/.blend plus a report) and `curiomesh_fix.py`
  (Fix Selection tools on any mesh, before and after counts per kind).
- Install in Claude Code with `/plugin marketplace add CurioCrafter/CurioMesh` then `/plugin install curiomesh-skills@curiomesh`,
  or unzip the new `curiomesh-<version>-agent-skills.zip` from a release into a skills folder. It is not in the
  extensions.blender.org zip.

### Blockout and Hulls
- **Blockout** (a new Use): every loose part of your mesh becomes the low-poly solid that fits it best: an oriented
  box, a cylinder (axis found from the part, capped with quads) or a ball (a quad sphere, stretched to an ellipsoid),
  or a small convex hull when that matches clearly better. The camera picks, from the part's own six views. A big
  part no single solid fits is cut at its creases by the segment finder and each segment gets its own solid. A part
  that still looks wrong keeps a reduced copy of itself, so nothing comes out crushed; the result says which parts
  did. All quads except the hulls. Each solid takes the material most of its part had.
- **Hulls** (a new Use): every part becomes its own reduced convex hull, for a quick faceted low-poly look. Concave
  parts are cut at their creases first.
- **Primitive Sides** sets the sides of each cylinder and the detail of each ball (small parts get half), and the
  size of the hulls. **Each Part Its Own Object** makes Apply write one object per loose part.
- Apply, Undo, Bake Detail and Make LOD Set work as with the other Uses; in a LOD set each level halves the sides.

### Segments you shape yourself
- **Live segment size.** Segment Detail and the new **Largest Segment**, **Smallest Segment** and **Crease Strength**
  sliders recolour the segments while you drag, with the segment count beside them. The colours come from the merge
  tree the last find kept, so a change shows in milliseconds even on a big mesh; a moment after you stop, the
  segments are found for real (borders settled on the creases) and kept. **Border Smoothness** sets how round the
  borders are where no crease holds them; it shows when the segments are kept.
- **Each mesh keeps its own segment settings.** They are stored on the object and saved with the .blend.
- **Paint Size.** Paint the CM_SegmentSize vertex group in Weight Paint: red makes smaller segments there, blue
  larger ones, green leaves it to the sliders. The colours follow each stroke.
- **Edit segments by hand.** **Split in Two** cuts the selected segment along its own natural border, no line needed.
  **Grow** and **Shrink** move a segment's border with a brush (Ctrl paints the other way). **Lock** keeps a segment
  face for face when the size settings change; segments you merge, split, grow, shrink or paint are locked for you.
  In Review Segments, M merges, K splits in two, L locks, G and S grow and shrink. **Undo Edit** (Ctrl+Z in
  Review Segments) goes back through the last 20 hand edits, and the next Auto run uses the edited segments.
- **A remade segment never loses its shape.** A Redo or Use remake whose camera check is much worse than the
  segment had (or whose surface or size shrinks far below your mesh there) is refused: the segment keeps what it
  had and the panel says so. Before, the check only asked for more faces, and a segment that had never been
  measured (one you split, merged or painted) had no check at all, so a round tank could come back as a few flat
  triangles.
- **No segment finer than the result can hold.** Where the result's quads are bigger than a found segment (painted
  very small, for example), the segment joins a neighbour instead of being marked on faces that are not it. Grow,
  Shrink and Paint New mark the result through the faces of your mesh, so a segment covers the same surface on both.
- **Locked segments stay locked when the size changes.** A small segment that is dropped no longer joins a locked
  neighbour, which made the locked one bigger and lose its lock.
- **Redo and Use remakes run to the end again.** A part redo stopped after its first step and sat at "Remaking..."
  for good.

### Fixes
- Without the native core (blocked by the system, or the Python-only build) fitting to your mesh stopped with an
  error. It now skips only its crossing test.
- Report a Problem filled in "CurioMesh ?" in the Blender 4.2+ zips; it now reads the version.

## 0.9.3 - 2026-11-04

### Finding what is still wrong
- **Issue Finder** (an "Issues" box in step 4, Fix Parts, after an Auto run): every problem area in the result is
  found and ranked, worst first. It counts faces turned inward, sunk into your mesh, crossing, folded over, bent,
  flat, duplicated or lying on another face (the check the run already makes, not repeated), and also tight or
  untidy topology: slivers, pinched faces, poles (a corner with seven or more edges, or two or fewer) and concave
  quads. Faces that touch or lie close together are one spot, scored by how bad the kinds are and how many faces;
  real defects are never lumped in with untidy faces next to them. **View** moves the 3D view to a spot,
  **Select** selects its faces on the preview in Edit Mode, **Next Issue** and **Previous** step through them, and
  with Show Bad Faces the spots are painted orange (the current one yellow). Each spot names the part it is in, as
  the Fix Parts list numbers them.
- **Save Issue Report and Compare With Report...** keep a record (a JSON file next to your .blend, or where you
  choose) and, after a fix and a new run, say how many of its spots are fixed, still there or new, with the
  totals per kind.

### Fixing bad faces yourself
- **Keep Original Where Bad** (in the Issues box, and in step 5, Apply, when problem spots were found): every part
  with a problem spot gets your original faces back, unchanged. The reduced version stays in that part's tries, so
  Fix Parts switches it back with one click. After any part is redone or put back, the problem spots are looked for
  again, so the Issues box always matches the result on screen.
- **Fix Selection** (a new panel in Edit Mode, CurioMesh tab), for any mesh: select a rough area, or nothing for the
  whole mesh. **Find Bad Faces** checks it (plus a few rings around it, set by Grow) and leaves only the bad faces
  selected, with a count per kind. Then fix only those: **Clean Up** (duplicate and flat faces), **Flip Inward**
  (only where that makes a face point out), **Untangle** (corners moved back onto your original), **Relax** (corners
  smoothed, then put back on the original) or **Patch** (bad faces removed and the hole filled again from its edge).
  **Fix All** runs them in turn and undoes any move that leaves more bad faces. Each is one Undo step and says how
  many bad faces there were before and after. The original is the mesh Auto last worked on, or the one you pick.
- After Apply, a small box links to the GitHub page and to a problem report with your Blender, CurioMesh and system
  versions already filled in.

### Fewer bad faces
- **Redo Rough Spots** (Auto settings, off by default: it adds up to a minute for a few percent fewer bad faces):
  after the final check, the spots it still flags get a small region each, grown a few rings of faces round the
  spot. The region's inner corners are put back towards your mesh, part or all of the way, and the way that leaves
  the fewest bad faces there is kept, if it leaves fewer than before and bends no quad. The region's edge never
  moves, so it joins the rest exactly, and the face count doesn't change. If the regions together cross or bend a
  face outside them, only the regions touching it go back; the rest are kept if nothing else broke and the camera
  still agrees. The summary says how many spots were redone and how many bad faces fewer there are.
- **Copies land where they fit best.** A part that is almost symmetric across its own plane also fits turned the
  wrong way onto its mirror image, within the copy tolerance, and the first placement found was taken: such a copy
  sat a little off and some of its faces turned inward. Placements are now compared and the closest is kept.
- **Fitting to your mesh no longer tangles the quads.** Each corner is pulled onto its own share of your mesh, so on
  thin walls and in creases neighbouring corners were pulled different ways and the quads between them folded over
  each other or passed through each other. Corners of a quad the fit folded, bent or pushed through another quad now
  stay where they were. On big rough scans this leaves far fewer crossings for the final check to untangle.

- **Turning folded faces back now finishes on big scans.** The step that moves the corners of inward and folded-over
  faces back used to stop at a 15 second limit on very big rough scans, so many spots were never visited and two runs
  could differ. Corners that share no face are now judged together, which makes the step 10 to 30 times faster (a
  few seconds on a 200,000-face scan) with exactly the result the old step reached when it had the time. It always
  does its full rounds, so the same model gives the same result; a 60 second limit stays as a safety net.

## 0.9.2 - 2026-11-03

### Faces that turn inward or fold over
- **Parts are reduced by CurioMesh's own reducer, not Blender's Decimate**, whenever the native core is
  there and no density is painted. Decimate lets a face turn almost 90 degrees in each collapse, and many
  such turns fold it over. The reducer now refuses a collapse that turns a face more than 60 degrees at
  once, more than 90 degrees from where it faced in the source, or more than 120 degrees from the source
  surface nearest it (a face slid over to the back of a thin plate), or folds two faces around the new
  point over each other. So fewer folds are made, and less has to be turned back at the end.
- **Show Bad Faces** (the red "Bad" button in the segment view, on by default): after Auto Segments, the faces
  the defect check flags (turned inward, sunk into your mesh, crossing, folded over, bent, flat, duplicated or
  lying on another face) are painted red, and the summary line gives their count. It reuses the check the run
  already makes.
- **A regression test for bad faces** (`tests/test_regression_gate.py`, runs without Blender or the native core):
  rebuilt parts of a triangle tube, their copies and a frozen result must come out with no faces turned inward
  and no defects; with the native core it also checks them against the source.

### Tidier quads
- **Keep Detail spins edges at poles** before the final check (Tarini et al. 2010's edge rotation, as
  Redraw Messy Quads already did): an edge between two quads turns where that leaves fewer corners with more or
  fewer than four quads. No corner moves and no face is added, so rows run longer. Kept only if the camera
  change stays within a point of what it was and inside what Keep Detail counts as a fit.
- **Clean Rows lands near the face count asked for** with Reduce To. QuadriFlow is asked again, up to three
  times, following what the earlier tries gave, since the small parts that are paired and closed don't shrink
  with it. The try nearest the amount is kept.

### Faster
- **Use Several Cores also shares out big parts.** A loose part of more than 120,000 faces is cut into regions
  that the helper Blenders measure at once; before, one big part kept one core busy while the others waited.
  The region borders are kept as they are while each region is reduced, then joined again, so there are no gaps
  or T-junctions. Regions skip the wire, fin and cloth rebuilds, whose fit alone can take a minute on a part
  this big, and are not looked for as copies. Results can differ a little from one core, by a few percent in faces.

### Bake Detail
- **Textured models keep their colours.** A glTF material that is plainly opaque was treated as see-through
  (it reads as blended in Blender), so the colour bake skipped it and the result kept the old texture on new
  UVs. The chess board came out plain white. Only a really blended material, or one with alpha or
  transmission, is kept out of the bake now.
- **More texels per face on detailed parts.** When the new unwrap makes thousands of small islands, the gap
  left between them used up most of the texture. The gap now shrinks until the islands fill the texture, so
  curved parts get a sharper normal map and look less faceted. On a model baked before, the earlier bake's UV
  layer is left alone while it does this.

### Graphics card and native core
- **A smaller native file.** Each platform now builds only its own graphics-card backend (DirectX 12 on Windows,
  Metal on macOS, Vulkan on Linux), takes shaders in WGSL only, strips debug names and builds the card libraries
  for size. The Windows file goes from 7.2 MB to 5.0 MB; pictures are unchanged.
- **The summary says when the card drew pictures** ("Camera pictures of the big parts drawn on the graphics card"),
  not only when it failed.

### Repeatable results
- **`CURIOMESH_NO_TIME_LIMITS=1` gives the same result every time.** Two runs of the same model and settings can
  differ a little (Old Military Compressor, Game Asset: 16,149 faces both times but different vertex positions,
  251 and 248 self-intersections). The cause is the clock: the repair (30 s), untangle (15 s), redraw (240 s) and
  row (60 s) time limits stop at another point on a busier computer. With this environment variable set, every
  step runs to its end; two runs gave identical meshes, with 14 and 12 helpers and the graphics card on.

### Fixed
- **A second start can no longer leave "Finding the segments" stuck.** Moving Segment Detail (or any other start of the
  find) while a search, redo or remake is running no longer stops that job for a find that only adds labels; a find
  started over an older find stops it completely, including its waiting loop, before the new one begins.
- **Reduce To keeps the borders of a part cut into regions** (very big meshes), so it no longer opens gaps there.
- **No gap where a UV seam crosses a region border.** Straightening the seams could merge away a border vertex of
  a region that a seam passed through.
- **Small pieces that touch a cut part, or each other, at one corner** are no longer treated as regions, so they
  keep their rebuilds, copies and repair.
- **Edge spinning and quad removal work when the biggest part was rebuilt.** Every paired corner was frozen then,
  so neither changed anything.
- **Field Rows no longer stops Auto** on a part with a face that uses one corner twice.

## 0.9.1 - 2026-11-02

### Faces that turn inward, fold over or pass through each other
- **Turned parts and Field Rows face out again** on a source made of triangles. The vote that decides which
  way a rebuilt part faces read a triangle's normal backwards, so revolved parts (bolts, knobs, chess pieces,
  turned legs) and their copies came out inside out.
- **Copies face like their own source.** A part that matches its twin both turned and mirrored is now placed
  the way its own faces say.
- **No more quads folded across sharp edges** when leftover triangles are joined: a joined quad must face
  close to every face it replaces, or the triangle is left for closure. This costs a few percent more faces
  on hard-surface parts.
- **Folded faces are turned back** before the final check: corners of faces that face against the source or
  lie folded over a neighbour move to the middle of their neighbours, on the source. Kept only if nothing
  gets worse and the camera agrees.
- **A per-face defect check** (`triadq.checks.defects`): faces turned inward, sunk into the source, crossing,
  folded over, bent, without area, duplicated or lying on another face, each against the source.

### Faster
- **Use Several Cores** (on by default, under Effort): Auto Segments measures its parts in helper Blenders at
  once, as many as the free cores and memory allow (Light two at most, Normal half the free cores, Full all but
  one), never past 85% of the computer's memory. The parts are taken back in order, so the sizes picked are the
  same as on one core. Small jobs stay in one Blender; Stop, an error or quitting Blender ends the helpers.

### Graphics card
- **The camera pictures of big meshes (150,000 triangles and up) are drawn on the graphics card** when the computer has one that works: NVIDIA, AMD, Intel or Apple, through Vulkan, DirectX 12 or Metal, with no CUDA and nothing to install. On an RTX 3080 Ti that is 1.1 to 1.4 times faster at 170,000 triangles and about 3 times at 1.3 million; smaller meshes stay on the processor, where the card is level or slower. A whole run is only 1 to 2% quicker, since pictures are a small part of a run.
- **Almost the same pictures:** the card works in single precision, so on a depth tie a pixel can pick the neighbouring triangle. On real meshes the camera counts 0.02 to 0.4% of the pixels as changed at 128 to 192 pixels a side, against the processor's pictures.
- **Use Graphics Card** in the PC section turns it off; so does `CURIOMESH_GPU=0`. If the card errors, the processor takes over for the rest of the session and the summary says so once.
- The native core grows from 1.7 MB to 7.2 MB on Windows (wgpu and its graphics-API bindings).

## 0.9.0 - 2026-11-02

### Auto Segments: fewer faces, judged by a camera
- **About 20-55% fewer quads at the same Detail.** Leftover triangles join in twos along short paths of
  quads, then quads are taken away cheapest first until the camera says the amount asked for is used up.
  No connected part may pass its own limit. Big parts are also tried reduced in small steps and at sizes
  between the old ones, so they no longer land far under the amount.
- **Use menu:** Low Poly, Game Asset (the old default), Animation, Subdivision, Scan Cleanup, Sculpt Base,
  Custom. Each sets **Detail**, **Method** and **Output**. Detail runs from 0.1% to 80%, with a plain-words
  note of what it means.
- **Methods:** Auto, Pairing, Flat Quads, QuadriFlow, Grid Fill, Flow Fill, Field Rows (opt-in; Auto offers
  it on flat, thin and box parts) and Tris Only. **Outputs:** Triangles, Quads, Mixed. When a method can't do
  a part, Auto is used there and the summary says so.
- **Reduce To** a percent or a face count, beside Keep Detail; it lands within about 10%.
- **Styles:** Keep Detail, Balanced, and Clean Rows (even rows, all quads).
- **Turned parts** (pipes, tanks, bolts, rings) become rings of quads with capped ends. **Round and
  four-cornered areas** become concentric rows and grids, wherever the camera says they hold up.
- **Part cases:** each part is named (tiny, flat plate, thin sheet, box, tube, dome, rough scan, ornament,
  organic), and a small measured table skips the sizes that case never holds.
  Idea from [cav3dw3ll3r](https://github.com/cav3dw3ll3r).
- **Fit and shading:** finished vertices are fitted to the source part by part (2-10% less visible change
  at the same face count). Apply gives each face corner its normal from the source points on its own side
  of a hard edge, and marks edges past 60 degrees sharp.
  Idea from [cav3dw3ll3r](https://github.com/cav3dw3ll3r).
- **Tidiness score** from 0 to 100 at the end: how close the layout is to hand-made meshes (sources in
  `docs/PATTERN_SOURCES.md`). Read it next to the camera number. **Tidy Quads** is an option, off by default.
- **Redraw Messy Quads:** messy parts are redrawn as pole-free grids, and quads are taken where the camera
  sees least change. It is on for Animation and Subdivision, and left off on models of more than 40 loose
  pieces. Tidiness roughly doubles (bust 28 to 62) for 7-50% more faces and 2-5x the time, capped at 240 s.
  The summary says when it ran and what it took.
- **Multires Detail:** a clean low cage keeps its faces at level 0, and your mesh's shape comes back as
  Multires levels. It is Animation's default route (QuadriFlow cage plus Multires), offered for Subdivision
  and Sculpt Base, and available for any cage with **Add Multires Detail**.

### One guided panel
- **Five steps, one main button:** pick the mesh, choose what it's for, Start, fix parts if you want, Apply.
  The **Auto** button picks the Use and settings from the mesh and free memory, says why, and starts.
  Nothing changes until Apply, and Step 5 says what Apply wrote.
- **Progress** in words, with a time range and a Stop that ends the work within a fraction of a second.
- **Summary:** "2,508 faces, 86% fewer / Looks 94% the same / Tidiness 27/100". The parts, the hover card
  and the tries use the same words.
- **Classic Remesh:** the old one-pass remesher (Quick Start) is kept, closed by default under Guided, with
  no second Auto button.
- **Heat** colours are viridis (colour-blind safe), with a legend in the viewport.
- **Panel layout:** advanced options are folded away; nothing is clipped in a narrow sidebar; tooltips are
  short. The add-on is named plain **CurioMesh** (id `curiomesh`).

### Reviewing and fixing parts
- **Review Segments:** hover a part for its numbers, click to select, and walk the parts worst first. Give a
  part another Use, Method or Detail and only it is redone. Every try is kept, to go back to.
- **Segments inside a connected mesh:** big pieces split along creases, necks and steps (a bust into head,
  torso and plinth rings). You can merge, split with a line, paint, rename; this is saved with the object.
  Seams stay put, so segments join with no gap or T-junction.
- **Live Boolean:** put boxes, spheres or any closed mesh over the result. Union, Subtract or Intersect
  picks the faces to redo, live, as you move them.
- **Show It How:** fix a spot by hand and **Remember This Fix**. **Look for Known Fixes** finds the same
  pattern elsewhere and applies it after a camera check. Fix libraries are size-capped and validated.

### Guides, loops, paint and mirror
- **Guide Curves:** draw strokes or add curves, Grease Pencil or edge meshes, and quads follow them.
- **Draw Edge Loops:** closed loops and flow lines become strips of regular quads, with poles kept outside.
- **Deformation Lines:** a line across a joint becomes evenly spaced loops, with optional Crease and Sharp
  marks. It helps tight joints; on broad bends it makes little difference.
- **Paint Density:** Weight Paint the parts that need more quads.
- **Mirror** (Auto, X, Y, Z): one half is solved and mirrored; the seam sits exactly on the plane.

### Game assets
- **Make LOD Set:** `_LOD0`, `_LOD1` and `_LOD2` at percents you choose (50, 25 and 12.5% by default).
  Only the first does the full search.
- **Bake Detail:** Normal Map or Normal + Color, 512 to 4096 pixels. Normal + Color is the recommended
  route. Glass and other see-through materials are kept as they are.
- **Keep UV Seams** is an option, off by default: it can nearly double the faces.
- **Keep Copies as Instances:** repeated parts are written once and shared.

### Big scans and speed
- **Native Turbo core** (Rust, all cores, no GPU needed): the camera pictures, pairing, closing, reduction,
  crossing checks, lookups, fitting and shading. Results match the Python path. A 1.26M-face scan went
  from 47 to about 5 minutes, and Blender stays usable.
- **Effort** (Light, Normal, Full), **This Computer** check, and big pieces cut into regions and saved to
  disk, so a stopped run resumes.
- **Export Job / Import Job Result:** run a job on another machine with Blender only (guides, paint and
  Mirror included). See `docs/CLOUD_WORKFLOW.md`.
- **Rough As Texture** (rough scans judged on average; coast rocks 434,997 to 56,585 quads) and **Leave
  Out Hidden Pieces**, both off by default. **Judge After Baking** is experimental.

### Checks and repair
- After every run the result is checked against your mesh for non-manifold edges and vertices, flipped
  edges, duplicates, holes, faces passing through each other (any size of mesh), and folded quads. Only
  what the result adds counts.
- New problems are cleared on the spot or the part is remade one size up. Clearing crossings stops at
  30 s. What is left is named in the summary and selected on Apply.

### Security and packaging
- Job results and saved parts are validated, and a .npz that unpacks past 1 GB is refused. Remembered fixes
  never use a shared temp file. A planted `nvidia-smi` in the current folder is never run.
- Releases are built only by the release workflow, from the tag, with `SHA256SUMS.txt`. The workflow has
  least privilege, with actions and installs pinned.
- `THIRD_PARTY_NOTICES.md` ships in every zip. A separate Python-only, CC0-only zip is built for
  extensions.blender.org.

### Known limits
- Some small thin parts come out with folded slivers: quads bent about 90 degrees round an edge (ship
  pinnace 40 of 59,900 quads, treasure chest 1). They are named in the summary and selected on Apply.
- Judge After Baking can leave long thin slivers on big flat areas of a scan. It is experimental, off by
  default.
- Draw Edge Loops' "Selected Faces Only" is switched off: the region's seam is not re-stitched yet.
- The optional QuadWild script needs QuadWild installed separately.

### Credits
- Ideas from [cav3dw3ll3r](https://github.com/cav3dw3ll3r): fitting each source point to its nearest vertex,
  shading from the nearest source points, and the part cases.
- Test models: free CC0 models from [Poly Haven](https://polyhaven.com). Tidiness statistics: see
  `docs/PATTERN_SOURCES.md` for sources, licenses and credits. The ported triangle test and Rust crates are
  credited in `THIRD_PARTY_NOTICES.md`.

## 0.8.0 - 2026-11-01

- **Auto Segments** (new mode in the Remesh setting of the Guided panel). Press
  Update with no points and no face count: it reduces each loose piece as far as
  a camera says it can, looking from six sides at the original and the result,
  then makes all quads. **Change Allowed** sets how much of the view may look
  different. Faces go to the parts where they remove the most visible change, and
  small parts are judged by how big they look on the object.
- One quad that can't be closed no longer makes a whole piece split into many more
  faces: it goes back to two triangles and the rest of the piece closes normally.
  This also lowers the face counts of Flat Quads and Guided on some meshes.
- **Work Live** (Guided panel). Paint areas on your mesh or on the result, each
  with its own density and fill style, and watch them remesh one at a time on a
  background thread while you keep working. Scroll sets the size, Shift+scroll
  the density, F the fill style. Only what changed is redone, and a change stops
  work that is out of date. New **Work Areas** mode in the Remesh setting.
- Region fills are faster: after each refinement round only the edges that
  changed are checked for flips, not all of them.

## 0.7.0 - 2026-10-30

- **Flat Quads** (new Method). Flat areas become as few quads as their outlines
  allow and density grades up only next to detail: a flat plate becomes one quad,
  a subdivided box six. Includes a **Flatness** setting. The target limits what's
  left after the flat areas, and very dirty scans can land above it.
- Flat Quads opens non-manifold edges, flipped normals and bow-ties into borders
  without moving geometry, and closes each loose piece on its own, so dirty meshes
  finish all quads, including large scans that failed in the other engines.
- Delaunay flips no longer create zero-area slivers along straight borders.
- **Guided Retopo** (new Guided panel). Click Detail, Loop, Sharp or Calm
  importance points on a mesh, see their reach and the combined outline as a
  live cage, and watch an adaptive quad preview that snaps to the surface update
  as you edit. Presets for characters, hard-surface props, scans and game LODs,
  Auto-suggest, lock faces, Redraw Strip, a Next spot hint, and sphere Empties
  as points.
- **Whole Mesh** remeshes everything with the points changing the quad size,
  all quads by default (Pure Quads in Advanced). **Points Only** rebuilds only
  the inside of the point spheres on a fixed seam.
- UV layers and materials carry over in both modes, including across UV seams
  and for materials linked to the object.
- Points Only regions that wrap a limb or surround an open hole are cut into
  disk-shaped pieces and all of them are rebuilt.

## 0.6.0 - 2026-10-29

- **Licence: CurioMesh is now GPL-3.0-or-later** (previously MIT, up to 0.5.1).
- **Turbo core in Rust** for topology checks, quad closing, ParityPath search,
  cross-field smoothing and cage inside tests, on all CPU cores, shipped for
  Windows, Linux and macOS in every zip with an automatic Python fallback
  (`CURIOMESH_TURBO=0` forces Python). Topology checks and quad closing are
  about 30x faster; a 50k-face all-quad remesh is 4.5x faster.
- **GitHub Actions** build the native core for every platform and attach all
  release zips; CI runs the tests on every push.
- **Region retopology.** Remesh only the faces you pick: an edit-mode
  selection, a face set, a vertex group, box cages, lattice cages or any closed
  mesh as a volume. Volumes combine with Union, Subtract and Intersect. The
  seam keeps its original vertices, so the patch joins with no T-junctions, and
  the inside is all quads. Preview with Auto-Update, then Apply (undoable) into
  the mesh or a copy.
- **Border Ring.** Jagged region borders get a ring of quads along the seam and
  an untangling pass. Bent or caved-in seam quads dropped from about 5% to 0.5%
  on a large organic scan and from about 31% to 2.8% on a noisy scan;
  region remeshing is about 5x faster.
- **Fill Loop** fills a closed hole with an all-quad patch that follows the
  surrounding curve. **Fit to Surface** relaxes and snaps vertices onto the
  original surface without folding quads.
- **Grid fill** for four-sided regions now follows the Quad Size setting.
- **Follow Curvature flow** (new Flow option for PairClosure and regions):
  quads also line up with the surface's main bending directions.
- **New UI.** Numbered steps, one main button per panel, a Last Result box,
  plain-language names and tooltips on every option, status words in the HUD
  so it does not rely on colour alone.
- **Preferences:** sidebar tab name, compact panels, show/hide each panel, HUD
  corner, offset, scale and opacity, and every heatmap and region colour.
- **A download for every Blender version:** separate zips for 3.6, 4.0, 4.1,
  4.2, 4.3, 4.4, 4.5, 5.0, 5.1 and 5.2, plus the two all-in-one zips, all tested
  on that Blender version. Every top-level module is now packed automatically.

## 0.5.1 - 2026-10-27

- Wider Blender support: the legacy add-on now installs and passes the test
  suites on Blender 3.6 LTS and newer; the extension package needs 4.2 LTS or
  newer. Verified on 3.6, 4.2, 4.5, 5.0, 5.1 and 5.2. Blender 3.0 and older
  are not supported.
- Release assets are named by Blender range:
  `curiomesh-<ver>-blender-3.6-plus-addon.zip` and
  `curiomesh-<ver>-blender-4.2-plus-extension.zip`.
- Tests no longer assume Python 3.11 (`tomllib`) or a specific EEVEE engine id.
- Tested on 13 real meshes (244 to 1.9M faces: scans, game assets, FBX/OBJ/GLB).
- Atlas-Q Auto now succeeds on real game assets that it used to reject
  (multi-shell, slightly dirty meshes): a few bad quads (3% on Balanced) and
  tiny loose shells no longer fail the gates, and a PairClosure result with
  only soft issues (high aspect, merged shells) is returned with a warning.
- Failures now say why: the message names the closest candidate and its reasons.
- Dirty or multi-shell meshes under Preserve topology, and sources over 200,000
  faces, go PairClosure-first. QuadriFlow is skipped on multi-shell meshes with
  open boundaries, where it could hang for minutes.
- UVs on sources over 300,000 faces are projected with a BVH instead of the
  Data Transfer modifier, which could stall for tens of minutes.
- Analyze uses the fast sampled path above 75,000 faces.
- Heatmap and HUD skip stats on meshes over 300,000 faces instead of slowing
  every redraw; the HUD hint now flags results with many poles.
- Live preview is limited to sources up to 8,000 faces so Blender stays responsive.

## 0.5.0 - 2026-10-27

- Quick Start panel with a big Remesh button, quality buttons and HUD /
  Heatmap / Live toggles; advanced settings moved to collapsed sub-panels.
- Viewport HUD dashboard: quad ratio bar, faces vs target, triangles, poles,
  engine, time and a next-step hint.
- Non-destructive triangle / n-gon / pole heatmap drawn with the GPU module.
- Live preview re-runs PairClosure into a preview object on setting or source
  changes (sources up to 20,000 faces).
- Batch remesh of all selected meshes with progress, cancel and a JSON report.
- TRIAD-Q engine vectorized with NumPy and per-mesh caching: about 100x faster
  quad-dominant and 29x faster all-quad on a 7k-triangle sphere.
- Maximum-cardinality triangle pairing (Edmonds' blossom) on top of the
  score-greedy start; `rescued_pairs` reports the augmentations.
- 4-RoSy cross field with frame transport, pinned to feature edges, drives
  pair alignment.
- README screenshots captured by `scripts/capture_readme_screenshots.py`.

## 0.4.0 hardening

- Normalize vertex-only bow-ties after QEM by deterministically duplicating
  disconnected incident fans without moving geometry or changing face-corner
  attributes; true edge-non-manifolds remain rejected.
- Make shrinkwrap projection transactional. Failed or gate-breaking projection
  restores the validated candidate and records the rollback reason.
- Add adversarial topology, standalone engine, and Blender projection rollback
  regressions grounded in multi-shell photogrammetry parts.

## 0.4.0 - 2026-07-16

- Added Atlas-Q scan analysis and solver portfolio.
- Added target-scale native QEM proxies and deterministic candidate ensembles.
- Added exact conforming PairClosure with UV-seam/material propagation.
- Added area/spatial/component-stratified symmetric RMS, p95, and maximum source
  error with preset-specific hard gates.
- Added vertex-fan manifold, true boundary-cycle, component, duplicate-face,
  winding, concave/crossed-quad, Jacobian, aspect, and target-count validation.
- Added exact-source versus exact-proxy topology proof status in output and UI.
- Moved area, diagonal, aspect, Jacobian, and fidelity gates into world space so
  non-uniform object scale cannot hide stretched quads or large error.
- Added a 60-degree local quad-warpage ceiling and per-component Euler checks.
- Added target-scale preprocessing to direct PairClosure and mode-specific
  field/pairing weights; unsafe concave triangle pairs now remain unpaired.
- Added ParityPath sparse quad transitions and deterministic target-aware
  selection against the conservative global corner closure.
- Added a topology-gated edge-rotation/QEM unlock for irreducible low-budget
  scan proxies; every round is transactional and signature preserving.
- Fixed the old collinear per-triangle pure-quad workaround.
- Fixed duplicate candidate recomputation in TRIAD-Q.
- Fixed boundary edges being reported as non-manifold.
- Fixed orphaned mesh data in Replace mode.
- Preserved material-slot order and isolated baked target materials.
- Made baking transactional: all settings and datablocks roll back on failure.
- Added real isolated install/enable smoke tests for both release zip layouts.
- Added algorithm and photogrammetry workflow documentation, unit coverage, and
  release packaging.

## 0.3.0

- Added TRIAD-Q Lite, standalone OBJ I/O, seed-swept pairing, and Blender smoke
  coverage.
