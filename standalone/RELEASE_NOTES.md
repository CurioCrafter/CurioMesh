## New UVs, without Blender

CurioMesh Standalone 0.5.0 unwraps. A result can get fresh UVs made for it, so any model can have a normal map baked, with or without UVs of its own. It is up to date with CurioMesh 0.9.9: the UV code and the reducer are the add-on's own files.

### Which file do I download?

| Your computer | Download | Start |
|---|---|---|
| Windows 10 or 11 | `CurioMesh-0.5.0-windows-x64.zip` | `curiomesh-gui.exe` |
| Any Mac (Apple silicon or Intel) | `CurioMesh-0.5.0-macos-universal.zip` | right-click `curiomesh-gui`, Open |
| Linux (x64) | `CurioMesh-0.5.0-linux-x64.zip` | `./curiomesh-gui` |

Unpack the zip anywhere and start the app. Nothing to install. Each zip also holds `curiomesh`, the command line, and a short guide.

### What's new

**New UVs.** Turn on New UVs (More options, or `--new-uvs`) and the result is unwrapped afresh: few cuts, put where the camera sees least, with the rows of quads kept straight. The islands are packed by their outlines on whole pixels, with a gap that stays clean in mip-maps. A model that has no UVs gets them whenever you ask for UVs or a bake. On the free marble bust: 7,038 quads, 36 islands, 64% of a 1024 page used, no overlaps, no flipped faces, in 4 seconds.

**The page is yours to set.** Texture size, the mip size the gap stays clean down to, how many pixels hidden surfaces get (half by default, so what is seen gets more), stretch allowed, or a fixed pixel density instead of filling the page.

**Keep going.** Packs the page again with more effort while a pass still fills it better, and stops by itself when one gains nothing. It also has a time limit you can raise or switch off (2 minutes by default), and it says so when that is why it stopped.

**New UVs for any model.** `curiomesh uvs model.obj -o out.obj` unwraps a model as it is, with no retopology. Add `--repack` to keep its own islands and only lay the page out again.

**A verdict on the UVs.** Every result with UVs gets one line: "UVs: Good for baking. 64% of the page used, 36 islands, 0 flipped". For UVs kept from the original, it counts the faces that cross a seam and how far the texture drifts.

**Keep every UV seam.** With Keep the UVs on, Keep every UV seam (`--keep-uv-seams`) holds each seam of the original as a line of edges, so no face crosses one. Marble bust: faces across a seam from 493 to 0, for 7,462 quads instead of 7,038.

**A safer reducer.** It no longer pushes one side of a thin part through the other. On most models the result is the same; a fire hydrant keeps 7% more faces at the same limit.

### Tested

The Game Asset preset on 25 free test models, from a 4,000-face sofa to a 1.5-million-face cliff scan: no crashes, 0 bad faces on every model, and every result within its limit (up to 110% of 6%). New UVs on the 23 results of up to 113,000 quads: no overlaps on any, no flipped faces on 22 (3 of 40,972 on a sailing ship), and 42 to 74% of the page used on 21 of them.

### Good to know

- With New UVs the original's colour texture no longer fits. Add a colour bake to paint it onto the new UVs.
- New UVs fill less of the page when the result is thousands of small pieces: two sailing ships with 2,300 and 3,100 islands use 22% and 19% of it. Each island needs its gap.
- New UVs put every material on one page, and take minutes on very big results (158 seconds for 113,000 quads). They have not been run on a million quads; if memory gets short they stop with a message.
- Keep every UV seam can cost many more faces, and leaves out rows, evening out, Tidy Up and mirroring.
- In the app, Keep going can't be stopped part way: it ends by itself or at its time limit.
- Not here yet, from the add-on's 0.9.9: Seam Fit Light, Cut here / Join here, the Tidy Tools, Face Loops, Auto Fix and History.
- The programs aren't code-signed, so Windows and macOS ask once before the first run. On Windows choose More info, then Run anyway.
- Check a download against `SHA256SUMS.txt`.

Free and open source under GPL-3.0-or-later. Something wrong or missing? [Open an issue](https://github.com/CurioCrafter/CurioMesh/issues).
