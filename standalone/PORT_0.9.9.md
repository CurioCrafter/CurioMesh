# Standalone 0.5.0: what came over from the add-on's 0.9.9

Written 2026-11-11. `main` (0.9.9, c3d0c40) is merged into `standalone`; the one conflict was the root README.
Sizes: S under an hour, M a few hours, L most of a day.

## Ported

| From 0.9.9 | In the standalone | How |
|---|---|---|
| Reducer: refuses collapses that push through thin parts, faster crossing guard | In | Comes with the merge: `native/src/qem.rs` is compiled from the same file |
| New UVs | `--new-uvs`, app: New UVs; a source without UVs gets them when UVs or a bake are asked for | `src/newuv.rs`: the add-on's `triadq/uvnew.py` pipeline written in Rust over the same kernels (`native/src/uvsight, uvchart, uvhide, uvflat, uvpack`), including charts that lie over themselves sent back to a lower stretch, small stretched charts laid out again, small charts hinged onto a neighbour, and the outline packing |
| The page layout and packing | `--uv-texture`, `--uv-clean`, `--uv-hidden`, `--uv-underside-less`, `--uv-cuts-anywhere`, `--uv-stretch`, `--uv-density` | Same module |
| Keep going (page) | `--uv-keep-going`, with `--uv-time` (default 120 s, 0 no limit) | Stops by itself when a pass gains nothing; says so when the time limit ended it |
| New page layout | `curiomesh uvs IN -o OUT --repack` | Same module |
| New UVs on a model as it is | `curiomesh uvs IN -o OUT` | Same module |
| UV verdict | One line on every result with UVs | `newuv::check` over `native/src/uvscore.rs`, with the add-on's limits |
| Seam Fit Exact (the old Keep UV Seams) | `--keep-uv-seams`, app: Keep every UV seam | The reducer's seam rules (`native/src/uvqem.rs`, `qem::run_seams`), and no quad paired across a seam left |

## Left out, and why

| From 0.9.9 | Size | Why not now |
|---|---|---|
| Seam Fit Light (move and split edges onto the seams that matter) | L | The kernels (`uvseam`, `uvsnap`) are compiled in, but about 3,700 lines of Python drive them (`uvseams.py`, `uvkeep.py`). In the add-on it passes its own check on 4 of 9 test models |
| UV transfer with fold repair (`uvseam::transfer`) in place of the standalone's own | S-M | The standalone's transfer also assigns materials, and it works; the verdict now shows what it leaves (17 to 29 flipped faces of 7,000 next to the bust's seams). Worth doing next: it would remove those |
| Seam Fit Exact with rows, evening out and Tidy Up | M | Those steps don't pin seam corners yet, so an exact result is left as reduced. Mirroring also drops the UVs of the half it works on |
| Bake those spots | M | Only matters when the source's own texture is reused; the standalone bakes whole maps |
| Cut here / Join here | S for a cuts file, M for clicking edges in the app | `newuv::new_uvs` already takes forced cuts; nothing gives them to it yet. A cuts file needs the result's vertex numbers, which a user doesn't have before the result exists |
| Hard edges as forced cuts for a normal bake | S | Same: the input is there, nothing feeds it |
| One page per material (New UVs pack every material on one page; baked maps are per material) | M | The packing stage would run once per material |
| Stop for Keep going in the app | S | The app's worker has no stop for a job in flight; the time limit ends it |
| Tidy Up: Fewer Poles, the switches, Again, Keep Tidying | L | Python only in the add-on (`fewerpoles.py`, `trial.py`, `organize.py`): a full Rust port |
| "Already light" verdict (never more faces than the source) | S | Not done yet |
| History / undo in the app | M | The app has Put back for spot fixes only |
| Tidy Tools, Look First, Face Loops, Auto Fix | L each | Interactive edit tools; the app has no mesh editing |
| Hard surface follow-ups (Even Cylinders, Clean Panels) | - | The standalone has no hard-surface rebuilds to fix |
| Calmer panel, languages, Help Make It Better, agent tools, site-review fixes, tooltips | - | Blender only; the command line is already scriptable |

## Release gate (2026-11-11)

The gate: beat AutoRemesher on hard-surface test models at the same face count. AutoRemesher was not run again; its
numbers are the 1.2.0 ones recorded in `PLAN.md` and the README. The standalone ran with `--reduce-to` AutoRemesher's
count and was measured by `curiomesh measure`.

| Model | AutoRemesher 1.2.0 | Standalone 0.4.1 | Standalone 0.5.0 |
|---|---|---|---|
| Chess set | 8,974 faces, 8.3%, 113 bad | 9,491 faces, 4.7%, 0 bad | 9,477 faces, 4.8%, 0 bad |
| Drill press | 15,455 faces, 32.8%, 1,219 bad | 16,716 faces, 8.2%, 0 bad | 16,328 faces, 8.0%, 0 bad (29 when the saved OBJ is read back) |
| Fire hydrant | 17,335 faces, 20.6%, 462 bad | 18,920 faces, 10.2%, 0 bad | 18,743 faces, 11.9%, 0 bad |

The gate holds on all three. The fire hydrant is 1.7 points worse than 0.4.1 at about the same count: the reducer's
new rule against pushing through thin parts changes the order it reduces in. That is the add-on's 0.9.9 reducer; it
was not tuned here.

## Checked

- `cargo test --release`: 78 library tests and 4 app tests pass, 1 ignored (the flatten kernel's 100,000-face timing test, as on `main`).
- Game Asset on 25 free test models (4,000 to 1.5 million source faces): 25 of 25 done, 0 bad faces on each, view
  change 4.77 to 6.47% (the limit is 6%, with the add-on's 110% allowance).
- New UVs on the 23 results of up to 113,136 quads (the two of about a million quads were left out): no overlaps on
  any, no flipped faces on 22 (3 of 40,972 on the big sailing ship). Space used matches the add-on's 0.9.9 table
  within 4 points on the 13 models both ran (marble bust 64 against 64.4, fire hydrant 55 against 55.4, lion head 70
  against 68.3, compressor 56 against 59.6). Verdict: Good 17, Check 4, Bad 2 (the two ships: 22% and 19% of the page).
- The add-on's own Python pipeline was run on one result (a street rat, 3,475 quads) as a cross-check: 45 islands
  there, 39 here, both with sane stretch.
- Seam Fit Exact on the marble bust: faces across a seam 493 to 0.
- Found and fixed on the way: Keep going ran over 10 minutes for 2% (it has a time limit now); unwrapping a
  million-quad result ran the program out of memory (free memory is watched now, and the solver's memory is shared
  between threads; the million-quad run was not repeated); `curiomesh uvs` welded its input, which fused touching
  parts and broke the unwrap (it reads the model as it is now).

## Not checked

- The app's new options (New UVs, Keep every UV seam, Keep going) compile and share the command line's code, but
  nobody has clicked through them in a window.
- Linux and Mac builds: they are made by `.github/workflows/standalone.yml` when a `standalone-v*` tag is pushed.
- No picture of the new UVs for the release notes yet.
