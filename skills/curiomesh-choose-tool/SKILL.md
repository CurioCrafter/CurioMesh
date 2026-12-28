---
name: curiomesh-choose-tool
description: Use to decide between Auto with a Use, Keep Detail, Face Layout, Rings Round, Auto Fix and the Tidy Tools for a model or a part.
---

# Choose the tool

Read `docs/AGENTS.md` for commands. Work down this list and stop at the first line that fits.

0. **It already looks right and only has to be lighter, textures kept (1.1).** Reduce for Games in the sidebar, or `gamelod.make_lods`: see `curiomesh-batch-and-lods`. Triangles, no quads.
1. **No result yet.** `use.pick` the nearest Use, then `auto.start` and `job.wait`. Everything below needs a result.
2. **A human face, shown close or animated, no beard or heavy rough skin.** Face Layout: `curiomesh-face-layout`.
3. **One eye, a mouth, a socket, a port or a hole that should have rings round it, or a head Face Layout refused twice.** Rings Round: `curiomesh-rings-and-loops`.
4. **Bad faces, or poles bunched in places.** `autofix.run`, then `autofix.findings`. To run one group only, `autofix.set {ticks: {poles: true}}` first.
5. **Rows that wave or have uneven width.** `loops.strips {kind: "WIGGLY"}` to look, then `loops.fix_all {keep_going: true}`.
6. **Round limbs and barrels.** Ring Stack comes in 1.1. Today use `loops.redraw {part, across}` with `across` along the axis.
7. **Rock, carving, a scan, anything with no part that moves.** Stay with Auto. Do not force loops: they add nothing there.
8. **Too many or too few faces.** `size.set {detail}`; see `curiomesh-game-budget`.
9. **Sharp creases lost.** `tools.preview {tool: "tool_true_up_edges"}`.

To see what exists: `tools.list` for the Tidy Tools and recipes, `recipes.list` for the marks each recipe asks for.

## After choosing

- Try with `tools.preview` or `recipes.preview` first: they change nothing and give numbers.
- Keep with `tools.run` or `recipes.apply`: one History step each.
- Run it again with `tools.again` while the numbers improve; stop when a pass gains nothing.
- A refusal (`REFUSED`, or `would_keep` false): read `curiomesh-read-refusals`.
- Judge the result: `curiomesh-check-result`.

## Do not

- Do not run Face Layout on a non-face, or on a head with a beard: the marks will sit wrong. Use Rings Round on each feature.
- Do not raise Most Detail Loss to get a tool through without asking the person.
