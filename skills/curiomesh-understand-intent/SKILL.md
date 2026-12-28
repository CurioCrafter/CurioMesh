---
name: curiomesh-understand-intent
description: Use when someone describes the retopology they want in plain words (loops round the eyes, game-ready under 5k faces, keep the silhouette, clean rows along a barrel) and you must turn it into CurioMesh commands.
---

# Turn a wish into CurioMesh commands

Connect and read the command list with `curiomesh-agent` first. This skill is the step before any command.

## 1. Ask at most two questions

Ask only what the model and the words do not already tell you:
1. What is it for (game, animation, sculpt base, print)?
2. What must not change (silhouette, a crease, a hole, the face)?

If the person already said both, ask nothing.

## 2. Find the wish in this table

| The person says | Means | Calls | Done when (measured) |
|---|---|---|---|
| "loops round the eyes and mouth" | closed concentric rings, no pole on them | `curiomesh-face-layout` (whole face) or Rings Round per feature (`curiomesh-rings-and-loops`) | `result.measure` at each mark: `closed_rings` 2 or more, one side count per feature, no pole on the rings |
| "game-ready under 5k faces" | a budget and the silhouette | `curiomesh-game-budget` | `result.numbers` faces at or under the budget, `view_change_pct` within Detail |
| "keep the silhouette" / "don't lose detail" | Most Detail Loss kept low, judged by pictures | `settings.get` the cap and say its value; judge each preview against it | `look_change_pct` at or under the cap; outline pictures agree |
| "clean rows along this barrel" | straight even strips along the axis | `parts.select`, `loops.redraw {part, across}`, `loops.fix_all`. Ring Stack comes in 1.1 | `loops.strips` on the part: no WIGGLY, no UNEVEN, rings closed |
| "fewer poles" / "it looks messy" | poles per 100 down | `autofix.run`, pole tools through `tools.every` | `poles_per_100` lower, no new bad faces |
| "make it deform well" / "for animation" | the ANIMATION Use plus a face layout | `use.pick ANIMATION`, then `curiomesh-face-layout` | rule checks F1 to F5 in `curiomesh-check-result` |
| "hard edges stay sharp" | a loop on every crease | `tools.preview {tool: "tool_true_up_edges"}`, Hard Edges | its card numbers; pictures |

## 3. Say the plan back in one line

Example: "Face Layout on the head, then rings checked at both eyes and the mouth; I will undo if the look change goes over 6 %." Then act.

## 4. Act in small steps

Note `step` from `session.info` or `history.list`. Run one command, measure with `result.measure` or `result.numbers`, keep it if the number in the table moved the right way, else `history.jump {step}`.

## 5. Say what CurioMesh cannot do yet

Do not fake it. Today there is no Ring Stack for round limbs (1.1; use `loops.redraw` now) and no automatic mark finder (you place the marks yourself). Say so and offer the nearest thing that works.

## Rules that hold every time

- Never raise Most Detail Loss without asking the person.
- Every change must be undoable: check `step` moved by one.
- Say the numbers, not "looks good".
