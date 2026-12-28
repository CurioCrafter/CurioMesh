---
name: curiomesh-rings-and-loops
description: Use when someone wants edge loops or rings in a named place - round an eye, mouth, socket or hole, or rows along a part.
---

# Rings and loops in a named place

## Rings Round (an eye, mouth, socket, port or hole)

Two marks: `centre` (the middle of the opening) and `reach` (where the outer ring should end).

1. `view.pictures {of: "original", toward: "front"}` (or the side the feature faces). Read the pixel of each mark.
2. `view.points {view, pixels}` turns the pixels into points. A `null` means an empty pixel: pick one on the surface.
3. `recipes.check_marks {recipe: "rings_round", marks: {centre, reach}}`. Fix every warning: `reach` on top of `centre` gives rings of no size; a mark far off the surface is moved onto it.
4. `recipes.preview {recipe: "rings_round", marks, settings}`. Settings come from `recipes.list`: `spokes` (Sides, a multiple of 4; 0 picks them) and `rings` (0 picks them). Give the same Sides to both eyes.
5. Note `step`. `recipes.apply {recipe: "rings_round", marks}`. In a window, `recipes.show` lets the person drag the marks first; Apply is theirs.
6. Check with `result.measure {centre, radius}` where `radius` is about half the distance to the next feature: `closed_rings` 2 or more (4 or more for animation), `poles_by_edges` shows no pole on the rings, `ring_sides` one value.
7. Picture it: `view.pictures {of: "result", wire: true, marks}`.

Kept marks are stored. `recipes.again` rebuilds them; Auto Fix's `marks` group places them again (`autofix.set {ticks: {marks: true}}`, then `autofix.run`).

## Rows along a part

- Look: `loops.strips {kind}` (ALL, WIGGLY, UNEVEN, CLOSED, OPEN). Each strip has a number, length, wiggle and width variation.
- Fix one: `loops.edit {strip, how, amount}` (STRAIGHTEN, EVEN, FIX, SLIDE, ADD, REMOVE).
- Fix every wiggly or uneven strip: `loops.fix_all {keep_going: true}`. It keeps only strips that got better.
- Redraw a part with rows along a direction: `parts.select`, then `loops.redraw {part, across}`. `across` is the direction the rows run, in the result's space.
- Ring Stack for round limbs comes in 1.1. Until then use `loops.redraw`.
- Add a hint stroke: `flow.add {kind, points}` with 3D points on the mesh (kind FLOW, RING or EDGE). Give points, never a drawn patch. `flow.list`, `flow.remove`, `flow.clear` manage them.
- Move a pole: `loops.poles` lists them, `loops.move_pole {vertex, to}` moves one.

## Rules

- One change, then measure: strips shorter than 4 quads (`strips_shorter_than_4`) should go to 0 in the area; no pole at a mouth corner.
- Worse or unchanged: `history.jump {step}` back.
- Never raise Most Detail Loss without asking the person.
- A refusal: `curiomesh-read-refusals`.
