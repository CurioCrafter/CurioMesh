---
name: curiomesh-face-layout
description: Use to place the 7 face marks (eyes, nose tip, mouth corners, chin, nose bridge) for Face Layout from pictures or mesh measurements, show them for correction and apply.
---

# Face Layout: place the marks, check, apply

Needs a result on screen (`auto.start` done). Marks are 3D points on the original mesh, in its own space.

## The 7 marks

`eye_R`, `eye_L`, `nose_tip`, `mouth_R`, `mouth_L`, `chin`, `bridge` (the top of the nose, between the eyes).

**The model's right is on the viewer's left when the model faces you.** So `eye_R` is the eye on the left side of the front picture. Most mistakes are this swap.

## Steps

1. **Look.** `view.pictures {of: "original", toward: "front"}`, then `left` and `right`. If the face does not look toward the front, work out the direction it looks toward from the pictures and pass `toward: [x, y, z]`.
2. **Propose.** From the front picture read the pixel of each mark. Turn pixels into points with `view.points {view, pixels}`. The nose tip is the point nearest the camera on the middle line; the chin is the lowest forward point on the middle line; use the side pictures to settle doubts. A `null` point means the pixel was empty: move it onto the face.
3. **Check before building.** `recipes.check_marks {recipe: "face_layout", marks}`. Fix every warning or say it to the person. Common ones: right and left swapped, a mark off the surface, mouth too wide for the eyes, marks in the wrong top-to-bottom order (bridge, eyes, nose tip, mouth, chin).
4. **See your dots.** `view.pictures {of: "original", toward: "front", marks}` draws one coloured dot per mark; the reply says which colour is which. Check each dot is on the right feature. Fix and repeat step 3.
5. **Window open (the person is watching).** `recipes.show {recipe: "face_layout", marks}` opens the live preview with the marks placed. Say in one line what you placed and ask the person to drag anything that is off. Read their corrections with `recipes.live`. To nudge on request ("the left eye a bit lower"), use `recipes.move {mark, to: [x, y, z]}`. Applying is the person's call: they press Enter, or tell you, and then you run `recipes.close {keep: true}`. `recipes.close {keep: false}` throws it away.
6. **Headless (no window).** `recipes.show` answers `NEEDS_WINDOW`. Use `recipes.preview {recipe, marks}`: read `would_keep`, `faces`, `per100`, `look_change_pct`, `problem`. Note `step`, then `recipes.apply {recipe, marks}`, then `view.pictures {of: "result", wire: true}` from the front and both sides. If the person or the checks say no, `history.undo`.
7. **After.** Run the checks in `curiomesh-check-result` (rules F1 to F5). A refusal goes through `curiomesh-read-refusals`.

## Again and keep going

`recipes.again` rebuilds from the kept marks on the result as it is now. `recipes.apply {keep_going: true}` widens the join and tries several joins. Use them while the numbers improve. `recipes.kept` shows what is stored; Auto Fix places kept marks again when its `marks` group is ticked.

## Rules

- Never raise Most Detail Loss without asking the person.
- Refused twice on a bearded or rough head: stop and use Rings Round on each eye and the mouth.
- Quads only matters on a face that deforms (rule F5). A statue or carved face is judged by pictures and the look change.
