---
name: curiomesh-check-result
description: Use after any change to judge the result by camera pictures, the guards and artists' topology rules, before telling the user it is good.
---

# Check the result

Do not say "good" from one number. Look, measure, then report a short table.

## 1. Look

`view.pictures {of: "both", wire: true}` from `front`, `back`, `left`, `right`, and one more toward the worked region (`toward: [x, y, z]`). Compare original and result for lost shape. Say what you see in one line per picture.

## 2. Measure

- `result.numbers`: `faces`, `view_change_pct`, `most_detail_loss`, `verdict`.
- `result.measure` (whole result, then `{centre, radius}` at each worked spot): `quad_pct`, `poles_per_100`, `poles_by_edges`, `closed_rings`, `ring_sides`, `strips_shorter_than_4`, `loop_quality`, `long_quad_share`, `bad_faces`.
- `issues.list`: serious kinds (inward, crossing, folded, sunk).

## 3. Rules as checks

| Id | Rule | Check | Pass |
|---|---|---|---|
| F1 | Each eye and the mouth has its own closed rings | `result.measure` at the mark, radius half the eye distance | `closed_rings` 2 or more (animation 4 or more) |
| F2 | One side count on all rings of a feature, no pole on them | `ring_sides`, `poles_by_edges` | one value; none |
| F3 | No pole at a mouth corner or lid edge; face poles have at most 5 edges | `loops.poles` near the marks | 5 or fewer; none within one quad of a corner |
| F4 | Strips close as rings or run border to border, no 2 to 3 quad stubs | `strips_shorter_than_4`, `loops.strips {kind: "CLOSED"}` | 0 in the face |
| F5 | Quads only, on a face that deforms | `quad_pct` | 99 or more |
| G1 | Hand-made meshes carry about 2 to 5 poles per 100 corners (our own measure of CC0 base meshes) | `poles_per_100` | report it; lower is better; never a refusal |
| G2 | Even spacing, near-square quads | `loop_quality`, `long_quad_share` | not worse than before the change |
| G3 | The look changes no more than the person allows | `view_change_pct` against `most_detail_loss` | within |
| G4 | No folded, crossing, inward or sunk faces | `issues.list` totals | 0 serious |
| H1 | A loop on every hard crease | True Up Edges preview card | judged by pictures today; 1.1 adds a number |

F rules are for faces (the same ideas apply to other eyes, mouths and sockets). G rules are for every model. G2 and H1 are our own checks; no outside source is claimed for them.

## 4. Report

A table: rule, number, pass or fail. Then one line: keep, or `history.jump` back and why. If any F rule or G4 fails, say so first.

## Sources (public)

- Polycount wiki, "FaceTopology" (http://wiki.polycount.com/wiki/FaceTopology) and "Topology" (http://wiki.polycount.com/wiki/Topology): F1, F5.
- Julien Kaspar, Blender Studio, "Stylized Character Workflow", facial topology lessons on patches and poles, edge flow, landmarks, articulation (https://studio.blender.org/training/stylized-character-workflow/): F1 to F3.
- William Vaughan, "The Pushing Points Topology Workbook": F4.
