---
name: curiomesh-read-refusals
description: Use when a CurioMesh command answers REFUSED or a preview says would_keep false, to choose the next try.
---

# Read a refusal

A refusal changes nothing (`step` is the same). It is information. Never resend the same call. Never raise Most Detail Loss without asking the person.

Where to read the reason: a command error has `error.code`, `message`, `hint`, `details`. A preview (`recipes.preview`) has `would_keep` and `problem {code, reason, message}`.

## The ladder (each rung is one try; the ladder ends by itself)

| `problem.reason` | Do this, in this order |
|---|---|
| `marks` | A mark is missing or wrong. Place the missing mark (`details.missing` names it). Run `recipes.check_marks`. |
| `build` | The layout could not be built. Run `recipes.check_marks`. Move the mark with the largest warning. If the message names the frame or the border, lower Face Quads in `settings` or switch to Rings Round per feature. |
| `fold` or `cross` | `keep_going: true`. If still refused, Blend Width up by 1. If still refused, move `reach` in by 10 percent (Rings Round) or lower Face Quads (Face Layout). |
| `long` | `keep_going: true` (it tries several joins). Then Blend Width 2. Then stop. |
| `look` | Do not change the cap. Tell the person the change in percent and what cap would keep it. They decide. |
| `worse` or `no_better` | Leave it. The result was already better there. A recipe (`recipes.apply`, `again`, `close`) is still kept, as the button keeps it: the reply has `would_keep: false` and a `warning`. Tell the person the warning and offer `history.undo`. |

Face Layout refused twice on a bearded or rough head: use Rings Round on each eye and the mouth.

## Error codes (see `docs/AGENTS.md`)

`BUSY`: wait with `job.wait`. `NO_RESULT`: run `auto.start`. `BAD_ARGS`: `details` has the allowed values. `NEEDS_WINDOW`: use the headless route the hint gives. `NOT_READY`: the message says why. `INTERNAL`: a bug; tell the person and quote `details.trace`.

## When the ladder ends

Stop. Report in a few lines: what you tried, the numbers each time (`faces`, `look_change_pct`, `problem.message`), and what the person can decide (raise the cap, move a mark, leave the spot to Auto).
