# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Recipes: a known layout of quads built on one region of the result from a few marks, joined into the rest.

Three recipes, each a Look First tool (`triadq.trial.Trial`), with the marks as its picks:

    FaceLayout   7 marks (eye centres, nose tip, mouth corners, chin, bridge): the stored face layout
                 (`faceskeleton` + `patchfill`), rings round the eyes and the mouth.
    RingStack    two ends of a limb, handle or column: a ring stack between the two plane cuts there (`ringfamily`
                 tube mode), every ring closed, one side count.
    RingsRound   a centre and how far the rings reach: nested rings round it (`ringfamily`), the middle closed with a
                 small grid.

The new quads go into the result with `facejoin.meet`: the faces round them (Blend Width rings) are built again from your
original up to the new quads' border. Nothing changes until Apply. A region
whose new quads fold, pass through other faces, or (in the preview) change the look after baking by more than Most
Detail Loss stays as it is, and the card says why.

Marks are corner numbers of the result while you click them, and points on your original mesh once kept (setting
`marks`, a JSON object), so Again opens on the same marks after the result has changed. Plain NumPy; no bpy.
"""

from __future__ import annotations

import gc
import json
import math
import threading
import time

import numpy as np

from . import facejoin, faceskeleton as FS, patchfill, ringfamily as RF, tasks
from . import trial as T

FACE_MARKS = ("eye_R", "eye_L", "nose_tip", "mouth_R", "mouth_L", "chin", "bridge")
FACE_QUADS = 2000  # Face Layout's default face: smaller faces lowered whole-bust Loop Quality (15.7 vs 16.0), 2,000 raised it (19.6)
CHART_RADIUS = 2.4  # eye distances round the nose tip: the face's flat chart (the bench's value for human heads)
NEAR_FACE = 1.5  # eye distances round the nose tip: where the result's own face size is read


def _source(base: T.Base):
    src = base.pick.get("source")
    if src is None:
        return None, None
    co, tris = src
    return np.asarray(co, dtype=np.float64), np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def _areas(co, faces) -> np.ndarray:
    return np.asarray([0.5 * np.linalg.norm(np.cross(co[list(f)], np.roll(co[list(f)], -1, axis=0)).sum(axis=0)) for f in faces])


def per100(co, faces) -> float:
    """Poles per 100 corners: corners where other than four edges meet (borders not counted), per hundred corners used."""
    from .patterns import Topology

    topo = Topology(np.asarray(co, dtype=np.float64), [tuple(f) for f in faces])
    used = int(topo.used.sum())
    return 100.0 * float(topo.poles.sum()) / max(used, 1)


def _inside(points, poly) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    out = np.zeros(len(points), dtype=bool)
    px, py = poly[:, 0], poly[:, 1]
    j = len(poly) - 1
    for i in range(len(poly)):
        out ^= ((py[i] > y) != (py[j] > y)) & (x < (px[j] - px[i]) * (y - py[i]) / np.where(py[j] != py[i], py[j] - py[i], 1e-30) + px[i])
        j = i
    return out


# --------------------------------------------------------------------------- the three builders (patches)


def face_patch(src_co, src_tris, marks: dict, face_area: float, detail: float = 1.0, faces: int = 0):
    """(points, quads, info) of the stored face layout on the source, about as many quads in its frame as the result
    has there now times `detail` (or `faces` quads in its frame when given)."""
    pts = {k: np.asarray(v, dtype=np.float64) for k, v in marks.items()}
    ipd = float(np.linalg.norm(pts["eye_L"] - pts["eye_R"]))
    if ipd <= 0.0:
        raise ValueError("the two eye marks are on the same spot")
    centre = int(np.argmin(np.linalg.norm(src_co - pts["nose_tip"], axis=1)))
    chart = FS.Chart(src_co, src_tris, centre, CHART_RADIUS * ipd)
    placed = FS.Placed(FS.load_skeleton(), chart, pts)
    frame = np.vstack([placed.path(e) for e in placed.data["patches"]["frame"]["ring"][1]])
    real = chart.tris[: len(chart.tri_ids)]
    inside = _inside(chart.uv[real].mean(axis=1), frame)
    p = chart.points[real[inside]]
    area = float(0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum())
    budget = int(faces) if int(faces) > 0 else max(1, int(round(float(detail) * area / max(face_area, 1e-30))))
    counts, _h = FS.choose_counts(placed, budget)
    out = patchfill.build(placed, counts)
    rings = {"eye_L": int(counts["Ke"]), "eye_R": int(counts["Ke"]), "mouth": int(counts["Km"])}
    return np.asarray(out["co"], dtype=np.float64), [tuple(int(v) for v in f) for f in out["faces"]], {"rings": rings, "budget": budget, "counts": counts}


def ring_stack_patch(src_co, src_tris, a, b, edge: float, spokes: int = 0, rings: int = 0):
    """(points, quads, info) of a ring stack between the plane cuts through `a` and `b`, across the line a -> b."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length <= 0.0:
        raise ValueError("the two ends are on the same spot")
    n = axis / length
    ends = [RF.section(src_co, src_tris, a, n), RF.section(src_co, src_tris, b, n)]
    around = float(np.mean([np.linalg.norm(np.roll(e, -1, axis=0) - e, axis=1).sum() for e in ends]))
    spokes = int(spokes) or max(4, int(round(around / max(edge, 1e-30))))
    asked = int(rings)
    rings = asked or max(1, int(round(length / max(around / spokes, 1e-30))))
    fam = RF.build(src_co, src_tris, RF.Seed("curve", ends[0]), spokes, rings, growth=1.0, end=RF.Seed("curve", ends[1]))
    if fam.stop == "fold" and not asked:  # rings too far apart fold at a bend: closer rings, up to twice as many
        for more in range(rings + 1, 2 * rings + 1):
            tried = RF.build(src_co, src_tris, RF.Seed("curve", ends[0]), spokes, more, growth=1.0, end=RF.Seed("curve", ends[1]))
            if not tried.stop:
                fam, rings = tried, more
                break
    if fam.rings >= 2:  # end cuts again, each square to the stack's own axis at that end (a slanted cut pinches the end ring)
        grid = np.asarray(fam.points).reshape(fam.rings + 1, spokes, 3).mean(axis=1)
        ends2 = []
        for at, toward in ((0, 1), (len(grid) - 1, len(grid) - 2)):
            d = grid[toward] - grid[at] if at == 0 else grid[at] - grid[toward]
            try:
                ends2.append(RF.section(src_co, src_tris, a if at == 0 else b, d / max(float(np.linalg.norm(d)), 1e-30)))
            except ValueError:
                ends2 = []
                break
        if len(ends2) == 2:
            again = RF.build(src_co, src_tris, RF.Seed("curve", ends2[0]), spokes, int(fam.rings), growth=1.0, end=RF.Seed("curve", ends2[1]))
            if not again.stop:
                fam = again
    if fam.stop and fam.stop != "fold":
        raise ValueError({"split": "a ring fell apart (the part branches between the two ends)"}.get(fam.stop, "the rings could not reach the other end"))
    # "fold": the family stops before the first band that would fold; the rings built so far are used, and the card says so
    return fam.points, [tuple(int(v) for v in q) for q in fam.quads], {"spokes": spokes, "rings": int(fam.rings), "short": rings - int(fam.rings)}


def rings_round_patch(src_co, src_tris, centre, reach: float, edge: float, spokes: int = 0, rings: int = 0, project=None):
    """(points, quads, info) of nested rings round `centre` out to `reach` along the surface, the middle closed with a
    small grid (spokes a multiple of 4, so the grid's four sides match)."""
    centre = np.asarray(centre, dtype=np.float64)
    if reach <= 0.0:
        raise ValueError("the rings need some room round the centre")
    spokes = int(spokes) or max(8, 4 * int(round(2.0 * math.pi * reach / max(edge, 1e-30) / 4.0)))
    spokes = max(8, 4 * int(round(spokes / 4.0)))
    rings = int(rings) or max(1, int(round(reach / max(edge, 1e-30))))
    fam = RF.build(src_co, src_tris, RF.Seed("point", centre), spokes, rings, growth=1.2, reach=float(reach), project=project)
    if fam.stop:
        raise ValueError({"split": "a ring fell apart", "border": "the rings ran into an open edge", "surface": "the surface ends before the rings do", "fold": "the rings fold"}.get(fam.stop, "the rings could not be built"))
    pts = np.asarray(fam.points, dtype=np.float64)
    quads = [tuple(int(v) for v in q) for q in fam.quads]
    ring0 = [int(v) for v in fam.inner]
    uses = {(f[k], f[(k + 1) % 4]) for f in quads for k in range(4)}
    pts, cap = facejoin.cap_grid(pts, ring0, project)
    if (ring0[0], ring0[1]) in uses:  # the first band runs the ring one way: the cap must run it the other
        cap = [f[::-1] for f in cap]
    return pts, quads + cap, {"spokes": spokes, "rings": int(fam.rings)}


# --------------------------------------------------------------------------- the join and its guards

from .quadreduce import STRETCH_ASPECT  # noqa: E402  (a new quad this many times longer than it is wide is a stray strip)
STRETCH_OFF = 0.35  # or its middle this far off your original, in shares of its longest side: it bridges empty space


def stretch(co, faces, project=None):
    """(aspect, off) per quad: longest side over shortest, and how far its middle is from the source per longest side."""
    q = np.asarray(co, dtype=np.float64)[np.asarray(faces, dtype=np.int64).reshape(-1, 4)]
    sides = np.linalg.norm(np.roll(q, -1, axis=1) - q, axis=2)
    aspect = sides.max(axis=1) / np.maximum(sides.min(axis=1), 1e-30)
    if project is None or not len(q):
        return aspect, np.zeros(len(q))
    mid = q.mean(axis=1)
    return aspect, np.linalg.norm(project(mid) - mid, axis=1) / np.maximum(sides.max(axis=1), 1e-30)


def stretched_quads(co, faces, project=None, laid=None) -> int:
    """New quads that are stray strips or bridge empty space. Quads the join made (the strip, the step-down band) count
    when longer than `STRETCH_ASPECT` times their width or off the source by `STRETCH_OFF`; the recipe's own layout
    quads (`laid` True) only when off the source: a layout's thin rows (eyelids) are thin on purpose and lie on it."""
    if not len(faces):
        return 0
    aspect, off = stretch(co, faces, project)
    laid = np.zeros(len(faces), dtype=bool) if laid is None else np.asarray(laid, dtype=bool)
    return int((((aspect > STRETCH_ASPECT) & ~laid) | (off > STRETCH_OFF)).sum())


def _facing(base: T.Base, co, faces, fresh):
    """Per face, the way your original faces under it for the `fresh` (new) faces, zeros for the rest (they keep their
    parent's): a new quad's parent is only the nearest taken face by centre, and across an eyelid or an ear crease that
    coarse face can tilt past square to the fine quad that follows your original (Auto Fix read them as turned over)."""
    out = np.zeros((len(faces), 3))
    src_co, src_tris = _source(base)
    ids = np.flatnonzero(fresh)
    if src_co is None or not len(ids):
        return out
    co = np.asarray(co, dtype=np.float64)
    centres = np.asarray([co[list(faces[i])].mean(axis=0) for i in ids.tolist()])
    # the closest of your original's triangles round its nearest point (a point's averaged normal is wrong at a lip
    # corner, where it sits between both lips)
    owner = np.repeat(np.arange(len(src_tris)), 3)
    corner = src_tris.reshape(-1)
    order = np.argsort(corner, kind="stable")
    start = np.searchsorted(corner[order], np.arange(len(src_co) + 1))
    table = np.full((len(src_co), max(int(np.diff(start).max(initial=1)), 1)), -1, np.int64)
    table[corner[order], np.arange(len(corner)) - start[corner[order]]] = owner[order]
    near = table[RF._nearest_vertex(src_co, centres)]
    t = src_tris[np.maximum(near, 0)]
    _pts, d = RF._closest_on_triangles(centres, src_co[t[..., 0]], src_co[t[..., 1]], src_co[t[..., 2]])
    best = near[np.arange(len(ids)), np.where(near >= 0, d, np.inf).argmin(axis=1)]
    out[ids] = _under(src_co, src_tris, best, centres, np.asarray([_reach(co, faces[i]) for i in ids.tolist()]))
    return out


def _reach(co, face) -> float:
    p = co[list(face)]
    return 0.5 * float(np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1).max())


def _under(src_co, src_tris, start, centres, reach) -> np.ndarray:
    """Per query, the area-weighted normal of your original under it: the triangles joined to `start` (the closest one)
    across shared edges whose middles lie within `reach` of the query. One closest triangle is not the surface under a
    quad: on a bumpy scan a quad 0.2 of an edge off it over 37 triangles found the nearest few facing 115 degrees away
    while 91% of them faced its way (Auto Fix read it as turned over). Joined across edges only, so the far side of a
    thin wall (an ear, a lip) never counts."""
    tn = np.cross(src_co[src_tris[:, 1]] - src_co[src_tris[:, 0]], src_co[src_tris[:, 2]] - src_co[src_tris[:, 0]])
    mid = src_co[src_tris].mean(axis=1)
    # triangle neighbours across shared edges, as a CSR table
    side = np.sort(np.stack([src_tris, np.roll(src_tris, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(src_tris)), 3)
    key = side[:, 0] * len(src_co) + side[:, 1]
    order = np.argsort(key, kind="stable")
    k, o = key[order], owner[order]
    same = np.flatnonzero(k[1:] == k[:-1])  # neighbouring entries of one edge (an edge of 3+ triangles links each to the next)
    a, b = np.r_[o[same], o[same + 1]], np.r_[o[same + 1], o[same]]
    srt = np.argsort(a, kind="stable")
    a, b = a[srt], b[srt]
    first = np.searchsorted(a, np.arange(len(src_tris) + 1))
    start = np.asarray(start, dtype=np.int64)
    n = len(start)
    seen = np.arange(n) * len(src_tris) + start  # (query, triangle) pairs as one number
    q, t = np.arange(n), start
    while len(t):
        cnt = first[t + 1] - first[t]
        q = np.repeat(q, cnt)
        t = b[np.repeat(first[t] - np.cumsum(cnt) + cnt, cnt) + np.arange(int(cnt.sum()))]
        near = np.linalg.norm(mid[t] - centres[q], axis=1) <= reach[q]
        pair = np.unique(q[near] * len(src_tris) + t[near])
        pair = pair[~np.isin(pair, seen)]
        seen = np.r_[seen, pair]
        q, t = pair // len(src_tris), pair % len(src_tris)
    out = np.zeros((n, 3))
    np.add.at(out, seen // len(src_tris), tn[seen % len(src_tris)])
    flat = ~out.any(axis=1)  # nothing but cancelling triangles: the closest one decides, as before
    out[flat] = tn[start[flat]]
    return out


def _guarded(base: T.Base, j):
    """(Candidate or None, how many new faces the guards refuse, why) for one meet: folded or crossing new faces, or new
    quads stretched far off your original, refuse."""
    from . import checks

    if j.why:
        return None, math.inf, j.why
    fresh = j.patch | j.seam
    new = np.flatnonzero(fresh)
    folded = int(checks.folded_quads(j.co, [j.faces[i] for i in new.tolist()]).sum())
    if folded and base.project is not None:  # slide the free corners of folded quads along their mesh lines (headlayout's fix)
        from .headlayout import slide3d

        quads = np.asarray(j.faces, dtype=np.int64)
        movable = np.ones(len(j.co), dtype=bool)
        movable[quads[~fresh].ravel()] = False  # the result's own corners stay
        movable[quads[j.laid].ravel()] = False  # and the recipe's, as built
        j.co = slide3d(j.co, quads, movable, lambda _ids, p: base.project(p))
        folded = int(checks.folded_quads(j.co, [j.faces[i] for i in new.tolist()]).sum())
    try:
        pairs = checks.crossing_pairs(j.co, j.faces)
    except ImportError:  # no native core and no Blender: the crossing check cannot run here
        pairs = np.zeros((0, 2), dtype=np.int64)
    crossing = int((fresh[pairs[:, 0]] | fresh[pairs[:, 1]]).sum()) if len(pairs) else 0
    # long quads: none touching the new quads' border; elsewhere in the collar Keep Detail's own re-made quads may be
    # as often long as the result's were in the faces they take the place of, no more (the plan's owner decision 2)
    faces_new = [j.faces[i] for i in new.tolist()]
    aspect, off = stretch(j.co, faces_new, base.project)
    patch_pts = {j.co[v].tobytes() for k in np.flatnonzero(j.patch).tolist() for v in j.faces[k]}
    edge_of_patch = np.asarray([j.patch[i] or any(j.co[v].tobytes() in patch_pts for v in j.faces[i]) for i in new.tolist()], dtype=bool)
    long_ = (aspect > STRETCH_ASPECT) & ~j.laid[new]
    taken = [base.faces[i] for i in np.flatnonzero(j.taken).tolist() if len(base.faces[i]) == 4]
    share = float((stretch(base.co, taken)[0] > STRETCH_ASPECT).mean()) if taken else 0.0
    collar = ~edge_of_patch & ~j.laid[new]
    allowed = int(math.floor(share * int(collar.sum())))
    j.long_allowed, j.long_used = allowed, int((long_ & collar & (off <= STRETCH_OFF)).sum())  # for the best-of choice
    stretched = int((off > STRETCH_OFF).sum()) + int((long_ & edge_of_patch).sum()) + max(0, int((long_ & collar & (off <= STRETCH_OFF)).sum()) - allowed)
    if folded:
        return None, folded + crossing + stretched, f"{folded} of the new quads would fold."
    if crossing:
        return None, crossing + stretched, f"The new quads would pass through {crossing} other face{'s' if crossing != 1 else ''}."
    if stretched:
        return None, stretched, f"{stretched} of the new quads would be stretched far off your original mesh."
    cand = T.Candidate(j.co, faces=j.faces, parent=j.parent)
    cand.facing = _facing(base, j.co, j.faces, fresh)
    cand.region = j.laid  # per face: one of the recipe's own quads (not the band, the collar or the result kept)
    return cand, 0, ""


SIZE_STEP = 0.1  # the collar sizes best-of tries: its own size times 1, 0.9, 1.1, 0.8, 1.2, ... (plan v10 W1)


def _sizes(prep, first: float = 0.0):
    """(factor, faces wanted) for the collar sizes to try, `first` (a size remembered for Again) before them. Each side
    ends by itself: below at the collar's locked point count, above at the cut's own triangle count."""
    seen = set()
    if first > 0.0:
        n = prep.wanted if first == 1.0 else int(round(2 * prep.collar * first))  # the loop's own mapping, so Again rebuilds the kept join
        seen.add(n)
        yield first, n
    if prep.wanted not in seen:
        seen.add(prep.wanted)
        yield 1.0, prep.wanted
    down = up = True
    k = 1
    while down or up:
        for sign in (-1, 1):
            if not (down if sign < 0 else up):
                continue
            f = round(1.0 + sign * SIZE_STEP * k, 6)
            n = int(round(2 * prep.collar * f))
            if sign < 0 and (f <= 0.0 or n < prep.locked):
                down = False
            elif sign > 0 and n > prep.triangles:
                up = False
            elif n not in seen:
                seen.add(n)
                yield f, n
        k += 1


def _margin(j) -> bool:
    """Kept with room to spare: at least one long quad fewer than allowed, or none at all (none at the border: that
    refuses). A join with no long quad cannot do better, even where none are allowed."""
    used = getattr(j, "long_used", 0)
    return used == 0 or used <= getattr(j, "long_allowed", 0) - 1


def joined(base: T.Base, patch_co, patch_faces, blend: int = 1, keep_going: bool = False, first=None, stopped=lambda: False):
    """(Candidate or None, Joined, Blend Width used) of the patch put into the result with `facejoin.prepare/finish`,
    guarded: `sweep` run to its end without pauses."""
    return T.finish(sweep(base, patch_co, patch_faces, blend, keep_going, first, stopped))


def short_words(refused, why: str) -> str:
    """The card's few words for a refusal while Keep going looks on: "4 crossing faces"."""
    if refused == math.inf or not why:
        return "the join would not build"
    n = int(refused)
    kind = "folded quad" if "fold" in why else "crossing face" if "pass through" in why else "stretched quad"
    return f"{n} {kind}{'s' if n != 1 else ''}"


def sweep(base: T.Base, patch_co, patch_faces, blend: int = 1, keep_going: bool = False, first=None, stopped=lambda: False,
          pause=lambda: False, ctl=None):
    """Generator returning (Candidate or None, Joined, Blend Width used) of the patch put into the result with
    `facejoin.prepare/finish`, guarded. The join is a draw (a tiny mark move can flip it), so with `keep_going` each
    Blend Width tries several collar sizes from one `prepare` (`_sizes`) and stops at the first join kept with margin
    (`_margin`); when the sizes run out the best kept one wins (fewest long quads over allowed; ties to the earlier
    size). None kept: one ring of collar wider, past every build failure (it never counts as the best), and past a
    guard refusal while the refused count falls. It stops on a refusal no width can change (the cut grew over most of
    the result, among others) or when a wider collar takes no more faces; then the best guard refusal seen is returned.
    Once a join has built, two wider widths in a row that fail to build for the same reason are no gain: it stops there
    and says so (`Joined.unbuilt`). Without `keep_going` only the collar's own size is tried (the quick preview).
    `first` (Blend Width, size) is tried before anything else: what Again rebuilds. `stopped()` is read between tries
    and ends the sweep with the best so far. `pause()` is read there too (the Join Time ran out): with a kept join in
    hand the best kept so far wins; with only refusals the sweep yields, and the next `next()` goes on from that very
    try (Keep going, nothing tried again). `ctl` (a dict) gets "tries" and "best" ((refused, why) of the fewest refused
    so far) after every try, for the card. No number of tries is capped. `Joined.tries` and `Joined.size` say how many
    joins were tried and which size won."""
    src_co, src_tris = _source(base)
    blend = start = max(int(blend), 0)
    best = None
    taken_before = -1
    failed: list = []  # the build failures since the last join that built: (Blend Width, why)
    tries = 0
    ctl = {} if ctl is None else ctl

    def told(refused, why):
        nonlocal tries
        tries += 1
        ctl["tries"] = ctl.get("tries", 0) + 1  # every try of this run, over both sweeps
        if refused and (ctl.get("best") is None or refused < ctl["best"][0]):
            ctl["best"] = (refused, why)

    def one(width, first_size=0.0, single=False):
        """(Candidate or None, Joined, refused) of the best try at this width; returns early on a join kept with margin."""
        prep = facejoin.prepare(base.co, base.faces, patch_co, patch_faces, src_co, src_tris, base.project, width)
        if isinstance(prep, facejoin.Joined):
            cand, refused, why = _guarded(base, prep)
            prep.why = why
            told(refused, why)
            return cand, prep, refused
        kept = refused_best = None
        for size, wanted in _sizes(prep, first_size):
            if (kept or refused_best) and stopped():
                break
            if kept is not None and pause():  # out of time with a kept join in hand: the best kept so far wins
                ctl["timed"] = True
                break
            if refused_best is not None and pause():
                yield  # paused: resumed from this size
            j = facejoin.finish(prep, wanted)
            j.size, j.width = size, width
            cand, refused, why = _guarded(base, j)
            told(refused, why)
            if cand is not None:
                if _margin(j) or not keep_going or single:
                    return cand, j, 0
                score = j.long_used - j.long_allowed
                if kept is None or score < kept[0]:
                    kept = (score, cand, j)
            else:
                j.why = why
                if refused_best is None or refused < refused_best[0]:
                    refused_best = (refused, j)
            if not keep_going or single:
                break
        if kept is not None:
            return kept[1], kept[2], 0
        return None, refused_best[1], refused_best[0]

    def done(cand, j, width):
        j.tried, j.tries = (start, width), tries
        return cand, j, width

    if first is not None and int(first[0]) >= 0:  # Again: the pair that was kept, before anything else
        cand, j, _r = yield from one(int(first[0]), float(first[1]), single=True)  # the same join, kept or not
        if cand is not None:
            return done(cand, j, int(first[0]))
    while True:
        cand, j, refused = yield from one(blend)
        if cand is not None:
            return done(cand, j, blend)
        taken = -1 if j.taken is None else int(j.taken.sum())
        if j.final or not keep_going or stopped() or taken <= taken_before or (j.taken is not None and j.taken.all()):
            break
        if refused < math.inf:  # a guard refusal: go on only while it refuses fewer than the best so far
            if best is not None and refused >= best[0]:
                break
            best = (refused, j, blend)
            failed = []
        else:
            failed.append((blend, j.why))
            if best is not None and len(failed) >= 2 and failed[-1][1] == failed[-2][1]:  # wider only fails the same way
                best[1].unbuilt = (failed[0][0], blend)
                break
        taken_before = taken
        blend += 1
        if pause():
            yield  # paused before the next width: resumed there
    if best is None:
        return done(None, j, blend)
    best[1].tried, best[1].tries = (start, blend), tries
    return None, best[1], best[2]


JOIN_SECONDS = 600.0  # Join Time: how long Keep going looks for a join before it shows the best so far (the marble bust's whole run takes about 6.5 min here)


def progress_words(ctl: dict) -> str:
    """"tried 37 joins, best so far: 4 crossing faces" while Keep going looks, "" before the first try."""
    n = int(ctl.get("tries", 0))
    if not n:
        return ""
    best = ctl.get("best")
    return f"tried {n} join{'s' if n != 1 else ''}" + (f", best so far: {short_words(*best)}" if best is not None else "")


def paused_words(ctl: dict, seconds: float) -> str:
    """The card when the Join Time ran out with nothing kept: what it found, and how to go on."""
    spent = f"{seconds / 60.0:g} min" if seconds >= 60.0 else f"{seconds:g} s"
    best = ctl.get("best")
    found = f"; best so far: {short_words(*best)}" if best is not None else ""
    n = int(ctl.get("tries", 0))
    return f"Join Time ({spent}) ran out after {n} join{'s' if n != 1 else ''}{found}. Click Keep going to go on from there."


def _widths(j) -> str:
    """" (Blend Width 1 to 4 tried)." when Keep going tried more than one width, else ""."""
    tried = getattr(j, "tried", ())
    unbuilt = getattr(j, "unbuilt", ())
    if len(unbuilt) == 2:
        return (f" (Blend Width {tried[0]} to {tried[1]} tried; {unbuilt[0]} to {unbuilt[1]} would not build, so Keep going stopped. "
                f"Set Blend Width to {unbuilt[1] + 1} with Keep going to look further.)")
    return f" (Blend Width {tried[0]} to {tried[1]} tried)." if len(tried) == 2 and tried[1] > tried[0] else ""


# --------------------------------------------------------------------------- the tools


class Recipe(T.Trial):
    """What the three recipes share: marks as picks that can be moved, the join, the guards and the card."""

    group = "LOOPS"
    handles: tuple = ()
    blendable = False
    changes_faces = True
    auto = True  # Auto Fix places it again where your marks were kept (`spots`); with no marks kept it finds nothing
    says_why = True  # Auto Fix's readout shows the recipe's own refusal words
    once = True  # Auto Fix's first round only: placed again on its own result it would only rebuild like with like
    kinds = (("marks", "part from your kept marks", "parts from your kept marks"),)
    own = "per100"  # poles per 100 corners, the card's number: a recipe adds faces on purpose
    least = 0.05  # the card's own step for poles per 100 (`per100`'s sign)
    moves_picks = True  # a placed mark can be dragged to a new spot; moving one keeps the others
    guards_look = True  # Most Detail Loss decides, judged after baking
    baked_look = True
    layers = ("scope", "ghost", "poles", "held", "found")
    stages = ("faces", "per100", "look")
    mark_words: dict = {}
    defaults = {"marks": "", "blend": 1, "keep_going": False, "join_seconds": JOIN_SECONDS}
    toggles = (("keep_going", "Keep going"),)

    @staticmethod
    def _given(settings) -> dict:
        try:
            given = json.loads(settings.get("marks") or "{}")
        except (TypeError, ValueError):
            return {}
        return given if isinstance(given, dict) else {}

    def waiting(self, settings: dict) -> str:
        given = self._given(settings)
        return next((k for k in self.picks if int(settings.get(k, -1)) < 0 and k not in given), "")

    def mark_points(self, base: T.Base, settings: dict) -> dict:
        """Name -> point (object space) of every mark placed: a clicked corner wins over a kept point."""
        given = self._given(settings)
        out = {}
        for k in self.picks:
            v = int(settings.get(k, -1))
            if 0 <= v < len(base.co):
                out[k] = np.asarray(base.co[v], dtype=np.float64)
            elif k in given:
                out[k] = np.asarray(given[k], dtype=np.float64).reshape(3)
        return out

    def on_source(self, base: T.Base, settings: dict) -> dict:
        marks = self.mark_points(base, settings)
        if base.project is None or not marks:
            return marks
        # only clicked marks (corners of the result) are put on your original: kept ones are points on it already,
        # and projecting them again moves them in the last digit, so Again would build a different stack
        keys = [k for k in marks if 0 <= int(settings.get(k, -1)) < len(base.co)]
        if not keys:
            return marks
        done = base.project(np.asarray([marks[k] for k in keys]))
        return dict(marks, **{k: np.asarray(p, dtype=np.float64) for k, p in zip(keys, done)})

    def _key(self, base: T.Base, settings: dict) -> str:
        """What a run's join choice belongs to: the marks on your original and every setting but the choice itself."""
        marks = {k: [float(x) for x in p] for k, p in self.on_source(base, settings).items()}
        rest = {k: v for k, v in settings.items() if k not in self.picks and k not in ("marks", "join_blend", "join_size", "join_seconds", "source")}
        return json.dumps([marks, rest, len(base.faces)], sort_keys=True, default=str)

    def kept_settings(self, base: T.Base, settings: dict) -> dict:
        """The settings to remember after Apply: the marks as points (the corners they were clicked on are gone), and
        the Blend Width and collar size the kept join used, so Again builds the same join first."""
        out = {k: v for k, v in settings.items() if k not in self.picks}
        out["marks"] = json.dumps({k: [float(x) for x in p] for k, p in self.on_source(base, settings).items()})
        chosen = getattr(self, "_chosen", None)
        if chosen is not None and chosen[0] == self._key(base, settings):
            out["join_blend"], out["join_size"] = chosen[1]
        return out

    def spots(self, base: T.Base):
        """One spot when this recipe's marks were kept (`base.pick["recipes"]`: {name: kept settings}, from Apply), else
        none. The spot is the whole result (the recipe finds its own region from the marks) and its pick is the kept
        settings plus your original, so Auto Fix runs the same `run` the button runs, Again's kept join first."""
        kept = dict((base.pick.get("recipes") or {}).get(self.name) or {})
        src = base.pick.get("source")
        given = self._given(kept)
        if src is None or not len(base.faces) or any(k not in given for k in self.picks):
            return []
        yield 1.0
        at = np.mean([np.asarray(given[k], dtype=np.float64).reshape(3) for k in self.picks], axis=0)
        return [T.Spot("marks", np.arange(len(base.faces)), at, per100(base.co, base.faces), dict(kept, source=src))]

    def own_number(self, base: T.Base, co, faces, spot) -> float:
        return per100(co, [faces[i] for i in np.asarray(spot.faces, dtype=np.int64).tolist()])

    def pick_at(self, base: T.Base, settings: dict, kind: str, face: int, point) -> int:
        corners = list(base.faces[face])
        return int(corners[int(np.argmin(np.linalg.norm(base.co[corners] - np.asarray(point), axis=1)))])

    def check(self, base: T.Base) -> str:
        if not len(base.faces):
            return "The result has no faces to build on."
        if base.pick.get("source") is None:
            return "Your original mesh is not there, so the new quads have nothing to lie on."
        return ""

    def patch(self, src_co, src_tris, marks: dict, base: T.Base, settings: dict):
        raise NotImplementedError

    def run(self, base: T.Base, settings: dict, rough: bool = False):
        src_co, src_tris = _source(base)
        marks = self.on_source(base, settings)
        missing = [k for k in self.picks if k not in marks]
        if missing:
            return T.Candidate(None, refusal=f"Place the {self.mark_words.get(missing[0], missing[0])} mark first.")
        yield 0.05

        key = self._key(base, settings)
        going = bool(settings.get("keep_going", False)) and not rough
        held, self._paused = getattr(self, "_paused", None), None
        if held is not None and held[0] == key and going:  # Keep going after the Join Time ran out: on from that try
            steps, ctl = held[1], held[2]
        else:
            ctl = {}
            steps = self._steps(base, settings, src_co, src_tris, marks, going, ctl)
        halt = ctl["halt"] = threading.Event()  # Stop (the preview closed): no more tries after the one running
        seconds = float(settings.get("join_seconds", JOIN_SECONDS))
        ctl["until"] = time.perf_counter() + seconds if seconds > 0.0 else math.inf

        def work():
            # the collector, run on this thread over the join's many small lists, holds the interpreter for 100 to
            # 340 ms at a time and Blender's own thread waits: it is paused while this runs (back as it was after)
            was = gc.isenabled()
            gc.disable()
            try:
                next(steps)
                return None  # paused: the Join Time ran out
            except StopIteration as done:
                return done.value
            finally:
                if was:
                    gc.enable()

        task = tasks.run(work, "CurioMeshRecipe")
        try:
            while True:
                try:
                    next(task)
                except StopIteration as done:
                    out = done.value
                    break
                yield progress_words(ctl) or 0.1  # the card's title moves with the tries
        finally:
            halt.set()
        if out is None:
            self._paused = (key, steps, ctl)
            self.last_join = None
            return T.Candidate(None, refusal=paused_words(ctl, seconds))
        cand, j, info, err = out
        self.last_join = None if j is None else {  # the guards' numbers, read only by the agent commands (agentops_recipes)
            "long_used": getattr(j, "long_used", None), "long_allowed": getattr(j, "long_allowed", None), "tries": int(getattr(j, "tries", 1)),
            "blend": int((info or {}).get("blend", settings.get("blend", 1))), "size": float(getattr(j, "size", 1.0)), "why": str(getattr(j, "why", "") or "")}
        if err:
            return T.Candidate(None, refusal=f"Kept as it was: {err}.")
        if cand is None:
            hint = "" if bool(settings.get("keep_going", False)) else " A wider Blend Width, or Keep going, builds more of the faces round it again."
            return T.Candidate(None, refusal=f"Kept as it was: {j.why}" + _widths(j) + hint)
        cand.exact = True
        before, after = per100(base.co, base.faces), per100(cand.co, cand.faces)
        cand.numbers["per100"] = (f"poles {before:.1f} -> {after:.1f} per 100", 1 if after < before - 0.05 else -1 if after > before + 0.05 else 0)
        cand.note = self.words(info)
        if int(info.get("blend", 1)) > int(settings.get("blend", 1)):
            cand.note += f"; Keep going widened Blend Width to {int(info['blend'])}"
        if getattr(j, "tries", 1) > 1:
            cand.note += f"  Keep going tried {j.tries} joins and kept the best."  # its own part of the card (translated)
        if ctl.get("timed"):
            cand.note += "  Join Time ran out, so it stopped looking for a better one."
        self._chosen = (self._key(base, settings), (int(info.get("blend", 1)), float(getattr(j, "size", 1.0))))
        cand.found = np.asarray(list(marks.values()), dtype=np.float64).reshape(-1, 3)
        yield 1.0
        return cand

    def _steps(self, base, settings, src_co, src_tris, marks, going, ctl):
        """Generator returning (Candidate or None, Joined, info, error): the patch, then `sweep`. It yields where the
        Join Time ran out, and goes on from there when it is pumped again (Keep going)."""
        first = (int(settings.get("join_blend", -1)), float(settings.get("join_size", 1.0)))  # Again: the kept join first
        try:
            co, faces, info = self.patch(src_co, src_tris, marks, base, settings)
        except ValueError as exc:
            return None, None, None, str(exc)

        def stopped():
            return ctl["halt"].is_set()

        def pause():
            return time.perf_counter() >= ctl["until"]

        blend = int(settings.get("blend", 1))
        cand, j, blend = yield from sweep(base, co, faces, blend, going, first, stopped, pause, ctl)
        info["blend"] = blend
        if cand is None and j.holes and "spokes" in info and not int(settings.get("spokes", 0)):
            # the strip folds (or its gap is odd) where the two loops have very different counts: once more with
            # as many sides as the cut in the result has points, so the strip is one quad per side
            again = self.sides_for([len(h) for h in j.holes])
            if again != info["spokes"]:
                try:
                    co, faces, info2 = self.patch(src_co, src_tris, marks, base, dict(settings, spokes=again))
                except ValueError:
                    return cand, j, info, ""
                cand2, j2, blend2 = yield from sweep(base, co, faces, blend, going, None, stopped, pause, ctl)
                if cand2 is not None:
                    info2["blend"] = blend2
                    return cand2, j2, info2, ""
        return cand, j, info, ""

    def goes_on(self, base: T.Base, settings: dict, key: str) -> bool:
        """True when a click on the lit Keep going chip should go on from where the Join Time ran out (not switch it off)."""
        held = getattr(self, "_paused", None)
        return key == "keep_going" and bool(settings.get("keep_going")) and held is not None and held[0] == self._key(base, settings)

    def words(self, info: dict) -> str:
        return ""

    def sides_for(self, holes: list) -> int:
        """Sides that match the cut's loops (same parity as each, so every gap closes with quads)."""
        n = int(round(sum(holes) / len(holes)))
        return n + (n % 2 != holes[0] % 2)


class FaceLayout(Recipe):
    name = "Face Layout"
    picks = FACE_MARKS
    mark_words = {"eye_R": "right eye", "eye_L": "left eye", "nose_tip": "nose tip", "mouth_R": "right mouth corner", "mouth_L": "left mouth corner", "chin": "chin", "bridge": "bridge of the nose"}
    asks = {
        "eye_R": "click the middle of the model's right eye (on your left as it faces you)",
        "eye_L": "click the middle of the model's left eye",
        "nose_tip": "click the tip of the nose",
        "mouth_R": "click the model's right mouth corner",
        "mouth_L": "click the model's left mouth corner",
        "chin": "click the front of the chin",
        "bridge": "click the bridge of the nose, between the brows",
    }
    defaults = {"marks": "", "detail": 1.0, "faces": FACE_QUADS, "blend": 1, "keep_going": False, "join_seconds": JOIN_SECONDS}

    def patch(self, src_co, src_tris, marks, base, settings):
        ipd = float(np.linalg.norm(marks["eye_L"] - marks["eye_R"]))
        centres = facejoin._centres(base.co, base.faces)
        near = np.linalg.norm(centres - marks["nose_tip"], axis=1) <= NEAR_FACE * ipd
        areas = _areas(base.co, [base.faces[i] for i in np.flatnonzero(near).tolist()] or base.faces)
        return face_patch(src_co, src_tris, marks, float(np.mean(areas)), float(settings.get("detail", 1.0)), int(settings.get("faces", 0)))

    def words(self, info):
        r = info["rings"]
        return f"{r['eye_L']} rings round each eye, {r['mouth']} round the mouth"


class RingStack(Recipe):
    name = "Ring Stack"
    picks = ("end_a", "end_b")
    mark_words = {"end_a": "first end", "end_b": "second end"}
    asks = {"end_a": "click one end of the limb, handle or column", "end_b": "click the other end"}
    defaults = {"marks": "", "spokes": 0, "rings": 0, "blend": 1, "keep_going": False, "join_seconds": JOIN_SECONDS}

    def patch(self, src_co, src_tris, marks, base, settings):
        return ring_stack_patch(src_co, src_tris, marks["end_a"], marks["end_b"], base.edge, int(settings.get("spokes", 0)), int(settings.get("rings", 0)))

    def words(self, info):
        short = int(info.get("short", 0))
        return f"{info['rings']} rings of {info['spokes']} sides" + (f"; stopped {short} ring{'s' if short != 1 else ''} short of the second end, where the next would fold" if short > 0 else "")


class RingsRound(Recipe):
    name = "Rings Round"
    picks = ("centre", "reach")
    mark_words = {"centre": "centre", "reach": "edge of the rings"}
    asks = {"centre": "click the middle of the eye, mouth or socket", "reach": "click where the rings should end"}
    defaults = {"marks": "", "spokes": 0, "rings": 0, "blend": 1, "keep_going": False, "join_seconds": JOIN_SECONDS}

    def patch(self, src_co, src_tris, marks, base, settings):
        reach = float(np.linalg.norm(marks["reach"] - marks["centre"]))
        return rings_round_patch(src_co, src_tris, marks["centre"], reach, base.edge, int(settings.get("spokes", 0)), int(settings.get("rings", 0)), base.project)

    def words(self, info):
        return f"{info['rings']} rings of {info['spokes']} sides"

    def sides_for(self, holes: list) -> int:
        return max(8, 4 * int(sum(holes) / len(holes) / 4.0))  # a multiple of 4 (the middle grid's four sides), not more than the cut has
