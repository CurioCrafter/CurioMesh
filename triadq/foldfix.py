# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""Fix Folds, the Tidy Tool: folded and crossing faces found, their corners moved back onto your original, spot by
spot (`repair.fix_folds_steps`). A spot that does not get better is left as it was. No faces are added or removed.

Plain local untangling, written for CurioMesh (Freitag and Plassmann 2000, "Local optimization-based simplicial mesh
untangling and improvement").
"""

from __future__ import annotations

import numpy as np

from . import repair
from .trial import Base, Candidate, Spot, Trial

NEEDS_SOURCE = "Fix Folds needs your original mesh to check against. Pick it under Source."
NOTHING_HERE = "No folded or crossing faces here."


def _near(base: Base):
    def near(_part, where):
        where = np.asarray(where, dtype=np.float64).reshape(-1, 3)
        return np.asarray(base.project(where), dtype=np.float64).reshape(-1, 3), np.asarray(base.facing(where), dtype=np.float64).reshape(-1, 3)

    return near


def _piece(base: Base) -> np.ndarray:
    piece = base.labels.get("piece")
    return np.asarray(piece, dtype=np.int64) if piece is not None and len(piece) == len(base.faces) else np.zeros(len(base.faces), np.int64)


def _found(base: Base, co):
    """Generator, yielding its progress: the bad faces of (co, base.faces), only those in Work On marked: `checks.defects` against your original when the
    preview passed it on (`facing.source`), else `repair.fold_check`."""
    source = getattr(base.facing, "source", None)
    if source is not None:  # the checks Auto uses: crossings and knife edges your original has itself are not counted
        from .checks import defect_steps

        work = defect_steps(co, base.faces, *source)
        while True:
            try:
                next(work)
            except StopIteration as done:
                found = done.value
                break
            yield 0.5
    else:
        found = repair.fold_check(co, base.faces, _piece(base), _near(base))
    for k in ("inward", "folded_over", "crossing", "bent"):
        setattr(found, k, getattr(found, k) & base.scope)
    keep = base.scope[found.pairs[:, 0]] & base.scope[found.pairs[:, 1]] if len(found.pairs) else np.zeros(0, bool)
    found.pairs = found.pairs[keep]
    return found


def _stay(base: Base) -> np.ndarray:
    """Corners Fix Folds leaves where they are: open borders, the mirror plane and the edge of Work On. Not hard edges,
    as Base.stay holds them: a fold is a sharp edge, so that hold would keep every folded corner where it is."""
    if "foldfix_stay" not in base.cache:
        from .organize import half_edges, on_mirror, pinned

        half = half_edges(base.faces)
        held = pinned(base.co, base.faces, sharp_deg=180.0, plane=base.mirror, half=half)
        fid, corner, _next = half
        used = np.zeros(len(base.co), bool)
        used[corner[base.scope[fid]]] = True
        held[corner[~base.scope[fid]]] = True
        if base.mirror is not None:
            held |= on_mirror(base.co, *base.mirror)
        base.cache["foldfix_stay"] = held | ~used
    return base.cache["foldfix_stay"]


def change_words(key: str, before, after) -> tuple[str, int]:
    """The card line for one kind: only the faces Fix Folds fixed or made, so faces that were already like that (where
    your original folds or passes through itself, or a spot left as it was) are not counted."""
    fixed, made = int((before & ~after).sum()), int((after & ~before).sum())
    words = f"{key} faces: {fixed} fixed" + (f", {made} new" if made else "")
    return words[0].upper() + words[1:], 1 if fixed > made else -1 if made > fixed else 0


def _middle(co, faces, ids) -> np.ndarray:
    return np.asarray([co[list(faces[f])].mean(axis=0) for f in ids]).mean(axis=0)


class FixFolds(Trial):
    name = "Fix Folds"
    group = "CLEANUP"
    handles = ()
    defaults = {"keep_going": False}
    blendable = False
    guards_look = True  # Most Detail Loss decides
    stay_open = True
    layers = ("scope", "ghost", "wash", "arrows", "held", "found")
    stages = ("folded", "crossing", "look")
    kinds = (("folded", "spot of folded faces", "spots of folded faces"), ("crossing", "spot of crossing faces", "spots of crossing faces"))
    own = "bad"
    least = 0.5  # one bad face fewer counts

    def check(self, base: Base) -> str:
        if base.project is None or base.facing is None:
            return NEEDS_SOURCE
        return ""

    def spots(self, base: Base):
        """One Spot per group of bad faces, with the faces round their corners; groups whose faces touch are one."""
        if self.check(base) or not len(base.faces) or not base.scope.any():
            return []
        found = yield from _found(base, base.co)
        yield 0.5
        bad = found.inward | found.folded_over | found.crossing
        groups = repair.fold_spots(base.faces, bad, found.pairs)
        users: dict[int, list[int]] = {}
        for f, face in enumerate(base.faces):
            for v in face:
                users.setdefault(v, []).append(f)
        regions = [sorted({g for f in group for v in base.faces[f] for g in users[v]}) for group in groups]
        joined = repair.fold_spots(base.faces, np.isin(np.arange(len(base.faces)), [f for r in regions for f in r]), np.zeros((0, 2), np.int64))  # regions sharing a corner are one spot
        out = []
        for region in joined:
            ids = np.asarray(region, dtype=np.int64)
            kind = "folded" if (found.folded_over[ids] | found.inward[ids]).any() else "crossing"
            sp = Spot(kind, ids, _middle(base.co, base.faces, region), 0.0)
            sp.bad = self.own_number(base, base.co, base.faces, sp)
            out.append(sp)
        return out

    def own_number(self, base, co, faces, spot) -> float:
        """Bad faces in the spot: turned in, folded over a neighbour, a bent quad or crossing another face of the spot."""
        ids = np.asarray(spot.faces, dtype=np.int64).tolist()
        mesh = repair._Spots(np.asarray(co, dtype=np.float64), [tuple(f) for f in faces], _piece(base), _near(base), True)
        return float(mesh.bad(ids)[0].sum())

    def run(self, base: Base, settings: dict, rough: bool = False):
        settings = dict(self.defaults, **settings)
        refusal = self.check(base)
        if refusal:
            return Candidate(None, refusal=refusal)
        co = base.co.copy()
        first = found = yield from _found(base, co)
        if not (found.inward | found.folded_over | found.crossing).any():
            return Candidate(None, refusal=NOTHING_HERE)
        piece, near, seen = _piece(base), _near(base), []
        while True:  # Keep going: pass after pass until a pass keeps no spot
            work = repair.fix_folds_steps(co, base.faces, piece, found, near, check=lambda p: _found(base, p), stay=_stay(base))
            while True:
                try:
                    yield 0.99 * next(work)
                except StopIteration as done:
                    co, report = done.value
                    break
            seen += [r["at"] for r in report["spots"]]
            if not settings.get("keep_going") or rough or not report["kept"]:
                break
            found = yield from _found(base, co)
            if not (found.inward | found.folded_over | found.crossing).any():
                break
        last = yield from _found(base, co)
        left = [r for r in report["spots"] if not r["kept"]]  # the last pass: what is still as it was
        cand = Candidate(co, exact=not rough, held=[(np.asarray(r["at"]), f"left as it was ({r['why']})") for r in left])
        cand.found = np.asarray(seen, dtype=np.float64).reshape(-1, 3)
        for key, mask in (("folded", "folded_over"), ("crossing", "crossing")):
            cand.numbers[key] = change_words(key, getattr(first, mask), getattr(last, mask))
        left = len(left)
        if settings.get("keep_going") and not rough:
            cand.note = f"Fix Folds stopped: the last pass fixed nothing more. {left} spot{'s are' if left != 1 else ' is'} left; Fix Bad Spots can remake those parts." if left else ""
        else:
            cand.note = f"{left} spot{'s' if left != 1 else ''} left as they were" if left else ""
        return cand
