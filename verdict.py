# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""The one-line verdict over a result (green, amber or red) and the word for its Tidiness score. No bpy: unit tested."""

from __future__ import annotations

# First guesses, to tune on the bench set (DESIGN.md 2.8). Every threshold of the verdict lives here.
SERIOUS = ("inward", "folded_over", "crossing")  # bad-face kinds that break shading or a bake
GOOD_CHANGE = 1.2  # view change up to this many times the Detail asked is still "good"
CHECK_CHANGE = 2.0  # past this it is a real problem
CHECK_PER_1000 = 5.0  # serious bad faces per 1,000 faces: below is "check", above is a real problem
TIDY_BANDS = ((30.0, "rough"), (50.0, "machine-made"), (70.0, "like a quick hand retopo"), (90.0, "clean"))
HEAVIER = "This mesh is already light: the result has more faces than the original. Keep the original or lower Detail."
TIDY_TOP = "hand-made rows"


def tidiness_words(score: float) -> str:
    for limit, words in TIDY_BANDS:
        if score < limit:
            return words
    return TIDY_TOP


def serious_count(totals: dict | None) -> int:
    return int(sum(int((totals or {}).get(k, 0)) for k in SERIOUS))


def verdict(use: str, faces: int, loss: float, asked: float | None, serious: int, spots: int, source: int | None = None) -> tuple[str, str]:
    """(level, title): level is GOOD, CHECK or BAD. asked is the Detail asked for (None when a face count was asked);
    serious the serious bad faces, spots the places they sit in."""
    ratio = loss / asked if asked else 0.0
    rate = 1000.0 * serious / max(faces, 1)
    if rate > CHECK_PER_1000:
        return "BAD", f"{spots} spots with bad faces left" if spots != 1 else "1 spot with bad faces left"
    if ratio > CHECK_CHANGE:
        return "BAD", "Changed far more than asked"
    if source and faces > source:
        return "CHECK", HEAVIER
    if serious:
        return "CHECK", f"Check {spots} spots" if spots != 1 else "Check 1 spot"
    if ratio > GOOD_CHANGE:
        return "CHECK", "Changed a little more than asked"
    return "GOOD", f"Good for {use.lower()}" if use else "Good"


# ----- Ready or not: judged by what the asset is for (PLAN_V16_1_1 Step 4). First guesses, to be set from the owner's marks.
READY_CLASSES = {"scan": "a scan asset", "game_prop": "a game prop", "ai_export": "an AI export", "sculpt": "to sculpt on"}
SHADING_YES = 96.0  # % of the shading that must match the original for a clean "yes"
SHADING_NOT_YET = 90.0  # below this the shading is visibly changed
SCULPT_QUADS = 99.0  # % quads a sculpt base needs ("all quads")
SCULPT_POLES = 2.0  # poles per 100 faces: more is "check"
SCULPT_SPREAD = 0.6  # face-size spread (std / mean of face area): more is uneven rows, "check"


def ready(asset: str, n: dict) -> tuple[str, str, list[str]]:
    """(level, title, reasons) for an asset class: level is YES, CHECK or NOT_YET (the card shows a line with no verdict for an
    unknown class). n holds only numbers the add-on already has: faces, view_change_pct, asked (Detail asked, None when a face
    count was asked), serious_per_1000, spots (serious spots in view), has_uvs, has_normal_map, shading_share, hard_edges_kept,
    quad_share, poles_per_100, size_spread. A missing number cannot make a "yes": it says "Not measured" (check) instead."""
    if asset not in READY_CLASSES:
        return "CHECK", "Not judged: unknown kind of asset", []
    no, check = [], []  # no: "not yet" reasons, check: "check" reasons
    loss, asked, spots = n.get("view_change_pct"), n.get("asked"), int(n.get("spots") or 0)

    def need(key, label):  # a number the class is judged on
        if n.get(key) is None:
            check.append(f"Not measured: {label}")
        return n.get(key)

    if asset != "sculpt":  # sculpt bases are judged on the layout, not on keeping an outline
        if loss is None:
            check.append("Not measured: outline")
        else:
            ratio = loss / asked if asked else 0.0
            if ratio > CHECK_CHANGE:
                no.append("Outline changed far more than asked")
            elif ratio > GOOD_CHANGE:
                check.append("Outline changed a little more than asked")
    if asset in ("scan", "ai_export") and need("has_normal_map", "normal map") is False:
        no.append("No normal map")
    if asset in ("game_prop", "ai_export") and need("has_uvs", "UVs") is False:
        no.append("No UVs")
    if asset == "game_prop":
        sh = need("shading_share", "shading")
        if sh is not None and sh < SHADING_NOT_YET:
            no.append("Shading changed")
        elif sh is not None and sh < SHADING_YES:
            check.append("Shading a little changed")
        if need("hard_edges_kept", "hard edges") is False:
            check.append("Hard edges lost")
    rate = float(n.get("serious_per_1000") or 0.0)
    if asset == "scan" and spots:
        check.append(f"Check {spots} spots" if spots != 1 else "Check 1 spot")
    elif asset == "ai_export" and rate > CHECK_PER_1000:
        no.append("Too many bad faces")
    elif asset == "sculpt" and (rate > 0 or spots):
        no.append("Bad faces left")
    if asset == "sculpt":
        q, p, sp = need("quad_share", "quads"), need("poles_per_100", "poles"), need("size_spread", "face sizes")
        if q is not None and q < SCULPT_QUADS:
            no.append("Not all quads")
        if p is not None and p > SCULPT_POLES:
            check.append("Many poles")
        if sp is not None and sp > SCULPT_SPREAD:
            check.append("Uneven face sizes")
    what = f"Fit for {READY_CLASSES[asset]}" if asset != "sculpt" else "Fit to sculpt on"
    if no:
        return "NOT_YET", f"{what}: not yet. {no[0]}.", (no + check)[:2]
    if check:
        return "CHECK", f"{what}: check", check[:2]
    return "YES", f"{what}: yes", []


if __name__ == "__main__":
    assert verdict("Animation", 6000, 1.5, 1.5, 0, 0) == ("GOOD", "Good for animation")
    assert verdict("Game Asset", 1000, 1.0, 6.0, 2, 1)[0] == "CHECK"
    assert verdict("Game Asset", 1000, 1.0, 6.0, 20, 4)[0] == "BAD"
    assert verdict("Game Asset", 3000, 1.0, 6.0, 0, 0, 2500) == ("CHECK", HEAVIER)
    assert tidiness_words(56) == "like a quick hand retopo"
    print("ok")
