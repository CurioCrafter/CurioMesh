# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Meshes that break things, made from a fixed seed: `cases(seed, rounds)` gives (name, corners, faces).

Plain NumPy, so the unit tests and the Blender tests can both feed them to the add-on.
"""

import numpy as np


def grid(n=7, m=7):
    y, x = np.mgrid[0:m, 0:n]
    co = np.stack((x, y, 0.3 * np.sin(x * 0.9) * np.cos(y * 0.7)), axis=2).reshape(-1, 3).astype(float)
    return co, [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i) for j in range(m - 1) for i in range(n - 1)]


def ball(rings=6, spokes=10):
    lat, lon = np.pi * np.arange(1, rings) / rings, 2 * np.pi * np.arange(spokes) / spokes
    body = [(np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)) for a in lat for b in lon]
    co = np.array(body + [(0, 0, 1), (0, 0, -1)], dtype=float)
    top, low, last = len(body), len(body) + 1, (rings - 2) * spokes
    faces = [(r * spokes + s, (r + 1) * spokes + s, (r + 1) * spokes + (s + 1) % spokes, r * spokes + (s + 1) % spokes) for r in range(rings - 2) for s in range(spokes)]
    faces += [(top, s, (s + 1) % spokes) for s in range(spokes)] + [(low, last + (s + 1) % spokes, last + s) for s in range(spokes)]
    return co, faces


def box():
    co = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float)
    return co, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def tube(spokes=8, rows=12, length=6.0):
    a = 2 * np.pi * np.arange(spokes) / spokes
    co = np.array([(np.cos(t), np.sin(t), length * r / rows) for r in range(rows + 1) for t in a])
    return co, [(r * spokes + s, r * spokes + (s + 1) % spokes, (r + 1) * spokes + (s + 1) % spokes, (r + 1) * spokes + s) for r in range(rows) for s in range(spokes)]


SHAPES = (grid, ball, box, tube)


def triangles(faces):
    return [(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)]


# Each breaks a sound mesh in one way: (rng, corners, faces) -> (corners, faces)
def _some(rng, faces, share=0.1):
    return sorted(rng.choice(len(faces), max(1, int(share * len(faces))), replace=False).tolist())


def doubled(rng, co, faces):
    return co, faces + [faces[k] for k in _some(rng, faces)]


def doubled_flipped(rng, co, faces):
    return co, faces + [faces[k][::-1] for k in _some(rng, faces)]


def same_three_corners(rng, co, faces):
    tris = triangles(faces)
    return co, tris + [(tris[k][1], tris[k][0], tris[k][2]) for k in _some(rng, tris)]


def zero_area(rng, co, faces):
    co = co.copy()
    for k in _some(rng, faces, 0.08):  # corners fall together, or onto one line
        a, b, c = faces[k][:3]
        co[c] = co[a] if rng.random() < 0.5 else 0.5 * (co[a] + co[b])
    return co, faces


def needle(rng, co, faces):
    a, b = faces[0][:2]
    return np.vstack((co, 0.5 * (co[a] + co[b]))), faces + [(a, b, len(co))]


def repeated_corner(rng, co, faces):
    faces = list(faces)
    for k in _some(rng, faces, 0.05):
        faces[k] = (faces[k][0], *faces[k][:-1])
    return co, faces


def fins(rng, co, faces):
    points, out = [co], list(faces)  # a third and a fourth face on an edge
    count = len(co)
    for k in _some(rng, faces, 0.06):
        a, b = faces[k][:2]
        points.append(0.5 * (co[a] + co[b]) + rng.normal(size=(2, 3)))
        out += [(a, b, count), (b, a, count + 1)]
        count += 2
    return np.vstack(points), out


def loose_points(rng, co, faces):
    return np.vstack((rng.normal(size=(5, 3)) * 3, co, rng.normal(size=(4, 3)) * 50)), [tuple(v + 5 for v in f) for f in faces]


def flipped(rng, co, faces):
    turn = set(_some(rng, faces, 0.3))
    return co, [f[::-1] if k in turn else f for k, f in enumerate(faces)]


def touching_shells(rng, co, faces):
    n = len(co)  # a second copy that shares one corner with the first
    a, b = int(np.argmax(co[:, 0])), int(np.argmin(co[:, 0]))
    return np.vstack((co, co + co[a] - co[b])), faces + [tuple(a if v == b else v + n for v in f) for f in faces]


def two_on_top(rng, co, faces):
    return np.vstack((co, co)), faces + [tuple(v + len(co) for v in f) for f in faces]


def unwelded(rng, co, faces):
    flat = [v for f in faces for v in f]
    ends = np.cumsum([0] + [len(f) for f in faces]).tolist()
    return co[flat], [tuple(range(a, b)) for a, b in zip(ends[:-1], ends[1:])]


def holes(rng, co, faces):
    gone = set(_some(rng, faces, 0.25))
    return co, [f for k, f in enumerate(faces) if k not in gone] or faces[:1]


def n_gon(rng, co, faces):
    ring = 11
    a = 2 * np.pi * np.arange(ring) / ring
    r = 1.0 + 0.6 * (np.arange(ring) % 2)
    far = co.max(axis=0) + 2.0
    star = np.stack((r * np.cos(a), r * np.sin(a), 0 * a), axis=1) + far
    return np.vstack((co, star)), faces + [tuple(range(len(co), len(co) + ring))]


def noise(rng, co, faces):
    return co + rng.normal(size=co.shape) * 0.4 * np.ptp(co, axis=0).max() / 6, faces


def flattened(rng, co, faces):
    return co * (1.0, 1.0, 0.0), faces


def one_line(rng, co, faces):
    return co * (1.0, 0.0, 0.0), faces


def one_point(rng, co, faces):
    return co * 0.0 + 3.0, faces


def long_thin(rng, co, faces):
    return co * (1e4, 1.0, 1e-2), faces


def tiny(rng, co, faces):
    return co * 1e-6, faces


def huge(rng, co, faces):
    return co * 1e6, faces


def far_away(rng, co, faces):
    return co + (1e6, -2e6, 5e5), faces


def random_faces(rng, co, faces):
    return co, [tuple(rng.choice(len(co), int(rng.integers(3, 6)), replace=False).tolist()) for _ in range(min(len(faces), 30))]


def nan_corner(rng, co, faces):
    co = co.copy()
    co[faces[len(faces) // 2][0]] = np.nan
    return co, faces


def inf_corner(rng, co, faces):
    co = co.copy()
    co[faces[0][0], 1] = np.inf
    return co, faces


def nan_loose_point(rng, co, faces):
    return np.vstack((co, [(np.nan,) * 3])), faces


FAULTS = (doubled, doubled_flipped, same_three_corners, zero_area, needle, repeated_corner, fins, loose_points, flipped, touching_shells, two_on_top, unwelded, holes, n_gon, noise, flattened, one_line, one_point, long_thin, tiny, huge, far_away, random_faces, nan_corner, inf_corner, nan_loose_point)

HAND = (  # tiny ones, each a whole mesh
    ("nothing", [], []),
    ("points only", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], []),
    ("one triangle", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]),
    ("one quad", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)]),
    ("one triangle twice", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2), (0, 1, 2)]),
    ("one triangle and its back", [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2), (2, 1, 0)]),
    ("one flat triangle", [(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2)]),
    ("one bent ribbon", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1e-9)], [(0, 1, 2), (1, 3, 2), (0, 4, 1)]),
    ("bow-tie quad", [(0, 0, 0), (1, 1, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2, 3)]),
    ("closed pair of points", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]),
)


def cases(seed: int = 11, rounds: int = 0):
    """The hand-made meshes, one mesh per fault (as faces and as triangles), then `rounds` more with 1 to 4 faults each."""
    for name, co, faces in HAND:
        yield name, np.asarray(co, dtype=float).reshape(-1, 3), [tuple(f) for f in faces]
    for index, fault in enumerate(FAULTS):
        rng = np.random.default_rng((seed, index))
        shape = SHAPES[index % len(SHAPES)]
        co, faces = shape()
        yield f"{fault.__name__} {shape.__name__}", *fault(rng, co, triangles(faces) if index % 2 else faces)
    for turn in range(rounds):
        rng = np.random.default_rng((seed, 1000 + turn))
        shape = SHAPES[int(rng.integers(len(SHAPES)))]
        co, faces = shape()
        faces = triangles(faces) if rng.random() < 0.5 else faces
        picked = [FAULTS[k] for k in rng.choice(len(FAULTS), int(rng.integers(1, 5)), replace=False)]
        for fault in picked:
            co, faces = fault(rng, co, faces)
        yield f"round {turn}: {shape.__name__}, {', '.join(f.__name__ for f in picked)}", co, faces
