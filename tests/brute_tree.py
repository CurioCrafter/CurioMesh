# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Test helper: the nearest point on triangles found the slow way, where the add-on asks Blender's search tree."""

import numpy as np


class Brute:
    """Nearest point on triangles, the slow way."""

    def __init__(self, points, tris):
        self.a, self.b, self.c = (points[tris[:, k]] for k in range(3))

    def nearest(self, queries):
        at, face = np.empty_like(queries), np.empty(len(queries), dtype=np.int64)
        for start in range(0, len(queries), 200):
            q = queries[start : start + 200, None]
            a, e0, e1 = self.a[None], (self.b - self.a)[None], (self.c - self.a)[None]
            d = q - a
            g00, g01, g11 = (e0 * e0).sum(-1), (e0 * e1).sum(-1), (e1 * e1).sum(-1)
            h0, h1 = (d * e0).sum(-1), (d * e1).sum(-1)
            det = np.maximum(g00 * g11 - g01**2, 1e-30)
            v, w = (g11 * h0 - g01 * h1) / det, (g00 * h1 - g01 * h0) / det
            inside = (v >= 0) & (w >= 0) & (v + w <= 1)
            best = np.where(inside[..., None], a + v[..., None] * e0 + w[..., None] * e1, np.inf)
            away = np.where(inside, ((best - q) ** 2).sum(-1), np.inf)
            for p, r in ((self.a, self.b), (self.b, self.c), (self.c, self.a)):
                e = (r - p)[None]
                s = np.clip(((q - p) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0, 1)
                spot = p + s[..., None] * e
                far = ((spot - q) ** 2).sum(-1)
                closer = far < away
                best, away = np.where(closer[..., None], spot, best), np.where(closer, far, away)
            k = away.argmin(axis=1)
            rows = np.arange(len(k))
            at[start : start + 200], face[start : start + 200] = best[rows, k], k
        return at, face, np.linalg.norm(at - queries, axis=1)


class BlenderLike:
    """`Brute` over faces of any size, asked one point at a time as a `mathutils` BVHTree is."""

    def __init__(self, points, faces):
        tris = [(k, (f[0], f[i], f[i + 1])) for k, f in enumerate(faces) for i in range(1, len(f) - 1)]
        self.owner, self.tree = [k for k, _t in tris], Brute(np.asarray(points, dtype=float), np.array([t for _k, t in tris]))

    def find_nearest(self, point):
        at, tri, away = self.tree.nearest(np.asarray([point], dtype=float))
        return at[0], None, self.owner[tri[0]], away[0]
