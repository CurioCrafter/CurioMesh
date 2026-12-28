# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors

"""The rest of a bust round a face built from the stored face layout (layout stage A): scalp, back of the head, ears,
neck, chest and a turned pedestal, all as plain grids and ring stacks with counts shared across every border.

Pieces and where their points come from:
- A two-row band round the face's frame ring that steps the density down (three quads into one, two rows tall, at
  the hairline, the temples and the jaw line). Its outer loop is the head's border.
- The head as a box (the face on its front side): a crown grid, two side grids and a back grid. Points are laid as
  directions from a centre inside the head and put on the source at the first surface each ray meets from inside
  (the head's inner shell), so ears and hair overhangs never catch a ray.
- Each ear: a block of the side grid is replaced by a ring family from the block's border to the ear's base and on
  up the ear, closed by a coarse grid over the ear's outer form (the branch rule: the four poles of the block sit on
  the head beside the ear). The ear is laid flat in its own chart (faceskeleton.Chart).
- Neck, chest and pedestal: one ring stack round a vertical axis from the head's bottom loop down to a grid that
  caps the pedestal's bottom. Spokes are half-planes through the axis; every ring is the same arc-length place on
  each spoke's profile between key rings: the creases of the turned pedestal (found on one profile, the same on all),
  the chest's bottom rim and where the stem meets the chest.

Counts come from one edge size for the whole model; every side is shared, so rows run on across borders.
Plain NumPy.

Sources: transfinite (Coons) patches, Coons 1967 and Gordon and Hall 1973 (refill.grid_points); ray and triangle
test, Moller and Trumbore 1997; the umbrella smoothing step, Taubin 1995.
"""

from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------------------------------- surface queries


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


def _ray_hits(origin: np.ndarray, dirs: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance along each ray (rows of `dirs`, from one origin) to each triangle, inf where it misses: (rays, tris)."""
    e1, e2 = b - a, c - a
    p = np.cross(dirs[:, None, :], e2[None])
    det = (e1[None] * p).sum(-1)
    ok = np.abs(det) > 1e-20
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - a
    u = (s[None] * p).sum(-1) * inv
    q = np.cross(s, e1)
    v = (dirs @ q.T) * inv
    t = (e2 * q).sum(-1)[None] * inv
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-12)
    return np.where(hit, t, np.inf)


class Shell:
    """The source as seen from a point inside it: the first surface along each direction (Moller and Trumbore 1997),
    triangles binned by longitude and latitude round the point so a ray tests only its own bin."""

    BINS = (72, 36)

    def __init__(self, co, tris, centre):
        self.co = np.asarray(co, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.c = np.asarray(centre, dtype=np.float64)
        d = _unit(self.co - self.c)
        lon = np.arctan2(d[:, 1], d[:, 0])
        lat = np.arcsin(np.clip(d[:, 2], -1, 1))
        nl, nt = self.BINS
        tl, tt = lon[self.tris], lat[self.tris]
        lo_t = np.floor((tt.min(1) + math.pi / 2) / math.pi * nt).astype(int) - 1
        hi_t = np.floor((tt.max(1) + math.pi / 2) / math.pi * nt).astype(int) + 1
        self.bins: dict[tuple[int, int], list[int]] = {}
        for k in range(len(self.tris)):
            ls = np.sort(tl[k])
            gaps = np.diff(np.concatenate((ls, [ls[0] + 2 * math.pi])))
            g = int(np.argmax(gaps))  # the triangle's longitudes are the circle minus its biggest gap
            start = ls[(g + 1) % 3]
            span = 2 * math.pi - gaps[g]
            polar = lo_t[k] <= 0 or hi_t[k] >= nt - 1
            if polar or span > math.pi / 2:
                cols = range(nl)
            else:
                a = int(math.floor((start + math.pi) / (2 * math.pi) * nl)) - 1
                b = int(math.floor((start + span + math.pi) / (2 * math.pi) * nl)) + 1
                cols = [j % nl for j in range(a, b + 1)]
            for i in range(max(lo_t[k], 0), min(hi_t[k], nt - 1) + 1):
                for j in cols:
                    self.bins.setdefault((i, j), []).append(k)
        self.bins_arr = {key: np.asarray(v, dtype=np.int64) for key, v in self.bins.items()}

    def _bin(self, d: np.ndarray):
        nl, nt = self.BINS
        lon = np.arctan2(d[:, 1], d[:, 0])
        lat = np.arcsin(np.clip(d[:, 2], -1, 1))
        i = np.clip(np.floor((lat + math.pi / 2) / math.pi * nt).astype(int), 0, nt - 1)
        j = np.floor((lon + math.pi) / (2 * math.pi) * nl).astype(int) % nl
        return i, j

    def depth(self, dirs, last: bool = False) -> np.ndarray:
        """Distance to the first (or last) surface along each direction."""
        d = _unit(np.atleast_2d(dirs))
        i, j = self._bin(d)
        out = np.full(len(d), np.inf if not last else -np.inf)
        key = i * 1000 + j
        for kk in np.unique(key).tolist():
            rays = np.flatnonzero(key == kk)
            tri = self.bins_arr.get((kk // 1000, kk % 1000))
            if tri is None:
                continue
            t = self.tris[tri]
            for s in range(0, len(rays), 256):
                r = rays[s:s + 256]
                h = _ray_hits(self.c, d[r], self.co[t[:, 0]], self.co[t[:, 1]], self.co[t[:, 2]])
                if last:
                    h = np.where(np.isfinite(h), h, -np.inf)
                    out[r] = h.max(1)
                else:
                    out[r] = h.min(1)
        return out

    def point(self, dirs) -> np.ndarray:
        """The first surface point along each direction (a direction that hits nothing keeps its last good depth)."""
        d = _unit(np.atleast_2d(dirs))
        t = self.depth(d)
        if not np.all(np.isfinite(t)):
            t = np.where(np.isfinite(t), t, np.nanmedian(np.where(np.isfinite(t), t, np.nan)))
        return self.c + d * t[:, None]

    def hidden(self, tolerance: float) -> np.ndarray:
        """Source vertices that lie past the inner shell by more than `tolerance` (ear flaps, deep overhangs)."""
        d = self.co - self.c
        r = np.linalg.norm(d, axis=1)
        return r > self.depth(d) + tolerance


class Nearest:
    """Closest point on the source for points near it: the triangles round the few nearest source vertices."""

    def __init__(self, co, tris):
        self.co = np.asarray(co, dtype=np.float64)
        self.tris = np.asarray(tris, dtype=np.int64)
        self.users = [[] for _ in range(len(self.co))]
        for k, t in enumerate(self.tris.tolist()):
            for v in t:
                self.users[v].append(k)
        self.cell = float(np.ptp(self.co, axis=0).max()) / 64.0
        key = np.floor(self.co / self.cell).astype(np.int64)
        self.grid: dict[tuple, list[int]] = {}
        for i, k in enumerate(map(tuple, key.tolist())):
            self.grid.setdefault(k, []).append(i)

    def _near_vertices(self, p, count=10):
        k = np.floor(p / self.cell).astype(np.int64)
        ids: list[int] = []
        for r in range(1, 8):
            ids = [i for dx in range(-r, r + 1) for dy in range(-r, r + 1) for dz in range(-r, r + 1)
                   for i in self.grid.get((k[0] + dx, k[1] + dy, k[2] + dz), ())]
            if len(ids) >= count:
                break
        ids_a = np.asarray(ids, dtype=np.int64)
        return ids_a[np.argsort(np.linalg.norm(self.co[ids_a] - p, axis=1))[:count]]

    def project(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        out = pts.copy()
        for n, p in enumerate(pts):
            cand = np.unique(np.concatenate([self.users[v] for v in self._near_vertices(p).tolist()]))
            a, b, c = (self.co[self.tris[cand, k]] for k in range(3))
            out[n] = _closest_on_triangles(p, a, b, c)
        return out


def _closest_on_triangles(p, a, b, c):
    """Closest point to p over a set of triangles: the plane foot when it falls inside, else the nearest edge point."""
    n = _unit(np.cross(b - a, c - a))
    foot = p - n * ((p - a) * n).sum(1)[:, None]

    def inside(q):
        s1 = (np.cross(b - a, q - a) * n).sum(1)
        s2 = (np.cross(c - b, q - b) * n).sum(1)
        s3 = (np.cross(a - c, q - c) * n).sum(1)
        return (s1 >= 0) & (s2 >= 0) & (s3 >= 0)

    best = np.where(inside(foot), np.linalg.norm(foot - p, axis=1), np.inf)
    q = foot.copy()
    for s, t0 in ((a, b), (b, c), (c, a)):
        e = t0 - s
        tt = np.clip(((p - s) * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
        qe = s + e * tt[:, None]
        de = np.linalg.norm(qe - p, axis=1)
        better = de < best
        q = np.where(better[:, None], qe, q)
        best = np.where(better, de, best)
    return q[int(np.argmin(best))]


# --------------------------------------------------------------------------- profiles round a vertical axis


def profile(co: np.ndarray, tris: np.ndarray, theta: float, axis_xy=(0.0, 0.0)):
    """The source cut by the half-plane at angle `theta` round the vertical axis: the cut line from the bottom of the
    axis outwards and up until it meets the axis again. Returns (points (n, 3), normals (n - 1, 3) of the cut
    triangles, arc length (n,))."""
    o = np.array([axis_xy[0], axis_xy[1], 0.0])
    nrm = np.array([-math.sin(theta), math.cos(theta), 0.0])
    e = np.array([math.cos(theta), math.sin(theta), 0.0])
    sd = (co - o) @ nrm
    sd = np.where(np.abs(sd) < 1e-14, 1e-14, sd)
    sgn = np.sign(sd[tris])
    cross = np.flatnonzero((sgn.min(1) < 0) & (sgn.max(1) > 0))
    pts: dict[tuple[int, int], np.ndarray] = {}
    seg_keys = []
    for t in cross.tolist():
        tv = tris[t]
        ks = []
        for a, b in ((tv[0], tv[1]), (tv[1], tv[2]), (tv[2], tv[0])):
            if (sd[a] < 0) != (sd[b] < 0):
                key = (int(min(a, b)), int(max(a, b)))
                if key not in pts:
                    w = sd[key[0]] / (sd[key[0]] - sd[key[1]])
                    pts[key] = co[key[0]] + w * (co[key[1]] - co[key[0]])
                ks.append(key)
        seg_keys.append((ks[0], ks[1], t))
    at: dict[tuple[int, int], list[int]] = {}
    for i, (k1, k2, _t) in enumerate(seg_keys):
        at.setdefault(k1, []).append(i)
        at.setdefault(k2, []).append(i)
    keys = list(pts)
    P = np.asarray([pts[k] for k in keys])
    r = (P - o) @ e
    eps = 1e-7 * float(np.ptp(co, axis=0).max())  # points on the axis itself belong to neither side
    low = P[:, 2] <= P[:, 2].min() + 1e-4
    cand = np.flatnonzero(low & (r > eps))
    if not len(cand):
        cand = np.flatnonzero(r > eps)
    start = keys[int(cand[np.argmin(r[cand])])]
    tri_n = np.cross(co[tris[:, 1]] - co[tris[:, 0]], co[tris[:, 2]] - co[tris[:, 0]])

    def other(i, k):
        k1, k2, _ = seg_keys[i]
        return k2 if k1 == k else k1

    i = max(at[start], key=lambda q: float((pts[other(q, start)] - o) @ e))
    k = start
    chain, normals, used = [start], [], set()
    while True:
        used.add(i)
        nk = other(i, k)
        normals.append(tri_n[seg_keys[i][2]])
        chain.append(nk)
        if float((pts[nk] - o) @ e) < -eps or nk == start:
            break
        nxt = [q for q in at[nk] if q not in used]
        if not nxt:
            break
        i, k = nxt[0], nk
    out = np.asarray([pts[q] for q in chain])
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(out, axis=0), axis=1))))
    return out, _unit(np.asarray(normals)), arc


def at_arc(points: np.ndarray, arc: np.ndarray, s) -> np.ndarray:
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    return np.stack([np.interp(s, arc, points[:, k]) for k in range(3)], axis=1)


def arc_of_nearest(points: np.ndarray, arc: np.ndarray, p: np.ndarray, up_to: float = math.inf) -> float:
    """Arc length of the polyline point nearest to p (only the part of the line before `up_to`)."""
    a, b = points[:-1], points[1:]
    e = b - a
    t = np.clip(((p - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-300), 0, 1)
    q = a + e * t[:, None]
    d = np.linalg.norm(q - p, axis=1)
    s = arc[:-1] + t * (arc[1:] - arc[:-1])
    d = np.where(s <= up_to, d, np.inf)
    return float(s[int(np.argmin(d))])


def corners_rz(points: np.ndarray, axis_xy, theta: float, degrees: float = 30.0, window: float = 0.002):
    """Hard edges on a profile: (arc, turn in degrees, (r, z)) where the line turns more than `degrees` within
    `window` of length on each side; the sharpest point of each run."""
    e = np.array([math.cos(theta), math.sin(theta), 0.0])
    rz = np.stack(((points - np.array([axis_xy[0], axis_xy[1], 0.0])) @ e, points[:, 2]), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(rz, axis=0), axis=1))))
    found = []
    for i in range(1, len(rz) - 1):
        a = np.array([np.interp(arc[i] - window, arc, rz[:, 0]), np.interp(arc[i] - window, arc, rz[:, 1])])
        b = np.array([np.interp(arc[i] + window, arc, rz[:, 0]), np.interp(arc[i] + window, arc, rz[:, 1])])
        u, v = _unit(rz[i] - a), _unit(b - rz[i])
        ang = math.degrees(math.acos(float(np.clip(u @ v, -1, 1))))
        if ang > degrees:
            found.append((float(arc[i]), ang, rz[i]))
    out: list = []
    for s, ang, p in found:
        if out and s - out[-1][0] < 2 * window:
            if ang > out[-1][1]:
                out[-1] = (s, ang, p)
            continue
        out.append((s, ang, p))
    return out


# --------------------------------------------------------------------------- the head frame


class HeadFrame:
    """Directions round the head's centre by longitude (0 = the face, +90 = the subject's left) and latitude."""

    def __init__(self, centre, eye_l, eye_r):
        self.c = np.asarray(centre, dtype=np.float64)
        self.right = _unit(np.asarray(eye_l, float) - np.asarray(eye_r, float))
        up = np.array([0.0, 0.0, 1.0])
        self.up = _unit(up - self.right * (up @ self.right))
        self.front = np.cross(self.right, self.up)

    def direction(self, lon: float, lat: float) -> np.ndarray:
        lo, la = math.radians(lon), math.radians(lat)
        return math.cos(la) * (math.cos(lo) * self.front + math.sin(lo) * self.right) + math.sin(la) * self.up


class _Acc:
    """The growing mesh: points, a region per point, quads, a part name per quad."""

    def __init__(self):
        self.p: list[np.ndarray] = []
        self.region: list[str] = []
        self.faces: list[tuple[int, int, int, int]] = []
        self.part: list[str] = []

    def add(self, p, region: str) -> int:
        self.p.append(np.asarray(p, dtype=np.float64))
        self.region.append(region)
        return len(self.p) - 1

    def adds(self, pts, region: str) -> list[int]:
        return [self.add(q, region) for q in np.asarray(pts)]

    def quad(self, a, b, c, d, part: str):
        self.faces.append((int(a), int(b), int(c), int(d)))
        self.part.append(part)

    def pts(self, ids) -> np.ndarray:
        return np.asarray([self.p[i] for i in ids])


def _resample(points: np.ndarray, n: int) -> np.ndarray:
    """n + 1 points at equal steps of 3D length along a polyline (ends kept)."""
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return at_arc(points, arc, np.linspace(0.0, arc[-1], n + 1))


def _slerp_path(a: np.ndarray, b: np.ndarray, samples: int = 160) -> np.ndarray:
    a, b = _unit(a), _unit(b)
    w = math.acos(float(np.clip(a @ b, -1, 1)))
    t = np.linspace(0.0, 1.0, samples)
    if w < 1e-9:
        return np.tile(a, (samples, 1))
    return (np.sin((1 - t) * w)[:, None] * a + np.sin(t * w)[:, None] * b) / math.sin(w)


def _shell_curve(shell: Shell, a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """n + 1 points from surface point a to b along the great circle of directions, equal 3D steps."""
    dense = shell.point(_slerp_path(a - shell.c, b - shell.c))
    dense[0], dense[-1] = a, b
    pts = _resample(dense, n)
    inner = shell.point(pts[1:-1] - shell.c)
    return np.vstack((a, inner, b))


def _counts_band(n: int, length: float, h: float) -> int:
    """Coarse count for a band span of n fine edges: near length / h, at least about half of n (so the three-into-one
    units never touch when spread by column number, `step_units` without a line), same parity as n."""
    least = (n + 1) // 2 + 1
    m = max(least, min(n, int(round(length / h))))
    if (n - m) % 2:
        m += 1 if m < n else -1
    return max(1, min(n, m))


def _spread(k: int, m: int) -> list[int]:
    """k column places among m columns, never side by side and never first or last."""
    if k <= 0:
        return []
    if k == 1:
        return [(m - 1) // 2]
    out = [1 + int(round(i * (m - 3) / (k - 1))) for i in range(k)]
    if any(q - p < 2 for p, q in zip(out, out[1:])) or out[-1] > m - 2:
        raise ValueError("band: too many three-into-one units for the span")
    return out


def step_units(n: int, m: int, line=None) -> tuple[list[int], set]:
    """Where a row of n fine edges steps down to m coarse ones: (fine index where each coarse column starts, plus n at
    the end; the columns that take three fine edges into one). n - m must be even, m at least about half of n.

    Without `line` the units are spread evenly by column number and never touch. With `line` (n points, a closed loop:
    the outer row's point straight out from each fine point) they go where the outer edges come out as even as the
    count allows: least sum of squared outer edge lengths, a shortest path over (fine index, units used); units may
    then sit side by side."""
    k = (n - m) // 2
    if line is None:
        units = set(_spread(k, m))
    else:
        P = np.asarray(line, dtype=np.float64)
        at = np.arange(n)
        one = (np.linalg.norm(P[(at + 1) % n] - P, axis=1) ** 2).tolist()  # a column from i taking one fine edge
        three = (np.linalg.norm(P[(at + 3) % n] - P, axis=1) ** 2).tolist()  # or three
        cost = np.full((n + 1, k + 1), np.inf)
        cost[0, 0] = 0.0
        by_unit = np.zeros((n + 1, k + 1), dtype=bool)
        for i in range(1, n + 1):
            a = cost[i - 1] + one[i - 1]
            if i >= 3 and k:
                b = np.full(k + 1, np.inf)
                b[1:] = cost[i - 3, :-1] + three[i - 3]
                by_unit[i] = b < a
                a = np.minimum(a, b)
            cost[i] = a
        starts, i, u = [], n, k
        while i > 0:
            if by_unit[i, u]:
                i, u = i - 3, u - 1
            else:
                i -= 1
            starts.append(i)
        f = starts[::-1] + [n]
        return f, {q for q in range(m) if f[q + 1] - f[q] == 3}
    f = [0]
    for q in range(m):
        f.append(f[-1] + (3 if q in units else 1))
    return f, units


def step_down(acc: _Acc, a: list[int], c: list[int], b: list[int], units: set, mid, region: str, part: str = "band"):
    """Two rows from a fine row `a` (n + 1 ids) to a coarse row `b` (m + 1 ids) through a middle row `c` (m + 1 ids):
    one quad per coarse column, three fine edges into one at the `units` columns (two new points there, placed by
    `mid(fine point, middle-row point)`). The rows run the same way; quads are (a, a', c', c) and (c, c', b', b)."""
    m = len(b) - 1
    f = [0]
    for q in range(m):
        f.append(f[-1] + (3 if q in units else 1))
    for q in range(m):
        a0 = f[q]
        c0, c1, b0, b1 = c[q], c[q + 1], b[q], b[q + 1]
        if q in units:
            fa = [a[a0 + k] for k in range(4)]
            pc0, pc1 = acc.p[c0], acc.p[c1]
            m1 = acc.add(mid(acc.p[fa[1]], pc0 + (pc1 - pc0) / 3.0), region)
            m2 = acc.add(mid(acc.p[fa[2]], pc0 + 2 * (pc1 - pc0) / 3.0), region)
            acc.quad(fa[0], fa[1], m1, c0, part)
            acc.quad(fa[1], fa[2], m2, m1, part)
            acc.quad(fa[2], fa[3], c1, m2, part)
            acc.quad(m1, m2, c1, c0, part)
        else:
            acc.quad(a[a0], a[a0 + 1], c1, c0, part)
        acc.quad(c0, c1, b1, b0, part)


def build_band(acc: _Acc, shell: Shell, loop: list[int], spans: list[tuple[int, int]], coarse: list[int], width: float, face_dir: np.ndarray):
    """The two-row band round the face. `loop` is the frame ring's outer loop (point ids), `spans` index pairs into it
    (span end points are layout nodes), `coarse` the coarse count per span. Returns the outer loop's ids and, per
    span, its index range on that loop."""
    P = acc.pts(loop)
    n_all = len(loop)
    d = _unit(P - shell.c)
    tang = _unit(np.roll(d, -1, axis=0) - np.roll(d, 1, axis=0))
    out = _unit(np.cross(tang, d))
    away = d - face_dir[None] * (d @ face_dir)[:, None]
    if float((out * away).sum()) < 0:
        out = -out
    r = np.linalg.norm(P - shell.c, axis=1)
    off = shell.point(_unit(d + out * (width / r)[:, None]))
    outer_ids: list[int] = []
    mid_ids: list[int] = []
    span_range = []
    for (i0, i1), m in zip(spans, coarse):
        n = (i1 - i0) % n_all
        idx = [(i0 + k) % n_all for k in range(n + 1)]
        b = _resample(off[idx], m)
        b = shell.point(b - shell.c)
        f, units = step_units(n, m)
        assert f[-1] == n, (f[-1], n)
        start = len(outer_ids) - 1 if outer_ids else 0
        b_ids = ([outer_ids[-1]] if outer_ids else [acc.add(b[0], "head")]) + [acc.add(q, "head") for q in b[1:]]
        cpos = shell.point(_unit(d[[idx[x] for x in f]] + _unit(b - shell.c)))
        c_ids = ([mid_ids[-1]] if mid_ids else [acc.add(cpos[0], "head")]) + [acc.add(q, "head") for q in cpos[1:]]
        step_down(acc, [loop[i] for i in idx], c_ids, b_ids, units, lambda a, c: shell.point(_unit(a + c - 2 * shell.c))[0], "head")
        outer_ids.extend(b_ids if not outer_ids else b_ids[1:])
        mid_ids.extend(c_ids if not mid_ids else c_ids[1:])
        span_range.append((start, start + m))
    # Close the loop: the last span ends where the first began.
    last = outer_ids.pop()
    lastc = mid_ids.pop()
    _replace(acc, last, outer_ids[0])
    _replace(acc, lastc, mid_ids[0])
    span_range[-1] = (span_range[-1][0], 0)
    return outer_ids, span_range


def _replace(acc: _Acc, old: int, new: int):
    acc.faces = [tuple(new if v == old else v for v in f) for f in acc.faces]


def _run(loop: list[int], i0: int, i1: int) -> list[int]:
    n = len(loop)
    k = (i1 - i0) % n
    return [loop[(i0 + j) % n] for j in range(k + 1)]


def fill_grid(acc: _Acc, shell: Shell, sides: list[list[int]], part: str, region: str = "head") -> np.ndarray:
    """A plain grid inside four runs walking round it; inside points by transfinite interpolation of the directions
    from the head's centre, put on the inner shell."""
    from .refill import grid_points

    a, b = len(sides[0]) - 1, len(sides[1]) - 1
    if len(sides[2]) - 1 != a or len(sides[3]) - 1 != b:
        raise ValueError(f"grid {part}: opposite sides differ {[len(s) - 1 for s in sides]}")
    dirs = [_unit(acc.pts(s) - shell.c) for s in sides]
    g = grid_points(dirs)
    vid = np.full((a + 1, b + 1), -1, dtype=np.int64)
    vid[:, 0] = sides[0]
    vid[a, :] = sides[1]
    vid[:, b] = sides[2][::-1]
    vid[0, :] = sides[3][::-1]
    inner = [(i, j) for i in range(1, a) for j in range(1, b)]
    if inner:
        pts = shell.point(np.asarray([g[i, j] for i, j in inner]))
        for (i, j), p in zip(inner, pts):
            vid[i, j] = acc.add(p, region)
    for i in range(a):
        for j in range(b):
            acc.quad(vid[i, j], vid[i + 1, j], vid[i + 1, j + 1], vid[i, j + 1], part)
    return vid


def _neighbours(count: int, faces) -> list[set]:
    nb = [set() for _ in range(count)]
    for f in faces:
        for k in range(4):
            nb[f[k]].update((f[k - 1], f[(k + 1) % 4]))
    return nb


def relax_on_shell(acc: _Acc, shell: Shell, free: np.ndarray, rounds: int = 20, step: float = 0.5):
    """Umbrella steps (Taubin 1995) for the `free` points, each put back on the inner shell along its direction."""
    nb = _neighbours(len(acc.p), acc.faces)
    ids = np.flatnonzero(free)
    lists = [sorted(nb[i]) for i in ids]
    for _ in range(rounds):
        P = np.asarray(acc.p)
        mean = np.asarray([P[nl].mean(0) if nl else P[i] for i, nl in zip(ids, lists)])
        new = shell.point(P[ids] + step * (mean - P[ids]) - shell.c)
        for i, q in zip(ids, new):
            acc.p[i] = q


def insert_ear(acc: _Acc, co, tris, vid: np.ndarray, ear: dict, h: float, part: str):
    """Replace a block of the side grid `vid` round the ear by a ring family to the ear's base and up the ear, closed
    by a coarse grid over the ear (the branch rule: the block's four corners are the poles, on the head)."""
    from .faceskeleton import Chart
    from .refill import grid_points

    centre = np.asarray(ear["centre"], float)
    A, B = float(ear["half_height"]), float(ear["half_width"])
    a, b = vid.shape[0] - 1, vid.shape[1] - 1
    P = np.asarray(acc.p)
    cells = np.asarray([[P[[vid[i, j], vid[i + 1, j], vid[i + 1, j + 1], vid[i, j + 1]]].mean(0) for j in range(b)] for i in range(a)])
    dist = np.linalg.norm(cells - centre, axis=2)
    reach = max(A, B) + ear.get("margin", 0.6) * h
    ii, jj = np.nonzero(dist <= reach)
    i0, i1 = max(int(ii.min()), 1), min(int(ii.max()) + 1, a - 1)
    j0, j1 = max(int(jj.min()), 1), min(int(jj.max()) + 1, b - 1)
    ba, bb = i1 - i0, j1 - j0
    loop = [vid[i, j0] for i in range(i0, i1)] + [vid[i1, j] for j in range(j0, j1)] + [vid[i, j1] for i in range(i1, i0, -1)] + [vid[i0, j] for j in range(j1, j0, -1)]
    corner_at = [0, ba, ba + bb, 2 * ba + bb]
    # Take the block's quads out (they come back as rings).
    drop = {(int(vid[i, j]), int(vid[i + 1, j]), int(vid[i + 1, j + 1]), int(vid[i, j + 1])) for i in range(i0, i1) for j in range(j0, j1)}
    keep = [k for k, f in enumerate(acc.faces) if f not in drop]
    acc.faces = [acc.faces[k] for k in keep]
    acc.part = [acc.part[k] for k in keep]
    block_pts = acc.pts(loop)
    radius = float(np.linalg.norm(block_pts - centre, axis=1).max()) * 1.35
    cv = int(np.argmin(np.linalg.norm(co - centre, axis=1)))
    chart = Chart(co, tris, cv, radius)
    uv0 = chart.uv_of_vertex(cv)
    up3 = np.asarray(ear.get("up", (0.0, 0.0, 1.0)), float)
    step = 0.25 * min(A, B)
    u_up = chart.uv_of_point(co[cv] + step * up3) - uv0
    scale = float(np.linalg.norm(u_up)) / step
    e1 = _unit(u_up)
    e2 = np.array([-e1[1], e1[0]])
    buv = np.asarray([chart.uv_of_point(p) for p in block_pts])
    rel = buv - uv0
    phi = np.arctan2(rel @ e2, rel @ e1)
    rad = 1.0 / np.sqrt((np.cos(phi) / (A * scale)) ** 2 + (np.sin(phi) / (B * scale)) ** 2)
    base = uv0 + (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2) * rad[:, None]
    k_head, k_ear = int(ear.get("rings_head", 1)), int(ear.get("rings_ear", 1))
    rings_uv = [buv + (base - buv) * (k / (k_head + 1.0)) for k in range(1, k_head + 1)] + [base]
    shrink = float(ear.get("ear_shrink", 0.45))
    rings_uv += [uv0 + (base - uv0) * (1.0 - shrink * k / k_ear) for k in range(1, k_ear + 1)]
    layers = [loop]
    for k, ruv in enumerate(rings_uv):
        layers.append(acc.adds(chart.to3d(ruv), "ear" if k >= k_head else "head"))
    n = len(loop)
    for k in range(len(layers) - 1):
        lo, hi = layers[k], layers[k + 1]
        for i in range(n):
            j = (i + 1) % n
            acc.quad(lo[i], lo[j], hi[j], hi[i], part)
    inner = layers[-1]
    iuv = rings_uv[-1]
    c = corner_at
    sides_uv = [iuv[c[0]:c[1] + 1], iuv[c[1]:c[2] + 1], iuv[c[2]:c[3] + 1], np.vstack((iuv[c[3]:], iuv[:1]))]
    sides_id = [inner[c[0]:c[1] + 1], inner[c[1]:c[2] + 1], inner[c[2]:c[3] + 1], inner[c[3]:] + inner[:1]]
    g = grid_points(sides_uv)
    cap = np.full((ba + 1, bb + 1), -1, dtype=np.int64)
    cap[:, 0] = sides_id[0]
    cap[ba, :] = sides_id[1]
    cap[:, bb] = sides_id[2][::-1]
    cap[0, :] = sides_id[3][::-1]
    for i in range(1, ba):
        for j in range(1, bb):
            cap[i, j] = acc.add(chart.to3d(g[i, j][None])[0], "ear")
    for i in range(ba):
        for j in range(bb):
            acc.quad(cap[i, j], cap[i + 1, j], cap[i + 1, j + 1], cap[i, j + 1], part)
    return {"block": (i0, i1, j0, j1), "spokes": n, "rings": len(layers) - 1, "cap": (ba, bb)}


# --------------------------------------------------------------------------- neck, chest and pedestal


def _graded(segs: list[np.ndarray], perim_fn, n_spokes: int, scale: float = 1.0, turn_deg: float = 15.0) -> np.ndarray:
    """Row places (fractions 0..1) along one stretch between two key rings, so rows are about as tall as the ring's
    quads are wide there: segs[i] is spoke i's (points, arc) of the stretch."""
    u = np.linspace(0.0, 1.0, 41)
    pts = np.stack([at_arc(p, a, a[0] + u * (a[-1] - a[0])) for p, a in segs])  # (spokes, 41, 3)
    ring_len = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=2).sum(0)
    seg_len = np.mean([a[-1] - a[0] for _p, a in segs])
    h = ring_len / n_spokes * scale
    density = seg_len / np.maximum(h, 1e-9)
    # Round profiles (a moulding's torus) need rows by how far the surface turns, not only by size: one row per
    # `turn_deg` of turning along the spoke, so no quad chords a bend.
    steps = np.diff(pts, axis=1)  # (spokes, 40, 3)
    real = np.linalg.norm(steps, axis=2) > 1e-4 * max(seg_len, 1e-12)  # a step of no length has no direction
    tang = _unit(steps)
    cos = np.clip((tang[:, 1:] * tang[:, :-1]).sum(-1), -1, 1)
    turn = np.where(real[:, 1:] & real[:, :-1], np.degrees(np.arccos(cos)), 0.0).mean(0)  # (39,)
    turn_rate = np.concatenate(([turn[0]], turn, [turn[-1]])) / (u[1] - u[0])
    density = np.maximum(density, turn_rate / turn_deg)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(u))))
    rows = max(1, int(round(cum[-1])))
    return np.interp(np.linspace(0.0, cum[-1], rows + 1), cum, u)


def build_body(acc: _Acc, co, tris, top: list[int], spec: dict, h: float) -> dict:
    """Ring stack from the head's bottom loop `top` down the neck, chest and pedestal to a grid on the bottom."""
    from .refill import grid_points

    axis = tuple(spec.get("axis", (0.0, 0.0)))
    o = np.array([axis[0], axis[1], 0.0])
    T = acc.pts(top)
    theta = np.arctan2(T[:, 1] - o[1], T[:, 0] - o[0])
    steps = np.diff(np.unwrap(np.concatenate((theta, theta[:1]))))
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("body: the head's bottom loop does not go once round the axis")
    n = len(top)
    profs = [profile(co, tris, float(t), axis) for t in theta]
    # Key rings on a reference profile: the end of the flat bottom, hard edges and widest points of the pedestal.
    ref_t = float(spec.get("reference_theta", theta[0]))
    RP, RN, RA = profile(co, tris, ref_t, axis)
    e = np.array([math.cos(ref_t), math.sin(ref_t), 0.0])
    rr = (RP - o) @ e
    stem_top_z = float(spec["stem_top_z"])
    keys_rz = []
    flat = np.flatnonzero(RN[:, 2] > -0.95)
    if len(flat):
        keys_rz.append((rr[flat[0]], RP[flat[0], 2]))
    for _s, _ang, p in corners_rz(RP, axis, ref_t, spec.get("crease_degrees", 30.0)):
        if p[1] < stem_top_z - 0.004:
            keys_rz.append((p[0], p[1]))
    for i in range(1, len(RP) - 1):
        if RP[i, 2] < stem_top_z - 0.004 and rr[i] > rr[i - 1] and rr[i] >= rr[i + 1] and RP[i, 2] > 0.002:
            keys_rz.append((rr[i], RP[i, 2]))
    keys_rz.sort(key=lambda q: RA[int(np.argmin((rr - q[0]) ** 2 + (RP[:, 2] - q[1]) ** 2))])
    merged: list = []
    for q in keys_rz:
        if merged and math.hypot(q[0] - merged[-1][0], q[1] - merged[-1][1]) < 0.003:
            continue
        merged.append(q)
    keys_rz = merged
    stem_rz = np.asarray(spec["stem_top_rz"], float)
    per_spoke = []
    for i, (P, N, A) in enumerate(profs):
        th = float(theta[i])
        ei = np.array([math.cos(th), math.sin(th), 0.0])
        s_top = arc_of_nearest(P, A, T[i])
        ks = [arc_of_nearest(P, A, o + ei * r + np.array([0, 0, z]), s_top) for r, z in keys_rz]
        # Stem top: the sharpest corner near the reference place.
        cands = [(s, ang, p) for s, ang, p in corners_rz(P, axis, th, 30.0) if abs(p[0] - stem_rz[0]) < 0.015 and abs(p[1] - stem_rz[1]) < 0.03]
        s_stem = max(cands, key=lambda q: q[1])[0] if cands else arc_of_nearest(P, A, o + ei * stem_rz[0] + np.array([0, 0, stem_rz[1]]), s_top)
        # Chest rim: the end of the downward-facing underside after the stem top.
        segs_mid = 0.5 * (A[:-1] + A[1:])
        step = np.diff(P, axis=0)
        outward = (step @ ei) > 0.5 * np.abs(step[:, 2])  # the underside runs out from the stem, not up a cut face
        under = (N[:, 2] < -0.3) & outward
        first = np.flatnonzero(under & (segs_mid > s_stem) & (segs_mid < s_stem + 0.03))
        if len(first):
            k = int(first[0])
            while k + 1 < len(N) and under[k + 1]:
                k += 1
            s_rim = float(A[k + 1])
        else:
            s_rim = s_stem + 0.01
        arcs = [0.0] + ks + [s_stem, s_rim, s_top]
        fixed = [arcs[0]]
        for s in arcs[1:]:
            fixed.append(max(s, fixed[-1] + 1e-4))
        per_spoke.append(fixed)
    K = np.asarray(per_spoke)  # (spokes, keys)
    # Rings: from the head's loop down, stretch by stretch between key rings, rows graded by the ring size.
    arcs_list = [K[:, -1]]
    for k in range(K.shape[1] - 1, 1, -1):
        segs = []
        for i, (P, _N, A) in enumerate(profs):
            ss = np.linspace(K[i, k - 1], K[i, k], 25)
            segs.append((at_arc(P, A, ss), ss))
        below_stem = k <= K.shape[1] - 3  # stretches of the turned pedestal: plain runs, longer quads are fine there
        fr = _graded(segs, None, n, float(spec.get("pedestal_row_scale" if below_stem else "row_scale", 1.0)), float(spec.get("turn_deg", 15.0)))
        for f in fr[::-1][1:]:
            arcs_list.append(K[:, k - 1] + f * (K[:, k] - K[:, k - 1]))
    # Fit: on each spoke, the ring corner nearest a hard edge the spoke crosses slides along the spoke onto it, so
    # quads meet at the crease instead of cutting the corner off (fit by sliding, never changing the layout).
    R = np.asarray(arcs_list)  # (rings, spokes), arc length falls from the top ring down
    snapped = 0
    for i, (Pp, _N, A) in enumerate(profs):
        for c, _ang, _rz in corners_rz(Pp, axis, float(theta[i]), float(spec.get("snap_degrees", 35.0))):
            k = int(np.argmin(np.abs(R[1:-1, i] - c))) + 1
            lo, hi = R[k + 1, i], R[k - 1, i]
            if lo < c < hi and abs(R[k, i] - c) < 0.5 * min(hi - R[k, i], R[k, i] - lo) + 0.5 * abs(R[k, i] - c):
                if min(c - lo, hi - c) > 0.2 * (hi - lo) / 2:
                    R[k, i] = c
                    snapped += 1
    arcs_list = list(R)
    layers = [top]
    for ring in arcs_list[1:]:
        pts = np.stack([at_arc(P, A, s)[0] for (P, _N, A), s in zip(profs, ring)])
        layers.append(acc.adds(pts, "body"))
    for k in range(len(layers) - 1):
        lo, hi = layers[k], layers[k + 1]
        for i in range(n):
            j = (i + 1) % n
            acc.quad(lo[i], lo[j], hi[j], hi[i], "body")
    # Bottom grid.
    last = layers[-1]
    ca = n // 4
    cb = n // 2 - ca
    c = [0, ca, ca + cb, 2 * ca + cb]
    lp = acc.pts(last)
    sides_pts = [lp[c[0]:c[1] + 1], lp[c[1]:c[2] + 1], lp[c[2]:c[3] + 1], np.vstack((lp[c[3]:], lp[:1]))]
    sides_id = [last[c[0]:c[1] + 1], last[c[1]:c[2] + 1], last[c[2]:c[3] + 1], last[c[3]:] + last[:1]]
    g = grid_points(sides_pts)
    cap = np.full((ca + 1, cb + 1), -1, dtype=np.int64)
    cap[:, 0] = sides_id[0]
    cap[ca, :] = sides_id[1]
    cap[:, cb] = sides_id[2][::-1]
    cap[0, :] = sides_id[3][::-1]
    zb = float(np.mean(lp[:, 2]))
    for i in range(1, ca):
        for j in range(1, cb):
            q = g[i, j].copy()
            q[2] = zb
            cap[i, j] = acc.add(q, "body")
    for i in range(ca):
        for j in range(cb):
            acc.quad(cap[i, j], cap[i + 1, j], cap[i + 1, j + 1], cap[i, j + 1], "bottom")
    return {"spokes": n, "rings": len(layers), "snapped_to_creases": snapped, "keys_rz": [(round(float(r), 4), round(float(z), 4)) for r, z in keys_rz], "cap": (ca, cb)}


# --------------------------------------------------------------------------- the whole bust


def orient(points: np.ndarray, faces: list) -> list:
    """Wind every quad the same way as its neighbours, then outwards (positive volume)."""
    owner: dict[tuple[int, int], list[int]] = {}
    for k, f in enumerate(faces):
        for i in range(4):
            owner.setdefault((min(f[i], f[(i + 1) % 4]), max(f[i], f[(i + 1) % 4])), []).append(k)
    out = [tuple(f) for f in faces]
    done = np.zeros(len(faces), bool)
    for seed in range(len(faces)):
        if done[seed]:
            continue
        done[seed] = True
        stack = [seed]
        while stack:
            k = stack.pop()
            f = out[k]
            for i in range(4):
                a, b = f[i], f[(i + 1) % 4]
                for m in owner[(min(a, b), max(a, b))]:
                    if done[m]:
                        continue
                    g = out[m]
                    same = any(g[j] == a and g[(j + 1) % 4] == b for j in range(4))
                    out[m] = tuple(g[::-1]) if same else g
                    done[m] = True
                    stack.append(m)
    p = np.asarray(points)
    vol = sum(float(np.dot(p[f[0]], np.cross(p[f[1]], p[f[2]])) + np.dot(p[f[0]], np.cross(p[f[2]], p[f[3]]))) for f in out)
    return out if vol > 0 else [tuple(f[::-1]) for f in out]


def slide3d(points: np.ndarray, faces: np.ndarray, movable: np.ndarray, project, rounds: int = 12, reach: float = 0.45) -> np.ndarray:
    """Quads that fold or bend past 60 degrees: slide each movable corner towards each of its mesh neighbours, put it
    back on the source (`project(ids, points)`), and keep the spot where the worst of its quads is best. The idea of
    patchfill.slide, on points that live on the source rather than on a flat chart."""
    from .patch import quad_quality

    P = points.copy()
    users = [[] for _ in range(len(P))]
    nb = [set() for _ in range(len(P))]
    for i, f in enumerate(faces.tolist()):
        for k, v in enumerate(f):
            users[v].append(i)
            nb[v].update((f[k - 1], f[(k + 1) % 4]))
    t = np.linspace(0.05, reach, 8)
    for _ in range(rounds):
        bad = quad_quality(P[faces]) <= 0.0
        if not bad.any():
            break
        moved = False
        for v in np.unique(faces[bad]).tolist():
            if not movable[v]:
                continue
            mine = faces[users[v]]
            keep = P[v].copy()
            best, best_q = keep, float(quad_quality(P[mine]).min())
            for w in sorted(nb[v]):
                cand = project(np.full(len(t), v), keep[None] + t[:, None] * (P[w] - keep)[None])
                for q in cand:
                    P[v] = q
                    s = float(quad_quality(P[mine]).min())
                    if s > best_q + 1e-9:
                        best, best_q = q.copy(), s
            P[v] = best
            moved |= not np.array_equal(best, keep)
        if not moved:
            break
    return P


def fit_sag(points: np.ndarray, faces: np.ndarray, movable: np.ndarray, near: Nearest, tolerance: float, rounds: int = 4, reach: float = 0.45) -> tuple[np.ndarray, int]:
    """Quads whose middle sags off the source by more than `tolerance` (a crease cut across): slide their movable
    corners along their own mesh lines to where the middles and side midpoints of their quads lie closest to the
    source, never folding a quad. Fit by sliding: the layout does not change. Returns (points, corners moved)."""
    from .patch import quad_quality

    P = points.copy()
    users = [[] for _ in range(len(P))]
    nb = [set() for _ in range(len(P))]
    for i, f in enumerate(faces.tolist()):
        for k, v in enumerate(f):
            users[v].append(i)
            nb[v].update((f[k - 1], f[(k + 1) % 4]))

    def samples(q):
        c = P[q]
        return np.concatenate((c.mean(1), 0.5 * (c + np.roll(c, -1, axis=1)).reshape(-1, 3)))

    def sag(q):
        s = samples(q)
        return float((np.linalg.norm(near.project(s) - s, axis=1) ** 2).sum())

    t = np.linspace(0.1, reach, 5)
    moved_total = 0
    for _ in range(rounds):
        mid = P[faces].mean(1)
        bad = np.linalg.norm(near.project(mid) - mid, axis=1) > tolerance
        verts = [v for v in np.unique(faces[bad]).tolist() if movable[v]]
        moved = 0
        for v in verts:
            mine = faces[users[v]]
            keep = P[v].copy()
            best, best_c = keep, sag(mine)
            for w in sorted(nb[v]):
                for q in near.project(keep[None] + t[:, None] * (P[w] - keep)[None]):
                    P[v] = q
                    if quad_quality(P[mine]).min() <= 0.0:
                        continue
                    c = sag(mine)
                    if c < best_c - 1e-14:
                        best, best_c = q.copy(), c
            P[v] = best
            moved += not np.array_equal(best, keep)
        moved_total += moved
        if not moved:
            break
    return P, moved_total


def build(co, tris, face: dict, landmarks: dict, spec: dict, h: float) -> dict:
    """The whole bust round a built face (`face` from patchfill.build). `spec` holds the hand-given head places
    (centre, back-top and nape corners as longitude and latitude, ears) and the pedestal's reference places; `h` is
    the edge size wanted on scalp and neck."""
    from .patch import boundary_loops

    co = np.asarray(co, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    acc = _Acc()
    for p in face["co"]:
        acc.add(p, "face")
    for k, f in enumerate(face["faces"]):
        acc.quad(*f, "face:" + str(face["face_patch"][k]))
    loops, _ = boundary_loops([tuple(f) for f in face["faces"]], np.arange(len(face["faces"])))
    loop = list(max(loops, key=len))
    nodes = face["nodes"]
    frame = HeadFrame(spec["head_centre"], landmarks["eye_L"], landmarks["eye_R"])
    shell = Shell(co, tris, frame.c)
    s0 = loop.index(nodes["F1o_L"])
    loop = loop[s0:] + loop[:s0]
    pos = {k: loop.index(nodes[k]) for k in ("F1o_R", "Q5o_R", "Q5o_L")}
    if not pos["F1o_R"] < pos["Q5o_R"] < pos["Q5o_L"]:
        loop = [loop[0]] + loop[1:][::-1]
        pos = {k: loop.index(nodes[k]) for k in ("F1o_R", "Q5o_R", "Q5o_L")}
    n_all = len(loop)
    spans = [(0, pos["F1o_R"]), (pos["F1o_R"], pos["Q5o_R"]), (pos["Q5o_R"], pos["Q5o_L"]), (pos["Q5o_L"], 0)]
    P = acc.pts(loop)

    def span_len(i0, i1):
        idx = [(i0 + k) % n_all for k in range((i1 - i0) % n_all + 1)]
        return float(np.linalg.norm(np.diff(P[idx], axis=0), axis=1).sum())

    fine = [(i1 - i0) % n_all for i0, i1 in spans]
    hb = float(spec.get("band_edge", 1.0)) * h
    side = _counts_band(fine[1], 0.5 * (span_len(*spans[1]) + span_len(*spans[3])), hb)
    jaw_h = hb * float(spec.get("jaw_edge", 1.0))  # the neck under the jaw is narrower than the jaw line: coarser there
    coarse = [_counts_band(fine[0], span_len(*spans[0]), hb), side, _counts_band(fine[2], span_len(*spans[2]), jaw_h), side]
    face_dir = _unit(np.asarray(landmarks["nose_tip"], float) - frame.c)
    outer, rng = build_band(acc, shell, loop, spans, coarse, float(spec.get("band_width", 1.4)) * h, face_dir)
    iFR, iQR, iQL = rng[0][1], rng[1][1], rng[2][1]
    top, sideR, jaw, sideL = _run(outer, 0, iFR), _run(outer, iFR, iQR), _run(outer, iQR, iQL), _run(outer, iQL, 0)
    t_cnt, s_cnt = len(top) - 1, len(sideL) - 1

    def node(lon, lat):
        return acc.add(shell.point(frame.direction(lon, lat))[0], "head")

    lonP, latP = spec["back_top"]
    lonN, latN = spec["nape"]
    PL, PR, NL, NR = node(lonP, latP), node(-lonP, latP), node(lonN, latN), node(-lonN, latN)

    def curve(a, b, n):
        pts = _shell_curve(shell, acc.p[a], acc.p[b], n)
        return [a] + acc.adds(pts[1:-1], "head") + [b]

    def length(a, b):
        return float(np.linalg.norm(np.diff(_shell_curve(shell, acc.p[a], acc.p[b], 40), axis=0), axis=1).sum())

    d_cnt = max(2, int(round(0.5 * (length(outer[0], PL) + length(outer[iFR], PR)) / h)))
    d_low = max(2, int(round(0.5 * (length(outer[iQL], NL) + length(outer[iQR], NR)) / h)))
    d_cnt = int(round(0.5 * (d_cnt + d_low)))
    crownL, crownR = curve(outer[0], PL, d_cnt), curve(outer[iFR], PR, d_cnt)
    backtop = curve(PL, PR, t_cnt)
    backL, backR = curve(PL, NL, s_cnt), curve(PR, NR, s_cnt)
    n0L, n0R = curve(outer[iQL], NL, d_cnt), curve(outer[iQR], NR, d_cnt)
    n0back = curve(NL, NR, t_cnt)
    rev = list.__reversed__
    grids = {
        "crown": fill_grid(acc, shell, [top, crownR, list(rev(backtop)), list(rev(crownL))], "crown"),
        "side_L": fill_grid(acc, shell, [list(rev(sideL)), n0L, list(rev(backL)), list(rev(crownL))], "side_L"),
        "side_R": fill_grid(acc, shell, [sideR, n0R, list(rev(backR)), list(rev(crownR))], "side_R"),
        "back": fill_grid(acc, shell, [backtop, backR, list(rev(n0back)), list(rev(backL))], "back"),
    }
    neck_top = jaw + n0L[1:] + n0back[1:] + list(rev(n0R))[1:-1]
    held = np.zeros(len(acc.p), bool)
    held[neck_top] = True
    held[[outer[0], outer[iFR], outer[iQR], outer[iQL], PL, PR, NL, NR]] = True
    free = (np.asarray(acc.region) == "head") & ~held
    relax_on_shell(acc, shell, free, int(spec.get("relax_rounds", 20)))
    ears = {}
    for ear in spec.get("ears", []):
        ears[ear["side"]] = insert_ear(acc, co, tris, grids["side_" + ear["side"]], ear, h, "ear_" + ear["side"])
    body = build_body(acc, co, tris, neck_top, spec["body"], h)
    # Tidy: drop points no quad uses, wind outwards, slide folded quads.
    used = np.unique(np.asarray(acc.faces).ravel())
    remap = np.full(len(acc.p), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    pts = np.asarray(acc.p)[used]
    region = np.asarray(acc.region)[used]
    faces = [tuple(int(remap[v]) for v in f) for f in acc.faces]
    faces = orient(pts, faces)
    near = Nearest(co, tris)

    def project(ids, q):
        out = np.empty_like(q)
        on_shell = region[ids] == "head"
        if on_shell.any():
            out[on_shell] = shell.point(q[on_shell] - shell.c)
        if (~on_shell).any():
            out[~on_shell] = near.project(q[~on_shell])
        return out

    F = np.asarray(faces, dtype=np.int64)
    body_free = np.isin(region, spec.get("fit_regions", ["body"]))
    body_free[np.asarray(remap)[neck_top]] = False
    pts, fitted = fit_sag(pts, F, body_free, near, float(spec.get("sag_tolerance", 0.15)) * h, int(spec.get("fit_rounds", 4)))
    pts = slide3d(pts, F, region != "face", project, int(spec.get("slide_rounds", 12)))
    counts = {"fitted": fitted, "band": coarse, "band_fine": fine, "t": t_cnt, "s": s_cnt, "d": d_cnt, "neck": len(neck_top)}
    return {"co": pts, "faces": faces, "region": region, "part": list(acc.part), "counts": counts, "ears": ears, "body": body}
