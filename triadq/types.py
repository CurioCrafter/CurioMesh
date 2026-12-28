# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2025-2026 Andrew Rainsberger and CurioMesh contributors

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import chain
from types import SimpleNamespace
from typing import Iterable

import numpy as np


Face = tuple[int, ...]
UVFace = tuple[int, ...]


class FlatFaces(Sequence):
    """A list of faces held as two arrays: a tenth of the memory of a Python list of tuples, and it reads like one.

    Face `k` is `flat[indptr[k]:indptr[k + 1]]`. Reading one builds its tuple, so loops over a big mesh should use the arrays.
    """

    __slots__ = ("indptr", "flat")

    def __init__(self, indptr: np.ndarray, flat: np.ndarray):
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int64)
        self.flat = np.ascontiguousarray(flat, dtype=np.int64)

    @classmethod
    def of(cls, faces) -> FlatFaces:
        if isinstance(faces, cls):
            return faces
        sizes = np.fromiter(map(len, faces), dtype=np.int64, count=len(faces))
        indptr = np.zeros(len(faces) + 1, dtype=np.int64)
        np.cumsum(sizes, out=indptr[1:])
        return cls(indptr, np.fromiter(chain.from_iterable(faces), dtype=np.int64, count=int(indptr[-1])))

    def take(self, ids) -> FlatFaces:
        """These faces, in this order."""
        ids = np.asarray(ids, dtype=np.int64)
        sizes = self.indptr[ids + 1] - self.indptr[ids]
        ends = np.concatenate(([0], np.cumsum(sizes)))
        return FlatFaces(ends, self.flat[np.repeat(self.indptr[ids] - ends[:-1], sizes) + np.arange(ends[-1])])

    def __len__(self) -> int:
        return len(self.indptr) - 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[k] for k in range(*index.indices(len(self)))]
        index = index + len(self) if index < 0 else index
        return tuple(self.flat[self.indptr[index] : self.indptr[index + 1]].tolist())

    def __iter__(self):
        for start in range(0, len(self), 65536):
            ends = self.indptr[start : start + 65537].tolist()
            values = self.flat[ends[0] : ends[-1]].tolist()
            base = ends[0]
            for a, b in zip(ends[:-1], ends[1:]):
                yield tuple(values[a - base : b - base])

    def __eq__(self, other) -> bool:
        return list(self) == list(other)


def corners_of(faces, ids) -> np.ndarray:
    """The corners of these faces one after another, as one array (by the arrays alone when `faces` is a FlatFaces)."""
    ids = np.asarray(ids, dtype=np.int64)
    if isinstance(faces, FlatFaces):
        sizes = np.diff(faces.indptr)[ids]
        ends = np.cumsum(sizes)
        return faces.flat[np.repeat(faces.indptr[ids] - (ends - sizes), sizes) + np.arange(int(ends[-1]) if len(ends) else 0)]
    return np.fromiter((v for f in ids.tolist() for v in faces[f]), dtype=np.int64)


def doubled(faces) -> np.ndarray:
    """True for each face an earlier one already is: the same corners, wound the same way. Back to back faces are no doubles."""
    faces = FlatFaces.of(faces)
    sizes = np.diff(faces.indptr)
    out = np.zeros(len(faces), dtype=bool)
    for size in np.unique(sizes[sizes > 0]).tolist():
        ids = np.flatnonzero(sizes == size)
        corners = faces.flat[faces.indptr[ids][:, None] + np.arange(size)]
        turn = (corners.argmin(axis=1)[:, None] + np.arange(size)) % size  # from the lowest corner on
        corners = np.take_along_axis(corners, turn, axis=1)
        order = np.lexsort(corners.T[::-1])  # stable, so the first of each group stays
        out[ids[order[1:]]] = (corners[order[1:]] == corners[order[:-1]]).all(axis=1)
    return out


@dataclass(slots=True)
class MeshData:
    vertices: np.ndarray
    faces: list[Face]
    face_materials: list[str] = field(default_factory=list)
    uvs: np.ndarray | None = None
    face_uvs: list[UVFace] | None = None
    name: str = "mesh"

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError("vertices must be an (N, 3) array")
        self.faces = [tuple(int(i) for i in face) for face in self.faces if len(face) >= 3]
        if not self.face_materials:
            self.face_materials = ["default"] * len(self.faces)
        if len(self.face_materials) != len(self.faces):
            raise ValueError("face_materials length must match faces")
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float64)
            if self.uvs.ndim != 2 or self.uvs.shape[1] != 2:
                raise ValueError("uvs must be an (N, 2) array")
        if self.face_uvs is not None and len(self.face_uvs) != len(self.faces):
            raise ValueError("face_uvs length must match faces")

    @property
    def face_count(self) -> int:
        return len(self.faces)

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    def copy_with(
        self,
        *,
        vertices: np.ndarray | None = None,
        faces: Iterable[Face] | None = None,
        face_materials: Iterable[str] | None = None,
        face_uvs: Iterable[UVFace] | None = None,
        name: str | None = None,
    ) -> MeshData:
        next_faces = list(faces) if faces is not None else list(self.faces)
        next_materials = (
            list(face_materials)
            if face_materials is not None
            else list(self.face_materials[: len(next_faces)])
        )
        if len(next_materials) < len(next_faces):
            next_materials.extend(["default"] * (len(next_faces) - len(next_materials)))
        return MeshData(
            vertices=np.array(vertices if vertices is not None else self.vertices, dtype=np.float64),
            faces=next_faces,
            face_materials=next_materials,
            uvs=None if self.uvs is None else np.array(self.uvs, dtype=np.float64),
            face_uvs=list(face_uvs) if face_uvs is not None else (None if self.face_uvs is None else list(self.face_uvs)),
            name=name or self.name,
        )


def face_edges(face: Face) -> list[tuple[int, int]]:
    return [
        tuple(sorted((face[i], face[(i + 1) % len(face)])))
        for i in range(len(face))
    ]


def failure(exc: BaseException) -> str:
    """What went wrong, for a message the user sees: never blank, as some exceptions carry no text."""
    text = str(exc).strip() or ("the computer ran out of memory" if isinstance(exc, MemoryError) else "a step hit something in this model it can't handle")
    return f"{text} ({type(exc).__name__})"


def real_points(points, faces) -> np.ndarray:
    """The points as floats, or a ValueError in words when a face uses one that is not at a real position (NaN or infinite).

    One such point that no face uses does no harm once it is moved onto a point that one does, so that is done, on a copy.
    """

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    odd = ~np.isfinite(points).all(axis=1)
    if not odd.any():
        return points
    used = np.unique(FlatFaces.of(faces).flat)
    if odd[used].any():
        raise ValueError(f"{int(odd[used].sum())} points of this mesh are not at a real position (their coordinates are not numbers). Delete them in Edit Mode and try again.")
    points = points.copy()
    points[odd] = points[used[0]] if len(used) else 0.0
    return points


def without_strays(points: np.ndarray, faces) -> np.ndarray:
    """The points, with every one that no face uses moved onto one that a face does (on a copy), so a stray point far away can't
    make the mesh look tiny to whatever measures its size. The numbering stays."""

    flat = FlatFaces.of(faces).flat
    stray = np.ones(len(points), dtype=bool)
    stray[flat] = False
    if not len(flat) or not stray.any():
        return points
    points = points.copy()
    points[stray] = points[flat[0]]
    return points


class Cancelled(Exception):
    """Raised inside a long step when the job that runs it was stopped."""


_cancel = SimpleNamespace()  # the current stopping check (see cancel_with)


def cancel_with(check) -> None:
    """Make `check_cancelled()` raise `Cancelled` once `check()` is true. None switches it off."""
    _cancel.check = check


def check_cancelled() -> None:
    """A stopping point for long loops: free when nobody asked for cancelling."""
    check = getattr(_cancel, "check", None)
    if check is not None and check():
        raise Cancelled()


def drain(steps):
    """Run a `*_steps` generator (one that yields between slices of its work) to its end in one go; its result."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def cancel_steps(steps, check):
    """Generator: `steps` with `check_cancelled()` raising once `check()` is true while each slice runs (off between slices)."""
    try:
        while True:
            cancel_with(check)
            try:
                next(steps)
            except StopIteration as done:
                return done.value
            finally:
                cancel_with(None)
            yield
    finally:
        steps.close()
