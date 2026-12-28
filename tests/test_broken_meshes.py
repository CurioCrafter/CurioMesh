# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Feed broken meshes (`broken_meshes.py`) to every part of triadq that takes a mesh.

A result whose claims hold passes, and so does a refusal in words. Any other exception, a call over SLOW seconds, or a
bad mesh reported as good fails. Longer run: `CURIOMESH_BROKEN_ROUNDS=500 python tests/test_broken_meshes.py`;
CURIOMESH_BROKEN_SEED picks other meshes and CURIOMESH_BROKEN_ONLY only the entry points with that text in their name.
"""

from __future__ import annotations

import _thread
from collections import Counter
import linecache
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
import unittest
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import broken_meshes  # noqa: E402
from triadq import autofix, checks, engine, fieldmesh, flatquad, hardsurf, issues, loopscore, organize, parts, patch, patterns, primitives, quadreduce, refill, segment, shading, smoothgrid, special, strips, topology, trial, uvflat, uvnew, uvscore  # noqa: E402
from triadq.io import read_obj, write_obj  # noqa: E402
from triadq.types import FlatFaces, MeshData, real_points, without_strays  # noqa: E402

SLOW = 20.0  # seconds of work (processor time, so a busy machine fails nothing)
# (Entry point, fault) pairs that still take longer than SLOW without the native core. They end, and Stop works on them, but they miss the mark, so
# they are listed here and not hidden: CURIOMESH_BROKEN_KNOWN=1 runs them too.
KNOWN = {
    ("field_rows", "long_thin"): "needles 10,000 times longer than wide are cut into 1.4 million pieces for 40 quads (fieldmesh.split_long_edges)",
    ("uv_page", "zero_area"): "charts holding faces without area are flattened to the last step in every trial merge (uvchart.evaluate)",
}
PACKAGE = str(Path(engine.__file__).resolve().parents[1])


class Bad(AssertionError):
    pass


def sound(co, faces, finite: bool, quads: bool = False, some: bool = True):
    """Raise `Bad` unless this is a mesh Blender can hold (and, with `quads`, the all-quad mesh it was said to be)."""
    co = np.asarray(co, dtype=float).reshape(-1, 3)
    if some and not len(faces):
        raise Bad("no faces, reported as a success")
    flat = np.array([v for f in faces for v in f], dtype=np.int64)
    if len(flat) and (flat.min() < 0 or flat.max() >= len(co)):
        raise Bad("a corner number is out of range")
    if any(len(f) < 3 or len(set(f)) != len(f) for f in faces):
        raise Bad("a face repeats a corner")
    if len(flat) and not np.isfinite(co[flat]).all():
        raise Bad("a coordinate is not a number" if finite else "NaN in, NaN out, reported as a success")
    if quads:
        uses = Counter(tuple(sorted((f[k], f[(k + 1) % len(f)]))) for f in faces for k in range(len(f)))
        if any(len(f) != 4 for f in faces) or max(uses.values(), default=0) > 2:
            raise Bad("reported as verified quads, and is not")


def arrays(faces):
    flat = FlatFaces.of(faces)
    return flat.indptr, flat.flat


def nearest(co, faces):
    """points -> (nearest face, its middle), by looking at every face."""
    middles = np.array([co[list(f)].mean(axis=0) for f in faces])

    def ask(points):
        gap = np.asarray(points, dtype=float).reshape(-1, 1, 3) - middles[None]
        at = np.argmin((gap * gap).sum(axis=2), axis=1)
        return at, middles[at]

    return ask


# ------------------------------------------------------------------ entry points: name -> call(corners, faces, finite)
ENTRIES = {}


def entry(call):
    ENTRIES[call.__name__] = call
    return call


def solved(out, report, finite):
    if report.success:
        sound(out.vertices, out.faces, finite, report.quad_only_verified)


@entry
def remesh(co, faces, finite):
    solved(*engine.remesh_mesh(MeshData(co, faces), engine.RemeshOptions(seed_count=2)), finite)


@entry
def remesh_all_quads(co, faces, finite):
    solved(*engine.remesh_mesh(MeshData(co, faces), engine.RemeshOptions(seed_count=1, force_quads=True)), finite)


@entry
def remesh_curvature(co, faces, finite):
    solved(*engine.remesh_mesh(MeshData(co, faces), engine.RemeshOptions(seed_count=1, field_mode="CURVATURE", max_pairing=True)), finite)


@entry
def pair_and_close(co, faces, finite):
    out, report = flatquad.pair_and_close(MeshData(co, faces))
    solved(out, report, finite)
    if report.success and any(len(f) != 4 for f in out.faces):
        raise Bad("closed, and not all quads")


@entry
def pair_and_close_keeping_quads(co, faces, finite):
    out, report = flatquad.pair_and_close(MeshData(co, faces), seed_count=1, keep_quads=True, join_triangles=True, merge_triangles=True)
    solved(out, report, finite)


@entry
def pair_in_chunks(co, faces, finite):
    out, report = flatquad.pair_and_close(MeshData(co, faces), seed_count=1, chunk_faces=20)
    solved(out, report, finite)


@entry
def flat_quads(co, faces, finite):
    out, report, solver = flatquad.flat_quad_remesh(MeshData(co, faces))
    solved(out, solver, finite)


@entry
def flat_regions(co, faces, finite):
    out, _report = flatquad.flatten_regions(MeshData(co, faces))
    if finite:
        flatquad.make_closable(out)


@entry
def closable(co, faces, finite):
    out, _added = flatquad.make_closable(MeshData(co, faces))
    sound(out.vertices, out.faces, finite, some=False)


@entry
def split_fans(co, faces, finite):
    topology.split_non_manifold_vertex_fans(MeshData(co, faces))


@entry
def topology_numbers(co, faces, finite):
    numbers = topology.topology_summary(MeshData(co, faces))
    if numbers.all_quads:
        sound(co, faces, finite, quads=True)


@entry
def close_by_corners(co, faces, finite):
    out = topology.quad_only_closure(MeshData(co, faces))
    sound(out.vertices, out.faces, finite, quads=True)


@entry
def close_by_paths(co, faces, finite):
    out = topology.parity_path_quad_closure(MeshData(co, faces))
    sound(out.vertices, out.faces, finite, quads=True)


@entry
def field_rows(co, faces, finite):
    points, quads = fieldmesh.field_quads(co, faces, 40)
    sound(points, quads, finite)
    if fieldmesh.is_clean(points, quads):
        sound(points, quads, finite, quads=True)


@entry
def smooth_grids(co, faces, finite):
    round_ones = smoothgrid.smooth_areas(co, faces)
    creased = smoothgrid.crease_areas(co, faces, round_ones >= 0)
    everything = np.zeros(len(faces), dtype=np.int64)  # as if the whole mesh were one round area
    mesh = MeshData(co, broken_meshes.triangles(faces))
    for labels in (round_ones, creased, everything):
        if len(faces) and labels.max() >= 0:
            out, _report = smoothgrid.grid_areas(mesh, labels, nearest(co, faces), extent=float(np.ptp(without_strays(co, faces), axis=0).max()))
            if finite and all(len(set(f)) == len(f) for f in faces):
                sound(out.vertices, out.faces, finite)


@entry
def polish(co, faces, finite):
    for options in (refill.LOOSE, refill.STRICT):
        refill.polish(MeshData(co, faces), options)


@entry
def fewer_quads(co, faces, finite):
    reducer = quadreduce.quad_reducer(MeshData(co, faces))
    reducer.reduce(max(1, len(faces) // 2)) if hasattr(reducer, "reduce") else None
    reducer.result()


@entry
def loose_triangles(co, faces, finite):
    quadreduce.join_loose_triangles(MeshData(co, faces))
    quadreduce.collapse_loose_triangles(MeshData(co, faces))


@entry
def rebuilt_parts(co, faces, finite):
    kinds = parts.classify(co, faces) if len(faces) else ""
    assert isinstance(kinds, str)
    made = [out for family in special.rebuilds(co, faces) for out in family]
    made += list(parts.rebuilds(co, faces)) + list(hardsurf.rebuilds(co, faces))
    for out in made:
        if out is not None:
            sound(out[0], out[1], finite)


@entry
def simple_shapes(co, faces, finite):
    for fit in primitives.fits(co) if len(co) else ():
        out = primitives.build(fit)
        sound(out[0], out[1], finite)


@entry
def segments(co, faces, finite):
    tree = segment.build(co, faces)
    labels = segment.find(tree, faces, 0.6)
    if len(labels) != len(faces):
        raise Bad("not one part number per face")


@entry
def fill_a_region(co, faces, finite):
    found, _warnings = patch.prepare_regions(co, faces, np.arange(len(faces)) < max(1, len(faces) // 2))
    for ids in found:
        for strategy in ("GRID", "FLOW"):
            out = patch.remesh_region(co, faces, ids, strategy=strategy, seed_count=1)
            if out.ok:
                sound(np.vstack((co, np.asarray(out.points).reshape(-1, 3))), out.faces, finite)


@entry
def defects(co, faces, finite):
    checks.inspect(co, faces, np.zeros(len(faces), dtype=np.int64), pairs=None)  # crossings need Blender's search tree: tests/blender_broken.py


@entry
def issue_finder(co, faces, finite):
    issues.recount(co, faces, co, faces)
    issues.analyse(co, faces)


@entry
def topology_score(co, faces, finite):
    patterns.score(patterns.measure(co, faces))


@entry
def loop_quality(co, faces, finite):
    loopscore.loop_quality(co, faces, with_symmetry=True)


@entry
def organizing(co, faces, finite):
    organize.settle(co, faces)
    organize.poles(co, faces)


@entry
def face_loops(co, faces, finite):
    strips.Strips(co, faces)
    strips.bent(co, faces)


@entry
def smooth_shading(co, faces, finite):
    shading.corner_normals(co, faces)


@entry
def uv_page(co, faces, finite):
    indptr, flat = arrays(faces)
    work = uvnew.NewUVs(co, indptr, flat, settings=uvnew.Settings(out_of_sight=False, hidden_pct=100.0, texture_px=128, time_per_pass=0.3))
    uv = work.run().uv
    if finite and not np.isfinite(uv).all():
        raise Bad("a UV is not a number")


@entry
def uv_numbers(co, faces, finite):
    indptr, flat = arrays(faces)
    uv = co[flat][:, :2]
    uvscore.check(uvscore.mesh(co, indptr, flat, uv), texture_px=128, use_fast=False)
    uvflat.stretch(co, indptr, flat, uv)


@entry
def obj_file(co, faces, finite):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mesh.obj"
        write_obj(MeshData(co, faces), path)
        back = read_obj(path)
    if len(back.faces) != len(faces) or len(back.vertices) != len(co):
        raise Bad("an OBJ file lost something")


TOOLS = sorted({cls for cls, _kinds in autofix.plan(autofix.GROUPS)}, key=lambda cls: cls.__name__)


def tool(cls):
    def run(co, faces, finite):
        ask = nearest(co, faces) if len(faces) else None
        base = trial.make_base(co, faces, project=ask and (lambda points: ask(points)[1]))
        one = cls()
        spots = trial.finish(one.spots(base))
        if trial.finish(one.prepare(base)) or one.check(base):
            return
        for chosen in (spots, None) if spots else (None,):
            if chosen is None and one.picks:
                continue
            made = trial.finish(autofix.propose(cls(), base, {}, chosen))
            cand = made.cand
            if cand is not None and not cand.refusal and cand.co is not None and finite and all(len(set(f)) == len(f) for f in faces):
                sound(cand.co, base.faces if cand.faces is None else cand.faces, finite, some=False)

    return run


ENTRIES.update({f"tool {cls.__name__}": tool(cls) for cls in TOOLS})


def judge(call, co, faces) -> str:
    """ "" when the call passes, else what went wrong and where."""
    before = co.copy()
    began, done = time.process_time(), threading.Event()

    def watch():  # a call that never ends is a failure with a place, not a stuck run
        for _ in range(100):  # at rest and not working: stuck too
            if done.wait(max(1.0, SLOW - (time.process_time() - began))):
                return
            if time.process_time() - began >= SLOW:
                break
        rung.append(1)
        _thread.interrupt_main()

    rung = []
    threading.Thread(target=watch, daemon=True).start()
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            call(co, list(faces), bool(np.isfinite(co).all()))
        done.set()
        wrong = ""
    except KeyboardInterrupt as exc:
        if not rung:  # Ctrl+C
            raise
        ours = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith(PACKAGE)]
        wrong = f"still running after {SLOW:.0f} s at {Path(ours[-1].filename).name}:{ours[-1].lineno} in {ours[-1].name}" if ours else f"over {SLOW:.0f} s"
    except Bad as exc:
        wrong = f"BAD RESULT: {exc}"
    except Exception as exc:
        last = traceback.extract_tb(exc.__traceback__)[-1]
        core = Path(last.filename).name == "turbo.py" and "queries" not in str(exc)  # the compiled core's own refusal has no "raise" line to show
        said = type(exc) is ValueError and str(exc).strip() and last.filename.startswith(PACKAGE) and (core or linecache.getline(last.filename, last.lineno).strip().startswith("raise "))
        ours = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename.startswith(PACKAGE)] or [last]
        wrong = "" if said else f"{type(exc).__name__}: {str(exc)[:120]} at {Path(ours[-1].filename).name}:{ours[-1].lineno} in {ours[-1].name}"
    finally:
        done.set()
    if not wrong and not np.array_equal(before, co, equal_nan=True):
        wrong = "changed the corners it was given"
    return wrong


COSTLY = ("tool RedrawInRows", "uv_page", "field_rows")  # most of the time of the whole run: they see every third mesh unless the long run is on


def find(rounds: int = 0, seed: int = 11, only: str = "", say=None):
    """[(entry point, mesh, what went wrong)] for every pair that fails."""
    failed = []
    for number, (name, co, faces) in enumerate(broken_meshes.cases(seed, rounds)):
        for key, call in ENTRIES.items():
            if key in COSTLY and number % 3 and not rounds and not only:
                continue
            if only in key and (os.environ.get("CURIOMESH_BROKEN_KNOWN") or not any(key == entry and fault in name for entry, fault in KNOWN)):
                if say is not None:
                    say(key, name)
                wrong = judge(call, co, faces)
                if wrong:
                    failed.append((key, name, wrong))
    return failed


class BrokenMeshes(unittest.TestCase):
    def test_every_entry_point_gives_a_result_or_a_refusal(self):
        failed = find(int(os.environ.get("CURIOMESH_BROKEN_ROUNDS", "0")), int(os.environ.get("CURIOMESH_BROKEN_SEED", "11")), os.environ.get("CURIOMESH_BROKEN_ONLY", ""))
        self.assertFalse(failed, "\n" + "\n".join(f"{key} <- {name}: {wrong}" for key, name, wrong in failed))

    def test_the_same_shape_at_another_size_gives_the_same_faces(self):
        # Powers of two change no rounding, so any difference is a fixed length hidden in the code. (Rows of quads do come out a few
        # faces different at other sizes: their solver magnifies the last digit.)
        co, faces = broken_meshes.ball()
        calls = {
            "remesh": lambda p: len(engine.remesh_mesh(MeshData(p, faces), engine.RemeshOptions(seed_count=1))[0].faces),
            "pair_and_close": lambda p: len(flatquad.pair_and_close(MeshData(p, faces))[0].faces),
            "field_quads": lambda p: len(fieldmesh.field_quads(p, faces, 60)[1]),
            "segments": lambda p: int(segment.find(segment.build(p, faces), faces, 0.6).max()),
        }
        for name, call in calls.items():
            with self.subTest(name):
                self.assertEqual([call(co * scale) for scale in (2.0**-13, 2.0**13)], [call(co)] * 2)


class SmallestCases(unittest.TestCase):
    """The smallest mesh behind each fault this file has found, with what must happen now."""

    TRIANGLE = np.array([(0.0, 0, 0), (1, 0, 0), (0, 1, 0)])
    LINE = np.array([(0.0, 0, 0), (1, 0, 0), (2, 0, 0)])

    def test_a_corner_that_is_not_a_number_is_refused_in_words(self):
        bad = self.TRIANGLE.copy()
        bad[2, 1] = np.nan
        for call in (
            lambda: engine.remesh_mesh(MeshData(bad, [(0, 1, 2)])),
            lambda: flatquad.make_closable(MeshData(bad, [(0, 1, 2)])),
            lambda: flatquad.flatten_regions(MeshData(bad, [(0, 1, 2)])),
            lambda: fieldmesh.field_quads(bad, [(0, 1, 2)], 40),
            lambda: segment.build(bad, [(0, 1, 2)]),
            lambda: smoothgrid.smooth_areas(bad, [(0, 1, 2)]),
            lambda: trial.make_base(bad, [(0, 1, 2)]),
        ):
            with self.assertRaisesRegex(ValueError, "not at a real position"):
                call()

    def test_a_stray_point_that_is_not_a_number_does_no_harm(self):
        stray = np.vstack((self.TRIANGLE, [(np.nan, 0, 0)]))
        self.assertTrue(np.isfinite(real_points(stray, [(0, 1, 2)])).all())
        self.assertTrue(np.isnan(stray[3, 0]), "the caller's own points stay as they were")
        self.assertEqual(np.ptp(without_strays(np.vstack((self.TRIANGLE, [(900.0, 0, 0)])), [(0, 1, 2)]), axis=0).max(), 1.0)

    def test_no_faces(self):
        self.assertEqual(len(smoothgrid.smooth_areas(self.TRIANGLE, [])), 0)
        for call in (lambda: fieldmesh.field_quads(self.TRIANGLE, [], 40), lambda: segment.build(self.TRIANGLE, [])):
            with self.assertRaises(ValueError):
                call()

    def test_a_face_flattened_to_a_line_has_no_rows(self):  # used to split its edges until the memory ran out
        with self.assertRaisesRegex(ValueError, "flattened to lines"):
            fieldmesh.field_quads(self.LINE, [(0, 1, 2)], 40)

    def test_a_piece_with_no_thickness_is_no_tube(self):
        self.assertIsNone(special.fit_tube(np.array([(float(k), 0.0, 0.0) for k in range(20)]), [(k, k + 1, k + 2) for k in range(18)]))

    def test_a_region_flattened_to_a_point_is_refused(self):
        co = np.zeros((9, 3))
        out = patch.remesh_region(co, [(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)], np.arange(4), strategy="GRID", seed_count=1)
        self.assertFalse(out.ok)
        self.assertTrue(out.message)

    def test_a_triangle_naming_a_corner_twice_is_left_out(self):
        co = np.vstack((self.TRIANGLE, [(1.0, 1, 0)]))
        out, _report = engine.remesh_mesh(MeshData(co, [(0, 1, 2), (1, 3, 2), (0, 0, 1)]), engine.RemeshOptions(seed_count=1))
        self.assertTrue(out.faces and all(len(set(f)) == len(f) for f in out.faces))

    def test_uvs_far_outside_the_page_take_no_memory(self):  # asked for 233 GiB
        co = np.vstack((self.TRIANGLE, [(1.0, 1, 0)])) * 1e6
        indptr, flat = arrays([(0, 1, 3, 2)])
        uvscore.check(uvscore.mesh(co, indptr, flat, co[flat][:, :2]), texture_px=64, use_fast=False)

    def test_flat_maps_stop_once_rounding_has_the_last_word(self):
        steps = [0]
        matrix = np.diag(np.logspace(0, 14, 40))
        matrix[0, 1:] = matrix[1:, 0] = 1e-3

        def times(x):
            steps[0] += 1
            return matrix @ x

        patch._cg(times, np.ones((40, 2)), np.ones(40), np.zeros((40, 2)), tol=0.0)
        self.assertLess(steps[0], 4000)


if __name__ == "__main__":
    unittest.main()
