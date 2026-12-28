# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Reduce for Games: lighter copies of meshes that already look right, with their textures kept (`gamelod`).

Look first: Preview shows the lighter mesh in place of yours, wearing its own textures. Every size comes from one run of
the reducer, so after the first one a size changes as you drag. Nothing is kept until Apply, one Undo step.

What is on screen always follows the scene's settings (`scene.curiomesh_game`): `Session.pump`, called by a timer, works
out what they ask for and shows it. Ctrl+Z therefore needs nothing of its own but `sync`: Blender puts the settings back,
"a preview is open" among them, and the preview catches up. Slow work runs as `sliced` steps with the arrays on a
worker (`triadq.tasks`), so Blender stays usable; only Blender's own Decimate, the way without the native core, can't.
"""

from __future__ import annotations

import json
import math
import re
import threading
from typing import NamedTuple

import bpy
from bpy.app.handlers import persistent
import numpy as np

from . import gamelod, guided, history, overlay, sliced, turbo
from . import help as helpmod  # main-only
from .translations import tip, tr
from .triadq import seen, tasks

KIND = overlay.GAME
TICK = 0.05  # seconds between looks at the settings
SETTLE = 8  # looks with the same settings before Decimate runs: it works on Blender's own thread
KEPT = 50  # sizes remembered; past this only the ones in the list stay
WIDTH = 36
LIGHT, LOD = "_Light", "_LOD"
GAP_COLOR, GONE_COLOR = (0.18, 0.77, 0.71, 1.0), (1.0, 0.5, 0.05, 1.0)

live: dict = {"session": None, "kept": None, "next": 1, "handler": []}


class Options(NamedTuple):
    """What a run of the reducer depends on besides the sizes."""

    close: float | str  # gamelod's close_gaps
    hold: float  # gamelod's seam_cost
    tiny: float  # loose pieces smaller than this are left out


# --------------------------------------------------------------------------- the work


class Part:
    """One mesh of the selection, and every selected object that shows it at the same scale."""

    def __init__(self, objects):
        obj = objects[0]
        self.names = [o.name for o in objects]
        self.linear = np.array(obj.matrix_world.to_3x3(), dtype=np.float64)
        self.unit = max(map(abs, obj.matrix_world.to_scale())) or 1.0
        self.textured = gamelod._textured(obj)
        self.raw, self.meta = gamelod._raw(obj)
        self.have = len(self.raw[1])
        self.data = self.judge = self.kept = self.more = self.key = None
        self.ended = lambda: False  # whether the open run was told to stop: it then gives no more sizes
        self.gone = np.zeros((0, 3))
        self.tiny, self.most, self.whole, self.seams, self.engine = None, 0, True, 0, "NATIVE"
        self.notes: list[str] = []
        self.run_notes: list[str] = []  # what the open run said: true for every size that comes from it

    def share(self, size, total: int):
        """This mesh's part of a size asked for all of them: the same percent each. A distance is the same for every one."""
        return size if isinstance(size, gamelod.Within) else max(4, round(size * self.have / total))

    def steps(self, options: Options, sizes: list, stopped, say):
        """`sliced` steps: [(report, level) per size], or None once stopped."""

        def later(work):
            return tasks.run(work, "CurioMeshReduce", stopped=stopped)

        if self.data is None:
            say("Reading your mesh")
            ready = yield from later(lambda: self._ready())
            if ready is None:
                return None
            self.data, self.judge = ready
            self.raw = None
        if self.tiny != options.tiny:
            cut = (yield from later(lambda: gamelod.leave_out(self.data, self.linear, options.tiny))) if options.tiny else (self.data, np.zeros((0, 3)))
            if cut is None:
                return None
            (self.kept, self.gone), self.tiny, self.key = cut, options.tiny, None
        searching = any(isinstance(size, gamelod.Within) for size in sizes)
        have = len(self.kept["tris"])
        self.engine, why = gamelod.pick_engine(gamelod.edge_pairs(self.kept["tris"], len(self.kept["co"])), searching)
        self.notes = [why.split("  ")[0]] if why else []  # the rest is for scripts
        if self.data["lost"]:
            self.notes.append(f"{self.data['lost']:,} triangles left out: they have a point that is not at a real position.")
        if self.engine == "DECIMATE":
            if searching:
                raise ValueError("Finding a size by its distance needs the native core. Give triangles instead, or use the GitHub zip for your Blender version.")
            if options.close:
                self.notes.append("Small gaps not closed: Blender's Decimate made these, and it can't.")
            levels = yield from self._decimated([min(size, have) for size in sizes], later, say)
        else:
            asked = [size if isinstance(size, gamelod.Within) else min(size, have) for size in sizes]
            most = have if searching else max(asked)
            key = (options.close, options.hold)
            if self.more is not None and self.key == key and not self.ended() and (self.whole or most <= 2 * self.most):
                more = self.more
                levels = yield from later(lambda: self._again(more, asked))
            else:  # a big mesh starts from a working mesh made for its biggest size, so one far above that starts over
                done = yield from later(lambda: self._first(options, asked, stopped, say))
                if done is None:
                    return None
                levels, info = done
                self.more, self.key, self.most, self.seams, self.ended = info["more"], key, most, info["uv_seams"], stopped
                self.whole = info["working_triangles"] == have
                self.run_notes = info["notes"]
            self.notes += self.run_notes
        if levels is None:
            return None
        out = []
        for size, level in zip(sizes, levels):
            level.setdefault("material", self.kept["material"])  # its own: another Leave Out Under has other triangles
            out.append(({**gamelod.describe(self.names[0], size, level, have, self.unit, options.close, self.seams, self.textured), "gone": self.gone}, level))
        return out

    def _ready(self):
        data = {**gamelod.welded(*self.raw), "meta": self.meta}
        return data, seen.Judge(data["co"] @ self.linear.T, data["tris"])

    def _first(self, options, asked, stopped, say):
        close = math.inf if options.close == "AUTO" else options.close / self.unit
        return self._quiet(lambda: gamelod.reduce_levels(
            self.kept["co"], self.kept["tris"], self.kept["layers"], asked, material=self.kept["material"], seam_cost=options.hold, close_gaps=close,
            progress=lambda _stage, words: say(words), linear=self.linear, stopped=stopped, least=4, judge=self.judge))  # fmt: skip

    def _again(self, more, asked):
        return self._quiet(lambda: [more(size) for size in asked])

    @staticmethod
    def _quiet(work):
        try:
            return work()
        except InterruptedError:  # stopped: nobody waits for it
            return None

    def _decimated(self, sizes, later, say):
        """The sizes by Blender's Decimate: made as objects from a plain copy, read back and removed again."""
        source = bpy.data.objects[self.names[0]]
        whole = {"co": self.kept["co"], "tris": self.kept["tris"], "layers": self.kept["layers"], "owner": np.arange(len(self.kept["tris"]))}
        say("Reducing with Blender's Decimate")
        yield
        made: list = []
        plain = gamelod._write("CurioMeshLOD_plain", source, whole, self.meta, self.kept["material"], "SMOOTH", self.have)
        try:
            plain.modifiers.clear()
            order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
            for _ in gamelod._decimate(plain, [f"CurioMeshLOD_{i}" for i in order], [sizes[i] for i in order], lambda *_: None, made):
                pass  # no yield: the half-made objects would show
            meshes = [gamelod._read(made[order.index(i)]) for i in range(len(sizes))]
        finally:
            gamelod.remove([*made, plain])
        data = {**self.data, "layers": {k: v for k, v in self.data["layers"].items() if k.startswith("uv:")}}
        looks = yield from later(lambda: gamelod.look(data, meshes, self.linear))
        return None if looks is None else [gamelod.from_decimate(mesh, so) for mesh, so in zip(meshes, looks)]


def _parts(objects) -> list[Part]:
    """The objects as parts: linked copies at the same scale are one, so they are worked on once and stay linked."""
    groups: dict = {}
    for obj in objects:
        m = np.array(obj.matrix_world.to_3x3())
        shape = m.T @ m  # the same for a copy that is only turned, moved or mirrored
        same = (obj.data.name_full, *np.round(shape / (np.abs(shape).max() or 1.0), 4).ravel(), f"{np.abs(shape).max():.4g}")
        groups.setdefault(obj.name if obj.modifiers else same, []).append(obj)
    return [Part(group) for group in groups.values()]


class Session:
    """One open preview."""

    def __init__(self, scene, objects, number: int):
        self.scene, self.number = scene.name, number
        self.parts = _parts(objects)
        self.names = [name for part in self.parts for name in part.names]
        self.active = bpy.context.view_layer.objects.active
        self.active = self.active.name if self.active is not None and self.active.name in self.names else self.names[0]
        self.total = sum(part.have * len(part.names) for part in self.parts)
        self.floor = 4 * len(self.names)
        self.done: dict = {}  # (options, size) -> {"size": the report for all parts together, "parts": [(report, level)]}
        self.steps = self.over = self.doing = self.failed = self.shown = self.marks = None
        self.words, self.compare, self.waited, self.waiting = "Reading your mesh", False, 0, None

    # -- what the settings ask for
    def want(self, ts) -> tuple:
        options = Options(("AUTO" if ts.gap <= 0 else ts.gap) if ts.close else 0.0, round(ts.hold, 4), ts.tiny)
        return options, [_size(row, ppd_of(ts)) for row in rows(ts)]

    def ready(self, ts) -> bool:
        options, sizes = self.want(ts)
        return self.failed is not None and self.failed[0] == (options, sizes) or all((options, size) in self.done for size in sizes)

    def result(self, ts, index: int | None = None):
        options, sizes = self.want(ts)
        return self.done.get((options, sizes[_shown(ts) if index is None else index]))

    # -- on Blender's thread
    def halt(self) -> None:
        if self.steps is not None:
            self.over.set()
            turbo.stop_native()
            if turbo.native() is not None and hasattr(turbo.native(), "stop_running"):
                turbo.native().stop_running()
            self.steps.close()
            self.steps = self.doing = None

    def pump(self, ts) -> bool:
        """One short slice of work. True when there is something new to draw."""
        options, sizes = self.want(ts)
        news = False
        if self.steps is not None and self.doing[0] != options:
            self.halt()  # what it works on is no longer asked for
        if self.failed is not None and self.failed[0] != (options, sizes):
            self.failed, news = None, True
        if self.steps is None and self.failed is None:
            missing = list(dict.fromkeys(size for size in sizes if (options, size) not in self.done))
            if missing and self._settled((options, sizes)):
                self.over = threading.Event()
                self.doing, self.steps = (options, missing), self._work(options, missing, self.over.is_set)
        if self.steps is not None:
            news = True  # the words and the time move on
            try:
                ended, _ = sliced.run_slice(self.steps, 0.02)
                if ended:
                    self.steps = self.doing = None
            except Exception as exc:  # told in the panel; what is on screen stays
                self.steps = self.doing = None
                plain = isinstance(exc, ValueError)
                self.failed = ((options, sizes), str(exc).removeprefix("gamelod: ") if plain else f"That did not work: {type(exc).__name__}: {exc}")
        key = (options, sizes[_shown(ts)])
        if key in self.done and key != self.shown:
            self.show(key)
            news = True
        return news

    def _settled(self, want) -> bool:
        """Decimate stops Blender while it works, so it waits until the settings rest."""
        self.waited = self.waited + 1 if want == self.waiting else 0
        self.waiting = want
        return bpy.app.background or not self.done or self.waited >= SETTLE or all(part.engine == "NATIVE" for part in self.parts)

    def _say(self, words: str) -> None:
        self.words = words

    def _work(self, options, sizes, stopped):
        found = []
        for part in self.parts:
            out = yield from part.steps(options, [part.share(size, self.total) for size in sizes], stopped, self._say)
            if out is None:
                return
            found.append(out)
        if len(self.done) > KEPT:
            _options, listed = self.want(settings())
            self.done = {key: value for key, value in self.done.items() if key[1] in listed}
        for i, size in enumerate(sizes):
            pieces = [out[i] for out in found]
            whole = self._together(size, [report for report, _level in pieces])
            self.done[options, size] = {"size": whole, "parts": pieces}
            if not whole["reached"] and whole["asked"] and whole["triangles"] > whole["asked"]:
                self.floor = max(self.floor, whole["triangles"])

    def _together(self, size, reports: list[dict]) -> dict:
        """The parts' reports as one, in the form `gamelod.size_words` reads."""
        several, by_error = len(reports) > 1, isinstance(size, gamelod.Within)
        got = sum(r["triangles"] * len(p.names) for r, p in zip(reports, self.parts))
        far = max(reports, key=lambda r: r["error"]["worst"])
        maps = next((r["maps"] for r in reports if r["maps"]["choice"] == "NEW"), next((r["maps"] for r in reports if r["maps"]["choice"] == "KEEP"), reports[0]["maps"]))
        reasons = [(f"{r['name']}: " if several else "") + reason for r in reports for reason in r["reasons"] if several or reason != maps["why"]]
        return {
            "name": "", "triangles": got, "asked": None if by_error else size, "reached": all(r["reached"] for r in reports), "error": far["error"], "maps": maps,
            "gaps": {"closed": sum(r["gaps"]["closed"] for r in reports), "widest": max(r["gaps"]["widest"] for r in reports)},
            "gone": sum(len(r["gone"]) for r in reports), "reasons": reasons, "notes": list(dict.fromkeys(note for p in self.parts for note in p.notes))}  # fmt: skip

    def write(self, key, name, final: bool) -> list:
        """The objects of one size: `name(source object)` is what each is called."""
        out = []
        for part, (_report, level) in zip(self.parts, self.done[key]["parts"]):
            first = None
            for source in map(bpy.data.objects.get, part.names):
                if first is None:
                    first = obj = gamelod._write(name(source), source, level, part.meta, level["material"], "AUTO", part.have, groups=final)
                else:
                    obj = gamelod.beside(name(source), source, first.data)
                out.append(obj)
        return out

    def show(self, key) -> None:
        remove_previews()
        for obj, source in zip(self.write(key, lambda o: f"{o.name}_Preview", final=False), self.names):
            overlay.tag_preview(obj, KIND)
            obj["curiomesh_hid"] = source  # a file saved now opens with the source back
            obj.hide_select = True
        self.shown = key
        marks = {"gaps": [], "gone": []}
        for part, (report, _level) in zip(self.parts, self.done[key]["parts"]):
            for source in map(bpy.data.objects.get, part.names):
                m = np.array(source.matrix_world)
                for kind, at in (("gaps", report["gaps"]["at"]), ("gone", report["gone"])):
                    marks[kind].append(np.asarray(at, dtype=np.float64).reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
        self.marks = {kind: np.concatenate(at).astype(np.float32) for kind, at in marks.items()}
        self.look(self.compare)

    def look(self, before: bool) -> None:
        """Show your meshes (`before`) or the lighter ones."""
        self.compare = before
        for name in self.names:
            _hide(bpy.data.objects.get(name), self.shown is not None and not before)
        for obj in _previews():
            _hide(obj, before)
        _hide(overlay.preview_object(overlay.GUIDED), True)

    def stale(self) -> bool:
        return any((o := bpy.data.objects.get(name)) is None or o.type != "MESH" or o.name not in bpy.data.scenes[self.scene].objects for name in self.names)

    def leave(self, show: bool = True) -> None:
        """Close the preview. `show`: your meshes come back into view (not after an undo, which has put that back itself)."""
        self.halt()
        remove_previews()
        self.shown, self.compare = None, False
        if show:
            for name in self.names:
                _hide(bpy.data.objects.get(name), False)
            _hide(overlay.preview_object(overlay.GUIDED), False)


# --------------------------------------------------------------------------- the open preview


def _hide(obj, on: bool) -> None:
    if obj is not None:
        try:
            obj.hide_set(on)
        except RuntimeError:  # not in this view layer
            pass


def _previews() -> list:
    return [o for o in bpy.data.objects if overlay.is_preview(o, KIND)]


def _remove(objects) -> None:
    """The objects, and their meshes once nothing else uses them."""
    for obj in list(objects):
        mesh = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def remove_previews() -> None:
    _remove(_previews())


def settings(scene=None):
    return (scene or bpy.context.scene).curiomesh_game


def rows(ts) -> list:
    return [ts.first, *ts.more]


def _shown(ts) -> int:
    return min(max(ts.show, 0), len(ts.more))


def ppd_of(ts) -> float:
    return seen.PIXELS_PER_DEGREE if ts.headset == "QUEST3" else ts.ppd


def _size(row, ppd: float):
    return gamelod.Within(seen.allowed(row.distance, ppd)) if row.by == "DISTANCE" else int(row.triangles)


def session() -> Session | None:
    s = live["session"]
    if s is None:
        return None
    if s.scene not in bpy.data.scenes:
        live["session"] = None
        s.halt()
        return None
    if s.stale():
        close("Your mesh was deleted or renamed, so the preview closed.")
        return None
    return s


def close(why: str = "") -> None:
    s, live["session"] = live["session"], None
    if s is None:
        return
    s.leave()
    live["kept"] = s
    ts = settings(bpy.data.scenes.get(s.scene))
    ts.open, ts.note = "", why
    overlay.tag_redraw()


def _tick():
    s = session()
    if s is None:
        return None
    if s.pump(settings(bpy.data.scenes[s.scene])):
        overlay.tag_redraw()
    return TICK


def _start_timer() -> None:
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.0)


def finish(context) -> Session | None:
    """Wait for the sizes the settings ask for (scripts)."""
    s, ts = session(), settings(context.scene)
    while s is not None and not s.ready(ts):
        s.pump(ts)
    if s is not None:
        s.pump(ts)  # show it
    return s


def sync(context) -> None:
    """After an undo or redo: open, close or redraw the preview so it is what the settings now say."""
    ts = settings(context.scene)
    s = live["session"]
    wanted = json.loads(ts.open) if ts.open else None
    if s is not None and (wanted is None or wanted["number"] != s.number):
        live["session"], live["kept"] = None, s
        s.leave(show=False)
    if wanted is None:
        remove_previews()  # one that Blender's undo brought back
    elif live["session"] is None:
        kept = live["kept"]
        objects = [bpy.data.objects.get(name) for name in wanted["names"]]
        if any(o is None or o.type != "MESH" for o in objects):
            ts.open = ""
            remove_previews()
        else:
            live["session"] = kept if kept is not None and kept.number == wanted["number"] else Session(context.scene, objects, wanted["number"])
    if live["session"] is not None:
        live["session"].shown = None  # its objects are the ones of another moment
        _start_timer()
    overlay.tag_redraw()


@persistent
def _curiomesh_game_undo(*_args):
    try:
        sync(bpy.context)
    except Exception as exc:  # a handler must never stop Blender's undo
        overlay.LAST_DRAW_ERROR = f"Reduce for Games: {exc!r}"


@persistent
def _curiomesh_game_load(*_args):
    if live["session"] is not None:
        live["session"].halt()
    live.update(session=None, kept=None)
    for scene in bpy.data.scenes:  # a preview saved open can't go on; guided's load handler removes its objects
        settings(scene).open = ""


# --------------------------------------------------------------------------- settings


def _get_drag(self) -> float:
    s = live["session"]
    if s is None:
        return 0.0
    row = rows(self)[_shown(self)]
    return min(1.0, max(0.0, math.log(max(row.triangles, 1) / s.floor) / math.log(max(s.total / s.floor, 1.001))))


def _set_drag(self, value: float) -> None:
    s = live["session"]
    if s is not None:
        row = rows(self)[_shown(self)]
        row.triangles = max(4, round(s.floor * max(s.total / s.floor, 1.001) ** value))


class CURIOMESH_PG_game_size(bpy.types.PropertyGroup):
    by: bpy.props.EnumProperty(name="Ask By", description="How you say what this size should be", default="TRIANGLES", items=(
        ("TRIANGLES", "Triangles", "Type how many triangles you want", "MESH_DATA", 0),
        ("DISTANCE", "Distance", "Type how near a player gets. You get the fewest triangles whose shape looks the same from there", "DRIVER_DISTANCE", 1)))  # fmt: skip
    triangles: bpy.props.IntProperty(name="Triangles", description="How many triangles to end up with. Several selected meshes share them, the same percent each", default=5000, min=4, soft_max=1_000_000, step=100)
    distance: bpy.props.FloatProperty(name="Seen From", description="The nearest a player gets to it. The shape is then off by less than one headset pixel. Changes in shading and texture can be seen from further away", default=3.0, min=0.001, soft_max=100.0, subtype="DISTANCE", unit="LENGTH")


class CURIOMESH_PG_game(bpy.types.PropertyGroup):
    first: bpy.props.PointerProperty(type=CURIOMESH_PG_game_size)
    more: bpy.props.CollectionProperty(type=CURIOMESH_PG_game_size)
    show: bpy.props.IntProperty(name="Size on Screen", description="Which size of the list the preview shows", default=0, min=0)
    drag: bpy.props.FloatProperty(name="Fewer or More", description="Drag to go between sizes. The preview follows, and nothing is kept until Apply", min=0.0, max=1.0, subtype="FACTOR", get=_get_drag, set=_set_drag)
    headset: bpy.props.EnumProperty(name="Headset", description="Whose pixels the distances are worked out for", default="QUEST3", items=(
        ("QUEST3", "Quest 3", "25 pixels per degree, Meta's own figure"), ("OTHER", "Other", "Type the pixels per degree of your headset or screen")))  # fmt: skip
    ppd: bpy.props.FloatProperty(name="Pixels per Degree", description="How sharp the headset is. Its maker gives this number. Higher means a player sees smaller differences", default=25.0, min=0.1, soft_max=60.0, precision=1)
    close: bpy.props.BoolProperty(name="Close Small Gaps", description="Lets tiny gaps and holes shut where that hardly changes the shape. Models made by AI are full of them and can't get light without it", default=True)
    gap: bpy.props.FloatProperty(name="Widest Gap", description="Gaps wider than this stay open. 0 is automatic: each gap closes only when that costs the least shape", default=0.0, min=0.0, soft_max=1.0, precision=4, subtype="DISTANCE", unit="LENGTH")
    hold: bpy.props.FloatProperty(name="Hold Texture", description="How much more the shape may be off to keep your texture's seams exactly in place. Higher holds the texture, lower holds the shape", default=gamelod.SEAM_COST, min=0.0, soft_max=2.0, max=1000.0)
    tiny: bpy.props.FloatProperty(name="Leave Out Under", description="Loose pieces smaller than this, such as bolts and crumbs, are left out. 0 keeps every piece. Orange dots show the ones that go", default=0.0, min=0.0, soft_max=1.0, precision=4, subtype="DISTANCE", unit="LENGTH")
    options: bpy.props.BoolProperty(name="Options", description="Headset, small gaps, texture and tiny pieces", default=False)
    open: bpy.props.StringProperty(options={"HIDDEN"})  # {"number", "names"} of the open preview: Blender's undo opens and closes it through this
    last: bpy.props.StringProperty(options={"HIDDEN"})  # {"names", "lines"} of the last Apply, for Again
    note: bpy.props.StringProperty(options={"HIDDEN"})


# --------------------------------------------------------------------------- buttons


def targets(context) -> tuple[list, str]:
    """(the selected meshes to work on, else why there are none)."""
    chosen = [o for o in context.selected_objects if not overlay.is_preview(o)]
    meshes = [o for o in chosen if o.type == "MESH"]
    good = [o for o in meshes if len(o.data.polygons) or o.modifiers]
    if good:
        return good, ""
    if meshes:
        return [], "This mesh has no faces to reduce."
    if any(o.instance_type == "COLLECTION" for o in chosen):
        return [], "This is a copy of a collection, with no mesh of its own. Object > Apply > Make Instances Real gives it one."
    if chosen:
        return [], "This is not a mesh. Object > Convert > Mesh turns curves and text into one."
    return [], "Select the mesh you want lighter."


def _last(ts) -> dict | None:
    """The last Apply, while the objects it made are still there."""
    last = json.loads(ts.last) if ts.last else None
    return last if last and all(name in bpy.data.objects for name in last["names"]) else None


class CURIOMESH_OT_game_reduce(bpy.types.Operator):
    bl_idname = "curiomesh.game_reduce"
    bl_label = "Reduce for Games"
    bl_description = "Shows a lighter version of the selected meshes, with their textures. Your meshes stay as they are; nothing is kept until Apply"
    bl_options = {"REGISTER", "UNDO"}

    again: bpy.props.BoolProperty(name="Again", description="Start from the last result, at half its triangles", default=False, options={"SKIP_SAVE", "HIDDEN"})

    @classmethod
    def poll(cls, context):
        if guided.progress_info() is not None:
            cls.poll_message_set("Wait for the other job to finish, or press Stop")
            return False
        if live["session"] is not None:
            cls.poll_message_set("A preview is open. Apply or cancel it first")
            return False
        _objects, why = targets(context)
        if why and _last(settings(context.scene)) is None:
            cls.poll_message_set(why)
            return False
        return True

    def execute(self, context):
        if context.object is not None and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        ts = settings(context.scene)
        ts.note = ""
        last = _last(ts)
        if self.again and last is not None:
            for obj in context.selected_objects:
                obj.select_set(False)
            objects = [bpy.data.objects[name] for name in last["names"]]
            for obj in objects:
                _hide(obj, False)
                obj.select_set(True)
            context.view_layer.objects.active = objects[0]
            for row in rows(ts):
                row.triangles = max(4, row.triangles // 2)
        objects, why = targets(context)
        if not objects:
            self.report({"WARNING"}, tr(why))
            return {"CANCELLED"}
        live["session"], live["next"] = Session(context.scene, objects, live["next"]), live["next"] + 1
        ts.open = json.dumps({"number": live["session"].number, "names": live["session"].names})
        _start_timer()
        return {"FINISHED"}


class CURIOMESH_OT_game_apply(sliced.SlicedOp, bpy.types.Operator):
    bl_idname = "curiomesh.game_apply"
    bl_label = "Apply"
    bl_description = "Keeps every size in the list as new objects and hides your meshes. A size whose textures no longer fit gets a new map baked, which can take minutes. One Ctrl+Z takes it all back"
    bl_options = {"REGISTER", "UNDO"}

    job_name = "Keeping the lighter meshes"

    @classmethod
    def poll(cls, context):
        return live["session"] is not None and sliced.JOB is None

    def steps(self, context):
        s, ts = session(), settings(context.scene)
        while s is not None and not s.ready(ts):
            if sliced.stopped():
                return {"CANCELLED"}
            sliced.tick(s.words)
            s.pump(ts)
            yield sliced.WAIT
            s = session()
        if s is None or s.failed is not None:
            self.report({"WARNING"}, tr(ts.note if s is None else s.failed[1]))
            return {"CANCELLED"}
        options, sizes = s.want(ts)
        shown = sizes[_shown(ts)]
        order = sorted(dict.fromkeys(sizes), key=lambda size: -s.done[options, size]["size"]["triangles"])
        made, trouble = {}, ""
        try:
            for level, size in enumerate(order):
                end = f"{LOD}{level}" if len(order) > 1 else LIGHT
                made[size] = s.write((options, size), lambda o, end=end: re.sub(rf"({LIGHT}|{LOD}\d+)(\.\d+)?$", "", o.name) + end, final=True)
                yield
            bakes = [(size, k) for size in order for k, (report, _level) in enumerate(s.done[options, size]["parts"]) if report["maps"]["choice"] == "NEW"]
            for n, (size, k) in enumerate(bakes):
                at = sum(len(part.names) for part in s.parts[:k])
                obj, source = made[size][at], bpy.data.objects[s.parts[k].names[0]]
                sliced.tick(f"Baking a new map for {obj.name}", n / len(bakes))
                yield
                said = yield from guided._bake_result_steps(source, obj, context.scene.curiomesh_guided, True, color=True)
                if "Bake failed" in said:
                    trouble = said.removeprefix(". ")
                if sliced.stopped():
                    raise InterruptedError
        except InterruptedError:
            _remove(o for objects in made.values() for o in objects)
            s.shown = None
            return {"CANCELLED"}
        except BaseException:  # the window closed, or it failed: no half set
            _remove(o for objects in made.values() for o in objects)
            s.shown = None
            raise
        new = [o for size in order for o in made[size]]
        metres = context.scene.unit_settings.scale_length or 1.0
        lines = [gamelod.size_words({**s.done[options, size]["size"], "name": made[size][0].name}, metres, ppd_of(ts)) for size in order]
        history.before(context)
        history.keep_shown(context, {**dict.fromkeys(s.names, True), **{o.name: False for o in new}})
        close()
        for name in s.names:
            _hide(bpy.data.objects.get(name), True)
        for obj in list(context.selected_objects):
            obj.select_set(False)
        for obj in new:
            obj.select_set(True)
        context.view_layer.objects.active = made[shown][0]
        ts.last = json.dumps({"names": [o.name for o in made[shown]], "lines": lines + ([trouble] if trouble else [])})
        history.record(context, "Reduce for Games", f"{s.total:,} to {s.done[options, shown]['size']['triangles']:,} triangles")
        history.keep_shown(context, {**dict.fromkeys(s.names, False), **{o.name: True for o in new}})
        self.report({"WARNING"} if trouble else {"INFO"}, tr(trouble or f"Lighter meshes made: {len(new)}. Yours are hidden, not changed"))
        return {"FINISHED"}


class CURIOMESH_OT_game_cancel(bpy.types.Operator):
    bl_idname = "curiomesh.game_cancel"
    bl_label = "Cancel"
    bl_description = "Stops the work and closes the preview. Your meshes are as they were"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return live["session"] is not None and sliced.JOB is None

    def execute(self, context):
        s = live["session"]
        close()
        for name in s.names:
            obj = bpy.data.objects.get(name)
            if obj is not None and obj.visible_get():
                obj.select_set(True)
        context.view_layer.objects.active = bpy.data.objects.get(s.active)
        return {"FINISHED"}


class CURIOMESH_OT_game_compare(bpy.types.Operator):
    bl_idname = "curiomesh.game_compare"
    bl_label = "Before or After"
    bl_description = "Switches between your mesh and the lighter one"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return live["session"] is not None and live["session"].shown is not None

    def execute(self, context):
        s = session()
        if s is None:
            return {"CANCELLED"}
        s.look(not s.compare)
        overlay.tag_redraw()
        return {"FINISHED"}


class CURIOMESH_OT_game_size_edit(bpy.types.Operator):
    bl_idname = "curiomesh.game_size_edit"
    bl_label = "Change the List of Sizes"
    bl_options = {"INTERNAL", "UNDO"}

    index: bpy.props.IntProperty(name="Size", description="Which size of the list, or -1 to add one", default=-1, options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return tip("Adds a size, half of the last one. Add as many as you like" if properties.index < 0 else "Takes this size off the list")

    def execute(self, context):
        ts = settings(context.scene)
        if self.index < 0:
            last = rows(ts)[-1]
            by, triangles, distance = last.by, last.triangles, last.distance  # adding to the list can move its rows in memory
            row = ts.more.add()
            row.by, row.triangles, row.distance = by, max(4, triangles // 2), distance * 2
            ts.show = len(ts.more)
        elif self.index <= len(ts.more) and ts.more:
            if self.index == 0:  # the first row is always there: the second one's values move up
                ts.first.by, ts.first.triangles, ts.first.distance = ts.more[0].by, ts.more[0].triangles, ts.more[0].distance
            ts.more.remove(max(self.index - 1, 0))
            ts.show = max(0, ts.show - (ts.show >= self.index and ts.show > 0))
        return {"FINISHED"}


class CURIOMESH_OT_game_show(bpy.types.Operator):
    bl_idname = "curiomesh.game_show"
    bl_label = "Show This Size"
    bl_options = {"INTERNAL", "UNDO"}

    index: bpy.props.IntProperty(name="Size", description="Which size of the list to show", default=-1, options={"SKIP_SAVE"})
    name: bpy.props.StringProperty(name="Object", description="The object to select", default="", options={"SKIP_SAVE"})

    @classmethod
    def description(cls, _context, properties):
        return tip("Selects this size." if properties.name else "Shows this size in the 3D view.") + " " + tip(seen.LEAVES_OUT)

    def execute(self, context):
        if self.index >= 0:
            settings(context.scene).show = self.index
            overlay.tag_redraw()
            return {"FINISHED"}
        obj = bpy.data.objects.get(self.name)
        if obj is None or obj.name not in context.view_layer.objects:
            self.report({"WARNING"}, tr("That object is gone or was renamed."))
            return {"CANCELLED"}
        for other in list(context.selected_objects):
            other.select_set(False)
        _hide(obj, False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        return {"FINISHED"}


# --------------------------------------------------------------------------- panel


def size_lines(size: dict, metres: float, ppd: float) -> list[str]:
    """What one size says, a line each: triangles, how far off, gaps, textures, and what did not go as asked."""
    lines = gamelod.size_words(size, metres, ppd).removeprefix(": ").split("  ")
    maps = size["maps"]
    if maps["why"] and maps["choice"] != "NONE":
        lines.append(maps["why"] + (" Apply bakes it from your mesh." if maps["choice"] == "NEW" and "baked" not in size else ""))
    if size.get("gone"):
        lines.append(f"{size['gone']:,} tiny pieces left out (orange dots)")
    return lines + [reason for reason in size["reasons"] if reason != maps["why"]]


def draw_size(layout, size: dict, metres: float, ppd: float, index: int = -1, on: bool = False) -> None:
    """One size: its triangles as a button (it shows the size, and its tooltip says what the numbers leave out), the rest under it."""
    head, *rest = size_lines(size, metres, ppd)
    col = layout.column(align=True)
    button = col.operator("curiomesh.game_show", text=tr(head), icon="RADIOBUT_ON" if on else "MESH_DATA", depress=on)
    button.index, button.name = index, size["name"]
    for line in rest:
        overlay.wrap_label(col, line, icon="BLANK1", width=WIDTH, limit=6)


def lod0_words(sizes: list[dict]) -> str:
    """Why a set's quads can be further off than its triangles, when they are."""
    if len(sizes) < 2 or "faces" not in sizes[0] or sizes[0]["error"]["worst"] <= sizes[1]["error"]["worst"]:
        return ""
    fewer = sizes[0]["triangles"] < sizes[1]["triangles"]
    return "LOD0 is further off than LOD1. That is normal: LOD0 is quads in even rows, good for editing and bending" + (", and has fewer triangles here." if fewer else ". Triangles can go just where the shape needs them.")


def draw_lod_set(layout, scene, sizes: list[dict]) -> None:
    """Make LOD Set's sizes, drawn as this tool draws its own."""
    metres, ppd = scene.unit_settings.scale_length or 1.0, ppd_of(settings(scene))
    for size in sizes:
        draw_size(layout, {**size, "asked": 2 * size["asked"]} if "faces" in size else size, metres, ppd)  # LOD0 is asked for in quads
    why = lod0_words(sizes)
    if why:
        overlay.wrap_label(layout, why, icon="INFO", width=WIDTH, limit=5)


def draw_rows(layout, ts, s) -> None:
    col = layout.column(align=True)
    every = rows(ts)
    for i, size in enumerate(every):
        row = col.row(align=True)
        if s is not None and len(every) > 1:
            row.operator("curiomesh.game_show", text="", icon="RADIOBUT_ON" if i == _shown(ts) else "RADIOBUT_OFF", depress=i == _shown(ts)).index = i
        row.prop(size, "by", text="", icon_only=True)
        row.prop(size, "distance" if size.by == "DISTANCE" else "triangles")
        if len(every) > 1:
            row.operator("curiomesh.game_size_edit", text="", icon="X").index = i
        if i == len(every) - 1:
            row.operator("curiomesh.game_size_edit", text="", icon="ADD").index = -1


def draw_options(layout, ts) -> None:
    body = guided.fold(layout, ts, "options", "Options")
    if body is None:
        return
    col = body.column(align=True)
    col.row(align=True).prop(ts, "headset", expand=True)
    if ts.headset == "OTHER":
        col.prop(ts, "ppd")
    col = body.column(align=True)
    col.prop(ts, "close")
    if ts.close:
        col.prop(ts, "gap", text="Widest Gap (0 is automatic)")
    col = body.column(align=True)
    col.prop(ts, "hold", slider=True)
    col.prop(ts, "tiny")


def draw(layout, context) -> None:
    ts, s = settings(context.scene), live["session"]
    draw_rows(layout, ts, s)
    if s is None:
        last = _last(ts)
        _objects, why = targets(context)
        row = layout.row()
        row.scale_y = 1.6
        row.operator("curiomesh.game_reduce", text="Preview", icon="HIDE_OFF")
        if ts.note or why:
            overlay.wrap_label(layout, ts.note or why, icon="INFO", width=WIDTH, limit=4)
        if last is not None:
            for line in last["lines"]:
                overlay.wrap_label(layout, line, icon="CHECKMARK", width=WIDTH, limit=5)
            layout.operator("curiomesh.game_reduce", text="Again from this result", icon="FILE_REFRESH").again = True
        draw_options(layout, ts)
        return
    if rows(ts)[_shown(ts)].by == "TRIANGLES":
        layout.prop(ts, "drag", slider=True)
    found = s.result(ts)
    if s.failed is not None:
        overlay.wrap_label(layout, s.failed[1], icon="ERROR", width=WIDTH, limit=5)
    elif found is not None:
        draw_size(layout, found["size"], context.scene.unit_settings.scale_length or 1.0, ppd_of(ts), index=_shown(ts), on=True)
        for note in found["size"]["notes"]:
            overlay.wrap_label(layout, note, icon="INFO", width=WIDTH, limit=5)
    if s.steps is not None:
        overlay.wrap_label(layout, s.words, icon="TIME", width=WIDTH, limit=2)
    options, sizes = s.want(ts)
    if any(s.done[options, size]["size"]["maps"]["choice"] == "NEW" for size in sizes if (options, size) in s.done):
        layout.prop(context.scene.curiomesh_guided, "bake_size")
    layout.operator("curiomesh.game_compare", text="Show After" if s.compare else "Show Before", icon="ARROW_LEFTRIGHT")
    row = layout.row(align=True)
    row.scale_y = 1.6
    row.operator("curiomesh.game_apply", icon="CHECKMARK")
    row.operator("curiomesh.game_cancel", text="Stop" if s.shown is None and s.steps is not None else "Cancel", icon="X")
    draw_options(layout, ts)


class CURIOMESH_PT_game_reduce(bpy.types.Panel):
    bl_label = "Reduce for Games"
    bl_idname = "CURIOMESH_PT_game_reduce"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "CurioMesh"
    bl_parent_id = "CURIOMESH_PT_guided"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        if live["session"] is not None:
            return True
        ts = settings(context.scene)
        return context.scene.curiomesh_guided.scope == "AUTO" and guided.progress_info() is None and bool(context.selected_objects or ts.note or _last(ts))

    def draw_header_preset(self, context):
        helpmod.help_button(self.layout, "game_reduce")

    def draw(self, context):
        draw(self.layout, context)


# --------------------------------------------------------------------------- viewport


def _on_screen():
    """(session, settings, the size shown) while the lighter mesh is on screen in this scene, else None."""
    s = live["session"]
    if s is None or s.shown is None or s.scene != bpy.context.scene.name:
        return None
    ts = settings()
    return s, ts, s.done.get(s.shown)


def _draw_marks() -> None:
    at = _on_screen()
    if at is None or at[0].compare or at[0].marks is None:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    try:
        shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR" if bpy.app.version >= (4, 5) else "UNIFORM_COLOR" if bpy.app.version >= (4, 0) else "3D_UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        for kind, color in (("gaps", GAP_COLOR), ("gone", GONE_COLOR)):
            points = at[0].marks[kind]
            if not len(points):
                continue
            batch = batch_for_shader(shader, "POINTS", {"pos": points})
            for size, shade in ((11.0, (0.0, 0.0, 0.0, 0.55)), (7.0, color)):  # a dark rim, so they show on a light mesh too
                gpu.state.point_size_set(size * overlay._ui_scale())
                shader.uniform_float("color", shade)
                batch.draw(shader)
        gpu.state.point_size_set(1.0)
        gpu.state.blend_set("NONE")
    except Exception as exc:
        overlay.LAST_DRAW_ERROR = repr(exc)


def card_lines(s, ts, found) -> list[str]:
    metres = bpy.data.scenes[s.scene].unit_settings.scale_length or 1.0
    if s.compare:
        return ["Before", f"{s.total:,} triangles"]
    return ["After" if s.steps is None else s.words, *size_lines(found["size"], metres, ppd_of(ts))[:4]]


def _draw_card() -> None:
    at = _on_screen()
    if at is None or at[2] is None:
        return
    import blf
    import gpu

    try:
        s = overlay._ui_scale()
        lines = [tr(line) for line in card_lines(*at)]
        blf.size(0, 12 * s)
        w = max(blf.dimensions(0, line)[0] for line in lines) + 32 * s
        h = (18 * len(lines) + 14) * s
        room = bpy.context.region.width - overlay._sidebar_inset()
        x, y = max(8 * s, (room - w) / 2), 24 * s
        shader = gpu.shader.from_builtin("UNIFORM_COLOR" if bpy.app.version >= (4, 0) else "2D_UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        shader.bind()
        overlay._fill(shader, overlay._rounded_rect(x, y, w, h, 8 * s), (0.07, 0.08, 0.11, 0.9))
        overlay._fill(shader, overlay._rounded_rect(x, y + 8 * s, 5 * s, h - 16 * s, 2.5 * s, 3), GAP_COLOR)
        for i, line in enumerate(lines):
            overlay._text(x + 18 * s, y + h - (20 + 18 * i) * s, 12 * s, (0.72, 0.74, 0.82, 1.0) if i == 0 else (1, 1, 1, 1), line)
        gpu.state.blend_set("NONE")
    except Exception as exc:
        overlay.LAST_DRAW_ERROR = repr(exc)


# --------------------------------------------------------------------------- register

CLASSES = (
    CURIOMESH_PG_game_size, CURIOMESH_PG_game, CURIOMESH_OT_game_reduce, CURIOMESH_OT_game_apply, CURIOMESH_OT_game_cancel, CURIOMESH_OT_game_compare,
    CURIOMESH_OT_game_size_edit, CURIOMESH_OT_game_show,
)  # fmt: skip
HANDLERS = ((bpy.app.handlers.undo_post, _curiomesh_game_undo), (bpy.app.handlers.redo_post, _curiomesh_game_undo), (bpy.app.handlers.load_post, _curiomesh_game_load))


def _drop_handlers() -> None:
    for handlers, fn in HANDLERS:
        for old in [h for h in handlers if getattr(h, "__name__", "") == fn.__name__]:
            handlers.remove(old)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.curiomesh_game = bpy.props.PointerProperty(type=CURIOMESH_PG_game)
    _drop_handlers()
    for handlers, fn in HANDLERS:
        handlers.append(fn)
    live["handler"] = [bpy.types.SpaceView3D.draw_handler_add(fn, (), "WINDOW", when) for fn, when in ((_draw_marks, "POST_VIEW"), (_draw_card, "POST_PIXEL"))]


def unregister() -> None:
    close()
    live["kept"] = None
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    while live["handler"]:
        bpy.types.SpaceView3D.draw_handler_remove(live["handler"].pop(), "WINDOW")
    _drop_handlers()
    del bpy.types.Scene.curiomesh_game
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
