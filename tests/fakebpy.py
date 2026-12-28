# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Andrew Rainsberger and CurioMesh contributors
"""Import the add-on's panel and tools without Blender: every bpy, gpu, blf and mathutils name is a mock, and the
add-on is loaded as package `cm` (its __init__ is not run). `load("panel")` returns that module."""

import importlib
import importlib.abc
import importlib.machinery
import sys
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
ROOTS = {"bpy", "bpy_extras", "gpu", "gpu_extras", "blf", "mathutils", "bmesh", "bgl", "idprop"}


class _Types(types.ModuleType):
    """A module whose Capitalised names are classes (to subclass) and the rest are mocks."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {}) if name[0].isupper() else mock.MagicMock()
        setattr(self, name, value)
        return value


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in ROOTS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        if spec.name == "bpy.types":
            mod = sys.modules["bpy"].types
        else:
            mod = _Types(spec.name)
            if spec.name == "bpy":
                mod.types = _Types("bpy.types")
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


_FAKES: dict = {}  # the fake modules, so every load() sees the same ones


def load(name: str):
    """The add-on module `name` (e.g. "panel", "tidylive") imported against the mocks. The mocks leave sys.modules again
    afterwards, so later tests still find no Blender; the loaded module keeps its own references."""
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    sys.modules.update(_FAKES)
    try:
        if "cm" not in sys.modules:
            pkg = types.ModuleType("cm")
            pkg.__path__ = [str(ROOT)]
            sys.modules["cm"] = pkg
        importlib.import_module("cm.guided")  # other modules import it late, when the mocks are gone again
        return importlib.import_module(f"cm.{name}")
    finally:
        sys.meta_path.remove(finder)
        for key in [k for k in sys.modules if k.split(".")[0] in ROOTS]:
            _FAKES[key] = sys.modules.pop(key)
