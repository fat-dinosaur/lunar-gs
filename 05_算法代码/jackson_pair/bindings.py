"""Content-checked public source definitions. No loader for images, sites or old runtimes."""
import ast
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import (gaussian_filter, map_coordinates, maximum_filter,
                           minimum_filter, uniform_filter)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALG = "05_算法代码/"
DATA = "04_月球数据/"
LOCK = json.loads((HERE/"sources.json").read_text(encoding="utf-8"))
PIDS = ("M1112885551RC", "M1112899753RC")
R = 1737400
FRAME = "MOON_ME_DE421"
SPACING = 1.5
N = 129
SIX = ("plane", "stereo", "prior", "gs", "inverse", "joint")
ADDED = ("traditional", "p_direct", "p_gs", "p_inverse")
METHODS = SIX+ADDED
UPDATES = SIX[2:]


@lru_cache(None)
def _source(relative):
    expected = LOCK["sha256_lf"][relative]
    path = ROOT/relative
    if path.is_file():
        raw = path.read_bytes()
    elif (ROOT/".git").is_file() and ROOT.name == "05" and ROOT.parent.name == "worktrees":
        # Pre-merge 05 branch only. No filesystem walk to the main working copy.
        raw = subprocess.check_output(["git", "show", LOCK["commit"]+":"+relative], cwd=ROOT)
    else:
        raise ImportError("missing frozen source "+relative)
    if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
        raise ImportError("changed source "+relative)
    return raw


def definitions(relative, names, env, constants=()):
    """Select definitions only. Each compilation gets its own global dictionary."""
    path = str(ROOT/relative)
    tree = ast.parse(_source(relative), filename=path)
    selected = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected[node.name] = node
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            key = getattr(node.targets[0], "id", None)
            if key in constants:
                selected[key] = node
    if set(selected) != set(names).union(constants):
        raise ImportError("unexpected definition set in "+relative)
    tree.body = list(selected.values())
    ns = dict(env, __name__=__name__, __file__=path)
    exec(compile(tree, path, "exec", dont_inherit=True), ns)
    return {key: ns[key] for key in selected}


Strip = definitions(ALG+"wide_stereo/strips.py", ("Strip",),
                    dict(np=np, dataclass=dataclass, gaussian_filter=gaussian_filter,
                         minimum_filter=minimum_filter, map_coordinates=map_coordinates))["Strip"]


def _kernel(relative, names, env, constants=()):
    if relative == "wide_stereo/strips.py" and tuple(names) == ("Strip",):
        return {"Strip": Strip}
    return definitions(ALG+relative, names, env, constants)


# Also usable by mask consumers without constructing any camera context.
orientation = _kernel("external/guarded.py", ("orientation",),
                      dict(np=np, SPACING=SPACING))["orientation"]


def bind_dense(rt):
    if tuple(rt.PIDS) != PIDS or rt.R != R or rt.FRAME != FRAME:
        raise ValueError("wrong target pair, radius or reference frame")
    env = dict(np=np, asdict=asdict, dataclass=dataclass, rt=rt, map_coordinates=map_coordinates,
               gaussian_filter=gaussian_filter, minimum_filter=minimum_filter,
               maximum_filter=maximum_filter, uniform_filter=uniform_filter, N=N, SPACING=SPACING,
               SimpleNamespace=SimpleNamespace, _kernel=_kernel)
    # Keep the old binding recipe itself, including independent ranking/dense peaks.
    core = _kernel("double_right/bindings.py", ("_bind",), env)["_bind"]()
    if (core.METHODS != SIX or core.UPDATES != UPDATES or core.Strip is not Strip
            or core.Grid.__init__.__globals__["orbit"] is not rt
            or core.ranking.__globals__["peaks"] is not core.suppressed
            or core.initial.__globals__["peaks"] is not core.peaks):
        raise ImportError("unexpected dense namespace")
    return core


def estimators():
    # Imports use the caller's regular package search path. No path insertion here.
    for package in ("relief_update", "relief_inverse", "paired_innovation"):
        _source(ALG+package+"/__init__.py")
    for package in ("relief_update", "relief_inverse"):
        _source(ALG+package+"/"+package+".py")
    import relief_update as forward
    import relief_inverse as inverse
    import paired_innovation as extra
    for mod in (forward, inverse, extra):
        folder = (ROOT/ALG/mod.__name__).resolve()
        if Path(mod.__file__).resolve() != folder/"__init__.py":
            raise ImportError("shadow package "+mod.__name__)
        name = "__init__.py" if mod is extra else mod.__name__+".py"
        if Path(mod.refine.__code__.co_filename).resolve() != folder/name:
            raise ImportError("shadow estimator "+mod.__name__)
    return forward, inverse, extra


def diagnostic_functions(core, methods=METHODS):
    return SimpleNamespace(**_kernel("double_right/diagnostics.py",
        ("summary", "check_projection", "motion_errors"), dict(np=np, core=core, METHODS=methods)))
