"""Bind the fixed kernels in private namespaces, never via bare runtime."""
import ast
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, minimum_filter, uniform_filter


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
# Only the isolated pre-merge branch needs to resolve the shared source tree.
ROOT = PROJECT
if (not (PROJECT/"04_月球数据/lunokhod_orbit/runtime.py").is_file()
        and PROJECT.parent.name == "worktrees" and PROJECT.parent.parent.name == "local"):
    ROOT = PROJECT.parents[2]
ALG = ROOT/"05_算法代码"
DATA = ROOT/"04_月球数据"
LOCK = json.loads((HERE/"sources.json").read_text(encoding="utf-8"))
PIDS = ("M1113965174RC", "M1113986482RC")
SPACING = 1.5
N = 129


def verify():
    for rel, expected in LOCK["sha256_lf"].items():
        raw = (ROOT/rel).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ImportError(f"changed dependency {rel} from {LOCK['commit']}")


verify()
_saved = sys.path[:]
try:
    sys.path[:0] = [str(DATA), str(ALG)]
    from lunokhod_orbit import runtime as rt
    import lunokhod_sparse as sparse
    import relief_update as forward
    import relief_inverse as inverse
finally:
    sys.path[:] = _saved
for _module, _directory, _file in (
        (rt, DATA, "lunokhod_orbit/runtime.py"), (sparse, DATA, "lunokhod_sparse/__init__.py"),
        (forward, ALG, "relief_update/__init__.py"), (inverse, ALG, "relief_inverse/__init__.py")):
    if Path(_module.__file__).resolve() != (_directory/_file).resolve():
        raise ImportError(f"unexpected module for {_file}")
if rt.PIDS != PIDS or sparse.PIDS != PIDS or rt.R != 1737400 or rt.FRAME != "MOON_ME_DE421":
    raise ImportError("wrong product pair, radius or reference frame")


def _kernel(relative, names, env, constants=()):
    """Keep exact source definitions, no file-level imports or data adapters.

    Different primal/dense functions use the same name 'peaks'. Each source
    gets its own copy of globals so they cannot overwrite one another.
    """
    path = ALG/relative
    source = ast.parse(path.read_bytes(), filename=str(path))
    selected = {}
    for node in source.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            selected[node.name] = node
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            key = getattr(node.targets[0], "id", None)
            if key in constants:
                selected[key] = node
    if set(selected) != set(names).union(constants):
        raise ImportError("unresolved frozen kernels: "+relative)
    source.body = list(selected.values())
    ns = dict(env, __name__=__name__, __file__=str(path))
    exec(compile(source, str(path), "exec"), ns)
    return {name: ns[name] for name in selected}


def _bind():
    env = dict(np=np, asdict=asdict, dataclass=dataclass, orbit=rt, map_coordinates=map_coordinates,
               gaussian_filter=gaussian_filter, minimum_filter=minimum_filter,
               maximum_filter=maximum_filter, uniform_filter=uniform_filter, N=N, SPACING=SPACING)
    env.update(_kernel("wide_stereo/geometry.py", ("Grid", "Lines"), env))
    env.update(_kernel("wide_stereo/strips.py", ("Strip",), env))
    env.update(_kernel("wide_stereo/sweep.py", ("Peak", "correlation", "cropped", "peaks", "quad"),
                       env, ("H_MIN", "H_MAX")))
    env["suppressed"] = env["peaks"]
    env.update(_kernel("wide_stereo/directions.py",
                       ("axes", "evidence", "reduce", "ranking", "refine"), env))
    # Defaults of grid and orientation bind 129 and 1.5 before definition.
    env.update(_kernel("wide_stereo/dense.py",
                       ("grid", "patch_correlation", "volume", "winner", "local_plane",
                        "plane_images", "geometry_motion"), env, ("HALO", "LEVELS")))
    env.update(_kernel("external/model.py", ("select",), env, ("METHODS", "UPDATES", "DOMAINS")))
    env.update(_kernel("external/guarded.py",
                       ("challengers", "veto", "search", "peaks", "distinct_neighbors",
                        "orientation", "initial"), env))
    return SimpleNamespace(**env)


core = _bind()
Strip = core.Strip
METHODS, UPDATES = core.METHODS, core.UPDATES
