"""Optional sparse witness, constructed only when explicitly requested."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .bindings import DATA, PIDS, R, definitions


@lru_cache(None)
def bind_sparse():
    import cv2 as cv
    from scipy.spatial import ConvexHull, QhullError, cKDTree
    from threadpoolctl import threadpool_info, threadpool_limits

    base = dict(np=np, cv=cv, cKDTree=cKDTree, QhullError=QhullError, ConvexHull=ConvexHull)
    env = dict(base, contextmanager=contextmanager, threadpool_limits=threadpool_limits,
               threadpool_info=threadpool_info, _IN_CPU=ContextVar("jackson_cpu", default=False))
    wm = SimpleNamespace(**definitions(DATA+"wide_ties/wide_match.py",
        ("single_cpu", "_features", "_mutual", "_refine", "_trend", "_neighbors",
         "supported", "match_strips"), env))
    wr = SimpleNamespace(**definitions(DATA+"wide_ties/wide_rays.py", ("_intersections",), base))
    core = SimpleNamespace(**definitions(DATA+"wide_transfer/wide_coarse.py",
        ("_basis", "_warp", "_dedup", "_match", "_rays", "_root", "_nmad", "_solve",
         "_fit", "_estimate"), dict(base, wm=wm, wr=wr), ("R", "RADII")))
    if core.R != R:
        raise ImportError("inconsistent sparse radius")
    return SimpleNamespace(**definitions(DATA+"lunokhod_sparse/lunokhod_sparse.py",
        ("_bounds", "_permitted", "_pair", "_arrays", "_project", "_decide", "coarse"),
        dict(np=np, PIDS=PIDS, core=core, single_cpu=wm.single_cpu)))
