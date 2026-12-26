"""Reuse E014 search, native geometry, ten estimators and independent route."""
from functools import lru_cache
from types import SimpleNamespace

from .bindings import PIDS
from ._frozen import bind as _bind_source


def _deferred(load):
    """Resolve the same three checked packages together on first refinement."""
    packages = lru_cache(None)(load)

    def endpoint(index):
        def refine(*args, **kwargs):
            return packages()[index].refine(*args, **kwargs)
        return SimpleNamespace(refine=refine)

    return tuple(endpoint(i) for i in range(3))


def _filename(expected, pid):
    """Accept one common source name or exactly one ordered name per scene."""
    if isinstance(expected, tuple) and len(expected) == len(PIDS):
        expected = expected[PIDS.index(pid)]
    if not isinstance(expected, str) or not expected:
        raise ValueError("missing per-scene kernel identity")
    return expected


_bind_source(globals())
