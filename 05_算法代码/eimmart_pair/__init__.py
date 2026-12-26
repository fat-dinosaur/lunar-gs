"""E020 EIMMARTA dual-right solver. No camera import until production use."""
from .bindings import METHODS, N, PIDS, ROOT, SIX, SPACING, UPDATES, Strip, orientation
from .solver import (build_views, independent_route, native_strips, solve_pair,
                     sparse_witness, _production)

__all__ = ("METHODS", "N", "PIDS", "ROOT", "SIX", "SPACING", "UPDATES", "Strip",
           "build_views", "independent_route", "native_strips", "solve_pair", "sparse_witness",
           "orientation")


def __getattr__(name):
    if name == "rt":
        return _production().rt
    if name == "core":
        return _production().core
    raise AttributeError(name)
