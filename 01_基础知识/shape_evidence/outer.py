"""Only the public E016 inverse and linked multiscale scan. Does not import torch."""
from importlib.util import module_from_spec, spec_from_file_location
from functools import lru_cache
from pathlib import Path

from . import estimate, solve
from .support import T, check, inputs, shapes


@lru_cache(maxsize=1)
def _inverse():
    # Loading the package initializer would pull in a GS proposal dependency.
    path = Path(__file__).resolve().parents[2]/"05_算法代码"/"guarded_gs"/"inverse.py"
    spec = spec_from_file_location("_e019_e016_inverse", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.box_bounds


def outer(codes):
    from certified_patch import scan
    _, tight = _inverse()(codes)
    linked = scan(*tight, slopes=("-1/2", "1/2"), slope="1/4", gsd_m=1,
                  shift_m=("1/16", "1/16"), cap_m=4, scales=(1, 2, 4, 8), linked=True)
    check(not linked.empty, "empty linked scan")
    return linked


def holes(linked):
    from certified_patch import T as scan_ticks
    check(T % scan_ticks == 0, "scan grid")
    unit = T // scan_ticks
    return [(y, x, tuple((int(l)*unit, int(h)*unit) for l, h in slots))
            for y, row in enumerate(linked.rows) for x, slots in enumerate(row)
            if len(slots) > 1]


def from_outer(initial_m, linked, *, family):
    lower, upper = linked.envelope_m()
    if family == "intervals":
        z, a, b = inputs(initial_m, lower, upper)
        return solve(z, shapes(z, a, b, holes(linked)), family)
    return estimate(initial_m, lower, upper, family=family)
