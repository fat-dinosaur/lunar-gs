"""Standalone public-geometry and entirely missing input tests, no images opened."""
from pathlib import Path
from types import ModuleType
import sys

import numpy as np


def main():
    # Emulate an occupied top-level runtime namespace without importing an
    # old camera module. The private E008 binding must leave it untouched.
    if "runtime" in sys.modules:
        raise RuntimeError("use an isolated check process")
    sentinel = ModuleType("runtime")
    sentinel.PIDS = ("unrelated",)
    sys.modules["runtime"] = sentinel
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from double_right import PIDS, ROOT, Strip, build_views, rt, solve_pair, sparse_witness
        if sys.modules["runtime"] is not sentinel or rt is sentinel or rt.PIDS != PIDS:
            raise RuntimeError("runtime collision")
        with rt.pair(shared=ROOT, solution="grail", timing="pds3", bus="v02") as cams:
            lon, lat = rt.PROBE
            bad = np.full((400, 5064), np.nan, dtype=np.float32)
            point = rt.world(lon, lat)
            strips = tuple(Strip(bad, round(cams[pid].project(point)[1])-200) for pid in PIDS)
            views = build_views(cams, lon, lat, strips)
            for v, st in zip(views, strips):
                if v.first > st.top-40 or v.last < st.top+399+40:
                    raise RuntimeError("narrow scan support")
            negative = rt.build(type_of_grid(), cams, *rt.CENTER)[0]
            uv = negative.project(negative.grid.radial(0., 0.), 0.)
            if np.isfinite(uv).any():
                raise RuntimeError("out-of-field center was clipped")
            record, arrays = solve_pair(cams, lon, lat, strips)
            if record["status"] != "no_overlap" or arrays or record["chosen"] is not None:
                raise RuntimeError("all-missing dense input must be rejected")
            check = sparse_witness(cams, lon, lat, strips, (-11000., 11000.))
            if check["status"] != "insufficient_valid_pixels" or check["height_m"] is not None:
                raise RuntimeError("all-missing sparse input must be rejected")
        if cams.model.sp.ktotal("ALL") or sys.modules["runtime"] is not sentinel:
            raise RuntimeError("active kernel pool or namespace leak")
        print("OK: namespace, science boundaries, line halo, missing dense and sparse input, pool")
    finally:
        sys.modules.pop("runtime", None)


def type_of_grid():
    from double_right.bindings import core
    return core


if __name__ == "__main__":
    main()
