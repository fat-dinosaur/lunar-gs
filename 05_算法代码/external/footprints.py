"""Identical, mask-aware surface and footprint reductions for simulations and images."""
from functools import lru_cache
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"04_月球数据/laser_support"))
from laser_support import Grid, Plan  # noqa: E402


@lru_cache(maxsize=6)
def plans(lon, lat):
    grid = Grid(97, lon, lat)
    return Plan(grid, offsets_es_m=[], guard_m=0.), Plan(grid)


def footprint(chart, mask, lon, lat):
    nominal, guarded = [p.apply(chart, mask) for p in plans(lon, lat)]
    result = {"n": int(np.count_nonzero(mask & np.isfinite(chart))),
              "center_m": float(chart[48, 48]) if mask[48, 48] and np.isfinite(chart[48, 48]) else None,
              "clearance_m": float(nominal["clearance_m"][0])}
    for j, d in enumerate((40, 30, 50)):
        result[f"nominal{d}"] = bool(nominal["ok"][j])
        result[f"guard{d}"] = bool(guarded["ok"][j])
        for key, name in [("disc", "d"), ("gaussian", "g")]:
            result[f"{name}{d}_m"] = float(nominal[key+"_m"][j, 0]) if nominal["ok"][j] else None
    ok = result["guard40"]
    for name in ("min", "max"):
        result["bound_"+name+"_m"] = float(guarded["guarded_disc_"+name+"_m"][0]) if ok else None
    result["shifted40_m"] = guarded["disc_m"][0, 1:].tolist() if ok else []
    return result
