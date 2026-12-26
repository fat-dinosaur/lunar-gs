"""A Jackson-only binding of E008 with a post-search extension to ten maps."""
from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np

from .bindings import (ADDED, ALG, METHODS, N, PIDS, SIX, SPACING, UPDATES, Strip,
                       bind_dense, definitions, diagnostic_functions, estimators)


@dataclass(frozen=True)
class Identity:
    periods: tuple
    files: tuple
    count: int

    def __post_init__(self):
        ids = {"-85", "-85000", "-85610"}
        if (len(self.periods) != 2 or not all(np.isfinite(v) and v > 0 for v in self.periods)
                or len(self.files) != 3 or set(dict(self.files)) != ids or self.count < 3):
            raise ValueError("incomplete dual-right metadata")

    def check(self, cams):
        if tuple(cams) != PIDS:
            raise ValueError("expected ordered JACKSONPK01 right cameras")
        for pid, period in zip(PIDS, self.periods):
            c = cams[pid]
            if (c.pid != pid or c.id != -85610 or c.span != (24, 5024)
                    or (c.nl, c.ns) != (52224, 5064) or c.pitch != -.007
                    or not np.isfinite(c.period) or abs(c.period-period) > 1.e-14):
                raise ValueError("wrong native right camera or timing")
            info = cams.coverage[pid]
            if set(info) != set(dict(self.files)):
                raise ValueError("incomplete or ambiguous kernel coverage")
            for obj, expected in self.files:
                item = info[obj]
                if item["file"] != expected:
                    raise ValueError("wrong SPK or CK for JACKSONPK01")
                if "margin_s" in item:
                    margin = item["margin_s"]
                    if not np.isfinite(margin) or margin < 0:
                        raise ValueError("discontinuous exposure coverage")
        self.check_active(cams)

    def check_active(self, cams):
        if cams.model.sp.ktotal("ALL") != self.count:
            raise ValueError("require active JACKSONPK01 kernel context")


_LEGACY = ALG+"double_right/solver.py"
_COMMON = dict(np=np, Integral=Integral, Real=Real, Strip=Strip, N=N, SPACING=SPACING,
               PIDS=PIDS, METHODS=SIX, UPDATES=UPDATES)
_helpers = definitions(_LEGACY, ("native_strips", "distinct_rivals"), _COMMON)
native_strips = _helpers["native_strips"]
distinct_rivals = _helpers["distinct_rivals"]


def _extend(core, extra, maps):
    """All six estimates and old support are fixed before any extra call."""
    new = extra.refine(maps["images"], maps["plane"], maps["stereo"], maps["prior"],
                       maps["gs"], maps["inverse"], maps["slopes"], gsd_m=SPACING)
    values = dict(traditional=new["traditional"], p_direct=new["diagnostics"]["p_direct"],
                  p_gs=new["p_gs"], p_inverse=new["p_inverse"])
    out = dict(maps, common6=maps["common"].copy(), common=maps["common"].copy())
    support = np.isfinite(maps["stereo"])
    for name in ADDED:
        z = values[name]
        finite = np.isfinite(z)
        if (z.shape != (N, N) or np.isinf(z).any() or np.any(finite & ~support)
                or np.any(abs(z[finite]-maps["stereo"][finite]) > 2.501)):
            raise ValueError("invalid extra height or support")
        inside = core.orientation(z, maps["plane"], maps["slopes"], step=SPACING)
        out[name], out[name+"_inside"] = z, inside
        out["common"] &= finite & inside
    return out


class Solver:
    """Bound once to one runtime. No changes to the functions' global dictionaries."""
    def __init__(self, runtime, identity):
        self.rt = runtime
        self.identity = identity
        self.core = bind_dense(runtime)
        forward, inverse, self.extra = estimators()
        self._env = dict(_COMMON, rt=runtime, check_pair=identity.check, core=self.core,
                         forward=forward, inverse=inverse)
        self.six = SimpleNamespace(**definitions(_LEGACY, ("_location", "native_strips",
            "build_views", "distinct_rivals", "optimize", "solve_pair"), self._env))
        self.diagnostics = diagnostic_functions(self.core)

    def build_views(self, cams, lon, lat, strips):
        return self.six.build_views(cams, lon, lat, strips)

    def solve_pair(self, cams, lon, lat, strips):
        result, maps = self.six.solve_pair(cams, lon, lat, strips)
        if result["status"] != "ok":
            return result, {}
        out = _extend(self.core, self.extra, maps)
        # Retain E008 result schema. Counts describe the returned common support.
        counts = dict(result["counts"], common=int(out["common"].sum()))
        return dict(result, counts=counts), out

    def sparse_witness(self, cams, lon, lat, strips, bounds, chosen=None):
        from .sparse import bind_sparse
        env = dict(self._env, sparse=bind_sparse(), native_strips=native_strips,
                   _location=self.six._location)
        witness = definitions(_LEGACY, ("sparse_witness",), env)["sparse_witness"]
        return witness(cams, lon, lat, strips, bounds, chosen)


@lru_cache(None)
def _production():
    from .target import load
    return Solver(*load())


def solve_pair(cams, lon, lat, strips):
    """Return E008-style result and maps. Inputs in native PID order; caller owns rt.pair."""
    return _production().solve_pair(cams, lon, lat, strips)


def build_views(cams, lon, lat, strips):
    return _production().build_views(cams, lon, lat, strips)


def sparse_witness(cams, lon, lat, strips, bounds, chosen=None):
    """Explicit bounds only. No site tables are read and no dense input is changed."""
    return _production().sparse_witness(cams, lon, lat, strips, bounds, chosen)


def independent_route(cams, lon, lat, strips, result, bounds=None):
    choice = result.get("chosen") if result["status"] == "ok" else None
    witness = sparse_witness(cams, lon, lat, strips, [] if bounds is None else bounds, choice)
    return dict(result, sparse=witness)
