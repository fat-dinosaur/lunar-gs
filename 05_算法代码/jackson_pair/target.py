"""Pin #12's camera code and validate an already opened main-solution context."""
import hashlib
from importlib import import_module
from inspect import signature
import json
from pathlib import Path
import sys

import numpy as np

from .bindings import DATA, FRAME, HERE, PIDS, R, ROOT
from .solver import Identity


LOCK = json.loads((HERE/"camera_sources.json").read_text(encoding="utf8"))
FILES = (("-85", "lro_es_04_grgm900c_l600.bsp"),
         ("-85000", "lrosc_2013011_2013021_v02.bc"),
         ("-85610", "lrolc_2012366_2013032_v09.bc"))
PERIOD_S = .0009048536
DEFAULTS = dict(shared=None, solution="grail", timing="pds3", bus="v02", engine="direct")


class Jackson(Identity):
    def check_active(self, cams):
        # Attitude/trajectory and label alternatives are for separate sensitivity
        # diagnostics. Never use one to replace the main image solve.
        if (cams.solution, cams.timing, cams.bus) != ("grail", "pds3", "v02"):
            raise ValueError("require GRAIL, PDS3 timing and v02 attitude")
        if tuple(cams.model.SCENES) != PIDS or set(cams.coverage) != set(PIDS):
            raise ValueError("inactive or inconsistent pair")
        for pid in PIDS:
            c = cams[pid]
            m = cams.model.SCENES[pid]
            if ((m["PRODUCT_ID"], m["FRAME_ID"], m["PRODUCT_TYPE"]) != (pid, "RIGHT", "CDR")
                    or (c.frame, c.f, c.k, c.bore) != ("LRO_LROCNACR", 701.57, 1.83e-5, 2496.)
                    or any("margin_s" not in item for item in cams.coverage[pid].values())):
                raise ValueError("unverified right head, label or exposure margin")
        if cams.engine == "cspice":
            return super().check_active(cams)
        if cams.engine != "direct":
            raise ValueError("unknown geometry reader")
        # Direct has no kernel pool. inputs.load already checks its 12 files.
        # Direct.scan stores one slightly padded, fully covered interval per PID.
        sp = cams.model.sp
        if len(sp.scan) != 2 or sp.coverage is not cams.coverage:
            raise ValueError("inactive direct reader")
        for pid, (lo, hi, objects) in zip(PIDS, sp.scan, strict=True):
            c = cams[pid]
            edges = c.et(-.5), c.et(c.nl-.5)
            if (set(objects) != {-85, -85000, -85610}
                    or not np.isfinite([lo, hi, *edges]).all()
                    or not lo <= edges[0] < edges[1] <= hi):
                raise ValueError("direct scan does not cover the complete exposure")


MAIN = Jackson((PERIOD_S, PERIOD_S), FILES, 12)


def check_api(rt):
    if tuple(rt.PIDS) != PIDS or rt.R != R or rt.FRAME != FRAME:
        raise ImportError("wrong reference sphere, frame or target")
    if {k: v.default for k, v in signature(rt.pair).parameters.items()} != DEFAULTS:
        raise ImportError("unexpected next_orbit.pair defaults")
    signature(rt.build).bind(None, None, 0., 0., half=245)
    signature(rt.esu).bind(None)
    signature(rt.world).bind(0., 0.)


def load():
    # The integrated checkout must contain the actual camera modules. No fallback
    # to another worktree, a copy of the old runtime, or an artificial camera.
    for path, digest in LOCK["sha256_lf"].items():
        file = ROOT/path
        if (not file.is_file()
                or hashlib.sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest):
            raise ImportError("missing or changed camera source "+path)
    data = (ROOT/DATA).resolve()
    # This also avoids the optional script-mode sys.path insertion in #12.
    if str(data) not in sys.path:
        raise ImportError("add the absolute native 04_月球数据 path before importing next_orbit")
    runtime = import_module("next_orbit.runtime")
    for name in ("next_orbit.runtime", "next_orbit.reference", "reiner_orbit.runtime"):
        if Path(sys.modules[name].__file__).resolve() != data/(name.replace(".", "/")+".py"):
            raise ImportError("shadow camera module "+name)
    check_api(runtime)
    return runtime, MAIN
