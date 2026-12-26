"""E020 main solution only. Never open the kernel pool or the image strips here."""
from hashlib import sha256
from importlib import import_module
from inspect import Parameter, signature
import json
from pathlib import Path
import sys

from .bindings import DATA, FRAME, HERE, PIDS, R, ROOT
from .solver import Identity


LOCK = json.loads((HERE/"camera_sources.json").read_bytes())
DEFAULTS = dict(shared=None, solution="grail", timing="pds3", bus="v02",
                head="v07", engine="cspice")
FILES = (("-85", "lro_sm_25_grgm900c_l600.bsp"),
         ("-85000", "e020_v02.bc"),
         ("-85610", "lrolc_2012213_2012245_v07.bc"))
# PDS3 line exposure in ms, with the frozen NAC multiplicative correction.
PERIOD_S = .422933 * 1.e-3 * 1.0045
ORBITS = (14225, 14227)


class Eimmart(Identity):
    def check_active(self, cams):
        if any(getattr(cams, k, None) != v for k, v in DEFAULTS.items() if k != "shared"):
            raise ValueError("require E020 GRAIL, PDS3, v02 platform, v07 head and CSPICE")
        if tuple(cams.model.SCENES) != PIDS or set(cams.coverage) != set(PIDS):
            raise ValueError("inactive or inconsistent EIMMARTA camera pair")
        for pid, orbit in zip(PIDS, ORBITS, strict=True):
            c, label = cams[pid], cams.model.SCENES[pid]
            required = dict(PRODUCT_ID=pid, FRAME_ID="RIGHT", PRODUCT_TYPE="CDR",
                            ORBIT_NUMBER=str(orbit), LINE_EXPOSURE_DURATION="0.422933 <ms>")
            if (any(label.get(k) != v for k, v in required.items())
                    or (c.frame, c.f, c.k, c.bore) != ("LRO_LROCNACR", 701.57, 1.83e-5, 2496.)
                    or any("margin_s" not in item for item in cams.coverage[pid].values())):
                raise ValueError("wrong label, right head or incomplete coverage")
        # The two complete platform segments are loaded as one checked CK.
        # The inherited check has already validated every object's file and margin.
        super().check_active(cams)


MAIN = Eimmart((PERIOD_S, PERIOD_S), FILES, 12)


def check_api(rt):
    if (tuple(rt.PIDS) != PIDS or rt.R != R or rt.FRAME != FRAME
            or tuple(rt.PLAN["orbits"]) != ORBITS or rt.PLAN["trial"] != "E020"):
        raise ImportError("wrong E020 target or reference frame")
    args = signature(rt.pair).parameters
    if (tuple(args) != tuple(DEFAULTS)
            or any(p.default != DEFAULTS[k] or p.kind != (Parameter.KEYWORD_ONLY
                    if k in ("head", "engine") else Parameter.POSITIONAL_OR_KEYWORD)
                   for k, p in args.items())):
        raise ImportError("unexpected eimmart_orbit.pair signature")
    signature(rt.build).bind(None, None, 0., 0., half=245)
    signature(rt.world).bind(0., 0.)
    signature(rt.esu).bind(None)
    signature(rt.project).bind(None, 0., 0.)


def load():
    """Resolve only the caller's integrated source tree. No fallback or kernel IO."""
    data = ROOT/DATA
    if str(data) not in sys.path:
        raise ImportError("require the absolute native 04_月球数据 path on sys.path")
    for rel, expected in LOCK["sha256_lf"].items():
        file = ROOT/rel
        if (not file.is_file() or file.resolve() != file
                or sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected):
            raise ImportError("missing or changed camera source "+rel)
    rt = import_module("eimmart_orbit.runtime")
    for name in ("eimmart_orbit.runtime", "eimmart_orbit.contract", "next_orbit.runtime",
                 "next_orbit.reference", "next_orbit.inputs", "next_orbit.gate",
                 "reiner_orbit.runtime", "reiner_orbit.support"):
        if Path(sys.modules[name].__file__).resolve() != data/(name.replace(".", "/")+".py"):
            raise ImportError("shadow camera module "+name)
    check_api(rt)
    return rt, MAIN
