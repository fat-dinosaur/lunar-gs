"""E014 double-right camera contract. Runtime import does not open any kernel pool."""
from contextlib import contextmanager
from functools import lru_cache
import os
import sys
from types import SimpleNamespace

import numpy as np

if __package__:
    from .reference import CACHE, CENTER, FRAME, HERE, PIDS, PLAN, R, check, definitions
else:
    from reference import CACHE, CENTER, FRAME, HERE, PIDS, PLAN, R, check, definitions

if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from reiner_orbit.runtime import model, world, esu, jacobian, R as base_radius, FRAME as base_frame

check((base_radius, base_frame) == (R, FRAME), "mismatched reference sphere")

api = definitions("right", "lonlat local parsed coverage project envelope build",
                  world=world, esu=esu)
lonlat, local, parsed, coverage = api.lonlat, api.local, api.parsed, api.coverage
wide = definitions("wide", "Grid Lines", orbit=SimpleNamespace(R=R, world=world, esu=esu))
Grid, Lines = wide.Grid, wide.Lines


class Cameras(dict):
    """Ordered; each instance is valid only inside the opening context manager."""


def construct(backend, scenes):
    ids = tuple(scenes)
    check(len(ids) == 2 and all(pid.endswith("RC") for pid in ids), "expected two right heads")
    pb = model(backend, scenes)
    pb.geographic = geographic
    cams = Cameras((pid, pb.NAC(pid)) for pid in ids)
    cams.model = pb
    for c in cams.values():
        check((c.id, c.frame, c.span, c.pitch, c.f, c.k, c.bore, c.ns, c.nl) ==
              (-85610, "LRO_LROCNACR", (24, 5024), -.007, 701.57, 1.83e-5, 2496., 5064, 52224),
              "wrong detector")
    return cams


def geographic(p):
    p = np.asarray(p, float)
    r = np.linalg.norm(p)
    check(p.shape == (3,) and r > 0 and np.isfinite(r), "bad vector")
    return np.degrees(np.arcsin(p[2]/r)), np.degrees(np.arctan2(p[1], p[0])) % 360, r


def project(cams, lon_deg, lat_deg, h_m=0.):
    check(tuple(cams) == PIDS, "closed or wrong pair")
    return api.project(cams, lon_deg, lat_deg, h_m)


def envelope(cams, lon_deg, lat_deg, heights_m):
    check(tuple(cams) == PIDS, "closed or wrong pair")
    return api.envelope(cams, lon_deg, lat_deg, heights_m)


def build(geometry, cams, lon_E, lat_N, half=245):
    """E008 calling convention. Use None or runtime.wide for the pinned Grid/Lines."""
    return api.build(wide if geometry is None else geometry, cams, lon_E, lat_N, half)


@contextmanager
def pair(shared=None, solution="grail", timing="pds3", bus="v02", *, engine="direct"):
    """Use only checked private copies of public kernels. Never search shared folders."""
    check(shared is None, "no shared data lookup")
    check(solution in ("grail", "regular") and timing in ("pds3", "xml") and bus in ("v02", "v01"),
          "invalid ephemeris, clock or attitude")
    if __package__:
        from .gate import locked
    else:
        from gate import locked
    locked()
    if __package__:
        from .inputs import load
    else:
        from inputs import load
    paths = load(solution, bus)
    scenes = {pid: parsed(pid, timing) for pid in PIDS}
    check(engine in ("direct", "cspice"), "unknown reader")
    if engine == "direct":
        if __package__:
            from .direct import Direct
        else:
            from direct import Direct
        sp = Direct(paths, scenes)
        sp.check_fk()
        cams = construct(sp, scenes)
        cams.coverage = sp.coverage
        cams.solution, cams.timing, cams.bus, cams.engine = solution, timing, bus, engine
        for c in cams.values():
            c.pose = lru_cache(maxsize=60000)(c.pose)
        try:
            validate_clock(cams, sp, scenes)
            yield cams
        finally:
            for c in cams.values():
                c.pose.cache_clear()
            sp.me.cache_clear()
            for _, _, rec in sp.scan:
                rec[-85].polynomial.cache_clear()
            sp.scan.clear()
            sp.body.clear()
            scenes.clear()
            cams.clear()
        return
    import spiceypy as sp
    cams = None
    check(sp.ktotal("ALL") == 0, "need an empty process-local pool")
    try:
        for path in paths:
            name = os.path.relpath(path)
            check(name.isascii(), "run from worktree root")
            sp.furnsh(name)
        check(sp.ktotal("ALL") == len(paths), "unexpected pool")
        # Same four timing coefficients as the frozen project clock law. The
        # optical IK is verified separately. Never overwrite conflicting data.
        for key, value in {"MULTIPLI_LINE_ERROR": .0045, "ADDITIVE_LINE_ERROR": 0.,
                           "ADDITIONAL_PREROLL": 1024., "CONSTANT_TIME_OFFSET": 0.}.items():
            name = "INS-85610_"+key
            try:
                check(float(sp.gdpool(name, 0, 1)[0]) == value, "unexpected time calibration")
            except sp.utils.exceptions.NotFoundError:
                sp.pdpool(name, [value])
        cams = construct(sp, scenes)
        cams.coverage = coverage(sp, cams)
        cams.solution, cams.timing, cams.bus, cams.engine = solution, timing, bus, engine
        validate_clock(cams, sp, scenes)
        yield cams
    finally:
        scenes.clear()
        if cams is not None:
            cams.clear()
        sp.kclear()


def validate_clock(cams, sp, scenes):
    for pid, cam in cams.items():
        for col in ("START", "STOP"):
            line = -.5 if col == "START" else cam.nl-.5
            t = cam.et(line)
            m = scenes[pid]
            check(abs(sp.str2et(m[col+"_TIME"])-t)*1000 <= PLAN["checks"]["max_utc_edge_ms"],
                  pid+" UTC edge")
            clock = sp.scs2e(-85, m["SPACECRAFT_CLOCK_"+col+"_COUNT"])
            check(abs(clock-t)*1000 <= PLAN["checks"]["max_sclk_edge_ms"], pid+" SCLK edge")
