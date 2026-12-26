"""Offline E020 double-right pushbroom API. Use a process-local empty CSPICE pool."""
from contextlib import contextmanager
from functools import lru_cache
import csv
import os

if __package__:
    from .contract import CACHE, CENTER, HERE, FRAME, PIDS, PLAN, R, check, definitions, digest, locked
else:
    from contract import CACHE, CENTER, HERE, FRAME, PIDS, PLAN, R, check, definitions, digest, locked

from next_orbit.runtime import construct, esu, geographic, jacobian, wide, world, Grid, Lines, validate_clock
api = definitions("right", "lonlat local parsed coverage project envelope build",
                  CACHE=CACHE, HERE=HERE, PIDS=PIDS, PLAN=PLAN, CENTER=CENTER, world=world, esu=esu)
project, envelope, local, lonlat = api.project, api.envelope, api.local, api.lonlat


def build(geometry, cams, lon_E, lat_N, half=245):
    return api.build(wide if geometry is None else geometry, cams, lon_E, lat_N, half)


def load(solution, bus, head):
    with (HERE/"inputs.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    check(solution in ("grail","regular") and bus in ("v01","v02") and head in ("v06","v07"),
          "unregistered control")
    paths = []
    check(len({r["file"] for r in rows})==len(rows)==19, "incomplete manifest")
    for r in rows:
        if r["solution"] in ("both", solution, bus, head):
            path = CACHE/r["file"]
            check(path.name==r["file"] and path.parent==CACHE and path.resolve()==path
                  and path.stat().st_size==int(r["bytes"]) and digest(path)==r["sha256"],
                  "invalid file "+path.name)
            if r["kind"]!="label":
                paths.append(path)
    check(len(paths)==12 and paths[-1].name=="e020_"+bus+".bc", "incorrect kernel set")
    return paths


@contextmanager
def pair(shared=None, solution="grail", timing="pds3", bus="v02", *, head="v07", engine="cspice"):
    import spiceypy as sp
    check(shared is None and timing in ("pds3","xml") and engine=="cspice", "offline E020 CSPICE only")
    locked()
    paths = load(solution,bus,head)
    scenes = {pid: api.parsed(pid,timing) for pid in PIDS}
    cams = None
    check(sp.ktotal("ALL")==0, "nonempty kernel pool")
    try:
        for path in paths:
            name = os.path.relpath(path)
            check(name.isascii(), "run from the worktree root")
            sp.furnsh(name)
        check(sp.ktotal("ALL")==len(paths), "unexpected pool")
        for key,value in {"MULTIPLI_LINE_ERROR":.0045, "ADDITIVE_LINE_ERROR":0.,
                          "ADDITIONAL_PREROLL":1024., "CONSTANT_TIME_OFFSET":0.}.items():
            name = "INS-85610_"+key
            try:
                check(float(sp.gdpool(name,0,1)[0])==value, "unexpected time calibration")
            except sp.utils.exceptions.NotFoundError:
                sp.pdpool(name,[value])
        cams = construct(sp,scenes)
        cams.coverage = api.coverage(sp,cams)
        cams.solution, cams.timing, cams.bus, cams.head, cams.engine = solution,timing,bus,head,engine
        for c in cams.values():
            c.pose = lru_cache(maxsize=4096)(c.pose)
        validate_clock(cams,sp,scenes)
        yield cams
    finally:
        if cams is not None:
            for c in cams.values():
                c.pose.cache_clear()
            cams.clear()
        scenes.clear()
        sp.kclear()
