"""E020 synthetic development camera integration. Held release belongs to the owner."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from next_sim import simulate as legacy
from next_sim import checks as diagnostics
from next_sim.release14 import once, pack
from eimmart_sim.recipes import (CFG, CACHE, candidates, local, fingerprint, load_cases,
                                 require as check, require_release)
from eimmart_sim.handoff import PIDS
from eimmart_sim.windows import audit

np, base = legacy.np, legacy.base
R, FRAME = CFG["truth"]["R"], CFG["frame"]
N, NL, NS = CFG["images"]["shape"]
LO, HI = CFG["images"]["detector_span"]
check(tuple(CFG["camera"]) == PIDS and (R, FRAME) == (1737400, "MOON_ME_DE421"), "plan")
Albedo, detector, directions = legacy.Albedo, legacy.detector, legacy.directions
wide_module = diagnostics.wide_module
inspect = local(diagnostics.inspect, CFG=CFG)


class Surface(legacy.Surface):
    """Only the horizontal population changes. Keep analytic relief, rim, chart and grid."""
    __init__ = local(legacy.Surface.__init__, candidates=candidates, CFG=CFG)


render = local(legacy.render, PIDS=PIDS, CFG=CFG, FRAME=FRAME)
support = local(legacy.support, PIDS=PIDS, CFG=CFG)
_arrays = local(legacy.arrays, CFG=CFG, Surface=Surface, PIDS=PIDS, render=render, support=support)


def runtime():
    from eimmart_orbit import runtime as rt
    check(Path(rt.__file__).resolve() == HERE.parent/"eimmart_orbit"/"runtime.py"
          and tuple(rt.PIDS) == PIDS and rt.R == R and rt.FRAME == FRAME, "E020 camera or frame")
    return rt


def native(rt, cams):
    check(isinstance(cams, rt.Cameras) and hasattr(cams, "coverage")
          and (cams.solution, cams.timing, cams.bus, cams.engine) == ("grail", "pds3", "v02", "direct"),
          "E020 requires the direct GRAIL PDS3 v02 runtime")
    check(tuple(cams) == PIDS, "E020 dual-right order")
    for pid, c in cams.items():
        check((c.pid, c.pitch, c.bore, c.f, c.k, c.ns, c.nl, c.span) ==
              (pid, -.007, 2496., 701.57, 1.83e-5, 5064, 52224, (24, 5024)),
              "E020 native right calibration")


def arrays(cams, case):
    check(case == CFG["development"], "development only")
    check(tuple(cams) == PIDS and all(cams[p].pid == p for p in PIDS), "E020 camera order")
    return _arrays(cams, case)


def generate(cams, split, index, case, verify=False):
    if split != "dev" or index != 1:
        require_release()
    check(case == CFG["development"], "development only")
    rt = runtime()
    native(rt, cams)
    _, coverage = audit(cams)
    image, truth, report = arrays(cams, case)
    surface = Surface(case)
    report["support"] = coverage
    report["development"] = inspect(surface, image, truth,
                                    rt.build(wide_module(), cams, surface.lon, surface.lat))
    d = CACHE/split/str(index)
    check(d.resolve() == d and (verify or not d.exists()), "existing or redirected output")
    for name, values in (("image", image), ("truth", truth)):
        blob = pack(np, values)
        once(d/(name+".npz"), blob, verify)
        report[name+"_sha256"] = fingerprint(blob)
    once(d/"checks.json", (json.dumps(report, indent=2, allow_nan=False)+"\n").encode(), verify)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--released", type=Path, help="closed here")
    args = parser.parse_args()
    split, (dev,) = load_cases(args.released)
    rt = runtime()
    with (rt.pair() if args.shared is None else rt.pair(args.shared)) as cams:
        print(json.dumps(generate(cams, split, 1, dev, args.verify), indent=2))


if __name__ == "__main__":
    main()
