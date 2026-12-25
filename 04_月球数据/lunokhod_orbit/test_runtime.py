"""Integration guards for right camera signs, timing, supports and module isolation."""
import argparse
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main(shared):
    source = shared or HERE.parents[1]
    sys.path.insert(0, str(source/"05_算法代码/wide_stereo"))
    import geometry
    from lunokhod_orbit import runtime as rr
    from lunokhod_orbit.sites import site_checks
    left = geometry.orbit
    rr.check(left is not rr and left.PIDS == ("M1115627847LC", "M1115656261LC"), "wrong legacy module")
    with rr.pair(shared) as cams:
        rr.check(tuple(cams) == ("M1113965174RC", "M1113986482RC"), "wrong new module")
        try:
            with left.pair(shared):
                raise AssertionError("nested CSPICE access")
        except ValueError as e:
            rr.check("empty SPICE pool" in str(e), "unexpected CSPICE error")
        rr.check(cams.model.sp.ktotal("ALL") == 13, "changed kernel pool")
        for pid in rr.PIDS:
            c = cams[pid]
            rr.check(c.inside(23.5, -.5) and c.inside(5023., 52223.) and not c.inside(5023.5, 0.)
                     and not c.inside(24., 52223.5) and not c.inside(23., 0.), "right science mask")
            rr.check(abs(c.period-.0008534232) < 1e-14, "clock period")
            s, l = c.project(rr.world(*rr.PROBE))
            p = c.ray(s, l).intercept(rr.R)
            displacement = (c.ray(s+1, l).intercept(rr.R)-p)@rr.esu(p)
            rr.check(displacement[0] > 1 and c.pitch < 0, "right orientation")
            report = rr.parsed(pid)
            rr.check(report["label_bytes"] == 5064 and report["FRAME_ID"] == "RIGHT", "label")
        for k, pos in enumerate((rr.CENTER, rr.PROBE)):
            result = site_checks(geometry, cams, dict(lon_e_deg=pos[0], lat_n_deg=pos[1], site="test"))
            rr.check(result["zero_visible"] == k, "wrong support")
            rr.check(result["check_max_px"] < .01, "fast versus direct projection")
    rr.check(cams.model.sp.ktotal("ALL") == 0 and geometry.orbit is left, "incomplete cleanup")
    print("OK: namespace, pool isolation, dual-R labels, line clock, science edges, probe and negative")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--shared", type=Path)
    main(p.parse_args().shared)
