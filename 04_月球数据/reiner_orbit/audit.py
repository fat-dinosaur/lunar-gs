"""Analytic, non-orbital rig. No data source, spacecraft state, regional lock or kernel."""
import argparse
from datetime import datetime, timedelta
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

if __package__:
    from .runtime import FRAME, FIXED, R, check, pair, world, jacobian
    from .support import sweep
else:
    from runtime import FRAME, FIXED, R, check, pair, world, jacobian
    from support import sweep

EPOCH = datetime(2000, 1, 1)
MID = (52224-1)/2
LINE_S = .0010045
PREROLLS = (1000., 2000.)
IDS = ("M0000000001LC", "M0000000002LC")
INTERVALS = {obj: [(999., 1060.), (1999., 2060.)] for obj in (-85, -85000, -85600)}


def records():
    def utc(t):
        return (EPOCH+timedelta(seconds=t)).isoformat(timespec="milliseconds")
    def clock(t):
        sec, tick = divmod(round(t*65536), 65536)
        return f"1/{sec}:{tick:05d}"
    out = []
    for pid, pre in zip(IDS, PREROLLS):
        first, end = pre+1024*LINE_S, pre+(1024+52224)*LINE_S
        row = dict(FIXED, PRODUCT_ID=pid, LINE_EXPOSURE_DURATION="1.000000 <ms>",
                   SPACECRAFT_CLOCK_START_COUNT=clock(first), SPACECRAFT_CLOCK_STOP_COUNT=clock(end),
                   START_TIME=utc(first), STOP_TIME=utc(end))
        row["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"] = clock(pre)
        out.append(row)
    return out


class Rig:
    """Piecewise straight flight parallel to +Z, fixed boresights, local units explicit."""
    optical = {"FOCAL_LENGTH": [699.62], "BORESIGHT_SAMPLE": [2548.], "OD_K": [1.81e-5],
               "PIXEL_SAMPLES": [5064.], "BORESIGHT_LINE": [0.], "PIXEL_PITCH": [.007],
               "TRANSX": [0., 0., .007], "TRANSY": [0., .007, 0.],
               "MULTIPLI_LINE_ERROR": [.0045], "ADDITIVE_LINE_ERROR": [0.],
               "CONSTANT_TIME_OFFSET": [0.], "ADDITIONAL_PREROLL": [1024.]}

    @staticmethod
    def namfrm(frame):
        check(frame == "LRO_LROCNACL", "head")
        return -85600

    def gdpool(self, name, first, count):
        check(name.startswith("INS-85600_") and first == 0, "instrument lookup")
        return np.array(self.optical[name.removeprefix("INS-85600_")][:count])

    @staticmethod
    def scs2e(sat, value):
        check(sat == -85 and value.startswith("1/"), "clock")
        i, j = map(int, value[2:].split(":"))
        return i+j/65536.

    @staticmethod
    def str2et(text):
        return (datetime.fromisoformat(text)-EPOCH).total_seconds()

    @staticmethod
    def state(et):
        j = int(et > 1500.)
        line = (et-PREROLLS[j])/LINE_S-1024.5
        return (-18000., 18000.)[j], (line-MID)*1.1

    def spkpos(self, body, et, frame, correction, origin):
        check((body, frame, correction, origin) == ("-85", FRAME, "NONE", "MOON"), "position chain")
        y, z = self.state(et)
        return np.array([R+60000., y, z])/1000., 0.

    def pxform(self, source, dest, et):
        check((source, dest) == ("LRO_LROCNACL", FRAME), "rotation chain")
        y, _ = self.state(et)
        x = np.array([0., 0., 1.])
        z = np.array([-60000., -y, 0.])/math.hypot(60000., y)
        return np.column_stack([x, np.cross(z, x), z])

    @staticmethod
    def vsep(a, b):
        return math.atan2(np.linalg.norm(np.cross(a, b)), a@b)


def run():
    check(all(pool["num_threads"] == 1 for pool in threadpool_info()), "need single CPU thread")
    with pair(records(), Rig(), INTERVALS) as cams:
        result = dict(kind="synthetic straight lines only", origin_deg=[0., 0.], clocks=cams.clocks)
        pose_error, bore_error, px_error = [], [], []
        for i, c in enumerate(cams.values()):
            for v in (0., 13056., MID, 39167., 52223.):
                for u in (40., 2531.5, 5039.):
                    ray = c.ray(u, v)
                    hit = ray.intercept(R)
                    px_error.append(math.dist(c.project(hit), (u, v)))
                # Independent expected coordinates on the boresight.
                expected = np.array([R, 0., (v-MID)*1.1])
                center = np.array([R+60000., (-18000., 18000.)[i], expected[2]])
                pose_error.append(math.dist(c.ray(2547., v).center, center))
                bore_error.append(math.dist(c.project(expected), (2547., v)))
        result.update(rays=len(px_error), roundtrip_max_px=max(px_error),
                      pose_error_m=max(pose_error), boresight_error_px=max(bore_error))
        check(result["roundtrip_max_px"] < .002 and result["pose_error_m"] < 1.e-6 and
              result["boresight_error_px"] < 1.e-6, "rig closure")
        p = world(0., 0.)
        A = np.vstack([jacobian(c, p) for c in cams.values()])
        result["jacobian_px_per_m_esu"] = A.tolist()
        result["support"] = sweep(cams, 0., 0.)
        errs, gaps = [], []
        for z in range(-11000, 11001, 250):
            q = world(0., 0., z)
            xy = [c.project(q) for c in cams.values()]
            if all(c.inside(*x) for c, x in zip(cams.values(), xy)):
                rays = [c.ray(*x) for c, x in zip(cams.values(), xy)]
                back, gap, angle = cams.model.triangulate(*rays)
                errs.append(math.dist(back, q))
                gaps.append(gap)
                if not z:
                    result["zero_angle_deg"] = angle
        n = result["support"]["checks"]["center_0px"]["count"]
        check(0 < n == len(errs) < 89 and max(errs) < .003, "expected valid and invalid nodes")
        result.update(triangulations=n, max_closure_m=max(errs), max_gap_m=max(gaps))
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    report = run()
    text = json.dumps(report, indent=2, allow_nan=False)+"\n"
    path = Path(__file__).with_name("synthetic.json")
    if args.save:
        path.write_text(text, encoding="utf8", newline="\n")
    else:
        check(path.read_text(encoding="utf8") == text, "synthetic audit changed")
    print(text)
