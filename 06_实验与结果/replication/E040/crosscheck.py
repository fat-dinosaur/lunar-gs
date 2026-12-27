"""Optional E040 local audit only. Same first-image cache and camera; alternate resampling."""
from contextlib import chdir
import csv
from itertools import product
from statistics import median, quantiles
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from measure import camera
from replay import OUT, PUB, ROOT, PID, checked_inputs, verify


def check():
    checked_inputs()
    verify(ROOT.cwd() == ROOT, "repository cwd")
    sys.path.insert(0, str(PUB/"reviews/R189"))
    from readings import PIDS, boxes, rectangle
    verify(PIDS[0] == PID, "first product")
    path = ROOT.parents[2] if ROOT.parent.name == "worktrees" and ROOT.parent.parent.name == "local" else ROOT
    with (OUT/"windows.csv").open(encoding="utf8", newline="") as f:
        published = {(int(r["k"]), r["shift"]):r for r in csv.DictReader(f)}
    verify(len(published) == 75, "denominator")
    c, _ = camera()
    # Reversed nesting versus measure.py. No indexing by image values.
    east, north = np.array(list(product(range(-63, 63, 2), repeat=2)), float).T
    errors, hits, refs = [], [], []
    for k in range(-7, 8):
        y, b, x, r = boxes(k)[0]["bounds"]
        with chdir(path):
            codes = rectangle(0, k)
        for name, de, dn in [("base", 0, 0), ("E06", .6, 0), ("E12", 1.2, 0),
                             ("E16", 1.6, 0), ("E24", 2.4, 0), ("N16", 0, 1.6)]:
            p = c.project(east+de, north+256*k+dn, 0., min_margin=64.)
            verify(np.all(p.valid & (p.sample >= x) & (p.sample < r-1) &
                          (p.line >= y) & (p.line < b-1)), "support changed")
            z = map_coordinates(codes, [p.line-y, p.sample-x], output=np.float64,
                                order=1, prefilter=False, mode="constant", cval=np.nan)
            verify(np.isfinite(z).all() and z.min() > 0 and len(z) == 3969, "validity changed")
            if name == "base":
                base = z
                continue
            # The I/F multiplicative conversion factor cancels in the ratio.
            diff = np.abs(np.log(z/base)).tolist()
            med = median(diff)
            p90 = quantiles(diff, n=10, method="inclusive")[-1]
            row = published[k, name]
            verify(int(row["n"]) == len(diff), "grid mismatch")
            errors.extend([abs(med-float(row["median"])), abs(p90-float(row["p90"]))])
            if name == "E16":
                hits.append(med <= .025)
                refs.append(med <= .0174)
    verify(max(errors) <= 1e-12, "quantile difference")
    print("E040 alternate check:", len(errors), "absolute errors, max", max(errors),
          "counts", sum(hits), sum(refs))


if __name__ == "__main__":
    check()
