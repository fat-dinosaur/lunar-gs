"""Aggregate already registered cases. First-order shift explanation is post hoc."""
from collections import Counter
import csv
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import theory as t
import render as r
import score as s


def load(name):
    with (t.HERE/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def shifted(ratio,material=.12):
    amp = .16*t.normalize(np.array(ratio))
    c = (t.G@t.BASIS.T)*amp
    radii = np.hypot(c,material)
    ph = np.arctan2(c,material)
    delta = r.FREQ*(t.VIEW[0]-t.VIEW[1])@t.BASIS.T
    out = {}
    for h in (0,4,-4,8):
        cov = np.sum(radii[0]*radii[1]*np.cos(ph[0]-ph[1]-h*delta))
        out[str(h)] = float(cov/np.prod(np.linalg.norm(radii,axis=1)))
    return out


def summarize():
    rows = load("decision.csv")
    scores = load("scores.csv")
    out = []
    for mode in s.MODES:
        for law in t.LAWS:
            for a,b in t.RATIOS:
                for material in r.MATERIAL:
                    ratio = f"{a}_{b}"
                    z = [x for x in rows if (x["mode"],x["law"],x["material"],x["ratio"])==
                         (mode,law,material,ratio)]
                    values = [x for x in scores if (x["mode"],x["law"],x["material"],x["ratio"],
                              x["candidate"])==(mode,law,material,ratio,"true")]
                    t.require(len(z)==len(values)==12,"group")
                    good = [float(x[q+"_rho"]) for x in values for q in ("a","b") if x[q+"_ok"]=="1"]
                    out.append(dict(mode=mode,law=law,material=material,ratio=ratio,n=len(z),
                                    true_valid_phases=len(good),true_min=min(good,default=None),
                                    true_max=max(good,default=None),
                                    **{k:sum(int(x[k]) for x in z) for k in
                                       ("true_eligible","true_hit","false_hit","both_hit")},
                                    **{k:sum(x["outcome"]==k for x in z) for k in s.OUTCOMES},
                                    **{"same_"+c:sum(x["outcome"]=="false_same" and x["a"]==c for x in z)
                                       for c in r.CAND[1:]}))
    candidate = []
    for mode in s.MODES:
        for c in r.CAND:
            z = [x for x in scores if x["mode"]==mode and x["candidate"]==c]
            candidate.append(dict(mode=mode,candidate=c,n=len(z),
                                  eligible=sum(x["a_ok"]==x["b_ok"]=="1" for x in z),
                                  hit=sum(int(x["hit"]) for x in z)))
    theta = np.arange(256)*2*math.pi/256
    cone = np.stack((np.cos(theta),np.sin(theta)),axis=1)*.5
    return {"calibration.csv":out,"profiles.csv":candidate,
            "envelope.json":dict(ring_numeric=t.weighted(t.exact_ls(cone),np.full(256,1/256)),
                                 LS_sines_linear_shifts={f"{a}_{b}":shifted((a,b)) for a,b in t.RATIOS})}


if __name__=="__main__":
    t.emit(summarize())
