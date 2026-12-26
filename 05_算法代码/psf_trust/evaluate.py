"""Evaluation adapter only. Neither truth functions nor labels enter the reader."""
import csv
from fractions import Fraction as Q
from io import StringIO
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ALG = HERE.parent
ROOT = ALG.parent
sys.path[:0] = [str(ALG),str(ALG/"positive_splat"),str(ROOT/"04_月球数据")]
from psf_trust.guard import INPUT_ERROR
from psf_trust.prior import budget, check_domain
from psf_trust.reader import prepare, propose

from camera import Camera, material, lattice, PHASE, STEPS
from screen_truth import reference


def require(condition,detail):
    if not condition:
        raise ValueError(detail)


def export_table():
    folder = ROOT/"06_实验与结果/replication/E017/raw_tables"
    out = {}
    for path in sorted(folder.glob("trials_*.csv")):
        with path.open("r",encoding="ascii",newline="") as source:
            for r in csv.DictReader(source):
                if (r["area"],r["motion"],r["camera"]) != ("1","0","0"):
                    continue
                if r["method"] not in ("positive5","inv_high10"):
                    continue
                idx = int(r["surface"]),float(r["h"]),int(r["phase"]),r["method"]
                require(idx not in out and not r["failure"],idx)
                out[idx] = {k:float(r[k]) for k in ("estimate","response","target","derivative","low","high")}
    require(len(out)==240,"unexpected E017 subset")
    return out


def inputs(s,h):
    cam = Camera(s,0,0)
    lattice_xy = lattice(h)
    P,dP = cam.project(lattice_xy)[:2]
    centers = [cam.project(h*np.asarray(phase))[0] for phase in PHASE]
    C = material(lattice_xy)[0]
    return cam,(P,dP,C,centers,h,budget(h<=.125))


def cases(table,s,h,cam,centers):
    for label,sign in (("low",-1),("high",1)):
        yield "registered", sign*.02*h, [table[s,h,p,"positive5"][label] for p in range(8)]
    if (s,h)==(1,.5):
        for t in (0.,-1e-5,1e-5):
            yield "micro", t, [float(reference(cam,q,h,area=True,t=t)[0]) for q in centers]


def run():
    check_domain()
    table = export_table()
    rows, checks = [], []
    for s,h in product(range(3),STEPS):
        cam, public = inputs(s,h)
        bundle = prepare(*public)
        for p,e in enumerate(bundle.envelopes):
            for method in ("positive5","inv_high10"):
                r = table[s,h,p,method]
                v,j = getattr(bundle,method)[p]
                require((r["estimate"],r["response"])==(v,j),"baseline mismatch")
            checks.append(dict(h=h,surface=s,phase=p,
                               U=float(e.radius0),V=float(e.radius1),
                               value_error=float(abs(e.value-Q(r["target"]))),
                               slope_error=float(abs(e.slope-Q(r["derivative"])))))
        for role,t,obs in cases(table,s,h,cam,public[3]):
            for setting,eps in (("base",INPUT_ERROR),("stress",INPUT_ERROR+Q(1,2**22))):
                guard,predictions = propose(bundle,obs,eps)
                # Ground truth is accessed for scoring after prediction.
                bounds = [float(sign*x) for sign,lo,hi in guard.branches for x in (lo,hi)]
                rows.append(dict(budget=setting,role=role,surface=s,h=h,t=t,
                                 status=guard.status,contains=int(guard.contains(t)),
                                 lower=min(bounds,default=None),upper=max(bounds,default=None),
                                 **predictions))
    require(len(rows)==66 and len(checks)==120,"missing evaluations")
    return rows,checks


def metrics(rows,method):
    pairs = [(r["t"],r[method]) for r in rows]
    fractions = [abs(d/t) for t,d in pairs if d!=0 and t!=0]
    return dict(n=len(rows), moves=sum(d!=0 for t,d in pairs),
                wrong=sum(t*d<0 for t,d in pairs), at_zero=sum(t==0 and d!=0 for t,d in pairs),
                overshoot=sum(t*d>0 and abs(d)>abs(t) for t,d in pairs),
                mean_error_mm=sum(abs(t-d) for t,d in pairs)*1000/len(pairs),
                median_fraction=median(fractions) if fractions else None)


def summarize(rows,checks):
    out = {}
    for setting in ("base","stress"):
        subset = [r for r in rows if r["budget"]==setting]
        methods = ("positive5","inv_high10","guard_positive5","guard_inv_high10")
        report = {}
        for role in ("registered","micro"):
            part = [r for r in subset if r["role"]==role]
            report[role] = {k:metrics(part,k) for k in methods}
        report["missed"] = sum(not r["contains"] for r in subset)
        report["empty"] = sum(r["status"]=="empty" for r in subset)
        report["by_h"] = {str(h):metrics([r for r in subset if r["role"]=="registered"
                                          and r["h"]==h],"guard_positive5") for h in STEPS}
        all_primary = metrics(subset,"guard_positive5")
        regular = report["registered"]["guard_positive5"]
        report["meets_threshold"] = (all(all_primary[k]==0 for k in ("wrong","at_zero","overshoot"))
                                     and report["empty"]==report["missed"]==0
                                     and regular["moves"]>=6 and regular["median_fraction"]>=.25)
        out[setting] = report
    out["sample_check"] = dict(n=len(checks),
        value_max_ratio=max(r["value_error"]/r["U"] for r in checks),
        slope_max_ratio=max(r["slope_error"]/r["V"] for r in checks))
    return out


def verify(name,text):
    path = HERE/name
    if path.exists():
        require(path.read_bytes()==text.encode("ascii"),"output drift at "+name)
    else:
        path.write_bytes(text.encode("ascii"))


def main():
    rows,checks = run()
    report = summarize(rows,checks)
    for name,items in (("steps.csv",rows),("envelopes.csv",checks)):
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        verify(name,stream.getvalue())
    verify("summary.json",json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
