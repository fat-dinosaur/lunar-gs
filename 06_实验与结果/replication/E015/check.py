"""Public table reconstruction and independent endpoint checks for E015."""
import csv
from hashlib import sha256
import io
import itertools
import json
from math import sqrt, fsum, log, isclose
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/"05_算法代码/positive_splat"
sys.path.insert(0,str(HERE.parent))
from tabular import check,restore
PIN="9d78c1754d017ae1a50b708ee798f6a4ab81ea78f702c9a298769054055297d9"


def audit():
    q=json.loads((HERE/"receipt.json").read_bytes())
    for p,h in q["sources"].items():
        check(sha256((SRC/p).read_bytes()).hexdigest()==h,p)
    for p in ("summary.csv","rates.csv","fd.csv"):
        check(sha256((HERE/p).read_bytes()).hexdigest()==q["outputs"][p],p)
    check(q["outputs"]["trials.csv"]==PIN,"study")
    trials=restore(HERE/"raw_tables",{"trials.csv":PIN})["trials.csv"]
    rows=list(csv.DictReader(io.StringIO(trials.decode("ascii"))))
    check(len(rows)==q["rows"]==19440,"trial count")
    keys=("surface","camera","motion","phase","h","group","method")
    dims=[map(str,range(n)) for n in (3,3,3,8)]
    hs=[str(.5**i) for i in range(1,6)]
    alg="ellipse ray spline prior affine quadratic short signed positive".split()
    check({tuple(x[k] for k in keys) for x in rows}==
          set(itertools.product(*dims,hs,("center","area"),alg)), "cell coverage")
    pools={}
    for x in rows:
        check(not x["failure"] and float(x["residual"])<=1.e-12,"moment/failure")
        if x["method"]!="signed":
            check(float(x["negative"])==0., "negative mass")
        for ref,u,v in (("smooth","target","response"),("sharp","sharp","raw_response")):
            for a,b in (("estimated",u),("derivative",v)):
                pools.setdefault((x["group"],ref,a,x["method"],x["h"]),[]).append(
                    float(x[a])-float(x[b]))
    est={}
    with (HERE/"rates.csv").open() as f:
        for x in csv.DictReader(f):
            group=tuple(x[k] for k in ("group","truth","quantity","method"))
            errors=[]
            for h in hs:
                cell=pools[group+(h,)]
                check(len(cell)==216,"incomplete unit")
                errors.append(sqrt(fsum(t*t for t in cell)/216))
            slope=log(errors[-3]/errors[-1])/log(4.)
            check(isclose(slope,float(x["order"]),abs_tol=1.e-12) and
                  isclose(errors[-1],float(x["final"]),rel_tol=1.e-12),"rate")
            check(group not in est,"duplicate rate")
            est[group]=slope,errors[-1]
    check(len(est)==72,"rates")
    g=lambda m: est["center","smooth","derivative",m]
    check(est["center","smooth","estimated","positive"][0]>=3.6 and
          g("positive")[0]>=2.6 and g("positive")[1]<min(g("ellipse")[1],g("ray")[1]),
          "primary criterion")
    with (HERE/"fd.csv").open() as f:
        diffs=[abs(float(x["analytic"])-float(x["fd"])) for x in csv.DictReader(f)]
    check(len(diffs)==q["fd_count"]==165 and max(diffs)==q["fd_max"]<1.e-6,"finite differences")
    return len(rows),g("positive")


if __name__=="__main__":
    print(audit())
