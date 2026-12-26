"""Check recorded decisions without importing predictors or reading any other directory."""
import csv
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent
EPS=1.e-10
MODES=("known","calibrated")
METHODS=("E026","signed","strict")
REGIMES=("nominal","stress")
FAMILIES=("smooth","crater","rim","rough")


def close(a,b):
    assert math.isclose(a,b,abs_tol=2.e-12,rel_tol=1.e-11),(a,b)


def audit(path):
    with (HERE/path).open(encoding="ascii",newline="") as stream:
        rows=list(csv.DictReader(stream))
    keys={(g,f,r,u,k) for g in range(4) for f in FAMILIES for r in REGIMES for u in MODES for k in METHODS}
    failures=set()
    for rec in rows:
        g,f,r,u,k=(rec[s] for s in ("group","family","regime","mode","method"))
        keys.remove((int(g),f,r,u,k))
        for name,s in rec.items():
            if name not in ("group","family","regime","mode","method","step","why","weights","waves","slopes"):
                rec[name]=float(s) if s!="" else None
                assert rec[name] is None or math.isfinite(rec[name])
        a=rec["A"]
        b0,b1=rec["B_base"],rec["B"]
        close(rec["R"],math.hypot(a-b1,rec["C"]))
        close(rec["R_base"],math.hypot(a-b0,rec["C_base"]))
        close(rec["B_gain"],b1-b0)
        close(rec["amp_gain"],abs(a-b0)-abs(a-b1))
        close(rec["jump"],a*(b1-b0))
        close(rec["gap"],a*(a-(b0+b1)/2))
        w=list(json.loads(rec["weights"]).values())
        assert min(w)>=0 and sum(w)<=1.+1.e-12 and any(w)==bool(int(rec["step"]))
        if any(w):
            assert min(rec["lb0"],rec["lb1"])>=1.e-8
        else:
            assert all(rec[j]==0. for j in ("lb0","lb1","gain0","gain1","B_gain","amp_gain"))
        bad=any(rec["gain"+str(m)]+EPS<rec["lb"+str(m)] for m in range(2))
        if k!="E026":
            lower=rec["jump_lb"]
            close(lower,sum(t*q for t,q in zip(w,json.loads(rec["slopes"])[2],strict=True)))
            bad|=rec["jump"]+EPS<lower
            if any(w):
                assert lower>EPS
                bad|=rec["gap"]+EPS<rec["gap_lb"]
                if k=="strict":
                    assert rec["gap_lb"]>EPS
                    bad|=a*rec["amp_gain"]+EPS<min(lower,2*rec["gap_lb"])
            if "energy_raw" in rec:
                bad|=rec["energy_raw"]>a*a+EPS
                bad|=not rec["lo"]<=int(r=="stress")<=rec["hi"]
            if "A_upper_m" in rec:
                bad|=rec["A_upper_m"]+EPS<a or rec["B_gain"]+EPS<rec["B_gain_lb_m"]
                close(rec["B_gain_lb_m"],lower/rec["A_upper_m"])
                if k=="strict":
                    bad|=rec["amp_gain"]+EPS<rec["amp_gain_lb_m"]
                    if any(w):
                        close(rec["amp_gain_lb_m"],min(lower,2*rec["gap_lb"])/rec["A_upper_m"])
                elif any(w):
                    assert rec["amp_gain_lb_m"] is None
        if bad:
            failures.add((g,r,u,k))
    assert not keys
    print(path,len(rows),"groups with any lower-bound / interval mismatch:",sorted(failures))
    for mode in MODES:
        for regime in REGIMES:
            for method in METHODS:
                block=[x for x in rows if (x["mode"],x["regime"],x["method"])==(mode,regime,method)]
                assert len(block)==16
                if path!="release.csv":
                    continue
                count=Counter(x["why"] for x in block)
                action=[x for x in block if x["step"]=="1"]
                changes=[(sum(x[field]>EPS for x in block),sum(x[field]<-EPS for x in block))
                         for field in ("B_gain","amp_gain")]
                print(mode,regime,method,"moved",len(action),"B +/- and error +/-",changes,
                      "gain",*[round(mean(x[k] for x in block),8) for k in ("gain0","gain1","amp_gain")],
                      "C worse",sum(x["C"]-x["C_base"]>EPS for x in block),
                      "R worse",sum(x["R"]-x["R_base"]>EPS for x in block),dict(count))
    assert not failures


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    for name in ("first","second","third","active","release"):
        audit(name+".csv")
