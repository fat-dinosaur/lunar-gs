"""Summarize the four fixed CSVs without running the generator or predictor."""
from pathlib import Path
import csv
import json
import math
import statistics

HERE=Path(__file__).resolve().parent
FAMILIES=("smooth","crater","rim","rough")
REGIMES=("nominal","stress")
MODES=REGIMES+("segment","calibrated")
EPS=1.e-8


def load(version):
    with (HERE/(version+".csv")).open(encoding="ascii",newline="") as f:
        rows=list(csv.DictReader(f))
    expected={(str(g),f,r,m) for g in range(4) for f in FAMILIES for r in REGIMES for m in MODES}
    assert {(x["group"],x["family"],x["regime"],x["mode"]) for x in rows}==expected
    assert len(rows)==len(expected)==128
    for x in rows:
        a,b=float(x["gain0"]),float(x["gain1"])
        assert int(x["win"])==(min(a,b)>EPS)
        assert int(x["harm"])==(min(a,b)<-EPS)
        w=list(json.loads(x["weights"]).values())
        assert int(x["step"])==any(w) and min(w)>=0 and sum(w)<=1+1.e-12
        assert math.isclose(max(float(x["lb0"])-a,float(x["lb1"])-b),
                            float(x["overshoot"]),abs_tol=1.e-14,rel_tol=0.)
        if not any(w):
            assert a==b==float(x["lb0"])==float(x["lb1"])==0.
        else:
            assert min(float(x["lb0"]),float(x["lb1"]))>=.99*EPS
        if version=="active":
            t=int(x["regime"]=="stress")
            assert int(x["model_hit"])==(float(x["lo"])<=t<=float(x["hi"]))
            for i in range(2):
                # 797 lattice sites within 16 steps, per orientation for edge midpoints.
                frac=(797/4225,1594/7434)[i]
                value=frac*float(x[f"core{i}"])+(1.-frac)*float(x[f"outer{i}"])
                assert abs(value-float(x[f"gain{i}"]))<1.e-13
    return rows


def summary(version):
    rows=load(version)
    for regime in REGIMES:
        for mode in (regime,"segment","calibrated",REGIMES[1-REGIMES.index(regime)]):
            a=[x for x in rows if x["mode"]==mode and x["regime"]==regime]
            wins=[sum(int(x["win"]) for x in a if x["family"]==f) for f in FAMILIES]
            harms=sum(int(x["harm"]) for x in a)
            holds=sum(1-int(x["step"]) for x in a)
            failures=sum(float(x["overshoot"])>EPS for x in a)
            print(version,regime,mode,"wins",wins,sum(wins),"harm",harms,"hold",holds,"over",failures)
            if version=="active":
                for label,group in (("all",a),("nonflat",[x for x in a if x["family"]!="smooth"])):
                    print(" ",label,*["%s=%.7f"%(k,statistics.mean(float(x[k]) for x in group))
                                      for k in ("base0","base1","gain0","gain1","lb0","lb1")])
                misses=[sum(float(x[k])>EPS for x in a)
                        for k in ("max_error_minus_upper","max_wave_error_minus_upper")]
                print("  misses DCT/phase",misses,"interval hits",sum(int(x["model_hit"]) for x in a),
                      "core harm",[sum(float(x[k])<-EPS for x in a) for k in ("core0","core1")])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks disabled")
    for version in ("initial","second","third","active"):
        summary(version)
