"""R148 regression following bb58007. Original counterexamples at a1157e4. No pixels, drawing, simulator, model fits or study files."""
from fractions import Fraction as F
from importlib import import_module
from itertools import product
from math import comb, inf, nextafter, prod
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "05_算法代码"))
from shape_gate import gate


def check(ok):
    if not ok:
        raise AssertionError("R148 expectation failed")


def arithmetic():
    nearest = F(1)
    count = 0
    for n in range(129):
        numerator = 0
        for w in range(n, -1, -1):
            numerator += comb(n, w)
            p = F(numerator, 2**n)
            check((gate.sign_p(w, n-w) <= .025) == (p <= F(1, 40)))
            nearest = min(nearest, abs(p-F(1, 40)))
            count += 1
    check(gate.sign_p(0, 0) == 1)
    for d, lo, hi in ((.05,.025,.075), (.1,.05,.15), (.2,.1,.3), (.5,.25,.75)):
        check([gate.hit(x, d) for x in (nextafter(lo,-inf), lo, hi, nextafter(hi,inf))]
              == [False, True, True, False])
    print("sign", count, "nearest gap", float(nearest), "edges", 16)
    for ds in ([-16]*128, [0]*128, [16]*128, [3, 0, 7, -1]*32, [-16, 14, 13, 1]*32):
        def independent(k):
            m = F(k, 10**6)
            return sum(prod((1-a)+a*(1+F(d,16))/(1+m) for d in ds)
                       for a in map(F, ("1/8","1/4","1/2","3/4","1")))/5
        outcome = gate.mean_bound(ds)
        k = outcome["lower_millionths"]
        check(k == -10**6 or independent(k) >= 40)
        check(k < 10**6 and independent(k+1) < 40)
        for point, key in ((0,"positive"), (100000,"above_tenth")):
            check(outcome[key] == (independent(point) >= 40))
        print("mean grid", ds[:4], k)


def small_table():
    p, t = [], []
    for g in range(5):
        worlds = gate.WORLD[:2] if g < 3 else gate.WORLD
        for slot, (l, b, w) in enumerate(product(gate.LAW, (0,1), worlds)):
            y = gate.LEVEL.get(w, 1.)
            ident = dict(group=g, slot=slot)
            image = gate.digest(str((g, l, w)).encode())
            t.append(dict(**ident, law=l, turn=b, world=w, truth=y, image=image))
            a = (.125, .0625, .03125)[g] if g < 3 else .0625
            v = y or a
            q = nextafter(v, inf) if g == 3 and y == 0 else v
            p.append(dict(**ident, image=image, geom=a/2, geom_error="", endpoint=-a/4,
                          endpoint_error="", profile=0. if y and g==3 else v, profile_error="",
                          cone=a/8, cone_score=3*a, cone_raw=a/8, cone_edge=0, cone_error="",
                          native=v, native_score=q, status="stationary",
                          converged=1, winner=1, native_error="",flat0="stationary",
                          flat="stationary",pos="stationary",neg="stationary",at_gain=0,
                          at_depth=0,negative_fraction=0.,evals=10))
    p, t = [gate.csv_rows(gate.csv_bytes(rows)) for rows in (p,t)]
    cut, _ = gate.calibrate(p, 3, 2)
    check(cut == dict(geom_abs=1/32,endpoint_abs=1/64,profile_abs=1/16,cone_abs=1/128,
                      native_abs=1/16,cone_score=3/16,native_score=1/16,agree=1/128))
    for a, b, s in ((-.2,.3,0), (0.,-.2,0), (-.2,-.3,.2)):
        check(gate.values(dict(p[0],cone=a,native=b))["agree"] == (b,s))
    groups, summary, _, _ = gate.score(p,t,cut,3,2)
    x = summary["methods"]["native_score"]
    check((x["flat_alerts"],x["flat_groups"],x["wins"],x["ties"],x["losses"]) == (16,1,1,1,0))
    check([r["native_score_hits"] for r in groups] == [16,16] and not summary["passed"])
    for i in (32, 48):
        altered = p.copy()
        altered[i] = dict(p[i],native=0,native_score=0,status="error",
                          winner=0,converged=0,native_error="ValueError",flat="error",
                          flat0="error",pos="error",neg="error",evals=0)
        check(not gate.score(altered,t,cut,3,2)[1]["criteria"]["no_exception"])
    print("small table",len(p),"rows: cuts, ties, group count, both exception vetoes OK")


def interface():
    # Replace every imported estimator and its inputs. Only the adapter code is real.
    native = Obj()
    cone = Obj(solve=lambda *_: Obj(depth_m=.1,score=.1,raw_m=.1,edge=False))
    calls = []
    def finish(r, _):
        if r == 0:
            raise ValueError("endpoint stub")
        return (Obj(depth_m=.1, mse=1),)
    def solve(*_):
        calls.append(.1)
        return (Obj(depth_m=.1),)
    control = Obj(layout=None,prepare=None,ratios=lambda *_:1,finish=finish,solve=solve)
    with patch.dict(sys.modules, {"native_profile":native,"law_cone":cone,
                                  "unknown_law":control,"numpy":Obj(ndarray=object,inf=inf,linalg=Obj(LinAlgError=ValueError))}):
        mod = import_module("shape_gate.estimate")
        mod.immutable = lambda _: Obj(shape=(2,96,96),min=lambda:1)
        g = mod.Public(5.,(0,0),None,None,None,Obj(lambert=1,law_axis=0))
        results = []
        for why in ("stall", "limit"):
            native.predict = lambda *_: dict(depth_m=.1,score=.1,status="stationary",
                        converged=False,winner_converged=True,branches=["stationary",why],
                        flat_status="stationary",initial_flat_status="stationary",
                        at_gain_bound=False,at_depth_bound=False,negative_fraction=0.,evals=10)
            results.append(mod.estimate(None,g))
        check(calls == [.1,.1] and results[0]["profile"] == .1 and results[0]["profile_error"]=="")
        check(results[0]["endpoint_error"]=="ValueError" and results[0]["endpoint"]==0)
        check(results[0]["neg"]=="stall" and results[1]["neg"]=="limit")
        print("regression OK: profile preserved on endpoint error, negative branch visible")


if __name__ == "__main__":
    arithmetic()
    small_table()
    interface()
