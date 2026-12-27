"""Bounded fits on anonymous candidates. RMS uses natural log and denominator N."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import itertools
import time
import json
import numpy as np
from scipy.optimize import least_squares, minimize
from engine import Trial,SHIFTS,axes,ROOT,NAMES,MATS,LAWS,RATIOS

LO,HI = np.array([0.,-.8,-2]),np.array([1.,.8,2])
TOL = 1e-9
RETRY = []
SETS = (slice(0,49),slice(49,85),slice(0,85))


def rms(x):
    return np.sqrt(np.mean(x*x,axis=-1))


def fit(data,nodes=5):
    left,u,v,right = data
    flat = np.array_equal(u[:,0],u[:,1]) and np.array_equal(v[:,0],v[:,1])
    du,dv = u[:,0]-u[:,1],v[:,0]-v[:,1]
    u,v = u[:,1],v[:,1]
    # Coarse starts. Each right box is evaluated once for all alpha.
    aa,dd,hh = np.linspace(LO,HI,nodes).T
    shifts = np.array(list(itertools.product(dd,hh)))
    yy = right(shifts[:,None,None,:])
    al = aa[:1] if flat else aa
    correction = left-np.log(u+du*al[:,None])+np.log(v+dv*al[:,None])
    seeds = np.array([(a,d,h) for a in al for d,h in shifts])
    all_D = (correction[:,None,:]-yy).reshape(-1,len(u))
    cache = [None,None]
    def full(p):
        if cache[0] is not None and np.array_equal(p,cache[0]):
            return cache[1]
        a = p[0]
        f,g = u+du*a,v+dv*a
        val,jac = right(p[1:],True)
        D = left-val-np.log(f)+np.log(g)
        J = np.column_stack([dv/g-du/f,-jac])
        cache[:] = p.copy(),(D,J)
        return D,J
    out = []
    for ss in SETS:
        ids = np.argsort(np.std(all_D[:,ss],axis=1),kind="stable")
        start = seeds[ids[0]]
        second = next(seeds[i] for i in ids if np.max(abs((seeds[i]-start)/(HI-LO)))>=.5)
        def centered(p,col):
            y = full(p)[col][ss]
            return y-y.mean(axis=0)
        results = []
        for seed in (start,second):
            sol = least_squares(lambda p:centered(p,0),seed,jac=lambda p:centered(p,1),
                                bounds=(LO,HI),method="dogbox",ftol=1e-12,xtol=1e-12,
                                gtol=1e-13,max_nfev=100)
            if not sol.success:
                RETRY.append((ss.start,ss.stop,seed.tolist()))
                sol = least_squares(lambda p:centered(p,0),seed,jac=lambda p:centered(p,1),
                                    bounds=(LO,HI),method="trf",ftol=1e-12,xtol=1e-12,
                                    gtol=1e-13,max_nfev=500)
            if not sol.success:
                RETRY.append(("powell",ss.stop,seed.tolist()))
                sol = minimize(lambda p:float(np.mean(centered(p,0)**2)),seed,
                               bounds=list(zip(LO,HI)),method="Powell",
                               options={"xtol":1e-11,"ftol":1e-13,"maxiter":500})
                grad = centered(sol.x,1).T@centered(sol.x,0)
                sol.optimality = max(abs(sol.x-np.clip(sol.x-grad,LO,HI)))
            if not sol.success:
                raise RuntimeError(sol.message)
            p = sol.x.copy()
            if flat:
                p[0] = 0.
            D = full(p)[0]
            beta = float(D[ss].mean())
            results.append((float(rms(D[ss]-beta)),tuple(p),beta,D-beta,float(sol.optimality)))
        m = min(x[0] for x in results)
        tied = [x for x in results if x[0]<=m+TOL]
        score,p,beta,resid,opt = min(tied,key=lambda x:x[1])
        out.append(dict(rms=score,x=list(p),beta=beta,projected=opt,
                        rec=[float(rms(resid[s])) for s in SETS[:2]],
                        spread=max(x[0] for x in results)-m,
                        multi=len(tied)>1 and bool(np.max(abs(np.subtract(tied[0][1],tied[1][1])))>1e-5)))
    return out


def gates(rows):
    ranks = [sorted(range(len(rows)),key=lambda i:rows[i][k]["rms"]) for k in range(3)]
    win = [rows[o[0]][k] for k,o in enumerate(ranks)]
    runner = [rows[o[1]][k]["rms"] for k,o in enumerate(ranks)]
    tied = [v["rms"]+TOL>=r for v,r in zip(win,runner,strict=True)]
    def decision(new):
        count = 3 if new else 2
        failures = []
        if any(tied[:count]):
            failures.append("tie")
        if len({o[0] for o in ranks[:count]})>1:
            failures.append("disagree")
        if new:
            scores = win[2]["rec"]
        else:
            scores = [z["rms"] for z in win[:2]]
            diff = abs(np.subtract(win[0]["x"],win[1]["x"]))
            if diff[0]>.25 or np.linalg.norm(diff[1:])>.25:
                failures.append("transfer")
        touch = [abs(w["x"][1])>=.76 for w in win]
        if (any(touch) if new else all(touch[:2])):
            failures.append("edge")
        if any(r>.008 for r in scores):
            failures.append("absolute")
        if any(runner[i]<=TOL or r>.5*runner[i] for i,r in enumerate(scores)):
            failures.append("ratio")
        return dict(index=None if failures else ranks[0][0],reason="+".join(failures))
    return dict(old=decision(False),new=decision(True),winners=[o[0] for o in ranks],
                runner=runner,tied=tied)


def case(sc,mat,law,nodes=5,reverse=False):
    ids = ([2,5,1,3,0,4] if sc.num==6 else [2,1,3,0,4])[::(-1 if reverse else 1)]
    rows = [fit(sc.anonymous(i,mat,law),nodes) for i in ids]
    stats = gates(rows)
    for gate in ("old","new"):
        i = stats[gate].pop("index")
        stats[gate]["choice"] = "reject" if i is None else NAMES[ids[i]]
    stats["winners"] = [NAMES[ids[i]] for i in stats["winners"]]
    stats["fits"] = {NAMES[i]:row for i,row in zip(ids,rows,strict=True)}
    return stats


def pilot():
    out = dict(delta_en=SHIFTS["six"].tolist(),delta_axes=(SHIFTS["six"]@axes.T).tolist())
    for n,m,rev in [(3,5,False),(3,5,True),(5,9,True)]:
        t = time.perf_counter()
        row = case(Trial(0,(1,3),"six",n),1,0,m,rev)
        if (n,m)==(3,5) and rev:
            if row!=out["main"]:
                raise ValueError("order sensitivity")
        else:
            out["main" if n==3 else "dense"] = row
        print(n,m,rev,time.perf_counter()-t,row["old"],row["new"],row["winners"])
        for name,r in row["fits"].items():
            print(name,[round(y["rms"],9) for y in r],r[-1]["x"])
    return out


if __name__=="__main__":
    report = json.dumps(pilot(),ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+"\n"
    file = ROOT/"pilot.json"
    if file.exists():
        if json.loads(file.read_text(encoding="utf-8"))!=json.loads(report):
            raise ValueError("pilot mismatch")
    else:
        file.write_text(report,encoding="utf-8")
