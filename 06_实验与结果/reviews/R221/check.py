"""Post-fit audit. Re-evaluate all saved winners with 5 x 5 boxes; no re-selection."""
from pathlib import Path
import sys
import csv
import json
import itertools
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fit import Trial,ROOT,NAMES,LAWS,MATS,SETS,case


def ident(r):
    return [int(r["j"]),r["ratio"],r["material"],r["law"]]


def review(rows):
    mode = rows[0]["mode"]
    keys = NAMES if mode=="six" else NAMES[:5]
    diff = []
    along,across,alpha,within = [],[],[],[]
    rechecks = []
    old,new = Counter(),Counter()
    runners = Counter()
    ratio_max,ratio_id = 0,None
    least_margin = 1.
    for (j,ratio),group in itertools.groupby(rows,key=lambda r:(int(r["j"]),tuple(map(int,r["ratio"].split("_"))))):
        sc = Trial(j,ratio,mode,n=5)
        for r in group:
            m,l = MATS.index(r["material"]),LAWS.index(r["law"])
            if int(r["retry"]) or int(r["multi"]):
                # Refit the recorded winning candidate(s) and identify convergence flags.
                from fit import fit, RETRY
                base = Trial(j,ratio,mode)
                winners = {r[k+"_win"] for k in "abj"}
                for idx in range(base.num):
                    RETRY.clear()
                    scores = fit(base.anonymous(idx,m,l))
                    multi = [k for k,v in zip("abj",scores,strict=True) if v["multi"]]
                    if multi or RETRY:
                        rechecks.append(dict(id=ident(r),name=NAMES[idx],multi=multi,
                                             winning=NAMES[idx] in winners,retry=len(RETRY)))
            pars,places,rms,runner,ties = [],[],[],[],[]
            for s,ss in zip("abj",SETS,strict=True):
                val = sorted((float(r[s+"_"+name]),name) for name in keys)
                first,name = val[0]
                second,nextname = val[1]
                assert name==r[s+"_win"] and second==float(r[s+"_runner"])
                ties.append(second-first<=1e-9)
                least_margin = min(least_margin,second-first)
                runners[nextname] += 1
                places.append(name)
                runner.append(second)
                rms.append(first)
                p = [float(r[s+"_"+k]) for k in ("alpha","along","across","beta")]
                assert 0<=p[0]<=1 and abs(p[1])<=.8 and abs(p[2])<=2
                pars.append(p)
                if name in ("true","co4"):
                    along.append(abs(p[1]))
                    across.append(abs(p[2]))
                    alpha.append(abs(p[0]-(1.,0.,.5)[l]))
                left,u,v,right = sc.anonymous(NAMES.index(name),m,l)
                mix = [p[0],1-p[0]]
                y = left-np.log(u@mix)-right(np.array(p[1:3]))+np.log(v@mix)-p[3]
                diff.append(abs(np.linalg.norm(y[ss])/np.sqrt(len(y[ss]))-first))
            rec = [float(r["rec_"+s]) for s in "ab"]
            for val,ss in zip(rec,SETS[:2],strict=True):
                diff.append(abs(np.linalg.norm(y[ss])/np.sqrt(len(y[ss]))-val))
            worst = max(rec[i]/runner[i] for i in (0,1))
            if worst>ratio_max:
                ratio_max,ratio_id = worst,ident(r)
            between = np.linalg.norm(np.subtract(pars[0][1:3],pars[1][1:3]))
            within.append((abs(pars[0][0]-pars[1][0]),between))
            edge = [abs(p[1])>=.76 for p in pars]
            def qualifies(scores):
                return all(scores[i]<=min(.008,runner[i]/2) and runner[i]>1e-9 for i in (0,1))
            valid = places[0]==places[1] and not any(ties[:2])
            g8 = valid and max(within[-1])<=.25 and not all(edge[:2]) and qualifies(rms)
            g9 = valid and places[0]==places[2] and not ties[2] and not any(edge) and qualifies(rec)
            for gate,passed,count in [("old",g8,old),("new",g9,new)]:
                c = places[0] if passed else "reject"
                assert r[gate]==c
                count[c] += 1
    assert len(rows)==432 and len({tuple(ident(r)) for r in rows})==432
    return dict(rechecks=rechecks,old=dict(old),new=dict(new),runner=dict(runners),min_gap=least_margin,
                max_replay_error=max(diff),max_share=ratio_max,max_share_id=ratio_id,
                true_or_co_max_along=max(along,default=None),true_or_co_max_across=max(across,default=None),
                true_or_co_max_alpha_error=max(alpha,default=None),max_diff_alpha_shift=np.max(within,axis=0).tolist())


def run():
    result = {}
    for file in ("six","five"):
        with (ROOT/(file+".csv")).open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for mode,group in itertools.groupby(rows,key=lambda r:r["mode"]):
            group = list(group)
            info = review(group)
            result[mode] = info
            print(mode,{k:v for k,v in info.items() if k!="rechecks"},len(info["rechecks"]))
    assert set(result)=={"zero","small","big","six"}
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    dest = ROOT/"audit.json"
    text = json.dumps(run(),indent=2,sort_keys=True,allow_nan=False)+"\n"
    if dest.exists():
        assert dest.read_text(encoding="utf-8")==text
    else:
        dest.write_text(text,encoding="utf-8",newline="")
