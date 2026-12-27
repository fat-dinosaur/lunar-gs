"""Replay the *disclosed* E030 groups and quantify solver drift, including gate decisions."""
import argparse
import os
from collections import Counter
from pathlib import Path
import re

for name in ("MKL","OPENBLAS","OMP","BLIS","NUMEXPR"):
    os.environ[name+"_NUM_THREADS"]="1"

import archive30 as arc
from shape_gate import gate as g,run
from shape_gate.gate import need

FLOATS=("geom","endpoint","profile","cone","cone_raw","native","cone_score",
        "native_score","negative_fraction")


def comparison(p,t,x,y,cuts):
    need(len(p)==len(t)==len(x)==len(y)==9728,"pair count")
    fresh,_=g.calibrate(x)
    oldgroup,s,_,_=g.score(p,t,cuts)
    newgroup,r,_,_=g.score(x,y,fresh)
    change=Counter()
    worst={k:(0.,None,None) for k in FLOATS}
    rows=[]
    for i,(a,b,truth,other) in enumerate(zip(p,x,t,y,strict=True)):
        ident=int(a["group"]),int(a["slot"])
        need(ident==(int(b["group"]),int(b["slot"])) and
             all(truth[k]==other[k] for k in g.TRUTH_KEYS if k!="image"),"identity change")
        change["numeric_or_flag"]+=int(a!=b)
        for k in a:
            change[k]+=int(a[k]!=b[k])
            if k in FLOATS:
                delta=abs(float(a[k])-float(b[k]))
                if delta>worst[k][0]:
                    worst[k]=(delta,*ident)
        depth=float(truth["truth"])
        base=g.active_actions(a,cuts)
        d={"group":ident[0],"slot":ident[1],"image":int(a["image"]!=b["image"]),
           "native":abs(float(a["native"])-float(b["native"])),
           "native_score":abs(float(a["native_score"])-float(b["native_score"]))}
        changed=False
        for title,cut in (("as_published",cuts),("recalibrated",fresh)):
            out=g.active_actions(b,cut)
            for k,(z,fired) in out.items():
                old,f=base[k]
                split="cal" if ident[0]<g.CAL else "eval"
                for kind,flip in (("trigger",fired!=f),("hit",g.hit(z,depth)!=g.hit(old,depth))):
                    if flip:
                        change[f"{split}_{title}_{k}_{kind}"]+=1
                        changed=True
        drift=(max(abs(float(a[k])-float(b[k])) for k in (*g.RAW,"cone_raw"))>1e-7 or
               max(abs(float(a[k])-float(b[k])) for k in ("cone_score","native_score"))>1e-9)
        status=any(a[k]!=b[k] for k in a if k not in FLOATS)
        change["any_decision_change"]+=int(changed)
        change["outside_tolerance"]+=int(drift)
        change["any_discrete_change"]+=int(status)
        if changed or drift or status:
            rows.append(dict(**d,decision=changed,drift=drift,discrete=status))
    return {"id":"E030","rows":len(p),"cell_changes":dict(change),
            "max_abs_diff_group_slot":worst,"original_cut":cuts,"replay_cut":fresh,
            "identical_group_votes":oldgroup==newgroup,"same_verdict":s["passed"]==r["passed"],
            "exceptions":rows,"versions":run.version()}


def replay(folder,workers):
    s,p,seeds=arc.locks()
    need(arc.ROOT==Path.cwd().resolve() and folder.resolve()==folder and
         folder.parent==run.WORK and re.fullmatch(r"redo[a-zA-Z0-9_-]{1,24}",folder.name),
         "new local replay folder")
    old=arc.tabular.restore(arc.TABLES,arc.approved(p))
    stamp=g.digest(g.json_bytes(dict(lock=p["run"],versions=run.version())))
    run.predict(folder,seeds,g.CAL,False,stamp,workers)
    records=[run.verified(folder,i,stamp) for i in range(len(seeds))]
    x=run.combine([r[0] for r in records],g.PRED_KEYS)
    y=run.combine([r[1] for r in records],g.TRUTH_KEYS)
    report=comparison(*(g.csv_rows(z) for z in (old["predictions.csv"],old["truth.csv"],x,y)),
                      p["thresholds"])
    run.write(folder/"replay.json",g.json_bytes(report))
    print(report["rows"],"pairs checked;",len(report["exceptions"]),"exceptions",
          "exact votes",report["identical_group_votes"],"decision",report["same_verdict"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",required=True)
    parser.add_argument("--workers",type=int,choices=range(1,9),default=2)
    args=parser.parse_args()
    replay(run.WORK/args.folder,args.workers)
