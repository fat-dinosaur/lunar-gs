"""E016 blind score. All threshold comparisons on protected actions are exact."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import fsum
from pathlib import Path
import json

import numpy as np

from paired_batch import reveal,verify_batch
from paired_batch.public import require,sha,encode
from paired_relief import LEVELS
from guarded_relief import verify_action,verify_optimum,OUTPUTS
from guarded_relief.solver import JOINT
from predict16 import ledger,load_data,output
from custodian16 import RUNTIME,HERE,lock,FREEZE
from lunargs.records import write_csv,write_json

NAMES=tuple(k for k in OUTPUTS if k not in ("lower","upper"))
RIVALS=("direct","projected","risk","direct1")
T=1<<40
N=1089
Y,X=np.mgrid[:33,:33]
SIDES=np.array([[12,20],[8,24],[4,28]])


def denorm(a):
    return a[:,SIDES]-a[:,16,None,None]


def hidden(xy):
    x,y=xy
    require(14<=x<=18 and 14<=y<=18,"center")
    c=((X-x)**2+(Y-y)**2<=4)
    r=np.maximum(abs(X-x),abs(Y-y))
    band=(r>=13)&(r<=14)
    require(c.sum()==13 and band.sum()==216,"disk or ring")
    def value(a):
        return (a[c].sum()*216-a[band].sum()*13)/2808
    return value,c,band


def exact_metrics(a,t,c,r):
    # Signed 2^-40 m lattices. Exact integer comparisons; no threshold tolerance.
    require((a*T==np.rint(a*T)).all() and (t*T==np.rint(t*T)).all(), "non-dyadic estimate")
    x,y=(np.rint(b*T).astype(np.int64) for b in (a,t))
    h=lambda v: F(int(v[c].sum())*216-int(v[r].sum())*13,2808*T)
    e=x-y
    return dict(height=F(int(abs(e).sum()),N*T),
                contrast=F(int(abs(denorm(e)).sum()),198*T),
                relief=abs(h(x)-h(y)),level=h(x),truth=h(y))


def one(k,record,maps,inputs):
    g,level=record["group"],record["level"]
    truth=record["truth_m"]
    z,lo,hi=(maps[key] for key in ("initial","lower","upper"))
    codes,initial=inputs
    require(np.array_equal(z,initial),"initial mutation")
    center,c,band=hidden(record["metadata"]["center_xy"])
    require(center(z)==0 and abs(center(truth))>=80/64,"implanted center signal")
    require((center(truth)<0)==level.endswith("_pit"),"pit sign")
    require(np.max(abs(np.diff(truth,axis=1)))<=.25 and np.max(abs(truth))<=4,"world contract")
    require((lo<=truth).all() and (truth<=hi).all(),"outer box failed")
    bad=abs(maps["direct1"]-truth)>abs(maps["proposed1"]-truth)
    require(not bad.any(),"dominance failed")
    first=z-truth
    initial_d=denorm(first)
    require(first.shape==(33,33) and initial_d.shape==(33,3,2),"denominator")
    vals={}
    rows=[]
    for m in NAMES:
        a=maps[m]
        e=a-truth
        d=denorm(e)
        shape=center(a)
        signal=center(truth)
        better=np.sign(shape)==np.sign(signal) and 4*abs(shape)>=abs(signal)
        if m in (*JOINT,"initial"):
            vals[m]=exact_metrics(a,truth,c,band)
            v=vals[m]
            better=(v["level"]*v["truth"]>0 and 4*abs(v["level"])>=abs(v["truth"]))
        row=dict(group=g,case=k,level=level,method=m,
                 moved=int(np.count_nonzero(a!=z)),mae_m=float(abs(e).mean()),
                 contrast_mae_m=float(abs(d).mean()),sym_mae_m=float(abs(d.mean(axis=2)).mean()),
                 truth_m=float(signal),center_m=float(shape),center_error_m=float(abs(shape-signal)),
                 recovered=int(better),height_worse=int((abs(e)>abs(first)).sum()),
                 contrast_worse=int((abs(d)>abs(initial_d)).sum()),
                 sym_worse=int((abs(d.mean(axis=2))>abs(initial_d.mean(axis=2))).sum()),
                 slope_violations=int((abs(np.diff(a,axis=1))>.25).sum()),
                 range_violations=int((abs(a)>4).sum()))
        if m in JOINT:
            verify_action(a,z,lo,hi,q=1 if m.endswith("1") else 2)
            verify_optimum(a,z,lo,hi,name=m,gs=maps["gs"] if m.startswith("proposed") else None)
            require(not any(row[f] for f in ("height_worse","contrast_worse",
                                             "slope_violations","range_violations")),"joint damage")
        if level.startswith("null_") and m not in ("initial","gs"):
            require(row["moved"]==0,"flat ambiguity violation")
        rows.append(row)
    return rows,vals


def test_group(g,samples):
    require(set(samples)==set(LEVELS),"missing counterfactual")
    cases=[samples[x] for x in LEVELS[:4]]
    rates=dict(group=g)
    def all_cases(compare):
        return int(all(compare(r,v) for r,v in cases))
    rates["height"]=all_cases(lambda r,v:v["initial"]["height"]-v["direct1"]["height"]>=F(1,50))
    rates["moved"]=all_cases(lambda r,v:r["direct1"]["moved"]*20>=N)
    rates["contrast"]=all_cases(lambda r,v:v["initial"]["contrast"]-v["direct1"]["contrast"]>=F(1,100))
    rates["recovery"]=all_cases(lambda r,v:r["direct1"]["recovered"])
    rates["h1"]=int(all(rates[k] for k in ("height","moved","contrast","recovery")))
    for m in RIVALS:
        passes=[]
        for name,cut in (("height",F(1,200)),("contrast",0),("relief",0)):
            margin=sum(v[m][name]-v["proposed"][name] for r,v in cases)/4
            rates[m+"_"+name]=float(margin)
            passes.append(margin>=cut)
        rates[m+"_pass"]=int(all(passes))
    rates["h2"]=int(all(rates[m+"_pass"] for m in RIVALS))
    return rates


def aggregate(trials,groups,dev):
    n=len(groups)
    require(n==(4 if dev else 64) and len(trials)==n*8*len(NAMES),"incomplete score")
    by=defaultdict(list)
    for row in trials:
        by[row["level"],row["method"]].append(row)
        by[row["level"].split("_")[0],row["method"]].append(row)
        by["all",row["method"]].append(row)
        if row["level"] in LEVELS[:4]:
            by["strong",row["method"]].append(row)
    stats=defaultdict(dict)
    for (level,m),cases in by.items():
        cnt=len(cases)
        mean={k:fsum(r[k] for r in cases)/cnt for k in
              ("mae_m","contrast_mae_m","sym_mae_m","center_error_m")}
        totals={k:sum(r[k] for r in cases) for k in ("moved","height_worse","contrast_worse",
                    "sym_worse","slope_violations","range_violations","recovered")}
        stats[level][m]=dict(n=cnt,**mean,**totals,fraction_moved=totals["moved"]/(cnt*N))
    counts={k:sum(r[k] for r in groups) for k in
            ("height","moved","contrast","recovery","h1","h2",*(a+"_pass" for a in RIVALS))}
    comparisons={}
    for name in RIVALS:
        comparisons[name]={}
        for kind in ("height","contrast","relief"):
            gains=[r[name+"_"+kind] for r in groups]
            comparisons[name][kind]=dict(mean_m=fsum(gains)/n,
                wins=sum(g>0 for g in gains),ties=gains.count(0),losses=sum(g<0 for g in gains))
    return dict(id="E016",split="development" if dev else "evaluation",n=n,scenes=n*8,methods=list(NAMES),
                certified=list(JOINT),hard_gate=True,certificates=n*8*6,points_per_method=n*8*N,
                contrasts_per_method=n*8*198,counts=counts,comparisons=comparisons,
                h1=None if dev else counts["h1"]>=48,h2=None if dev else counts["h2"]>=48,
                outcomes=dict(stats))


def evaluate(folder,binding,pred_pin,dev):
    work=folder/"work"
    obj=json.loads((binding/"input.json").read_bytes())
    require(obj["dev"] is dev,"mode")
    raw=ledger(work,obj["job"])
    require(sha(raw)==pred_pin and raw==(work/"prediction.json").read_bytes(),"no prediction seal")
    if not dev:
        require(raw==(binding/"prediction.json").read_bytes(),"wrong seal")
        require(FREEZE.read_bytes()==lock(),"code or environment mismatch")
        tag=json.loads((binding/"reveal.json").read_bytes())
        require(tag["prediction_sha256"]==pred_pin and
                bytes.fromhex(tag["seed_hex"])==(folder/"vault/seed.bin").read_bytes(),"no disclosure")
    verify_batch(folder/"vault",work/"images",obj["private"],obj["images"],dev=dev)
    records=reveal(folder/"vault",obj["private"],dev=dev)
    hashes=json.loads((work/"images/manifest.json").read_bytes())
    seals=json.loads(raw)["predictions"]
    seen={}
    data=defaultdict(dict)
    examples=defaultdict(dict)
    trials=[]
    for key in sorted(records):
        record=records[key]
        g,level=record["group"],record["level"]
        require(level not in data[g],"duplicate key")
        require(hashes[key] not in seen or seen[hashes[key]]==seals[key],"identical input mismatch")
        seen[hashes[key]]=seals[key]
        inputs=load_data(work/"images"/(key+".npz"),hashes[key])
        blob=(work/"output"/(key+".npz")).read_bytes()
        require(sha(blob)==seals[key],"changed prediction")
        maps=output(blob)
        rows,v=one(key,record,maps,inputs)
        examples[g][level]=(inputs[1],record["truth_m"],hashes[key])
        data[g][level]=({row["method"]:row for row in rows},v)
        trials.extend(rows)
    groups=[]
    for g in range(len(data)):
        paired=examples[g]
        z,t,_=paired["a_pit"]
        for i,level in enumerate(LEVELS):
            a,b,_=paired[level]
            require(np.array_equal(a,z) and np.array_equal(b-z,(-1)**i*(t-z)),"pair imbalance")
        require(paired["null_pit"][2]==paired["null_hill"][2],"null pair inequality")
        groups.append(test_group(g,data[g]))
    return trials,groups,aggregate(trials,groups,dev)


if __name__=="__main__":
    p=ArgumentParser(allow_abbrev=False)
    p.add_argument("split",choices=("dev","formal"))
    p.add_argument("pin")
    args=p.parse_args()
    dev=args.split=="dev"
    folder=RUNTIME/args.split
    trials,groups,summary=evaluate(folder,folder if dev else HERE,args.pin,dev)
    dest=folder/"scores"
    dest.mkdir(exist_ok=False)
    write_csv(dest/"trials.csv",trials)
    write_csv(dest/"groups.csv",groups)
    write_json(dest/"summary.json",summary)
    print(len(trials),summary["counts"],"H1",summary["h1"],"H2",summary["h2"])
