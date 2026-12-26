"""E010. Locked seed-level tests from authenticated synthetic pairs."""
import argparse
import csv
import hashlib
from itertools import product
import json
from math import comb,fsum,isfinite
from pathlib import Path
import statistics

from scipy.stats import beta

COUNTS=dict(cases=342,pairs=171,phase_cases=24,phase_contrasts=6,phase_pairs=12,
            physical=9,signed_initial=114)
ANGLES=("0","37","90")
INIT=("zero","plus","minus")
KINDS=("null","weak","pit")
ALL=("gs","normalized","inverse","joint","keep_init","always_zero","line")
SIDES=("plane","pit")


def require(value,reason):
    if not value:
        raise ValueError(reason)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stats(values):
    a=list(values)
    require(a and all(isfinite(x) for x in a),"nonfinite content")
    return dict(mean=fsum(a)/len(a),median=statistics.median(a),low=min(a),high=max(a))


def get(r,col):
    x=float(r[col])
    require(isfinite(x),col)
    return x


def read(root,mode,pin):
    m=json.loads((root/"summary.json").read_bytes())
    n=96 if mode=="formal" else 1
    require(m["mode"]==mode and m["prediction_sha256"]==pin and len(pin)==64 and
            m["seeds"]==n and m["groups"]==9*n and m["counts"]=={k:n*v for k,v in COUNTS.items()},
            "wrong seal or group count")
    tables={}
    for t in COUNTS:
        name=t+".csv"
        p=root/name
        require(m["table_sha256"][name]==sha(p),"digest "+name)
        with p.open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        require(len(rows)==m["counts"][t] and all(None not in r for r in rows),t)
        tables[t]=rows
    return m,tables


def index(rows,*fields):
    it={}
    for r in rows:
        key=(int(r["seed"]),r["angle_deg"],r["kind"],*(r[x] for x in fields))
        require(key not in it,"duplicate key")
        it[key]=r
    return it


def certify(t,n):
    phys=index(t["physical"])
    cases=index(t["cases"],"init","method","side")
    pairs=index(t["pairs"],"init","method")
    phase=index(t["phase_contrasts"],"side")
    span=index(t["signed_initial"],"method","side")
    units=sorted({k[0] for k in phys})
    require(len(units)==n and ((1701 in units)==(n==1)),"seed count")
    ids=set()
    for seed,a,k in product(units,ANGLES,KINDS):
        key=(seed,a,k)
        record=phys[key]
        ids.update((record["flat_id"],record["pit_id"]))
        null=k=="null"
        require((get(record,"image_change_rms")==0)==null and
                (get(record,"derivative_max")==0)==null,"physical input")
        for method in ALL if a=="0" else ALL[:-1]:
            rows=[span[key+(method,s)] for s in SIDES]
            if a=="0":
                rows.extend(phase[key+(side,)] for side in SIDES)
            for z in INIT:
                pair=pairs[key+(z,method)]
                left,right=[cases[key+(z,method,s)] for s in SIDES]
                rows.extend((pair,left,right))
                require(left["n"]==right["n"]=="197" and
                        (left["image_sha256"]==right["image_sha256"])==null,"support or identity")
                require(abs(get(pair,"mean_mae_m")-.5*(get(left,"mae_m")+get(right,"mae_m")))<1.e-12,
                        "mean mismatch")
                if null:
                    require(left["prediction_sha256"]==right["prediction_sha256"] and
                            get(pair,"diff_rms_m")==0 and get(pair,"response")==0,"null estimates")
                    for loss in ("mae","rmse"):
                        require(get(pair,"mean_"+loss+"_m")+1.e-12>=get(pair,"lower_"+loss+"_m"),
                                "inconsistent pair loss")
            require(all(r["flat_id"]==record["flat_id"] and r["pit_id"]==record["pit_id"]
                        for r in rows),"ID drift")
    require(ids=={f"{i+1:04}" for i in range(18*n)},"reused input")
    return units,cases,pairs,phase,span


def one(s,cases,pairs,phase):
    def artifact(a):
        def measure(m):
            return get(cases[s,a,"null","zero",m,"plane"],"centered_rms_m")
        return measure("gs")-measure("normalized")
    def gain(a,k):
        return get(pairs[s,a,k,"zero","gs"],"response")
    def change(a,z):
        def error(m):
            return get(cases[s,a,"pit",z,m,"pit"],"mae_m")
        return error("normalized")-error("gs")
    r=phase[s,"0","null","plane"]
    minimum=min(artifact(a) for a in ANGLES)
    shift,control=get(r,"rms_125_875_m"),get(r,"integer_shift_rms_m")
    low=min(gain(a,"pit") for a in ANGLES)
    high=max(abs(gain(a,"weak")) for a in ANGLES)
    increases=[change(a,z) for a,z in product(ANGLES,INIT)]
    return dict(seed=s,min_flat_gap_m=minimum,phase_shift_m=shift,control_shift_m=control,
                min_strong=low,max_abs_weak=high,worst_pit_increase_m=max(increases),
                H1=minimum>.001,H2=shift>max(.0001,10*control),H3=low>.5 and high<.1,
                H4=minimum>.001 and max(increases)<=0,
                **{f"pit_{a}_{z}":x for (a,z),x in zip(product(ANGLES,INIT),increases,strict=True)})


def tests(rows):
    n=len(rows)
    out={}
    for h in ("H1","H2","H3","H4"):
        k=sum(r[h] for r in rows)
        p=sum(comb(n,i) for i in range(k,n+1))/2**n
        lower=float(beta.ppf(.05/4,k,n-k+1)) if k else 0.
        out[h]=dict(success=k,n=n,one_sided_p=p,simultaneous_lower=lower)
    acc=0.
    for j,h in enumerate(sorted(out,key=lambda h:out[h]["one_sided_p"])):
        acc=max(acc,min(1.,(4-j)*out[h]["one_sided_p"]))
        out[h].update(holm_p=acc,passed=acc<=.05)
    return out


def describe(units,cases,pairs,spans):
    rows=[]
    for a,k,z in product(ANGLES,KINDS,INIT):
        for m in ALL if a=="0" else ALL[:-1]:
            values={"flat_centered_rms_m":[], "pit_mae_m":[], "response":[],
                    "mean_mae_m":[], "diff_depth_m":[], "depth_diff_error_m":[]}
            if z=="zero":
                values.update(plane_span_m=[],pit_span_m=[])
            for s in units:
                key=(s,a,k,z,m)
                p=pairs[key]
                values["flat_centered_rms_m"].append(get(cases[key+("plane",)],"centered_rms_m"))
                values["pit_mae_m"].append(get(cases[key+("pit",)],"mae_m"))
                for field in ("response","mean_mae_m","diff_depth_m"):
                    values[field].append(get(p,field))
                values["depth_diff_error_m"].append(abs(get(p,"diff_depth_m")-get(p,"true_diff_depth_m")))
                if z=="zero":
                    for side in SIDES:
                        values[side+"_span_m"].append(get(spans[s,a,k,m,side],"half_span_rms_m"))
            for metric,v in values.items():
                rows.append(dict(angle_deg=a,kind=k,init=z,method=m,metric=metric,**stats(v)))
    return rows


def decide(root,pin,demo=False):
    m,t=read(root,"demo" if demo else "formal",pin)
    units,c,p,f,b=certify(t,m["seeds"])
    rows=[one(s,c,p,f) for s in units]
    comp={k:dict(**stats(r[k] for r in rows),worse=sum(r[k]>0 for r in rows))
          for k in rows[0] if k.startswith("pit_")}
    summary=dict(study="E010",mode=m["mode"],n=len(rows),prediction_sha256=pin,
                 input_sha256=m["input_sha256"],raw_sha256=sha(root/"summary.json"),
                 decide_sha256=sha(Path(__file__)),tests=tests(rows) if not demo else None,
                 contrasts=comp,checks={k:stats(r[k] for r in rows) for k in list(rows[0])[1:7]})
    return rows,describe(units,c,p,b),summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report",type=Path)
    cli.add_argument("expected")
    cli.add_argument("out",type=Path)
    cli.add_argument("--demo",action="store_true")
    args=cli.parse_args()
    rows,desc,q=decide(args.report,args.expected,args.demo)
    args.out.mkdir(exist_ok=False,parents=True)
    for name,data in [("seeds",rows),("strata",desc)]:
        with (args.out/(name+".csv")).open("x",encoding="utf8",newline="") as dst:
            w=csv.DictWriter(dst,fieldnames=list(data[0]),lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    (args.out/"decision.json").write_text(json.dumps(q,indent=2,sort_keys=True,allow_nan=False)+"\n",
                                        encoding="utf8",newline="\n")
    print(q["mode"],len(rows),len(desc),q["tests"])
