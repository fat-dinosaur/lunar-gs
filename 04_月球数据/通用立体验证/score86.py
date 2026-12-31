"""R407. Fixed-left-core geometry. Accept only signed readouts, never refit the field."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REV=ROOT/"06_实验与结果/reviews"
D=REV/"R407"
sys.path.insert(0,str(D))
import audit407 as pre
from audit407 import need,sha,doc,arr,CORE,ROLES,DELTA,family,num

RECEIPT="6d1121a4e37578553aff9538d0879f33d82dac88e3b61df9f58a206b028d960c"
AUDIT="a916a5c463cf693f9109a4844fd825e0e2652544a58cb46c5ce6da0d1a10ec64"
FB=4161.221*176.252
CENTRES=("free_direct","no_anchor_direct")
METHODS=ROLES+CENTRES
OPP=tuple(k for k in ROLES[:8] if k!="dual")
GATES=("half","native")


def reference(path,receipt):
    need(path.name=="disp0.pfm" and path.resolve()==path and sha(path)==receipt["sha256"]
         and path.stat().st_size==receipt["bytes"],"original receipt")
    with path.open("rb") as f:
        need(f.readline(80).strip()==b"Pf" and list(map(int,f.readline(80).split()))==[2880,1988],"PFM")
        scale=float(f.readline(80))
        header=f.tell()
        need(header==receipt["header"] and scale==receipt["scale"]<0 and
             header+2880*1988*4==receipt["bytes"],"scale or size")
        d=np.empty((384,512))
        for i,row in enumerate(range(802,1186)):
            f.seek(header+4*((1987-row)*2880+1184))
            d[i]=np.frombuffer(f.read(4*512),"<f4")
    need(num(np.isposinf(d))==receipt["plus_inf"]==912 and
         np.all(np.isposinf(d)|(np.isfinite(d)&(d+DELTA>0))),"invalid reference")
    d[np.isposinf(d)]=np.nan
    return d


def selected(z,a,gate):
    need(gate in GATES,"gate")
    good=np.isfinite(z)&(z>0)&np.isfinite(a)&(a<=1)&((a>=.5) if gate=="half" else (a>1.e-6))
    return np.where(good,z*1000.,np.nan)


def maps(root,o):
    v={"half":{},"native":{}}
    raw={}
    pin=doc(REV/"R406/manifest.json")["files"]
    for role in ROLES:
        f=role+"/main_left.npz"
        p=root/"R406"/f
        need(sha(p)==pin[f],"changed left")
        b=arr(p,"alpha","z")
        for gate in GATES:
            v[gate][role]=selected(b["z"][CORE],b["alpha"][CORE],gate)
    for role in ("free","no_anchor"):
        f=role+"/direct.npz"
        p=root/"R406"/f
        need(sha(p)==pin[f],"changed centre")
        m=arr(p,"D","z")
        for gate in GATES:
            v[gate][role+"_direct"]=m["z"]*1000.
        raw[role+"_direct"]=m["D"]-DELTA
    codes=arr(root/"R406/native.npz","code16")["code16"]
    for d in raw.values():
        d[o]=codes[o]/16.
    return v,raw


def offset(a,kind):
    if kind=="x4":
        return a[:,4:]-a[:,:-4]
    if kind=="y1":
        return a[1:]-a[:-1]
    need(kind=="point","plane")
    return a


def masks(o,kind):
    if kind=="point":
        r=distance_transform_edt(~o)
        return dict(all=np.ones_like(o),H=~o,O=o,near=(~o)&(r<=4),far=(~o)&(r>4))
    a,b=(o[:,4:],o[:,:-4]) if kind=="x4" else (o[1:],o[:-1])
    return dict(all=np.ones_like(a),HH=~(a|b),OO=a&b,mixed=a^b)


def avg(a):
    return float(a.mean()) if len(a) else None


def counts(pred,truth,domain,d=None,direct=None):
    ok=np.isfinite(pred)
    ref=domain&np.isfinite(truth)
    both=ref&ok
    e=pred[both]-truth[both]
    x=abs(e)
    miss=num(ref&~ok)
    n=num(ref)
    out=dict(total=num(domain),ref=n,no_ref=num(domain)-n,predicted=num(domain&ok),missing=num(domain&~ok),
             lost=miss,both=len(x),pass10=num(x<=10),fail=n-num(x<=10),
             cap100=float((np.minimum(x,100.).sum()+100.*miss)/n) if n else None,
             raw=avg(x),bias=avg(e),too_near=num(e < -100.),too_far=num(e > 100.))
    if len(x):
        out["median"],out["p95"],out["peak"]=np.quantile(x,[.5,.95,1.]).tolist()
    if d is not None:
        native=(FB/pred[both]-DELTA) if direct is None else direct[both]
        delta=native-d[both]
        out.update(mae_px=avg(abs(delta)),bias_px=avg(delta),one=num(abs(delta)<=1),two=num(abs(delta)<=2))
    else:
        strong=ref&(abs(truth)>10)
        out.update(strong=num(strong),lost_strong=num(strong&~ok),
                   reversed=num(strong&ok&(truth*pred<0)),erased=num(strong&ok&(pred==0)))
    return out


def paired(base,new,truth,mask):
    ref=np.isfinite(truth)&mask
    before,after=np.isfinite(base)&ref,np.isfinite(new)&ref
    both=before&after
    x,y=abs(base-truth),abs(new-truth)
    a,b=before&(x<=10),after&(y<=10)
    return dict(n=num(ref),common=num(both),add=num(after&~before),drop=num(before&~after),
                gain=num(b&~a),lose=num(a&~b),net=num(b)-num(a),lost_answer=num(a&~after),
                fixed_missing=num(b&~before),same_good=num(a&b),still_bad=num(ref&~a&~b),
                before_mae=avg(x[both]),after_mae=avg(y[both]),changed=num(both&(base!=new)),
                prior_near=num(both&(base<truth-10)&b),prior_far=num(both&(base>truth+10)&b),
                to_near=num(both&a&(new<truth-10)),to_far=num(both&a&(new>truth+10)),
                near_to_far=num(both&(base<truth-10)&(new>truth+10)),
                far_to_near=num(both&(base>truth+10)&(new<truth-10)))


def migration(base,new,centre,truth,domain):
    # Keep unanswered addresses separate. A smaller deviation from a wrong centre can hurt.
    good=domain&np.isfinite(truth)&np.isfinite(centre)
    joint=good&np.isfinite(base)&np.isfinite(new)
    at0=abs(base-centre)<=10
    at1=abs(new-centre)<=10
    ok0=abs(base-truth)<=10
    ok1=abs(new-truth)<=10
    trusted=abs(centre-truth)<=10
    results=[]
    for move,where in (("enter",~at0&at1),("leave",at0&~at1),("stay",at0&at1),("away",~at0&~at1)):
        m=joint&where
        results.append(dict(move=move,count=num(m),centre_ok=num(m&trusted),kept_wrong=num(m&~trusted&~ok1),
            gain=num(m&~ok0&ok1),lose=num(m&ok0&~ok1),still_wrong=num(m&~ok0&~ok1),
            still_ok=num(m&ok0&ok1),gain_wrong_centre=num(m&~trusted&~ok0&ok1),
            lose_wrong_centre=num(m&~trusted&ok0&~ok1),gain_mm=avg((abs(base-truth)-abs(new-truth))[m])))
    need(sum(v["count"] for v in results)==num(joint),"change partition")
    return results


def decision(i,opponent):
    def pair(key):
        return i["dual",key],i[opponent,key]
    a,b=pair("all")
    h,j=pair("H")
    o,p=pair("O")
    tests=dict(strict_h=h["pass10"]>j["pass10"],protect_o=o["pass10"]>=p["pass10"],
               cap=a["cap100"]<=b["cap100"],raw=a["raw"] is not None and b["raw"] is not None
               and a["raw"]<=b["raw"],lost=a["lost"]<=b["lost"],missing=a["missing"]<=b["missing"])
    count=tests["strict_h"] and tests["protect_o"] and tests["lost"] and tests["missing"]
    return dict(H=h["pass10"]-j["pass10"],O=o["pass10"]-p["pass10"],
                cap_gain=b["cap100"]-a["cap100"],raw_gain=b["raw"]-a["raw"] if
                a["raw"] is not None and b["raw"] is not None else None,
                passed=all(tests.values()),with_cap=count and tests["cap"],with_raw=count and tests["raw"],
                failed=[k for k,v in tests.items() if not v])


def score(d,o,predictions,raw):
    ref=np.isfinite(d)
    need(num(ref&o)==50380 and num(ref&~o)==145316 and num(ref)==195696,"R391 domain")
    truth=FB/(d+DELTA)
    tab=dict(points=[],edges=[],pairs=[],moves=[])
    verdicts={}
    for gate,planes in predictions.items():
        i={}
        need(set(planes)==set(METHODS),"arm count")
        old_good=o&ref&(abs(planes["free_direct"]-truth)<=10)
        diffs=[(b,"dual") for b in METHODS if b!="dual"]
        diffs+=[(family(a)+"_direct",a) for a in ROLES if a!="dual"]
        diffs+=[("free",a) for a in OPP if a!="free"]+[("no_anchor","no_anchor_narrow")]
        for kind in ("point","x4","y1"):
            value={k:offset(z,kind) for k,z in planes.items()}
            target=offset(truth,kind)
            for region,mask in masks(o,kind).items():
                for name,z in value.items():
                    row=counts(z,target,mask,d if kind=="point" else None,raw.get(name))
                    if kind=="point":
                        orig=old_good&mask
                        hit=np.isfinite(z)&(abs(z-target)<=10)
                        row.update(old_ok=num(orig),old_lost=num(orig&~hit),old_missing=num(orig&~np.isfinite(z)),
                                   old_fixed=num(o&mask&~old_good&hit))
                        i[name,region]=row
                    tab["points" if kind=="point" else "edges"].append(dict(
                        gate=gate,kind=kind,role=name,region=region,**row))
                if region in ("near","far") or kind=="y1":
                    continue
                for a,b in diffs:
                    p=paired(value[a],value[b],target,mask)
                    need(p["net"]==p["gain"]-p["lose"],"paired count")
                    tab["pairs"].append(dict(gate=gate,kind=kind,before=a,after=b,region=region,**p))
        for a,b in [("free","dual"),*((k,"dual") for k in OPP if k!="free"),
                    ("no_anchor","no_anchor_narrow")]:
            for key,m in (("H",~o),("O",o)):
                motion=migration(planes[a],planes[b],planes[family(b)+"_direct"],truth,m)
                for j in motion:
                    tab["moves"].append(dict(gate=gate,before=a,after=b,region=key,**j))
        v={name:decision(i,name) for name in METHODS if name!="dual"}
        verdicts[gate]=dict(opponents=v,passed=all(v[k]["passed"] for k in OPP),
                            all_controls=all(y["passed"] for y in v.values()),
                            zero_old_loss=i["dual","O"]["old_lost"]==0)
    return tab,verdicts


def csv_bytes(rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    s=io.StringIO()
    w=csv.DictWriter(s,keys,lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue().encode()


def run(root,first):
    # Do not open a reference unless the no-reference report and implementation are committed.
    gate=[D/k for k in ("PLAN.md","AUDIT.md","audit407.py","audit.json","peer.py","test407.py")]
    gate.append(Path(__file__).resolve())
    paths=[x.relative_to(ROOT).as_posix() for x in gate]
    subprocess.check_output(["git","ls-files","--error-unmatch","--",*paths],cwd=ROOT)
    need(not subprocess.check_output(["git","status","--porcelain","--",*paths],cwd=ROOT),"uncommitted gate")
    need(sha(D/"audit.json")==AUDIT and sha(REV/"R391/receipt.json")==RECEIPT,"receipts")
    pre.material(root)
    o=pre.domains(root)[0]
    maps0,raw=maps(root,o)
    expected=doc(D/"audit.json")
    for a in ROLES:
        for g in GATES:
            v=expected["roles"][a]["left"]
            n=v["half"] if g=="half" else v["n"]-v["unread"]
            need(num(np.isfinite(maps0[g][a]))==n,"coverage")
    d=reference(root/"R391/disp0.pfm",doc(REV/"R391/receipt.json"))
    rows,judge=score(d,o,maps0,raw)
    products={k+".csv":csv_bytes(v) for k,v in rows.items()}
    judge.update(reference=doc(REV/"R391/receipt.json")["sha256"],lock=pre.PIN,audit=AUDIT,
                 outputs={k:hashlib.sha256(v).hexdigest() for k,v in products.items()})
    if first:
        need(not any((D/k).exists() for k in (*products,"decision.json")),"already sealed")
        for k,v in products.items():
            with (D/k).open("xb") as f:
                f.write(v)
    else:
        need(all((D/k).read_bytes()==v for k,v in products.items()),"changed statistics")
    pre.seal(D/"decision.json",judge,first)
    print("rows", {k:len(v) for k,v in rows.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--save",action="store_true")
    a=p.parse_args()
    run(a.root.resolve(),a.save)
