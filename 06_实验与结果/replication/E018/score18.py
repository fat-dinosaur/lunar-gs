"""E018 score only after recording the independent prediction seal.

All decisions use exact binary input ratios. Descriptive summaries use fsum.
"""
from collections import Counter
from fractions import Fraction as F
from math import fsum
from statistics import median

from custody18 import (ArgumentParser, HERE, HOME, PREDICTION, ROOT, encode, frozen, json,
                       put, require, sha, verify_batch)
from psf_batch import reveal
from psf_pairs import LEVELS, EPSILONS
from predict18 import chord18, check, cone, dual, fingerprint, ledger, proposals


def csv(rows):
    keys=list(rows[0])
    body=[",".join(keys)]
    for row in rows:
        require(list(row)==keys,"different keys")
        line=",".join(str(x) for x in row.values())
        require(line.count(",")==len(keys)-1 and "\n" not in line and '"' not in line,"plain")
        body.append(line)
    return ("\n".join(body)+"\n").encode("ascii")


def intersect(*hulls):
    a,b=max(x[0] for x in hulls),min(x[1] for x in hulls)
    require(-.5<=a<=b<=.5,"empty intersection")
    return a,b


def clamp(x,l,r):
    return max(l,min(r,x))


def assess(key,v,r):
    m,d,e=r["m"],r["d"],r["eps"]
    sel=slice(8-m,9+m)
    y,z=r["y"][sel],r["z"][sel]
    require(fingerprint(y,z,e)==v["input_sha256"],"hidden mapping")
    v=v["v"]
    a=dual.verify(y,z,e,v["dual"])
    b=tuple(map(float,cone.interval(y,z,e)))
    c=chord18.interval(y,z,e)
    require(a==tuple(v["dual"]["interval"]) and b==tuple(v["cone"]) and
            c==tuple(v["chord"]),"recheck")
    hull=intersect(a,b,c)
    lo,hi=hull
    row=dict(key=key,group=r["group"],case=r["case"],m=m,level=r["level"],eps=e,d=d)
    for name,(l,h) in zip(("dual","cone","chord","joint"),(a,b,c,hull),strict=True):
        require(l<=d<=h and (r["level"]!="flat" or (l,h)==(-.5,.5)),"truth or flat")
        row[name+"_lo"]=l
        row[name+"_hi"]=h
    t=clamp(0.,lo,hi)
    require(t*d>=0 and abs(t)<=abs(d),"direction")
    mid=float((F(lo)+F(hi))/2)
    require(2*F(mid)==F(lo)+F(hi),"midpoint precision")
    row.update(near=t,mid=mid)
    for name in proposals.METHODS:
        q=v["proposals"][name]
        x=q["estimate"]
        w=clamp(x,lo,hi)
        s1=clamp(x,min(0.,t),max(0.,t))
        s2=clamp(x,min(0.,2*t),max(0.,2*t))
        require(dual.project(x,hull)==w and dual.safe_step(0.,x,hull)==s1,"projection")
        require(abs(F(w)-F(d))<=abs(F(x)-F(d)),"projection bound")
        require(max(abs(F(s1)-F(d)),abs(F(s2)-F(d)))<=abs(F(d)),"step bound")
        row[name+"_status"]=q["status"]
        row[name]=x
        row[name+"_p"]=w
        row[name+"_s1"]=s1
        row[name+"_s2"]=s2
    return row


HULLS=("dual","cone","chord","joint")
POINTS=["near","mid"]+[n+k for n in proposals.METHODS for k in ("","_p","_s1","_s2")]
OTHERS=("direct_p","spline_p","lagrange6_p","bspline_fit_p","mid")


def voting(g,rows):
    require(len(rows)==24 and {r["group"] for r in rows}=={g},"primary group")
    n=len(rows)
    widths={k:sum(F(r[k+"_hi"])-F(r[k+"_lo"]) for r in rows)/n for k in HULLS}
    mae={k:sum(abs(F(r[k])-F(r["d"])) for r in rows)/n for k in ["near","gs_fit_p",*OTHERS]}
    zero=sum(abs(F(r["d"])) for r in rows)/n
    require(zero==F(11,64),"layout")
    directions=sum(r["near"]!=0 for r in rows)
    dw={k+"_minus_joint":widths[k]-widths["joint"] for k in HULLS[:3]}
    de={k+"_minus_gs_fit_p":mae[k]-mae["gs_fit_p"] for k in OTHERS}
    h1=directions>=18 and widths["joint"]<=F(1,8) and 2*mae["near"]<zero
    h2=min(dw.values())>=F(1,1000)
    h3=min(de.values())>=F(1,1000)
    return dict(group=g,directions=directions,H1=int(h1),H2=int(h2),H3=int(h3),
                joint_width=float(widths["joint"]),near_mae=float(mae["near"]),
                gs_fit_p_mae=float(mae["gs_fit_p"]),**{k:float(x) for k,x in (dw|de).items()})


def summaries(rows):
    n=len(rows)
    out=dict(n=n,zero_mae=fsum(abs(r["d"]) for r in rows)/n)
    out["intervals"]={}
    for k in HULLS:
        w=[r[k+"_hi"]-r[k+"_lo"] for r in rows]
        out["intervals"][k]=dict(mean=fsum(w)/n,median=median(w),max=max(w),
            directions=sum(r[k+"_lo"]>0 or r[k+"_hi"]<0 for r in rows),
            whole=sum(r[k+"_lo"]==-.5 and r[k+"_hi"]==.5 for r in rows))
    out["estimate"]={}
    for k in POINTS:
        error=[abs(r[k]-r["d"]) for r in rows]
        out["estimate"][k]=dict(mae=fsum(error)/n,median=median(error),max=max(error),
            still=sum(r[k]==0 for r in rows),
            opposite=sum(r[k]*r["d"]<0 for r in rows),
            worse_than_zero=sum(r[k]*r["d"]<0 or abs(r[k])>2*abs(r["d"]) for r in rows))
    out["status"]={k:dict(Counter(r[k+"_status"] for r in rows)) for k in proposals.METHODS}
    return out


def summarize(rows,groups,dev):
    n=len(rows)
    require(n==groups*144,"size")
    primary=[r for r in rows if r["m"]==8 and r["eps"]==2**-10 and r["level"] in LEVELS[:4]]
    votes=[voting(g,[r for r in primary if r["group"]==g]) for g in range(groups)]
    totals={h:sum(v[h] for v in votes) for h in ("H1","H2","H3")}
    layers={"primary":summaries(primary),"all":summaries(rows)}
    for m in (4,8):
        for e in EPSILONS:
            s=[r for r in rows if r["m"]==m and r["eps"]==e]
            tag=f"{m}-{28 if e==2**-28 else 10}-"
            layers[tag+"strong"]=summaries([r for r in s if r["level"] in LEVELS[:4]])
            for lev in LEVELS:
                sub=[r for r in s if r["level"]==lev]
                require(len(sub)==6*groups,"wrong strata")
                layers[tag+lev]=summaries(sub)
    paired={(r["group"],r["case"],r["m"]):(r["joint_lo"],r["joint_hi"]) for r in rows}
    both=[(paired[g,c,4],paired[g,c,8]) for g in range(groups) for c in range(72)]
    merged=[intersect(x,y) for x,y in both]
    nested=dict(n=len(both),short_improves_long=sum(z!=y for (_,y),z in zip(both,merged,strict=True)),
                combined_width=fsum(b-a for a,b in merged)/len(merged))
    return csv(votes),encode(dict(dev=dev,n=n,groups=groups,successful_hard_checks=n,
              votes=totals,passed=None if dev else {h:t>=48 for h,t in totals.items()},
              strata=layers,nested=nested))


def score(folder,input_pin,seal,dev):
    file=(folder/"input.json").read_bytes()
    a=json.loads(file)
    w=folder/"work"
    require(sha(file)==input_pin and a["dev"] is dev,"input")
    if not dev:
        c=json.loads((HERE/"commitment.json").read_bytes())
        require(sha(frozen())==c["freeze"] and frozen()==(HERE/"freeze.json").read_bytes()
                and c["seed_sha256"]==a["seed_sha256"] and c["groups"]==a["groups"]==64
                and file==(HERE/"input.json").read_bytes(),"commitment")
    p=(w/"prediction.json").read_bytes()
    require(sha(p)==seal and p==ledger(w,a["job"]),"prediction identity")
    if not dev:
        require(p==(HERE/"prediction.json").read_bytes(),"published prediction")
    require({str(k):sha((w/"code"/k).read_bytes()) for k in PREDICTION.values()}==
            {str(k):sha(path.read_bytes()) for path,k in PREDICTION.items()},"predictor code")
    cfg=dict(dev=dev,group_count=a["groups"])
    verify_batch(folder/"custody",w/"images",a["private"],a["image"],**cfg)
    truth=reveal(folder/"custody",a["private"],**cfg)
    pred=json.loads(p)["predictions"]
    require(set(truth)==set(pred),"population")
    require(sha((folder/"custody/seed.bin").read_bytes())==a["seed_sha256"],"seed")
    rows=[]
    for key in sorted(truth):
        raw=(w/"output"/(key+".json")).read_bytes()
        require(sha(raw)==pred[key],"changed")
        rows.append(assess(key,check(raw),truth[key]))
        if len(rows)%1024==0:
            print("checked",len(rows),flush=True)
    rows.sort(key=lambda r:(r["group"],r["case"],r["m"]))
    votes,stats=summarize(rows,a["groups"],dev)
    files={"requests.csv":csv(rows),"groups.csv":votes,"summary.json":stats}
    for name,body in files.items():
        put(folder/"score"/name,body)
    receipt=dict(input=input_pin,prediction=seal,files={k:sha(b) for k,b in files.items()})
    put(folder/"score/receipt.json",encode(receipt))
    print(encode(receipt).decode())
    print(json.loads(stats)["votes"])


if __name__=="__main__":
    a=ArgumentParser(allow_abbrev=False)
    a.add_argument("mode",choices=("devB","evaluation"))
    a.add_argument("input")
    a.add_argument("prediction")
    args=a.parse_args()
    score(HOME/args.mode,args.input,args.prediction,args.mode=="devB")
