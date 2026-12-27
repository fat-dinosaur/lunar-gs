"""E030 grouped calibration and scoring. Standard library only, no solver imports."""
from collections import Counter,defaultdict
import csv
import io
from itertools import product
from math import comb, isfinite, prod
from fractions import Fraction
from statistics import fmean
from hashlib import sha256
import json

CAL=160
TEST=128
RULES=("geom_abs","endpoint_abs","profile_abs","cone_abs","native_abs","cone_score",
       "native_score","agree")
RAW=("geom","endpoint","profile","cone","native")
PRIMARY="native_score"
REF="profile_abs"
WORLD=("F","M","D05","D10","D20","D50","P")
LAW=("lambert","ls","power","mixture")
LEVEL={"F":0.,"M":0.,"D05":.05,"D10":.1,"D20":.2,"D50":.5}
PRIMARY_CLASSES=("D10","D20")
PRED_KEYS="group slot image geom geom_error endpoint endpoint_error profile profile_error cone cone_score cone_raw cone_edge cone_error native native_score status converged winner native_error flat0 flat pos neg at_gain at_depth negative_fraction evals".split()
FAIL_FIELDS=("geom_error","endpoint_error","profile_error","cone_error","native_error")
TRUTH_KEYS="group slot law turn world truth image".split()


def need(condition,message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def hashed(x):
    return isinstance(x,str) and len(x)==64 and set(x)<=set("0123456789abcdef")


def csv_bytes(rows):
    s=io.StringIO(newline="")
    writer=csv.DictWriter(s,fieldnames=tuple(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode("ascii")


def csv_rows(data):
    need(b"\r" not in data and data.endswith(b"\n"),"encoding or line endings")
    return list(csv.DictReader(io.StringIO(data.decode("ascii"))))


def json_bytes(obj):
    return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False,sort_keys=True)+"\n").encode("utf8")


def check_predictions(rows,nc=CAL,nt=TEST):
    total=nc*16+nt*56
    need(len(rows)==total,"number of predictions")
    keys=set()
    for r in rows:
        need(list(r)==PRED_KEYS and hashed(r["image"]),"prediction schema")
        g,i=int(r["group"]),int(r["slot"])
        need(0<=g<nc+nt and 0<=i<(16 if g<nc else 56) and (g,i) not in keys,"slot")
        keys.add((g,i))
        for name in RAW:
            need((-3 if name=="native" else -1)<=float(r[name])<=3,"depth")
        need(-1<=float(r["cone_raw"])<=3,"cone unshrunk")
        for name in ("native_score","cone_score"):
            s=float(r[name])
            need(0<=s and isfinite(s),"score")
        need(all(str(r[k]) in ("0","1") for k in ("converged","winner","cone_edge")) and
             int(r["winner"])>=int(r["converged"]),"convergence flags")
        for key,fields in (("geom_error",("geom",)),("endpoint_error",("endpoint",)),
                           ("profile_error",("profile",)),("cone_error",("cone","cone_score","cone_raw")),
                           ("native_error",("native","native_score"))):
            if r[key]:
                need(r[key].isascii() and r[key].isidentifier() and
                     all(float(r[z])==0. for z in fields),"failure must keep zero")
        need(r["status"] in ("flat","stationary","stall","limit","error") and
             (r["status"]=="error")==bool(r["native_error"]),"inconsistent native error")
        need(0<=float(r["negative_fraction"])<=1 and int(r["evals"])>=0 and
             str(r["at_gain"]) in ("0","1") and str(r["at_depth"]) in ("0","1"),"diagnostic")
        if r["native_error"]:
            need(all(r[k]=="error" for k in ("flat","flat0","pos","neg")) and
                 int(r["evals"])==int(r["winner"])==0,"failed state")
            continue
        branches=(r["pos"],r["neg"])
        need(int(r["evals"])>0 and all(r[k] in ("stationary","roundoff","stall","limit")
                                       for k in ("flat","flat0")),"flat solver")
        need((branches==("skip","skip") and r["status"]=="flat") or
             all(k in ("stationary","stall","limit") for k in branches),"branches")
        if r["status"]!="flat":
            need(float(r["native"])!=0 and
                 r["status"]==r["pos" if float(r["native"])>0 else "neg"],"selected branch")
        else:
            need(float(r["native"])==0.,"selected flat")
        win=r["flat"] in ("stationary","roundoff") and r["status"] in ("flat","stationary")
        good=win and all(k in ("stationary","skip") for k in branches)
        need(int(r["winner"])==win and int(r["converged"])==good,"claimed convergence")
    return True


def values(r):
    d={k:float(r[k]) for k in RAW}
    pairs={k+"_abs":(v,abs(v)) for k,v in d.items()}
    for name in ("cone","native"):
        pairs[name+"_score"]=(d[name],float(r[name+"_score"]))
    a,b=d["cone"],d["native"]
    pairs["agree"]=(b,min(abs(a),abs(b)) if (a>0 and b>0) or (a<0 and b<0) else 0.)
    return pairs


def calibrate(pred,nc=CAL,nt=TEST):
    # No truth sidecar. The first nc groups contain flat pairs only.
    need(nc>=2 and nt>0,"calibration group count")
    check_predictions(pred,nc,nt)
    maxima=[{k:0. for k in RULES} for _ in range(nc)]
    for r in pred:
        g=int(r["group"])
        if g<nc:
            for k,(_,s) in values(r).items():
                maxima[g][k]=max(maxima[g][k],s)
    cut={k:sorted(r[k] for r in maxima)[-2] for k in RULES}
    return cut,maxima


def joint_rows(pred,truth,nc=CAL,nt=TEST):
    check_predictions(pred,nc,nt)
    need(len(truth)==len(pred),"unpaired ledger")
    index={(int(r["group"]),int(r["slot"])):r for r in pred}
    sets=defaultdict(set)
    pairs=defaultdict(list)
    images={}
    deep={}
    slots=set()
    for t in truth:
        need(list(t)==TRUTH_KEYS,"truth schema")
        i=int(t["group"]),int(t["slot"])
        need(i in index and i not in slots and index[i]["image"]==t["image"],"image pairing")
        slots.add(i)
        g=i[0]
        l,b,w,d=t["law"],int(t["turn"]),t["world"],float(t["truth"])
        need(w in WORLD and l in LAW and b in (0,1),"condition")
        if w=="P":
            need(.8<=d<=2.4 and deep.setdefault(g,d)==d,"deep truth")
        else:
            need(d==LEVEL[w],"fixed truth")
        if w in ("F","M"):
            need(images.setdefault((g,l,w),t["image"])==t["image"],"unchanged flat inputs")
        need((l,b,w) not in sets[g],"duplicate world")
        sets[g].add((l,b,w))
        pairs[g].append((t,index[i]))
    for g in range(nc+nt):
        need(sets[g]==set(product(LAW,(0,1),WORLD[:2] if g<nc else WORLD)),"conditional coverage")
    return pairs


def active_actions(p,cut):
    out={}
    for k,(d,s) in values(p).items():
        out[k]=(d if s>cut[k] else 0.,s>cut[k])
    for k in RAW:
        out[k+"_raw"]=(float(p[k]),None)
    out["zero"]=(0.,None)
    return out


def sign_tail(w,l):
    n=w+l
    return Fraction(sum(comb(n,k) for k in range(w,n+1)),2**n)


def sign_p(w,l):
    return float(sign_tail(w,l))


def evalue(differences,k,unit=10**6):
    """One-sided mean null k/unit for iid group gains (hits divided by 16)."""
    need(-unit<k<=unit and differences and all(type(d) is int and abs(d)<=16
                                                 for d in differences),"group gain or null")
    # a in {1/8, 1/4, 1/2, 3/4, 1}; factor (1-a)+a*(1+d/16)/(1+k/unit).
    scale=16*(unit+k)
    return Fraction(sum(prod((8-a)*scale+a*(16+d)*unit for d in differences)
                        for a in (1,2,4,6,8)),5*(8*scale)**len(differences))


def mean_bound(differences):
    """Grid-inverted simultaneous lower limit. Integer decisions only."""
    lo,hi=-10**6,10**6
    while hi-lo>1:
        mid=(lo+hi)//2
        if evalue(differences,mid)>=40:
            lo=mid
        else:
            hi=mid
    return {"lower_millionths":lo,"positive":lo>=0,"above_tenth":lo>=100000,
            "e_at_zero":float(evalue(differences,0)),
            "e_at_tenth":float(evalue(differences,100000))}


def high(d):
    # Fixed shallow cutoffs in metres, rounded once from their decimal definition.
    return {.05:.075,.10:.15,.20:.30,.50:.75}.get(d,1.5*d)


def hit(z,d):
    return d>0. and .5*d<=z<=high(d)


def stage(scores):
    n=len(scores)
    return {"n":n,"mae_mm":1e3*fmean(s[1] for s in scores),
            "worst_mm":1e3*max(s[1] for s in scores),
            "recovered":sum(s[2] for s in scores),"zero":sum(s[0]==0. for s in scores),
            "negative":sum(s[0]<0. for s in scores),
            "under_half":sum(s[0]<.5*s[3] for s in scores if s[3]>0),
            "over_150":sum(s[0]>high(s[3]) for s in scores if s[3]>0),
            "fired":sum(s[4] is True for s in scores) if scores[0][4] is not None else -1}


def score(pred,truth,cut,nc=CAL,nt=TEST):
    threshold,maxima=calibrate(pred,nc,nt)
    need(cut==threshold,"threshold changed")
    joint=joint_rows(pred,truth,nc,nt)
    methods=(*RULES,*(m+"_raw" for m in RAW),"zero")
    groups=[]
    bins=defaultdict(list)
    failures=Counter()
    convergence=Counter()
    for g in range(nc+nt):
        group={"group":g}
        main=Counter()
        false=Counter()
        for t,p in joint[g]:
            w,l,b,d=t["world"],t["law"],int(t["turn"]),float(t["truth"])
            for f in FAIL_FIELDS:
                failures[f]+=int(bool(p[f]))
                if g>=nc:
                    failures["evaluation_"+f]+=int(bool(p[f]))
            convergence["winner"]+=int(p["winner"])
            convergence["all"]+=int(p["converged"])
            convergence["total"]+=1
            part="calibration" if g<nc else "evaluation"
            convergence[part+"_"+p["status"]]+=1
            convergence[part+"_winner"]+=int(p["winner"])
            convergence[part+"_all"]+=int(p["converged"])
            for k in ("flat0","flat","pos","neg"):
                convergence[part+"_"+k+"_"+p[k]]+=1
            for k in ("at_gain","at_depth","evals"):
                convergence[part+"_"+k]+=int(p[k])
            convergence[part+"_negative"]+=int(float(p["negative_fraction"])>0)
            if g<nc:
                continue
            for k,(z,fired) in active_actions(p,cut).items():
                a=abs(d-z)
                ok=hit(z,d)
                if w in PRIMARY_CLASSES:
                    main[k]+=int(ok)
                if d==0. and fired:
                    false[k]+=1
                v=(z,a,ok,d,fired)
                for law,turn in ((l,b),(l,-1),("all",b),("all",-1)):
                    bins[(k,w,law,turn)].append(v)
        if g>=nc:
            for k in methods:
                group[k+"_hits"]=main[k]
                if k in RULES:
                    group[k+"_false"]=false[k]
            groups.append(group)
    details=[]
    for (k,w,l,b),s in sorted(bins.items()):
        need(len(s)==nt*(4 if l=="all" else 1)*(2 if b==-1 else 1),"stratum size")
        details.append(dict(method=k,world=w,law=l,turn=b,**stage(s)))
    results={}
    for k in methods:
        hits=[v[k+"_hits"] for v in groups]
        diff=[v[k+"_hits"]-v[REF+"_hits"] for v in groups]
        w,l=sum(x>0 for x in diff),sum(x<0 for x in diff)
        x={"primary_success":sum(hits),"rate":sum(hits)/(16*nt),
           "worst_group_hits":min(hits),"best_group_hits":max(hits),
           "gain_vs_profile":sum(diff)/(16*nt),"wins":w,"ties":nt-w-l,"losses":l}
        if k in RULES:
            x["flat_alerts"]=sum(v[k+"_false"] for v in groups)
            x["flat_groups"]=sum(v[k+"_false"]>0 for v in groups)
        results[k]=x
    p=results[PRIMARY]
    tail=sign_tail(p["wins"],p["losses"])
    ready=(nc==CAL and nt==TEST)
    # Integer thresholds, predeclared primary only. Pilot data never count.
    passes={"gain":10*(p["primary_success"]-results[REF]["primary_success"])>=16*nt,
            "paired_sign":40*tail<=1,"false_groups":p["flat_groups"]<=6,
            "no_exception":failures["native_error"]==0}
    passed=ready and all(passes.values())
    mean=mean_bound([g[PRIMARY+"_hits"]-g[REF+"_hits"] for g in groups])
    summary={"id":"E030","mean_gain_check":mean,
             "passed_and_positive_mean":passed and mean["positive"],
             "passed_and_above_tenth_mean":passed and mean["above_tenth"],"calibration_groups":nc,"evaluation_groups":nt,"rows":len(pred),
             "primary":PRIMARY,"reference":REF,"primary_per_group":16,
             "main_p_one_sided":float(tail),"main_p_fraction":str(tail),
             "criteria":passes,"formal_size":ready,
             "passed":passed,"met_75_and_passed":passed and 4*p["primary_success"]>=3*16*nt,
             "thresholds":cut,"errors":dict(failures),"convergence":dict(convergence),
             "methods":results}
    return groups,summary,details,maxima
