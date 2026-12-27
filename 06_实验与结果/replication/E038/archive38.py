"""Recompute the E038 masks, eligibility, moment scores and frozen comparisons."""
from pathlib import Path
from hashlib import sha256
from statistics import mean
import math
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/"05_算法代码/src"),str(ROOT/"05_算法代码/dense_check")]
from lunargs import records as rec
import scan38 as u
from scan38 import (TRIALS, KEYS, PHASES, TAGS, CTRL, q, s, np, require, NA,
                    MODELS, WIDTHS, WINDOWS, PIDS, winners)

DATA=rec.RECORDS/"E038"
NAMES=("identity","east","north")
PAIRS=("TF","GT","PT","GP")


def config():
    return dict(id="E038",kind="observation",split="posthoc_A_only",independent=False,
                registration="e0cb0e9dbf0c87742d6e8359b807518cad51ac87",
                reading="af906071ae4272656a3c2a7d85f70bd9ebe23be3",
                roles={"evaluation":list(PIDS)},unit="one window at fixed E036 predictions",
                widths_m=list(WIDTHS),center_grid=64,history="E036 same width, both phases",
                support=list(TAGS),min_points=128,per_quadrant=16,threshold=.96,
                contrast=.003,missing=-1.,control=list(NAMES),pairs=list(PAIRS))


def mask(d):
    b=bytes.fromhex(d["bits"])
    require(len(b)==512,"grid mask")
    ok=np.unpackbits(np.frombuffer(b,np.uint8),bitorder="little").astype(bool)
    require(u.mask_summary(ok)==d,"mask count, quadrant or digest")
    return ok


def scores(g,item):
    valid=g["n"]>=128 and min(g["quadrants"])>=16
    if not g["n"]:
        require(item is None,"empty mask")
        return [NA]*3,NA
    a,b,*cov=item
    require(len(cov)==3 and all(math.isfinite(x) for x in item) and min(a,b)>=0
            and max(map(abs,cov))<=math.sqrt(a*b)+1e-14,"covariance")
    rms=math.sqrt(min(a,b))
    if not valid or rms<.003:
        return [NA]*3,rms
    return [max(-1.,min(1.,x/math.sqrt(a*b))) for x in cov],rms


def check(doc,k,w,nonzero):
    require((doc["k"],doc["width"],doc["tau"])==(k,w,q.offsets()[k,w]) and
            0<=doc["old_error"]<1e-9 and [g["tag"] for g in doc["groups"]]==list(TAGS)
            and q.separation(k,w,doc["lines"])==doc["spacing"], "design")
    prior={}
    for g in doc["groups"]:
        m=mask(g["mask"])
        require(set(g["moments"])==set(KEYS) and set(g["extra"])==set(nonzero),
                "winner or control scope")
        checks={"base":m}
        for name,r in g["extra"].items():
            ok=mask(r["mask"])
            require(not (ok & ~m).any() and len(r["moments"])==3, "control coverage")
            if np.array_equal(ok,m):
                require(r["moments"][0]==g["moments"][name],"same mask and surface")
            checks[name]=ok
        for label,v in checks.items():
            require(v.all() if g["tag"]=="all" else not (v & ~prior[label]).any(),"support nesting")
        prior=checks


def row(doc,g,k,w,c):
    old=winners()[k,w,c]
    stats=g["mask"]
    r=dict(k=k,width_m=w,method=c,mask=g["tag"],tau=doc["tau"],n=stats["n"],
           min_quadrant=min(stats["quadrants"]),eligible=int(stats["n"]>=128 and min(stats["quadrants"])>=16),
           old_witness=int(old["witness"]))
    for j in PHASES:
        name=c+j
        values,rms=scores(stats,g["moments"][name])
        prefix=j+"_"
        r[prefix+"rms"]=rms
        for z,v in zip(NAMES,values,strict=True):
            r[prefix+z]=v
        coef=int(old[prefix+"d"])
        r[prefix+"amplitude"]=coef
        require((coef!=0)==(name in g["extra"]),"amplitude")
        extra=g["extra"].get(name)
        r[prefix+"support"]=extra["mask"]["n"] if coef else NA
        for i,key in enumerate(CTRL):
            r[prefix+key]=scores(extra["mask"],extra["moments"][i])[0][0] if coef else NA
        z=[r[prefix+y] for y in CTRL]
        r[prefix+"beats"]=int(NA not in z and z[0]>max(z[1:]))
    for key in NAMES:
        values=[r[j+"_"+key] for j in PHASES]
        r[key+"_ok"]=int(NA not in values)
        r[key]=min(values) if NA not in values else -1.
    r["high"]=int(r["identity"]>=.96)
    r["survive"]=r["old_witness"]*r["high"]
    r["signed"]=int(r["survive"] and r["a_amplitude"]*r["b_amplitude"]>0
                    and r["a_beats"] and r["b_beats"])
    return r


def paired(a,b,method):
    z=[(x[method]-y[method],x[method+"_ok"] and y[method+"_ok"])
       for x,y in zip(a,b,strict=True)]
    v=[u for u,_ in z]
    both=[u for u,ok in z if ok]
    return dict(n=len(z),all=mean(v),up=sum(u>0 for u in v),down=sum(u<0 for u in v),
                equal=v.count(0.),common=len(both),both=mean(both) if both else NA)


def group(rows):
    groups={m:[r for r in rows if r["method"]==m] for m in MODELS}
    n=[r["n"] for r in groups["F"]]
    require(len(n)==15,"window denominator")
    out=dict(min_points=min(n),max_points=max(n),total=sum(n),
             coverage=sum(r["eligible"] for r in groups["F"]),methods={},pairs={})
    for m,z in groups.items():
        scores_all=[r["identity"] for r in z]
        valid=[r["identity"] for r in z if r["identity_ok"]]
        flags=[r[j+"_beats"] for r in z for j in PHASES if r[j+"_amplitude"]]
        out["methods"][m]=dict(tested=len(valid),all=mean(scores_all),
            valid=mean(valid) if valid else NA,high=sum(r["high"] for r in z),
            old=sum(r["old_witness"] for r in z),survive=sum(r["survive"] for r in z),
            signed=sum(r["signed"] for r in z),nonzero=len(flags),beats=sum(flags),
            control_eligible=sum(all(r[j+"_"+key]!=NA for key in CTRL)
                                 for r in z for j in PHASES if r[j+"_amplitude"]))
    for a,b in PAIRS:
        ans={z:paired(groups[a],groups[b],z) for z in NAMES}
        v=ans["identity"]
        ans["carry"]=bool(v["up"]>=9 and v["common"] and v["both"]>0 and
                          v["all"]>max(0,ans["east"]["all"],ans["north"]["all"]))
        out["pairs"][a+b]=ans
    return out


def assemble():
    overall=dict(windows=len(WINDOWS),split="posthoc_A_only",independent=False,products=list(PIDS),
                 grid_locations=0,base_predictions=0,controls=0)
    rows=[]
    for w in WIDTHS:
        block=[]
        docs=[]
        for k in WINDOWS:
            doc=rec.read_json(q.path(HERE/"panels",k,w))
            extra=[key for key in KEYS if int(winners()[k,w,key[0]][key[1]+"_d"])]
            check(doc,k,w,extra)
            docs.append(doc)
            overall["grid_locations"]+=4096
            overall["base_predictions"]+=len(KEYS)
            overall["controls"]+=2*len(extra)
            block.extend(row(doc,g,k,w,c) for g in doc["groups"] for c in MODELS)
        sub={tag:group([r for r in block if r["mask"]==tag]) for tag in TAGS}
        sub.update(old_error=max(d["old_error"] for d in docs),
                   spacing=list(map(min,zip(*(d["spacing"] for d in docs)))))
        overall[f"w{w}"]=sub
        rows.extend(block)
    require(len(rows)==360 and overall["base_predictions"]==240,"complete design")
    return rows,overall


def inputs():
    rec.verify_record(rec.RECORDS/"E036")
    rec.verify_record(rec.RECORDS/"E034")
    files=[rec.PROTOCOLS/"E038.json",rec.PROTOCOLS/"E038_额外位置.md",Path(__file__).resolve(),
           TRIALS,rec.RECORDS/"E036/manifest.json",rec.RECORDS/"E034/manifest.json",
           Path(rec.__file__).resolve(),Path(u.__file__).resolve(),Path(q.__file__).resolve(),
           *(q.path(HERE/"panels",k,w) for w in WIDTHS for k in WINDOWS)]
    return {p.relative_to(ROOT).as_posix():rec.digest(p) for p in files}


def replay(cfg,target):
    require(cfg==config(),"changed protocol")
    target=Path(target).resolve()
    require(target.is_relative_to(ROOT/"local") and target!=ROOT/"local"
            and all(not target.is_relative_to(ROOT/"local"/d) for d in
                    ("thesis","worktrees","observations","external")),"local scratch")
    target.mkdir(parents=True,exist_ok=True)
    require(all(p.name in ("manifest.json","summary.json","trials.csv") and p.is_file()
                and not p.is_symlink() and p.stat().st_nlink==1 for p in target.iterdir()),"scratch contents")
    frozen=inputs()
    rows,stats=assemble()
    require(inputs()==frozen,"score inputs changed")
    rec.write_result(cfg,rows,stats,target,["records.py"],
                     extra={"replay":"fixed dense support masks, moment scores and sign controls","split":cfg["split"]})
    manifest=rec.read_json(target/"manifest.json")
    manifest["inputs"]=frozen
    if manifest["revision"]:
        manifest["dirty_inputs"]=bool(rec.git("status","--porcelain","--",*frozen.keys()))
    if (DATA/"manifest.json").is_file():
        original=rec.verify_record(DATA)
        require(original["inputs"]==frozen and original["run"]==manifest["run"],"input set")
        require(original["outputs"]==manifest["outputs"],"byte-level scores changed")
    rec.write_json(target/"manifest.json",manifest)
    return rows,stats
