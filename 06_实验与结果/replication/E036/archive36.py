"""E036. Score all held phases and spatial disagreements from archived maxima."""
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/"05_算法代码/src"),str(ROOT/"05_算法代码/local_shape")]
from lunargs import records as rec
import shape36 as q
from shape36 import (s, np, MODELS, CODES, WIDTHS, WINDOWS, PIDS, NA, require, family,
                     models, axis, readout, path, previous, offsets, separation)
from score34 import valid_point

DATA = rec.RECORDS/"E036"
PAIRS = (("T","F"),("G","T"),("P","T"),("G","P"))


def config():
    return dict(id="E036",kind="observation",split="posthoc_A_only",independent=False,
                registration="9604ae4e947863d0aa0722cf052d55e18cd9b6ea",
                sweep_code="954f28de3256004e19b97db62f6ed934b6d6ff2c",
                roles={"evaluation":list(PIDS)},unit="window from a single image strip",
                widths_m=list(WIDTHS), transforms=list(CODES), models=list(MODELS),
                shape_m=list(q.LEVELS), spacing_m=.5, quantum_m=.125, trim_m=12,
                shift="E034 I hold, same for all transforms", threshold=.96, contrast=.003,
                max_difference_m=4., missing=-1, wins=9, pairs=["".join(p) for p in PAIRS])


def load(folder,k,w):
    d=rec.read_json(path(folder,k,w))
    fine,indices,z=axis(k)
    h=set(z.tolist())
    n=len(h)
    old=previous(k,w)
    require((d["k"],d["width"],d["tau"],d["n"],d["nfine"])==(k,w,old["t"],n,len(fine))
            and d["range_m"]==[z[0],z[-1]] and d["old"]==old["signature"],"lattice")
    require(len(d["cameras"])==2 and
            separation(k,w,[r["lines"] for r in d["cameras"]])==d["unqueried_rows"],"fold lines")
    boxes=rec.read_json(HERE.parent/"E032/windows"/f"k{k+7:02d}.json")["quality"]
    for r,p in zip(d["cameras"],PIDS,strict=True):
        lo,hi=boxes[p]["bounds"][:2]
        require(r["overlap"]==0 and lo<=r["lines"][0]<=r["lines"][1]<hi and
                all(0<v<=4*u*u*len(fine) for v,u in zip(r["sizes"],s.SIDE,strict=True)), "support")
    check=d["direct"]
    require(1<=check["n"]<=96 and 0<=check["max_score_error"]<=1e-9 and
            len(check["max_signal_error"])==2 and
            all(0<=v<=1e-9 for v in check["max_signal_error"]), "direct reprojection")
    require(len(d["profiles"])==len(family()[0])==225, "dictionary")
    for i,g in enumerate(d["profiles"]):
        a,b,j=g["counts"]
        require(max(0,a+b-n)<=j<=min(a,b)<=max(a,b)<=n,"contrast counts")
        require(len(g["peak"])==8 and len(bytes.fromhex(g["signature"]))==32, "D4")
        for m,(joint,u,v) in enumerate(g["peak"]):
            valid_point(joint,j,h,False)
            valid_point(u,a,h,True)
            valid_point(v,b,h,True)
            if joint:
                require(joint[2]<=min(u[2],v[2])+1e-12, "joint too high")
            for x,y in ((u,v),(v,u)):
                if x and x[3] is not None:
                    require(joint and y and x[3]<=y[2]+1e-12 and
                            min(x[2:])<=joint[2]+1e-12, "transfer impossible")
            if not i:
                for new,prior in zip((joint,u,v),old["peak"][m],strict=True):
                    if new:
                        require(prior and new[2]<=prior[2]+1e-9,"trim made flat peak higher")
                    if prior and prior[0] in h:
                        require(new and abs(new[2]-prior[2])<=1e-9 and
                                (new[0]==prior[0] or prior[1]>1), "changed flat winner")
    return d


def measure(k,w,m,c,d,which):
    profiles=d["profiles"]
    selected=readout([g["peak"][m] for g in profiles],which)
    top,a,b=selected
    row=dict(k=k,width_m=w,method=CODES[m],model=c,tau=d["tau"],profiles=len(which),
             n=len(which)*d["n"],low=d["range_m"][0],high=d["range_m"][1])
    for i,f in enumerate(("eligible7","eligible6","eligible_both")):
        row[f]=sum(profiles[p]["counts"][i] for p in which)
    names,steps=family()
    for field,item in zip(("j","a","b"),selected,strict=True):
        code,dx,dy,dz=names[item["index"]] if item else (NA,)*4
        sel={key:item[key] if item and item[key] is not None else NA
             for key in ("index","label","ties","score","transfer")}
        sel.update(kind=code,x=dx,y=dy,d=dz,
                   edge=int(bool(item and item["label"] in d["range_m"])),
                   tilt_limit=int(bool(item and max(abs(dx),abs(dy))==4)),
                   relief_limit=int(bool(item and abs(dz)==4)))
        if field=="j":
            del sel["transfer"]
        row.update({field+"_"+key:val for key,val in sel.items()})
    ok=all(item and item["transfer"] is not None for item in (a,b))
    row.update(tested=int(ok), score=min(a["transfer"],b["transfer"]) if ok else -1.,
               joint_high=int(bool(top and top["score"]>=.96)))
    rmse=mag=relative=NA
    if a and b:
        dz=(a["label"]-b["label"])+(steps[a["index"]]-steps[b["index"]])/8
        rmse=float(np.sqrt(np.mean(dz**2)))
        mag=float(max(abs(dz)))
        relative=float(np.sqrt(np.mean((dz-dz.mean())**2)))
    row.update(rms=rmse,max_gap=mag,centered_rms=relative,
               witness=int(ok and min(row["score"],a["score"],b["score"])>=.96 and mag<=4.))
    require(row["witness"]<=row["joint_high"],"joint peak below witness")
    return row


def stat(values,fun=mean):
    v=[x for x in values if x!=NA]
    return fun(v) if v else NA


def report(rows):
    def col(f):
        return [r[f] for r in rows]
    out=dict(n=len(rows),positions=sum(col("n")),both=sum(col("eligible_both")),
             tested=sum(col("tested")),missing=col("tested").count(0),
             witnesses=sum(col("witness")),joint_high=sum(col("joint_high")),
             score=mean(col("score")),valid_score=stat([r["score"] for r in rows if r["tested"]]),
             max_joint=stat(col("j_score"),max),
             gap_median=stat(col("max_gap"),median),rms_median=stat(col("rms"),median),
             centered_median=stat(col("centered_rms"),median))
    for side in ("a_","b_"):
        group=[r for r in rows if r[side+"transfer"]!=NA]
        out[side[0]]=dict(selected=len(rows)-col(side+"index").count(NA),tested=len(group),
                  edge=sum(col(side+"edge")),tilt_limit=sum(col(side+"tilt_limit")),
                  relief_limit=sum(col(side+"relief_limit")),
                  nonzero=sum(x not in (NA,0) for x in col(side+"d")),
                  train=stat(col(side+"score")),test=stat(col(side+"transfer")),
                  drop=stat([r[side+"score"]-r[side+"transfer"] for r in group]))
    return out


def delta(v):
    if not v:
        return dict(n=0,mean=NA)
    return dict(n=len(v),mean=mean(v),median=median(v),
                up=sum(x>0 for x in v),down=sum(x<0 for x in v),equal=v.count(0))


def compare(t,x,y):
    def gains(c,part):
        return [a["score"]-b["score"] for a,b in zip(t[c][x],t[c][y],strict=True)
                if not part or min(a["tested"],b["tested"])]
    full={c:gains(c,False) for c in CODES}
    stats={c:dict(all=delta(full[c]),both=delta(gains(c,True))) for c in CODES}
    top=max(CODES[1:],key=lambda c:stats[c]["all"]["mean"])
    best=stats[top]["all"]["mean"]
    both=stats["I"]["both"]
    base=stats["I"]["all"]
    keep=(base["up"]>=9 and base["mean"]>max(0,best) and both["n"]>0 and both["mean"]>0)
    high=delta([u-max(v) for u,*v in zip(*full.values(),strict=True)])
    return dict(carry=keep,methods=stats,best_control=top,control_gain=best,vs_best_gain=high)


def assemble():
    stats=dict(split="posthoc_A_only",independent=False,products=list(PIDS),windows=len(WINDOWS),
               transforms=len(CODES),profiles=225,search_positions=0,verified_predictions=0)
    rows=[]
    for w in WIDTHS:
        t={c:{f:[] for f in MODELS} for c in CODES}
        docs=[load(HERE/"panels",k,w) for k in WINDOWS]
        trim={i:0 for i in ("j","a","b")}
        for d in docs:
            k=d["k"]
            selected=set()
            for m,code in enumerate(CODES):
                for c,which in models().items():
                    r=measure(k,w,m,c,d,which)
                    t[code][c].append(r)
                    rows.append(r)
                    selected.update((r[i+"_index"],r[i+"_label"]) for i in trim if r[i+"_index"]!=NA)
            require(len(selected)==d["direct"]["n"],"selected projections")
            for p,entry in zip(trim,previous(k,w)["peak"][0],strict=True):
                if entry and entry[0]!=t["I"]["F"][-1][p+"_label"]:
                    trim[p]+=1
        methods={c:{f:report(rs) for f,rs in line.items()} for c,line in t.items()}
        vs={}
        for f in MODELS:
            diffs=[]
            exact=[]
            for entry in zip(*(t[c][f] for c in CODES),strict=True):
                val=entry[0]["score"]-max(r["score"] for r in entry[1:])
                diffs.append(val)
                if all(r["tested"] for r in entry):
                    exact.append(val)
            vs[f]=dict(all=delta(diffs),complete=delta(exact))
        positions=225*sum(d["n"] for d in docs)
        checked=sum(d["direct"]["n"] for d in docs)
        stats[f"w{w}"]=dict(positions=positions,methods=methods,trim_changed=trim,checked=checked,
                gaps=list(map(min,zip(*(d["unqueried_rows"] for d in docs)))),
                support_overlap=sum(v["overlap"] for d in docs for v in d["cameras"]),
                max_signal_error=max(max(d["direct"]["max_signal_error"]) for d in docs),
                max_score_error=max(d["direct"]["max_score_error"] for d in docs),
                vs_best_score=vs,pairs={x+y:compare(t,x,y) for x,y in PAIRS})
        stats["search_positions"]+=positions
        stats["verified_predictions"]+=checked
    require(len(rows)==960 and stats["search_positions"]==84636450,"design")
    return rows,stats


def inputs():
    rec.verify_record(rec.RECORDS/"E034")
    files=[rec.PROTOCOLS/"E036.json",rec.PROTOCOLS/"E036_局地形状.md",Path(__file__).resolve(),
           q.TRIALS,rec.RECORDS/"E034/manifest.json",Path(q.__file__).resolve(),
           Path(rec.__file__).resolve(),q.HERE/"scan36.py",s.HERE/"score34.py",
           Path(s.__file__).resolve(),Path(s.x.__file__).resolve(),
           *(path(HERE/"panels",k,w) for w in WIDTHS for k in WINDOWS)]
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
                     extra={"replay":"per-shape peaks and projection support","split":cfg["split"]})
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
