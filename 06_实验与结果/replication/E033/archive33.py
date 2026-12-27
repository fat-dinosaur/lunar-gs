"""Offline E033 rescore. No use of image bytes, other epochs or altimetry."""
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/"05_算法代码/src"),str(ROOT/"04_月球数据/phase_transfer")]
import phase33 as x
from phase33 import require,grid,CODES,WIDTHS,SIDE,PIDS,WINDOWS
from lunargs import records as rec
DATA=rec.RECORDS/"E033"
SOURCE=HERE/"panels"
OLD=HERE.parent/"E032/windows"
THRESH=.96
NA="NA"


def config():
    return dict(id="E033",kind="observation",split="posthoc_A_only",independent=False,
                roles={"evaluation":list(PIDS)},registration="865f412bf07649594c6eeb775a4ca2b4686353f6",
                camera="nominal only",unit="window and width, same two CDRs",
                widths_m=list(WIDTHS),transforms=list(CODES),side=list(SIDE),
                contrast=.003,threshold=THRESH,max_gap_m=4)


def valid_peak(v,h,n):
    if not n:
        require(v is None,"spurious score")
        return False
    require(v is not None and type(v["index"]) is int and 0<=v["index"]<len(h)
            and v["label"]==h[v["index"]] and type(v["ties"]) is int and 1<=v["ties"]<=n
            and -1<=v["score"]<=1,"peak")
    return True


def check_image(img,m):
    require(set(img)=={"n","any_native","any_points","here_native","here_points"} and
            all(type(v) is int for v in img.values()) and
            0<=img["here_native"]<=img["any_native"]<=img["n"]<=4*m and img["n"]>0 and
            0<=img["here_points"]<=img["any_points"]<=m,"support count")
    for prefix in ("here","any"):
        n,p=img[prefix+"_native"],img[prefix+"_points"]
        require(n<=4*p and bool(n)==bool(p),"support incidence")


def check_width(obj,k,w):
    h=grid(k)
    n=len(h)
    require(obj["width"]==w and obj["k"]==k and obj["n"]==n and
            len(bytes.fromhex(obj["digest_1e9"]))==32 and
            set(obj["pairs"])==set(CODES),"scope")
    counts=[obj["ok7"],obj["ok6"]]
    require(max(0,sum(counts)-n)<=obj["ok_both"]<=min(counts)<=max(counts)<=n,"availability")
    if w==128:
        old=rec.read_json(OLD/f"k{k+7:02d}.json")["curves"]["base"]
        peak=obj["pairs"]["I"]["joint"]
        require(obj["ok_both"]==old["valid_score"] and peak["index"]==old["first_max_index"]
                and abs(old["max_score"]-peak["score"])<=1.e-10 and
                set(obj["repeat32"])=={"score","corr","rms"} and
                all(0<=v<=1.e-10 for v in obj["repeat32"].values()),"E032 match")
    else:
        require(obj["repeat32"] is None,"no reference for new width")
    rows=[]
    support={}
    for code in CODES:
        pair=obj["pairs"][code]
        joint=pair["joint"]
        found=valid_peak(joint,h,obj["ok_both"])
        row=dict(k=k,width_m=w,method=code,n=n,ok7=counts[0],ok6=counts[1],ok_both=obj["ok_both"],
                 joint_label=joint["label"] if found else NA,joint=joint["score"] if found else NA,
                 joint_high=int(found and joint["score"]>=THRESH))
        for j,num in enumerate(SIDE):
            m=SIDE[1-j]**2
            p=pair[str(num)]
            valid=valid_peak(p,h,counts[j])
            pre=f"from{num}_"
            check=valid and p["transfer"] is not None
            if valid:
                require(len(p["native"])==2,"two cameras")
                for image in p["native"]:
                    check_image(image,m)
                key=(j,p["index"])
                require(support.setdefault(key,p["native"])==p["native"],"same support at same label")
                if found:
                    require(joint["score"]<=p["score"]+1e-12,"peak ordering")
                if check:
                    require(found and -1<=p["transfer"]<=1 and
                            min(p["score"],p["transfer"])<=joint["score"]+1e-12,"cross score")
            row[pre+"label"]=p["label"] if valid else NA
            row[pre+"ties"]=p["ties"] if valid else NA
            row[pre+"score"]=p["score"] if valid else NA
            row[pre+"test"]=p["transfer"] if check else NA
            row[pre+"hit"]=int(check and min(p["score"],p["transfer"])>=THRESH)
            for u in range(2):
                for field in ("n","any_native","any_points","here_native","here_points"):
                    row[pre+f"a{u+1}_"+field]=p["native"][u][field] if valid else NA
        for a,b in ((7,6),(6,7)):
            value=row[f"from{a}_test"]
            if value!=NA:
                require(value<=row[f"from{b}_score"]+1e-12,"alternate maximum")
        both=all(row[f"from{n}_label"]!=NA for n in SIDE)
        scores=[row[f"from{n}_test"] for n in SIDE]
        row["lower_test"]=min(scores) if NA not in scores else NA
        row["gap_m"]=abs(row["from7_label"]-row["from6_label"]) if both else NA
        row["witness"]=int(both and row["from7_hit"] and row["from6_hit"] and row["gap_m"]<=4.)
        row["disjoint"]=int(both and all(row[f"from{n}_a{u}_any_native"]==0
                                          for n in SIDE for u in (1,2)))
        require(row["witness"]<=row["joint_high"],"witness without support")
        rows.append(row)
    return rows


def med(values):
    return float(median(values)) if values else NA


def overall(rows):
    valid=[r["lower_test"] for r in rows if r["lower_test"]!=NA]
    joints=[r["joint"] for r in rows if r["joint"]!=NA]
    counts=dict(n=len(rows),both=len(valid),joint=len(joints),joint_max=max(joints,default=NA),
                med_lower_test=med(valid),joint_high=sum(r["joint_high"] for r in rows),
                witness=sum(r["witness"] for r in rows),disjoint=sum(r["disjoint"] for r in rows),
                clean=sum(r["disjoint"]*r["witness"] for r in rows))
    for n in SIDE:
        key=f"from{n}_"
        has=[r for r in rows if r[key+"label"]!=NA]
        full=[r for r in has if r[key+"test"]!=NA]
        ans=dict(selected=len(has),tested=len(full),selected_median=med([r[key+"score"] for r in has]),
                 test_median=med([r[key+"test"] for r in full]),
                 drop_median=med([r[key+"score"]-r[key+"test"] for r in full]),
                 hit=sum(r[key+"hit"] for r in rows))
        for label in ("any","here"):
            ans[label+"_reuse"]=sum(any(r[key+f"a{u}_"+label+"_native"] for u in (1,2)) for r in has)
        for u in (1,2):
            ans[f"a{u}"]={z:sum(r[key+f"a{u}_"+z] for r in has)
                          for z in ("n","any_native","any_points","here_native","here_points")}
        counts["from"+str(n)]=ans
    return counts


def assemble(folder):
    stats=dict(split="posthoc_A_only",independent=False,products=list(PIDS),windows=15,
               widths=4,search_positions=0,transforms=len(CODES))
    rows=[]
    for w in WIDTHS:
        block=[]
        differences=[]
        any_wrong=any_high=0
        for k in WINDOWS:
            obj=rec.read_json(x.path(folder,k,w))
            batch=check_width(obj,k,w)
            block.extend(batch)
            any_wrong+=int(any(r["witness"] for r in batch[1:]))
            any_high+=int(any(r["joint_high"] for r in batch[1:]))
            if all(r["lower_test"]!=NA for r in batch):
                differences.append(batch[0]["lower_test"]-max(r["lower_test"] for r in batch[1:]))
        methods={c:overall([r for r in block if r["method"]==c]) for c in CODES}
        basic={name:sum(r[name] for r in block if r["method"]=="I") for name in ("n","ok7","ok6","ok_both")}
        require(basic["n"]==188813,"domain")
        stats["search_positions"]+=basic["n"]
        stats[f"w{w}"]=dict(**basic,methods=methods,any_wrong=any_wrong,any_wrong_high=any_high,
                  all_valid=len(differences),wins=sum(d>0 for d in differences),median_margin=med(differences))
        rows.extend(block)
    require(len(rows)==480 and stats["search_positions"]==755252,"incomplete design")
    return rows,stats


def capture(folder):
    _,summary=assemble(folder)
    for w in WIDTHS:
        for k in WINDOWS:
            obj=rec.read_json(x.path(folder,k,w))
            x.save(x.path(SOURCE,k,w),x.encode(obj))
    x.save(rec.PROTOCOLS/"E033.json",rec.encode(config()).encode())
    return summary


def inputs():
    rec.verify_record(rec.RECORDS/"E032")
    paths=[rec.PROTOCOLS/"E033.json",rec.PROTOCOLS/"E033_采样相位.md",
           Path(__file__).resolve(),Path(x.__file__).resolve(),Path(rec.__file__).resolve(),
           rec.RECORDS/"E032/manifest.json",*(x.path(SOURCE,k,w) for w in WIDTHS for k in WINDOWS)]
    return {p.relative_to(ROOT).as_posix():rec.digest(p) for p in paths}


def replay(cfg,target):
    require(cfg==config() and x.CONTRAST==.003 and x.THRESHOLD==THRESH,"changed protocol")
    target=Path(target).resolve()
    require(target.is_relative_to(ROOT/"local") and target!=ROOT/"local"
            and all(not target.is_relative_to(ROOT/"local"/d) for d in
                    ("thesis","worktrees","observations","external")),"local scratch")
    target.mkdir(parents=True,exist_ok=True)
    require(all(p.name in ("manifest.json","summary.json","trials.csv") and p.is_file()
                and not p.is_symlink() and p.stat().st_nlink==1 for p in target.iterdir()),"scratch contents")
    frozen=inputs()
    rows,stats=assemble(SOURCE)
    require(inputs()==frozen,"score inputs changed")
    rec.write_result(cfg,rows,stats,target,["records.py"],
                     extra={"replay":"selected and joint scores only","split":cfg["split"]})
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
