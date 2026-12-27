"""E032: offline replay of eligibility counts, plus a local check of every full curve."""
from pathlib import Path
import json
from math import isfinite
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
MOON=ROOT/"04_月球数据"
sys.path[:0]=[str(ROOT/"05_算法代码/src"),str(MOON),str(MOON/"primary_pilot")]
from lunargs import records
import fetch32 as f
from fetch32 import require,PIDS,WINDOWS
import scan32 as s
from primary_reader.spec import SCENES,FILE_BYTES,LINE_BYTES,ARRAY_OFFSET,SPECIAL
from primary_screen import grid
from primary_screen.screen import Scan,_decision
DATA=records.RECORDS/"E032"
SOURCE=HERE/"windows"
PROTOCOL=records.PROTOCOLS/"E032_主选A.md"


def enc(row):
    return (json.dumps(row,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def entry(folder,k):
    return folder/f"k{k+7:02d}.json"


def verify_arrays(folder):
    """Only for local runs. Rebuild discrete masks, candidate sets and all signatures."""
    for k in WINDOWS:
        info=records.read_json(entry(folder,k))
        for label,shift in zip(s.LABELS,s.SHIFTS,strict=True):
            with np.load(folder/f"k{k+7:02d}_{label}.npz",allow_pickle=False) as z:
                require(tuple(z.files)==s.FIELDS,"fields")
                inputs=[z[x] for x in ("h","corr","contrast","upper","max_contrast","flags")]
                require(np.array_equal(inputs[0],grid(k)),"grid")
                score,possible,peaks,high,spans,reasons=_decision(*inputs)
                for key,arr in (("score",score),("possible",possible),("peaks",peaks),("high",high)):
                    require(np.array_equal(z[key].ravel(),np.ravel(arr),equal_nan=True),"curve "+key)
                scan=Scan(k,shift,inputs[0],score,*inputs[1:],possible,peaks,high,spans,reasons)
                require(enc(s.pack(scan))==enc(info["curves"][label]),"curve signature")
    return 5*sum(map(lambda k:len(grid(k)),WINDOWS))


def validate_receipts(doc):
    require(set(doc)==set(PIDS),"only primary A")
    for pid in PIDS:
        rec=doc[pid]
        spec=SCENES[pid]
        require((rec["xml"],rec["source"],rec["product_size"],rec["declared_md5"],
                 rec["header_sha256"],rec["xml_sha256"])==
                (spec.xml_url,spec.img_url,FILE_BYTES,spec.declared_md5,
                 spec.header_sha256,spec.xml_sha256),"product")
        a,b=rec["line_bounds"]
        require(rec["byte0"]==ARRAY_OFFSET+a*LINE_BYTES and rec["byte1"]==ARRAY_OFFSET+b*LINE_BYTES
                and rec["partition_rows"]==list(f.CHUNKS) and len(bytes.fromhex(rec["rows_sha256"]))==32,
                "transport")


def mask(runs,n):
    out=np.zeros(n,bool)
    prior=-2
    for i,j in runs:
        require(0<=i<=j<n and i>prior+1,"canonical runs")
        out[i:j+1]=True
        prior=j
    return out


def flags(curve,k,shift):
    h=grid(k)
    require(curve["k"]==k and curve["shifts"]==[list(m) for m in shift] and
            curve["n"]==len(h) and 0<=curve["valid_score"]<=len(h) and
            len(bytes.fromhex(curve["sha256_1e9"]))==32,"configuration")
    possible=mask(curve["possible_runs"],len(h))
    unknown=mask(curve["unknown_runs"],len(h))
    require(np.all(possible[unknown]) and possible.sum()==curve["possible"] and
            unknown.sum()==curve["unknown"],"mask")
    spans=[[float(h[i] if i==0 else .5*(h[i-1]+h[i])),
            float(h[j] if j==len(h)-1 else .5*(h[j+1]+h[j]))]
           for i,j in curve["possible_runs"]]
    require(spans==curve["spans"],"span conversion")
    z=curve["max_score"]
    idx=curve["first_max_index"]
    high=curve["high"]
    if curve["valid_score"]:
        require(0<=idx<len(h) and h[idx]==curve["first_max_m"] and -1<=z<=1 and
                bool(high)==(z>=.96) and 0<=len(high)<=curve["peaks"]<=curve["valid_score"],
                "maximum")
    else:
        require(z is None and idx is None and curve["first_max_m"] is None and not high,"absent")
    require(all(0<=i<=j<len(h) and possible[i:j+1].all() for i,j in high),"high peak")
    tests=[("unknown_support",bool(unknown.any())),("no_textured_pair",z is None),
           ("no_sample_witness",not high),("multiple_or_tied_peaks",len(high)>1 or any(i<j for i,j in high)),
           ("separate_cells",len(spans)>1),("domain_edge",possible[0] or possible[-1]),
           ("broad",any(y-x>4. for x,y in spans))]
    reasons=[label for label,failed in tests if failed]
    require(reasons==curve["reasons"] and
            curve["status"]==("reject" if reasons else "conditional_cluster"),"per-curve decision")
    return reasons,spans


def aggregate(doc,items):
    validate_receipts(doc)
    byte_count=sum(r["byte1"]-r["byte0"] for r in doc.values())
    out=[]
    for k,obj in zip(WINDOWS,items,strict=True):
        require(obj["k"]==k and set(obj["quality"])==set(PIDS) and
                set(obj["curves"])==set(s.LABELS),"set")
        row=dict(k=k)
        for j,pid in enumerate(PIDS,1):
            x=obj["quality"][pid]
            a,b,c,d=x["bounds"]
            lo,hi=doc[pid]["line_bounds"]
            require(lo<=a<b<=hi and 26<=c<d<=5018 and x["size"]==(b-a)*(d-c)
                    and 0<=x["nonpositive"]<=x["valid"]<=x["size"] and set(x["special"])==set(SPECIAL.values())
                    and x["size"]==x["valid"]+sum(x["special"].values())+x["unknown_reserved"]
                    and len(bytes.fromhex(x["sha256"]))==32,"masked block")
            if x["valid"]:
                q=x["quantiles"]
                require(len(q)==7 and q==sorted(q) and all(isfinite(y) for y in q),"quantiles")
            for name in ("size","valid","nonpositive"):
                row[f"p{j}_{name}"]=x[name]
        no=False
        spans=[]
        for label,shift in zip(s.LABELS,s.SHIFTS,strict=True):
            curve=obj["curves"][label]
            reasons,ranges=flags(curve,k,shift)
            no |= bool(reasons)
            spans.extend(ranges)
            for key in ("n","valid_score","unknown","possible","peaks","max_score","first_max_m"):
                row[label+"_"+key]=curve[key] if curve[key] is not None else "NA"
            row[label+"_high_count"]=len(curve["high"])
            row[label+"_no_witness"]=int("no_sample_witness" in reasons)
            row[label+"_pass"]=int(not reasons)
        panel=["failed_scenario"] if no else []
        if spans:
            if min(b for a,b in spans)<max(a for a,b in spans):
                panel.append("no_shared_interval")
            if max(b for a,b in spans)-min(a for a,b in spans)>4.:
                panel.append("registration_spread")
        require(panel==obj["reasons"] and obj["status"]==("reject" if panel else "conditional_panel"),
                "panel decision")
        row["compatible"]=int(not panel)
        out.append(row)
    summary=dict(windows=len(out),curves=5*len(out),image_bytes=byte_count,
                 compatible=sum(v["compatible"] for v in out),split="development_screen",
                 data="primary A only",trials_are_independent=False)
    for k in ("size","valid","nonpositive"):
        summary["overlapping_"+k]=sum(r[f"p{j}_{k}"] for r in out for j in (1,2))
    for label in s.LABELS:
        summary[label]={k:sum(r[label+"_"+k] for r in out) for k in
                        ("n","valid_score","unknown","possible","high_count","no_witness","pass")}
        summary[label]["max_score"]=max((r[label+"_max_score"] for r in out
                                         if r[label+"_max_score"]!="NA"),default=None)
    for val in ("n","valid_score","unknown","possible","high_count","no_witness","pass"):
        summary["all_"+val]=sum(summary[z][val] for z in s.LABELS)
    require(summary["all_n"]==944065,"positions")
    return out,summary


def index():
    work=f.CACHE/"screen01"
    require(verify_arrays(work)==944065,"capture")
    doc=records.read_json(f.CACHE/"receipt.json")
    _,boxes=f.plan()
    require(f.encode(f.validate(boxes))==f.encode(doc),"source changed")
    items=[records.read_json(entry(work,k)) for k in WINDOWS]
    out,summary=aggregate(doc,items)
    for pid in PIDS:
        source=f.verified(pid,boxes)
        for k,item in zip(WINDOWS,items,strict=True):
            require(s.quality(f.getblock(pid,boxes[k][pid],source))==item["quality"][pid],"quality changed")
    f.save(HERE/"receipt.json",f.encode(doc))
    for k,obj in zip(WINDOWS,items,strict=True):
        f.save(entry(SOURCE,k),enc(obj))
    config=dict(id="E032",kind="observation",roles={"evaluation":list(PIDS)},
                split="development_screen",independent=False,reference="A-only internal consistency",
                unit="one window sharing both orbital cameras; no true heights",
                registration="9d062a7fb0b4b46cb77ca9212d186fbd3fb46dc9",
                thresholds=dict(contrast=.003,correlation=.96,width_m=4),scenarios=s.SHIFTS)
    f.save(records.PROTOCOLS/"E032.json",f.encode(config))
    return summary


def inputs():
    paths=[records.PROTOCOLS/"E032.json",PROTOCOL,HERE/"receipt.json",Path(__file__).resolve(),
           ROOT/"05_算法代码/src/lunargs/records.py",MOON/"primary_gate/intervals.csv",
           MOON/"repeat_geometry/nominal.csv",MOON/"next_orbit/inputs.csv",
           MOON/"reiner_orbit/runtime.py",*(entry(SOURCE,k) for k in WINDOWS)]
    for name in ("primary_pilot","primary_reader","primary_screen","repeat_projection",
                 "repeat_geometry"):
        paths.extend(sorted((MOON/name).glob("*.py")))
    paths.extend(MOON/"repeat_geometry"/f for f in ("sources.json","labels.json","kernels.json"))
    return {p.relative_to(ROOT).as_posix():records.digest(p) for p in paths}


def replay(cfg,target):
    require(cfg["roles"]=={"evaluation":list(PIDS)} and cfg["split"]=="development_screen" and
            cfg["independent"] is False and cfg["thresholds"]==dict(contrast=.003,correlation=.96,width_m=4)
            and enc(cfg["scenarios"])==enc(s.SHIFTS),"task")
    target=Path(target).resolve()
    require(target.is_relative_to(ROOT/"local") and target!=ROOT/"local" and
            all(not target.is_relative_to(ROOT/"local"/p) for p in ("thesis","worktrees","external")),
            "local scratch")
    target.mkdir(parents=True,exist_ok=True)
    require(all(p.name in ("manifest.json","summary.json","trials.csv") and p.is_file()
                and not p.is_symlink() and p.stat().st_nlink==1 for p in target.iterdir()),"scratch contents")
    frozen=inputs()
    rows,stats=aggregate(records.read_json(HERE/"receipt.json"),
                         [records.read_json(entry(SOURCE,k)) for k in WINDOWS])
    require(inputs()==frozen,"score inputs changed")
    records.write_result(cfg,rows,stats,target,["records.py"],
            extra={"replay":"offline rescore of condensed curves","split":"development_screen"})
    manifest=records.read_json(target/"manifest.json")
    manifest["inputs"]=frozen
    if manifest["revision"]:
        manifest["dirty_inputs"]=bool(records.git("status","--porcelain","--",*frozen.keys()))
    if (DATA/"manifest.json").is_file():
        original=records.verify_record(DATA)
        require(original["inputs"]==frozen and original["run"]==manifest["run"],"input set")
        require(original["outputs"]==manifest["outputs"],"byte-level scores changed")
    records.write_json(target/"manifest.json",manifest)
    return rows,stats
