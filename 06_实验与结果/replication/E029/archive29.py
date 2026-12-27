"""Recompute E029 development scores from all frozen predictions, offline."""
import csv
from pathlib import Path
from statistics import fmean
import sys

ROOT=Path(__file__).resolve().parents[3]
CODE=ROOT/"05_算法代码"
sys.path[:0]=[str(CODE/"src"),str(CODE)]
from lunargs import records
from pit_inverse import compare as c

DATA=records.RECORDS/"E029"
ABL=CODE/"pit_ablation"/"predictions.csv"
ID="E029"
B_SHA="ebfa4d23231b0bf9af840fc6dcb829eacbf79671beff7ae06f46228aab17aec0"
TEXTURE_BASE=2**65+29


def score(cfg):
    c.need(cfg["split"]=="development" and cfg["groups"]==8 and cfg["roles"]==
           {"evaluation":[f"texture-{TEXTURE_BASE+(i<<32)}" for i in range(8)]},"group keys")
    c.need(records.digest(DATA/"B.csv")==B_SHA,"frozen B changed")
    b=c.read_b()
    a=c.read_a()
    c.need(c.as_csv(c.summarise(b))==(DATA/"B_contrasts.csv").read_bytes(),"contrast table")
    paired=list(c.differences(b))
    base={(c.identity(r),r["method"]):float(r["depth"]) for r in a if r["variant"]=="base"}
    with ABL.open(encoding="utf-8",newline="") as f:
        ablation=list(csv.DictReader(f))
    c.need(len(ablation)==len(set(map(c.identity,ablation)))==192,"ablation")
    for r in ablation:
        for m in c.METHODS:
            c.need(abs(float(r[m+"_depth"])-base[c.identity(r),m])<1e-9,"ablated reference")
    import runpy
    truth=runpy.run_path(str(CODE/"pit_forward/model.py"))["truth"]
    out=[]
    for g in range(8):
        ma=[r for r in ablation if int(r["group"])==g]
        row={"group":g}
        for w in "PMF":
            cases=[r for r in ma if r["world"]==w]
            target=truth(g,w).depth
            c.need(len(cases)==8 and all(float(r["truth_m"])==target for r in cases),"truth")
            for m in ("splat","tangent","transport","height","ray_light"):
                row[w+"_"+m+"_mae_mm"]=1000*fmean(abs(float(r[m+"_depth"])-target) for r in cases)
        pb=[r for r in paired if int(r["group"])==g and r["ref"]=="zero"]
        for m in ("transport","negative","shift"):
            part=[r for r in pb if r["world"]=="P" and r["method"]==m]
            c.need(len(part)==16,"P comparisons")
            for f in ("mse","inside","outside"):
                row[m+"_"+f+"_gain_micro"]=1e6*fmean(r[f] for r in part)
            row[m+"_wins"]=sum(r["mse"]>c.TOL_M for r in part)
        flat=[r for r in pb if r["world"]!="P" and r["method"]=="transport"]
        c.need(len(flat)==32 and all(r["delta"]<=0 for r in flat),"flat comparisons")
        bad=[r for r in flat if r["mse"]>c.TOL_M and r["delta"]<-c.TOL_D]
        row["flat_bad"]=len(bad)
        row["flat_both_bad"]=sum(min(r["inside"],r["outside"])>c.TOL_M for r in bad)
        row["flat_clean_bad"]=sum(float(r["noise"])==0 for r in bad)
        row["flat_max_bad_mm"]=1000*max((-r["delta"] for r in bad),default=0)
        out.append(row)
    summary={"n":8,"split":"development","a_rows":len(a),"b_rows":len(b),
             "counterfactuals_included":True,"flat_pairs":256,"P_pairs":128}
    for k in out[0]:
        if k=="group":
            continue
        values=[r[k] for r in out]
        if k=="flat_max_bad_mm":
            summary[k]=max(values)
        elif k.startswith("flat_") or k.endswith("_wins"):
            summary[k]=sum(values)
        else:
            summary[k]=fmean(values)
            if k.endswith("_gain_micro"):
                summary[k+"_winning_groups"]=sum(x>1e6*c.TOL_M for x in values)
    return out,summary


def inputs(cfg):
    files=[Path(__file__).resolve(),CODE/"src/lunargs/records.py",ABL,
           records.PROTOCOLS/"E029.json",*(ROOT/f for f in cfg["registration"])]
    for folder in ("pit_forward","pit_inverse","pit_ablation"):
        files.extend(sorted((CODE/folder).glob("*.py")))
    files.extend(DATA/f for f in ("A.csv","A.json","B.csv","B.json","B_contrasts.csv"))
    return {p.relative_to(ROOT).as_posix():records.digest(p) for p in files}


def replay(cfg,target):
    target=Path(target).resolve()
    c.need(target.is_relative_to(ROOT/"local") and target!=ROOT/"local" and
           all(not target.is_relative_to(ROOT/"local"/p) for p in ("thesis","worktrees","external")),
           "local scratch")
    target.mkdir(parents=True,exist_ok=True)
    c.need(all(p.name in ("manifest.json","summary.json","trials.csv") and p.is_file()
               and not p.is_symlink() and p.stat().st_nlink==1 for p in target.iterdir()),"scratch contents")
    frozen=inputs(cfg)
    rows,stats=score(cfg)
    c.need(inputs(cfg)==frozen,"score inputs changed")
    records.write_result(cfg,rows,stats,target,["records.py"],
            extra={"replay":"offline paired table rescore","split":"development","groups":8})
    manifest=records.read_json(target/"manifest.json")
    manifest["inputs"]=frozen
    if manifest["revision"]:
        manifest["dirty_inputs"]=bool(records.git("status","--porcelain","--",*frozen.keys()))
    if (DATA/"manifest.json").is_file():
        original=records.verify_record(DATA)
        c.need(original["inputs"]==frozen and original["run"]==manifest["run"],"input set")
        c.need(original["outputs"]==manifest["outputs"],"byte-level scores changed")
    records.write_json(target/"manifest.json",manifest)
    return rows,stats
