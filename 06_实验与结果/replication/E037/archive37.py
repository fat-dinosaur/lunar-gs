"""Verify E037 by decoding the frozen winners and rebuilding grouped scores."""
from pathlib import Path
import sys
from statistics import mean
import csv
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/"05_算法代码/shape_truth"
sys.path[:0]=[str(ROOT/"05_算法代码/src"),str(SRC)]
from lunargs import records as rec
import evaluate as e
from evaluate import COMPARE, TERRAINS, MODES, FAMILIES, WIDTHS
DATA=rec.RECORDS/"E037"
COUNTS=("n","estimated","valid","strict_win","gains","agree","counter","mixed","scored_counter",
        "witness_counter","both_witness_counter","shape_counter","shape_agree")
FLOATS=("ds","valid_ds","wrong_max","d_relative","d_shape","d_anchors","d_bias","d_tilt")


def require(ok,s):
    if not ok:
        raise ValueError(s)


def config():
    return dict(id="E037",kind="simulation",split="synthetic_shape_pressure",
                registration="a4137771bbc00e20d00e7e3d1d8f8d4315b04b3a",
                roles={"evaluation":[f"texture-{37001+i}" for i in range(15)]},
                unit="texture pack shared across widths, shapes and stressors",
                transforms=8,widths_m=list(WIDTHS),terrains=list(TERRAINS),modes=list(MODES),
                models=list(FAMILIES),contrasts=list(COMPARE),
                ds_min=1e-6,deterioration_m=.01,points=4096,per_layer=15,
                tolerance_sensitivity=1e-9)


def inputs():
    files=[rec.PROTOCOLS/"E037.json", Path(__file__).resolve(), Path(rec.__file__).resolve(),
        *(SRC/f for f in ("camera.py","forward.py","inverse.py","evaluate.py","run.py",
        "PLAN.md","predictions.csv","summary.json","layers.csv","models.csv","counterexamples.json"))]
    return {p.relative_to(ROOT).as_posix():rec.digest(p) for p in files}


def check(ref,values):
    for k in COUNTS:
        require(int(ref[k])==values[k],k)
    for k in FLOATS:
        if values[k] is None:
            require(ref[k] in ("",None),k)
        else:
            require(math.isclose(float(ref[k]),values[k],abs_tol=1e-9,rel_tol=1e-8),k)


def assemble():
    table=rec.read_json(SRC/"summary.json")
    cases=e.all_cases()
    require(len(cases)==1800,"worlds")
    with (SRC/"layers.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==480,"layer count")
    found=set()
    out=dict(split=config()["split"],cases=len(cases),packs=15,layers=len(rows),
             methods=len(FAMILIES),predictions=len(cases)*len(FAMILIES))
    for w in WIDTHS:
        batch=[p for p in cases if p["F"]["width"]==w]
        sub=out[f"w{w}"]={}
        for contrast in COMPARE:
            metrics=[e.difference(p,contrast) for p in batch]
            recorded=table[str(w)][contrast]
            check(recorded,e.compare(metrics))
            counts={k:recorded[k] for k in (*COUNTS,*FLOATS,"passes","both_pass")}
            counts["by_mode"]={}
            for mode in MODES:
                tests=[v for v,p in zip(metrics,batch,strict=True) if p["F"]["condition"]==mode]
                require(len(tests)==180,"by mode")
                stats=e.compare(tests)
                counts["by_mode"][mode]={k:stats[k] for k in COUNTS}
            selected=[r for r in rows if int(r["width"])==w and r["comparison"]==contrast]
            require(len(selected)==60,"strata")
            for r in selected:
                key=(w,contrast,r["terrain"],r["condition"])
                require(key not in found,"duplicate stratum")
                found.add(key)
                group=[v for v,p in zip(metrics,batch,strict=True)
                       if (p["F"]["terrain"],p["F"]["condition"])==key[2:]]
                require(len(group)==15,"stratum size")
                values=e.compare(group)
                check(r,values)
                require(values["score_pass"]==int(r["score_pass"]), "predictive check")
                # Extra diagnostic only. A common height shift should contribute zero.
                err=[g["relative"] for g in group if "relative" in g]
                robust=len(err)==15 and mean(err)<-1e-9 and sum(x<-1e-9 for x in err)>=9
                r["terrain_stress"]=int(robust)
                r["wins_stress"]=sum(x<-1e-9 for x in err)
            require(sum(int(r["score_pass"]) for r in selected)==counts["passes"] and
                    sum(int(r["score_pass"])*int(r["terrain_pass"]) for r in selected)==counts["both_pass"],
                    "reported layer passes")
            counts["both_stress"]=sum(r["terrain_stress"]*int(r["score_pass"]) for r in selected)
            counts["terrain_changed"]=sum(r["terrain_stress"]!=int(r["terrain_pass"]) for r in selected)
            sub[contrast]=counts
    require(len(found)==480,"incomplete")
    return rows,out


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
                     extra={"replay":"E037 grouped estimates from fixed coefficients, no re-render","split":cfg["split"]})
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
