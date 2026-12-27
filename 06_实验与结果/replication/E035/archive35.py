"""E035: verify recorded independent counts and recompute the analytic checks."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/"05_算法代码/src"), str(HERE)]
from lunargs import records as rec
import audit
from audit import require, CASES, CUTS, FAMILIES, K_GRID, N

DATA = rec.RECORDS/"E035"


def config():
    return dict(id="E035",kind="simulation", split="gaussian_unit_contrasts",
                registration="4894f6045f7bb7bb845e4ccd00a52540cdc7bcf5",
                roles={"evaluation":["texture-20261227"]},stream="PCG64(20261227,35,case,role)",
                unit="one independent vector within case, reused over cutoffs",
                cases=list(CASES),cuts=list(CUTS),n=N,tolerance=audit.TOL,
                families=list(FAMILIES),k=list(K_GRID),rank_replicates=20)


def inputs():
    names = ("PLAN.md","summary.json","finite.csv","hits.csv","limits.csv","ranks.csv",
             "schema.py","audit.py","reference.py","experiment.py","laws.py","run.py")
    files = [rec.PROTOCOLS/"E035.json", Path(__file__).resolve(), Path(rec.__file__).resolve(),
             *(HERE/n for n in names)]
    return {p.relative_to(ROOT).as_posix():rec.digest(p) for p in files}


def read(name):
    with (HERE/name).open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f))


def assemble():
    checked=audit.verify(HERE)
    rows=[]
    cases={}
    for item,count in zip(read("finite.csv"),read("hits.csv"),strict=True):
        require(all(item[k]==count[k] for k in ("case","cut")), "alignment")
        case=CASES[int(item["case"])-1]
        row=dict(**item,**{k:v for k,v in count.items() if k not in item},design=case)
        cases.setdefault(case,{})[item["cut"]]=dict(c=float(item["c"]),compressed=float(item["p_comp"]),
            simultaneous=float(item["p_all"]),attack_hits=int(count["attack"]),n=int(count["n"]))
        rows.append(row)
    require(len(rows)==96 and set(cases)==set(CASES), "finite rows")
    return rows,dict(split=config()["split"],independent_images=False,
                     check=checked,cases=cases)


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
                     extra={"replay":"finite and limiting reference integrals, stored vector counts","split":cfg["split"]})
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
