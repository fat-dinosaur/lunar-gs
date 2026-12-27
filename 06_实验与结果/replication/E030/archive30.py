"""E030 offline audit from committed predictions; no optical inputs or solvers."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
ALG=ROOT/"05_算法代码"
sys.path[:0]=[str(ALG/"src"),str(ALG),str(HERE.parent)]
import tabular
from shape_gate import gate as G
from shape_gate.gate import need,digest
from lunargs import records
DATA=records.RECORDS/"E030"
SEEDS=HERE/"seeds.lock.json"
PRED=HERE/"predictions.lock.json"
DRAW=HERE/"draw.json"
TABLES=HERE/"tables"


def texture(s,pilot=False):
    # PCG64 SeedSequence [30, pilot, four little-endian seed words, 4].
    return "texture-"+str(30+(int(pilot)<<32)+(s<<64)+(4<<192))


def roles(seeds):
    # Source inventory is unique. Keep counts and order of all draws separately.
    ids=[texture(s) for s in seeds]
    control=list(dict.fromkeys(ids[:G.CAL]))
    evaluation=list(dict.fromkeys(ids[G.CAL:]))
    need(not set(control).intersection(evaluation),"same input in two roles: disclose before indexing")
    return {"development":[texture(i,True) for i in range(8)],
            "control":control,"evaluation":evaluation}


def locks():
    s,p=map(records.read_json,(SEEDS,PRED))
    need(s["id"]==p["id"]=="E030" and p["pilot"] is False,"experiment")
    need(s["calibration"]==G.CAL and s["evaluation"]==G.TEST and
         p["rows"]==16*G.CAL+56*G.TEST,"counts")
    need(digest(SEEDS.read_bytes())==p["run"] and digest(DRAW.read_bytes())==s["sha256"],
         "lock chain")
    draw=records.read_json(DRAW)
    need(draw["revision"]==s["revision"] and len(draw["seeds"])==G.CAL+G.TEST and
         all(type(z) is int and 0<=z<2**128 for z in draw["seeds"]),"seed ledger")
    for name,b in s["inputs"].items():
        path=(ROOT/name).resolve()
        need(path.is_relative_to(ROOT) and digest(path.read_bytes().replace(b"\r\n",b"\n"))==b,
             "frozen input changed "+name)
    return s,p,draw["seeds"]


def approved(p):
    return {k+".csv":p[z+"_sha256"] for k,z in
            (("predictions","predictions"),("truth","sidecar"),
             ("maxima","calibration_maxima"),("cost","cost"))}


def checktables(p):
    table=tabular.restore(TABLES,approved(p))
    rows=G.csv_rows(table["predictions.csv"])
    truth=G.csv_rows(table["truth.csv"])
    costs=G.csv_rows(table["cost.csv"])
    need(len(costs)==G.CAL+G.TEST and all(list(row)==["group","seconds"] and
         int(row["group"])==g and 0<float(row["seconds"])<1e8 for g,row in enumerate(costs)),"cost")
    groups,summary,details,m=G.score(rows,truth,p["thresholds"])
    need(G.csv_bytes([dict(group=i,**r) for i,r in enumerate(m)])==table["maxima.csv"],"maxima")
    return groups,summary,details


def inputs(s):
    paths=[SEEDS,PRED,DRAW,HERE/"details.csv",Path(__file__).resolve(),HERE.parent/"tabular.py",
           records.PROTOCOLS/"E030.json",ALG/"src/lunargs/records.py",*sorted(TABLES.iterdir()),
           *(ROOT/n for n in s["inputs"])]
    return {p.relative_to(ROOT).as_posix():records.digest(p) for p in paths}


def score(cfg):
    s,p,seeds=locks()
    need(cfg["split"]=="evaluation" and cfg["groups"]==G.TEST and cfg["calibration"]==G.CAL
         and cfg["roles"]==roles(seeds) and cfg["registration"]==registration(s),"data roles")
    groups,summary,details=checktables(p)
    need(G.csv_bytes(details)==(HERE/"details.csv").read_bytes(),"secondary diagnostics")
    return groups,summary


def registration(s):
    return dict(frozen_revision=s["revision"],draw_digest=records.digest(SEEDS),
                prediction_digest=records.digest(PRED))


def index(source):
    """One-time, explicit export of disclosed simulation data only."""
    need(source.resolve()==ROOT/"local/rehearsal/E030/locked","source")
    s,p,seeds=locks()
    tabular.release(source,TABLES,approved(p))
    groups,summary,details=checktables(p)
    need(G.csv_bytes(groups)==(source/"groups.csv").read_bytes() and
         G.json_bytes(summary)==(source/"summary.json").read_bytes() and
         G.csv_bytes(details)==(source/"details.csv").read_bytes(),"original results")
    tabular.put(HERE/"details.csv",G.csv_bytes(details))
    cfg=dict(id="E030",kind="simulation",split="evaluation",groups=G.TEST,calibration=G.CAL,
             record_type="post-run index of a prospectively locked grouped simulation",
             unit="one independent seed draw; paired conditions are not independent groups",
             roles=roles(seeds),registration=registration(s),
             axes=dict(world=list(G.WORLD),law=list(G.LAW),second_sun_rotation_deg=[0,85]),
             primary=G.PRIMARY,reference=G.REF,primary_classes=list(G.PRIMARY_CLASSES))
    tabular.put(records.PROTOCOLS/"E030.json",G.json_bytes(cfg))
    return len(score(records.config("E030"))[0])


def replay(cfg,target):
    target=Path(target).resolve()
    need(target.is_relative_to(ROOT/"local") and target!=ROOT/"local" and
         all(not target.is_relative_to(ROOT/"local"/p) for p in ("thesis","worktrees","external")),
         "local scratch")
    target.mkdir(parents=True,exist_ok=True)
    need(all(p.name in ("manifest.json","summary.json","trials.csv") and p.is_file()
             and not p.is_symlink() and p.stat().st_nlink==1 for p in target.iterdir()),"scratch contents")
    s,p,_=locks()
    frozen=inputs(s)
    rows,stats=score(cfg)
    need(inputs(s)==frozen,"score inputs changed")
    records.write_result(cfg,rows,stats,target,["records.py"],
            extra=dict(replay="offline grouped rescore",split="evaluation",groups=G.TEST,
                       calibration=G.CAL,formal_prediction_sha256=p["predictions_sha256"]))
    manifest=records.read_json(target/"manifest.json")
    manifest["inputs"]=frozen
    if manifest["revision"]:
        manifest["dirty_inputs"]=bool(records.git("status","--porcelain","--",*frozen.keys()))
    if (DATA/"manifest.json").is_file():
        original=records.verify_record(DATA)
        need(original["inputs"]==frozen and original["run"]==manifest["run"],"input set")
        need(original["outputs"]==manifest["outputs"],"byte-level scores changed")
    records.write_json(target/"manifest.json",manifest)
    return rows,stats
