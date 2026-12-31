"""E076 aggregate replay. Stdlib only. Uses no camera files, private paths or training code."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT/"06_实验与结果"
REV = EXP/"reviews"
HOME = EXP/"records/E076"
R = REV/"R378"
ARMS = ("keep", "volume", "window", "plane", "thin", "sheet", "image", "repeat")
TEST = ("volume", "repeat")
VS = tuple(a for a in ARMS if a not in TEST)
STAGES = ("init", "final")
BANDS = ("pooled", "480", "672")
METHODS = tuple(a+"_"+t for a in ARMS for t in STAGES)+("base", "legacy")
DIRS = ("h_x4", "h_y4", "h_x1", "h_y1", "h_diag1", "h_anti1")
PRIMARY = ("tt", "main", "fine", "edge_fine", "relief")
EXTRA = ("middle", "coarse", "outside", "q", "q_s", "edge_tt", "edge_main", "edge_outside")
GROUPS = PRIMARY + EXTRA + DIRS
PAIRS = (tuple((a+"_"+s,b+"_"+s) for s in STAGES for a in TEST for b in VS)
         + tuple((a+"_final",a+"_init") for a in ARMS)
         + tuple((a+"_final",b+"_final") for a,b in
                 (("repeat","volume"),("image","volume"),("plane","keep"),("thin","keep")))
         + (("keep_init","base"),("volume_init","base")))
ID = ("kind","method","band","scope","part")
EPS = 1.e-8


def need(ok, label):
    if not ok:
        raise ValueError(label)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def doc(p):
    return json.loads(p.read_bytes())


def binary(obj):
    return (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n").encode()


def table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out,[*ID,*sorted(set().union(*(r.keys() for r in rows))-set(ID))],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def parse(data):
    def value(x):
        v = float(x) if any(i in x for i in ".eE") else int(x)
        need(math.isfinite(v),"finite statistic")
        return v
    return [{k:v if k in ID else value(v) for k,v in r.items() if v!=""}
            for r in csv.DictReader(io.StringIO(data.decode()))]


def gain(a,b,field="complete_mae_mm"):
    x,y = a.get(field),b.get(field)
    return None if x is None or y is None else y-x


def verdict(a,b,p):
    """A positive gain favours a. Counts are exact. A missing complete mean never passes."""
    gates, gains = {}, {}
    for k in ("fine","edge_fine"):
        v = gains[k] = gain(a[k], b[k])
        gates[k] = v is not None and v > EPS
    v = gains["relief"] = gain(a["relief"], b["relief"], "capped_mm")
    gates["relief"] = v is not None and v >= -EPS
    for k in ("main","tt"):
        x,y = a[k],b[k]
        gates[k+"_complete"] = x["answered"]==y["answered"]==x["n"]==y["n"]>0
        for name,metric in (("raw","complete_mae_mm"), ("cap","capped_mm")):
            key = k+"_"+name
            v = gains[key] = gain(x,y,metric)
            gates[key] = v is not None and v >= -EPS
        gates[k+"_bad"] = x["gt1_answered"] <= y["gt1_answered"]
        gates[k+"_new"] = p[k]["introduced_gt1m"]+p[k]["new_gt1m"] == 0
    gates["fine_hits"] = a["fine"]["fine_hits"] >= b["fine"]["fine_hits"]
    return dict(passed=all(gates.values()), gains_mm=gains, failed=[k for k,v in gates.items() if not v])


def drift_rule(two, drift):
    same = two[0]["passed"]==two[1]["passed"]
    beyond = {k:all(e is not None and drift[k] is not None and e-drift[k]>EPS
                    for e in (v["gains_mm"][k] for v in two)) for k in ("fine","edge_fine")}
    return dict(same_decision=same, beyond_both=beyond,
                stable=same and two[0]["passed"] and all(beyond.values()))


def select(row, fields):
    return {k:row.get(k) for k in fields.split()}


def summary(rows, audit):
    ix={tuple(r[k] for k in ID):r for r in rows}
    need(len(ix)==len(rows),"duplicate row")
    def get(a,scope,band="pooled",kind="score",part="all"):
        return ix[kind,a,band,scope,part]
    specs = {("score",a,band,k,"all") for a in METHODS for band in BANDS for k in GROUPS}
    specs |= {("half",a,band,k,"all") for a in METHODS if a!="legacy" for band in BANDS for k in PRIMARY}
    specs |= {("score","flat",band,k,"all") for band in BANDS for k in ("relief",*DIRS)}
    specs |= {("pair",a,band,k,b) for a,b in PAIRS for band in BANDS for k in PRIMARY}
    specs |= {("pair",a,"pooled",k,b) for a,b in PAIRS for k in DIRS}
    specs |= {("pair",a,band,"relief","flat") for a in METHODS for band in BANDS}
    need(set(ix)==specs,"unexpected row domain")
    for (kind,a,band,k,b),r in ix.items():
        n=r["n"]
        need(n>=0,"negative support")
        if not n:
            need(k in EXTRA and kind=="score" and r["missing"]==r["answered"]==r["fail"]==0
                 and "complete_mae_mm" not in r and "capped_mm" not in r,"empty stratum")
            continue
        if kind=="pair":
            x,y=get(a,k,band),get(b,k,band)
            need(x["n"]==n==y["n"] and r["both"]+r["added"]==x["answered"] and
                 r["both"]+r["lost"]==y["answered"] and r["neither"]+r["added"]+r["lost"]+r["both"]==n,
                 "paired support")
            need(r["better"]+r["worse"]+r["tie"]==r["both"] and
                 abs(r["gain_mm"]-gain(x,y,"capped_mm"))<=EPS and
                 abs(r["gain_mm"]-r["paired_gain_mm"]-r["added_gain_mm"]-r["lost_gain_mm"])<=EPS,
                 "paired loss")
            need(x["gt1_answered"]-y["gt1_answered"] == r["introduced_gt1m"]+r["new_gt1m"]
                 -r["fixed_gt1m"]-r["lost_gt1m"],"over-metre movement")
            if x["answered"]==y["answered"]==n:
                need(abs(gain(x,y)-r["raw_shared_gain_mm"])<=EPS,"full and paired")
        else:
            need(n==get("keep_init",k,band)["n"] and 0<=r["gt1_answered"]<=r["answered"]<=n
                 and n==r["answered"]+r["missing"] and r["fail"]==r["missing"]+r["gt1_answered"]
                 and ("complete_mae_mm" in r)==(r["missing"]==0)
                 and 0<=r["capped_mm"]<=1000+EPS,"loss accounting")
            if kind=="half":
                need(r["answered"]<=get(a,k,band)["answered"],"half support")
            if band=="pooled":
                sub = [get(a,k,t,kind) for t in BANDS[1:]]
                need(all(sum(s[j] for s in sub)==r[j] for j in ("n","answered","fail")) and
                     abs(sum(s.get("capped_mm",0.)*s["n"] for s in sub)/n-r["capped_mm"])<=EPS,"band pooling")
            if kind=="score" and k=="relief":
                parts=[get(a,i,band) for i in DIRS]
                need(all(sum(s[j] for s in parts)==r[j] for j in ("n","answered","fail")) and
                     abs(sum(s["capped_mm"]*s["n"] for s in parts)/n-r["capped_mm"])<=EPS,
                     "direction pooling")
    need(tuple(get("keep_init",k)["n"] for k in PRIMARY)==(99156,75660,50703,47778,570604),
         "fixed masks")
    def group(a):
        return {k:get(a,k) for k in PRIMARY}
    def decision(a,b):
        return verdict(group(a), group(b), {k:get(a,k,kind="pair",part=b) for k in PRIMARY})
    def metrics(r):
        return select(r, "n answered missing gt1_answered fail fine_hits capped_mm complete_mae_mm "
                         "conditional_mae_mm max_mm")
    cases={a:{k:metrics(get(a,k)) for k in PRIMARY} for a in METHODS}
    comparisons={a+"_vs_"+b:decision(a,b) for a,b in PAIRS}
    drift={}
    for k in ("fine","edge_fine"):
        x=gain(get("volume_final",k),get("repeat_final",k))
        drift[k]=None if x is None else abs(x)
    stable={b:drift_rule([comparisons[a+"_final_vs_"+b+"_final"] for a in TEST],drift) for b in VS}
    need(audit["lock"]==digest(HOME/"predictions.json"),"receipt lock")
    act=audit["action"]
    signal=doc(HOME/"predictions.json")["action"]
    need(signal["moved"]==act["moved"] and signal["n"]==audit["n"] and
         (signal["keep"]["above_0_1_mm"]>0)==act["changed_left"], "action closure")
    need(act["moved"]==audit["arms"]["volume"]["moved"] and
         act["at_least_one_percent"]==(100*act["moved"]>=audit["n"]), "action")
    need(["volume","image"] in audit["same_init"] and ["volume","repeat"] in audit["same_init"],
         "intervention identity")
    return dict(id="E076", split="development", variant=audit["variant"], cases=cases,
                comparisons=comparisons, drift_mm=drift, stability=stable,
                action={**act,"n":audit["n"],"passed":act["at_least_one_percent"] and act["changed_left"],
                        "left_vs_keep":select(signal["keep"],"both above_0_1_mm"),
                        "left_vs_base":select(signal["original"],"both above_0_1_mm")},
                volume_specific=False if audit["image_equivalent"] else None, same_init=audit["same_init"],
                flat=metrics(get("flat","relief")), bound_m=None)


def replay(target):
    meta=doc(HOME/"manifest.json")
    need(meta["id"]=="E076" and set(meta["outputs"])=={"trials.csv","summary.json"},"record")
    for base,key in ((ROOT,"inputs"),(HOME,"outputs")):
        for k,h in meta[key].items():
            p=base/k
            need(not Path(k).is_absolute() and ".." not in Path(k).parts and "local" not in Path(k).parts
                 and p.resolve()==p and digest(p)==h,"changed "+k)
    blob=(HOME/"trials.csv").read_bytes()
    rows=parse(blob)
    need(len(rows)==meta["rows"],"row count")
    decision=binary(summary(rows,doc(R/"preflight.json")))
    need(decision==(HOME/"summary.json").read_bytes(),"replay mismatch")
    target.mkdir(parents=True,exist_ok=False)
    for name,data in (("trials.csv",blob),("summary.json",decision)):
        with (target/name).open("xb") as f:
            f.write(data)


def archive(rows):
    """Only used by the sealed, local evaluator after its no-reference checks."""
    targets=[HOME/k for k in ("trials.csv","summary.json","manifest.json")]
    need(not any(p.exists() for p in targets),"existing output")
    data=table(rows)
    out=binary(summary(parse(data),doc(R/"preflight.json")))
    sources=doc(HOME/"predictions.json")["config"]["code"].copy()
    paths=[Path(__file__).resolve(),HOME/"predictions.json", EXP/"records/E073/trials.csv",
           EXP/"records/E073/manifest.json",REV/"R359/score359.py",REV/"R333/score333.py",
           REV/"R333/geometry333.py"]
    paths.extend(REV/"R278"/k for k in ("reader1.json","reader2.json","terrain278.py"))
    paths.extend(REV/"R374"/k for k in ("cpu.json","probe.json","ready.json","audit.py","audit.json"))
    paths.extend(R/k for k in ("PLAN.md","check378.py","preflight.json","score378.py","test378.py"))
    for p in paths:
        sources[p.relative_to(ROOT).as_posix()]=digest(p)
    need(all(digest(ROOT/k)==h for k,h in sources.items()),"changed source")
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT).decode().strip()
    need(not git("status","--porcelain","--",*sources),"uncommitted input")
    meta=dict(schema=1,id="E076",kind="observation",revision=git("rev-parse","HEAD"),
              dirty_inputs=False,inputs=sources,rows=len(rows), run=dict(split="development",
              registration="28ea72a5",implementation="3b93b351",frozen="232e0bd9",
              assessment="R359/R378",scope="T11_A_30"),outputs={
              name:hashlib.sha256(x).hexdigest() for name,x in (("trials.csv",data),("summary.json",out))})
    for p,blob in zip(targets,(data,out,binary(meta)),strict=True):
        with p.open("xb") as fp:
            fp.write(blob)


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1]!="replay":
        raise SystemExit("archive76.py replay NEW_DIR")
    replay(Path(sys.argv[2]))
    print("E076 public table replay OK")
