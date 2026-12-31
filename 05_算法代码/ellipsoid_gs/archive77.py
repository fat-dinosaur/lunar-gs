"""E077. Replay the signed aggregate tables without local scans or a training backend."""
import hashlib
from pathlib import Path
import random
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import archive76 as prior
from archive76 import (BANDS, DIRS, EPS, EXP, EXTRA, GROUPS, ID, PRIMARY, REV, ROOT,
                       binary, digest, doc, gain, need, parse, select, table, verdict)

HOME = EXP/"records/E077"
R = REV/"R385"
FAMILIES = ("plane", "thin")
POLICIES = ("legacy", "local3", "stable", "joint")
INITIAL = ("keep", "volume", "window", *(a+"_"+p for a in FAMILIES for p in POLICIES))
CONTROLS = ("keepA", "keepB")
NEW = ("plane_joint", "plane_stable", "thin_joint", "thin_stable")
TRAIN = CONTROLS+NEW
BLOCKS = range(8)
DETAIL = ("fine", "edge_fine")
NS = dict(zip(PRIMARY, (99156, 75660, 50703, 47778, 570604), strict=True))


def block(i, role):
    return "b"+str(i)+"_"+role


def source(role):
    return "keep" if role in CONTROLS else role


METHODS = INITIAL+("base", "legacy")+tuple(block(i, x) for i in BLOCKS for x in TRAIN)
STATIC = tuple((fam+"_joint", b) for fam in FAMILIES for b in
               (fam+"_legacy", fam+"_stable", fam+"_local3", "keep", "volume", "window"))
STATIC += tuple((fam+"_"+a, fam+"_"+b) for fam in FAMILIES for a, b in
                (("stable", "legacy"), ("stable", "local3"), ("local3", "legacy")))
STATIC += (("keep", "base"), ("volume", "keep"), ("window", "keep"))
WITHIN = tuple((a, b) for a in NEW for b in CONTROLS)
WITHIN += tuple((f+"_joint", f+"_stable") for f in FAMILIES)+(("keepB", "keepA"),)
PAIRS = (STATIC + tuple((block(i, a), block(i, b)) for i in BLOCKS for a, b in WITHIN)
         + tuple((block(i, r), source(r)) for i in BLOCKS for r in TRAIN))


def dist(xs):
    return dict(median=median(xs), low=min(xs), high=max(xs)) if None not in xs else None


def delta_test(values, threshold):
    if None in values or threshold is None:
        return None, False
    smallest = min(values)
    return smallest, smallest > threshold+EPS


def repeat(decisions, metric):
    """All eight blocks against one or both controls, and the better control per metric."""
    drift = {}
    for k in DETAIL:
        ref = [metric(i, a, k) for i in BLOCKS for a in CONTROLS]
        values = [None if x is None or y is None else abs(x-y)
                  for x, y in zip(ref[::2], ref[1::2], strict=True)]
        drift[k] = dict(blocks=values, maximum=max(values) if None not in values else None,
                        range=dist(values))
    def assess(who, others):
        guards, gains, strict = {}, {}, {}
        for other in others:
            guards[other] = [i for i in BLOCKS if decisions(i, who, other)["passed"]]
        ok = {i for i in BLOCKS if all(i in v for v in guards.values())}
        for k in DETAIL:
            tests = [delta_test([decisions(i, who, b)["gains_mm"][k] for b in others],
                                drift[k]["maximum"]) for i in BLOCKS]
            xs = [x for x, _ in tests]
            gains[k] = dict(blocks=xs, range=dist(xs))
            strict[k] = [i for i, (_, yes) in enumerate(tests) if yes]
            ok.intersection_update(strict[k])
        return dict(protected=guards, gain_mm=gains, above_noise=strict,
                    accepted_blocks=sorted(ok), passed=len(ok)==8)
    return dict(drift_mm=drift, vs_keeps={r:assess(r, CONTROLS) for r in NEW},
                vs_stable={f:assess(f+"_joint", (f+"_stable",)) for f in FAMILIES})


def keyset():
    ix = {("score", a, band, k, "all") for a in METHODS for band in BANDS for k in GROUPS}
    ix |= {("half", a, band, k, "all") for a in METHODS if a != "legacy"
           for band in BANDS for k in PRIMARY}
    ix |= {("score", "flat", band, k, "all") for band in BANDS for k in ("relief", *DIRS)}
    ix |= {("pair", a, band, k, b) for a, b in PAIRS for band in BANDS for k in PRIMARY}
    ix |= {("pair", a, "pooled", k, b) for a, b in PAIRS for k in DIRS}
    ix |= {("pair", a, band, "relief", "flat") for a in METHODS for band in BANDS}
    return ix


def validate(rows):
    ix = {tuple(r[k] for k in ID):r for r in rows}
    need(len(ix)==len(rows) and set(ix)==keyset(), "missing/duplicate row")
    def get(a, k, band="pooled", kind="score", part="all"):
        return ix[kind, a, band, k, part]
    for (kind, a, band, k, b), r in ix.items():
        n = r["n"]
        need(n==get("keep", k, band)["n"] and n >= 0, "fixed support")
        if n == 0:
            need(k in EXTRA and kind=="score" and r["missing"]==r["answered"]==r["fail"]==0
                 and "complete_mae_mm" not in r and "capped_mm" not in r, "empty")
            continue
        if kind=="pair":
            x, y = get(a, k, band), get(b, k, band)
            need(n==x["n"]==y["n"] and r["both"]+r["added"]==x["answered"]
                 and r["both"]+r["lost"]==y["answered"]
                 and sum(r[j] for j in ("neither","lost","added","both"))==n
                 and r["better"]+r["worse"]+r["tie"]==r["both"], "support cells")
            need(abs(r["gain_mm"]-gain(x,y,"capped_mm")) <= EPS
                 and abs(r["gain_mm"]-r["paired_gain_mm"]-r["added_gain_mm"]-r["lost_gain_mm"]) <= EPS,
                 "cost closure")
            need(x["gt1_answered"]-y["gt1_answered"] == r["introduced_gt1m"]+r["new_gt1m"]
                 -r["fixed_gt1m"]-r["lost_gt1m"], "over metre")
            if r["both"]==n:
                need(abs(gain(x,y)-r["raw_shared_gain_mm"]) <= EPS, "complete")
            if k=="edge_fine":
                need(0<=r["both_better_harm"]<=r["edge_reversal_exact"]<=r["edge_reversal"]
                     <=min(r["worse"], r["points_not_worse"]), "reversal")
            if band=="pooled" and k in PRIMARY:
                sub = [get(a,k,t,"pair",b) for t in BANDS[1:]]
                for j in ("both","added","lost","neither","better","worse","tie","introduced_gt1m",
                          "new_gt1m","edge_reversal","both_better_harm","points_not_worse"):
                    if j in r:
                        need(r[j]==sum(v[j] for v in sub), "pair pooling "+j)
            continue
        need(0 <= r["gt1_answered"] <= r["answered"] <= n and n==r["answered"]+r["missing"]
             and r["fail"]==r["missing"]+r["gt1_answered"]
             and ("complete_mae_mm" in r)==(r["missing"]==0)
             and 0 <= r["capped_mm"] <= 1000+EPS, "accounting")
        if kind=="half":
            need(r["answered"] <= get(a,k,band)["answered"], "stress")
        pooling = []
        if band=="pooled":
            pooling.append([get(a,k,t,kind) for t in BANDS[1:]])
        if k=="relief" and kind=="score":
            pooling.append([get(a,j,band) for j in DIRS])
        for part in pooling:
            need(all(sum(s[j] for s in part)==r[j] for j in ("n","answered","fail","gt1_answered"))
                 and abs(sum(s.get("capped_mm",0)*s["n"] for s in part)/n-r["capped_mm"]) <= EPS,
                 "pooling")
    need(all(get("keep", k)["n"]==v for k,v in NS.items()), "E077 denominators")
    return get


def action(material, execution):
    lock = doc(HOME/"predictions.json")
    need(execution["seal"]==material["seal"]==digest(HOME/"predictions.json")
         and execution["action"]==lock["action"] and execution["equivalent"]==lock["equivalent"]
         and execution["mapping"]==lock["mapping"], "action chain")
    need(execution["physical_runs"]==48 and set(execution["first"])==set(INITIAL)
         and all(k==execution["mapping"][k] for k in TRAIN), "this release has six executions")
    for i in BLOCKS:
        runs = list(TRAIN)
        random.Random(77100+i).shuffle(runs)
        need(runs==execution["orders"][i]==lock["orders"][i]
             and [execution["runs"][block(i, x)]["position"] for x in runs]==list(range(1,7)), "order")
    details = {}
    for fam in FAMILIES:
        selected = material["arms"][fam]
        j, s = fam+"_joint", fam+"_stable"
        result = selected["results"]
        moved = result["joint"]["moved"]
        first = execution["first"][j]
        valid = all(first[state]["moved_bad"]==0 and first[state]["moved"]==moved
                    for state in ("export","reload"))
        unique = execution["equivalent"][j]!=execution["equivalent"][s]
        more = moved>result["stable"]["moved"]
        need((unique and more)==lock["action"]["selection"][fam]
             and moved==result["stable"]["moved"]+selected["added"]-selected["removed"],
             "selection")
        details[fam] = dict(moved=moved, visible=valid, additional=more and unique,
                             vs_local3=execution["equivalent"][j]!=execution["equivalent"][fam+"_local3"],
                             left_changed=first["L"]["relative_keep"]["changed"])
    x = details["plane"]
    need(lock["action"]["plane100"]==(x["moved"]>=100)
         and lock["action"]["changed"]==x["left_changed"], "plane action")
    return dict(**details, passed=x["moved"]>=100 and x["visible"] and x["left_changed"]>0)


def summary(rows, material, execution):
    get = validate(rows)
    act = action(material, execution)
    eq = execution["equivalent"]
    for a,b in eq.items():
        for t in BANDS:
            for k in GROUPS:
                need({**get(a,k,t),"method":b}==get(b,k,t), "same start")
    def group(a):
        return {k:get(a,k) for k in PRIMARY}
    def compare(a,b):
        p = {k:get(a,k,"pooled","pair",b) for k in PRIMARY}
        v = verdict(group(a), group(b), p)
        v["edge"] = select(p["edge_fine"], "points_not_worse edge_reversal edge_reversal_exact both_better_harm")
        return v
    checks = {a+"_vs_"+b:compare(a,b) for a,b in PAIRS}
    def results(i, role, opponent):
        return checks[block(i,role)+"_vs_"+block(i,opponent)]
    repeated = repeat(results, lambda i,role,k:get(block(i,role),k).get("complete_mae_mm"))
    def extract(a):
        return {k:select(get(a,k), "n answered missing gt1_answered fail fine_hits capped_mm "
                         "complete_mae_mm conditional_mae_mm") for k in PRIMARY}
    ranges = {role:{k:{f:dist([get(block(i,role),k).get(f) for i in BLOCKS])
                       for f in ("complete_mae_mm","capped_mm","gt1_answered","missing")}
                    for k in PRIMARY} for role in TRAIN}
    for role in TRAIN:
        ranges[role]["visibility"] = {
            k:dist([execution["runs"][block(i,role)]["reload"][k] for i in BLOCKS])
            for k in ("lost","lost_all","lost_l","lost_r","lost_lr","moved_bad")}
    contrasts = {}
    for a,b in WITHIN:
        raw = [results(i,a,b) for i in BLOCKS]
        contrasts[a+"_vs_"+b] = dict(
            pass_blocks=[i for i in BLOCKS if raw[i]["passed"]],
            gains_mm={k:dist([v["gains_mm"][k] for v in raw]) for k in raw[0]["gains_mm"]},
            reversal=dist([v["edge"]["edge_reversal"] for v in raw]))
    conclusions = {}
    for fam in FAMILIES:
        j = fam+"_joint"
        conclusions[fam] = dict(
            initial={b:checks[j+"_vs_"+b]["passed"] for a,b in STATIC if a==j},
            trained_vs_keeps=repeated["vs_keeps"][j]["passed"],
            trained_vs_stable=repeated["vs_stable"][fam]["passed"],
            distinct_from_stable=act[fam]["additional"])
    return dict(id="E077", split="development", scene="T11_A_30", bound_m=None,
                n=13580, denominators=NS, equivalent=eq, mapping=execution["mapping"],
                action=act, cases={a:extract(a) for a in METHODS},
                flat_mm=get("flat","relief")["complete_mae_mm"], comparisons=checks,
                **repeated, ranges=ranges, contrasts=contrasts, decisions=conclusions)


SHEETS = (*BANDS, "directions")


def sheet(r):
    return "directions" if r["kind"]=="pair" and r["scope"] in DIRS else r["band"]


def sheets(rows):
    return {s:table([r for r in rows if sheet(r)==s]) for s in SHEETS}


def assemble():
    rows = []
    for s in SHEETS:
        part = parse((R/("raw_"+s+".csv")).read_bytes())
        need(all(sheet(r)==s for r in part), "sheet")
        rows.extend(part)
    decision = summary(rows,doc(R/"material.json"),doc(R/"execution.json"))
    main = [r for r in rows if r["band"]=="pooled" and r["scope"] in PRIMARY]
    return dict([("trials.csv",table(main)),("summary.json",binary(decision))]), len(main)


def source_list():
    sources = doc(HOME/"predictions.json")["config"]["code"].copy()
    paths = [Path(__file__).resolve(), Path(prior.__file__).resolve(), HOME/"predictions.json",
             EXP/"protocols/E077.json", EXP/"protocols/E077_遮挡冲突.md",
             EXP/"protocols/E076_完整场重定位.md", REV/"R359/score359.py",
             REV/"R333/score333.py", REV/"R333/geometry333.py", REV/"R374/audit.py"]
    for s in ("E073","E076"):
        paths.extend(EXP/"records"/s/x for x in ("manifest.json","trials.csv","predictions.json"))
    paths.extend(REV/"R278"/x for x in ("reader1.json","reader2.json","terrain278.py"))
    paths.extend(REV/"R383"/x for x in ("cpu.json","ready.json","audit.py"))
    paths.extend(REV/"R380"/x for x in ("inputs.json","results.json","cost.json"))
    paths.extend(REV/"R378"/x for x in ("check378.py","score378.py"))
    paths.extend(R/x for x in ("PLAN.md","PREFLIGHT.md","material.py","execution.py","material.json",
                               "execution.json","projection.py","projection.json","score385.py","test385.py"))
    paths.extend(R/("raw_"+x+".csv") for x in SHEETS)
    for p in paths:
        name = p.relative_to(ROOT).as_posix()
        need(digest(p)==sources.setdefault(name, digest(p)), "mismatch "+name)
    need(all(digest(ROOT/k)==h for k,h in sources.items()), "changed prediction source")
    return sources


def build():
    files, n = assemble()
    sources = source_list()
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    need(not git("status","--porcelain","--",*sources), "uncommitted sources")
    meta = dict(schema=1, id="E077", kind="observation", revision=git("rev-parse","HEAD"),
                dirty_inputs=False, inputs=sources, rows=n, run=dict(split="development",
                registration="6e462cb6", implementation="bd3171b5", frozen="f4e9794c",
                assessment="R359/R378/R385", scope="T11_A_30"),
                outputs={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
    files["manifest.json"] = binary(meta)
    need(not any((HOME/k).exists() for k in files), "existing output")
    for name, data in files.items():
        with (HOME/name).open("xb") as f:
            f.write(data)


def replay(target):
    meta = doc(HOME/"manifest.json")
    need(meta["id"]=="E077" and meta["kind"]=="observation" and not meta["dirty_inputs"]
         and meta["run"]["split"]=="development" and set(meta["outputs"])=={"trials.csv","summary.json"},
         "record")
    for base,key in ((ROOT,"inputs"),(HOME,"outputs")):
        for name,h in meta[key].items():
            p = base/name
            need(not Path(name).is_absolute() and not {"..","local"}.intersection(Path(name).parts)
                 and p.resolve()==p and digest(p)==h,"changed "+name)
    need(meta["inputs"]==source_list(), "input coverage")
    files, n = assemble()
    need(n==meta["rows"] and all((HOME/k).read_bytes()==v for k,v in files.items()), "replay")
    target.mkdir(parents=True, exist_ok=False)
    for name,data in files.items():
        with (target/name).open("xb") as f:
            f.write(data)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="replay":
        replay(Path(sys.argv[2]))
        print("E077 aggregate replay OK")
    elif sys.argv[1:]==["build"]:
        build()
    else:
        raise SystemExit("archive77.py replay NEW_DIR | build")
