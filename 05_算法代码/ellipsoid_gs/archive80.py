"""E080. Replay the signed aggregate tables without local scans or a training backend."""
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

HOME = EXP/"records/E080"
R = REV/"R393"
INITIAL = ("keep","guard","ncc","joint","flat","front","color","ncc_raw")
CONTROLS = ("keepA","keepB")
NEW = INITIAL[1:]
TRAIN = CONTROLS+NEW
BLOCKS = range(8)
DETAIL = ("fine", "edge_fine")
NS = dict(zip(PRIMARY, (99156, 75660, 50703, 47778, 570604), strict=True))


def block(i, role):
    return "b"+str(i)+"_"+role


def source(role):
    return "keep" if role in CONTROLS else role


METHODS = INITIAL+("base", "legacy")+tuple(block(i, x) for i in BLOCKS for x in TRAIN)
STATIC = tuple(("guard",b) for b in INITIAL if b!="guard")
STATIC += tuple((a,"keep") for a in NEW[1:])+(("keep","base"),("ncc","ncc_raw"))
WITHIN = (tuple((a,b) for a in NEW for b in CONTROLS)
          + tuple(("guard",b) for b in NEW[1:])+(("keepB","keepA"),("ncc","ncc_raw")))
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
                vs_opponents={b:assess("guard", (b,)) for b in NEW[1:]},
                required=assess("guard", (*CONTROLS,"ncc")))


def keyset():
    ix = {("score", a, band, k, "all") for a in METHODS for band in BANDS for k in GROUPS}
    ix |= {("half", a, band, k, "all") for a in METHODS if a != "legacy"
           for band in BANDS for k in PRIMARY}
    ix |= {("score", "zero", band, k, "all") for band in BANDS for k in ("relief", *DIRS)}
    ix |= {("pair", a, band, k, b) for a, b in PAIRS for band in BANDS for k in PRIMARY}
    ix |= {("pair", a, "pooled", k, b) for a, b in PAIRS for k in DIRS}
    ix |= {("pair", a, band, "relief", "zero") for a in METHODS for band in BANDS}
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
    need(all(get("keep", k)["n"]==v for k,v in NS.items()), "E080 denominators")
    return get



SCOPES = (*PRIMARY,"outside")
IMPACTS = tuple((a,b) for a,b in PAIRS if b!="guard" and (a=="guard" or a.endswith("_guard")))


def preflight():
    ballot = doc(R/"ballot.json")
    execution = doc(R/"chain.json")
    zone = doc(R/"domain.json")
    lock = doc(HOME/"predictions.json")
    need(lock["schema"]=="E080.predictions.v1" and
         digest(HOME/"predictions.json")==execution["lock"]==zone["lock"] and
         digest(HOME/"candidates.json")==execution["candidate"] and
         execution["orders"]==lock["orders"] and execution["mapping"]==lock["mapping"]
         and execution["roles"]==lock["equivalent"],"lock")
    need(ballot["active_set_same"]==ballot["unique_slots"] and ballot["anchors"]==128,"physical fit")
    need(set(execution["initial"])==set(INITIAL) and execution["updates"]==2160 and
         execution["unique_end_keeps"]==16 and execution["unique_traces"]==72 and
         not lock["stopped"] and execution["initial"]["guard"]["count"]>0,"trigger")
    for i in BLOCKS:
        jobs=list(TRAIN)
        random.Random(78100+i).shuffle(jobs)
        need(lock["orders"][i]==jobs and
             [execution["runs"][block(i,j)]["position"] for j in jobs]==list(range(1,10)), "order")
    details = {}
    for name in INITIAL:
        v = execution["initial"][name]
        w = ballot["roles"][name]
        z = zone["starts"][name]
        need(v["count"]==w["added"] and w["signature"]==z["sha"] and w["recoded_xor"]==0, "action")
        details[name] = dict(added=v["count"], no_near=v["count"]-v["near"], both=v["both"],
                             fit=v["fit"], half=v["half"], both_no_near=v["positive_no_near"],
                             stronger_retint=w["strict_retint"], support=z["area"]["pooled"],
                             touch=z["touch"]["pooled"])
    guard = details["guard"]
    moved = zone["readouts"]["keep"]
    need(lock["action"]==dict(actual=guard["both_no_near"],nonempty=guard["added"]>0,
         changed=moved["crop"]["large"]), "readout")
    action=dict(starts=details, left_over_01=moved["crop"]["large"],
                changed_bands=moved["pooled"]["changed"],
                applied=guard["both_no_near"]>0 and moved["crop"]["large"]>0)
    return action,execution


def verify_reach(rows,get):
    reach={(r["method"],r["part"],r["band"],r["scope"]):r for r in rows}
    need(len(rows)==len(reach) and set(reach)=={(a,b,t,k) for a,b in IMPACTS
         for t in BANDS for k in SCOPES},"impact domain")
    result={}
    for (a,b,t,k),r in reach.items():
        x=get(a,k,t)
        y=get(b,k,t)
        u=r["union"]
        need(x["n"]==y["n"]==r["n"] and
             sum(r[j] for j in ("only_a","only_b","overlap"))==u<=r["n"]
             and r["common"]+r["add"]+r["lost"]+r["neither"]==u
             and r["better"]+r["worse"]+r["tie"]==r["common"]
             and 0<=r["inside_large"]<=r["inside_changed"]<=r["changed"]
             and r["inside_changed"]==r["diff_a"]+r["diff_b"]+r["diff_ab"]
             and r["large"]<=r["changed"]<=r["n"], "area")
        if k!="outside":
            pair=get(a,k,t,"pair",b)
            need(r["both_full"]==pair["both"] and r["add_full"]==pair["added"] and
                 r["loss_full"]==pair["lost"] and r["common"]<=pair["both"] and
                 r["new"]<=pair["introduced_gt1m"]+pair["new_gt1m"] and
                 abs(r["part_gain_mm"]+r["other_gain_mm"]-pair["gain_mm"])<=EPS,"contributions")
            if k=="edge_fine":
                need(r["edge_reversal"]<=pair["edge_reversal"], "local reversal")
        if t=="pooled":
            sub=[reach[a,b,s,k] for s in BANDS[1:]]
            for j in ("n","union","common","changed","large","inside_changed","better","worse",
                      "add","lost","new","fixed","edge_reversal"):
                need(r[j]==sum(v[j] for v in sub),"band impact")
            need(abs(sum(v["part_gain_mm"]*v["n"] for v in sub)-r["part_gain_mm"]*r["n"])<=EPS*r["n"],
                 "area accounting")
            if a=="guard":
                result.setdefault(b,{})[k]=select(r,"n union changed large inside_changed better worse "
                                 "tie new fixed edge_reversal part_gain_mm other_gain_mm")
    return result


def summary(rows,impact):
    get=validate(rows)
    action,execution=preflight()
    start_reach=verify_reach(impact,get)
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
            k:dist([execution["runs"][block(i,role)][k] for i in BLOCKS])
            for k in ("both","half","fit","old_lost","old_gained")}
    contrasts = {}
    for a,b in WITHIN:
        raw = [results(i,a,b) for i in BLOCKS]
        contrasts[a+"_vs_"+b] = dict(
            pass_blocks=[i for i in BLOCKS if raw[i]["passed"]],
            gains_mm={k:dist([v["gains_mm"][k] for v in raw]) for k in raw[0]["gains_mm"]},
            reversal=dist([v["edge"]["edge_reversal"] for v in raw]))
    first = {b:checks["guard_vs_"+b]["passed"] for b in INITIAL if b!="guard"}
    return dict(id="E080",split="development",scene="T11_A_30",bound_m=None,denominators=NS,
                action=action, starts_against=first, initial_both=first["keep"] and first["ncc"],
                terminal_all=repeated["required"]["passed"], start_reach=start_reach,
                cases={a:extract(a) for a in METHODS}, comparisons=checks, **repeated,
                ranges=ranges, contrasts=contrasts, zero_mm=get("zero","relief")["complete_mae_mm"],
                equivalent=execution["roles"],mapping=execution["mapping"])


SHEETS = (*BANDS, "directions", "reach", "kernels")


def sheet(r):
    if r["kind"] in ("reach","kernels"):
        return r["kind"]
    return "directions" if r["kind"]=="pair" and r["scope"] in DIRS else r["band"]


def sheets(rows):
    return {s:table([r for r in rows if sheet(r)==s]) for s in SHEETS}


def assemble():
    rows = []
    for s in SHEETS:
        part = parse((R/("raw_"+s+".csv")).read_bytes())
        need(all(sheet(r)==s for r in part), "sheet")
        rows.extend(part)
    impact = [r for r in rows if r["kind"]=="reach"]
    kernels = [r for r in rows if r["kind"]=="kernels"]
    rows = [r for r in rows if r["kind"] not in ("reach","kernels")]
    need(len(kernels)==len({(v["method"],v["band"],v["scope"]) for v in kernels})
         ==len(INITIAL)*len(BANDS)*len(SCOPES),"new support")
    need(all(0<=r["positive"]<=r["touch"]<=r["added"] and r["hits"]<=r["n"]
             for r in kernels),"kernel counts")
    decision = summary(rows,impact)
    main = [r for r in rows if r["band"]=="pooled" and r["scope"] in PRIMARY]
    return dict([("trials.csv",table(main)),("summary.json",binary(decision))]), len(main)


def source_list():
    sources = doc(HOME/"predictions.json")["config"]["code"].copy()
    sources.update(doc(HOME/"candidates.json")["config"]["code"])
    sources.update({k:v for k,v in doc(EXP/"records/E077/predictions.json")["config"]["code"].items()
                    if k.startswith("05_")})
    paths = [Path(__file__).resolve(), Path(prior.__file__).resolve(), HOME/"predictions.json",
             EXP/"protocols/E077.json", EXP/"protocols/E077_遮挡冲突.md",
             EXP/"protocols/E076_完整场重定位.md", REV/"R359/score359.py",
             REV/"R333/score333.py", REV/"R333/geometry333.py", REV/"R374/audit.py"]
    for s in ("E073","E077"):
        paths.extend(EXP/"records"/s/x for x in ("manifest.json","trials.csv","predictions.json"))
    paths.extend(REV/"R278"/x for x in ("reader1.json","reader2.json","terrain278.py"))
    paths.extend(REV/"R378"/x for x in ("check378.py","score378.py"))
    paths.extend(REV/"R385"/("raw_"+t+".csv") for t in BANDS)
    paths.extend(REV/"R392"/x for x in ("cpu.json","ready.json"))
    paths.extend(R/x for x in ("PLAN.md","BOUNDARY.md","RULING.md","PREFLIGHT.md",
                              "check393.py","chain.json","ballot.py","ballot.json","domain393.py",
                              "domain.json","score393.py","test393.py","peer.py"))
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
    meta = dict(schema=1, id="E080", kind="observation", revision=git("rev-parse","HEAD"),
                dirty_inputs=False, inputs=sources, rows=n, run=dict(split="development",
                registration="3fd6f3b7", implementation="07b51423", frozen="56477d9b",
                assessment="R359/R378/R393", scope="T11_A_30"),
                outputs={name:hashlib.sha256(data).hexdigest() for name,data in files.items()})
    files["manifest.json"] = binary(meta)
    need(not any((HOME/k).exists() for k in files), "existing output")
    for name, data in files.items():
        with (HOME/name).open("xb") as f:
            f.write(data)


def replay(target):
    meta = doc(HOME/"manifest.json")
    need(meta["id"]=="E080" and meta["kind"]=="observation" and not meta["dirty_inputs"]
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
        print("E080 aggregate replay OK")
    elif sys.argv[1:]==["build"]:
        build()
    else:
        raise SystemExit("archive80.py replay NEW_DIR | build")
