"""Regenerate E034 from fixed per-offset maxima. Raw images are unnecessary."""
from pathlib import Path
import sys
from statistics import mean, median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/"05_算法代码/src"), str(ROOT/"04_月球数据/cross_track")]
from lunargs import records as rec
import scan34 as s
from score34 import (NA, require, result, panel, select, split, fold,
                     CODES, WINDOWS, WIDTHS, OFFSET, PIDS)

DATA = rec.RECORDS/"E034"
SOURCES = ("panels", "support")
FIELDS = ("n", "any_native", "any_points", "here_native", "here_points")


def config():
    return dict(id="E034", kind="observation", split="posthoc_A_only", independent=False,
                roles={"evaluation":list(PIDS)}, camera="nominal", widths_m=list(WIDTHS),
                registration="0df7d6d3fa69f5f633ce375341f95ecb9d3c0cdf",
                sweep_code="98cded865265231ca0d75c763334de26ae528365", side=[7,6],
                transforms=list(CODES), contrast=.003, threshold=.96, max_gap_m=4.,
                offset_m=[-48,48,1], offset_camera=2, exclude_radius=1, missing=-1.,
                unit="paired windows in the same A strip")


def audit(k, w, d, picks):
    obj = rec.read_json(s.path(HERE/"support", k, w))
    checks = {int(t): u for t,u in obj["support"].items()}
    require((obj["k"],obj["width"]) == (k,w) and
            set(checks)=={0, *(t for t,_,_ in picks)}, "audit scope")
    for t,table in checks.items():
        require(set(table)=={"6","7"}, "directions")
        for j,n in enumerate((7,6)):
            known = {}
            size = (13-n)**2
            for p,obs in zip(d[t]["peak"],table[str(n)],strict=True):
                peak = p[j+1]
                if not peak:
                    require(obs is None, "unselected")
                    continue
                require(len(obs)==2 and known.setdefault(peak[0],obs)==obs, "camera support")
                for g in obs:
                    require(set(g)==set(FIELDS) and all(type(v) is int for v in g.values())
                            and 0 <= g["here_points"] <= g["any_points"] <= size
                            and 0 <= g["here_native"] <= g["any_native"] <= g["n"] <= 4*size
                            and g["n"]>0, "native pixel counts")
                    for tag in ("any_", "here_"):
                        a,b = g[tag+"native"],g[tag+"points"]
                        require(a<=4*b and bool(a)==bool(b), "inconsistent access")
        if t==0:
            before = rec.read_json(s.x.path(HERE.parent/"E033/panels",k,w))["pairs"]
            for n,sel in table.items():
                for i,c in enumerate(CODES):
                    old = before[c][n]
                    require((old["native"] if old else None)==sel[i], "E033 support")
    return checks


def extract(k, w, d, spacing, chosen, global_best):
    checks = audit(k,w,d,chosen)
    for m,c in enumerate(CODES):
        out = dict(k=k, width_m=w, method=c, train=len(split(k)),
                   gap_rows_a1=spacing[0], gap_rows_a2=spacing[1])
        options = {"zero":(0,NA,NA), "hold":chosen[m],
                   "global":global_best[m], "own":fold([d],m)}
        for name,(t,value,ties) in options.items():
            suffix = dict(tau=t, objective=value, ties=ties,
                          **result(d[t]["peak"][m]))
            if name in ("hold","zero"):
                for n in ("7","6"):
                    tab = checks[t][n][m]
                    for i in range(2):
                        for f in FIELDS:
                            suffix[f"from{n}_a{i+1}_{f}"] = tab[i][f] if tab else NA
                suffix["disjoint"] = int(all(suffix[f"from{n}_a{i}_any_native"]==0
                                              for n in (7,6) for i in (1,2)))
            out.update({name+"_"+key: x for key,x in suffix.items()})
        out["delta"] = out["hold_score"]-out["zero_score"]
        out["common"] = min(out["hold_tested"], out["zero_tested"])
        across = [result(r["peak"][m]) for r in d.values()]
        out["offsets_high"] = sum(e["high"] for e in across)
        out["offsets_witness"] = sum(e["witness"] for e in across)
        require(out["own_high"] == int(out["offsets_high"]>0), "per-window maximum")
        yield out


def compare(pairs):
    if not pairs:
        return dict(n=0)
    changes = [b-a for a,b in pairs]
    return dict(n=len(pairs), before=mean(a for a,_ in pairs), after=mean(b for _,b in pairs),
                gain=mean(changes), median_gain=median(changes), up=sum(v>0 for v in changes),
                down=sum(v<0 for v in changes), equal=changes.count(0))


def summarize(rows):
    pairs = [(r["zero_score"],r["hold_score"]) for r in rows]
    stats = dict(all=compare(pairs), common=compare([p for p,r in zip(pairs,rows,strict=True)
                                                     if r["common"]]),
                 high_offsets=sum(r["offsets_high"] for r in rows),
                 witness_offsets=sum(r["offsets_witness"] for r in rows))
    for key in ("hold","zero","global","own"):
        def col(field):
            return [r[key+"_"+field] for r in rows]
        q = col("tau")
        gaps = [v for v in col("gap") if v!=NA]
        stats[key] = sub = dict(tau=sorted(set(q)), boundary=sum(abs(v)==48 for v in q),
                   tested=sum(col("tested")), missing=col("tested").count(0), score=mean(col("score")),
                   high=sum(col("high")), witness=sum(col("witness")),
                   joint_max=max((v for v in col("joint") if v!=NA),default=NA),
                   median_gap=median(gaps) if gaps else NA, max_gap=max(gaps,default=NA))
        if key in ("hold","zero"):
            sub.update(disjoint=sum(col("disjoint")),
                       from7=sum(v!=NA for v in col("a_test")), from6=sum(v!=NA for v in col("b_test")))
            for i in (1,2):
                for n in (7,6):
                    counts = col(f"from{n}_a{i}_any_native")
                    sub[f"reuse{n}_a{i}"] = sum(v!=NA and v>0 for v in counts)
    return stats


def contrast(block):
    # Three different negatives. Per-method, strongest matched difference, and
    # strongest per-window level (which may switch methods between columns).
    stats = {c:summarize([r for r in block if r["method"]==c]) for c in CODES}
    same, complete, level, valid = [],[],[],[]
    for k in WINDOWS:
        real,*others = [r for r in block if r["k"]==k]
        same.append((max(r["delta"] for r in others),real["delta"]))
        level.append((max(r["hold_score"] for r in others),real["hold_score"]))
        if all(r["common"] for r in (real,*others)):
            complete.append(same[-1])
        if all(r["hold_tested"] for r in (real,*others)):
            valid.append(level[-1])
    first = stats["I"]
    best = max(CODES[1:],key=lambda c: stats[c]["all"]["gain"])
    top = stats[best]["all"]["gain"]
    carry = (first["all"]["gain"]>max(0,top) and first["common"].get("gain",0)>0)
    return dict(methods=stats, best_control=best, best_control_gain=top, carry=carry,
                gain_vs_max_gain=compare(same), gain_vs_max_gain_complete=compare(complete),
                hold_vs_max_hold=compare(level), hold_vs_max_hold_complete=compare(valid))


def assemble():
    stats = dict(windows=len(WINDOWS), products=list(PIDS), split="posthoc_A_only",
                 independent=False, search_positions=0, transforms=len(CODES))
    rows = []
    for w in WIDTHS:
        d,spacing = panel(HERE/"panels",w)
        chosen = select(d)
        shared = [fold(list(d.values()),m) for m in range(len(CODES))]
        local = [r for k in WINDOWS for r in extract(k,w,d[k],spacing[k],chosen[k],shared)]
        sub = contrast(local)
        stats[f"w{w}"] = sub
        sub["unqueried_rows"] = list(map(min,zip(*spacing.values())))
        sub["positions"] = sum(len(s.grid(k))*len(d[k]) for k in WINDOWS)
        sub["eligible_both"] = sum(p["counts"][2] for v in d.values() for p in v.values())
        stats["search_positions"] += sub["positions"]
        rows.extend(local)
    require(len(rows)==240 and stats["search_positions"]==36629722, "complete grid")
    return rows,stats


def inputs():
    rec.verify_record(rec.RECORDS/"E033")
    files = [rec.PROTOCOLS/"E034.json",rec.PROTOCOLS/"E034_跨窗偏移.md",
             rec.RECORDS/"E033/manifest.json", Path(__file__).resolve(),s.HERE/"score34.py",
             Path(s.__file__).resolve(),Path(s.x.__file__).resolve(),Path(rec.__file__).resolve(),
             s.HERE.parent/"repeat_geometry/nominal.csv",
             *(s.path(HERE/p,k,w) for p in SOURCES for k in WINDOWS for w in WIDTHS),
             *(HERE.parent/"E032/windows"/f"k{k+7:02d}.json" for k in WINDOWS)]
    return {p.relative_to(ROOT).as_posix():rec.digest(p) for p in files}

def replay(cfg,target):
    require(cfg==config() and s.CONTRAST==.003 and s.THRESHOLD==.96,"changed protocol")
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
                     extra={"replay":"per-offset profiles and chosen support","split":cfg["split"]})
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
