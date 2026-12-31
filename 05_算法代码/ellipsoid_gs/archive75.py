"""E075 仅用已归档统计量重新计算判据。不依赖 NumPy，不读取密集图。"""
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from archive74 import ROOT, REV, EXP, ID, DIRECTIONS, EPS, need, binary, table, parse, doc, digest

HOME = EXP/"records/E075"
METHODS = ("trained", "ordered", "thin", "median", "photo", "zero", "flip", "neutral")
CORE = ("ordered", "thin", "median", "photo", "zero")
OPERATORS = ("trained", "ordered", "photo", "zero")
REGIONS = ("main", "tt", "fine", "edge_fine", "relief")
POLICIES = ("admit", "endpoints")
DIAG = tuple(k+"_"+p for p in POLICIES for k in OPERATORS)
ALL = (*METHODS, *DIAG, "zer", "original", "legacy")


def action(n, swap, distinct):
    need(0 < n and 0 <= distinct <= swap <= n, "action denominator")
    return dict(n=n, swap=swap, distinct=distinct, coincident=swap-distinct,
                fraction=swap/n, pass_one=100*swap >= n)


def decision(first, other, contrast):
    """只按 E075 比较。端点与压力对手的成绩不进入 strict 联合判断。"""
    gates = {k: contrast.get(k) is not None and contrast[k] > EPS
             for k in ("gain_mm", "paired_gain_mm")}
    for scope in REGIONS[:-1]:
        a, b = first[scope], other[scope]
        need(a["n"] == b["n"] and a["n"] > 0, "support")
        if scope in ("main", "tt"):
            gates[scope+"/fail"] = a["fail"] <= b["fail"]
            gates[scope+"/missing"] = a["missing"] <= b["missing"]
            gates[scope+"/full"] = a["missing"] == b["missing"] == 0
        if scope == "fine":
            gates[scope+"/keep"] = a["fine_hits"] >= b["fine_hits"]
        for k in ("capped_mm", "complete_mae_mm"):
            gates[scope+"/"+k] = (a.get(k) is not None and b.get(k) is not None
                                   and a[k] <= b[k]+EPS)
    return dict(passed=all(gates.values()), failed=[k for k, v in gates.items() if not v],
                gates=gates)


def pair_names():
    # 统一用前者为评价对象。对端点法另外列出同模式的简单对手。
    return ([("trained", other) for other in ALL[1:]] +
            [(k+s, k+t) for k in OPERATORS for s, t in
             (("_admit", ""), ("_endpoints", "_admit"), ("_endpoints", ""))] +
            [("trained_"+p, k+"_"+p) for p in POLICIES for k in OPERATORS[1:]])


def summarize(rows):
    index = {tuple(r[k] for k in ID): r for r in rows}
    need(len(index) == len(rows), "duplicate")
    def get(kind, method, scope, part="all", band="pooled"):
        return index[kind, method, band, scope, part]

    for (kind, name, band, scope, part), r in index.items():
        n = r["n"]
        if kind in ("score", "crop"):
            need(n == r["answered"]+r["missing"] and r["fail"] == r["gt1_answered"]+r["missing"]
                 and 0 <= r["fail"] <= n, "point loss")
            need(("complete_mae_mm" in r) == (n > 0 and not r["missing"]), "complete")
            if kind == "score" and band == "pooled":
                sub = [get("score", name, scope, band=t) for t in ("480", "672")]
                for key in ("n", "answered", "missing", "fail"):
                    need(sum(q[key] for q in sub) == r[key], "bands")
                need(abs(sum(q.get("capped_mm", 0.)*q["n"] for q in sub)
                         -r.get("capped_mm", 0.)*n) < 1e-4, "weighted bands")
        if kind in ("pair", "stratum", "joint", "by_reset", "by_outcome"):
            need(n == r["both"]+r["added"]+r["lost"]+r["neither"], "availability")
            need(n == r["better"]+r["worse"]+r["tie"] and
                 r["both"] == r["raw_better"]+r["raw_worse"]+r["raw_tie"], "ties")
            if n:
                need(abs(r["gain_mm"]-sum(r[k+"_gain_mm"] for k in ("paired", "added", "lost")))
                     < EPS, "paired contributions")
        if kind == "eligibility":
            need(n == r["fine_hits"]+sum(v for k, v in r.items() if k.startswith("miss_")),
                 "failure partition")

    cases = {}
    for name in ALL:
        pts = {k: get("score", name, k) for k in REGIONS}
        need(tuple(pts[k]["n"] for k in REGIONS) == (75660, 99156, 50703, 47778, 570604),
             "pooled supports")
        for scope in REGIONS:
            sub = [get("crop", name, scope, t) for t in ("yes", "no")]
            for k in ("n", "answered", "missing", "fail"):
                need(sum(v[k] for v in sub) == pts[scope][k], "old crop")
        for band in ("pooled", "480", "672"):
            detail = [get("score", name, "h_"+k, band=band) for k in DIRECTIONS]
            pooled = get("score", name, "relief", band=band)
            for k in ("n", "missing", "answered", "fail"):
                need(pooled[k] == sum(t[k] for t in detail), "template count")
            need(abs(sum(t["n"]*t["capped_mm"] for t in detail)
                     -pooled["n"]*pooled["capped_mm"]) < 1e-4, "template votes")
        cases[name] = {k: {f: v.get(f) for f in ("n", "answered", "missing", "fail", "gt1_answered",
                          "capped_mm", "complete_mae_mm", "conditional_mae_mm", "fine_hits")}
                       for k, v in pts.items()}
    for first, second in pair_names():
        for k in REGIONS:
            item = get("pair", first, k, second)
            delta = cases[second][k]["capped_mm"]-cases[first][k]["capped_mm"]
            need(abs(delta-item["gain_mm"]) < EPS and cases[first][k]["n"] == item["n"], "cost difference")
    geometric = {other: decision(cases["trained"], cases[other],
                                 get("pair", "trained", "relief", other)) for other in METHODS[1:]}
    robustness = {f: decision(cases[f], cases[b], get("pair", f, "relief", b))
                  for f, b in (("trained_"+p, "ordered_"+p) for p in POLICIES)}
    t = get("movement", "trained__flip", "usable")
    prediction = action(t["n"], t["swap"], t["distinct"])
    need(prediction["coincident"] == t["coincident"], "coincident")
    effect = {}
    for other in ("flip", "ordered", "thin", "median"):
        effect[other] = {}
        for scope in REGIONS:
            total = get("pair", "trained", scope, other)
            kinds = ("joint", "by_reset", "by_outcome") if scope in REGIONS[:3] else ("stratum",)
            for kind in kinds:
                sub = [r for (k, m, _, g, _), r in index.items()
                       if k == kind and m == other and g == scope]
                for col in ("n", "better", "worse", "tie", "added", "lost", "both"):
                    need(sum(r[col] for r in sub) == total[col], "cross-tab")
                need(abs(sum(r["share_mm"] for r in sub)-total["gain_mm"]) < EPS, "fixed denominator")
            effect[other][scope] = {r["part"]: {k: r.get(k) for k in
                ("n", "share_mm", "raw_share_mm", "magnitude_mm", "changed", "swap")}
                for r in sub} if kinds == ("stratum",) else {
                    s: {k: get("by_reset", other, scope, s).get(k) for k in
                        ("n", "share_mm", "raw_share_mm", "magnitude_mm", "changed", "swap")}
                    for s in ("both", "first", "second", "neither")}
        for scope in ("full", "usable"):
            z = get("movement", "trained__"+other, scope)
            sub = [r for (k, m, _, g, _), r in index.items()
                   if k == "cross" and m == other and g == scope]
            for k in ("n", "swap", "coincident", "distinct", "moved", "gt01", "gt1"):
                need(sum(v[k] for v in sub) == z[k], "action partition")
    primary = geometric["ordered"]["passed"]
    return dict(id="E075", split="development", bound_m=None, prediction_one=prediction,
                primary_geometry_pass=primary, negative_forecast_supported=not primary,
                trained_advantage_screen=all(geometric[k]["passed"] for k in CORE),
                geometry=geometric, endpoint_diagnostics=robustness, cases=cases,
                mechanism=effect, check_E074={k: get("closure", k, "all")["max_abs_mm"]
                for k in ("trained", "zero", "photo", "zer", "original", "legacy")})


def replay(target):
    manifest = doc(HOME/"manifest.json")
    need(manifest["id"] == "E075" and set(manifest["outputs"]) == {"trials.csv", "summary.json"}, "id")
    for root, label in ((ROOT, "inputs"), (HOME, "outputs")):
        for k, h in manifest[label].items():
            need(not Path(k).is_absolute() and ".." not in Path(k).parts
                 and "local" not in Path(k).parts and digest(root/k) == h, "changed "+k)
    data = (HOME/"trials.csv").read_bytes()
    rows = parse(data)
    need(len(rows) == manifest["rows"], "length")
    report = binary(summarize(rows))
    need(report == (HOME/"summary.json").read_bytes(), "summary")
    target.mkdir(parents=True, exist_ok=False)
    (target/"trials.csv").write_bytes(data)
    (target/"summary.json").write_bytes(report)


def save(rows):
    dest = [HOME/k for k in ("trials.csv", "summary.json", "manifest.json")]
    need(not any(p.exists() for p in dest), "record exists")
    raw = table(rows)
    answer = summarize(parse(raw))
    sealed = doc(HOME/"predictions.json")
    need(answer["prediction_one"] == sealed["prediction_one"], "prediction one")
    sources = sealed["config"]["code"].copy()
    items = [HOME/"predictions.json", HERE/"archive74.py", HERE/"archive75.py",
             HOME.parent/"E074/manifest.json", HOME.parent/"E074/trials.csv"]
    for name, group in (("R376", "PLAN.md SECONDARY.md PRECHECK.md REGISTER.md CHECKPOINT.md "
                         "lock376.py audit376.py preflight.json score376.py test376.py"),
                        ("R372", "check_lock.py"), ("R365", "verify365.py score365.py"),
                        ("R359", "score359.py"), ("R364", "audit74.py"),
                        ("R333", "geometry333.py score333.py"),
                        ("R278", "reader1.json reader2.json terrain278.py")):
        items += [REV/name/k for k in group.split()]
    for path in items:
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
    need(all(digest(ROOT/k) == h for k, h in sources.items()), "sources")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT).decode().strip()
    need(not git("status", "--porcelain", "--", *sources), "dirty sources")
    blobs = [raw, binary(answer)]
    receipt = dict(schema=1, id="E075", kind="observation", revision=git("rev-parse", "HEAD"),
                   dirty_inputs=False, inputs=sources, rows=len(rows), run=dict(split="development",
                   registration="819e26ad", implementation="6b443a3f", frozen="5ea21356",
                   assessment="R359/R376", scope="T11_A_30"),
                   outputs={d.name: hashlib.sha256(b).hexdigest() for d, b in zip(dest, blobs)})
    for path, content in zip(dest, [*blobs, binary(receipt)], strict=True):
        with path.open("xb") as f:
            f.write(content)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "replay":
        raise SystemExit("archive75.py replay NEW_DIR")
    replay(Path(sys.argv[2]))
    print("E075 public table replay OK")
