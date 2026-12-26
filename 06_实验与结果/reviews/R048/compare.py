"""Only after be3173a. Compare the independent fractions to e3b2808's public record."""
import csv
import io
import json
import math
from fractions import Fraction as F
from rebuild import HERE, CACHE, PKG, REVS, LEVELS, git, need, sha
from measure import BASE, JOINT, MAIN, METRICS, TESTS, average

OFFICIAL = "e3b2808a205276e0c5f746b2939f7f788d0e7bb7"
INDEPENDENT = "be3173a2a9f6f13d0d4ab110c0a2423e151d8452"
PREFIX = "06_实验与结果/records/E016/"
FILES = ["manifest.json", "groups.csv", "summary.json", "trials.csv", "README.md"]
DEC = dict(mae_m="height", contrast_mae_m="contrast", sym_mae_m="symmetric",
           truth_m="truth", center_m="signal", center_error_m="relief")
NUM = dict(moved="moved", recovered="recovered", height_worse="point_harm",
           contrast_worse="contrast_harm", sym_worse="symmetric_harm",
           slope_violations="slope_bad", range_violations="cap_bad")
STRATA = ["all", "strong", "a", "b", "weak", "null", *LEVELS]


def local(name, audit):
    raw = (CACHE / name).read_bytes()
    need(sha(raw) == audit["exact_sha256"][name], name)
    return list(csv.DictReader(io.StringIO(raw.decode("ascii"))))


def csv_check(blob, rows, decimal):
    official = list(csv.DictReader(io.StringIO(blob.decode("ascii"))))
    need(len(official) == len(rows), "row count")
    peak, numbers = F(), 0
    for i, (r, y) in enumerate(zip(rows, official, strict=True)):
        need(r.keys() == y.keys(), "columns")
        for field, value in r.items():
            if field in decimal:
                text = format(float(F(value)), ".12g")
                peak = max(peak, abs(F(y[field])-F(value)))
                numbers += 1
            else:
                text = value
            need(y[field] == text, (i, field, y[field], text))
    return dict(rows=len(rows), fields=len(rows)*len(rows[0]), decimals=numbers,
                max_display_gap_m=float(peak), unequal_at_display_precision=0)


def subset(rows, name, stratum):
    wanted = LEVELS if stratum == "all" else LEVELS[:4] if stratum == "strong" else [
        n for n in LEVELS if n == stratum or n.startswith(stratum+"_")]
    return [x for x in rows if x["method"] == name and x["level"] in wanted]


def aggregate(rows):
    n = len(rows)
    values = {f: sum(int(r[f]) for r in rows) for f in NUM}
    for f in DEC:
        if f not in ("truth_m", "center_m"):
            values[f] = float(average(F(r[f]) for r in rows))
    return dict(**values, n=n, fraction_moved=values["moved"]/(1089*n))


def tree(a, b, report, path=""):
    if isinstance(a, dict):
        need(a.keys() == b.keys(), ("keys", path))
        for k, v in a.items():
            tree(v, b[k], report, path+"/"+k)
    elif isinstance(a, list):
        need(a == b, path)
        report["scalars"] += len(a)
    else:
        report["scalars"] += 1
        need(type(a) is type(b), ("type", path, a, b))
        if a != b:
            need(type(a) is float, ("different", path, a, b))
            report["differences"].append(dict(field=path, independent=a, record=b,
                                               delta=b-a, ulp=(b-a)/math.ulp(a)))


def check_text(text, reference):
    names = ["initial", "gs", "guard", "boundary", "direct1", "proposed1",
             "projected", "direct", "risk", "proposed"]
    labels = ["初始平面", "未保护 GS", "guard", "boundary", "一倍直接", "一倍 GS",
              "二倍投影", "二倍直接", "二倍风险", "二倍 GS"]
    rows = [r.split("|")[1:-1] for r in text.splitlines() if r.startswith("|")][2:]
    for row, name, label in zip(rows, names, labels, strict=True):
        a = reference["outcomes"]["strong"][name]
        fields = [label, *[f"{a[f]:.6f}" for f in ("mae_m", "contrast_mae_m", "center_error_m")],
                  *[f"{a[f]:,}" for f in ("recovered", "height_worse", "contrast_worse", "slope_violations")]]
        need(row == fields, (row, fields))
    risk = reference["comparisons"]["risk"]["height"]
    counts = reference["counts"]
    for keyword in (f'{reference["certificates"]:,} 份', f'H1 为 {counts["h1"]}/64',
                    f'H2 为 {counts["h2"]}/64', f'只有 {counts["contrast"]} 组',
                    f'{counts["recovery"]} 组', f'平均多 {-1000*risk["mean_m"]:.2f} mm',
                    f'{256*1089:,} 个格点', f'{256*198:,} 个高差', f'{256*33*32:,} 条'):
        need(keyword in text, keyword)
    return dict(numeric_table_cells=70, matched_text_fragments=9)


def main():
    src = {k: git("show", OFFICIAL+":"+PREFIX+k) for k in FILES}
    audit_blob = (HERE/"audit.json").read_bytes()
    need(sha(audit_blob) == "2ca54849618dffe3c546ac957dd88c0418f27b61ff832cb76f04a2aa9be6ff30",
         "independent seal")
    a = json.loads(audit_blob)
    manifest = json.loads(src["manifest.json"])
    freeze = json.loads((PKG/"freeze.json").read_bytes())
    inputs = freeze["inputs"].copy()
    for name in REVS:
        filename = name+".json"
        inputs["06_实验与结果/replication/E016/"+filename] = sha((PKG/filename).read_bytes())
    need(all(manifest["inputs"][k] == v for k, v in inputs.items()), "input hashes")
    extra = sorted(manifest["inputs"].keys()-inputs.keys())
    need(extra == ["06_实验与结果/protocols/E016.json",
                   "06_实验与结果/replication/E016/archive16.py"], extra)
    need(manifest["outputs"] == {k: sha(src[k]) for k in ("trials.csv", "summary.json")}
         and manifest["run"]["groups_sha256"] == sha(src["groups.csv"]), "output pins")
    for k, v in zip(["program", "draw", "inputs", "predictions", "opened"], REVS.values(), strict=True):
        need(manifest["run"][k] == v, k)
    need(manifest["rows"] == 5120 and manifest["environment"] == freeze["software"]
         and manifest["kind"] == "simulation" and manifest["id"] == "E016", "manifest")
    record = dict(independent=INDEPENDENT, official=OFFICIAL, audit_sha256=sha(audit_blob),
                  official_sha256={k: sha(v) for k, v in src.items()},
                  manifest=dict(rehashed=len(inputs), not_rehashed=extra, checked_outputs=3))
    trials = [dict(group=r["group"], case=r["key"], level=r["level"], method=r["method"],
                   **{k: r[v] for k, v in (DEC | NUM).items()})
              for r in local("trials_exact.csv", a) if r["method"] in BASE]
    groups = local("groups_exact.csv", a)
    need(len(trials) == len({(t["case"], t["method"]) for t in trials}) == 5120
         and [g["group"] for g in groups] == list(map(str, range(64))), "keys")
    record["trials"] = csv_check(src["trials.csv"], trials, DEC)
    dfields = [n+"_"+m for n in MAIN for m in METRICS]
    counts = [*TESTS, "h1", "h2", *(n+"_pass" for n in MAIN)]
    rows = [{k: g[k] for k in ["group", *counts, *dfields]} for g in groups]
    record["groups"] = csv_check(src["groups.csv"], rows, dfields)
    reference = dict(id="E016", split="evaluation", n=64, scenes=512, methods=BASE,
                     certificates=a["optimal_rows"]//33, certified=JOINT,
                     points_per_method=a["joint_points"]//6, contrasts_per_method=a["joint_contrasts"]//6,
                     hard_gate=a["hard_gate"], **a["passed"],
                     counts={k: sum(int(g[k]) for g in groups) for k in counts},
                     outcomes={s: {n: aggregate(subset(trials, n, s)) for n in BASE} for s in STRATA},
                     comparisons={n: {m: {k: v for k, v in a["h2"][n][m].items() if k != "pass"}
                                      for m in METRICS} for n in MAIN})
    record["summary"] = dict(scalars=0, differences=[])
    tree(reference, json.loads(src["summary.json"]), record["summary"])
    # Secondary display check only. Convert signed centers before differencing,
    # other scalar errors/deltas before averaging. Do not change any decision.
    rounded = json.loads(json.dumps(reference))
    for s, methods in rounded["outcomes"].items():
        for n, result in methods.items():
            data = subset(trials, n, s)
            for f in ("mae_m", "contrast_mae_m", "sym_mae_m", "center_error_m"):
                if f == "center_error_m":
                    terms = [abs(float(F(r["truth_m"]))-float(F(r["center_m"]))) for r in data]
                else:
                    terms = [float(F(r[f])) for r in data]
                result[f] = math.fsum(terms)/len(terms)
    for name, metrics in rounded["comparisons"].items():
        for m, values in metrics.items():
            values["mean_m"] = math.fsum(float(F(g[name+"_"+m])) for g in groups)/len(groups)
    for delta in record["summary"]["differences"]:
        need(abs(delta["ulp"]) == 1, delta)
    secondary = dict(scalars=0, differences=[])
    tree(rounded, json.loads(src["summary.json"]), secondary)
    record["binary64_summary"] = secondary
    need(not secondary["differences"], secondary)
    record["readme"] = check_text(src["README.md"].decode(), reference)
    raw = (json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"comparison.json"
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    need(path.read_bytes() == raw, "comparison changed")
    print("comparison.json", sha(raw), "matched")


if __name__ == "__main__":
    main()
