"""Public-only checks of R312 support, gates, aggregation and attribution. No local arrays."""
import csv
import hashlib
import json
from math import fsum
from pathlib import Path


HERE = Path(__file__).resolve().parent
HOME = HERE/"results"
EXP = HERE.parents[1]


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(name):
    with (HOME/(name+".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok):
    if not ok:
        raise ValueError("archive check failed")


def mean(rows, field):
    return fsum(float(r[field]) for r in rows)/len(rows)


def close(x, y):
    require(abs(float(x)-float(y)) < 1e-10)


def verify():
    manifest = read(HOME/"manifest.json")
    for code, value in {**read(HERE/"predictions.json")["code"], **manifest["source"]}.items():
        require(digest(EXP/code) == value)
    for output, value in manifest["outputs"].items():
        require(digest(HOME/output) == value)
    rows = table("trials")
    by = {(r["area"], r["pair"], r["method"]): r for r in rows}
    require(len(by) == len(rows) == 486)
    summary = table("summary")
    for line in summary:
        area, method = line["area"], line["method"]
        pairs = [by[area, s+"_"+l, method] for s in "ABC" for l in ("30", "270")]
        union = [by[area, s+"_U", method] for s in "ABC"]
        for group, prefix in ((pairs, ""), (union, "union_")):
            for col in ("n", "gross"):
                require(sum(int(r[col]) for r in group) == int(line[prefix+col]))
            close(mean(group, "mae_mm"), line[prefix+"mae_mm"])
            for r in group:
                v = by[area, r["pair"], "raw"]
                require(all(v[k] == r[k] for k in ("n", "n_f", "n_g", "x4_n", "y4_n",
                                                      "x16_n", "y16_n", "q", "both")))
        for col in ("mae_f_mm", "x4_mm", "x16_mm", "y4_mm", "y16_mm"):
            close(mean(pairs, col), line[col])
    require(len(summary) == 54)
    low = {r["method"]: r for r in summary if r["area"] == "lower"}
    t = low["T"]
    gate = read(HOME/"decision.json")
    close(gate["x4_mm"], t["x4_mm"])
    require(gate["union_gross"] == int(t["union_gross"]))
    require(gate["joint"] == (int(t["union_gross"]) <= 5500 and float(t["x4_mm"]) <= 5.6))
    deltas = [float(by["lower", p, "T"]["mae_f_mm"])-float(by["lower", p, "pc"]["mae_f_mm"])
              for p in gate["delta_pc_by_pair_mm"]]
    require(len(deltas) == 6)
    extra = dict(reduce=10*int(t["gross"]) <= 3*int(t["n_g"]),
                 precision=float(t["mae_f_mm"]) <= float(low["pc"]["mae_f_mm"])+.1,
                 protect=max(deltas) <= 1,
                 union=all(float(t[f]) <= float(low[k][f])
                           for k in ("F", "H") for f in ("union_gross", "union_mae_mm")))
    require(gate["e059_guards"] == extra and gate["e059_pass"] == all(extra.values()))
    for row in table("contrast"):
        before, after = (low[row[k]] for k in ("before", "after"))
        require(int(row["union_added"])-int(row["union_rescued"]) ==
                int(after["union_gross"])-int(before["union_gross"]))
        for stem in ("mae_f", "x4"):
            close(row[stem+"_delta_mm"], float(after[stem+"_mm"])-float(before[stem+"_mm"]))
    zones, x4 = table("zones"), table("x4")
    total = {}
    for label in dict.fromkeys(row["zone"] for row in zones):
        sub = [row for row in zones if row["zone"] == label]
        require(len(sub) == 3)
        total[label] = {k: sum(int(row[k]) for row in sub) for k in
                        ("n", "bad_T", "T_bad_despite_good", "T_bad_both_good", "both_bad")}
    require(total["all"]["n"] == int(t["union_n"]))
    for field in total["all"]:
        require(total["all"][field] == sum(total[k][field] for k in ("high", "low", "single")))
    require(total["all"]["bad_T"] == int(t["union_gross"]))
    parts = {}
    for label in dict.fromkeys(row["first_hit"] for row in x4):
        sub = [row for row in x4 if row["first_hit"] == label]
        require(len(sub) == 6)
        each = {key: fsum(float(r[key+"_sum_mm"])/int(r["edge_count"]) for r in sub)/6
                for key in ("raw", "C", "B", "T")}
        parts[label] = dict(n=sum(int(r["n"]) for r in sub), **each)
    require(sum(row["n"] for row in parts.values()) == int(t["x4_n"]))
    for key in ("raw", "C", "B", "T"):
        close(fsum(row[key] for row in parts.values()), low[key]["x4_mm"])
    return dict(joint=gate["joint"], secondary=gate["e059_pass"], zones=total, contributions=parts)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=1, allow_nan=False))
