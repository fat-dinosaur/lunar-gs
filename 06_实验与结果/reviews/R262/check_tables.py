"""Public recheck of denominators, references and aggregations, using only stdlib."""
from pathlib import Path
from hashlib import sha256
from math import isclose
import json
import csv

HERE = Path(__file__).resolve().parent


def check(ok, token):
    if not ok:
        raise ValueError(token)


def equal(x, y):
    check(isclose(float(x), float(y), abs_tol=1e-8, rel_tol=1e-11), (x, y))


def data(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def sha(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    audit = json.loads((HERE / "audit.json").read_text(encoding="utf8"))
    for filename, key in (("lock.json", "lock"), ("risk.csv", "risk.csv"), ("edges.csv", "edges.csv")):
        check(sha(HERE / filename) == audit[key], key)
    lock = json.loads((HERE / "lock.json").read_text(encoding="utf8"))
    check(sha(HERE / "freeze.py") == lock["program"], "prediction program")
    equal(sum(b["count"] for b in lock["blocks"].values()), 2854979)
    check(max(max(b["err_px"].values()) for b in lock["blocks"].values()) <= 1e-7, "freeze")
    risk = {(r["group"], r["zone"]): r for r in data(HERE / "risk.csv")}
    edges = {(r["group"], r["zone"], r["edge"]): r for r in data(HERE / "edges.csv")}
    check(len(risk) == 80 and len(edges) == 240, "tables")
    pairs = "A_30 A_270 B_30 B_270 C_30 C_270".split()
    zones = "all F J N D DN DJ D_inside".split()
    arms = "IQ IW IS H P M U".split()
    ref = data(HERE.parents[1] / "records/E054/trials.csv")
    matched = 0
    for sample in ref:
        if sample["mode"] in arms and sample["layer"] in ("fine", "all"):
            row = risk[sample["pair"], "F" if sample["layer"] == "fine" else "all"]
            equal(row["n"], sample["n"])
            equal(row[sample["mode"]], 1000 * float(sample["mae"]))
            matched += 1
    equal(matched, 36)
    for group, zone in risk:
        row = risk[group, zone]
        for edge in ("outer", "near", "far"):
            equal(edges[group, zone, edge]["n"], row["n"])
        equal(edges[group, zone, "outer"]["edges"],
              sum(int(edges[group, zone, part]["edges"]) for part in ("near", "far")))
        if not int(row["n"]):
            continue
        equal(float(row["near_mm"]) + float(row["far_mm"]), row["IS-IW"])
        equal(float(row["harmed_mm"]) - float(row["helped_mm"]), row["IS-IW"])
        for col in "IS-IW H-IW IW-IQ IS-H IS-P IS-M IS-U".split():
            a, b = col.split("-")
            equal(row[col], float(row[a]) - float(row[b]))
        if zone in ("DN", "N"):
            equal(row["M"], row["IS"])
            equal(row["U"], row["IS"])
            equal(row["far_mm"], 0)
        if not group.endswith("_equal"):
            equal(row["sum_IS-IW_m"], int(row["n"]) * float(row["IS-IW"]) / 1000)
    for group in pairs:
        for parent, left, right in (("F", "J", "N"), ("D", "DJ", "DN")):
            rows = [risk[group, z] for z in (parent, left, right)]
            equal(rows[0]["n"], int(rows[1]["n"]) + int(rows[2]["n"]))
            for arm in arms:
                sums = [int(r["n"]) * float(r[arm] or 0) for r in rows]
                equal(sums[0], sums[1] + sums[2])
    for prefix in ("rest", "six"):
        for zone in zones:
            rows = [risk[pair, zone] for pair in pairs if prefix == "six" or pair != "B_30"]
            vals = [r for r in rows if int(r["n"])]
            n = sum(int(r["n"]) for r in vals)
            check(n > 0, "empty aggregate")
            for kind in ("equal", "pooled"):
                overall = risk[prefix + "_" + kind, zone]
                equal(overall["n"], n)
                equal(overall["pairs"], len(vals))
                for arm in arms:
                    equal(overall[arm], sum(float(r[arm]) * (
                        1 / len(vals) if kind == "equal" else int(r["n"]) / n) for r in vals))
    print("R262 verified: 36 original MAEs, 80 risk rows, 240 edge rows.")


if __name__ == "__main__":
    main()
