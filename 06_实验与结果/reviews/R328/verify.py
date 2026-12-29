"""只读 R328 公表，不导入估计器。分母、交错拟合、留出指标和事后分解。"""
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median, quantiles
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"counts"))
from check import verify

PAIRS = [(s, e) for s in "ABC" for e in ("left", "right")]
INTERVENTIONS = ("xp", "xm", "yp", "one")
FLAGS = {"R": "repeat", "X": "passed"}


def require(b, msg):
    if not b:
        raise ValueError(msg)


def same(text, value):
    return text == "" if value is None else math.isclose(float(text), value, abs_tol=1.e-9, rel_tol=0.)


def table(name, fields, count):
    with (HERE/f"{name}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(r[name] for name in fields.split()): r for r in rows}
    require(len(rows) == len(indexed) == count, name)
    return indexed


def label(r):
    return (int(r["i"])+int(r["j"]))%2


def check_cell(r):
    signal = float(r["signal"])
    level = "low" if signal < 8.19 else "strong" if signal >= 20.475 else "mid"
    require(level == r["level"], "texture threshold")
    if r["dx"]:
        fail = "peak" if float(r["score"]) < .2 else "gap" if float(r["gap"]) < .04 else (
            "closure" if float(r["closure"]) > .6 else "R")
        require(r["reason"] == fail, "gate priority")
    else:
        require(r["reason"] in {"constant", "edge", "flat", "far"}, "unknown failure")
    require((r["reason"] == "R") == (r["repeat"] == "1"), "repeat")
    ok = r["repeat"] == "1" and all(
        r["r_"+k] == "1" and float(r["e_"+k]) <= .20 for k in INTERVENTIONS)
    require(ok == (r["passed"] == "1"), "X")


def fits(data, models):
    ready = {}
    for (s, eye, group, mode, fold), record in models.items():
        source_eye = eye if mode == "cross" else {"left": "right", "right": "left"}[eye]
        train = [r for r in data[s, source_eye] if r[FLAGS[group]] == "1" and
                 (mode == "other" or label(r) == int(fold))]
        require(int(record["train_n"]) == len(train), "train count")
        enough = len(train) >= (6 if mode == "cross" else 12)
        for axis in ("dx", "dy"):
            value = median(float(r[axis]) for r in train) if enough else None
            require(same(record[axis], value), ("fit", record))
        ready[s, eye, group, mode, int(fold)] = enough
    return ready


def in_target(name, r):
    return (name == "all" or name == r["level"] or (name == "X" and r["passed"] == "1")
            or name == ("odd" if label(r) else "even"))


def outcomes(data, gains, validation, ready, recorded):
    for (s, eye, group, mode, feature, target), line in validation.items():
        chosen = [r for r in data[s, eye] if in_target(target, r)]
        require(len(chosen) == int(line["total"]), "target denominator")
        fit = lambda r: 2 if mode == "other" else (1-label(r) if mode == "cross" else label(r))
        expect = [ready[s, eye, group, "cross" if mode == "train" else mode, fit(r)] for r in chosen]
        require(int(line["n"]) == sum(expect), "model availability")
        if group != "X" or mode == "train":
            continue
        col = mode+("_mag" if feature == "magnitude" else "_sig")
        x, y = [], []
        for r, ok in zip(chosen, expect, strict=True):
            v = gains[s, eye, r["i"], r["j"]]
            require(bool(v[col]) == bool(v[col+"_vs_neg"]) == ok, "missing is not zero")
            if ok:
                x.append(float(v[col]))
                y.append(float(v[col+"_vs_neg"]))
        require(same(line["delta"], fmean(x) if x else None) and
                same(line["vs_reverse"], fmean(y) if y else None), "means")
        require(sum(t > 0 for t in x) == int(line["wins"]) and
                sum(t < 0 for t in x) == int(line["losses"]), "win/loss")
    for (s, eye) in PAIRS:
        for group in FLAGS:
            passed = True
            for mode in ("cross", "other"):
                key = (s, eye, group, mode, "magnitude")
                a = validation[key+("all",)]
                passed &= (int(a["n"]) == 414 and float(a["delta"]) >= .001 and
                           float(a["vs_reverse"]) > 0 and int(a["wins"]) > 207)
                if mode == "cross":
                    for t in ("even", "odd"):
                        row = validation[key+(t,)]
                        passed &= int(row["n"]) == 207 and float(row["delta"]) > 0
            require(passed == recorded[s][eye]["pass_"+group], ("decision", s, eye, group))
    for s in "ABC":
        require(recorded[s]["station_pass"] == all(recorded[s][e]["pass_X"] for e in ("left", "right")),
                "station outcome")


def show(cells, validation):
    print("level total R X R>1 X>1")
    for level in ("all", "strong", "mid", "low"):
        take = [r for r in cells if level in ("all", r["level"])]
        numbers = []
        for flag in FLAGS.values():
            v = [math.hypot(float(r["dx"]), float(r["dy"])) for r in take if r[flag] == "1"]
            numbers.append((len(v), sum(x > 1 for x in v)))
        print(level, len(take), *[a for a, b in numbers], *[b for a, b in numbers])
    print("intervention paired_R <=.20 median p95")
    for k in INTERVENTIONS:
        errors = [float(r["e_"+k]) for r in cells if r["repeat"] == r["r_"+k] == "1"]
        print(k, len(errors), sum(y <= .20 for y in errors), f"{median(errors):.6f}",
              f"{quantiles(errors, n=20, method='inclusive')[-1]:.6f}")
    print("R, A+C, eight station-eye-transfer settings: min,max direction/reverse/even/odd")
    for t in ("all", "strong", "low"):
        for f in ("magnitude", "signed"):
            rows = [r for (s, e, g, m, feature, target), r in validation.items()
                    if s in "AC" and g == "R" and m in ("cross", "other") and f == feature and t == target]
            require(len(rows) == 8 and all(int(r["n"]) == int(r["total"]) for r in rows), "complete transfer")
            x = [float(r["delta"]) for r in rows]
            b = [float(r["vs_reverse"]) for r in rows]
            series = (x, [a-q for a, q in zip(x, b)], [a-q/2 for a, q in zip(x, b)], [q/2 for q in b])
            print(t, f, *[f"[{min(y):.6f},{max(y):.6f}]" for y in series])


def main():
    verify(HERE/"cells.csv", HERE/"summary.csv")
    rows = table("cells", "station eye i j", 2484)
    gains = table("gains", "station eye i j", 2484)
    require(rows.keys() == gains.keys(), "cell identity")
    for row in rows.values():
        check_cell(row)
    data = {p: [r for key, r in rows.items() if key[:2] == p] for p in PAIRS}
    models = table("models", "station eye group mode fit_fold", 36)
    validation = table("validation", "station eye group mode feature target", 504)
    recorded = json.loads((HERE/"audit.json").read_text(encoding="utf-8"))["stations"]
    outcomes(data, gains, validation, fits(data, models), recorded)
    show(rows.values(), validation)
    print("R328 public checks OK")


if __name__ == "__main__":
    main()
