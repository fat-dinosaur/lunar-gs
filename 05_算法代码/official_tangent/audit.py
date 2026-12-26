"""Offline arithmetic, fixed denominator and decision checks. No PyTorch dependency."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
SS = (.75, -.90)
TAU = (-.004, -.002, .002, .004)
CASES = ("main", "aa", "narrow", "normalized", "x")


def require(test, why):
    if not test:
        raise ValueError(why)


def near(a, b, tol=1e-14):
    require(abs(a-b) <= tol, f"{a} versus {b}")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def read(folder, name):
    with (folder/name).open("r", encoding="utf8", newline="") as f:
        return [dict((k, s if k in {"case", "kind", "failures", "ok", "ids", "active"}
                      else float(s) if s else None) for k, s in row.items()) for row in csv.DictReader(f)]


def check_view(row, physical):
    name = row["case"]
    xcase = name == "x"
    normalized = name == "normalized"
    p = physical[row["s"], .25 if name == "narrow" else .5, "x" if xcase else "y"]
    near(row["P"], p["P"])
    near(row["P32"], f32(p["P"]))
    near(row["g"], f32((row["P32"]-row["Cp"])/row["T"]))
    near(row["dP"], p["dP"])
    near(row["fd"], (row["hi"]-row["lo"])/.004)
    near(row["mix"], row["A"]*row["dN"])
    near(row["coverage"], (row["N"]-row["g"])*row["dA"])
    if normalized:
        near(row["J"], row["beta"]*row["dN"])
    else:
        near(row["J"], row["mix"]+row["coverage"]+row["decomposition"])
    ids, active = row["ids"].split(), row["active"].split()
    require(len(set(active)) == row["nactive"] and [i for i in ids if i in active] == active, "list")
    grad = row["J"]
    flags = {
        "integral": p["ok"] == "True",
        "anchor": row["C"] == row["P32"] and abs(row["P"]-row["C64"]) <= 1e-12,
        "calibration": .75 <= row["beta"] <= 1.25 if normalized else .05 <= row["g"] <= .95,
        "direction": (p["dP"]*grad > 0 and abs(grad) >= .005 and abs(p["dP"]) >= .0001
                      if xcase else grad >= .005 and p["dP"] <= -.0001),
        "explicit": abs(row["J64"]-grad) <= 2e-5 and row["J64"]*grad > 0,
        "fd": abs(grad-row["fd"]) <= 4e-4,
        "decomposition": abs(row["decomposition"]) <= 2e-6,
    }
    labels = set(row["failures"].split())
    require((labels-{"branch"}) == {k for k, ok in flags.items() if not ok}, "view check")


def check_pair(r, views):
    case, j, t = r["case"], r["j"], r["tau"]
    cams = [views[case, j, s] for s in SS]
    errors = {k for v in cams for k in v["failures"].split()}
    numerator = denominator = q0 = l0 = 0.
    for i, v in enumerate(cams):
        y = f32(r[f"target{i}"])
        near(y, r[f"sensor{i}"])
        diff = y-v["P32"]
        near(diff, r[f"r{i}"])
        numerator += diff*v["J"]
        denominator += v["J"]**2
        l0 += diff**2
        q0 += (v["P"]-r[f"target{i}"])**2
        if not r[f"fixed{i}"]:
            errors.add("path")
    if r["ulp"] <= 8:
        errors.add("ulp")
    step = numerator/denominator
    near(step, r["step"])
    near(abs(t), r["E0"])
    near(l0, r["L0"], 1.e-20)
    near(q0, r["Q0"], 1.e-20)
    require(abs(step) <= .01, "out of range")
    l1 = sum((r[f"after{i}"]-r[f"sensor{i}"])**2 for i in (0, 1))
    q1 = sum((r[f"physical{i}"]-r[f"target{i}"])**2 for i in (0, 1))
    e1 = abs(t-step)
    near(e1, r["E1"])
    near(l1, r["L1"], 1.e-20)
    near(q1, r["Q1"], 1.e-20)
    if l1 > .25*l0:
        errors.add("image")
    if not (step*t > 0 if case == "x" else step*t < 0):
        errors.add("step")
    if not (e1 <= .99*abs(t) if case == "x" else e1 >= 1.01*abs(t)):
        errors.add("height")
    if not (q1 <= .99*q0 if case == "x" else q1 >= 1.01*q0):
        errors.add("physical")
    require(errors == set(r["failures"].split()), "paired decision")


def check_main(path):
    summary = json.loads((path/"summary.json").read_text("utf8"))
    for name, digest in summary["tables"].items():
        require(hashlib.sha256((path/name).read_text("utf8").encode()).hexdigest() == digest, name)
    for name, digest in summary["input_code"].items():
        require(hashlib.sha256((HERE/name).read_text("utf8").encode()).hexdigest() == digest, name)
    raw = read(path, "physical.csv")
    phys = {(r["s"], r["w"], r["kind"]): r for r in raw}
    require(len(raw) == len(phys) == 8, "physical controls")
    for p in raw:
        require(p["max16_32"] <= 1e-10 and p["surface"] <= 1e-12, "physical accuracy")
        near(p["dP"], p["fd"], 1e-8)
        if p["w"] == 0:
            near(p["dP"], 0.)
    raw = read(path, "views.csv")
    views = {(v["case"], v["j"], v["s"]): v for v in raw}
    require(len(raw) == len(views) == 240, "view count")
    for v in raw:
        check_view(v, phys)
    pairs = read(path, "pairs.csv")
    index = {(r["case"], r["j"], r["tau"]): r for r in pairs}
    require(len(pairs) == len(index) == 480, "pair count")
    for case in CASES:
        rows = [index[case, j, t] for j in range(24) for t in TAU]
        for r in rows:
            check_pair(r, views)
        reasons = Counter(e for r in rows for e in r["failures"].split())
        count = sum(not r["failures"] for r in rows)
        phases = sum(all(not index[case, j, t]["failures"] for t in TAU) for j in range(24))
        s = summary["results"][case]
        require(count == s["count"] and phases == s["phases"] and s["total"] == 96, "denominator")
        require(s["failures"] == reasons and s["stable"] == (count >= 72 and phases >= 12), "reasons")
        print(f"{case}: {count}/96, {phases}/24 phases, {dict(reasons)}")


def diagnostic(folder):
    def fetch(name):
        with (folder/name).open("r", encoding="utf8") as f:
            return list(csv.DictReader(f))
    controls = fetch("single.csv")
    require(len(controls) == 8, "missing controls")
    for r in controls:
        x = float(r["sigma"])**2
        aa = int(r["aa"])
        expected = .5*x/(x+.3) if aa else .5
        j = x*.3/(30*(x+.3)**2) if aa else 0.
        shifted = j*(x+.3)**4/(x*(x+.6)**3)
        near(float(r["C"]), expected, 2.e-6)
        near(float(r["exact"]), j)
        near(float(r["shifted"]), shifted)
        near(float(r["J"]), shifted, 2.e-6 if aa else 1.e-7)
        if aa:
            require(abs(float(r["J"])-j) > 5.e-5, "expected AA discrepancy")
        for k, h in enumerate((.01, .02)):
            secant = (float(r[f"high{k}"])-float(r[f"low{k}"]))/(2*h)
            near(secant, j, 1.e-5)
            near(secant, float(r[f"fd{k}"]))
    matrix = fetch("aa.csv")
    require(len(matrix) == 48, "missing AA rows")
    for row in matrix:
        near(float(row["shifted"]), float(row["official"]), 2.e-5)
    print("single-splat 8/8, AA replay 48/48")


if __name__ == "__main__":
    check_main(HERE)
    diagnostic(HERE)
    for path in sys.argv[1:]:
        check_main(Path(path))
