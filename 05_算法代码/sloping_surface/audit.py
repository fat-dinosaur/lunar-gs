"""Offline arithmetic verification of the published tables with the standard library."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def check(value, why):
    if not value:
        raise ValueError(why)


def equal(a, b, tol=1e-13):
    check(abs(a-b) <= tol, f"{a} versus {b}")


def read(path, name):
    with (path/name).open(encoding="utf8") as f:
        return [{k: v if k in ("key", "reasons", "active") else float(v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def verify(path):
    report = json.loads((path/"report.json").read_text("utf8"))
    for key, expected in report["sha256"].items():
        check(hashlib.sha256((path/key).read_text("utf8").encode()).hexdigest() == expected, key)
    cpu, gpu, cells, fd = [read(path, name+".csv") for name in ("cpu", "gpu", "cells", "steps")]
    check(len(cpu) == len(gpu) == len(cells) == 144 and len(fd) == 1008, "grid")
    names = [f"n{n:02}q{q:02}p{i}{j}" for n in (4, 8, 16) for q in (8, 16, 32)
             for i in range(4) for j in range(4)]
    physics = {a["q"]: a for a in read(path, "physics.csv")}
    for p in physics.values():
        equal(p["decimal_fd"], p["Dp"], 1e-12)
        check(p["Dp"] < 0 and p["slit"] == p["constant"] == 0 and p["color"] == -p["reverse"],
              "plane reference")
    for k, (c, g, d) in enumerate(zip(cpu, gpu, cells, strict=True)):
        key = names[k]
        check(c["key"] == g["key"] == d["key"] == key, key)
        equal(c["Do"], c["Dshape"]+c["Dcenter"])
        equal(c["Do"], c["Dlocal"]+c["Dfront"])
        equal(g["slope"], g["center"]+g["shape"])
        equal(c["Do"]-c["Dinf"], c["transp"]+c["remainder"]+c["aperture"])
        equal(c["Dp"], physics[c["q"]]["Dp"])
        equal(c["A"]+c["T"], 1.)
        check(c["control_error"] < 1.e-12, "colour")
        series = fd[7*k:7*k+7]
        for power, diff in enumerate(series, 10):
            check(diff["key"] == key and diff["power"] == power, "step order")
            equal(diff["step"], 2.**-power)
            equal(diff["err_o"], abs(diff["ordered"]-c["Do"]))
            equal(diff["err_u"], abs(diff["plain"]-c["Du"]))
        err = max(max(a["err_o"], a["err_u"]) for a in series[-2:])
        backend = abs(g["slope"]-c["Do"])
        tau = max(5*max(err, backend), .10*abs(c["Dp"]))
        equal(tau, d["tau"])
        flags = {
            "event": any(a["events"] for a in series[-2:]),
            "unsafe": any(a["invalid"] for a in series[-2:]),
            "precision": err > 1e-6, "official": backend > 2e-5,
            "signals": max(d[a] for a in ("max_red", "max_A", "max_tag", "max_T", "T_replay")) > 2e-5,
            "support": any(d[a] for a in ("visibility", "tied", "last_mismatch"))
        }
        reject = {k for k in flags if flags[k]}
        check(reject == set(d["reasons"].split()) and d["valid"] == (not reject), "rejection")
        check(d["passed"] == (not reject and c["Do"] > tau and c["Du"] < -tau), "paired decision")
    winners = [[i, j] for i in range(4) for j in range(4)
               if all(d["passed"] for d in cells if d["ix"] == i and d["iy"] == j
                      and d["n"] >= 8 and d["q"] >= 16)]
    check(winners == report["passing_phases"], "phase set")
    mid = sum(j == 0 for _, j in winners)
    check(report["stable"] == (len(winners) >= 12 and mid >= 3), "primary")
    print(f"{sum(int(d['valid']) for d in cells)}/144 valid, {len(winners)}/16 phases, {mid}/4 midline")
    print(dict(Counter(reason for d in cells for reason in d["reasons"].split())))
    for w in read(path, "continuum.csv"):
        equal(w["coefficient"], (w["local"]-w["surface"])/w["sigma"]**2)
        equal(w["theory"], 4*.8**2/(30-.185))
        check(w["err"] <= 1.e-9 and (w["n"] < 32 or abs(w["relative"]) <= .02), "continuous limit")
    post = read(path, "cross.csv")
    check(len(post) == len({(w["q"], w["b"], w["ix"], w["iy"]) for w in post}) == 96, "crossover")
    baseline = {(w["q"], w["ix"], w["iy"]): w for w in cpu if w["n"] == 16}
    for w in post:
        c = baseline[w["q"], w["ix"], w["iy"]]
        if w["q"] == w["b"]:
            equal(w["gated"], c["Do"])
            equal(w["gated_plain"], c["Du"])
        check(w["err"] <= 1e-7 and w["physical"] < 0, "smooth controls")
        check((w["smooth"] > 0) == (w["b"] == 16), "filter sign")
    print("Post hoc derivative checks OK")
    return gpu


if __name__ == "__main__":
    source = verify(HERE)
    for f in sys.argv[1:]:
        other = verify(Path(f))
        print("Max change in CUDA derivatives:", max(abs(x["slope"]-y["slope"])
              for x, y in zip(source, other, strict=True)))
