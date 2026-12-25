"""Offline checks on the exported synthetic numbers. Uses only the standard library."""
import hashlib
import json
import math
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest()


def near(x, y, tol=1.e-14):
    check(math.isfinite(x) and abs(x-y) <= tol, f"{x} != {y} within {tol}")


def recompute(row):
    low, high, mid = row["C_backgrounds"]
    dl, dh, dm = row["dC_backgrounds"]
    a = 1. + low - high
    da = dl - dh
    n = low/a
    dn = (dl - da*n)/a
    for key, value in dict(A=a, dA=da, N=n, dN=dn, C=mid, dC=dm).items():
        near(row[key], value)
    near(mid, low+.05*(1.-a), 2.e-6)
    near(dm, dl-.05*da, 2.e-6)


def audit(r):
    pin = json.loads((HERE/"lock.json").read_text("utf8"))
    env = r["environment"]
    check(env["ordered_sha256"] == pin["ordered_sha256"], "ordered.py")
    check(env["graphdeco"] == pin["rasterizer"] and env["glm"] == pin["glm"], "source versions")
    check(env["script_sha256"] == digest(HERE/"probe.py"), "probe script version")
    b = r["base"]
    g = b["official"]
    trace = b["trace"]
    for case in [b, *r["controls"].values()]:
        for key in ("official", "fp64", "fp32"):
            recompute(case[key])
    near(trace["C"], g["C"])
    near(trace["dC"], g["dC"])
    near(trace["T"], 1-g["A"], 2.e-6)
    near(trace["A_weights"], g["A"], 2.e-6)
    for key in ("C", "dC", "A", "dA", "N", "dN"):
        near(g[key], b["fp64"][key], 2.e-5)
    check(g["invariant"] and min(abs(g["dC"]), abs(g["dN"])) > .01, "main response")
    ids, active = trace["ids"], trace["active"]
    check(len(set(ids)) == len(ids) and len(set(active)) == 28, "contributors")
    check([i for i in ids if i in active] == active, "ordering")
    check(ids[trace["last"]-1] == active[-1], "last contributor ordinal")
    check(all(b["matches"]["fp64"].values()), "main mismatch")
    for row, eps in zip(r["steps"], (.004, .002, .001, .0005, .006, .01), strict=True):
        near(row["eps"], eps)
        v = (row["C"][1]-row["C"][0])/(2*eps)
        near(row["fd"], v)
        near(row["error"], v-g["dC"])
        for i, changed in enumerate(row["changed_active_sequences"]):
            seq = active if changed is None else changed
            check(row["membership_equal"][i] == (sorted(seq) == sorted(active)), "membership")
            check(row["against_zero"][i]["active"] == (seq == active), "fixed sequence")
        if eps in (.004, .002):
            near(v, g["dC"], 3.e-4)
            for flags in row["against_zero"] + row["against_fp64"]:
                check(all(flags.values()), "main finite difference crossing")
    check(r["decision"]["primary"], "published main decision failed")
    check([v["bits"] for v in r["threshold"]] == [998277248, 998277249, 998277250], "ULP sweep")
    check([v["active"] for v in r["threshold"]] == [[], [0], [0]], "gate equality")
    for entry in r["hand"]:
        near(entry["C"], entry["mirror"], 2.e-5)
        near(entry["dC"], entry["dmirror"], 2.e-5)
    check(r["hand"][1]["C"] > r["hand"][0]["C"], "Y convention")
    for r0 in r["steps"][-2:]:
        check(not r0["against_zero"][1]["ids"], "expected a change of order")


def compare(path):
    record = json.loads(path.read_text(encoding="utf8"))
    audit(record)
    print(path.name, digest(path), "internal checks OK")
    return record


if __name__ == "__main__":
    published = compare(HERE/"evidence.json")
    for other in sys.argv[1:]:
        repeated = compare(Path(other))
        exact = repeated == published
        for k in ("C", "dC", "A", "dA", "N", "dN"):
            near(published["base"]["official"][k], repeated["base"]["official"][k], 2.e-5)
        print("same parsed result:", exact, "main values within 2e-5: True")
