"""Post-disclosure limits of the three delivered E027 updates, in score space."""
import csv
from decimal import Decimal as D, getcontext
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SCR = HERE.parents[1] / "replication/E027/tables/scenes_01.csv"
SIG = "d2a98da05d70bf9dd99f89c16b02b7ee2f3e0fef67fd566daf5d5448c03bce15"
NAMES = ("full", "signed", "strict")
FAMILIES = ("crater", "rim", "rough")
MARGIN = D("1e-10")
MM = D(".001")
getcontext().prec = 70


def check(test, desc):
    if not test:
        raise ValueError(desc)


def verdict(x, base):
    a, p, b = D(base["a"]), D(base["b"]), D(x["b"])
    check(D(x["a"]) == a, "truth mismatch")
    step, gap = b - p, a - p
    error_gain = abs(gap) - abs(a - b)
    check(abs(step - D(x["B_gain_m"])) < D("1e-12"), "signed gain")
    check(abs(error_gain - D(x["amp_gain_m"])) < D("1e-12"), "absolute gain")
    if x["action"] == "0":
        check(step == 0 and x["b"] == base["b"], "stationary step")
    def win(key):
        gain = D(base[key]) - D(x[key])
        return gain > D("1e-8") and 100*gain >= D(base[key])
    ok = win("h") and win("d")
    same = ok and all(win(k) for k in ("inner_h", "inner_d", "p", "l"))
    check((int(ok), int(same)) == (int(x["useful"]), int(x["same"])), "threshold")
    up = step > MARGIN and error_gain > MARGIN
    negative = ok and 0 <= b < p <= a and (a-b)**2 - (a-p)**2 > D("1e-8")
    check(negative == bool(int(x["lossy"])), "lossy")
    return dict(useful=ok, good=ok and up, same=same, harms=negative,
                sign=gap*step > 0, gain=error_gain,
                subtle=0 < abs(step) <= MARGIN or 0 < abs(gap) <= MARGIN,
                mm=ok and error_gain >= MM,
                certified=ok and bool(x["amp_gain_lb_m"]) and D(x["amp_gain_lb_m"]) >= MM,
                delta=step)


def compute():
    raw = SCR.read_bytes()
    check(sha256(raw).hexdigest() == SIG, "scene table digest")
    cases = {}
    for r in csv.DictReader(StringIO(raw.decode("ascii"))):
        k = (int(r["group"]), r["family"], r["regime"])
        cell = cases.setdefault(k, {})
        check(r["method"] not in cell, "duplicate method")
        cell[r["method"]] = r
    check(len(cases) == 768, "cells")
    out = []
    for group in range(64):
        for f in FAMILIES:
            for regime in ("middle", "stress"):
                b = cases[group, f, regime]
                check(set(b) == set(NAMES) | {"plane"} and
                      len({r["case"] for r in b.values()}) == 1, "pairing")
                reviews = [verdict(b[m], b["plane"]) for m in NAMES]
                full, signed, strict = reviews
                s = lambda key: any(r[key] for r in reviews)
                active = any(r["delta"] != 0 for r in reviews)
                blocked = not s("sign")
                check(not s("good") or not blocked, "impossible witness")
                row = dict(case=b["plane"]["case"], group=group, family=f, regime=regime,
                           plane_below=D(b["plane"]["b"]) < D(b["plane"]["a"]),
                           tight=s("subtle"), no_change=not active, obstructed=blocked and active,
                           can_shrink=s("sign"), full_valid=full["useful"], full_loss=full["harms"],
                           loss_blocked=full["harms"] and blocked, full_gain=full["good"],
                           signed_gain=signed["good"], strict_gain=strict["good"], any_gain=s("good"),
                           extra_gain=s("good") and not full["good"], full_same=full["same"],
                           any_same=s("same"), extra_same=s("same") and not full["same"],
                           actual_mm=s("mm"), reported_mm=s("certified"),
                           unprotected_mm=s("mm") and not s("certified"),
                           strict_actual_mm=strict["mm"], strict_reported_mm=strict["certified"])
                out.append({k: int(v) if type(v) is bool else v for k,v in row.items()})
    check(len(out) == len({r["case"] for r in out}) == 384, "scene order")
    totals=[]
    for f in (*FAMILIES, "all"):
        subset = [r for r in out if r["family"] == f or f == "all"]
        row = dict(family=f, n=len(subset))
        for k in list(out[0])[4:]:
            row[k] = sum(r[k] for r in subset)
        check(row["no_change"] + row["obstructed"] + row["can_shrink"] == row["n"], "partition")
        totals.append(row)
    return out, totals


def main():
    check(sys.argv[1:] in ([], ["--record"]), "unexpected arguments")
    for (name, rows) in zip(("rays.csv", "totals.csv"), compute(), strict=True):
        buf = StringIO()
        csv_out = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
        csv_out.writeheader()
        csv_out.writerows(rows)
        b = buf.getvalue().encode("ascii")
        p = HERE / name
        if sys.argv[1:] and not p.exists():
            with p.open("xb") as f:
                f.write(b)
        check(p.read_bytes() == b, "archive differs")
    print(buf.getvalue(), end="")


if __name__ == "__main__":
    main()
