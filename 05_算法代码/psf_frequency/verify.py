"""Regression checks for the locked PF01 table and the interval witnesses."""
import argparse
import csv
from fractions import Fraction as F
import io
import math
import sys

from intervals import PI, UNIT, sincos, decay, span, box
from certificate import certify, load, rebuild


def check(ok, desc):
    if not ok:
        raise ArithmeticError(desc)


def arithmetic():
    # The reference constants below are only regression checks.
    check(PI.lo <= 3141592653589793238462643383 < PI.hi, "pi")
    for n in range(-4, 5):
        a, b = sincos(F(n, 4))
        for x, v in ((a, (0, 1, 0, -1)[n % 4]), (b, (1, 0, -1, 0)[n % 4])):
            check(x.lo <= v*UNIT <= x.hi, "quadrant")
    for m in range(-15, 16):
        for n in range(-6, 7):
            a, b = F(m, 13), F(n, 7)
            values = [(box(a)*box(b), a*b), (box(a)+box(b), a+b),
                      (box(a)-box(b), a-b)]
            if b > 0:
                values.append((box(a)/box(b), a/b))
            for enclosure, exact in values:
                check(enclosure.lo <= UNIT*exact <= enclosure.hi, "rational enclosure")
    for n in range(51):
        center = F(n-25, 9)
        delta = F(1, 1000)
        a, b = sincos(span(center-delta, center+delta))
        for x in (center-delta, center, center+delta):
            for c, v in ((a, math.sin(math.tau*x)), (b, math.cos(math.tau*x))):
                check(c.lo/UNIT-1e-14 <= v <= c.hi/UNIT+1e-14, "trig")
        x = F(n, 3)
        y = decay(x)
        check(y.lo/UNIT-1e-14 <= math.exp(-x) <= y.hi/UNIT+1e-14, "decay")


def inspect(summary, cert):
    import search
    check(summary["hashes"] == search.sources(), "source digests")
    check(not summary["failures"] and not summary["tests"]["failures"], "bank rejects")
    check(all(x["passed"] for x in summary["tests"]["derivatives"].values()), "derivatives")
    check(len(summary["kernel"]) == 11, "controls")
    for name, k in summary["kernel"].items():
        check(k["count"] == 432 and k["dpartition"] < 1.e-12, "quadrature")
        records = {g: a[name] for g, a in summary["counts"].items()}
        for label in ("n", "valid", "reversed", "zero", "failures", "pass25"):
            check(records["all"][label] == records["strong"][label]+records["weak"][label],
                  "weak partition")
            check(records["strong"][label] == sum(records[b][label] for b in search.BANDS),
                  "band partition")
        check(records["all"]["n"] == 39424 and records["strong"]["n"] == 20352, "denominator")
        check(records["strong"]["score_error"] < 1e-12, "decomposition")
    def encloses(interval, x):
        a, b = map(float, interval)
        check(a-1e-12 <= x <= b+1e-12, f"outside {a} {x} {b}")
    for key, proof in cert.items():
        witness = summary["witnesses"][key]
        t = witness["scene"]["sign"]*.02
        cov = proof["joint"]
        check(cov is not None and F(cov["radius"]) > 0, "joint interval")
        check(cov["truth"]["strong_02_to_03"], "strong interval")
        encloses(cov["truth"]["oracle_ratio"], witness["scene"]["oracle"]/t)
        for m, rec in cov["methods"].items():
            r = witness["methods"][m]
            encloses(rec["est_rms2"], r["estimate_j"]**2)
            for k, x in (("raw", r["d"]/t), ("corrected", r["no_bias"]/t),
                         ("real_J", r["real_J"]/t), ("gain", r["gain_j"])):
                encloses(rec["ratios"][k], x)
    print("Checked partitions, source digests, FD and center containment for", len(cert), "witnesses")


def repeat(summary):
    import search
    out, rows = search.sweep()
    check(out == summary, "summary replay")
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([search.HEADER, *rows])
    check((search.HERE/"frequency.csv").read_text(encoding="ascii") == buf.getvalue(), "frequency replay")
    print("Sweep exactly reproduced")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    arithmetic()
    summary, data = load("summary.json"), load("stencils.json")
    records = certify(summary, data)
    check(records == load("certificates.json"), "interval replay")
    inspect(summary, records)
    if args.full:
        repeat(summary)
        check(rebuild(summary) == data, "coefficient boxes")
        from audit import recount
        check(recount(summary) == load("paired.json"), "paired replay")
        print("All real-basis counts and paired signs reproduced")
    if sys.platform == "win32":
        import ctypes as c
        counters = (c.c_uint64*9)()
        counters[0] = c.sizeof(counters)
        if (c.sizeof(c.c_void_p) == 8 and c.windll.psapi.GetProcessMemoryInfo(
                c.c_void_p(-1), c.byref(counters), c.sizeof(counters))):
            print("Python peak working set (bytes)", counters[1])
    print("PF01 OK")


if __name__ == "__main__":
    main()
