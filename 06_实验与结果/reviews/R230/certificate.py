"""R230. Check ranking and the half-runner rule for every admissible axial shift."""
import argparse
import csv
from hashlib import sha256
import io
from math import isqrt
from decimal import Decimal
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from enclosure import ROOT, grids, constants, need, np, NAMES

SCALE = 100_000_000
POINT = 100           # 1e-6 per ordinate, including quantisation
CURVE = 8750          # 0.07 * (1/10)^2 / 8 in units of 1e-8
PHASE = dict(a=slice(0, 49), b=slice(49, 85), j=slice(None))


def v(row):
    """n^2 times the centred mean square. Python integers from here on."""
    return len(row)*sum(t*t for t in row) - sum(row)**2


def limits(path):
    # For the linear chord H(t), ||H(t)||^2 >= min(V0,V1) - V(diff)/4
    # in the centred seminorm. This is a lower bound, not a quadratic fit.
    n = len(path[0])
    powers = [v(row) for row in path]
    lo = min(min(a, b) - (v([x-y for x, y in zip(u, w)])+3)//4
             for a, b, u, w in zip(powers[:-1], powers[1:], path[:-1], path[1:], strict=True))
    lower = max(0, isqrt(max(lo, 0))//n - POINT - CURVE)
    upper = isqrt(min(powers))//n + 1 + POINT
    return lower, upper


def weighted_ceil(a, b):
    return isqrt((49*a*a+36*b*b)//85)+1


def check_one(d, empirical):
    need(d.v.shape == (17, 5, 85) and d.mag < 2 and d.r < 5.e-7, "grid enclosure")
    scaled = np.rint(d.v*SCALE).astype(np.int64)
    need(np.max(np.abs(scaled/SCALE-d.v)) < 1.e-8, "quantisation")
    row = {}
    for tag, section in PHASE.items():
        bounds = [limits(scaled[:, i, section].tolist()) for i in range(5)]
        for label, (lower, upper) in zip(NAMES, bounds, strict=True):
            need(0 < lower <= upper, "invalid score enclosure")
            row[tag+"_"+label+"_lo"] = lower
            row[tag+"_"+label+"_hi"] = upper
        # True and +4 are 0 and 2, respectively. Check both strict gaps,
        # including the 1e-9 tie tolerance. Do not infer them from a fit.
        row[tag+"_first_gap"] = min(x[0] for x in bounds[1:]) - bounds[0][1]
        row[tag+"_second_gap"] = min(bounds[i][0] for i in (1, 3, 4)) - bounds[2][1]
        need(min(row[tag+"_first_gap"], row[tag+"_second_gap"]) > 1, "unresolved order")
        upper = bounds[2][1]
        # An optional consistency check of the published numerical comparison.
        need(Decimal(empirical[tag+"_second"])*SCALE <= upper, "runner inconsistency")
    # Both residuals <= half the per-phase runners would imply a pooled
    # upper bound. Subtract it from a lower bound valid for any candidate,
    # shift and common exposure. Extra one unit allows the fit tie tolerance.
    lower = min(row["j_"+label+"_lo"] for label in NAMES)
    runner = weighted_ceil(row["a_up4_hi"]+1, row["b_up4_hi"]+1)
    row["joint_min_lo"] = lower
    row["runner_pooled_hi"] = runner
    row["excess_lo"] = lower - (runner+1)//2
    row["ratio_lo_ppm"] = lower*1_000_000//runner
    need(row["excess_lo"] > 0 and row["ratio_lo_ppm"] > 500000, "unresolved refusal")
    return row


def make():
    constants()
    pinned = (
        (ROOT / "R201/directions.json", "7c13f774fa377949a6ff151190dbb5567026d971a14b49c2eca7fd33aaa65753"),
        (HERE / "decisions.csv", "ae96038490d8a7fd37b0a9e25b6784cf4ad195f95c9a4e35d0d10560838dfba7"),
    )
    for path, ref in pinned:
        need(sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == ref, "input hash")
    with (HERE/"decisions.csv").open(encoding="ascii", newline="") as fp:
        decisions = list(csv.DictReader(fp))
    avail = {(r["run"], int(r["j"]), r["material"]): r for r in decisions}
    need(len(avail) == len(decisions) == 72, "case count")
    out = []
    for run, n in (("locked", 3), ("dense", 5)):
        for j in range(12):
            for mat, d in grids(j, n):
                row = check_one(d, avail.pop((run, j, mat)))
                out.append(dict(run=run, j=j, material=mat, **row))
        part = [r for r in out if r["run"] == run]
        print(run, {k: min(r[k] for r in part) for k in
                    ("a_first_gap", "b_first_gap", "j_first_gap", "a_second_gap",
                     "b_second_gap", "j_second_gap", "excess_lo", "ratio_lo_ppm")})
    need(not avail, "missing cases")
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    return stream.getvalue().encode("ascii")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--create", action="store_true", help="create once, never replace")
    args = p.parse_args()
    data = make()
    file = HERE / "bounds.csv"
    if args.create:
        with file.open("xb") as f:
            f.write(data)
    else:
        need(file.read_bytes().replace(b"\r\n", b"\n") == data, "bounds differ")
    print(sha256(data).hexdigest())
