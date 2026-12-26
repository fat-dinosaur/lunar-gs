"""Read-only R085 verification, including independent service arithmetic and deletion search."""
from pathlib import Path
from fractions import Fraction as F
import sys
import json
import csv
from io import StringIO
from hashlib import sha256
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import (D, T, FOUR, OTHERS, INPUTS, HALF, EPS, PAD, CAPS, SIX,
                   HERE, EXP, check, run, encode)
from robust import build, band_bound, tv


def source(study):
    name, file, sha, ids, counts = INPUTS[study]
    p = json.loads((EXP/"protocols"/(study.split("-")[0]+".json")).read_bytes())
    check(name == p["location"] and list(ids) == p["orbits"] and len(ids) == p["required_orbits"],
          "protocol tracks")
    check(counts == (p["same"], p["cross"]) and p["cap_m"] == list(CAPS) and
          p["gain_gt_m"] == 0.01 and p["leave_one_gt_m"] == 0 and p["minimum_coverage"] == 0.5
          and p["nominal_disk_m"] == 5, "protocol thresholds")
    check(set(p["methods"]) == set(OTHERS) | {T} and T not in SIX, "estimator roster")
    pairs = {pair["comparator"] if pair["candidate"] == T else pair["candidate"]
             for pair in p["contrasts"] if pair["mask"] == "common"
             and T in (pair["candidate"], pair["comparator"])}
    check(pairs == (set(FOUR) if study == "E022" else {"p_gs"}), "status of tests")
    raw = (EXP/file).read_bytes().replace(b"\r\n", b"\n")
    check(sha256(raw).hexdigest() == sha, "public hash")
    return {(int(row["orbit"]), row["method"]): row for row in csv.DictReader(StringIO(raw.decode()))
            if (row["mask"], row["kind"], row["readout"]) == ("common", "same", "disc")}


def verify_subsets(g, p, ids, rows, entry):
    # Independent subset sums by low-bit recursion. No sorted or greedy search.
    n = len(g)
    sizes = [0]*(1 << n)
    scores, masses = [0]*(1 << n), [0]*(1 << n)
    counted = {"any": [n]*3, "contiguous": [n]*3, "supported": [n]*2}
    unit = 10**12
    v, w = [[round(unit*x) for x in arr] for arr in (g, p)]
    for mask in range(1, 1 << n):
        bit = mask & -mask
        j = bit.bit_length()-1
        rest = mask-bit
        scores[mask] = s = scores[rest]+v[j]
        masses[mask] = a = masses[rest]+w[j]
        sizes[mask] = k = sizes[rest]+1
        if k == n:
            continue
        missing = ((1 << n)-1) ^ mask
        seq = missing//(missing & -missing)
        contiguous = (seq & (seq+1)) == 0
        for index, fail in enumerate((s <= (10*unit+2000000)*k, s <= 2000000*k,
                                      a < (unit//2-1000)*k)):
            if fail:
                for tag in ("any", "contiguous"):
                    if tag == "any" or contiguous:
                        counted[tag][index] = min(counted[tag][index], n-k)
        if a > (unit//2+1000)*k and k >= 2:
            for index, level in enumerate((10, 0)):
                if s < (level*unit-2000000)*k:
                    counted["supported"][index] = min(counted["supported"][index], n-k)
    for row in rows:
        expected = [row[key] or n for key in ("loss10_n", "loss0_n", "coverage_n")]
        check(counted[row["omission"]] == expected, "adversarial deletion")
    check(counted["supported"] == [entry["lose10_n"] or n, entry["lose0_n"] or n],
          "coverage-conditioned deletion")


def crosscheck(data):
    for study, (_, _, _, ids, _) in INPUTS.items():
        panel = source(study)
        n = len(ids)
        p = [F(panel[j, T]["available_mass"])*n for j in ids]
        for method in OTHERS:
            def select(key):
                return [x for x in data[key] if x["study"] == study and x["comparator"] == method]
            row, = [x for x in select("conditions") if (x["kind"], x["readout"], x["mask"]) ==
                    ("same", "disc", "common")]
            for c in CAPS:
                field = "service"+str(c)
                g = [1000*(F(panel[j, method][field])-F(panel[j, T][field])) for j in ids]
                check(abs(sum(g)/n-F(row["g"+str(c)+"_mm"])) < F(1, 10**6), "fee reconstruction")
                if c == 5:
                    check(abs(sum(g)/sum(p)-F(row["cond_c5_mm"])) < F(1, 10**6), "conditioning")
                    check(min((sum(g)-x)/(n-1) for x in g) > 0 and sum(g) > 10*n
                          and sum(p)*2 >= n and min(p) > 0 and row["gate5"] == "pass", "C5 decision")
            # Displayed service values have different rounding. Use unrounded decimal
            # observed contributions and printed p for the boundary-sensitive stress.
            u = [1000*(F(panel[j, method]["observed5"])-F(panel[j, T]["observed5"])) for j in ids]
            r = [F(panel[j, T]["coverage"]) for j in ids]
            verify_subsets(u, r, ids, select("deletions"), select("robustness")[0])
    print("2 protocols, 18 nominal pairs, all nonempty subsets OK")


def synthetic():
    # Identical marginal losses, means, RMSE, caps and supports. Different win counts.
    t = [0, 10, 20]
    a, b = [1, 11, 21], [21, 1, 11]
    check(sorted(a) == sorted(b) and [sum(x > y for x, y in zip(c, t)) for c in (a, b)] == [3, 1],
          "marginal counterexample")
    check(tv([D(0), D(2)], HALF) == D("0.25") and tv([D(1), D(2)], HALF) is None, "weight test")
    # Synthetic orbit losses in m, varying support and tails. No measured readings.
    A = [[0, 1, 4, 35], [2, 3, 17, 19], [1, 1, 6, 29]]
    B = [[0, 1, 2, 22], [1, 7, 9, 13], [2, 2, 6, 31]]
    def rate(v, c):
        return D(1000)*sum(min(t, c) for t in v)/5
    def simulate(matrix):
        return [{"observed"+str(c): rate(v, c)/1000 for c in CAPS} for v in matrix]
    for i in (1, 2):
        floor, _, loo = band_bound(simulate(A), simulate(B), i)
        for j in range(20*CAPS[i-1], 20*CAPS[i]+1):
            c = D(j)/20
            gain = [rate(a, c)-rate(b, c) for a, b in zip(A, B)]
            check(floor <= sum(gain)/3+EPS and loo <= (sum(gain)-max(gain))/2+EPS, "cap bound")
    print("synthetic billing, transport and pairing checks OK")


if __name__ == "__main__":
    data = run()
    data["robustness"] = build()
    for key, values in data.items():
        check((HERE/(key+".csv")).read_bytes().replace(b"\r\n", b"\n") == encode(values), key)
    synthetic()
    crosscheck(data)
    print("read-only replay OK")
