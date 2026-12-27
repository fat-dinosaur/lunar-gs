"""Recompute the fixed candidate sets and compare the positive finite bounds."""
import argparse
import csv
import io
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bounds import S, Box, multi, need, old_best, square, up

POWERS = (3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256, 512, 1024)
KS = (2, 3, 4, 5, 6)
DIGITS = 9
DEC = 10**DIGITS


def decimal(q):
    return ("-" if q < 0 else "")+str(abs(q)//DEC)+"."+str(abs(q) % DEC).zfill(DIGITS)


def show(v):
    return decimal(v.lo*DEC//S), decimal(up(v.hi*DEC, S))


def spacings(R, count):
    if R <= 4096:
        return range(1, R//count+1)
    return sorted({(i*R)//(16*count) for i in range(1, 17)}-{0})


def candidate(R, k, label):
    mode = "all" if R <= 4096 else "grid16"
    count = k if label == "multi" else k+1
    ls = spacings(R, count)
    best, hi = None, 0
    for ell in ls:
        val = (multi(R, [j*ell for j in range(k+1)]) if label == "multi"
               else square(R, k, ell))
        hi = max(hi, val.hi)
        if best is None or val.lo > best[0]:
            best = val.lo, ell
    need(best is not None, "no admissible spacings")
    lo, ell = best
    return Box(lo, hi), ell, mode, len(ls)


def emit_table(records):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(records[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return buf.getvalue().encode()


def run():
    chosen, cases = [], []
    for power in POWERS:
        R = 1 << power
        j, old, how = old_best(R)
        entry = dict(log2R=power, old_j=j, old_check=how)
        entry["old_lo"], entry["old_hi"] = show(old)
        for label in ("multi", "square"):
            found = []
            for k in KS:
                v, ell, mode, n = candidate(R, k, label)
                lo, hi = show(v)
                dlo, dhi = show(v-old)
                cases.append(dict(log2R=power, method=label, k=k, rule=mode, count=n,
                                  ell=ell, lower=lo, upper=hi, delta_lo=dlo, delta_hi=dhi))
                found.append((v, k, ell))
            v, k, ell = max(found, key=lambda t: t[0].lo)
            val = Box(v.lo, max(w.hi for w, _, _ in found))
            entry[label+"_k"], entry[label+"_ell"] = k, ell
            entry[label+"_lo"], entry[label+"_hi"] = show(val)
            entry[label+"_delta_lo"], entry[label+"_delta_hi"] = show(val-old)
        print(power, entry["old_hi"], entry["multi_lo"], entry["square_lo"],
              entry["multi_delta_lo"], entry["multi_k"], entry["square_k"], flush=True)
        chosen.append(entry)
    return {"results.csv": emit_table(chosen), "cases.csv": emit_table(cases)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true", help="create missing tables in this directory")
    args = parser.parse_args()
    for name, data in run().items():
        path = HERE/name
        if args.record and not path.exists():
            with path.open("xb") as out:
                out.write(data)
        need(path.read_bytes() == data, "table mismatch "+name)


if __name__ == "__main__":
    main()
