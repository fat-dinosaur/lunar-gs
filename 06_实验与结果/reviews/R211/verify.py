"""Regenerate all R211 enclosures. Standard library, one process, read-only by default."""
import argparse
from io import StringIO
import csv
from model import HERE, D, old_checks
import arc
import bands
import robust
import witness


def pack(groups):
    b = StringIO()
    out = csv.writer(b, lineterminator="\n")
    out.writerow(["group", "quantity", "lower_x1e15", "upper_x1e15"])
    for section, row in groups.items():
        for name, x in row.items():
            out.writerow([section, name, *x.endpoints(15)])
    return b.getvalue()


def kernels(rows):
    b = StringIO()
    out = csv.writer(b, lineterminator="\n")
    keys = ("gap", "west", "east", "threshold", "factor1", "factor2")
    out.writerow(["case", "center", "other", "alpha", "half", "layers"]+
                 [k+s for k in keys for s in ("_lo_x1e15", "_hi_x1e15")])
    for r in rows:
        out.writerow([r[k] for k in ("name", "center", "other", "alpha", "half", "layers")]+
                     [x for k in keys for x in r[k].endpoints(15)])
    return b.getvalue()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups = {"geometry": old_checks(), **arc.run(), **witness.samples()}
    rows = bands.run()
    groups.update(robust.sweep(rows))
    assert groups["low"]["slack"].lo > 0 > groups["lock"]["slack"].hi
    assert groups["example"]["hill_old"].hi < D//100
    assert (groups["pure_lock"]["eps"].hi < groups["pure"]["lock_critical"].lo
            < groups["pure_low"]["eps"].lo < groups["pure"]["low_critical"].lo)
    for name, data in (("bounds.csv", pack(groups)), ("bands.csv", kernels(rows))):
        path = HERE/name
        if args.write:
            path.write_text(data, encoding="utf-8", newline="")
        assert path.read_text(encoding="utf-8") == data
        print(name, len(data.splitlines())-1, "rows checked")


if __name__ == "__main__":
    main()
