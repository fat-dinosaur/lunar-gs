"""R306 registry replay and offline decomposition. Output only grouped statistics."""
import argparse
import csv
import io
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from locked import (HERE, OLD, SHAPE, LAMPS, ARMS, AXES, need, rows, setup, read_station,
                    addresses, edges)
from split import study


def original(out, s, ends):
    # U uses the 30-degree answer whenever it exists. This is not the fine union.
    for area, roi in s.regions.items():
        both = roi & s.ok[0] & s.ok[1]
        f, g = s.fine[:2]
        a = dict(site=s.site, area=area, q=int(roi.sum()), both=int(both.sum()),
                 only30=int((roi & s.ok[0] & ~s.ok[1]).sum()),
                 only270=int((roi & s.ok[1] & ~s.ok[0]).sum()),
                 none=int((roi & ~s.ok[2]).sum()))
        out["coverage"].append(dict(**a, union=int((roi & s.ok[2]).sum()),
            both_fine=int((roi & f & g).sum()), fine30_only=int((roi & f & ~g).sum()),
            fine270_only=int((roi & ~f & g).sum()), no_fine=int((roi & ~f & ~g).sum()),
            fineU=int((roi & s.fine[2]).sum())))
        for k, lamp in enumerate((*LAMPS, "U")):
            pair = s.site+"_"+lamp
            active = roi & s.ok[k]
            fine = roi & s.fine[k]
            links = edges(ends, fine)[0] if k < 2 else {}
            for method in ARMS:
                e = s.errors[k][method]
                row = dict(**a, pair=pair, method=method, n=int(active.sum()), n_f=int(fine.sum()),
                           n_g=int((roi & s.gross[k]).sum()), gross=int((abs(e[active]) > 1.).sum()),
                           fine_bad=int((abs(e[fine]) > 1.).sum()),
                           mae_mm=abs(e[active]).mean()*1000., mae_f_mm=abs(e[fine]).mean()*1000.)
                for name, (i, j) in links.items():
                    row[name+"_n"] = len(i)
                    row[name+"_mm"] = abs(e.ravel()[j]-e.ravel()[i]).mean()*1000. if len(i) else None
                out["replay"].append(row)


def compare(out):
    published = {(r["pair"], r["area"], r["method"]):r for r in rows(OLD/"trials.csv")}
    need(len(published) == 594 and len(out["replay"]) == 135, "published keys")
    err = 0.
    for row in out["replay"]:
        key = row["pair"], row["area"], row["method"]
        base = published[key]
        for k, x in row.items():
            if k in ("pair", "area", "site", "method"):
                continue
            if k.endswith("_mm"):
                err = max(err, abs(float(base[k])-x))
            else:
                need(int(base[k]) == x, (key, k))
    need(err <= 1.e-8, "E059 MAE")
    print("E059: 135 grouped rows, max absolute MAE difference in mm", err)
    ours = {(r["pair"], r["method"], r["axis"]):r for r in out["moments"] if r["scope"] == "single"}
    independent = rows(HERE/"check/check.csv")
    diff = []
    for r in independent:
        key = r["pair"], r["method"], r["axis"]
        u = ours[key]
        need(r["area"] == "lower" and int(r["n"]) == u["n"] and int(r["hit"]) == u["hit"], key)
        a = abs(u["mae_mm"]-float(r["mae_mm"]))
        b = abs(u["hit_sum_mm"]-float(r["hit_sum_mm"]))
        need(a <= 1.e-8 and b <= max(1.e-7, 1.e-10*u["hit_sum_mm"]), key)
        diff.append((a, b))
    need(len({(r["pair"], r["method"], r["axis"]) for r in independent}) == len(diff) == 120,
         "independent coverage")
    print("independent: 120 rows, max absolute MAE and hit sum difference in mm", np.max(diff, axis=0))


def encode(data):
    f = io.StringIO()
    cols = list(dict.fromkeys(k for r in data for k in r))
    w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for row in data:
        w.writerow({k:format(x, ".16g") if isinstance(x, (float, np.floating)) else x for k, x in row.items()})
    return f.getvalue().encode()


def compute(run, polar, write):
    start = monotonic()
    lock, ends = setup(run), addresses(SHAPE)
    out = {name:[] for name in ("coverage", "replay", "moments", "updates", "joint", "sharing")}
    for site in "ABC":
        s = read_station(run, polar, lock, site)
        original(out, s, ends)
        study(out, s, ends)
        del s
        print(site, "elapsed seconds", round(monotonic()-start, 2), flush=True)
    compare(out)
    for name, records in out.items():
        path = HERE/(name+".csv")
        data = encode(records)
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        need(path.read_bytes() == data, name+" mismatch")
        print(name, len(records), sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("polar", type=Path)
    parser.add_argument("--write", action="store_true", help="create missing tables only")
    args = parser.parse_args()
    compute(args.run.resolve(), args.polar.resolve(), args.write)
