"""E042 rectified photographic inputs only, no other data roles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from direction import np, cv, evaluate, summary, station

HERE = Path(__file__).parent
KEYS = {"left", "right", "K", "baseline_m", "valid_left", "valid_right", "roi"}
EYES = ("left", "right")
MASK = np.zeros((1216, 1936), bool)
MASK[32:1184, 400:1904] = True


def load(root, pose, lamp, eye):
    if pose not in tuple("ABC") or lamp not in (30, 270) or eye not in EYES:
        raise ValueError("input role")
    path = root / f"{pose}_{lamp}.npz"
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) != KEYS or not np.array_equal(f["roi"], MASK):
            raise ValueError("input schema")
        a, v = f[eye], f["valid_"+eye]
        meta = dict(K=f["K"].tolist(), baseline_m=float(f["baseline_m"].item()))
    if a.shape != MASK.shape or a.dtype != np.uint16 or a.max() > 4095 or v.shape != a.shape or v.dtype != bool:
        raise ValueError("image")
    return a, v, meta


def main(root, save):
    data = dict(versions=dict(python=platform.python_version(), numpy=np.__version__, cv=cv.__version__),
                hashes={}, results={})
    for pose in "ABC":
        for lamp in (30, 270):
            path = root / f"{pose}_{lamp}.npz"
            data["hashes"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    ledger = []
    for x, y in ("AA", "BB", "CC", "AB", "BC", "CA"):
        result = {}
        for eye in EYES:
            a, v, ka = load(root, x, 30, eye)
            b, w, kb = load(root, y, 270, eye)
            if ka != kb or data.setdefault("metadata", ka) != ka:
                raise ValueError("calibration differs")
            pool, rows = evaluate(a, b, valid=v & w)
            s = summary(pool, rows)
            s["mask_diff"] = int(np.count_nonzero(v != w))
            s["photo"] = {k: [sum(r["ok"] for r in rows if r["photo"] == k),
                              sum(r["photo"] == k for r in rows)] for k in ("dark", "clip", "rest")}
            result[eye] = s
            for r in rows:
                ledger.append([x+y, eye, r["x"], r["y"], r["tile"], r["photo"], int(r["valid"]),
                               int(r.get("interior", False)), int(r["ok"]),
                               *(f'{r[k]:.6f}' if k in r else "" for k in ("score", "margin", "back", "scales")),
                               *([f"{p:.6f}" for p in r["d"]] if r["ok"] else ("", ""))])
            print(x+y, eye, s["count"], s["tiles"], s["d"], pool, flush=True)
        result["joint"] = station([result[k] for k in EYES])
        data["results"][x+y] = result

    import io
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow("pair eye x y tile photo complete interior accepted score margin back scales dx dy".split())
    writer.writerows(ledger)
    out = {"images.json": json.dumps(data, indent=2, allow_nan=False)+"\n", "cells.csv": stream.getvalue()}
    for name, blob in out.items():
        if save:
            with (HERE/name).open("x", encoding="utf-8", newline="\n") as f:
                f.write(blob)
        elif blob != (HERE/name).read_text(encoding="utf-8"):
            raise ArithmeticError(name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    main(args.inputs, args.save)
