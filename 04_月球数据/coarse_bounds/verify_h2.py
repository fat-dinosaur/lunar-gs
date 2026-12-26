"""Deterministic offline replay of the single L05 fit array and geometry tables."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

import numpy as np
import scipy
import spiceypy

import h2_fit as h2


def encode(rows):
    f = io.StringIO()
    out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                         lineterminator="\n")
    out.writeheader()
    for row in rows:
        out.writerow({k: format(v, ".12g") if isinstance(v, (float, np.floating)) else v
                      for k, v in row.items()})
    return f.getvalue()


def records(local):
    result = h2.run_fit(local, images=True)
    rows = []
    for cell in result["cells"]:
        row = {k: v for k, v in cell.items() if k not in ("images", "pair", "model")}
        if row["status"] == "ok":
            a = cell["images"]
            if (a.dtype != np.float32 or a.shape != (2, 64, 64)
                    or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1
                    or not h2.LOW+12.1 <= row["height_m"] <= h2.HIGH-12.1):
                raise AssertionError("invalid local result")
            row["images_sha256"] = h2.io.sha(a.tobytes())
            for i, pose in enumerate(cell["model"]["poses"]):
                np.testing.assert_allclose(pose["line"], cell["pair"].b[i, 1], rtol=0, atol=1.e-8)
                if pose["line_offset_px"] != h2.CFG["line_offsets_px"][i]:
                    raise AssertionError("wrong row offset")
        elif any(k in cell for k in ("images", "height_m", "model", "pair")):
            raise AssertionError("failed cell supplied local input")
        rows.append(row)
    if [(r["row"], r["col"], r["east_m"], r["north_m"]) for r in rows] != h2.enu_offsets():
        raise AssertionError("missing array position")
    files = {"affine.csv": encode(result["slopes"]), "widths.csv": encode(result["widths"]),
             "array.csv": encode(rows)}
    successful = [r for r in rows if r["status"] == "ok"]
    report = dict(id=h2.CFG["id"], role="fit", site=h2.CFG["array_site"],
                  h1_bundle=h2.io.bundle_sha256(), windows=result["windows"], n=len(rows),
                  status=Counter(r["status"] for r in rows), delivered=len(successful),
                  complete=len(successful) == len(rows),
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__,
                                spiceypy=spiceypy.__version__, cspice=spiceypy.tkvrsn("TOOLKIT")),
                  source_sha256={s: h2.sha(h2.HERE/s) for s in
                                 ("h2.json", "bounds.py", "h2_fit.py", "verify_h2.py")},
                  results_sha256={k: h2.io.sha(v.encode()) for k, v in files.items()})
    files["report.json"] = json.dumps(report, indent=2, allow_nan=False, sort_keys=True)+"\n"
    print(report["status"], report["delivered"], "/", report["n"])
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local", required=True, type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args()
    for key, value in records(args.local).items():
        path = h2.HERE/key
        if args.write:
            path.write_text(value, encoding="utf-8", newline="\n")
        elif value.encode() != path.read_bytes():
            raise SystemExit("record differs: "+key)
    print("fit-only H2 records written" if args.write else "PASS: fit-only H2 replay")
