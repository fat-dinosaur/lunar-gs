"""Compare two independently committed E010 packages. No release material required."""
from argparse import ArgumentParser
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

import archive as a

ATOL = {"initial_m": 2.e-5, "height_m": 2.e-5, "valid": 0., "fitted": 2.e-6,
        "gain": 2.e-6, "bias": 2.e-6}
RTOL = 1.e-6


def distance(field, x, y):
    a.expect(x.shape == y.shape and x.dtype == y.dtype, "different output schema")
    xx, yy = np.asarray(x, float), np.asarray(y, float)
    delta = abs(xx-yy)
    tolerance = ATOL[field]+(0. if field == "valid" else RTOL)*np.maximum(abs(xx), abs(yy))
    return dict(max_abs=float(delta.max()), outside=int((delta > tolerance).sum()),
                count=x.size, exact=a.array_digest(x) == a.array_digest(y))


def compare(left, left_commitment, right, right_commitment, *, demo=False):
    mode = "demo" if demo else "formal"
    folders = tuple(map(a.clean, (left, right)))
    files = tuple(map(a.clean, (left_commitment, right_commitment)))
    for folder in folders:
        for f in files:
            a.separate(folder, f)
    pins = tuple(map(a.commitment, files))
    verified = [a.verified(p, mode, s, comparison=True) for p, s in zip(folders, pins, strict=True)]
    headers = [x[0] for x in verified]
    a.expect(headers[0]["job"]["input_sha256"] == headers[1]["job"]["input_sha256"],
             "different anonymous inputs")
    totals = {k: dict(max_abs=0., outside=0, count=0, exact_cases=0) for k in ATOL}
    failures, exact_files, exact_receipts = [], 0, 0
    for i, key in enumerate(a.keys(mode)):
        arrays, identities, hashes = [], [], []
        for path, h in zip(folders, headers, strict=True):
            entry = h["cases"][i]
            r, values = a.load(path/"cases"/key, h["job"], key, entry["receipt_sha256"],
                               comparison=True)
            arrays.append(values)
            identities.append((r["binding"]["identity"], r["binding"]["input_record"]))
            hashes.append(r["solutions_sha256"])
        a.expect(identities[0] == identities[1], "case assignment changed")
        exact_files += int(hashes[0] == hashes[1])
        exact_receipts += int(headers[0]["cases"][i] == headers[1]["cases"][i])
        failed = []
        for k, stats in totals.items():
            diff = distance(k, arrays[0][k], arrays[1][k])
            stats["max_abs"] = max(stats["max_abs"], diff["max_abs"])
            stats["exact_cases"] += int(diff["exact"])
            stats["count"] += diff["count"]
            stats["outside"] += diff["outside"]
            if diff["outside"]:
                failed.append(k)
        if failed:
            failures.append(dict(key=key, fields=failed))
    return dict(mode=mode, n=a.COUNTS[mode], commitments=list(pins),
                exact_prediction=pins[0] == pins[1], exact_receipts=exact_receipts,
                exact_solution_files=exact_files, within_tolerance=not failures,
                atol=ATOL, rtol_float=RTOL, fields=totals, failures=failures,
                runtime=[x["job"]["runtime"] for x in headers])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("left", "right", "left-commitment", "right-commitment"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--demo", action="store_true")
    report = compare(**vars(parser.parse_args()))
    print(a.encoded(report).decode(), end="")
    if not report["within_tolerance"]:
        raise SystemExit(1)
