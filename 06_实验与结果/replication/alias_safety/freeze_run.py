"""Freeze image-only streams, votes and decisions before any truth scoring."""
import hashlib
import json
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
import scipy

from archive import BASE, checksum, fit_consensus, parent_sources, search
from confirmation import DESIGN, bundles, images, nominal
from evidence import freeze
from rules import evaluate


RAW = BASE/"predictions.jsonl"
SEAL = BASE/"seal.json"


def sources():
    names = ("PROTOCOL.md", "archive.py", "evidence.py", "rules.py", "confirmation.py",
             "freeze_run.py", "evaluate_holdout.py", "test_safety.py")
    return dict(local={p: checksum(BASE/p) for p in names}, previous=parent_sources())


def identity(arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(a.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def match(i):
    cameras, data = images(i)
    result = search(cameras, data, rotation=i)
    return dict(index=i, nominal=nominal(i), image_sha256=identity(data),
                methods={name: dict(peaks=item["peaks"]) for name, item in result["methods"].items()},
                coarse=result["coarse"])


def consensus(rows):
    groups = []
    for indices in bundles():
        estimates = {}
        for method in ("I4", "Bjoint"):
            q = np.full((12, 5), np.nan)
            score = np.full_like(q, np.nan)
            for j, i in enumerate(indices):
                for k, point in enumerate(rows[i]["methods"][method]["peaks"]):
                    q[j, k] = point[1]-rows[i]["nominal"]
                    score[j, k] = np.clip(point[2], -1., 1.)
            line = np.linspace(1000., 5000., 12)
            xy = np.column_stack((line, np.zeros_like(line)))
            result = fit_consensus(q, score, line, xy, line_range=(1000., 5000.),
                                   max_abs=35., max_drift=0., max_bad=3, min_groups=8,
                                   separation=8., localization=0.92, jitter=0.08, limit=1.5)
            estimates[method] = dict(reason=result["reason"], support=result["max_support"],
                                     solution=result["offset_px"] if result["accepted"] else None)
        groups.append(dict(indices=indices, estimates=estimates))
    return groups


def estimate(rows):
    grouped = consensus(rows)
    lookup = {i: g["estimates"] for g in grouped for i in g["indices"]}
    for i, row in enumerate(rows):
        row["decision"] = evaluate(row, lookup[i])
    return grouped


def check_threads():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError("set CPU thread limits to 1")


def load():
    subprocess.run(["git", "ls-files", "--error-unmatch", RAW.name, SEAL.name],
                   cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", RAW.name, SEAL.name],
                   cwd=BASE, check=True)
    seal = json.loads(SEAL.read_text(encoding="utf-8"))
    if sources() != seal["sha256_lf"] or checksum(RAW) != seal["prediction_sha256_lf"]:
        raise RuntimeError("source or prediction changed")
    rows = [json.loads(s) for s in RAW.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(DESIGN) or [r["index"] for r in rows] != list(range(len(rows))):
        raise RuntimeError("unexpected sample set")
    old = [r.pop("decision") for r in rows]
    groups = estimate(rows)
    if (groups != seal["groups"] or
            json.loads(json.dumps([r["decision"] for r in rows], allow_nan=False)) != old):
        raise RuntimeError("vote or decision changed")
    return seal, rows


def main():
    check_threads()
    if RAW.exists() or SEAL.exists():
        raise FileExistsError("record exists")
    frozen = sources()
    start = perf_counter()
    rows = []
    for i in range(len(DESIGN)):
        rows.append(match(i))
        freeze(rows[-1])
        if (i+1) % 12 == 0:
            print(i+1, "pairs in", round(perf_counter()-start, 2), "s", flush=True)
    matched = perf_counter()
    groups = estimate(rows)
    done = perf_counter()
    if frozen != sources():
        raise RuntimeError("source changed")
    with RAW.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
    seal = dict(sha256_lf=frozen, prediction_sha256_lf=checksum(RAW), groups=groups,
                count=len(rows), imaging_and_matching=matched-start, decisions=done-matched,
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__)
    with SEAL.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(seal, f, allow_nan=False, indent=2)
        f.write("\n")
    print("prediction records saved, scoring has not run", flush=True)


if __name__ == "__main__":
    main()
