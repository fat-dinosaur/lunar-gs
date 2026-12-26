"""One pass to image-only predictions. No truth queries or evaluation."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import scipy

from affine import DESIGN, bundles, images, nominal
from search import METHODS, search

BASE = Path(__file__).resolve().parent
MODULES = BASE.parents[2]/"05_算法代码"
sys.path.insert(0, str(MODULES))
from shift_consensus import fit_consensus


def checksum(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def sources():
    local = ("PROTOCOL.md", "affine.py", "kernels.py", "search.py",
             "predict.py", "score.py", "test_affine.py")
    return {**{name: checksum(BASE/name) for name in local},
            "consensus.py": checksum(MODULES/"shift_consensus"/"consensus.py")}


def proposals(records):
    outputs = []
    for label, group, indices in bundles():
        area = {}
        for method in METHODS:
            offsets, scores = (np.full((len(indices), 5), np.nan) for _ in range(2))
            for j, i in enumerate(indices):
                peaks = records[i]["methods"][method]["peaks"]
                for k, (_, line, score) in enumerate(peaks):
                    offsets[j, k] = line-records[i]["nominal"]
                    scores[j, k] = np.clip(score, -1., 1.)
            line = np.linspace(1000., 5000., len(indices))
            xy = np.column_stack((np.zeros(len(line)), line))
            r = fit_consensus(offsets, scores, line, xy, line_range=(1000., 5000.),
                              max_abs=35., max_drift=0., max_bad=3, min_groups=8,
                              separation=8., localization=1., jitter=0., limit=1.5)
            area[method] = dict(status=r["reason"], support=r["max_support"],
                                solution=r["offset_px"] if r["accepted"] else None)
        outputs.append(dict(label=label, group=group, indices=indices, estimates=area))
    return outputs


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError("set all CPU thread limits to 1")
    out = BASE/"predictions.jsonl"
    summary = BASE/"seal.json"
    if out.exists() or summary.exists():
        raise FileExistsError("predictions already present")
    before = sources()
    records = []
    start = perf_counter()
    with out.open("x", encoding="utf-8", newline="\n") as f:
        for i in range(len(DESIGN)):
            camera, data = images(i)
            identity = hashlib.sha256()
            for image in data:
                identity.update(image.astype("<f4", copy=False).tobytes())
            result = search(camera, data, rotation=i)
            result.update(index=i, nominal=nominal(i), image_sha256=identity.hexdigest())
            records.append(result)
            f.write(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
            if (i+1)%12 == 0:
                print(i+1, "pairs, seconds", round(perf_counter()-start, 2), flush=True)
                f.flush()
    groups = proposals(records)
    if sources() != before:
        raise RuntimeError("source files changed during prediction")
    seal = dict(count=len(records), sha256_lf=before, predictions_sha256_lf=checksum(out),
                bundles=groups, seconds=perf_counter()-start, numpy=np.__version__,
                scipy=scipy.__version__, python=sys.version.split()[0])
    with summary.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(seal, f, indent=2, allow_nan=False)
        f.write("\n")
    print("predictions and group estimates saved", flush=True)


if __name__ == "__main__":
    main()
