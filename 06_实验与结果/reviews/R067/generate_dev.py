"""E021 public development only. Print one JSON record per request, no filenames."""
import json
import os
from pathlib import Path
import sys
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT/name) for name in ("04_月球数据", "05_算法代码", "02_高斯泼溅学习")]
from psf_affine_worlds.custody import _group
import psf_affine_cone as A
import psf_affine_dual as B
import numpy as np


def predict(y, z, eps):
    frames = np.array(y), np.array(z)
    for x in frames:
        x.setflags(write=False)
    a = A.comparisons(*frames, eps)
    cert = B.certify(*frames, eps)
    return dict(a=a, cert=cert)


if __name__ == "__main__":
    for g in range(4):
        for case, obj in enumerate(_group(bytes(range(32)), g)):
            if obj["case"] != case or obj["group"] != g:
                raise ValueError("development order")
            for m in (4, 8):
                y, z = [obj[f][8-m:9+m].tolist() for f in ("y", "z")]
                eps = obj["eps"]
                output = predict(y, z, eps)
                print(json.dumps(dict(id=[g, case, m], y=y, z=z, eps=eps, **output),
                                 allow_nan=False, sort_keys=True, separators=(",", ":")))
            if (case+1) % 54 == 0:
                print("predicted", g*432+2*(case+1), file=sys.stderr, flush=True)
