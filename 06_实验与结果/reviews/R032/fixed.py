"""Fixed, allow-listed Git inputs and byte-for-byte result replay."""
from fractions import Fraction as F
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import json
from pathlib import Path
from subprocess import check_output
import sys

HERE = Path(__file__).resolve().parent
A = "4a9c137957d576f59bb3243ca198362604923de5:01_基础知识/blur_certificate/"
B = "64beeb0c7f2b83cc1238188a7d9405589c4d841a:05_算法代码/certified_patch/"
FILES = {"proof.json": A, "risk.csv": B, "timing.csv": B, "predictions.csv": B}


def content(name):
    return check_output(["git", "show", FILES[name]+name], cwd=HERE.parents[2]).decode("utf-8")


def record(name, obj):
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    stream = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, default=str)+"\n"
    path = HERE/(name+".json")
    if sys.argv[1:] == ["--create"]:
        with path.open("xb") as handle:
            handle.write(stream.encode("utf-8"))
    else:
        assert not sys.argv[1:] and path.read_bytes() == stream.encode("utf-8"), name
    print("PASS", name, len(stream))
