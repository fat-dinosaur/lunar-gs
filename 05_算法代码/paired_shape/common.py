"""For development scripts only. The predictor never imports this module."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MKL_CBWR"] = "AVX2"
os.environ["MKL_DYNAMIC"] = "FALSE"
REPLAY = ROOT / "06_实验与结果/replication"
sys.path[:0] = [str(ROOT / "04_月球数据"), str(ROOT / "05_算法代码"),
                str(REPLAY / "E026"), str(REPLAY / "E027")]


def scenes():
    # Only the public, deterministic dev path. No archive/commitment or file IO.
    from custody26 import inputs
    batch = inputs(bytes(range(32)), True)
    assert len(batch) == 48
    return sorted(((g, sample) for _, g, sample, _ in batch.values()),
                  key=lambda x: (x[0], x[1]["family"], x[1]["regime"]))
