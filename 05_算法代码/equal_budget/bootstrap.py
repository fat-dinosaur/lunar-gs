"""Set the numerical paths for a standalone single-process diagnostic only."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for k in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS",
          "BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["MKL_DYNAMIC"] = "FALSE"
os.environ["MKL_CBWR"] = "AVX2"
sys.path[:0] = [str(ROOT/"04_月球数据"),str(ROOT/"05_算法代码")]
