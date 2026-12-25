"""Process-local limits set before importing NumPy. No persistent settings."""
import os
import sys

if "numpy" not in sys.modules:
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"):
        os.environ[key] = "1"
    os.environ["MKL_DYNAMIC"] = "FALSE"
