"""E035 全量模拟。默认只比对，--save 只允许首次生成。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import os
import time

from schema import HEADERS, ROOT, encode


def generate():
    """返回 {表文件名: 规范字节}，不写文件。以独立进程调用。"""
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import scipy
    import laws
    import experiment

    print("NumPy", np.__version__, "SciPy", scipy.__version__, flush=True)
    prob, size = list(laws.finite()), list(laws.limits())
    cuts = defaultdict(list)
    for i, label, c, *_ in prob:
        cuts[i].append((label, c))
    hits, rank = [], []
    for i, levels in cuts.items():
        counts, histogram = experiment.run_case(i, levels)
        hits.extend(counts)
        rank.extend(histogram)
    return {name: encode(name, data) for name, data in
            (("finite.csv", prob), ("limits.csv", size),
             ("hits.csv", hits), ("ranks.csv", rank))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.save and any((ROOT / name).exists() for name in HEADERS):
        raise FileExistsError("Refusing to overwrite a recorded table")
    start = time.monotonic()
    tables = generate()
    bad = []
    for name, body in tables.items():
        print(name, sha256(body).hexdigest())
        if args.save:
            with (ROOT / name).open("xb") as f:
                f.write(body)
        elif (ROOT / name).read_bytes().replace(b"\r\n", b"\n") != body:
            bad.append(name)
    print("seconds", round(time.monotonic()-start, 2))
    if bad:
        raise ValueError(f"Replay differed for {bad}")


if __name__ == "__main__":
    main()
