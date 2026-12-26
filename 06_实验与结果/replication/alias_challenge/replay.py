"""Read-only replay of frozen predictions. Timing is deliberately excluded."""
from argparse import ArgumentParser
import hashlib
import os
from time import perf_counter

import numpy as np

from affine import images, nominal
from score import load
from search import METHODS, search


SMOKE = (0, 47, 72, 143, 144, 155, 156, 179)


def check(i, old):
    cameras, data = images(i)
    digest = hashlib.sha256()
    for image in data:
        digest.update(image.astype("<f4", copy=False).tobytes())
    if old["image_sha256"] != digest.hexdigest() or old["nominal"] != nominal(i):
        raise RuntimeError(f"image or nominal shift changed at {i}")
    result = search(cameras, data, rotation=i)
    for method in ("I", "B", "I4"):
        np.testing.assert_array_equal(old["coarse"][method], result["coarse"][method])
    for method in METHODS:
        saved = old["methods"][method]
        observed = result["methods"][method]
        for key in ("coarse_n", "fine_n"):
            if saved[key] != observed[key]:
                raise RuntimeError(f"candidate budget changed at {i}, {method}")
        np.testing.assert_allclose(saved["peaks"], observed["peaks"], rtol=0., atol=1.e-8)


def main():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != "1":
            raise RuntimeError("set CPU thread limits to 1")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    _, records = load()
    indices = range(len(records)) if args.all else SMOKE
    start = perf_counter()
    for i in indices:
        check(i, records[i])
    print(len(indices), "predictions verified in", round(perf_counter()-start, 2), "s")


if __name__ == "__main__":
    main()
