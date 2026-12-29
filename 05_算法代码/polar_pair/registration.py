"""Audit fixed-pixel correspondence across illuminations for each eye, no scans."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from shared import BASE, digest, inputs, store


def setup():
    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    cv.setRNGSeed(42)


def read(path):
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def gray(image):
    return np.rint(255 * np.sqrt(image.astype(np.float32) / 4095)).astype(np.uint8)


def mutual(a, b):
    if a is None or b is None or min(len(a), len(b)) < 2:
        return []

    def pairs(x, y):
        match = cv.BFMatcher().knnMatch(x, y, k=2)
        return {m.queryIdx: m.trainIdx for m, n in match if m.distance < .75 * n.distance}

    reverse = pairs(b, a)
    return [(i, j) for i, j in pairs(a, b).items() if reverse.get(j) == i]


def eye(a, b):
    extractor = cv.SIFT_create(nfeatures=8000, contrastThreshold=.01)
    ka, da = extractor.detectAndCompute(gray(a), None)
    kb, db = extractor.detectAndCompute(gray(b), None)
    matched = mutual(da, db)
    if not matched:
        return dict(n=0, near=0, tiles=0, passed=False)
    p = np.array([ka[i].pt for i, _ in matched])
    q = np.array([kb[j].pt for _, j in matched])
    d = np.linalg.norm(q - p, axis=1)
    near = d <= 2
    cells = np.floor(p[near] * [4, 3] / a.shape[::-1])
    tiles = len(np.unique(cells, axis=0))
    return dict(n=len(d), near=int(near.sum()), tiles=tiles,
                median_xy_px=np.median(q - p, axis=0).tolist(),
                median_px=float(np.median(d)), p90_px=float(np.percentile(d, 90)),
                passed=bool(len(d) >= 20 and np.median(d) <= 1 and tiles >= 4))


def acquire(run, station):
    left, pl, right, pr = inputs(run, station)
    a, b = read(left), read(right)
    for key in ("K", "baseline_m", "roi", "valid_left", "valid_right"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"{station}: inconsistent {key}")
    return a, b, read(pl)["disparity_px"], read(pr)["disparity_px"]


def audit(run, out):
    setup()
    result = dict(base_sha256=digest(BASE / "predictions.json"), opencv=cv.__version__,
                  numpy=np.__version__, stations={})
    for station in "ABC":
        a, b, _, _ = acquire(run, station)
        checks = {side: eye(a[side], b[side]) for side in ("left", "right")}
        print(station, checks, flush=True)
        result["stations"][station] = checks
    out.parent.mkdir(parents=True, exist_ok=True)
    store(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.run, args.out)
