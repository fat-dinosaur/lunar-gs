"""Supplementary orientation diagnostic. Never feed offsets into predictions."""
import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from registration import acquire, gray, setup
from shared import store


def field(raw):
    image = gray(raw)
    x = cv.Sobel(image, cv.CV_32F, 1, 0)
    y = cv.Sobel(image, cv.CV_32F, 0, 1)
    scale = x*x + y*y + 16**2
    return cv.merge(((x*x - y*y) / scale, 2*x*y / scale))


def tiles(a, b):
    a, b = field(a), field(b)
    row, col = np.indices((33, 33)) - 16
    remote = np.maximum(abs(row), abs(col)) >= 4
    result = []
    for v in range(32, 1184, 384):
        for u in range(400, 1904, 376):
            template = a[v+16:v+368, u+16:u+360]
            target = b[v:v+384, u:u+376]
            score = cv.matchTemplate(target, template, cv.TM_CCOEFF_NORMED)
            y, x = np.unravel_index(np.argmax(score), score.shape)
            result.append([int(x)-16, int(y)-16, float(score[y, x]),
                           float(score[16, 16]), float(score[remote].max())])
    return result


def audit(run, out):
    setup()
    result = {}
    for station in "ABC":
        a, b, _, _ = acquire(run, station)
        for side in ("left", "right"):
            key = station + "_" + side
            data = tiles(a[side], b[side])
            result[key] = data
            print(key, sum(max(abs(x), abs(y)) <= 1 for x, y, *_ in data),
                  sum(z > d for _, _, _, z, d in data), np.round(data, 3))
    store(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    audit(args.run, args.out)
