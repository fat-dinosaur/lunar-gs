"""Frozen synthesis and output conventions for the sloping-surface experiment."""
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1]/"local"/"official_probe"
U, V, H, R, F = .8, .6, 30., 1.25, 46.875
K, Z0, G, B, OP = .37, .185, .15, .05, .18
STEPS = tuple(2.**-i for i in range(10, 17))
BINS = (4, 8, 16)
QS = (8, 16, 32)


def out():
    tag = sys.argv[1]
    if not tag.isidentifier() or not tag.isascii():
        raise ValueError(tag)
    path = CACHE/("slope_"+tag)
    path.mkdir(exist_ok=True)
    return path


def save(path, rows):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def designs():
    for n in BINS:
        for q in QS:
            for i in range(4):
                for j in range(4):
                    yield n, q, i, j


def label(n, q, i, j):
    return f"n{n:02}q{q:02}p{i}{j}"


def xy(n, i, j):
    a = np.arange(-2*n, 2*n+1)
    x, y = np.meshgrid((a+i/4.)/n, (a+j/4.)/n)
    ok = (abs(x) <= 2.) & (abs(y) <= 2.)
    return x[ok], y[ok]


def rays(q):
    a = (np.arange(q)+.5)/q-.5
    u, v = np.meshgrid(a, a)
    return u.ravel(), v.ravel()


def code(i):
    return .05+.85*((73*i) % 257)/256.
