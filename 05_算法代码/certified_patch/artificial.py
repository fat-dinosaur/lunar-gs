"""Fresh synthetic lines with continuous piecewise-affine height and brightness."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import pairwise
from random import Random

import numpy as np

SEEDS = (126037, 126067, 126089)
CASES = ("strong", "mid", "weak", "flat", "plus", "minus", "blur", "wrong")
N = 33
CAMERAS = (F(-1, 2), F(1, 2))
LEVELS = 4096


def center(seed):
    rng = Random(seed)
    return rng.randint(15, 17), rng.randint(15, 17)


def height(x, y, origin, name):
    if name in ("plus", "minus"):
        return F(2 if name == "plus" else -2)
    r = max(abs(x-origin[0]), abs(y-origin[1]))
    return -F(min(8, max(0, 11-r)), 4)


def material(seed, y, name):
    rng = Random(seed*128+y//4)
    periodic = name in ("plus", "minus")
    dark = F({"flat": 8, "mid": 3, "weak": 7}.get(name, 1), 16)
    value = dark if rng.getrandbits(1) else 1-dark
    x = F(-24)+F(rng.randrange(8), 8)+(2 if name == "minus" else 0)
    knots = []
    while x <= 54:
        knots.extend([(x-F(1, 16), value), (x+F(1, 16), 1-value)])
        value = 1-value
        x += 2 if periodic else rng.randint(1, 4)
    return knots


def profile(seed, name, y):
    # Terrain kinks all at integral x, material kinks at odd sixteenths.
    origin = center(seed)
    points = material(seed, y, name)
    grid = sorted({F(i) for i in range(-8, 41)} | {x for x, _ in points if -8 < x < 40})
    j = 0
    line = []
    for x in grid:
        while points[j+1][0] < x:
            j += 1
        (l, a), (r, b) = points[j:j+2]
        gray = a+(b-a)*(x-l)/(r-l)
        h = height(x, y, origin, name)
        if not (l <= x <= r and 0 <= gray <= 1 and abs(h) <= 4):
            raise ArithmeticError("invalid scene")
        if line and 4*abs(h-line[-1][1]) > x-line[-1][0]:
            raise ArithmeticError("slope limit")
        line.append((x, h, gray))
    # Constant continuation to either side is allowed.
    return line


def integrate(line, s, count=N):
    """Exact unit box integrals, including the left and right blur halos."""
    ray = [(x+s*h, gray) for x, h, gray in line]
    if any(l >= r for (l, _), (r, _) in pairwise(ray)):
        raise ArithmeticError("folding projection")
    answers = []
    j = 0
    for i in range(-1, count+1):
        lo, hi = F(2*i-1, 2), F(2*i+1, 2)
        area = covered = F(0)
        while ray[j+1][0] <= lo:
            j += 1
        while True:
            (l, a), (r, b) = ray[j:j+2]
            begin, end = max(lo, l), min(hi, r)
            if begin >= end:
                raise ArithmeticError("uncovered sensor")
            # Integral of a linear function from its midpoint value.
            area += (end-begin)*(a+(b-a)*(begin+end-2*l)/(2*(r-l)))
            covered += end-begin
            if r >= hi:
                break
            j += 1
        if covered != 1 or not 0 <= area <= 1:
            raise ArithmeticError("invalid integral")
        answers.append(area)
    return answers


def observe(seed, name):
    if name not in CASES:
        raise ValueError("unknown scene")
    blurred = name in ("blur", "wrong")
    codes = np.empty((2, N, N), dtype=np.int64)
    raw = sha256()
    for row in range(N):
        line = profile(seed, name, row)
        for k, s in enumerate(CAMERAS):
            area = integrate(line, s)
            for col, (l, m, r) in enumerate(zip(area, area[1:], area[2:])):
                sample = (l+6*m+r)/8 if blurred else m
                code = int(sample*LEVELS+F(1, 2))
                if abs(sample*LEVELS-code) > F(1, 2) or abs(sample-m) > F(int(blurred), 4):
                    raise ArithmeticError("integration/response budget")
                codes[k, row, col] = code
                raw.update((str(m)+";").encode("ascii"))
    budget = 1+(LEVELS//4 if name == "blur" else 0)
    return codes, np.maximum(codes-budget, 0), np.minimum(codes+budget, LEVELS), raw.hexdigest()


def scoring(seed, name):
    origin = center(seed)
    y, x = np.indices((N, N))
    z = np.array([[height(i, j, origin, name) for i in range(N)] for j in range(N)], float)
    radial = np.maximum(abs(x-origin[0]), abs(y-origin[1]))
    return z, None if name in ("plus", "minus") else radial
