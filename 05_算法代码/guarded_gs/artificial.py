"""Fresh development-only profiles, exact image integrals, no prior inputs."""
from fractions import Fraction as F
from random import Random

import numpy as np


SEEDS = (173101, 173137)
CASES = dict(strong_mm=(-1, -1), strong_mp=(-1, 1), strong_pm=(1, -1), strong_pp=(1, 1),
             mid=(-1, 1), weak=(1, -1), flat=(-1, -1), rise=(1, -1))
N = 33
Q = 4096


def initial():
    y, x = np.indices((N, N))
    return .47+(x-16)/32+(y-16)/64


def _height(x, y, case):
    r = max(abs(x-16), abs(y-16))
    pit = F(7, 32)*min(8, max(0, 11-r))
    return F(3, 8)+(x-16)*F(1, 32)+F(y-16, 64)+(pit if case == "rise" else -pit)


def scoring(case):
    y, x = np.indices((N, N))
    truth = np.array([[_height(i, j, case) for i in range(N)] for j in range(N)], float)
    return truth, np.maximum(abs(x-16), abs(y-16))


def _line(seed, case, y):
    rng = Random(seed*64+y//4)
    gray = F({"mid": 6, "weak": 14, "flat": 16}.get(case, 3), 32)
    if rng.getrandbits(1):
        gray = 1-gray
    left = F(-12)+F(rng.randrange(8), 8)
    pieces = []
    while left < 40:
        right = left+rng.randint(1, 4)
        # All changes in height slope occur at integers. Split there too.
        cuts = [left]+[F(i) for i in range(int(left//1)+1, int(right//1)+1) if i < right]+[right]
        for a, b in zip(cuts, cuts[1:]):
            ha, hb = _height(a, y, case), _height(b, y, case)
            if max(abs(ha), abs(hb)) > 4 or 4*abs(ha-hb) > b-a or not 0 <= gray <= 1:
                raise ArithmeticError("outside construction contract")
            pieces.append((a, b, ha, hb, gray*Q))
        left, gray = right, 1-gray
    # Constant height and brightness continuation suffices outside this section.
    return pieces


def _boxes(line, slope, shift):
    # Independent exact overlap integral over complete boxes -1,...,33.
    width = [F(0)]*(N+2)
    mass = [F(0)]*(N+2)
    previous = None
    for a, b, ha, hb, gray in line:
        lo, hi = a+slope*ha+shift, b+slope*hb+shift
        if not lo < hi or previous is not None and lo != previous:
            raise ArithmeticError("projection discontinuity")
        previous = hi
        begin = max(-1, int((lo+F(1, 2))//1))
        end = min(N, int((hi+F(1, 2))//1))
        for j in range(begin, end+1):
            dt = min(hi, F(2*j+1, 2))-max(lo, F(2*j-1, 2))
            if dt < 0:
                raise ArithmeticError("box partition")
            width[j+1] += dt
            mass[j+1] += dt*gray
    if any(w != 1 for w in width):
        raise ArithmeticError("coverage loss")
    return mass


def generate(seed, case):
    shifts = CASES[case]
    codes = np.empty((2, N, N), np.int32)
    ideal = np.empty_like(codes, dtype=object)
    endpoints = 0
    for y in range(N):
        line = _line(seed, case, y)
        for view, slope in enumerate((F(-1, 2), F(1, 2))):
            raw = _boxes(line, slope, F(shifts[view], 16))
            for x, (l, m, r) in enumerate(zip(raw, raw[1:], raw[2:])):
                value = (l+6*m+r)/8
                up = (view+y+x) % 2
                if value.denominator == 1:
                    code = int(value)+(1 if up else -1)
                else:
                    code = int(value//1)+up
                if abs(code-value) > 1:
                    raise ArithmeticError("measurement bound")
                endpoints += int(abs(code-value) == 1)
                ideal[view, y, x] = m
                codes[view, y, x] = code
    return codes, ideal, endpoints
