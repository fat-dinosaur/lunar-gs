"""Post hoc R303 falsification. Exact ray-order checks and rational decision bounds."""

from fractions import Fraction as F
from functools import cache
from itertools import product
from math import comb, factorial, prod

import depth


# Fixed after the main experiment, before evaluating this certificate.
N = 16
COEFF = tuple(F((-1)**j, (2*j + 1) * 2**j * factorial(j)) for j in range(N + 1))
PIXEL_BOUND = F(21, 25) / (2**(N + 1) * factorial(N + 1))
SCORE_BOUND = F(12, 5) * PIXEL_BOUND
TIE = F(1, 10**14)
GEOMETRY = {"oblique": (F(3, 2), F(-9, 20)), "mild": (F(1, 5), F(-2, 25))}
MASS = (F(1, 4), F(1, 2), F(1, 4))


@cache
def area(x):
    value = F(0)
    for c in reversed(COEFF):
        value = c + x * x * value
    return x * value


def ray_pixel(q, sign, h, b, scene):
    """Split the detector at all events, choose nearest hit in each open interval."""
    center = 4 * q + sign
    lo, hi = center - F(3, 10), center + F(3, 10)
    cuts = {lo, hi}
    for x in (-1, 1):
        p = x + q * (h + x * b)
        if lo < p < hi:
            cuts.add(p)
    edge = F(19, 4) + q * F(3, 2)
    if scene == "masked" and lo < edge < hi:
        cuts.add(edge)
    acc = F(0)
    events = sorted(cuts)
    for l, r in zip(events, events[1:]):
        p = (l + r) / 2
        x = (p - q*h) / (1 + q*b)
        hits = []
        if scene != "plane":
            hits.append((F(6), False))
        if scene == "plane" or abs(x) < 1:
            hits.append((h + b*x, abs(x) < 1))
        if scene == "masked" and p - q * F(3, 2) > F(19, 4):
            hits.append((F(3, 2), False))
        if min(hits)[1]:
            u, v = ((s - q*h) / (1 + q*b) for s in (l, r))
            assert -1 <= u < v <= 1
            acc += (r - l) * (area(v) - area(u)) / (v - u)
    value = F(2, 25) + F(21, 25) * acc / (hi - lo)
    assert 0 < value < 1
    return value


def mix(v):
    return sum(p * w for p, w in zip(v, MASS, strict=True))


def exact_choices(qs, scene):
    obs = tuple(product(range(4), repeat=4))
    scores = {k: [[] for _ in obs] for k in ("fixed", "pixel", "eye", "joint")}
    for i in range(-2, 3):
        h = 4 + F(i, 5)
        ps = [[ray_pixel(q, side, h, F(j, 5), scene)
               for q, side in product(qs, (-1, 1))] for j in (-3, 0, 3)]
        pmf = [[[comb(3, k) * p**k * (1 - p)**(3 - k) for k in range(4)]
                for p in row] for row in ps]
        for index, y in enumerate(obs):
            z = [[col[k] for col, k in zip(row, y)] for row in pmf]
            scores["fixed"][index].append(prod(z[1]) / 5)
            scores["pixel"][index].append(prod(mix(col) for col in zip(*z)) / 5)
            eyes = [mix(prod(row[j:j + 2]) for row in z) for j in (0, 2)]
            scores["eye"][index].append(prod(eyes) / 5)
            scores["joint"][index].append(mix(prod(row) for row in z) / 5)
    for key, table in scores.items():
        margins = []
        ties = 0
        predicted = []
        for row in table:
            top = max(row)
            gaps = [top - value for value in row]
            ties += gaps.count(0) > 1
            # A zero gap is allowed by the registered tolerance, not a strict winner.
            margins.append(min(g for g in gaps if g > 0))
            predicted.append(next(i for i, g in enumerate(gaps) if g <= TIE))
        yield key, tuple(predicted), min(margins), ties


def main():
    floor = {}
    ties = {}
    count = 0
    for view, qs in GEOMETRY.items():
        for scene in ("plane", "step", "masked"):
            full = depth.pixels(depth.projected_gaussian, view, scene, "G")
            forward, _ = depth.scores(full)
            for key, pred, gap, count_tied in exact_choices(qs, scene):
                floor[key] = min(gap, floor.get(key, 1))
                ties[key] = ties.get(key, 0) + count_tied
                count += len(pred)
                assert pred == depth.predict(forward[key])
    print(f"degree {2*N}, pixel error <= {float(PIXEL_BOUND):.9g}")
    print(f"threshold for positive gaps: {float(2*SCORE_BOUND + TIE):.14g}")
    for key, gap in floor.items():
        print(f"{key}: {ties[key]} tied, min positive gap {float(gap):.12g}")
    assert 2*SCORE_BOUND < TIE and min(floor.values()) > 2*SCORE_BOUND + TIE
    print(f"{count} decisions certified with registered ties and replayed")


if __name__ == "__main__":
    main()
