"""Run all deterministic checks. No input files, no randomness or dependencies."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

import plane
import stereo

G = (-2, -1, 0, 1, 2)


def five_rows(twice_y):
    """Original units are 1/2. Intersections of offset intervals require
    2(y_i-y_j) - 2(g_i-g_j)d = +/- 2. Denominators divide 24.
    Test every possible boundary and an interior point of each open cell.
    """
    intervals, start = [], None
    values = [24*y for y in twice_y]
    for j in range(-96, 97):
        a, b, _, d, e = sorted(v-j*g for v, g in zip(values, G, strict=True))
        feasible = min(d-a, e-b) <= 48
        if feasible and start is None:
            start = j
        if start is not None and (not feasible or j == 96):
            end = j if feasible else j-1
            assert start % 2 == end % 2 == 0
            intervals.append([F(start, 48), F(end, 48)])
            start = None
    return intervals


def linear():
    rows = [(0, -1, 0, 1, 4), (3, 0, 0, 0, 3), tuple(2*g for g in G),
            (-40, 40, -40, 40, -40)]
    samples = [five_rows(y) for y in rows]
    half = F(1, 2)
    assert samples == [[[0, 1]], [[-half, -half], [half, half]],
                       [[F(2, 3), F(4, 3)]], []]
    counts = {}
    for y in product(range(-2, 3), repeat=5):
        z = five_rows(y)
        counts[len(z)] = counts.get(len(z), 0) + 1
    assert 3125-counts[0] == 2857 and 3125-counts[0]-counts[1] == 514
    # Diameter and protected-envelope witnesses. Biases chosen to centre slopes.
    cases = []
    for k, bound in product((0, 1, 2, 3), (F(1, 3), half, F(3, 4), F(2))):
        n = max(5-2*k, 0)
        width = min(2*bound, F(2, n-1)) if n > 1 else 2*bound
        first, last = min(0, bound-width), min(bound, width)
        assert last-first == width and width-min(abs(last), abs(first)) == min(width, bound)
        mid = F(G[n-1]+G[0], 2) if n else F(0)
        predictions = [[(g-mid)*d for g in G] for d in (first, last)]
        y = [(x+z)/2 if i < n else (x if i < n+k else z)
             for i, (x, z) in enumerate(zip(*predictions))]
        for model in predictions:
            assert sum(abs(x-v) > half for x, v in zip(y, model)) <= k
        cases.append([k, bound, width, first, last])
    return dict(five_intervals=samples, grid_counts_by_components=counts,
                witnesses_k_D_W_d_dprime=cases)


def gaps():
    # No corruption, no measurement noise. A genuine stereo union with a hole.
    r, left = (1, 2, 1, 2, 1), (1, 2, 1)
    unknown = stereo.observed(r, left, 0, 0, 0, 1, 2)
    known = stereo.observed(r, left, 0, 0, 0, 1, 1)
    assert unknown == [[-1, F(-3, 4)], [F(3, 4), 1]]
    assert known == [[-1, -1], [1, 1]]
    threshold_sq = (1 + unknown[1][0])**2-1
    assert threshold_sq == F(33, 16)
    # Shared raw right errors: exact extrema suffice for a linear difference.
    discrepancies = []
    for errors in product((-1, 1), repeat=3):
        a, b, c = errors
        discrepancies.append(F(a+b, 2) - F(b+c, 2))
    assert max(discrepancies) == 1
    return dict(unknown=unknown, known=known, first_feasible_tau_squared=threshold_sq,
                shared_error_max_at_half=max(discrepancies))


def run():
    if not __debug__ or sys.version_info[:2] != (3, 12):
        raise SystemExit("use py312 with assertions enabled")
    values = dict(linear=linear(), both_images=stereo.test_observed(),
                  fixed_right_five=stereo.paired_five(), fixed_right_three=stereo.paired_three(),
                  gaps=gaps(), shared=plane.run())
    data = json.dumps(values, indent=2, default=str, ensure_ascii=False) + "\n"
    path = Path(__file__).with_name("result.json")
    if sys.argv[1:] == ["--write"]:
        path.write_text(data, encoding="utf-8", newline="\n")
    elif sys.argv[1:] or data != path.read_text(encoding="utf-8"):
        raise SystemExit("usage: audit.py [--write], or recorded output differs")
    print("R244: exact checks passed")


if __name__ == "__main__":
    run()
