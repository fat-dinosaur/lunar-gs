"""R026. Exact rational checks for artificial profiles. Standard library, one thread, no file I/O."""
from fractions import Fraction as F
from itertools import product
import json


def check(condition):
    if not condition:
        raise AssertionError("failed exact check")


def render(parts, slope, left, right, background=0):
    """Direct sensor-coordinate overlap. Each part is (dx, dh, grey), with x0=h0=0."""
    total, covered = F(0), F(0)
    x, h = F(0), F(0)
    for dx, dh, color in parts:
        u = x - slope*h
        x, h = x + dx, h + dh
        v = x - slope*h
        check(u <= v and 0 <= color <= 1)
        overlap = max(F(0), min(v, right) - max(u, left))
        covered += overlap
        total += color*overlap
    return total + (right-left-covered)*background, covered


def enumerate_moments():
    """Enumerate both the inequalities and independent mixtures of four extreme states."""
    out = []
    angles = (F(-2, 3), F(0), F(1, 2))
    for n in range(6):
        length = F(n, 4)
        allowed = set()
        for i, j, k in product(range(-n, n+1), range(n+1), range(-n, n+1)):
            q, a, b = F(i, 4), F(j, 4), F(k, 4)
            if abs(b) <= a and abs(q-b) <= length-a:
                allowed.add((q, a, b))
        mixture = set()
        for white_up in range(2*n+1):
            for white_down in range(2*n+1-white_up):
                if (white_up+white_down) % 2:
                    continue  # only compare to 1/4 increments in the grey integral
                residual = 2*n-white_up-white_down
                for black_up in range(residual+1):
                    black_down = residual-black_up
                    mixture.add((F(white_up-white_down+black_up-black_down, 8),
                                 F(white_up+white_down, 8), F(white_up-white_down, 8)))
        check(allowed == mixture)
        for q, a, b in allowed:
            pieces = [(a, b, 1), (length-a, q-b, 0)]
            check(all(abs(dh) <= dx for dx, dh, _ in pieces))
            for s in angles:
                width = length - s*q
                for order in (pieces, pieces[::-1]):
                    check(render(order, s, 0, width) == (a-s*b, width))
        out.append(len(allowed))
    check(render([(F(1, 2), 0, 1), (F(1, 2), 0, 0)], 3, 0, 1) == (F(1, 2), 1))
    return dict(length_quarters=list(range(6)), distinct_counts=out,
                exact_tests_of_projected_mass=2*len(angles)*sum(out))


def clip_interval(constraints):
    """Solve a one-variable rational LP. Each constraint is a*x <= b."""
    lo, hi = F(-1), F(1)
    for a, b in constraints:
        if a == 0:
            if b < 0:
                return None
        elif a > 0:
            hi = min(hi, F(b)/a)
        else:
            lo = max(lo, F(b)/a)
    return (lo, hi) if lo <= hi else None


def step_image():
    # The front-view unit boxes force white then black. The other view sees
    # min(1,1-H/2) in its first box. Enumerate both orders of the edge and query.
    lower, upper = F(3, 4), F(7, 8)
    intervals = []
    for side, coeff in [(1, 0), (-1, F(-1, 2))]:
        intervals.append(clip_interval([(side, 0), (coeff, upper-1), (-coeff, 1-lower)]))
    check(intervals == [None, (F(1, 4), F(1, 2))])
    lo, hi = intervals[1]
    for i in range(-32, 33):
        h = F(i, 32)
        parts = [(1, h, 1), (1, -h, 0)]
        check(render(parts, 0, 0, 1)[0] == 1 and render(parts, 0, 1, 2)[0] == 0)
        mass, width = render(parts, F(1, 2), 0, 1)
        check(width == 1 and (lower <= mass <= upper) == (lo <= h <= hi))
    moves = (F(1, 4), F(1, 2), F(3, 4))
    worst = [max((c-h)**2 - h*h for h in (lo, hi)) for c in moves]
    check(worst == [F(-1, 16), 0, F(3, 16)])
    return dict(branches_H=intervals, candidates=moves, worst_difference=worst)


def polynomial():
    # h = +/- x^2(1-x)^2(1-2x) on [0,1], zero on [1,2]. g=x/2.
    coeff = (0, 0, 1, -4, 5, -2)
    at = lambda t: sum(c*t**k for k, c in enumerate(coeff))
    check(at(0) == at(1) == 0 and sum(k*c for k, c in enumerate(coeff)) == 0)
    check(at(F(1, 4)) == F(9, 512))
    beta = sum(F(k*c, 2*(k+1)) for k, c in enumerate(coeff))
    check(beta == 0)
    for s, sign in product([0, F(-2, 3), F(1, 3)], [-1, 1]):
        # Integrate x/2 times the derivative of the projected coordinate, term by term.
        value = F(1, 4) - sum(s*sign*F(k*c, 2*(k+1)) for k, c in enumerate(coeff))
        check(value == F(1, 4))
    return dict(h_at_quarter=[-at(F(1, 4)), at(F(1, 4))], beta=beta, masses=[F(1, 4), F(3, 4)])


def camera():
    examples = {}
    for s, expected in [(F(1, 4), F(-1, 9)), (F(2, 5), F(1, 36)), (F(1, 2), 0)]:
        a, b = 1/(4*s), 1/(4*(1-s))
        # Object [-2,5] translated by +2 to start at zero for render().
        parts = [(2, a, 0), (3, b-a, 1), (2, -b, 0)]
        check(all(abs(q) <= length for length, q, _ in parts))
        for v, left, right, target in [(0, -2, 0, 0), (0, 0, 3, 3), (0, 3, 5, 0),
                                       (s, -1, 1, F(5, 4)), (1-s, 2, 4, F(3, 4))]:
            check(render(parts, v, left+2, right+2) == (target, right-left))
        loss = ((1-a)**2-a*a)/3 + 2*((1-b)**2-b*b)/3
        check(loss == expected)
        examples[str(s)] = dict(heights=[a, b], difference=loss)
    return examples


def limitations():
    # A half-covered unit box with exterior grey 1/4, interior grey 1.
    observed, width = render([(1, 0, 1)], 0, F(-1, 2), F(1, 2), background=F(1, 4))
    check((observed, width) == (F(5, 8), F(1, 2)))
    # Identity versus within-aperture squaring, and integration against 2u.
    half = F(1, 2)
    grey_levels = [(1, 0), (0, 1), (half, half)]
    integrals = [(half*(a+b), (a+3*b)/F(4), half*(a*a+b*b)) for a, b in grey_levels]
    check(integrals == [(half, F(1, 4), half), (half, F(3, 4), half), (half, half, F(1, 4))])
    return dict(clipped_mass=observed, visible_width=width, box_ramp_square=integrals)


if __name__ == "__main__":
    data = dict(moments=enumerate_moments(), known_s=step_image(),
                same_image=polynomial(), coupled_s=camera(), outside_model=limitations())
    print(json.dumps(data, default=str, sort_keys=True, indent=2))
