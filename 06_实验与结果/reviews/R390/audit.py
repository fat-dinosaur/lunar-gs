"""Independent primal interval-corner audit for exact rational row bands."""
from fractions import Fraction as F
from itertools import product, combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'05_算法代码'/'ellipsoid_gs'))
from profile80 import regions, survives, circuits


def primal(vertices):
    """All chords of the 3D primal hull; extrema lie on one after projection."""
    def value(A, K, R):
        return K*abs(K)/(A*R)

    values = [value(*v) for v in vertices]
    count = 0
    for base, end in combinations(vertices, 2):
        A, K, R = base
        a, k, r = diff = tuple(y-x for x, y in zip(base, end))
        c0 = 2*k*A*R-K*(a*R+A*r)
        c1 = k*(a*R+A*r)-2*K*a*r
        if c1 and 0 < (t := -c0/c1) < 1:
            values.append(value(*(x+t*u for x, u in zip(base, diff))))
            count += 1
    return min(values), max(values), count


def check():
    # The sampled knots are symmetric about 0, with +/-1 giving the endpoints
    # L,R of the variance polynomial. Each of the three strips is independent.
    # Keep only boxes where the eight vertices are SPD and all peaks internal.
    n = crossed = stationary = 0
    for D, a, b, k, eps in product((2, 4, 8), (2, 4), (2, 5), (-1, 0, 1, 2),
                                   (F(0), F(1, 500), F(1, 100))):
        d = F(D)
        eyes = ((0, d-1), (0, F(0)), (1, -d+1))
        boxes, obs = [], []
        for eye, s in eyes:
            t = s-(-1)**eye*d
            u = (s+d)/(2*d)
            P = u*u*a+2*u*(1-u)*k+(1-u)**2*b
            boxes.append((P-eps, P+eps))
            obs.append((eye, s, t*t/(P+eps), t*t/(P-eps)))
        corners = set()
        for plus, mid, minus in product(*boxes):
            lin = (plus-minus)/2*d/(d-1)
            quad = ((plus+minus)/2-mid)*(d/(d-1))**2
            corners.add((mid+lin+quad, mid-quad, mid-lin+quad))

        def ok(A, K, R):
            if A <= 0 or A*R <= K*K:
                return False
            for e, s in eyes:
                u = (s+d)/(2*d)
                N = A*u+K*(1-u)
                M = K*u+R*(1-u)
                P = N*u+M*(1-u)
                if not P < 5*(N, M)[e] < 10*P:
                    return False
            return True

        if not all(ok(*v) for v in corners):
            continue
        n += 1
        lo, hi, add = primal(corners)
        stationary += add
        crossed += lo < 0 < hi
        obs = tuple(obs)
        assert survives(circuits(obs), d, -d)
        hull = regions(obs, d, -d, 10*d, 1, 10)
        assert min(x.low for x in hull) == lo
        assert max(x.high for x in hull) == hi
        for seg in hull:
            assert ok(*seg.low_block) and ok(*seg.high_block)
    assert n and crossed
    print("eligible", n, "/144; spans both signs", crossed, "stationary points", stationary)

    # A fully incompatible fourth knot. Geometrically, any quadratic
    # through three variance values equal to 1 must stay constant.
    L, R = 3, -3
    obs = ((0, 1, 4, 4), (0, 2, 1, 1), (1, -2, 1, 1), (1, -1, 2, 2))
    assert not survives(circuits(obs), L, R)
    assert not regions(obs, L, R, 30, 1, 10)
    # Two corresponding perfectly collinear endpoints are inadmissible.
    singular = ((0, 1, 4, 4), (0, 2, 1, 1), (1, -2, 1, 1))
    assert survives(circuits(singular), L, R)
    assert not regions(singular, L, R, 30, 1, 10)
    print("OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check()
