"""Independent polyhedral vertex enumeration and full-box-corner checks."""
from fractions import Fraction
from itertools import product

import numpy as np

from paired import paired


def vertices(a, b, u, active):
    """Each edge is loose or pins one of two residual kinks. Anchor every tight run.

    This enumerates vertices of all linearity regions, not just the DP candidates.
    All inputs here are small integer ticks. No DP import or dominance pruning.
    """
    options = []
    for i, on in enumerate(active):
        choices = [None]
        if on:
            choices.extend(set((a[i+1]-a[i], b[i+1]-b[i])))
        options.append(choices)
    for tight in product(*options):
        parts, offset = [], [0]
        for i, v in enumerate(tight+(None,)):
            if v is not None:
                offset.append(offset[-1]+v)
                continue
            origins = u[i+1-len(offset):i+1]
            lo = max(-r-z for r, z in zip(origins, offset, strict=True))
            hi = min(r-z for r, z in zip(origins, offset, strict=True))
            if hi < lo:
                break
            parts.append([tuple(x+t for x in offset) for t in {lo, hi}])
            offset = [0]
        else:
            for pieces in product(*parts):
                yield tuple(x for part in pieces for x in part)


def evaluate(a, b, e, mask, edge, squared):
    total = 0
    for i, on in enumerate(mask):
        if not on:
            continue
        p, q = a[i]-e[i], b[i]-e[i]
        if edge:
            p -= a[i+1]-e[i+1]
            q -= b[i+1]-e[i+1]
        total += q*q-p*p if squared else abs(q)-abs(p)
    return total


def oracle_checks(seed=27041, count=320):
    rng = np.random.default_rng(seed)
    vertex_count = active_count = corner_fail = loose = 0
    denominator = 8
    for k in range(count):
        n = int(rng.integers(2, 7))
        y = rng.integers(-20, 20, size=n)
        a = tuple(map(int, rng.integers(-15, 16, n)))
        b = tuple(map(int, rng.integers(-15, 16, n))) if k % 13 else a
        radius = 4 if k % 2 else 8
        u = (radius,)*n if k % 5 else tuple(map(int, rng.integers(0, 10, n)))
        edges = rng.random(n-1) > .22
        edges[k % (n-1)] = True
        active_count += sum(map(int, edges))
        point = rng.random(n) > .2
        point[0] = True
        # Actual input forecasts in metres, including nonzero synthetic labels.
        data = dict(a=y+np.array(a)/denominator, b=y+np.array(b)/denominator, y=y)
        radii = np.array(u)/denominator
        corners = tuple(product(*[{-x, x} for x in u]))
        candidates = tuple(vertices(a, b, u, edges))
        vertex_count += len(candidates)
        for edge, mask in ((True, edges), (False, point)):
            for squared in (False, True):
                opts = dict(metric="mse" if squared else "mae", kind="edge" if edge else "point")
                kw = "edges" if edge else "valid"
                r = paired(**data, u=radii, **{kw: mask}, **opts)
                raw = candidates if edge and not squared else corners
                vals = [evaluate(a, b, e, mask, edge, squared) for e in raw]
                nom = evaluate(a, b, [0]*n, mask, edge, squared)
                den = int(sum(mask))*denominator**(2 if squared else 1)
                expected = tuple(Fraction(x, den) for x in (min(vals), nom, max(vals)))
                assert r.exact == expected and r.count == int(sum(mask))
                assert Fraction(r.lower) <= expected[0] <= expected[2] <= Fraction(r.upper)
                if edge and not squared:
                    cv = [evaluate(a, b, e, mask, edge, squared) for e in corners]
                    corner_fail += int(min(cv) != min(vals) or max(cv) != max(vals))
                    loose += int(r.independent_exact != (expected[0], expected[2]))
                for value, witness in ((expected[0], r.argmin_exact), (expected[2], r.argmax_exact)):
                    ticks = tuple(x*denominator for x in witness)
                    assert all(abs(t) <= c for t, c in zip(ticks, u, strict=True))
                    assert evaluate(a, b, ticks, mask, edge, squared)/den == value
                rev = paired(data["b"], data["a"], y, radii, **{kw: mask}, **opts)
                assert rev.exact == r.reversed().exact and r.reversed().reversed() == r
                backwards = {key: value[::-1] for key, value in data.items()}
                rot = paired(**backwards, u=radii[::-1], **{kw: mask[::-1]}, **opts)
                assert rot.exact == expected
    assert corner_fail > 0 and loose > 0
    return dict(seed=seed, instances=count, scalar_comparisons=count*4, active_edges=active_count,
                region_vertices_with_repetitions=vertex_count, mae_corner_failures=corner_fail,
                mae_loose_independent=loose)
