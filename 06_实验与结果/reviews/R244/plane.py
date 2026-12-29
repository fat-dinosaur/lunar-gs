"""Independent checks of the shared-plane example. Exact rational arithmetic only."""
from fractions import Fraction as F
from itertools import combinations, product


def vertices(rows):
    """All vertices of a bounded polygon Ax + By <= C, including degenerate cases."""
    result = set()
    for (a, b, c), (d, e, f) in combinations(rows, 2):
        det = a*e - b*d
        if not det:
            continue
        x, y = F(c*e - b*f, det), F(a*f - c*d, det)
        if all(i*x + j*y <= k for i, j, k in rows):
            result.add((x, y))
    return sorted(result)


def images(m):
    """Return sparse measured left image and consecutive integer right samples."""
    c = m + 3
    left, right = {}, {}
    for t in range(m+1):
        if t in (2, 3):
            sign = (-1)**t
            center, slope = c - sign, F(0)
            left[t] = center + F(sign, 2)
        elif t < 2:
            center, slope = c, F(m+1)
            left[t] = c + t - F(1, 2)
        else:
            center, slope = c, F(m+1, 2)
            left[t] = c + F(t, 2)
        for step in (-1, 0, 1):
            index = 3*t - 4 + step
            assert index not in right
            right[index] = center + slope*step
    return left, right


def projected_worlds(m, left, right):
    # Identify gain and bias using only flat samples, then solve the whole strip.
    calibration = [(1, 0, 3), (-1, 0, -1)]
    for t, l in left.items():
        j = 3*t - 4
        if right[j-1] == right[j] == right[j+1]:
            for s in (-1, 1):
                calibration.append((s*right[j], s, F(1, 2) + s*l))
    solutions = vertices(calibration)
    assert solutions == [(1, 0)]
    gain, bias = solutions[0]
    constraints = []
    # Unknown d(t) = d(0) + t * slope, in px.
    for t, l in left.items():
        j = 3*t - 4
        assert right[j-1] + right[j+1] == 2*right[j]
        g = gain * (right[j+1]-right[j])
        for s in (-1, 1):
            constraints.append((s, s*t, 1))
            constraints.append((s*g, s*g*t, F(1, 2) + s*(l - gain*right[j] - bias)))
    corners = vertices(constraints)
    result = []
    for base, slope in corners:
        assert 3 + slope > 0  # right pixel order
        profile = []
        for t, l in left.items():
            delta = base + t*slope
            # Back-project and reproject in both actual pinholes.
            focal, baseline = 400, F(1, 10)
            z = focal*baseline/(4-delta)
            x = 3*t*z/focal
            xr = focal*(x-baseline)/z
            assert focal*x/z == 3*t and xr == 3*t-4+delta
            assert 8 <= z <= F(40, 3)
            # Every point lies in (4-base)Z - (400/3)slope X = 40.
            assert (4-base)*z - F(400, 3)*slope*x == 40
            j = xr // 1
            val = right[j] if xr == j else right[j]+(xr-j)*(right[j+1]-right[j])
            assert abs(l - gain*val - bias) <= F(1, 2)
            profile.append(delta)
        result.append(profile)
    return result


def relaxed_radius(bands, tau):
    """Exact lower bound. Keep protection only at attainable zeros.

    For each lower bound L_i = b-k*r and upper U_j = c+l*r,
    (i-j)*slope >= L_i-U_j. Eliminate slope using all lower/upper pairs.
    """
    low = [(i, h, 1) for i, (_, h) in enumerate(bands)]
    high = [(i, l, 1) for i, (l, _) in enumerate(bands)]
    for i, (l, h) in enumerate(bands):
        if l <= 0 <= h:
            low.append((i, -tau, 0))
            high.append((i, tau, 0))
    minimum = F(0)
    positive, negative = [], []
    for (i, b, k), (j, c, l) in product(low, high):
        if i == j:
            if k+l:
                minimum = max(minimum, (b-c)/(k+l))
            else:
                assert b <= c
        else:
            dest = positive if i > j else negative
            dest.append((F(b-c, abs(i-j)), F(k+l, abs(i-j))))
    for (p, u), (q, v) in product(positive, negative):
        if u+v:
            minimum = max(minimum, (p+q)/(u+v))
        else:
            assert p+q <= 0
    return minimum


def check_action(action, worlds, tau, expected):
    errors = []
    for values in worlds:
        for v, d in zip(action, values, strict=True):
            assert (v-d)**2 <= d*d + tau*tau
            errors.append(abs(v-d))
    assert max(errors) == expected


def pinhole(m):
    left, right = images(m)
    worlds = projected_worlds(m, left, right)
    bands = [(min(col), max(col)) for col in zip(*worlds)]
    unit = F(1, m+1)
    assert bands == [(-unit, 0)] + [
        (unit*(t-1), unit*(t+F(t-1, m-1))) for t in range(1, m+1)]
    assert max(h-l for l, h in bands)/2 == unit
    independent = [F(0), F(0)] + [(h-unit) for _, h in bands[2:]]
    check_action(independent, worlds, F(0), unit)
    kappa = max(F(c-a, min(b-a, c-b)) for a, b, c in combinations(range(m+1), 3))
    assert kappa == m
    boundary = unit * F(m, 2*m-1)
    first_fit = unit * F(m-1, 2*m-1)
    trial = []
    for tau in (F(0), boundary/2, first_fit, boundary, unit):
        target = max(unit, 1-(2*m-1)*tau)
        assert relaxed_radius(bands, tau) == target
        action = [(2*t-1)*min(tau, boundary) for t in left]
        check_action(action, worlds, tau, target)
        fits = all(l <= a <= h for a, (l, h) in zip(action, bands, strict=True))
        assert fits == (tau >= first_fit)
        trial.append([tau, target, fits])
    record = dict(M=m, unit_px=unit, point_radius_px=unit, ratio_at_zero=kappa+1,
                  trials_tau_radius_fits=trial, num_world_vertices=len(worlds))
    if m == 4:
        record.update(left=list(left.values()), right_from_minus5=list(right.values()),
                      vertices_px=worlds, projected_bands_px=bands)
    return record


def triple():
    worlds = [[-1, 0, 1], [0, 1, 2], [-1, 1, 3]]
    check_action([0, 0, 2], worlds, F(0), 1)
    for tau in (F(0), F(1, 3), F(2, 3), F(1)):
        c = min(tau, F(2, 3))
        check_action([-c, c, 3*c], worlds, tau, max(1, 3-3*tau))
    return dict(extreme_witnesses=worlds, strict=3, independent=1)


def square():
    worlds = [[a, b, c, b+c-a] for a, b, c in product((-1, 0), (0, 1), (0, 1))
              if b+c-a >= 2]
    assert len(worlds) == 4
    for tau in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        r, t = min(tau, F(1, 2)), min(tau, F(3, 4))
        check_action([-r, r, r, F(5, 2)], worlds, tau, 1-r)
        check_action([-t, t, t, 3*t], worlds, tau, 3-3*t)
    return dict(worlds=worlds, full_minimum=F(3, 4), strict=3)


def run():
    return dict(pinhole=[pinhole(m) for m in (4, 5, 8, 16)], triple=triple(), square=square())
