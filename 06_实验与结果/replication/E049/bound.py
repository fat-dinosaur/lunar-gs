"""E049. Strict inequalities on stored binary data. No training or scoring imports."""
from fractions import Fraction
import numpy as np


RADII = ("0", "0.8", "1.6", "4", "8", "16", "32", "64", "128")
TOL = ("1.02", "1.25", "2")


def critical(d, z, f):
    """Exact minimum radius for 1 m agreement. Return numerator and positive denominator.

    For d < F/(z+1), the estimate is too far. For z > 1 and d > F/(z-1)
    it is too near. The distance in disparity to that closed target interval
    is the answer. An unbounded upper end when z <= 1 causes no difficulty.
    """
    a, b = d.as_integer_ratio()
    p, q = z.as_integer_ratio()
    c, e = f
    s, h = a * e, c * q * b
    num = h - s * (p + q)
    if num > 0:
        return num, b * e * (p + q)
    num = s * (p - q) - h
    if num > 0:
        return num, b * e * (p - q)
    return 0, 1


def exact(d, z, fb, product):
    f = fb.as_integer_ratio()
    g = product.as_integer_ratio()
    rows = ((critical(x, y, f), critical(x, y, g)) for x, y in zip(d, z, strict=True))
    # Evaluate both stored F and the exact product of stored f and B.

    def classify(pair):
        (n, m), (j, k) = pair
        return n > 0, 5*n > 4*m, j > 0, 5*j > 4*k, 1000*n > 801*m, 5000*n > 4001*m

    labels = np.fromiter(map(classify, rows), dtype=(bool, 6), count=d.size)
    gross, stuck, gross_alt, stuck_alt, extended, guard = labels.T
    assert np.array_equal(stuck, guard)
    idx = np.flatnonzero(gross)
    ratios = [critical(d[i], z[i], f) for i in idx]
    # Nearest distance on either side of r = 4/5. No rounding in selection.
    margins = [Fraction(5*n - 4*m, 5*m) for n, m in ratios]
    inside = max((r for r in margins if r <= 0), default=None)
    outside = min((r for r in margins if r > 0), default=None)
    count = {}
    for name in RADII:
        a, b = Fraction(name).as_integer_ratio()
        count[name] = sum(b*n > a*m for n, m in ratios)
    diag = dict(exact_product_gross_changes=sum_bool(gross ^ gross_alt),
                exact_product_stuck_changes=sum_bool(stuck ^ stuck_alt),
                radius_0801=sum_bool(extended), radius_08002=sum_bool(guard),
                critical_minus_08_px=[float(v) if v is not None else None for v in (inside, outside)],
                radius_px=count)
    return gross, stuck, diag


def sum_bool(mask):
    return int(np.count_nonzero(mask))


def boundary(q, z):
    # A missing neighbor rules out smooth but does not rule out jump.
    h, w = q.shape
    valid = np.pad(q, 1)
    depth = np.pad(z, 1, constant_values=np.nan)
    jump, smooth = np.zeros_like(q), q.copy()
    for y, x in ((0, 1), (2, 1), (1, 0), (1, 2)):
        sl = np.s_[y:y+h, x:x+w]
        smooth &= valid[sl]
        jump |= valid[sl] & (np.abs(depth[sl] - z) > 0.25)
    return np.where(jump, 1, np.where(smooth, 2, 0))


def neighborhood(q, depth):
    from scipy.ndimage import maximum_filter, minimum_filter
    bands = {}
    for r, mm in ((4, 20), (12, 50)):
        side = 2*r + 1
        low = minimum_filter(np.where(q, depth, np.inf), size=side, mode='nearest')
        high = maximum_filter(np.where(q, depth, -np.inf), size=side, mode='nearest')
        bands[f'r{r}_{mm}mm'] = low - mm/1000, high + mm/1000
    return bands


def check_bound(d, raw, z, edge, bands, fb, product, centers, reads):
    gross, stuck, info = exact(d, z, fb, product)
    # A separate floating depth computation also supplies the reference MAE.
    near, far = fb/(d + .8), fb/(d - .8)
    ideal = np.maximum(near, np.minimum(far, z))
    err = abs(ideal - z)
    assert np.array_equal(stuck, err > 1)
    assert np.all(stuck <= gross)
    # Monotonic binary32 envelope of the training position formula. The
    # outward-rounded +/- float32(.8) even encloses exact +/- 4/5.
    df, rf, u = d.astype(np.float32), raw.astype(np.float32), np.float32(.8)
    low = (rf * (df / (df + u))).astype(float)
    high = (rf * (df / (df - u))).astype(float)
    assert np.all((low <= raw) & (raw <= high))
    assert np.array_equal(stuck, (low > z + 1) | (high < z - 1))
    info["f32_max_endpoint_gap_m"] = float(max(np.max(abs(low-near)), np.max(abs(high-far))))
    info["f32_max_effective_radius_px"] = float(max(np.max(fb/low-d), np.max(d-fb/high)))
    assert info["f32_max_effective_radius_px"] < .8002
    for tag in "XNMG":
        assert np.all((low <= centers[tag]) & (centers[tag] <= high))
    # Stored T is depth, not its unrounded displacement. Test the actual result.
    assert np.max(abs(fb/centers["T"]-d)) < .8002
    info.update(gross=sum_bool(gross), stuck=sum_bool(stuck),
                raw_gross_xor=sum_bool(gross ^ (abs(raw-z) > 1)),
                max_raw_round_m=float(np.max(abs(raw - fb/d))),
                nearest_to_1m=float(np.min(abs(err-1))),
                too_near=sum_bool(stuck & (far < z)),
                too_far=sum_bool(stuck & (near > z)),
                strata={name: sum_bool(stuck & (edge == idx))
                        for idx, name in enumerate(('unknown', 'jump', 'smooth'))},
                tolerance_m={v: sum_bool(gross & (err > float(v))) for v in TOL},
                local_q={name: sum_bool(gross & ((near > hi+1) | (far < lo-1)))
                         for name, (lo, hi) in bands.items()})
    # Actual measurements, at the original identities for centers and the
    # original image cells for reads. X does not preserve pixel identity.

    def crossing(x):
        return sum_bool(stuck & (abs(x-z) <= 1))

    info['center_crossings'] = {k: crossing(v) for k, v in centers.items()}
    info['read_crossings'] = {k: crossing(v) for k, v in reads.items()}
    info['center_max_effective_px'] = {k: float(np.max(abs(fb/v-d))) for k, v in centers.items()}
    info['center_effective_gt08'] = {k: sum_bool(abs(fb/v-d) > .8) for k, v in centers.items()}
    info['read_gross_new'] = {k: sum_bool(~gross & (abs(v-z) > 1)) for k, v in reads.items()}
    return ideal, gross, stuck, info


def synthetic():
    # Exact equality on both sides, adjacent representable values, and z <= 1.
    f = (12, 1)
    for x, y in [(Fraction(8, 5), 4), (Fraction(24, 5), 4), (Fraction(26, 5), 1)]:
        n, m = critical(x, y, f)
        assert 5*n == 4*m
    n, m = critical(10., 1., f)
    assert n == 0 and m == 1
    for x, direction in [(2.2, -1), (6.8, 1)]:  # F=12 z=3
        lower = np.nextafter(x, -direction*np.inf)
        upper = np.nextafter(x, direction*np.inf)
        n, m = critical(lower, 3., f)
        assert 5*n < 4*m
        n, m = critical(upper, 3., f)
        assert 5*n > 4*m


if __name__ == '__main__':
    synthetic()
    print('Exact threshold tests passed')
