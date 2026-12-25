"""Independent piecewise-linear disk quadrature via analytic vertical strips."""
from functools import lru_cache

from identity import AXIS, DOMAINS, GSD, METHODS, MID, N, check, finite, np

RADIUS = 2.5
EPS = float(1e-9*GSD*np.sqrt(2))
RAD = RADIUS/GSD
DX, DY = np.meshgrid(AXIS, AXIS)
OFFSETS = np.stack((DX, DY), axis=-1)
V, U = np.indices((6, 6))-2


def _moments(m, b, sign, circle, left, right):
    """Integrals of boundary y, x*y and y²/2, for straight or circular boundary."""
    def antiderivative(x):
        q = np.sqrt(np.maximum(0., RAD*RAD-x*x))
        return np.stack([
            np.where(circle, sign*.5*(x*q+RAD**2*np.arctan2(x, q)), x*(b+m*x/2)),
            np.where(circle, -sign*q**3/3, x*x*(b/2+m*x/3)),
            np.where(circle, x*(RAD**2-x*x/3)/2, x*(b*b+b*m*x+(m*x)**2/3)/2)])
    return antiderivative(right)-antiderivative(left)


@lru_cache(maxsize=32)
def coefficients(fx, fy):
    """At most 5×5 cells per disk. Integrate over triangles without angular sectors."""
    x = np.tile(U[:-1, :-1].ravel(), 2)[:, None]-fx
    y = np.tile(V[:-1, :-1].ravel(), 2)[:, None]-fy
    second = np.arange(len(x))[:, None] >= len(x)//2
    # Lines enclosing the upper-right and lower-left triangle respectively.
    a, b = second.astype(float), np.where(second, y-x, y)
    c, d = 1.-a, np.where(second, y+1, y-x)

    def cuts(m, intercept):
        # Intersections with x² + (m*x + intercept)² = RAD²
        v = np.sqrt(np.maximum(0., (1+m*m)*RAD**2-intercept**2))
        return [(-m*intercept+sgn*v)/(1+m*m) for sgn in (-1, 1)]
    end = np.concatenate([x, x+1, *cuts(a, b), *cuts(c, d)], axis=1)
    end = np.sort(np.clip(np.clip(end, x, x+1), -RAD, RAD), axis=1)
    left, right = end[:, :-1], end[:, 1:]
    mid = (left+right)/2
    half = np.sqrt(np.maximum(0., RAD**2-mid**2))
    lower = a*mid+b
    upper = c*mid+d
    live = (upper > -half) & (lower < half) & (right > left)
    top = _moments(c, d, 1., upper > half, left, right)
    bottom = _moments(a, b, -1., lower < -half, left, right)
    area, mx, my = np.sum((top-bottom)*live, axis=2)
    mx -= x[:, 0]*area
    my -= y[:, 0]*area
    # Relative first moments are integrated local x and y coordinates.
    high, low = np.where(second[:, 0], my, mx), np.where(second[:, 0], mx, my)
    w = np.zeros_like(U, dtype=float)
    w[:-1, :-1] = (area-high).reshape(2, 5, 5).sum(0)
    w[1:, 1:] += low.reshape(2, 5, 5).sum(0)
    upper_right, lower_left = (high-low).reshape(2, 5, 5)
    w[:-1, 1:] += upper_right
    w[1:, :-1] += lower_left
    w /= np.pi*RAD**2
    check(w.min() > -1e-12 and abs(w.sum()-1.) < 1e-12 and
          max(abs((w*U).sum()-fx), abs((w*V).sum()-fy)) < 1e-12, "P1 mass or centroid")
    w = np.maximum(w, 0.)
    return w/w.sum()


def point(z, p):
    u, v = p/GSD+MID
    i, j = int(u), int(v)
    dx, dy = u-i, v-j
    a, d = z[:, j, i], z[:, j+1, i+1]
    if dx >= dy:
        b = z[:, j, i+1]
        return a+dx*(b-a)+dy*(d-b)
    c = z[:, j+1, i]
    return a+dy*(c-a)+dx*(d-c)


def disk(z, p):
    x, y = p/GSD+MID
    i, j = int(x), int(y)
    return np.einsum("mij,ij->m", z[:, j+V, i+U], coefficients(x-i, y-j))


def sampled(z, p, valid):
    # Every second node is a full grid translation. Only four independent phases.
    values = np.full((len(z), 17, 17), np.nan)
    for dy in (0, 1):
        for dx in (0, 1):
            y, x = np.nonzero(valid[dy::2, dx::2])
            if not len(x):
                continue
            u, v = (p+OFFSETS[dy, dx])/GSD+MID
            i, j = int(u), int(v)
            w = coefficients(u-i, v-j)
            patch = z[:, (j+y)[:, None, None]+V, (i+x)[:, None, None]+U]
            values[:, dy+2*y, dx+2*x] = np.einsum("mkij,ij->mk", patch, w)
    return values


class Domain:
    """Distance to union of closed invalid cells, including the grid boundary."""
    def __init__(self, mask):
        self.mask = mask
        self.empty = not mask.any()
        cells = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
        self.xy = (np.argwhere(~cells)[:, ::-1]-MID+.5)*GSD

    def distance(self, p):
        if self.empty:
            return None
        d = MID*GSD-max(abs(p))
        if len(self.xy):
            q = np.maximum(abs(self.xy-p)-.5*GSD, 0.)
            d = min(d, np.hypot(q[:, 0], q[:, 1]).min())
        return float(d)

    def nodes(self, p):
        if self.empty:
            return np.zeros((17, 17), bool)
        nearby = self.xy[np.all(abs(self.xy-p) <= 6+RADIUS+.5*GSD+EPS, axis=1)]
        centers = OFFSETS+p
        valid = np.max(abs(centers), axis=-1)+RADIUS+EPS < MID*GSD
        if len(nearby):
            q = np.maximum(abs(centers[:, :, None, :]-nearby)-GSD/2, 0.)
            valid &= np.min((q*q).sum(-1), axis=-1) > (RADIUS+EPS)**2
        return valid


def box_slice(p, r):
    span = r+RADIUS+EPS
    lo = np.floor((p-span)/GSD+MID).astype(int)
    hi = np.ceil((p+span)/GSD+MID).astype(int)+1
    check(lo.min() >= 0 and hi.max() <= N, "pressure window")
    return slice(lo[1], hi[1]), slice(lo[0], hi[0])


def bounds(chunk):
    # Coordinates of gradients at both triangles, recentered on coordinate midranges.
    dx, dy = np.diff(chunk, axis=2)/GSD, np.diff(chunk, axis=1)/GSD
    def middle(a):
        return (a.max(axis=(1, 2), keepdims=True)+a.min(axis=(1, 2), keepdims=True))/2
    dx -= middle(dx)
    dy -= middle(dy)
    gradient = np.maximum(np.hypot(dx[:, :-1], dy[:, :, 1:]), np.hypot(dx[:, 1:], dy[:, :, :-1]))
    return (gradient.max(axis=(1, 2))*.75**2/(np.pi*RADIUS),
            (1.+abs(chunk).max(axis=(1, 2)))*1e-9)


def endpoint(z, region, p):
    d = region.distance(p)
    have = d is not None and d > EPS
    full = d is not None and d > RADIUS+EPS
    return dict(clearance_m=d, point_full=have, disc_full=full,
                point_m=point(z, p).tolist() if have else [None]*len(z),
                disc_m=disk(z, p).tolist() if full else [None]*len(z),
                reason="empty" if d is None else "" if full else
                "edge" if max(abs(p))+RADIUS+EPS >= MID*GSD else "missing")


def pressure_meta(z, region, p, distance, valid):
    meta = {}
    for radius, left in ((3, 4), (6, 0)):
        right = 17-left
        cut = box_slice(p, radius)
        box = bool(region.mask[cut].all())
        margin = None if distance is None else distance-RADIUS-radius
        circle = margin is not None and margin > EPS
        count = int(valid[left:right, left:right].sum())
        check(not box or (circle and count == (right-left)**2), "inconsistent box")
        interp = numeric = None
        if box:
            first, second = bounds(z[(slice(None), *cut)])
            interp, numeric = first.tolist(), second.tolist()
        meta[str(radius)] = dict(slice=[left, right], nodes_full=count, circle_full=circle,
                                 circle_margin_m=margin, box_full=box,
                                 interpolation_m=interp, numerical_m=numeric)
    return meta


def compare(actual, expected, errors, field="receipt"):
    """Non-numeric fields/missingness exact. Absolute numerical tolerances in metres."""
    if isinstance(expected, dict):
        check(type(actual) is dict and set(actual) == set(expected), field+" keys")
        for k, v in expected.items():
            compare(actual[k], v, errors, k)
    elif isinstance(expected, list):
        check(type(actual) is list and len(actual) == len(expected), field+" count")
        for a, v in zip(actual, expected):
            compare(a, v, errors, field)
    elif isinstance(expected, float):
        limit = {"disc_m": 1e-6, "point_m": 1e-8, "numerical_m": 1e-15,
                 "interpolation_m": 1e-11, "lon_E": 0., "lat_N": 0.}.get(field, 1e-8)
        check(finite(actual) and abs(actual-expected) <= limit, field+" discrepancy")
        errors[field] = max(abs(actual-expected), errors.get(field, 0.))
    else:
        check(type(actual) is type(expected) and actual == expected, field+" exact")


def observable(station, array, r, table):
    keys = station["position"]["point_keys"]
    check(table["key"].tolist() == keys and np.array_equal(table["axis_m"], AXIS), "pressure axes/keys")
    check(len(r["spots"]) == len(keys) and set(r["center"]) == set(DOMAINS), "beam roster")
    z = (np.stack([array[k] for k in METHODS]).astype(float) if array
         else np.zeros((len(METHODS), N, N)))
    domains = {k: Domain(array.get(k, np.zeros((N, N), bool))) for k in DOMAINS}
    err, supported = {}, {}
    compare(r["same_edges"], station["edges"], err, "same_edges")
    origin = np.zeros(2)
    surfaces = {}
    for k, region in domains.items():
        m = region.mask
        layer = z[:6] if k == "common6" else z
        check(np.isfinite(layer[:, m]).all(), "nonfinite supported chart")
        # Suppress out-of-support nodes only for matrix multiplication. Their cells
        # invalidate the entire observation, even on a boundary of zero area.
        grid = np.where(m, layer, 0.)
        surfaces[k] = grid
        missing = [None]*len(grid)
        center = dict(n=int(m.sum()), fraction=float(m.mean()),
                      point_m=grid[:, MID, MID].tolist() if m[MID, MID] else missing,
                      disc_m=disk(grid, origin).tolist()
                      if (region.distance(origin) or 0.) > RADIUS+EPS else missing)
        compare(r["center"][k], center, err)
        supported[k] = set()
        supported[k+"_point"] = set()
    region = domains["common"]
    flags = {t+radius: set() for radius in ("3", "6") for t in ("circle", "box", "nodes")}
    nodes, max_delta = 0, 0.
    for i, key in enumerate(keys):
        expected = dict(station["beams"][key])
        p = np.asarray(expected["es_m"])
        for name, domain in domains.items():
            expected[name] = endpoint(surfaces[name], domain, p)
            if expected[name]["disc_full"]:
                supported[name].add(key)
            if expected[name]["point_full"]:
                supported[name+"_point"].add(key)
        full = region.nodes(p)
        common = expected["common"]
        check(bool(full[8, 8]) == common["disc_full"] and
              np.array_equal(full, table["full"][i]), "pressure mask")
        d = table["disc_m"][i]
        check(np.isnan(d[:, ~full]).all() and np.isfinite(d[:, full]).all(), "pressure missingness")
        if full.any():
            vals = sampled(surfaces["common"], p, full)
            diff = float(abs(vals[:, full]-d[:, full]).max())
            check(diff <= 1e-6, "pressure values")
            max_delta = max(max_delta, diff)
        expected["pressure"] = pressure_meta(surfaces["common"], region, p, common["clearance_m"], full)
        compare(r["spots"][i], expected, err, "beam")
        if full[8, 8]:
            check(np.max(abs(d[:, 8, 8]-r["spots"][i]["common"]["disc_m"])) <= 1e-6, "D5 link")
        for radius, report in expected["pressure"].items():
            for t in ("circle", "box"):
                if report[t+"_full"]:
                    flags[t+radius].add(key)
            if report["nodes_full"] == (9 if radius == "3" else 17)**2:
                flags["nodes"+radius].add(key)
        nodes += int(full.sum())
    for suffix in ("", "_point"):
        check(supported["common"+suffix] <= supported["common6"+suffix] <= supported["fixed"+suffix],
              "non-nested support")
    return dict(valid_nodes=nodes, total_nodes=len(keys)*289, max_pressure_error_m=max_delta,
                maxima=err), {**supported, **flags}
