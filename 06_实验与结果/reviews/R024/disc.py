"""Area and first moments over an exact disk and a NW-SE triangular interpolant."""
from locked import MID, STEP, check, np
from math import atan2, floor, hypot, pi, sqrt

R = 2.5
EPS = 1.e-8


def margin(mask, x, y):
    # Each missing value poisons all four adjacent closed cells, including tangencies.
    dy, dx = (np.where(~mask))
    ex = np.maximum(np.abs((dx-MID)*STEP-x)-STEP, 0)
    ey = np.maximum(np.abs((dy-MID)*STEP-y)-STEP, 0)
    return float(min(MID*STEP-max(abs(x), abs(y)), np.hypot(ex, ey).min(initial=np.inf))-R)


def edge_moments(a, b):
    """Signed integrals of 1,x,y for OAB clipped by x²+y²<=R²."""
    x, y = a
    dx, dy = b[0]-x, b[1]-y
    u = dx*dx+dy*dy
    v = x*dx+y*dy
    det = v*v-u*(x*x+y*y-R*R)
    cuts = [0., 1.]
    if det > 0:
        roots = ((-v-sqrt(det))/u, (-v+sqrt(det))/u)
        cuts = sorted(cuts+[t for t in roots if 0 < t < 1])
    area = mx = my = 0.
    for lo, hi in zip(cuts, cuts[1:]):
        ax, ay = x+lo*dx, y+lo*dy
        bx, by = x+hi*dx, y+hi*dy
        cross = ax*by-bx*ay
        if (ax+bx)**2+(ay+by)**2 < 4*R**2:
            area += cross/2
            mx += (ax+bx)*cross/6
            my += (ay+by)*cross/6
        else:
            # The outside sub-edge contributes the oriented sector, not a chord.
            area += .5*R**2*atan2(cross, ax*bx+ay*by)
            mx += R**3/3*(by/hypot(bx, by)-ay/hypot(ax, ay))
            my += R**3/3*(ax/hypot(ax, ay)-bx/hypot(bx, by))
    return area, mx, my


def kernel(x, y):
    """Return node row, node column and the exact normalized P1 disk integral weights."""
    check(max(abs(x), abs(y))+R < MID*STEP, "disc crosses grid edge")
    row, col = (MID+floor(p/STEP) for p in (y, x))
    samples = {}
    for i in range(row-2, row+3):
        for j in range(col-2, col+3):
            a, b = (j-MID)*STEP-x, (i-MID)*STEP-y
            if hypot(max(0., a, -a-STEP), max(0., b, -b-STEP)) >= R:
                continue
            vertices = [(a, b), (a+STEP, b), (a+STEP, b+STEP), (a, b+STEP)]
            ids = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
            for triangle in ((0, 1, 2), (0, 2, 3)):
                xyz = [vertices[t] for t in triangle]
                moments = np.sum([edge_moments(xyz[t-1], xyz[t]) for t in range(3)], axis=0)
                mat = np.array([[1, p, q] for p, q in xyz]).T
                for k, wt in zip(triangle, np.linalg.solve(mat, moments)):
                    samples[ids[k]] = samples.get(ids[k], 0.)+wt/(pi*R**2)
    idx = np.array(list(samples))
    weights = np.array(list(samples.values()))
    check(weights.min() > -1.e-12 and abs(weights.sum()-1) < 1.e-12, "disk quadrature")
    keep = weights > 1.e-14
    return idx[keep, 0], idx[keep, 1], weights[keep]


def value(z, coeff):
    r, c, w = coeff
    q = z[r, c]
    check(np.isfinite(q).all(), "disk touches missing height")
    return float(q @ w)


def edge_summary(rows):
    if not rows or any(r["err_m"] is None for r in rows):
        return None
    w = np.array([1/r["inv_weight"] for r in rows])
    return float(w @ np.abs([r["err_m"] for r in rows])/w.sum())
