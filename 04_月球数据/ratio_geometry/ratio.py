"""R172. Offline A geometry and ideal point photometry. No observation inputs."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from repeat_projection import pair
from repeat_projection._source import geometry as geo
from tilt_gauge.gauge import differential, require, norm, unit, PIDS

LAWS = {"Lambert": ("pow", 0.), "LS": ("pow", 1.),
        "power50": ("pow", .5), "mix50": ("mix", .5), "mix19": ("mix", .19)}
KS = np.arange(-7, 8)


def angle(x, y):
    return np.rad2deg(np.arctan2(norm(np.cross(x, y)), np.sum(x*y, axis=-1)))


def geometry():
    """Rebuild vectors with original per-line times. Only pixel differentials use knots."""
    rows = []
    with pair("primary", "A") as cams:
        require(tuple(cams) == PIDS, "A identities")
        for k in KS:
            p = geo.world(*geo.coordinates("primary", 0., 256.*k), 0.)
            up = unit(p)
            east = unit(np.array([-p[1], p[0], 0.]))
            enu = np.column_stack((east, np.cross(up, east), up))
            views = []
            for cam in cams.values():
                raw = cam._exact
                u, v, margin = geo.locate(raw, p)
                require(margin >= 64., "margin")
                et = raw.et(v)
                def vec(body):
                    xyz = geo.sp.spkpos(body, et, "MOON_ME_DE421", "NONE", "MOON")[0]
                    return unit(1000.*xyz-p) @ enu

                sun, obs = vec("SUN"), vec("-85")
                ray = raw.ray(u, v)
                gap = norm(obs + ray.direction @ enu)
                require((gap < 1.e-8) & (min(sun[2], obs[2]) > 0.), "nominal direction")
                uu, vv, mm = cam._solve(p[None])
                require(mm[0] >= 64., "knot support")
                uv = np.column_stack((uu, vv))
                j = differential(cam, p[None], uv)[0][0] @ enu
                finite = []
                for direction in enu.T:
                    # Original root vs interpolated Jacobian over ±0.5 m.
                    finite.append(np.subtract(raw.project(p+.5*direction),
                                              raw.project(p-.5*direction)))
                views.append(dict(s=sun, v=obs, incidence=np.rad2deg(np.arccos(sun[2])),
                                  emission=np.rad2deg(np.arccos(obs[2])), phase=angle(sun, obs),
                                  uv=[u, v], J=j, ray_gap=gap,
                                  J_fd=np.array(finite).T, J_gap=np.max(abs(j-np.array(finite).T))))
            a, b = views
            rows.append(dict(k=int(k), views=views, convergence=angle(a["v"], b["v"]),
                             solar=angle(a["s"], b["s"]),
                             emission_gap=abs(a["emission"]-b["emission"])))
    return rows


def directions(rows):
    l = unit(rows[7]["views"][1]["J"][1, :2])
    return dict(E=np.array([1., 0.]), N=np.array([0., 1.]), L=l, C=np.array([-l[1], l[0]]))


def vectors(row):
    return tuple(np.array([item[key] for item in row["views"]]) for key in ("s", "v"))


def response(row, p, kind, k):
    """Pair of positive returns, slope Jacobian of each log return and k derivative."""
    sun, obs = vectors(row)
    p = np.asarray(p)
    t = np.hypot(1., norm(p))
    n = np.r_[-p, 1.]/t
    i, e = sun @ n, obs @ n
    require((i > 0.) & (e > 0.) & (0. <= k <= 1.), "outside positive model")
    q = i+e
    if kind == "pow":
        r, lam, rk = i*q**(-k), np.full(2, k), -np.log(q)
    elif kind == "mix":
        f = 1.-k+k/q
        r, lam, rk = i*f, k/(q*f), (1./q-1.)/f
    else:
        raise ValueError("law")
    li = -sun[:, :2]/(i[:, None]*t) - p/t**2
    lq = -(sun+obs)[:, :2]/(q[:, None]*t) - p/t**2
    return r, li-lam[:, None]*lq, rk


def ratio(row, p, kind, k):
    r, grad, dk = response(row, p, kind, k)
    return np.log(r[1]/r[0]), grad[1]-grad[0], dk[1]-dk[0]


def profile(rows, law):
    y, grad, nuisance = map(np.array, zip(*(ratio(x, [0., 0.], *law) for x in rows)))
    centered = grad-grad.mean(axis=0)
    g = nuisance-nuisance.mean()
    require(norm(g) > 1.e-12, "law tangent")
    g = unit(g)
    free = centered - np.outer(g, g @ centered)

    def sv(a):
        return np.linalg.svd(a, compute_uv=False)/np.sqrt(len(rows))
    return dict(center=y[7], grad=grad[7], calibrated=sv(grad),
                unknown_gain=sv(centered), gain_and_law=sv(free))


def extrema(row, direction):
    """Stationary candidates of the arithmetic-mixture directional derivative."""
    s, v = vectors(row)
    d = (s+v)[:, 2]
    b = (s+v)[:, :2] @ direction / d
    # d lambda/dk = d/[d+(1-d)k]^2.
    f0, f1 = [np.array([t, 1.-t]) for t in d]
    poly = b[1]*d[1]*np.convolve(f0, f0)-b[0]*d[0]*np.convolve(f1, f1)
    roots = np.polynomial.polynomial.polyroots(poly)
    ks = [0., 1., *(float(z.real) for z in roots if abs(z.imag) < 1.e-10 and 0 < z.real < 1)]
    return [(k, ratio(row, [0., 0.], "mix", k)[1]) for k in ks]


def worst(rows, direction):
    return min((float(direction @ c), row["k"], k, c)
               for row in rows for k, c in extrema(row, direction))


def robust(rows):
    """Cutting planes. Finite hull gives an upper bound, full-law support a lower."""
    points = [ratio(row, [0., 0.], "pow", k)[1] for row in rows for k in (0., 1.)]
    for _ in range(80):
        a = np.array(points)
        hull = ConvexHull(a)
        if (hull.equations[:, -1] <= 0.).all():
            return dict(lo=0., hi=0., direction=[0., 0.])
        start, end = a[hull.simplices].transpose(1, 0, 2)
        vec = end-start
        proj = np.clip(-np.sum(start*vec, axis=1)/norm(vec)**2, 0., 1.)
        close = start+proj[:, None]*vec
        best = close[norm(close).argmin()]
        upper = norm(best)
        n = unit(best)
        low, site, k, extra = worst(rows, n)
        if upper-low < 1.e-11:
            return dict(lo=low, hi=upper, direction=n, worst_k=site, mix=k)
        points.append(extra)
    raise ValueError("not converged")


def finite_bounds(row, p):
    """Min/max of f(p)-f(0) over both continuous families."""
    # Arithmetic ratio of ratios is a positive quadratic over a quadratic.
    def factors(z):
        lo, hi = [response(row, z, "pow", k)[0] for k in (0., 1.)]
        return np.column_stack((lo, hi-lo))
    a, b = factors(p), factors([0., 0.])
    top, bot = np.convolve(a[1], b[0]), np.convolve(a[0], b[1])
    x, y, z = top
    u, v, w = bot
    roots = np.polynomial.polynomial.polyroots([y*u-x*v, 2*(z*u-x*w), z*v-y*w])
    ks = [0., 1., *(float(r.real) for r in roots if abs(r.imag) < 1.e-10 and 0 < r.real < 1)]
    f = [(ratio(row, p, "mix", k)[0]-ratio(row, [0., 0.], "mix", k)[0]) for k in ks]
    return [min(f), max(f)]
