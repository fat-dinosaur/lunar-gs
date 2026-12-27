"""R161 supplemental checks specified after the first geometric experiment."""
import argparse

import numpy as np

from audit import HERE, basis, cameras, encode, finite, grid
from gauge import (ANGLE, RAD, RATE, d_world, designs, ls, norm, require, scan,
                   unit, world)


def speeds(c, p):
    """Global bounds for this set of points throughout the scan, in m and m/line."""
    def envelope(table):
        return (norm(table[:, 0].T).max() +
                np.linalg.norm(table[:, 1:], axis=(0, 1)).max()*norm(p-c._p0))

    dm = np.diff(c._m, axis=-1)/np.diff(c.knots)
    return envelope(c._m), envelope(dm), envelope(dm[1:2])


def uniqueness(c, width=250., length=2100., height=11000.):
    """Sufficient monotonicity over each perturbed time segment, not beyond its caps."""
    # The chart radius is bounded by a meridian, a parallel, then a radial segment.
    # |latitude| < 60 degrees for the registered standard parallel.
    from gauge import geo
    require(abs(geo.SOURCE["sites"]["primary"]["latitude"]) < 60., "standard latitude")
    p = c._p0 + np.array([[height + length + 2*width, 0., 0.]])
    q, m, _ = speeds(c, p)
    dm = np.diff(c._m, axis=-1)/np.diff(c.knots)
    sign = np.sign(c._m[0, 0, -1]-c._m[0, 0, 0])
    floor = (sign*dm[0, 0]-norm(dm[0, 1:].T)*norm(p-c._p0)).min()
    lower = floor - RAD*(ANGLE*m[0] + RATE*c.seconds*q[0])
    require(lower > 0., "monotonicity not established")
    return dict(slope=lower, speed_m_per_line=m[0], norm_m=q[0])


def linear_bound(c, p, target):
    """Lower bound for any angle vector affine in time meeting both budgets.

    Only target ±0.1 pixel is used. Eliminate a single unknown intercept and
    its slope through all pair inequalities. No local fit coefficients enter.
    """
    u, v = target.T
    q = scan(c, p, v)[0]
    src = unit(q)
    d = c.pitch*(u+1.-c.bore)
    r = d/(c.f*(1.+c.k*d*d))
    g = (r/np.hypot(1., r)-src[:, 1])/RAD
    intercept = ANGLE*np.hypot(src[:, 0], src[:, 2]-1.)+.5*RAD*ANGLE**2
    _, m, my = speeds(c, p)
    floor = norm(q)-.1*m
    require((floor > 0.) & (c.k >= 0.), "local direction bound")
    # The derivative of the normalized Y uses only Ydot and the norm change.
    y_max = (abs(q[:, 1])+.1*my)/floor
    y_rate = (my + y_max*m)/floor/RAD
    lips = np.hypot(abs(c.pitch/c.f)/RAD, y_rate + ANGLE*m/floor + RATE*c.seconds)
    i, j = np.triu_indices(len(v), 1)
    dt = (v[i]-v[j])*c.seconds
    dg = g[i]-g[j]
    positive = dt != 0.
    dtp = abs(dt[positive])
    dgp = dg[positive]*np.sign(dt[positive])
    base = intercept[i]+intercept[j]
    inc = lips[i]+lips[j]

    def allowed(eps):
        pad = base+eps*inc
        if np.any(abs(dg[~positive]) > pad[~positive]):
            return False
        a = max(-RATE, ((dgp-pad[positive])/dtp).max(initial=-np.inf))
        b = min(RATE, ((dgp+pad[positive])/dtp).min(initial=np.inf))
        return a <= b

    lo, hi = 0., .1
    for _ in range(35):
        mid = .5*(lo+hi)
        if allowed(mid):
            hi = mid
        else:
            lo = mid
    return max(0., lo-1.e-8)


def depth_effect(c, en, uv, w, d, rel):
    """Slope derivative, and algebraic ablation of 1/Z in its column only."""
    p = world(en, 0.)
    q, dv, m = scan(c, p, uv[:, 1])
    t = d_world(en, 0.)
    vec = t[:, :, 2] - (t[:, :, :2] @ w[..., None])[..., 0]
    q0 = (m @ vec[..., None])[..., 0]
    line = -q0[:, 0]/dv[:, 0]
    v = q0 + dv*line[:, None]
    r = q[:, 1]/q[:, 2]
    s = np.sqrt(1.-4*c.k*(c.f*r)**2)
    num = 2*c.f/(c.pitch*s*(1.+s))*(v[:, 1]-r*v[:, 2])
    require(abs(d-np.stack((num/q[:, 2], line), axis=1)) < 1.e-11, "depth identity")
    out = []
    for i in range(15):
        ix = slice(85*i, 85*(i+1))
        z = q[ix, 2]
        frozen = np.column_stack((num[ix]/z[24], line[ix]))
        design = designs(uv[ix]-uv[ix][24], np.zeros((85, 2, 3)), c.seconds)["affine"]
        signals = []
        for h in .01*rel[ix].T:
            def residual(coef):
                y = coef*h[:, None]
                return y-design @ ls(design[:49], y[:49].ravel())

            full, removed = residual(d[ix]), residual(frozen)
            signals.append([norm(full).max(), norm(removed).max(), norm(full-removed).max()])
        out.append([np.ptp(z), *signals[0], *signals[1]])
    return dict(maxima=np.max(out, axis=0).tolist(), center=out[7])


def run(pair):
    c1, c2 = pair
    out = dict(scan=uniqueness(c2), depth={}, lower={})
    pick = np.isin(np.arange(1275) % 85, (0, 6, 24, 42, 48))
    for width in (128, 64, 32, 16):
        rel, en = grid(width)
        _, uv, _, j, w, d = basis(pair, en, 0.)
        out["depth"][str(width)] = depth_effect(c2, en, uv, w, d, rel)
        n = unit(j[7*85+24, 1, :2])
        for tag, normal in zip(("E", "N", "L", "C"), ([1., 0.], [0., 1.], n, [-n[1], n[0]])):
            for group, xy in (("reset", rel), ("global", en)):
                _, target, _, _, _, p = finite(pair, en[pick], 0., xy[pick] @ (.01*np.array(normal)))
                key = str(width)+"/"+tag
                out["lower"][key+"/"+group] = linear_bound(c2, p, target)
                if group == "reset":
                    lbs = [linear_bound(c2, p[i:i+5], target[i:i+5]) for i in range(0, 75, 5)]
                    out["lower"][key+"/local"] = [min(lbs), max(lbs)]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    dest = HERE/"supplement.json"
    data = run(cameras())
    if args.record:
        dest.write_text(encode(data), encoding="utf-8", newline="\n")
    else:
        require(dest.read_text(encoding="utf-8") == encode(data), "different numerical output")
        print("R161 supplemental checks passed")
