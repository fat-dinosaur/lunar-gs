"""R161. All inputs are artificial points in the registered primary A interpolant."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repeat_projection import build
from repeat_projection._source import geometry as geo

RAD = 1.e-6                        # rad per microradian
ANGLE, RATE = 20., 200.             # microradian, microradian/s
SHIFT, STRAIN = 2., .02             # px and px/px
PIDS = ("M188670665RC", "M188684964RC")
R = 1737400.


def require(ok, cause):
    if not np.all(ok):
        raise ValueError(cause)


def cameras():
    cams = build("primary", "A")
    require(tuple(cams) == PIDS and geo.R == R, "A contract")
    c1, c2 = cams.values()
    ms = float(geo.metadata(c2.pid)["LINE_EXPOSURE_DURATION"].split()[0])
    c2.seconds = ms * .001 * (1. + geo.CAL["MULTIPLI_LINE_ERROR"])
    return c1, c2


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / norm(x)[..., None]


def world(en, h):
    return geo.world(*geo.coordinates("primary", *en.T), h)


def d_world(en, h):
    lon, lat = np.deg2rad(geo.coordinates("primary", *en.T))
    std = np.deg2rad(geo.SOURCE["sites"]["primary"]["latitude"])
    c, s, a, b = np.cos(lon), np.sin(lon), np.cos(lat), np.sin(lat)
    east = np.stack((-s, c, 0.*s), axis=1) * (a / np.cos(std))[:, None]
    north = np.stack((-b*c, -b*s, a), axis=1)
    up = np.stack((a*c, a*s, b), axis=1)
    t = np.broadcast_to(1.+np.asarray(h)/R, s.shape)[:, None]
    return np.stack((east*t, north*t, up), axis=2)


def project(c, en, h):
    p = c.project(*en.T, h, min_margin=64)
    require(p.valid, "insufficient 64 px support")
    return np.column_stack(p[:2])


def scan(c, p, v):
    """Interpolate the homogeneous scan, not separately interpolated pose factors."""
    i = c._index(v)
    left, right = c._m[:, :, i].transpose(2, 0, 1), c._m[:, :, i+1].transpose(2, 0, 1)
    dm = (right-left)/(c.knots[i+1]-c.knots[i])[:, None, None]
    m = left + (v-c.knots[i])[:, None, None]*dm
    z = np.column_stack((np.ones(len(v)), p-c._p0))
    return ((m @ z[..., None])[..., 0], (dm @ z[..., None])[..., 0], m[:, :, 1:])


def differential(c, p, uv):
    """Pixel Jacobians wrt lunar xyz (m), then active camera-axis rotation (µrad)."""
    q, dv, m = scan(c, p, uv[:, 1])
    require(abs(q[:, 0]) < 2.e-8, "not a scan root")
    r = q[:, 1] / q[:, 2]
    s = np.sqrt(1.-4*c.k*(c.f*r)**2)
    k = 2*c.f/(c.pitch*s*(1.+s))
    # X=0, q=R^T(P-O), R -> R exp([w]x). At fixed line delta q=q cross w.
    z = r*0.
    rot = np.stack((z, -q[:, 2], q[:, 1], q[:, 2], z, z, -q[:, 1], z, z),
                   axis=1).reshape(-1, 3, 3)
    f = np.concatenate((m, rot*RAD), axis=2)
    line = -f[:, 0, :] / dv[:, :1]
    col = (k/q[:, 2])[:, None]*(f[:, 1, :]-r[:, None]*f[:, 2, :] +
                               (dv[:, 1]-r*dv[:, 2])[:, None]*line)
    jac = np.stack((col, line), axis=1)
    return jac[:, :, :3], jac[:, :, 3:]


def ground_jac(c, en, h, uv):
    return differential(c, world(en, h), uv)[0] @ d_world(en, h)


def anchor(c1, en, h0, tilted):
    """Solve the two flat-coordinate unknowns, keeping the A1 correspondence."""
    new = en.copy()
    for _ in range(4):
        uv = project(c1, new, h0)
        if norm(uv-tilted).max() < 5.e-9:
            break
        j = ground_jac(c1, new, h0, uv)[:, :, :2]
        new += np.linalg.solve(j, (tilted-uv)[..., None])[..., 0]
    error = norm(project(c1, new, h0)-tilted)
    require(error < 1.e-8, "A1 reindex failure")
    return new, error


def spin(c, p, uv, t0, coeff):
    """Finite active rotation; re-solve X=0 at the changed line. No derivative proxy."""
    v = uv[:, 1].copy()
    w, slope = coeff.reshape(2, 3)*RAD
    for _ in range(10):
        q, dv, _ = scan(c, p, v)
        a = w + ((v-t0)*c.seconds)[:, None]*slope
        rot = Rotation.from_rotvec(-a)
        x, y, z = rot.apply(q).T
        if np.max(abs(x)) < 1.e-9:
            break
        # Quasi-Newton step. Final closure is checked even for the time-varying case.
        v -= x/rot.apply(dv)[:, 0]
    require((abs(x) < 1.e-9) & (z > 0.) & (abs(v-uv[:, 1]) < 64.), "scan closure")
    yu = c.f*y/z
    u = 2*yu/(1.+np.sqrt(1.-4*c.k*yu*yu))/c.pitch+c.bore-1.
    lo, hi = c.span
    require((v >= 63.51) & (v <= c.nl-64.51) & (u >= lo+63.51) & (u <= hi-64.51),
            "rotated point at margin")
    return np.column_stack((u, v))


def angular_bound(c, p, target, rate):
    """Necessary conditions in µrad, all selected singles and pairs, up to 0.1 px.

    Return a lower bound on worst pixel error, clipped at 0.1, and a lower bound
    on required angular speed to allow 0.01 px (assuming the angle cap).
    Uses the whole table to majorize scan speed rather than one local cell.
    """
    u, v = target.T
    q = scan(c, p, v)[0]
    d = c.pitch*(u+1.-c.bore)
    r = d / (c.f*(1.+c.k*d*d))
    dest = unit(np.column_stack((r*0., r, r*0.+1)))
    src = unit(q)
    delta = dest-src
    # Lipschitz constants for q/|q| and dest(u) on the ±0.1 px neighbourhood.
    dm = np.diff(c._m, axis=2)/np.diff(c.knots)
    m = (norm(dm[:, 0, :].T).max() +
         np.linalg.norm(dm[:, 1:, :], axis=(0, 1)).max()*norm(p-c._p0))
    require((norm(q) > .1*m) & (c.k >= 0.), "bound hypotheses")
    per_line = m/(norm(q)-.1*m)/RAD
    per_column = abs(c.pitch/c.f)/RAD   # |(1-k d²)/(1+k d²)²| <= 1
    lips = np.hypot(per_line, per_column)
    dist = lambda a: norm(a[:, None, :]-a[None, :, :])
    dt = abs(v[:, None]-v[None, :])*c.seconds
    excess = dist(delta)/RAD-ANGLE*dist(src)
    denom = (1.+ANGLE*RAD)*(lips[:, None]+lips[None, :])
    single = (norm(delta)/RAD-ANGLE)/lips
    pair = (excess-rate*dt)/(denom+2*rate*c.seconds)
    lb = min(.1, max(0., np.max(single), np.max(pair)))
    rate_lb = np.max((excess-.01*denom)/(dt+.02*c.seconds))
    # Numerical guard is not an interval arithmetic proof.
    return max(0., lb-1.e-8), max(0., rate_lb-1.e-4), np.max(norm(delta)/RAD-.01*lips)


def designs(uv, angular, period):
    """N×2×p designs. Native image offsets and physical rotations are alternatives."""
    n = len(uv)
    tr = np.broadcast_to(np.eye(2), (n, 2, 2))
    j = np.stack((-uv[:, 1], uv[:, 0]), axis=1)[..., None]
    t = uv[:, 1, None, None]
    return dict(shift=tr, rigid=np.dstack((tr, j)), line=np.dstack((tr, tr*t)),
                affine=np.dstack((tr, tr*uv[:, 0, None, None], tr*t)),
                spin=angular, drift=np.dstack((angular, angular*(t*period))))


def ls(a, y):
    """Column normalization to reduce differences between angle and rate units."""
    m = a.reshape(-1, a.shape[-1])
    s = np.linalg.norm(m, axis=0)
    x, _, rank, _ = np.linalg.lstsq(m/s, y, rcond=1.e-12)
    require(rank == m.shape[1], "dependent nuisance columns")
    return x/s.reshape((-1,)+(1,)*(x.ndim-1))


def singular(a, y):
    """Projected sensitivities in RMS px for a 1% unit slope."""
    m = a.reshape(-1, a.shape[-1])
    b = y.reshape(-1, 2)
    return np.linalg.svd(b-m @ ls(a, b), compute_uv=False)/np.sqrt(len(y))


def correction(c, name, a, p, base, target, center, fit):
    """Return a budgeted witness, free size and remaining scale. Not a feasibility dual."""
    diff, x = target-base, base-center
    if name in ("spin", "drift"):
        coef = np.zeros(6)
        coef[:a.shape[2]] = ls(a[fit], diff[fit].ravel())
        bounds = np.array([min(base[:, 1].min(), target[:, 1].min())-64.,
                           max(base[:, 1].max(), target[:, 1].max())+64.])
        size = norm(coef[:3]+((bounds-center[1])*c.seconds)[:, None]*coef[3:]).max()
        rate = norm(coef[3:])
        scale = 1./max(1., size/ANGLE, rate/RATE)
        uv = spin(c, p, base, center[1], coef*scale)
        free = a @ coef[:a.shape[2]]
        linerr = norm(uv-base-free*scale).max()
        return uv, size, rate, scale, free, linerr, coef*scale
    if name == "rigid":
        a1, a2 = x[fit].T
        b1, b2 = (target[fit]-target[fit].mean(axis=0)).T
        angle = np.arctan2(a1@b2-a2@b1, a1@b1+a2@b2)
        t = diff[fit].mean(axis=0)

        def rigid(z):
            cs, sn = np.cos(z*angle)-1., np.sin(z*angle)
            return z*t + x @ np.array([[cs, sn], [-sn, cs]])

        free = rigid(1.)
        size, grad = norm(free).max(), abs(2*np.sin(.5*angle))
        scale = 1./max(1., (norm(t)+abs(angle)*norm(x).max())/SHIFT, abs(angle)/STRAIN)
        return base+rigid(scale), size, grad, scale, free, 0., np.r_[t, angle]*scale
    coef = ls(a[fit], diff[fit].ravel())
    free = a @ coef
    size = norm(free).max()
    grad = 0. if name == "shift" else np.linalg.norm(coef[2:].reshape(-1, 2), ord=2)
    scale = 1./max(1., size/SHIFT, grad/STRAIN)
    return base+scale*free, size, grad, scale, free, 0., coef*scale
