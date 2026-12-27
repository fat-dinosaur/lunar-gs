"""Independent continuous ray casting. No import of the inverse dictionary or its predictors."""
import numpy as np
from camera import SUN, VIEW, T, D, ORIGIN, PITCH, SIZE, need

TERRAINS = ("flat", "tilt", "wideG+", "wideG-", "wideP+", "wideP-",
            "narrowG+", "narrowG-", "narrowP+", "narrowP-", "scarp", "waves")
MODES = ("base", "shift", "shear", "bend", "weak")


def truth(g, name, e, n):
    """Return analytic height plus its east and north partials at physical coordinates."""
    x, y = e/64, n/64
    h = (g % 5 - 2)/2
    one = np.ones_like(x)
    if name == "flat":
        return h*one, 0*one, 0*one
    if name == "tilt":
        return h + 4*x - 4*y, one/16, -one/16
    if name == "scarp":
        w = np.tanh((.8*x + .6*y - .18)/.18)
        return h + 1.8*w, .125*(1 - w*w), .09375*(1 - w*w)
    if name == "waves":
        u = np.pi*(1.35*x + .69*y) + .4
        v = np.pi*(-.85*x + 1.9*y) - .7
        a, b = 1.6*np.pi*np.cos(u), 1.1*np.pi*np.cos(v)
        return (h + 1.6*np.sin(u) + 1.1*np.sin(v) + .5*x + .2*y,
                (1.35*a - .85*b + .5)/64, (.69*a + 1.9*b + .2)/64)
    need(name in TERRAINS, "shape")
    radius = 64 if name.startswith("wide") else 32
    tilt = 2/64 if radius == 64 else 0.
    d = 4 if name.endswith("+") else -4
    rr = (e*e + n*n)/(radius*radius)
    if name[-2] == "G":
        dz = d*np.exp(-2*rr)
        r = -4*dz/(radius*radius)
    else:
        t = np.maximum(1 - rr, 0.)
        dz = d*t*t
        r = -4*d*t/(radius*radius)
    return h + tilt*(e - n) + dz, tilt + r*e, -tilt + r*n


def packet(g):
    rng = np.random.Generator(np.random.PCG64(37001 + g))
    angle = rng.uniform(0., 2*np.pi, 12)
    freq = 2*np.pi/np.exp(rng.uniform(np.log(3.), np.log(24.), 12))
    phase = rng.uniform(0., 2*np.pi, 12)
    return np.stack((freq*np.cos(angle), freq*np.sin(angle), phase), axis=1), rng.normal(size=(2, SIZE*SIZE))


def bias(mode, v):
    if mode == "shift":
        return 1.5 + 0*v
    if mode == "shear":
        return .5 + 2*v/64
    if mode == "bend":
        return 1.8*np.cos(np.pi*v/64 + .24)
    return 0*v


def detector(index, v, order):
    x, w = np.polynomial.legendre.leggauss(order)
    u = x/2
    r, c = divmod(index, SIZE)
    a = (ORIGIN[v, 0] - (c[:, None] + np.tile(u, order)))*PITCH
    b = ((r[:, None] + np.repeat(u, order)) - ORIGIN[v, 1])*PITCH
    return a, b, np.outer(w, w).ravel()/4


def rays(ids, order):
    out = {}
    for v in range(2):
        u, v0, w = detector(ids[v], v, order)
        for mode in (("base",) if v == 0 else MODES[:-1]):
            b = v0
            for _ in range(8):
                b = v0 - D[1]*bias(mode, b)
            a = u - D[0]*bias(mode, b)
            need(np.max(abs(b + D[1]*bias(mode, b) - v0)) < 1e-11, "registration inverse")
            out[v, mode] = (a, b, w)
    return out


def intersect(g, name, v, a, b, diagnostics, crosscheck=False):
    te, tn = T[v]
    z = np.zeros_like(a)
    for _ in range(9):
        e, n = a + te*z, b + tn*z
        h, x, y = truth(g, name, e, n)
        gap = z - h
        if np.max(abs(gap)) < 2e-11:
            break
        z = z - gap/(1 - te*x - tn*y)
    else:
        raise ArithmeticError("intersection residual")
    diagnostics["root_max_m"] = max(diagnostics["root_max_m"], float(np.max(abs(gap))))
    if crosscheck:
        idx = np.linspace(0, z.size - 1, 41).astype(int)
        low, high = np.full(len(idx), -25.), np.full(len(idx), 25.)
        aa, bb = a.ravel()[idx], b.ravel()[idx]
        for _ in range(50):
            mid = (low + high)/2
            h = truth(g, name, aa + te*mid, bb + tn*mid)[0]
            low, high = np.where(mid < h, mid, low), np.where(mid < h, high, mid)
        err = np.max(abs(z.ravel()[idx] - (low + high)/2))
        need(err < 1e-9, "independent bisection")
        diagnostics["bisect_max_m"] = max(diagnostics["bisect_max_m"], float(err))
    return e, n, x, y


def render(g, name, inputs, ids, beam, log, crosscheck=False):
    """Five paired conditions, same detector realization. Unvisited addresses are NaN."""
    terms, noise = inputs
    frames = np.full((len(MODES), 2, SIZE*SIZE), np.nan)
    for (v, mode), (a, b, w) in beam.items():
        e, n, x, y = intersect(g, name, v, a, b, log, crosscheck)
        norm = np.sqrt(1 + x*x + y*y)
        i = (SUN[v, 2] - x*SUN[v, 0] - y*SUN[v, 1])/norm
        em = (VIEW[v, 2] - x*VIEW[v, 0] - y*VIEW[v, 1])/norm
        log["min_cos"] = min(log["min_cos"], float(min(i.min(), em.min())))
        need(log["min_cos"] > 0, "illumination")
        for weak in ((False, True) if mode == "base" else (False,)):
            s = np.zeros_like(e)
            for k, l, p in terms:
                s += np.sin((.06 if weak else 1.)*k*e + l*n + p)
            rho = .46 + (.035 if weak else .20)*s/len(terms)
            value = (rho*(i/(i + em) if weak else i)) @ w
            value = (1. if v == 0 else .93)*value + .00065*noise[v, ids[v]]
            need(np.isfinite(value) & (value > 0.), "readout")
            frames[MODES.index("weak" if weak else mode), v, ids[v]] = value
    for j in range(1, 4):
        frames[j, 0] = frames[0, 0]
    return frames.reshape(len(MODES), 2, SIZE, SIZE)


def affine_control(ids, blank=False):
    """Flat true scene with per-camera affine registration shear. Sensor coordinates inverted."""
    out = np.full((2, SIZE*SIZE), np.nan)
    for v in (0, 1):
        a, b, w = detector(ids[v], v, 3)
        n = b/(1 - T[v, 1]/16)
        e = a + T[v, 0]*n/16
        rho = .55 + (0. if blank else .0015)*(e + .75*n)
        out[v, ids[v]] = ((1. if v == 0 else .93)*SUN[v, 2])*(rho @ w)
    return out.reshape(2, SIZE, SIZE)
