"""Deterministic east profiles, ray-integrate positive signals before taking logs."""
from itertools import product
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"shape_truth"))
from camera import SUN, VIEW
sys.path.pop(0)
T = VIEW[:, 0]/VIEW[:, 2]
D = float(T[0]-T[1])
GRID = np.arange(-17, 18)/2
SHIFT = .15
GEOM = ("Lambert", "LS")
FLATS = ("zero", "constant", "post_line", "pre_line", "G_times", "pre_mimic",
         "point", "ramp", "level")
THETA = (0, 90, 180, 270)


def texture(x, theta):
    if theta == "gaussian":
        return -x*x/200
    if theta is None:
        return 0*x
    r = np.pi*x/4 + np.radians(theta)
    return .1*np.sin(r) + .035*np.sin(2*r-.6)


def terrain(kind, x):
    if kind == "slope":
        return .02*x, np.full_like(x, .02)
    if kind == "level":
        return np.full_like(x, SHIFT/D), x*0
    wave, phi = kind
    angle = x*(2*np.pi/wave)+np.radians(phi)
    return .0075*wave*np.cos(angle), -.015*np.pi*np.sin(angle)


def ray(kind, view, v):
    # Contraction factor below .02 for every profile, irrespective of the sampled ray.
    x = v.copy()
    for _ in range(11):
        x = v + T[view]*terrain(kind, x)[0]
    z, g = terrain(kind, x)
    err = float(np.max(abs(x-T[view]*z-v)))
    if err > 1.e-12 or np.max(abs(g)) > .048:
        raise ArithmeticError("profile inversion")
    return x, z, g, err


def reflection(g, view, law):
    normal = np.sqrt(1+g*g)
    i = (SUN[view, 2]-SUN[view, 0]*g)/normal
    e = (VIEW[view, 2]-VIEW[view, 0]*g)/normal
    if min(np.min(i), np.min(e)) <= 0:
        raise ArithmeticError("shadow")
    if law == "LS":
        return (i/(i+e)) / (SUN[view, 2]/(SUN[view, 2]+VIEW[view, 2]))
    return i/SUN[view, 2]


def integrate(j, weights):
    y = j @ weights
    if np.any(y <= 0):
        raise ArithmeticError("nonpositive")
    return np.log(y)


def cases(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    v = GRID[:, None] + .3125*nodes
    w = weights/2
    for wave, phi, law, theta in product((16, 32), (0, 45, 90, 180, 225, 270),
                                           GEOM, (None, *THETA)):
        key = (wave, phi)
        x1, _, g1, r1 = ray(key, 0, v)
        x2, _, g2, r2 = ray(key, 1, v)
        _, z2, _, r3 = ray(key, 1, GRID)
        source = .4*np.exp(texture(x1, theta))
        target = .4*np.exp(texture(x2, theta))
        a = integrate(source*reflection(g1, 0, law), w)
        b = integrate(target*reflection(g2, 1, law), w)
        ref = integrate(target*reflection(g2, 0, law), w)
        category = "uniform" if theta is None else "texture"
        yield dict(key=f"{category}_{wave}_{phi}_{law}_{theta}", group=category, law=law,
                   wave=wave, phase=phi, theta=theta, a=a, b=b, transport=ref,
                   effective=D*z2[1:-1], terrain=D*z2[1:-1], root=max(r1, r2, r3), C=False, V=True)
    for theta in THETA:
        for mode in FLATS:
            yield flat(theta, mode, v, w)
    for mode in ("level", "point", "pre_mimic", "slope"):
        for law in GEOM if mode == "slope" else ("either",):
            yield flat("gaussian", mode, v, w, law)
    blank = np.full_like(GRID, np.log(.4))
    yield dict(key="blank", group="extra", law="either", a=blank, b=blank,
               effective=GRID[1:-1]*0, terrain=GRID[1:-1]*0, root=0., C=True, V=True)


def flat(theta, mode, v, w, law="either"):
    def signal(q):
        return .4*np.exp(texture(q, theta))
    category = "flat"
    d = 0*GRID[1:-1]
    true = d.copy()
    a = integrate(signal(v), w)
    b = a.copy()
    err = 0.
    if mode == "constant":
        b -= .010
    elif mode == "post_line":
        b -= .005+.002*GRID
    elif mode == "pre_line":
        b = integrate(signal(v)*np.exp(-(.005+.002*v)), w)
    elif mode == "G_times":
        # Apply the declared detector-level perturbation including two halo sites.
        ext = np.arange(-18, 19)[:, None]/2 + (v[17]-GRID[17])
        log_full = integrate(signal(ext), w)
        b -= SHIFT*(log_full[2:]-log_full[:-2])
    elif mode == "pre_mimic":
        if theta == "gaussian":
            # log[R(v-SHIFT)/R(v)] is affine. No shift in this world.
            factor = (SHIFT*v-.5*SHIFT**2)/100
        else:
            factor = texture(v-SHIFT, theta)-texture(v, theta)
        b = integrate(signal(v)*np.exp(factor), w)
    elif mode in ("point", "ramp"):
        category = "drift"
        d = np.full_like(d, SHIFT) if mode == "point" else .10+.01*GRID[1:-1]
        b = integrate(signal(v-(SHIFT if mode == "point" else .10+.01*v)), w)
    elif mode in ("level", "slope"):
        category = "control"
        x1, _, g1, r1 = ray(mode, 0, v)
        x2, _, g2, r2 = ray(mode, 1, v)
        _, z2, _, r3 = ray(mode, 1, GRID)
        off = T[0]*SHIFT/D if mode == "level" else 0.
        a = integrate(signal(x1-off)*reflection(g1, 0, law), w)
        b = integrate(signal(x2-off)*reflection(g2, 1, law), w)
        true = d = D*z2[1:-1]
        err = max(r1, r2, r3)
    elif mode != "zero":
        raise ValueError(mode)
    if theta == "gaussian":
        category = "extra"
    c = mode not in ("G_times", "pre_mimic", "ramp", "slope") or theta == "gaussian" and mode == "pre_mimic"
    return dict(key=f"{mode}_{theta}_{law}", group=category, theta=theta, mode=mode, law=law,
                a=a, b=b, effective=d, terrain=true, root=err, C=c, V=True)
