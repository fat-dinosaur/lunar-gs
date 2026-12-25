"""New artificial pushbroom-like patches only. No project data or file access."""
import numpy as np
from scipy.ndimage import gaussian_filter

SEEDS = (214031, 214067)
CASES = ("peak", "twin", "noisy", "pose", "light", "stripe", "flat", "period", "holes")
N, G = 129, 1.5
Y, X = (np.indices((N, N), dtype=float)-64.)*G
PLANE = 1700000.+.085*X-.041*Y


def surface(x, y):
    dome = 3.9*np.exp(-.5*(((x-12)/10)**2+((y+9)/13)**2))
    basin = 2.5*np.exp(-.5*(((x+21)/15)**2+((y-14)/10)**2))
    return 1.5+.004*x-.003*y+.29*np.sin(.11*x+.035*y)+dome-basin


def displaced(x, y):
    return 1.5+.8*(surface(x-4.5, y)-1.5)


def reference(case):
    return PLANE+(displaced(X, Y) if case == "twin" else surface(X, Y))


def slopes(x, y, view, case):
    u, v = x/96, y/96
    if view == 0:
        sx, sy = -.34+.017*v+.007*u, -.018+.008*v
    else:
        sx, sy = .19-.014*v+.01*u, .023+.01*u
    return sx, (0.*sy if case == "stripe" else sy)


def displacement(x, y, view, case):
    sx, sy = slopes(x, y, view, case)
    h = surface(x, y)
    if case == "twin":
        # B plus a local pose field s*(H-B) maps exactly like H.
        b = displaced(x, y)
        if not (np.allclose(sx*b+sx*(h-b), sx*h, atol=2.e-14, rtol=0.) and
                np.allclose(sy*b+sy*(h-b), sy*h, atol=2.e-14, rtol=0.)):
            raise ArithmeticError("paired rays differ")
    dx, dy = sx*h, sy*h
    if view == 1 and case in ("pose", "light", "period"):
        u, v = x/96, y/96
        dx += G*(.29+.13*v-.055*u+.15*v*v)
        dy += G*(-.11+.07*u+.09*v*v)
    return dx, dy


def render(seed, case, view):
    # Invert the continuous terrain-to-detector map, then integrate a finer PSF.
    axis = (np.arange(-8, 2*N+8)*.5-.25-64)*G
    u, v = np.meshgrid(axis, axis)
    x, y = u, v
    for _ in range(12):
        dx, dy = displacement(x, y, view, case)
        x, y = u-dx, v-dy
    dx, dy = displacement(x, y, view, case)
    if max(abs(x+dx-u).max(), abs(y+dy-v).max()) > 1.e-7:
        raise ArithmeticError("unstable synthetic inverse")
    phases = np.random.default_rng([seed, 14]).uniform(-np.pi, np.pi, 6)
    gray = .5+np.zeros_like(x)
    if case == "stripe":
        gray += .12*np.sin(.82*y+phases[0])+.08*np.cos(.42*y+phases[1])
    elif case == "period":
        gray += .17*np.cos((2*np.pi/(2.4*G))*x+phases[2])
    elif case != "flat":
        terms = ((.12, .53, .24), (.08, .72, -.39), (.065, .26, .54),
                 (.06, 1.17, .21), (.048, -.31, .96), (.04, .18, -.31))
        for (amp, a, b), phase in zip(terms, phases):
            gray += amp*np.sin(a*x+b*y+phase)
    if view == 1 and case == "light":
        gray = (.84+.08*x/96-.10*y/96)*gray+.065+.045*y/96
    if view == 1 and case == "holes":
        gray *= 1-.57*np.exp(-.5*((x-10)/13)**2-.5*((y+6)/7)**2)
    blurred = gaussian_filter(gray, 1.2)[8:-8, 8:-8]
    frame = blurred.reshape(N, 2, N, 2).mean(axis=(1, 3))
    if case not in ("flat", "stripe"):
        frame += np.random.default_rng([seed, 37, view]).normal(0., .004, frame.shape)
    if case == "holes":
        if view == 0:
            frame[53:68, 45:57] = np.nan
        else:
            frame[69:73, 78:105] = np.nan
    return frame


def inputs(seed, case):
    if seed not in SEEDS or case not in CASES:
        raise ValueError("unregistered synthetic case")
    rng = np.random.default_rng([seed, 484])
    noise = rng.standard_normal((N, N))
    smooth = gaussian_filter(rng.standard_normal((N, N)), 1.1)
    smooth /= smooth.std()
    if case == "noisy":
        height, a, b, tick = surface(X, Y), .95, .18, .45
    elif case == "pose":
        height, a, b, tick = surface(X, Y), .06, .035, .1
    else:
        height, a, b, tick = displaced(X, Y), .34, .13, .45
    initial = np.rint((height+a*noise+b*smooth)/tick)*tick
    if case == "holes":
        initial[62:69, 57:66] = np.nan
        initial[78:84, 76:83] = np.nan
    im = np.stack([render(seed, case, i) for i in range(2)])
    s = np.stack([np.stack(slopes(X, Y, i, case), axis=-1) for i in range(2)])
    return im, PLANE.copy(), PLANE+initial, s
