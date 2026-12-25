"""Continuous analytic surfaces. 1-D ray intersections, PSF on a fine detector."""
import numpy as np
from scipy.ndimage import gaussian_filter

SIZE, PITCH = 49, 2.
SLOPES = np.array([[-.36, 0.], [.21, 0.]])
CASES = ("plane", "null", "noise", "weak", "pit", "fold", "edge")
SEEDS = {"dev": (4117,), "holdout": (6203, 7019, 8527)}
Y, X = np.mgrid[-24:25, -24:25]*PITCH
FINE = np.arange(-54., 54.01, .5)       # 4 samples/pixel, with a 3-pixel halo
WORLD = np.arange(-80., 80.01, .125)   # different grid from both camera and solver


class Surface:
    def __init__(self, seed, case):
        self.seed, self.case = seed, case
        rng = np.random.default_rng(seed)
        self.cx, self.cy = rng.uniform(-4., 4., 2)
        self.radius = rng.uniform(11.5, 15.5)
        self.phase = rng.uniform(-np.pi, np.pi, 6)
        self.depth = rng.uniform(2.7, 4.8)

    def radial(self, x, y):
        return np.hypot(x-self.cx, y-self.cy)/self.radius

    def direction(self, x, y):
        return np.sin(.36*x+.17*y+self.phase[0])*np.cos(.28*y+self.phase[2])

    def height(self, x, y):
        if self.case == "plane":
            return np.full_like(x, 1.37)
        a, b = self.phase[:2]
        z = .73 + .47*np.sin(.17*x-.12*y+a) + .34*np.cos(.09*x+.23*y+b)
        z += .043*x-.016*y
        if self.case == "fold":
            z += 13.5*np.tanh((x-self.cx+3.6*np.sin(y*.2+a))/1.1)
        else:
            r = self.radial(x, y)
            z += .86*np.exp(-((r-1)/.165)**2)-self.depth*np.exp(-(r/.675)**4)
        if self.case == "edge":
            z += 31.
        return z

    def gray(self, x, y):
        a, b, c, d, e, f = self.phase
        rows = .105*np.sin(.99*y+a)+.059*np.cos(.47*y+b)
        signal = (.081*np.cos(.46*x+.19*y+c)+.061*np.sin(.92*x-.32*y+d)
                  + .074*np.sin(.22*x+.14*y+e)*np.cos(.31*y+f))
        if self.case in ("null", "noise"):
            return .48+rows+np.zeros_like(x)
        if self.case == "weak":
            return .48+rows+.055*signal
        return .48+.55*rows+signal

    def sample(self):
        z = self.height(X, Y)
        if self.case in ("plane", "null", "noise", "weak"):
            init = np.full_like(z, .73)
        else:
            rng = np.random.default_rng([self.seed, 37])
            other = gaussian_filter(rng.normal(size=z.shape), 1.25)
            init = np.round((z+.46*other/other.std())/.9)*.9+.13
        return z, self.gray(X, Y), self.direction(X, Y), init

    def reference(self, shift=0.):
        # Physical target and multi-intersection diagnostics. No point splats.
        h = self.height(WORLD[None, :], FINE[:, None])
        h = np.broadcast_to(h, (len(FINE), len(WORLD)))
        if shift:
            h = h + shift*self.direction(WORLD[None, :], FINE[:, None])
        output, fraction, labels = [], [], []
        for slope in SLOPES[:, 0]:
            radiance = np.empty((len(FINE), len(FINE)))
            multi = np.empty_like(radiance, dtype=bool)
            for i, (y, values) in enumerate(zip(FINE, h)):
                u = WORLD+slope*values
                h_top, count = trace(u, values, FINE)
                multi[i] = count > 1
                radiance[i] = self.gray(FINE-slope*h_top, y)
            fine = gaussian_filter(radiance, sigma=.60*4, truncate=4.)
            output.append(fine[12:-12:4, 12:-12:4])
            fraction.append(multi[12:-12, 12:-12].mean())
            labels.append(multi[12:-12:4, 12:-12:4])
        return np.stack(output), np.array(fraction), np.stack(labels)

    def observe(self, reference):
        # No perturbation at all in the pure null or plane controls.
        noisy = reference.copy()
        if self.case not in ("null", "plane"):
            scale = .009 if self.case == "noise" else .005
            rng = np.random.default_rng([self.seed, 91])
            noisy += rng.normal(0., scale, noisy.shape)
        if self.case == "edge":
            noisy[0, :5] = np.nan
            noisy[1, :, -6:] = np.nan
            noisy[0, 19:23, 20:25] = np.nan
        return noisy


def trace(u, height, targets):
    """Interpolate each monotone branch; nearest intersection has largest z."""
    signs = np.sign(np.diff(u))
    turns = np.flatnonzero(np.diff(signs) != 0)+1
    if not len(turns):
        if not u[0] <= targets[0] <= targets[-1] <= u[-1]:
            raise RuntimeError("undersized terrain")
        return np.interp(targets, u, height), np.ones(len(targets), int)
    top = np.full_like(targets, -np.inf)
    count = np.zeros(len(targets), int)
    for a, b in zip(np.r_[0, turns], np.r_[turns, len(u)-1]):
        x, z = u[a:b+1], height[a:b+1]
        if x[0] > x[-1]:
            x, z = x[::-1], z[::-1]
        inside = (x[0] <= targets) & (targets <= x[-1])
        if a > 0:
            inside &= targets != u[a]   # shared turning vertex counted once
        top[inside] = np.maximum(top[inside], np.interp(targets[inside], x, z))
        count += inside
    if not count.min():
        raise RuntimeError("uncovered fine ray")
    return top, count
