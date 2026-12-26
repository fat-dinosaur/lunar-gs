"""Independent synthetic test bench. No project data or renderer imports.

First ray intersections on a continuous procedural height field, evaluated
on a 0.5 m lattice for speed. The solver never sees this lattice.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

PITCH = 2.
NOMINAL = ((-.3365, -.0024), (.161, .0111))


def _waves(x, y, rng, lo, hi, n):
    out = np.zeros_like(x)
    for lam in np.geomspace(lo, hi, n):
        a, phase = rng.uniform(0, 2*np.pi, 2)
        out += np.cos((2*np.pi/lam)*(np.cos(a)*x + np.sin(a)*y) + phase)
    return out*np.sqrt(2/n)


def _terrain(x, y, seed, cliff, datum):
    rng = np.random.default_rng(seed)
    z = 3.6*_waves(x, y, rng, 55, 165, 6)
    z += 1.0*_waves(x, y, rng, 19, 46, 7)
    z += .26*_waves(x, y, rng, 9, 18, 8)
    z += .04*x-.022*y
    if cliff:
        z += 11*np.tanh((x+.16*y+5*np.sin(y/23))/1.35)
    return z + datum


def make(seed, *, n=96, slopes=NOMINAL, cliff=False, datum=0., lighting="fixed",
         quant_px=1., initial_sd=.28, texture=1.):
    slope = np.asarray(slopes, dtype=float)
    axis = (np.arange(n)-(n-1)/2)*PITCH
    x, y = np.meshgrid(axis, axis)
    truth = _terrain(x, y, seed, cliff, datum)
    step = .5
    edge = int(np.ceil((n*PITCH/2+60*np.abs(slope).max()+5)/step))
    grid = np.arange(-edge, edge+1)*step
    xx, yy = np.meshgrid(grid, grid)
    dense = _terrain(xx, yy, seed, cliff, datum)
    if np.max(np.abs(dense)) > 60:
        raise RuntimeError("simulation exceeds search domain")
    dy, dx = np.gradient(dense, step)
    rng = np.random.default_rng([seed, 1])
    albedo = .45 + texture*(.09*_waves(xx, yy, rng, 5, 26, 15)
                             + .04*_waves(xx, yy, rng, 28, 82, 7))
    raw = np.random.default_rng([seed, 2])
    fine = (np.arange(n*2)-(n*2-1)/2)*(PITCH/2)
    u, v = np.meshgrid(fine, fine)
    images, fold = [], []

    def at(source, px, py):
        return map_coordinates(source, (py/step+edge, px/step+edge),
                               order=1, mode="nearest", prefilter=False)

    for i, (se, ss) in enumerate(slope):
        # Descend along a detector ray, saving the first positive-to-
        # negative crossing. Keep counting crossings to diagnose folds.
        hit = np.zeros_like(u, dtype=int)
        upper = np.full_like(u, np.ceil(dense.max())+1.)
        lower = upper.copy()
        prev = np.ones_like(u, bool)
        for h in np.arange(np.ceil(dense.max())+1., np.floor(dense.min())-2., -.5):
            above = h > at(dense, u-se*h, v-ss*h)
            found = prev & ~above
            first = found & (hit == 0)
            upper[first], lower[first] = h+.5, h
            hit += found
            prev = above
        if not hit.min():
            raise ArithmeticError("ray missed surface")
        fold.append(float((hit > 1).mean()))
        for _ in range(14):
            mid = .5*(upper+lower)
            above = mid > at(dense, u-se*mid, v-ss*mid)
            upper = np.where(above, mid, upper)
            lower = np.where(above, lower, mid)
        h = .5*(upper+lower)
        px, py = u-se*h, v-ss*h
        changed = i == 1 and lighting == "spatial"
        a, b = (-.35, .60) if changed else (.48, -.32)
        mu = (1-a*dx-b*dy)/np.sqrt(1+dx*dx+dy*dy)
        radiance = albedo*(.42 + .58*np.clip(mu, .05, 1.3))
        if changed:
            radiance *= 1+.12*np.sin(xx/23+.4)*np.cos(yy/31)
        samples = at(radiance, px, py)
        pixels = samples.reshape(n, 2, n, 2).mean((1, 3))
        pixels = gaussian_filter(pixels, .5)
        if i == 1 and lighting in ("affine", "spatial"):
            pixels = .78*pixels + .055
        images.append((pixels+raw.normal(0, .009, pixels.shape)).clip(0, 1))

    # Analytic, deliberately degradable stereo-like input. Neither the
    # noise nor quantization phase is known to the estimator.
    rng = np.random.default_rng([seed, 3])
    perturb = gaussian_filter(rng.normal(size=truth.shape), 1.35)
    perturb *= initial_sd/perturb.std()
    increment = quant_px*PITCH/np.linalg.norm(slope[0]-slope[1])
    phase = rng.uniform(-.5, .5)*increment
    initial = np.rint((truth+perturb-phase)/increment)*increment + phase
    if np.max(np.abs(initial)) > 60:
        raise RuntimeError("initialization exceeds search domain")
    return (np.array(images, dtype=np.float32), initial.astype(np.float32),
            slope, truth, dict(increment_m=float(increment), multi_ray=fold))
