"""Deterministic E018 synthetic benchmark. Run demo.py, or demo.py --time."""
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psf_motion_cone as pm
from psf_motion_cone._kernel import Q, P

D = (0, -1/64, 1/64, -1/8, 1/8, -3/8, 3/8, -1/2, 1/2)
NOISE = ((0., "clean"), (.001, "alternating"), (.001, "offset"),
         (.01, "alternating"), (.01, "offset"))
GUARD = 2e-12
NAMES = ("flat", "low", "edge", "mixture", "spikes", "high", "alias", "ambiguous")
METHODS = ("integrated", "project", "unit", "binomial", "interval")


def transfer(w):
    return np.sinc(w / (2 * math.pi)) * math.exp(-(.75 * w)**2 / 2)


def tones(x, params, center=.5):
    value = np.full_like(x, center, dtype=float)
    deriv = np.zeros_like(value)
    for coeff, w, phase in params:
        h = coeff * transfer(w)
        value += h * np.sin(w * x + phase)
        deriv += h * w * np.cos(w * x + phase)
    return value, deriv


def phi(x):
    return np.exp(-x*x/2) / math.sqrt(2 * math.pi)


def cdf(x):
    flat = [0.5 * math.erfc(-t / math.sqrt(2)) for t in x.ravel()]
    return np.array(flat).reshape(x.shape)


def scene(name, x, ambiguous_d=3/8):
    """Analytic A, A' including PSF and box, no image padding."""
    if name == "flat":
        return tones(x, [], .42)
    if name == "low":
        return tones(x, [(.44, .68, .51)])
    if name == "edge":  # f=0.06+0.88*Phi((x-0.37)/0.2)
        s = math.hypot(.75, .2)
        l, r = (x - .37 - .5) / s, (x - .37 + .5) / s
        left, right = cdf(l), cdf(r)
        return .06 + .88*s*(r*right + phi(r) - l*left - phi(l)), .88*(right-left)
    if name == "mixture":
        return tones(x, [(.16, .92, .2), (.18, 1.97, 1.4), (.09, 2.7, -.1),
                         (.05, 5.1, 1.1)])
    if name == "spikes":  # f=0.08+sum a exp(-(x-c)^2/(2*s^2))
        v, dv = tones(x, [], .08)
        for a, c, s in ((.31, -2.1, .19), (.22, .41, .35), (.33, 2.9, .12)):
            w = math.hypot(.75, s)
            l, r = (x - c - .5) / w, (x - c + .5) / w
            amp = a * s * math.sqrt(2 * math.pi)
            v += amp * (cdf(r) - cdf(l))
            dv += (amp / w) * (phi(r) - phi(l))
        return v, dv
    if name == "high":
        return tones(x, [(.48, 2.74, .19)])
    if name == "alias":
        return tones(x, [(.48, 1.08*math.pi, -.71)])
    if name == "ambiguous":
        w, v = .92*math.pi, 1.08*math.pi
        ratio = transfer(w)*math.sin(w*ambiguous_d)/(transfer(v)*math.sin(v*ambiguous_d))
        c = .48 / (1 + ratio)
        return tones(x, [(c, w, math.pi/4), (-c*ratio, v, -math.pi/4)])
    raise ValueError(name)


def central(x):
    b = np.zeros_like(x)
    b[1:-1] = (x[2:] - x[:-2])/2
    return b


def gn(y, z, b):
    den = float(b @ b)
    return float(b @ (z-y)) / den if den else 0.


def case(name, m, d, err, kind):
    i = np.arange(-m, m+1, dtype=float)
    y, z = scene(name, i)[0], scene(name, i+d)[0]
    sign = np.where(i % 2, -1., 1.) if kind == "alternating" else 1.
    return y + sign*err, z - sign*err, err + GUARD


def subset(y, z, eps, size):
    bank, spec = pm._prepared(len(y))
    pieces = tuple(v[:, :size] if j < 3 else v[:size] for j, v in enumerate(spec))
    return pm._enclose(*pm._inputs(y, z, eps), bank[:size], pieces, reverse=True)


def check_case(name, m, d, err, kind):
    y, z, eps = case(name, m, d, err, kind)
    b = central(y)
    n = len(y)
    values = (pm.integrated(y, z, eps, b), pm.project(y, z, eps, b),
              subset(y, z, eps, n), subset(y, z, eps, 5*n-10), pm.interval(y, z, eps))
    lo, hi = values[-1]
    raw = gn(y, z, b)
    step = pm.limit_step(raw, values[-1])
    cells = pm.bands(y, eps, b)
    t = np.linspace(-.5, .5, Q*4+1)
    ref = scene(name, np.arange(-m, m+1)[None, :] + t[:, None])[1] @ b
    misses = 0
    for j, (_, _, l, u) in enumerate(cells):
        v = ref[j*4:j*4+5]
        misses += int(v.min() < float(l)-1e-13 or v.max() > float(u)+1e-13)
    is_positive = min(c[2] for c in cells) > 0
    is_negative = max(c[3] for c in cells) < 0
    return dict(m=m, name=name, d=d, err=err, kind=kind, values=values,
                wrong_raw=int(raw*d < 0), raw_overshoot=int(abs(raw) > abs(d)),
                moved=int(step != 0), bad_step=int(step*d < 0 or abs(step) > abs(d)),
                bad_band=misses, slope_positive=int(is_positive), slope_negative=int(is_negative))


def stats(rows, method):
    idx = METHODS.index(method)
    bounds = [r["values"][idx] for r in rows]
    widths = np.array([hi-lo for lo, hi in bounds])
    nz = [(r["d"], l, h) for r, (l, h) in zip(rows, bounds) if r["d"]]
    return dict(n=len(rows), included=sum(l <= r["d"] <= h for r, (l, h) in zip(rows, bounds)),
                nonzero=len(nz), signed=sum(l > 0 or h < 0 for d, l, h in nz),
                wrong=sum((l > 0 and d < 0) or (h < 0 and d > 0) for d, l, h in nz),
                full=bounds.count((-.5, .5)), mean=round(float(widths.mean()), 10),
                median=round(float(np.median(widths)), 10),
                p90=round(float(np.quantile(widths, .9)), 10), under_01=int((widths < .1).sum()))


def benchmark():
    rows = [check_case(name, m, d, err, kind) for m in (4, 8)
            for name in NAMES for d in D for err, kind in NOISE]
    counts = {k: sum(r[k] for r in rows) for k in
              ("wrong_raw", "raw_overshoot", "moved", "bad_step", "bad_band",
               "slope_positive", "slope_negative")}
    def group(axis, labels):
        return {str(v): stats([r for r in rows if r[axis] == v], "interval") for v in labels}
    return dict(guard=GUARD, shifts=D, noise=NOISE, counts=counts,
                methods={k: stats(rows, k) for k in METHODS},
                by_m=group("m", (4, 8)), by_scene=group("name", NAMES),
                by_eps=group("err", (0., .001, .01)), by_d=group("d", D),
                by_noise_type=group("kind", ("clean", "alternating", "offset")),
                example=example())


def example():
    y, z, eps = case("low", 4, .375, .001, "alternating")
    b = central(y)
    bounds = pm.interval(y, z, eps)
    raw = gn(y, z, b)
    return dict(y=y.tolist(), z=z.tolist(), eps=eps, true=.375, b=b.tolist(),
                derivative=list(map(float, pm.slope(y, eps, b))),
                observed=float(b @ (z-y)), uncertainty=float(2*eps*np.abs(b).sum()),
                integrated=pm.integrated(y, z, eps, b), project=pm.project(y, z, eps, b),
                interval=bounds, raw=raw, capped=pm.limit_step(raw, bounds))


def timing():
    for m in (4, 8):
        samples = [case(name, m, d, err, k) for name in NAMES for d in D for err, k in NOISE]
        start = perf_counter()
        pm.interval(*samples[0])
        warm = perf_counter()
        for args in samples:
            pm.interval(*args)
        end = perf_counter()
        print(f"m={m} first={(warm-start)*1000:.2f} ms, "
              f"{len(samples)} cached calls {(end-warm)*1000/len(samples):.3f} ms/call")


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
    else:
        print(json.dumps(benchmark(), indent=2, allow_nan=False))
