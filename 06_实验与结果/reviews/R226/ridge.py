"""R226. Synthetic, zero offset, nominal R201 directions. No image reads."""
import json
import math
from pathlib import Path
import numpy as np

# Horizontal/vertical ratios of the views, and unit illumination vectors.
a = np.array([[.3811729304360062, -.02261137347779952],
              [-.4052462569750899, .015394844484031292]])
s = np.array([[.432726468, .710621892, .554765114],
              [.400778729, .721934100, .564081169]])
s /= np.linalg.norm(s, axis=1)[:, None]
b = a[0] - a[1]
n = np.array([-b[1], b[0]]) / np.linalg.norm(b)
w = a[0] @ n
assert abs(w - a[1] @ n) < 1e-14
v = np.column_stack([a, np.ones(2)])
v /= np.linalg.norm(v, axis=1)[:, None]


def response(q, ls):
    q = np.asarray(q)
    p = (q / (1 + w*q))[..., None] * n
    i = s[:, 2] - p @ s[:, :2].T
    e = v[:, 2] - p @ v[:, :2].T
    if ls:
        return i / (i+e) * (s[:, 2]+v[:, 2])/s[:, 2]
    return i / s[:, 2] / np.sqrt(1 + np.sum(p*p, axis=-1, keepdims=True))


def ratio(q, ls):
    f = response(q, ls)
    return np.log(f[..., 0]/f[..., 1])


def slope(ls):
    g = -s[:, :2]/s[:, 2, None]
    if ls:
        g += (s[:, :2]+v[:, :2])/(s[:, 2]+v[:, 2])[:, None]
    d = (g[0]-g[1]) @ n
    assert abs(d - (ratio(1e-5, ls)-ratio(-1e-5, ls))/2e-5) < 2e-10
    return float(d)


def example(height, cells):
    r = np.linspace(-96., 96., cells+1)
    z = height*np.exp(-.5*(r/32)**2)
    q = -r*z/32**2
    target = ratio(q, False)
    lo, hi = np.full_like(r, -.01), np.full_like(r, .01)
    assert ratio(-.01, True) > target.max() and ratio(.01, True) < target.min()
    for _ in range(48):
        mid = (lo+hi)/2
        move = ratio(mid, True) > target
        lo = np.where(move, mid, lo)
        hi = np.where(move, hi, mid)
    Q = (lo+hi)/2
    Z = np.r_[0., np.cumsum(.5*(Q[:-1]+Q[1:])*np.diff(r))]
    assert np.min(np.diff(r+w*Z)) > 0 and np.min(np.diff(r+w*z)) > 0
    L, S = response(q, False), response(Q, True)
    rho = L[:, 0]/S[:, 0]
    error = np.max(np.abs(L-rho[:, None]*S))
    assert error < 1e-12
    return dict(height_m=height, cells=cells, relief_L_m=float(np.ptp(z)),
                relief_S_m=float(np.ptp(Z)), ratio=float(np.ptp(Z)/np.ptp(z)),
                max_abs_intensity_error=float(error), material_ratio=float(rho.max()/rho.min()))


if __name__ == "__main__":
    dL, dS = slope(False), slope(True)
    trials = [example(h, k) for h in (.1, .01) for k in (2048, 8192)]
    for x, y in zip(trials[::2], trials[1::2]):
        assert abs(x["ratio"]-y["ratio"]) < 1e-6
    assert abs(trials[-1]["ratio"]-dL/dS) < 1e-4
    result = dict(dL=dL, dS=dS, limiting_ratio=dL/dS, trials=trials,
                  ground_disk_minus_ring_m=2*(8*(1-math.exp(-.125)) -
                                                .4*(math.exp(-2)-math.exp(-4.5))))
    path = Path(__file__).with_name("ridge.json")
    if path.exists():
        old = json.loads(path.read_text("utf8"))
        for k in ("dL", "dS", "limiting_ratio", "ground_disk_minus_ring_m"):
            assert abs(result[k]-old[k]) < 1e-12
        for x, y in zip(trials, old["trials"], strict=True):
            assert x.keys() == y.keys()
            assert all(abs(x[k]-y[k]) < 1e-8 for k in x)
    else:
        with path.open("x", encoding="utf8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(dL, dS, dL/dS, trials[-1])
