"""R051. Synthetic-only review. The target is imported without demo or result loading."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

import mpmath as mp
import numpy as np
import psutil
from threadpoolctl import threadpool_info

from rational import check, normal, table_check, tv_case

HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[2]/"02_高斯泼溅学习"/"psf_motion_cone"
PINS = {"__init__.py": "80285d65cb80e1fcacdcd859561006529a8f752fb102023889f02cf9a7d6d9f6",
        "_kernel.py": "3b1607f9c3d5cafef61fa027a5bda0a08122b94ee1a5071f51cfd16588344593"}
SEED = 51018


def load():
    for name, pin in PINS.items():
        check(sha256((MODULE/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == pin, name)
    sys.path.insert(0, str(MODULE.parent))
    try:
        import psf_motion_cone as pm
    finally:
        sys.path.pop(0)
    check(Path(pm.__file__).resolve().parent == MODULE and
          Path(pm._kernel.__file__).resolve().parent == MODULE, "wrong module")
    check(all(t["num_threads"] == 1 for t in threadpool_info()), "CPU single thread")
    return pm


def peak():
    info = psutil.Process().memory_info()
    value = getattr(info, "peak_wset", info.rss)
    check(value < 500_000_000, "memory ceiling")
    return value


def real(x):
    return mp.mpf(x.numerator)/x.denominator


def inside(bounds, d):
    l, u = bounds
    check(-.5 <= l <= d <= u <= .5, "coverage")
    check(all(type(x) is float and (x*2**35).is_integer() for x in bounds), "binary endpoints")


def arithmetic(pm):
    k = pm._kernel
    rng = random.Random(SEED)
    tangent = 0
    for i in range(2000):
        m = rng.randrange(2, 2**20)
        root = rng.randrange(1, m)
        a, b, c = root**2, (m-root)**2, m**2
        if i % 3 == 0:
            tangent += 1
        elif i % 3 == 1:
            a -= rng.randrange(m)
        else:
            b -= rng.randrange(m)
        box = pm._cell(*(np.array([z], dtype=np.int64) for z in (a, b, c)))
        check(box is not None and box[0]*m <= root*2**30 <= box[1]*m, "cell root")
        lo, hi = pm._hull(-F(root, 2*m), F(root, 2*m))
        check(lo <= -F(root, 2*m) <= F(root, 2*m) <= hi, "directed division")
    bank = pm._bank(17)
    _, _, na, nb, _ = k.witness(bank, 0)
    check(na.max() <= 4*k.P and nb.max() <= k.P, "bank")
    y = [F(1, 2)+F(t, 2*k.E) for t in (-3, -1, 1, 3)]
    x, e = pm._inputs(y, None, F(1, 2*k.E))
    check(x.tolist() == [-2, 0, 0, 2] and e == 2, "half units")
    check(pm.interval([-.5]*17, [1.5]*17, 1) == (-.5, .5), "inclusive extreme")
    check(pm.interval([1.5000001], [1.5], 1) == (-.5, .5), "out of range")
    check(pm.interval([0.]*17, [1.]*17, 0) == (-.5, .5), "infeasible fallback")
    check(pm.interval([float("nan")], [0], 0) == (-.5, .5), "nonfinite")
    check(pm.slope(y, 0, [0]*4) == (0, 0), "zero weights")
    return dict(quadratics=2000, exact_tangencies=tangent, bank17=len(bank),
                max_l1_a=int(na.max()), max_l1_b=int(nb.max()))


def physical(pm):
    """Independent transfer-function evaluation for artificial continuous scenes."""
    rng = random.Random(SEED)
    positions = [F(0)]+[s*x for x in (F(1, 2), F(3, 8), F(1, 64), F(321, 1000), F(1, 65537))
                        for s in (-1, 1)]
    families = {"smooth": [(45, 23, 17)], "mixture": [(21, 113, 12), (23, 46, 23)],
                "nyquist": [(46, 100, 50)]}
    data, count = {}, 0
    per_n = defaultdict(list)
    steps = 0
    for name, raw in families.items():
        components = []
        for scale, freq, angle in raw:
            w, phi = mp.pi*freq/100, mp.pi*angle/100
            h = mp.exp(-9*w*w/32)*mp.sin(w/2)/(w/2)
            components.append((scale*h/100, w, phi))
        def scene(x):
            return mp.mpf(".5")+sum(h*mp.sin(w*x+phi) for h, w, phi in components)
        family = []
        for n in (1, 2, 9, 17):
            for j, d in enumerate(positions):
                eps = (F(1, 2**44), F(1, 1000), F(1, 64))[j % 3]
                def frame(offset):
                    return [F(int(mp.nint(scene(i+real(offset))*2**55)), 2**55)
                            +rng.choice([-1, 1])*(eps-F(1, 2**53)) for i in range(n)]
                y, z = frame(F(0)), frame(d)
                if j % 3 == 0:
                    b = [F(math.comb(n-1, i), 2**(n-1)) for i in range(n)]
                elif j % 3 == 1:
                    b = [F(rng.randrange(-37, 38), 5+7*i) for i in range(n)]
                else:
                    b = [(y[min(n-1, i+1)]-y[max(0, i-1)])/2 for i in range(n)]
                b = [v*(F(2)**(310 if j == 1 else -310 if j == 7 else 0)) for v in b]
                box = pm.interval(y, z, eps)
                inside(box, d)
                inside(pm.project(y, z, eps, b), d)
                inside(pm.integrated(y, z, eps, b), d)
                inv = pm.interval(z, y, eps)
                inside(inv, -d)
                check(inv == (-box[1], -box[0]), "reversal")
                for q in (F(9, 10), -F(9, 10), F(1, 10000000), F(0)):
                    act = pm.limit_step(q, box)
                    check(act*d >= 0 and act*q >= 0 and abs(act) <= min(abs(q), abs(d)), "overshoot")
                    steps += 1
                cert = pm.bands(y, eps, b)
                l, u = pm.slope(y, eps, b)
                check(len(cert) == 32 and (l, u) == (min(p[2] for p in cert), max(p[3] for p in cert)),
                      "slope hull")
                proj = [(w, h*w*sum(real(v)*mp.exp(mp.j*(w*i+p)) for i, v in enumerate(b)))
                        for h, w, p in components]
                for t0, t1, lower, upper in cert:
                    locations = [real(t0+(t1-t0)*i/4) for i in range(5)]
                    if len(proj) == 1 and proj[0][1]:
                        w, q = proj[0]
                        for m in range(-2, 3):
                            x = (m*mp.pi-mp.arg(q))/w
                            if locations[0] <= x <= real(t1):
                                locations.append(x)
                    for t in locations:
                        val = sum(mp.re(q*mp.exp(mp.j*w*t)) for w, q in proj)
                        check(real(lower) <= val <= real(upper), "derivative miss")
                        count += 1
                item = (d != 0, box[0] > 0 or box[1] < 0, box[1]-box[0], l > 0 or u < 0)
                family.append(item)
                per_n[n].append(item)
        data[name] = stats(family)
    return dict(n=sum(t["n"] for t in data.values()), families=data,
                lengths={str(n): stats(items) for n, items in per_n.items()},
                derivative_points=count, checked_steps=steps)


def stats(items):
    return dict(n=len(items), nonzero=sum(int(i[0]) for i in items),
                sign_certified=sum(int(i[1]) for i in items),
                derivative_sign=sum(int(i[3]) for i in items),
                full=sum(int(i[2] == 1) for i in items),
                median_width=float(np.median([i[2] for i in items])))


def ramp(pm):
    # f is a clipped affine ramp on the entire axis. A constant offset preserves its range.
    y = [F(1, 2)+F(i-4, 32) for i in range(9)]
    b = [F(math.comb(8, j), 256) for j in range(9)]
    z = [u+F(1, 128) for u in y]
    eps = F(1, 10**8)
    tail = F(9, 16)*normal(F(7))[1][1]/16
    check(tail < eps, "ramp clipping budget")
    a = pm.interval(y, z, eps)
    inside(a, F(1, 4))
    check(a[0] > 0, "gain stress")
    wide = pm.interval(y, z, eps+F(1, 64))
    inside(wide, F(-1, 4))
    e = F(1, 1024)
    first = [v-e+eps for v in y]
    second = [v-F(1, 2048)+e-eps for v in y]
    s = sum(t*(v-u) for t, u, v in zip(b, first, second))
    deriv = pm.slope(first, e, b)
    check(deriv[0] > 0 and 0 < s < 2*e, "wrong-sign raw observation")
    integrated = pm.integrated(first, second, e, b)
    inside(integrated, F(-1, 64))
    check(integrated[0] <= 0 <= integrated[1], "margin")
    return dict(offset=dict(gain_additive="1/64", true_d="-1/4", underspecified_eps=a,
                            budget_including_gain=wide, ramp_clip_upper=float(tail)),
                noise=dict(true_d="-1/64", projected_change=float(s), noise_bound=float(2*e),
                           derivative=list(map(float, deriv)), integrated=integrated))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--save", action="store_true")
    opt = args.parse_args()
    pm = load()
    mp.mp.dps = 80
    doc = dict(source=PINS, seed=SEED, table=table_check(pm._kernel), arithmetic=arithmetic(pm))
    print("rational and rounding checks passed", flush=True)
    doc["cross_pixel"] = [tv_case(pm, n, d, eps, tau)
                          for n in (2, 9, 17) for d, eps, tau in
                          ((F(3, 1000), F(1, 1000), F(1, 1000)), (F(3, 8), F(11, 100), F(1, 10)))]
    doc["cross_pixel"].append(tv_case(pm, 9, F(3, 1000), F(1, 1000), F(1, 1000), True))
    from screen import nested
    doc["nested"] = nested(pm)
    doc["ramp"] = ramp(pm)
    doc["physical"] = physical(pm)
    print(doc["physical"], doc["ramp"], flush=True)
    from stress import adversary
    doc["residual"] = adversary(pm)
    print(doc["residual"], "peak bytes", peak(), flush=True)
    raw = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
    path = HERE/"checks.json"
    if opt.save:
        with path.open("xb") as f:
            f.write(raw)
    else:
        check(path.read_bytes().replace(b"\r\n", b"\n") == raw, "different replay")
    print("report sha256", sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
