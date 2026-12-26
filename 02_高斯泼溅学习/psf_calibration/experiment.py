"""E018 synthetic calibration study. No external images, no persistent settings."""
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import csv
import ctypes
from fractions import Fraction as F
import io
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import psf_motion_cone as previous
import psf_calibration as cal

SCENES = ("flat", "slow", "mid", "mixture", "edge", "peaks", "faint", "alias")
SHIFTS = (0, -1/32, 1/32, -1/8, 1/8, -3/8, 3/8, -1/2, 1/2)
CONFIGS = {
    "center": ((.75, 1., 0.), (.75, 1., 0.)),
    "diagonal": ((.73, .98, -.01), (.77, 1.02, .01)),
    "cross": ((.77, .98, .01), (.73, 1.02, -.01)),
    "interior": ((.743, 1.013, -.004), (.762, .991, .008)),
}
TV = F(".02") * F(".484") / F(".73")
TOTAL = F(".03")+TV
FIX = cal.Frame((.75, .75), (1, 1), (0, 0))
AFFINE = cal.Frame((.75, .75))
METHODS = ("tv", "tv_matched", "tv_affine", "joint", "ignored_unsafe")


def cdf(x):
    return np.array([.5*math.erfc(-v/math.sqrt(2)) for v in x])


def phi(x):
    return np.exp(-.5*x*x)/math.sqrt(2*math.pi)


def scene(name, x, sigma):
    def sin(w, p):
        return np.sinc(w/(2*math.pi))*math.exp(-.5*(sigma*w)**2)*np.sin(w*x+p)
    if name == "flat":
        return np.full_like(x, .48, dtype=float)
    if name == "slow":
        return .48 + .42*sin(.37, .4)
    if name == "mid":
        return .52 + .45*sin(1.13, .7)
    if name == "mixture":
        return .49 + .17*sin(.67, .5) + .19*sin(1.62, -.7) + .09*sin(2.53, 1.5)
    if name == "edge":
        s = math.hypot(.33, sigma)
        l, r = (x+.23-.5)/s, (x+.23+.5)/s
        return .04+.92*s*(r*cdf(r)+phi(r)-l*cdf(l)-phi(l))
    if name == "peaks":
        ans = np.full_like(x, .12, dtype=float)
        for a, center, s in ((.39, 1.7, .57), (.36, -2.1, .41)):
            w = math.hypot(s, sigma)
            ans += a*s*math.sqrt(2*math.pi)*(cdf((x-center+.5)/w)-cdf((x-center-.5)/w))
        return ans
    if name == "faint":
        return .66+.06*sin(.91, 1.6)
    if name == "alias":
        return .50+.47*sin(1.06*math.pi, .2)
    raise ValueError(name)


def pair(name, m, d, err, cfg):
    i = np.arange(-m, m+1, dtype=float)
    (s, g, c), (t, h, b) = CONFIGS[cfg]
    noise = np.where(i % 2, -err, err)
    return (g*scene(name, i, s)+c+noise, h*scene(name, i+d, t)+b-noise,
            F(str(err))+F("2e-12"))


def samples():
    for m in (4, 8):
        for name in SCENES:
            for d in SHIFTS:
                for err in (.001, .005):
                    for cfg in CONFIGS:
                        yield (m, name, d, err, cfg), pair(name, m, d, err, cfg)


def measure(y, z, eps):
    return (previous.interval(y, z, eps+TOTAL),
            cal.interval(y, z, eps+TOTAL, FIX, FIX),
            cal.interval(y, z, eps+F("1.02")*TV, AFFINE, AFFINE),
            cal.interval(y, z, eps),
            previous.interval(y, z, eps))


def collect():
    rows = []
    for (m, name, d, err, cfg), args in samples():
        values = measure(*args)
        y, z, _ = args
        b = (y[2:]-y[:-2])/2
        raw = float((b*(z-y)[1:-1]).sum()/(b*b).sum()) if np.any(b) else 0.
        step = cal.limit_step(raw, values[3])
        row = dict(m=m, scene=name, shift=d, eps=err, group=cfg, raw=raw, capped=step)
        for key, (lo, hi) in zip(METHODS, values):
            row[key+"_l"], row[key+"_h"] = lo, hi
        rows.append(row)
    return rows


def stats(rows, method="joint"):
    data = [(r["shift"], r[method+"_l"], r[method+"_h"]) for r in rows]
    w = np.array([h-l for d, l, h in data])
    return dict(n=len(data), missed=sum(not l <= d <= h for d, l, h in data),
                nonzero=sum(d != 0 for d, l, h in data),
                signed=sum(d != 0 and (l > 0 or h < 0) for d, l, h in data),
                wrong=sum((d <= 0 and l > 0) or (d >= 0 and h < 0) for d, l, h in data),
                full=int((w == 1.).sum()), below_01=int((w < .1).sum()),
                mean=round(float(w.mean()), 10), median=round(float(np.median(w)), 10))


def summary(rows):
    groups = {}
    for key in ("m", "scene", "group", "eps", "shift"):
        groups[key] = {str(v): stats([r for r in rows if r[key] == v])
                       for v in dict.fromkeys(r[key] for r in rows)}
    def bad(k):
        return sum(r[k]*r["shift"] < 0 or abs(r[k]) > abs(r["shift"]) for r in rows)
    return dict(methods={key: stats(rows, key) for key in METHODS},
                steps=dict(raw_adverse=bad("raw"), capped_adverse=bad("capped"),
                           nonzero=sum(r["capped"] != 0 for r in rows)),
                by=groups, example=next(r for r in rows if r["m"] == 4 and
                r["scene"] == "mid" and r["shift"] == .375 and r["eps"] == .001 and
                r["group"] == "diagonal"))


def case_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def peak_bytes():
    if sys.platform == "win32":
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ctypes.c_size_t), ("other", ctypes.c_size_t * 7)]
        obj = Counters()
        obj.size = ctypes.sizeof(obj)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        read = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        read.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        if not read(kernel.GetCurrentProcess(), ctypes.byref(obj), obj.size):
            raise ctypes.WinError()
        return obj.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)


def timing():
    for m in (4, 8):
        runs = [args for key, args in samples() if key[0] == m]
        start = perf_counter()
        cal.interval(*runs[0])
        ready = perf_counter()
        for args in runs:
            cal.interval(*args)
        end = perf_counter()
        print(f"{m=} cold={(ready-start)*1000:.2f} ms, cached={(end-ready)*1000/len(runs):.3f} ms")
    print("peak working set bytes", peak_bytes())


if __name__ == "__main__":
    if "--time" in sys.argv:
        timing()
    else:
        rows = collect()
        if "--csv" in sys.argv:
            print(case_csv(rows), end="")
        else:
            print(json.dumps(summary(rows), indent=2, allow_nan=False))
        print("peak working set bytes", peak_bytes(), file=sys.stderr)
