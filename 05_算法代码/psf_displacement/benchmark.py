"""E018 manufactured signals. No image, observation, or cache inputs."""
from collections import defaultdict
import json
import math
from pathlib import Path
from random import Random
import statistics
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.special import ndtr

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from psf_displacement import certify, project, safe_step, verify


HERE = Path(__file__).resolve().parent
FAMILIES = ("constant", "step", "sine", "weak", "high", "boxes")
SEED = 180503
PAD = 2.e-12
SIGMA = .75


def step(x):
    """Infinite half-line convolved with Gaussian and unit box."""
    def primitive(t):
        q = t/SIGMA
        return t*ndtr(q)+SIGMA*np.exp(-q*q/2)/math.sqrt(2*math.pi)
    a = -np.abs(x)
    cdf = primitive(a+.5)-primitive(a-.5)
    return np.where(x < 0, cdf, 1.-cdf)


def signal(name, x):
    if name == "constant":
        return np.full_like(x, .375, dtype=float)
    if name == "step":
        return .15+.72*step(x-.27)
    if name == "boxes":
        z = np.full_like(x, .18, dtype=float)
        for a, b, h in ((-11.4, -7.65, .48), (-4.72, -3.28, .67), (-.67, .05, .39),
                        (1.08, 2.37, .74), (4.2, 6.68, .32), (7.95, 10.93, .53)):
            z += h*(step(x-a)-step(x-b))
        return z
    omega, amp = {"sine": (1.3, .45), "weak": (1.3, .025), "high": (4.35, .45)}[name]
    attenuation = math.exp(-.5*(SIGMA*omega)**2)*math.sin(omega/2)/(omega/2)
    return .5+amp*attenuation*np.cos(omega*x+.37)


def example(name, m, d, noise, rng):
    x = np.arange(-m, m+1, dtype=float)
    def observe(t):
        errors = [rng.uniform(-noise, noise) for _ in t]
        return (signal(name, t)+errors).tolist()
    return observe(x), observe(x+d), noise+PAD


def proposal(y, z):
    """Signed first-order symmetric brightness matching, cropped to the prior."""
    a, b = np.asarray(y), np.asarray(z)
    g = .25*(a[2:]-a[:-2]+b[2:]-b[:-2])
    num = g@(b[1:-1]-a[1:-1])
    return float(np.clip(num/(g@g), -.5, .5)) if g@g else 0.


def summary(rows):
    nonzero = [r for r in rows if r["d"]]
    def mean(field):
        return statistics.fmean(r[field] for r in rows)
    return dict(n=len(rows), contained=sum(r["lo"] <= r["d"] <= r["hi"] for r in rows),
                nonzero=len(nonzero), direction=sum(r["lo"] > 0 or r["hi"] < 0 for r in nonzero),
                full=sum(r["hi"]-r["lo"] == 1. for r in rows),
                narrowed=sum(r["hi"]-r["lo"] < 1. for r in rows), width=mean("width"),
                zero_mae=mean("initial"), proposal_mae=mean("raw"), project_mae=mean("projected"),
                safe_step_mae=mean("safe"), max_lp=max(r["lp"] for r in rows),
                max_evals=max(r["evals"] for r in rows))


def run():
    rng = Random(SEED)
    rows, times, proof = [], defaultdict(list), None
    start = perf_counter()
    certify(*example("sine", 8, .23, .001, Random(SEED)))
    print("first call ms (includes LP import, table, sample)", round(1000*(perf_counter()-start), 2))
    for m in (4, 8):
        for name in FAMILIES:
            for noise in (0., .001, .01):
                for d in (-.5, -.23, 0., .23, .5):
                    y, z, eps = example(name, m, d, noise, rng)
                    t = perf_counter()
                    certificate = certify(y, z, eps)
                    mid = perf_counter()
                    bounds = verify(y, z, eps, certificate)
                    end = perf_counter()
                    times[m].append(1000*(mid-t))
                    times["verify"].append(1000*(end-mid))
                    lo, hi = bounds
                    p = proposal(y, z)
                    raw = abs(p-d)
                    projected = abs(project(p, bounds)-d)
                    safe = abs(safe_step(0., p, bounds)-d)
                    if not (lo <= d <= hi and projected <= raw+1.e-15 and safe <= abs(d)+1.e-15
                            and certificate["status"] != "conflict"):
                        raise AssertionError((m, name, noise, d, bounds))
                    if (m, name, noise, d) == (8, "sine", .001, .23):
                        proof = dict(y=y, z=z, eps=eps, injected=d, certificate=certificate)
                    rows.append(dict(m=m, name=name, noise=noise, d=d, lo=lo, hi=hi, width=hi-lo,
                                     initial=abs(d), raw=raw, projected=projected, safe=safe,
                                     lp=certificate["lp_calls"], evals=certificate["endpoint_evals"]))
            print(m, name, summary([r for r in rows if r["m"] == m and r["name"] == name]),
                  flush=True)
    for key, ts in times.items():
        print("ms", key, "median, p95, max", np.round(np.percentile(ts, [50, 95, 100]), 3))
    results = dict(seed=SEED, pad=PAD, scipy=scipy.__version__, numpy=np.__version__,
                   python=sys.version.split()[0], overall=summary(rows))
    for key in ("name", "m", "noise"):
        results[key] = {str(v): summary([r for r in rows if r[key] == v])
                        for v in sorted({r[key] for r in rows})}
    results["columns"] = ["m", "name", "noise", "d", "lo", "hi", "lp", "evals"]
    results["cases"] = [[r[k] for k in results["columns"]] for r in rows]
    print("overall", results["overall"])
    return {"example.json": proof, "synthetic.json": results}


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"]):
        raise SystemExit("run without arguments to check")
    for filename, report in run().items():
        target = HERE/filename
        if sys.argv[1:] == ["--record"]:
            with target.open("x", encoding="utf8", newline="") as file:
                json.dump(report, file, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
                file.write("\n")
        if json.loads(target.read_text(encoding="utf8")) != report:
            raise AssertionError("different replay on this machine: "+filename)
