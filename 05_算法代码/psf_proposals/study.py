"""PP01. Uniform evaluation on the preregistered artificial examples."""
import os
import sys
for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from psf_proposals import predict, diagnose, METHODS, _models, _solve
from cases import BOUNDS, FUNCTIONS, SHIFTS, pair

if Path(_models.__file__).resolve().parent != HERE:
    raise ImportError("unexpected psf_proposals path")


def output(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)+"\n",
                           encoding="utf-8", newline="\n")


def timing():
    out = {}
    _models.tables.cache_clear()
    for m in (4, 8):
        samples = [pair("mixed", m, d, BOUNDS[1]) for d in SHIFTS]
        def evaluate(x):
            start = time.perf_counter_ns()
            predict(*x, BOUNDS[1])
            return (time.perf_counter_ns()-start)/1.e6
        cold = evaluate(samples[0])
        warm = [evaluate(samples[i % len(samples)]) for i in range(200)]
        out[str(m)] = dict(cold_ms=cold, median_ms=float(np.median(warm)),
                           p95_ms=float(np.quantile(warm, .95)), maximum_ms=max(warm),
                           count=len(warm), over30=sum(t > 30. for t in warm))
    return out


def simulate():
    records = []
    consistency = []
    for name, m, s, eps in itertools.product(FUNCTIONS, (4, 8), SHIFTS, BOUNDS):
        y, z = pair(name, m, s, eps)
        props = predict(y, z, eps)
        info = diagnose(y, z, eps)
        if tuple(props) != METHODS or tuple(info) != METHODS:
            raise ArithmeticError("missing method")
        swap = predict(z, y, eps)
        mirror = predict(y[::-1], z[::-1], eps)
        for method in METHODS:
            p = props[method]
            if type(p) is not float or not -.5 <= p <= .5 or p != info[method]["estimate"]:
                raise ArithmeticError("output contract")
            consistency.append([abs(swap[method]+p), abs(mirror[method]+p)])
            if info[method]["status"] in ("numerical_failure", "collocation_failed"):
                print("numerical failure", name, m, s, eps, method)
        records.append(dict(function=name, m=m, true=s, eps=eps, output=info))
    return records, np.max(consistency, axis=0).tolist()


def summary(records):
    out = {}
    for method in METHODS:
        truth = np.array([r["true"] for r in records])
        z = [r["output"][method] for r in records]
        estimate = np.array([v["estimate"] for v in z])
        err = abs(estimate-truth)
        worst = int(np.argmax(err))
        out[method] = dict(n=len(records), nonzero_truth=int(np.count_nonzero(truth)),
                           mae=float(np.mean(err)), rmse=float(np.sqrt(np.mean(err**2))),
                           maximum=float(max(err)), q95=float(np.quantile(err, .95)),
                           reversed=int(sum(estimate*truth < 0.)), zero=int(sum(estimate == 0.)),
                           zero_with_nonzero_truth=int(sum((estimate == 0.) & (truth != 0.))),
                           endpoints=sum(v["endpoint"] for v in z),
                           statuses=dict(Counter(v["status"] for v in z)),
                           worst={k: records[worst][k] for k in ("function", "m", "true", "eps")})
    return out


def witnesses():
    out = {}
    for m in (4, 8):
        a, b = pair("alias_low", m, .5, 0.)
        x, y = pair("alias_high", m, -1/3, 0.)
        u, v = pair("nyquist", m, .27, 0.)
        w, z = pair("nyquist", m, -.27, 0.)
        for r, s in ((a, x), (b, y), (u, w), (v, z)):
            np.testing.assert_allclose(r, s, rtol=0., atol=2.e-15)
        p, q = pair("slow", m, .08, 0.)
        _, r = pair("slow", m, -.08, 0.)
        mid = .5*(q+r)
        eps = float(max(max(abs(q-mid)), max(abs(r-mid))))
        out[str(m)] = dict(alias=diagnose(a, b, 0.), nyquist=diagnose(u, v, 0.),
                           midpoint_eps=eps, midpoint=diagnose(p, mid, eps))
    return out


def run():
    data, symmetry = simulate()
    if len(data) != 378:
        raise ArithmeticError("missing trial")
    result = dict(scope="PP01 synthetic only", versions=[sys.version.split()[0], np.__version__],
                  methods=list(METHODS), symmetry=symmetry, overall=summary(data), witnesses=witnesses())
    for key, values in (("function", FUNCTIONS), ("m", (4, 8)), ("eps", BOUNDS)):
        result[key] = {str(s): summary([r for r in data if r[key] == s]) for s in values}
    result["cases"] = [[r["function"], r["m"], r["eps"], r["true"],
                        *[r["output"][k]["estimate"] for k in METHODS]] for r in data]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    clock = timing()
    print(clock)
    res = run()
    print("max swap and mirror deviation", res["symmetry"])
    for name, x in res["overall"].items():
        print(name, x["mae"], x["rmse"], x["reversed"], x["zero"], x["statuses"])
    if args.save:
        output("timing.json", clock)
        output("results.json", res)
