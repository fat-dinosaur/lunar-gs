"""Offline E010 reproduction. Load only the pre-registered generator from Git."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"  # Only this process, before importing the numerical libraries.

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.special import ndtr

from theory import (Noise, bracket, curvature, finite_experiment, free_offsets, norm,
                    performance, targets)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = json.loads((HERE/"design.json").read_text("utf8"))
SOURCE = "04_月球数据/physical_null/generator.py"


def require(ok, name):
    if not ok:
        raise ArithmeticError(name)


def load():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    require(Path(os.fsdecode(git("rev-parse", "--show-toplevel").strip())).resolve() == ROOT,
            "repository")
    source = CFG["commit"] + ":" + SOURCE
    require(git("rev-parse", source).strip().decode("ascii") == CFG["generator_blob"],
            "generator identity")
    mod = types.ModuleType("fixed_e010_generator")
    sys.modules[mod.__name__] = mod
    exec(compile(git("show", source), SOURCE, "exec"), mod.__dict__)
    return mod


def algebra(noises):
    x = np.sin(np.arange(18)).reshape(2, 3, 3)
    y = np.cos(np.arange(18)).reshape(x.shape)
    errors = []
    for n in noises.values():
        k = n.gamma ** np.abs(np.subtract.outer(range(3), range(3)))
        c = n.sigma**2*np.kron([[1, n.rho], [n.rho, 1]], np.kron(k, k))
        z = x.ravel()
        exact = math.sqrt(z @ np.linalg.solve(c, z))
        errors.extend([abs(norm(n.W(x))/exact-1),
                       abs((n.W(x)*y).sum()-(x*n.W(y, True)).sum())/norm(n.W(x)),
                       abs(n.score_sd(x)/math.sqrt(z @ c @ z)-1),
                       free_offsets(np.stack((np.ones((3, 3)), np.full((3, 3), 2.))), n)])
    za = targets(CFG)["z_alpha"]
    for d in (0., .4, 2., targets(CFG)["d_power"], targets(CFG)["d_accuracy"], 7.):
        perf = performance(d, za)
        for threshold, prob in ((d/2, perf["accuracy"]), (za, perf["power"]), (za+d, CFG["alpha"])):
            value = quad(lambda t: math.exp(-.5*(t-d)**2)/math.sqrt(2*math.pi),
                         threshold, math.inf, epsabs=1e-13, epsrel=1e-13)[0]
            errors.append(abs(value-prob))
    require(max(errors)<1.e-10, "covariance or probability")
    return float(max(errors))


def run():
    gen = load()
    noises = {name: Noise(CFG["noise_sd"], *corr)
              for name, corr in CFG["covariances"].items()}
    t = targets(CFG)
    out = dict(seed=CFG["seed"], generator=CFG["generator_blob"],
               thresholds=t, algebra_max_error=algebra(noises), cases={})
    pairs = {}
    for name, overrides in CFG["cases"].items():
        opts = CFG["base"] | overrides
        pair = gen.pair(seed=CFG["seed"], **opts)
        pairs[name] = pair
        fine = gen.pair(seed=CFG["seed"], **(opts | dict(samples=CFG["refinement_samples"],
                                                         derivative=False)))
        delta = pair[1]["image"]-pair[0]["image"]
        results = dict(peak=float(abs(delta).max()), by_noise={})
        if name in ("null0", "null37", "null90", "null_row", "no_parallax"):
            require(not delta.any() and np.array_equal(fine[0]["image"], fine[1]["image"]), name)
        else:
            require(norm(delta)>0, name)
        for label, noise in noises.items():
            v = finite_experiment(pair, fine, noise, CFG)
            if not opts["skew_deg"] and not opts["light"]:
                m = curvature(opts, 2., gen.STRENGTH[opts["kind"]], shift=False)
                v["tangent_uniform_bound"] = 2*m*math.sqrt(delta.size)*noise.operator_bound()
                for side in ("flat", "pit"):
                    require(v["tangent_error_"+side] <= v["tangent_uniform_bound"]+1e-10,
                            "tangent certificate")
            results["by_noise"][label] = v
        out["cases"][name] = results

    def diff(name):
        a, b = pairs[name]
        return b["image"]-a["image"]

    ratio = float(abs(diff("weak37")-.02*diff("strong37")).max())
    require(ratio < 1e-12, "weak scaling")
    out["weak_scaling_max_abs"] = ratio
    out["eta_min"] = {}
    for label in noises:
        d = out["cases"]["strong37"]["by_noise"][label]["d"]
        out["eta_min"][label] = dict(accuracy=t["d_accuracy"]/d, power=t["d_power"]/d)
    opt = CFG["robust"]
    opts = CFG["base"] | CFG["cases"][opt["case"]]
    bank = []
    for b in np.linspace(*opt["row_bias_px"], 2*opt["intervals"]+1):
        current = gen.pair(seed=CFG["seed"], **(opts | dict(row_bias_px=b, derivative=False)))
        bank.append(np.stack([item["image"] for item in current]))
    bank = np.stack(bank)
    out["continuous_shift"] = {
        name: bracket(pairs[opt["case"]], bank, opts, CFG, noise, gen.STRENGTH[opts["kind"]])
        for name, noise in noises.items()
    }
    return out


def compare(actual, expected):
    if isinstance(expected, dict):
        require(actual.keys()==expected.keys(), "fields")
        for k in expected:
            compare(actual[k], expected[k])
    elif isinstance(expected, list):
        for x, y in zip(actual, expected, strict=True):
            compare(x, y)
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10), "numerical drift")
    else:
        require(actual==expected, "value")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="create results.json once")
    args = parser.parse_args()
    data = run()
    path = HERE/"results.json"
    if args.record:
        with path.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")
    else:
        compare(data, json.loads(path.read_text("utf8")))
    print("PASS", len(data["cases"]), "cases;", sys.version.split()[0], np.__version__, scipy.__version__)
    print(data["thresholds"], data["continuous_shift"])
