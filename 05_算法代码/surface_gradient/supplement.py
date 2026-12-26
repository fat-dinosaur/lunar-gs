"""Exploratory S1 supplement; uses only the synthetic S1 generator and public controls."""
import argparse
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import oracle

HERE = Path(__file__).resolve().parent
S, H, W, A = .75, 30., .8, .1
F = H*(1.+S*S)


def material(sign, k, x, derivative=False):
    if k != "c":
        return np.full_like(x, float(k == "g" and not derivative))
    # p0 depends only on the fixed material chart, not on the perturbed surface.
    p0 = F*x/(F+S*x)
    u = np.clip((abs(p0)-.4)/.2, 0., 1.)
    t = 1.-u**3*(10.-15.*u+6.*u*u)
    arg = math.pi*p0/W
    if derivative:
        dp = F**2/(F+S*x)**2
        dt = -30.*u**2*(1.-u)**2*np.sign(p0)/.2
        return sign*A*(dt*np.sin(arg)+t*math.pi/W*np.cos(arg))*dp
    return .5+sign*A*t*np.sin(arg)


def same_images():
    grid = np.arange(-10., 11.)
    magnitude = 2.*A*S/W*(1.-(W/F)**2*(.25-2./math.pi**2))
    result = []
    for sign in (1, -1):
        def sample(k, x, derivative=False):
            return material(sign, k, x, derivative)
        if not np.array_equal(sample("c", grid), np.full_like(grid, .5)):
            raise ArithmeticError("different lattice")
        records = [oracle.reference(sample, S, np.array([i-W*.5, i+W*.5])) for i in range(-4, 5)]
        levels, rates = (np.array([float(r[k][0]) for r in records]) for k in (0, 1))
        target = np.zeros(9)
        target[4] = -sign*magnitude
        if np.max(abs(levels-.5)) > 1.e-12 or np.max(abs(rates-target)) > 1.e-9:
            raise ArithmeticError("inconsistent equal-image witness")
        result.append(dict(sign=sign, values=levels.tolist(), derivatives=rates.tolist(),
                           derivative_error=float(np.max(abs(rates-target))),
                           fd_error=max(r[2]["reference_fd_error"] for r in records)))
    return dict(minimax_lower=magnitude, witnesses=result)


def sign_test():
    dev = json.loads((HERE/"development.json").read_bytes())
    rows = []
    for i, level in enumerate(dev["smooth"]["summary"]):
        accepted, failed, total = 0, 0, 0
        for view in dev["smooth"]["details"]:
            test = view["tests"][i]
            predicted = np.array(test["derivative"])
            radius = float(test["derivative_bound"])
            # Application of the smoothness assumption. The analytic reference enters only scoring.
            keep = abs(predicted) > radius+1.e-9
            true = np.array(view["reference_dI"])
            accepted += int(keep.sum())
            failed += int((keep & (true*predicted <= 0.)).sum())
            total += len(predicted)
        rows.append(dict(pitch=level["pitch"], count=total, accepted=accepted,
                         unclassified=total-accepted, sign_errors=failed))
        if failed:
            raise ArithmeticError("sign bound contradicted")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    result = dict(alias=same_images(), signs=sign_test())
    out = HERE/"supplement.json"
    if args.record:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif result != json.loads(out.read_bytes()):
        raise RuntimeError("replay mismatch")
    print(result["alias"]["minimax_lower"], result["signs"])
