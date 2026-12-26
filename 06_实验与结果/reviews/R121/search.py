"""R121 candidate search only. The independent verifier accepts integer arrays."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import json
import sys
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, OptimizeWarning

S = 10**12


def solve(r, c, tau2):
    M, N = 12*r, 1024*r
    band = np.pi - c/r
    eps = tau2/(2*np.log(r))
    freq = band*np.arange(1, M+1)/M
    sample = np.sin(np.outer(np.arange(1, r+1), freq))
    tab = np.sin(np.arange(2*N)*np.pi/N)
    full = tab[np.outer(np.arange(N+1), np.arange(1, M+1)) % (2*N)]
    active = np.arange(1, N, N//(2*M))
    for it in range(30):
        model = np.vstack((sample, full[active]))
        rhs = np.r_[np.full(r, eps), np.ones(len(active))]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning,
                                    message="Unrecognized options.*threads.*")
            fit = linprog(-freq, A_ub=np.vstack((model, -model)),
                          b_ub=np.tile(rhs, 2), bounds=(None, None),
                          method="highs-ds", options={"threads": 1,
                          "primal_feasibility_tolerance": 1e-8,
                          "dual_feasibility_tolerance": 1e-8})
        if not fit.success:
            raise ValueError(fit.message)
        y = np.abs(full @ fit.x)
        bad = np.flatnonzero((y[1:-1] > 1+1e-7) & (y[1:-1] >= y[:-2])
                             & (y[1:-1] >= y[2:]))+1
        dual = np.subtract(*np.split(-fit.ineqlin.marginals, 2))
        if not len(bad):
            break
        active = np.union1d(active[np.abs(dual[r:]) > 1e-11], bad)
        if len(active) < M:
            active = np.union1d(active, np.arange(1, N, N//(2*M)))
    else:
        raise ValueError("failed exchange")
    coeff = [round(t*S) for t in fit.x]
    alpha = [round(t*S) for t in dual[:r]]
    beta = [[int(i), round(t*S)] for i, t in zip(active, dual[r:]) if round(t*S)]
    price = (1-eps)*(np.abs(dual[:r]) @ (1-np.sinc(
        np.arange(1, r+1)*band/(2*np.pi*M))**2))
    print(r, c, tau2, it, -fit.fun, price, "grid", max(y), flush=True)
    return {"R": r, "C": c, "tau2": tau2, "p": coeff, "samples": alpha, "grid": beta}


if __name__ == "__main__":
    rows = [solve(r, c, j) for j in (0, 1, 3) for r in (8, 16) for c in (1, 2)]
    out = {"degree_per_R": 12, "half_per_R": 1024, "scale": S, "rows": rows}
    path = Path(__file__).resolve().with_name("cert.json")
    if sys.argv[1:] == ["--write"]:
        path.write_text(json.dumps(out, separators=(",", ":"))+"\n", encoding="utf8", newline="\n")
    elif sys.argv[1:] or json.loads(path.read_text(encoding="utf8")) != out:
        raise ValueError("search differs or unknown option; verify frozen arrays separately")
    else:
        print("candidate arrays reproduced")
