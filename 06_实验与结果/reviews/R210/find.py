"""Optional floating LP for finding candidate weights. Only boxes.py certifies them."""
import warnings
from fractions import Fraction as F
from hashlib import sha256
import sys
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog, OptimizeWarning

from boxes import HERE, Geometry, S, bound, I, plans, bands


def propose(rows, n, factor):
    # Each vector is old1, old2, new; out of support the weights are exactly zero.
    rr, cc, vv = [], [], []
    for k, (sense, index, coefs, *_) in enumerate(rows):
        for j, col in enumerate(index):
            if 0 <= col < n:
                if j < 2:
                    v = factor*coefs[j].b/S if sense == 1 else -coefs[j].a/S
                else:
                    v = -1.0 if sense == 1 else factor
                rr.append(k)
                cc.append(j*n+col)
                vv.append(v)
    mat = csr_matrix((vv, (rr, cc)), shape=(len(rows), 3*n))
    objective = np.zeros(3*n)
    objective[2*n:] = -1
    bounds = [(0, 1)]*(2*n)+[(.005, 1)]*n
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
        res = linprog(objective, A_ub=mat, b_ub=np.zeros(len(rows)), bounds=bounds,
                      method="highs", options={"threads": 1, "primal_feasibility_tolerance": 1e-9,
                                               "dual_feasibility_tolerance": 1e-9})
    if not res.success or res.fun > -0.1:
        return None
    x = res.x.reshape(3, n)
    return np.rint(np.where(x > 1e-7, x, 0)*10**10).astype(np.int64).tolist()


def trial(h=".2", lam=".3", alt=0, west=True, half=17, factor=1.0205, mid=31,
          phase="0", extent=None, verbose=False):
    g = Geometry(lam)
    n = 2*round(F(half)/F(h))+1
    c = round(F(mid)/F(h))*(-1 if west else 1)
    plan = dict(step=h, lam=lam, alt=alt, west=west, start=c-n//2, count=n,
                target=str(factor), phase=phase, extent=extent)
    rows = list(g.rows(plan, west, alt, phase=I(-F(phase), F(phase)), extent=extent))
    wt = propose(rows, n, factor)
    if wt is None:
        if verbose:
            print("no candidate", h, lam, alt, west, factor, flush=True)
        return None
    plan["normalized_search_weights"] = wt  # use search() for raw-radiance weights
    best = bound(rows, wt)[0]
    if verbose:
        print(h, lam, alt, west, float(best[0]), best[1:], sum(np.count_nonzero(x) for x in wt),
              min(w for arr in wt for w in arr if w), flush=True)
    return plan


def search():
    result = {}
    for key, grid in plans():
        g = Geometry(grid["lam"])
        result[key] = {}
        for name, alt, west, start in bands(grid):
            factor = 1.03 if alt else (1.02035 if key == "original" else 1.02045 if west else 1.0201)
            phase = F(grid["phase"])
            rows = list(g.rows(dict(grid, start=start), west, alt,
                               phase=I(-phase, phase), extent=grid["extent"]))
            wt = propose(rows, grid["count"], factor)
            if wt is None:
                raise ArithmeticError("no candidate " + name)
            table = [[round(F(w*S, signal.a)) for w in v] for v, signal in zip(wt, g.signals)]
            result[key][name] = table
            print(key, name, float(bound(rows, table, g.signals)[0][0]))
    return result


if __name__ == "__main__":
    text = json.dumps(search(), separators=(",", ":"), sort_keys=True, allow_nan=False)+"\n"
    print("Candidate sha256", sha256(text.encode("ascii")).hexdigest())
    if sys.argv[1:] == ["--create"]:
        with (HERE/"weights.json").open("x", encoding="ascii", newline="\n") as f:
            f.write(text)
    elif sys.argv[1:]:
        raise SystemExit("use --create once, or no arguments for a fresh proposal digest")
