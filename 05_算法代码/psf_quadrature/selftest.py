"""Local analytic checks for E017 only. Does not import cameras or scene files."""
import os
import sys
from pathlib import Path
import argparse
import itertools
import json
import math

for _key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
from psf_quadrature import fit, METHODS, Rejected, _core

if Path(_core.__file__).resolve().parent != HERE:
    raise ImportError("unexpected package")

TERMS = {(0, 0): .47, (1, 0): .13, (0, 1): -.075, (1, 1): -.08, (2, 0): -.02,
         (3, 0): .065, (2, 2): -.037, (0, 4): .022, (5, 0): .015,
         (3, 2): -.011, (6, 0): -.009, (2, 4): .012}
MODES = tuple(itertools.product(METHODS, (False, True)))


def grid(h):
    a = np.arange(-11, 12, dtype=float)*h
    return np.stack(np.meshgrid(a, a), axis=2)


def samples(x):
    return sum(v*x[..., 0]**i*x[..., 1]**j for (i, j), v in TERMS.items())


def independent_moments(area):
    # Scalar integration, only to check distribution moments. No scene rays.
    u, w = np.polynomial.legendre.leggauss(96)
    v = w*np.exp(-.5*(8*u)**2)
    v /= sum(v)
    # Use symmetry explicitly when the exact integral is identically zero.
    return np.array([0. if k % 2 else float(v@((6*u[:, None]+(.45 if area else 0.)*u)**k)@(w/2))
                     for k in range(13)])


def polynomial_average(q, h, mu):
    # Formal expansion of X^i Y^j = (A-.16 B^2)^i B^j at t=0.
    def shifted(axis, n):
        return math.fsum(math.comb(n, k)*q[axis]**(n-k)*h**k*mu[k] for k in range(n+1))

    def avg(i, j):
        return math.fsum(math.comb(i, k)*(-.16)**k*shifted(0, i-k)*shifted(1, j+2*k)
                         for k in range(i+1))
    val = math.fsum(v*avg(i, j) for (i, j), v in TERMS.items())
    dot = -math.fsum(v*i*(.6*avg(i-1, j)+.12*avg(i-1, j+1))
                     for (i, j), v in TERMS.items() if i)
    return np.array([val, dot])


def check_moments(area):
    quad = independent_moments(area)
    mu = _core.moments(area, 12)
    err = max(abs(mu-quad)/(1.+abs(quad)))
    if err > 1.e-12:
        raise ArithmeticError("distribution mismatch")
    return quad, dict(m2=mu[2], m4=mu[4], m6=mu[6], scaled_error=err)


def pair(P, dP, q, h, area, method, c):
    k = fit(P, dP, q, h, area=area, method=method)
    val, dot = k.apply(c)
    dt = 1.e-5*h

    def perturbed(t):
        return fit(P+t*dP, dP, q, h, area=area, method=method).apply(c)[0]
    fd = (perturbed(dt)-perturbed(-dt))/(2*dt)
    return k, val, dot, abs(dot-fd)


def affine(m, area, mu):
    h = .125
    x = grid(h)
    A = np.array([[1.04, .11], [-.08, .93]])
    dA = np.array([[.15, -.07], [.02, -.16]])
    b, db = np.array([.2, -.35]), np.array([.38, .12])
    P, dP = x@A.T+b, x@dA.T+db
    deg = int(m[-1])
    R = np.array([[0., -1.], [1., 0.]])
    errors = []
    for phase in ((0., 0.), (.32, -.16)):
        X = h*np.array(phase)
        q = A@X+b
        dX = -np.linalg.solve(A, dA@X+db)
        k, _, _, fd = pair(P, dP, q, h, area, m, samples(x))
        if k.apply(np.ones(x.shape[:2])) != (1., 0.):
            raise ArithmeticError("constant")
        linear = max(abs(np.array([k.apply(x[..., i]) for i in range(2)])-
                         np.column_stack([X, dX])).flat)
        u, v = ((P[k.index]-q)/h).T
        du, dv = dP[k.index].T
        r0 = r1 = 0.
        for i in range(deg+1):
            for j in range(deg+1-i):
                a = u**i*v**j
                da = i*u**max(0, i-1)*v**j*du+j*u**i*v**max(0, j-1)*dv
                r0 = max(r0, abs(k.w@a-mu[i]*mu[j]))
                r1 = max(r1, abs((h*k.dw)@a+k.w@da))
        equiv = 0.
        for p, dp, t, spacing, sign in (
                (P@R.T, dP@R.T, q@R.T, h, 1.),
                (P*3., dP*3., q*3., h*3., 1.),
                (P+[2., -1.], dP, q+[2., -1.], h, 1.),
                (P, -dP, q, h, -1.)):
            other = fit(p, dp, t, spacing, area=area, method=m)
            for arr, arr2 in ((k.w, other.w), (k.dw, sign*other.dw)):
                delta = np.zeros(x.shape[:2])
                delta[k.index] = arr
                delta[other.index] -= arr2
                equiv = max(equiv, float(abs(delta).max()))
        errors.append([linear, r0, r1, equiv, fd])
    maxima = np.max(errors, axis=0)
    return dict(zip(("linear", "value_moment", "jvp_moment", "equivariance", "fd"), maxima))


def seam(m, area):
    h = .125
    x = grid(h)
    dp = np.broadcast_to([.6, -.4], x.shape)
    return pair(x, dp, np.zeros(2), h, area, m, samples(x))[-1]


def shear(m, area, mu):
    data = []
    for exponent in range(2, 7):
        h = 2.**-exponent
        x = grid(h)
        P = x.copy()
        P[..., 0] += .16*x[..., 1]**2
        dP = np.zeros_like(P)
        dP[..., 0] = .6+.12*x[..., 1]
        c = samples(x)
        rows = []
        for phase in ((.21, -.37), (-.31, .18)):
            q = h*np.array(phase)
            k, value, response, fd = pair(P, dP, q, h, area, m, c)
            dif = [value, response]-polynomial_average(q, h, mu)
            rows.append(dict(error=dif.tolist(), fd=fd, minimum=float(k.w.min()),
                             negative=float(np.maximum(0., -k.w).sum()),
                             sensitivity=float(h*abs(k.dw).sum()), steps=k.steps,
                             residual=k.residual, tangent=k.tangent_residual,
                             condition=k.condition, scaled=k.scaled_condition))
        rmse = np.sqrt(np.mean(np.square([r["error"] for r in rows]), axis=0))
        data.append(dict(h=h, rmse=rmse.tolist(), trials=rows))
    return data


def stress(m, area):
    P = grid(1.)
    dP = np.broadcast_to([.4, -.3], P.shape)
    cases = {}
    for name, scale, qx in (("integer", 1.45, 0.), ("half", 1.60, .80)):
        p = P*[scale, 1.]
        try:
            k = fit(p, dP, [qx, 0.], 1., area=area, method=m)
        except Rejected as exc:
            cases[name] = str(exc)
        else:
            cases[name] = dict(negative=float(np.maximum(0., -k.w).sum()),
                               residual=k.residual, tangent=k.tangent_residual)
    return cases


def invalid():
    P = grid(1.)
    dp = np.ones_like(P)
    collapsed = P.copy()
    collapsed[..., 1] = 0.
    collapsed[abs(P[..., 1]) >= 6] = 11.
    bad = P.copy()
    bad[11, 11, 1] = np.nan
    out = {}
    for name, p, d, q, h, area, method in (
            ("nan", bad, dp, [0., 0.], 1., False, "signed3"),
            ("tangent", P, dp[..., :1], [0., 0.], 1., False, "signed3"),
            ("area", P, dp, [0., 0.], 1., 1, "positive2"),
            ("spacing", P, dp, [0., 0.], 0., False, "signed2"),
            ("method", P, dp, [0., 0.], 1., True, "unknown"),
            ("outer", P, dp, [8., 0.], 1., False, "positive5"),
            ("few", P*20, dp, [0., 0.], 1., True, "positive5"),
            ("rank", collapsed, dp, [0., 0.], 1., False, "signed5")):
        try:
            fit(p, d, q, h, area=area, method=method)
        except Rejected as exc:
            out[name] = str(exc)
        else:
            raise ArithmeticError("unexpected accept "+name)
    return out


def run():
    mu, check = {}, {}
    for area in (False, True):
        mu[area], check[str(area)] = check_moments(area)
    out = dict(moments=check, invalid=invalid(), cases={})
    for m, area in MODES:
        result = dict(stress=stress(m, area))
        try:
            result["affine"] = affine(m, area, mu[area])
            result["cutoff_fd"] = seam(m, area)
            result["shear"] = shear(m, area, mu[area])
        except Rejected as exc:
            result["failure"] = str(exc)
        out["cases"][m+"/"+str(area)] = result
    return out


def audit(out):
    for key, r in out["cases"].items():
        if "failure" in r:
            raise ArithmeticError((key, r["failure"]))
        a = r["affine"]
        if max(a["linear"], a["value_moment"], a["jvp_moment"], a["equivariance"]) > 1.e-9:
            raise ArithmeticError(key+" identity")
        err = max(z["fd"] for step in r["shear"] for z in step["trials"])
        if max(a["fd"], r["cutoff_fd"], err) >= 1.e-6:
            raise ArithmeticError(key+" JVP")
        if key.startswith("signed"):
            if any(isinstance(v, str) for v in r["stress"].values()):
                raise ArithmeticError(key+" signed stress rejection")
        elif (not isinstance(r["stress"]["half"], str) or
              (key.startswith("positive5") and not isinstance(r["stress"]["integer"], str))):
            raise ArithmeticError(key+" impossible constraints accepted")
        y = np.array([step["rmse"] for step in r["shear"]])
        print(key, "max_fd", max(a["fd"], r["cutoff_fd"], err), "end", y[-1],
              "last3", np.log2(y[-3]/y[-1])*.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    data = run()
    if args.save:
        (HERE/"checks.json").write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False)
                                        +"\n", encoding="utf-8", newline="\n")
    audit(data)
    print("PASS", np.__version__, sys.version.split()[0])


if __name__ == "__main__":
    main()
