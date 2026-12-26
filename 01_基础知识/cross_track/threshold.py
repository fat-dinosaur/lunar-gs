"""Exploratory minimax certificate, independent of candidate score or labels.

For d = B - A, distinguishability fails when d is a possible difference of
two independent curvature-bounded biases. This bounds the exact threshold by
a feasible function and an unrestricted continuous-domain dual witness.
"""
import warnings

import numpy as np
from numpy.linalg import norm, svd
from scipy.optimize import linprog, lsq_linear, OptimizeWarning

from geometry import chords
from score import support
from noise import cdf_error


def local_basis(s):
    """Each row returns a local weighted average of f''."""
    G = np.zeros((len(s)-2, len(s)))
    for j in range(len(G)):
        l, r = np.diff(s[j:j+3])
        G[j, j:j+3] = 2*np.array([r, -l-r, l])/(l*r*(l+r))
    np.testing.assert_allclose(.5*G@(s*s), 1., atol=1e-11)
    return G


def bracket(s, d, subdivisions=16, report_tests=False):
    """The upper bound discretizes f''. The lower bound does not."""
    G = local_basis(s)
    edges = np.r_[np.linspace(s[:-1], s[1:], subdivisions, endpoint=False).T.ravel(), s[-1]]
    # G on the double-integrated unit indicator in each subinterval.
    # Each Peano kernel is piecewise linear; its midpoint quadrature is exact here.
    mid = (edges[1:]+edges[:-1])/2
    K = np.maximum(s[None, :]-mid[:, None], 0.)@G.T
    for i in range(len(G)):
        K[(mid <= s[i]) | (mid >= s[i+2]), i] = 0.
    D = K.T*np.diff(edges)
    np.testing.assert_allclose(np.sum(D, axis=1), 1., atol=1e-11)
    rhs = G@d
    n = len(mid)
    # Max lambda such that |w|<=1 and Dw=lambda Gd.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*threads.*")
        sol = linprog(np.r_[np.zeros(n), -1.], A_eq=np.c_[D, -rhs], b_eq=np.zeros(len(rhs)),
                      bounds=[(-1., 1.)]*n+[(0., None)], method="highs-ds",
                      options=dict(threads=1, primal_feasibility_tolerance=1e-9,
                                   dual_feasibility_tolerance=1e-9))
    if not sol.success or sol.x[-1] <= 0.:
        raise ArithmeticError(sol.message)
    w = sol.x[:-1]/sol.x[-1]
    # Any real vector of dual coefficients gives a lower bound via exact kernel area.
    h = G.T@sol.eqlin.marginals
    lower = abs(h@d)/(2*support(s, h))
    # Any small equality residual can be corrected by a right inverse of D.
    correction = norm(rhs-D@w)/svd(D, compute_uv=False)[-1]
    upper = (max(abs(w))+correction)/2
    if lower > upper+1e-9 or correction > 1e-7:
        raise ArithmeticError("unreliable bounds")
    # Independent reconstruction of one pair of indistinguishable worlds.
    primitive = .5*np.maximum(s[:, None]-edges[None, :], 0.)**2
    drift = (primitive[:, :-1]-primitive[:, 1:])@w
    approx = drift+np.polyval(np.polyfit(s, d-drift, 1), s)
    residual = max(abs(d-approx))
    assert residual < 1e-7
    rec = dict(lower=lower, upper=upper, interpolation_error_m=residual,
               residual_correction_m_km2=correction)
    if report_tests:
        rec["tests"] = tests(s, d, h, G, D)
    return rec


def thresholds(passes):
    out = {}
    for wave in (5., 12., 30., 60.):
        # Distinct affine terms and independent drift are admissible on each pass,
        # hence matching all passes requires the maximum of their thresholds.
        by_pass = {p.date: bracket(p.north, np.sin(2*np.pi*p.north/wave), report_tests=wave == 30.)
                   for p in passes}
        a = max(r["lower"] for r in by_pass.values())
        b = min(max(r["upper"] for r in by_pass.values()), .5*(2*np.pi/wave)**2)
        assert a <= b+1e-9
        out[str(int(wave))] = dict(kappa_interval_m_km2=[a, b], passes=by_pass)
        if wave == 30.:
            out["30"]["noise_tradeoff"] = compare([p["tests"] for p in by_pass.values()])
    return out


def tests(s, d, h, G, D, kappa=.02):
    """A primal feasible shift and a dual test enclose Gaussian minimax risk."""
    cov = np.exp(-abs(s[:, None]-s[None, :])/6.)
    L = np.linalg.cholesky(G@cov@G.T)
    R = np.linalg.solve(L, G@d)
    A = np.linalg.solve(L, D)

    sol = lsq_linear(A, R, bounds=(-2*kappa, 2*kappa), method="bvls", tol=1e-14)
    # Any feasible control bounds distance above, even without solver optimality.
    residual = R-A@np.clip(sol.x, -2*kappa, 2*kappa)
    linear = G.T@np.linalg.solve(L.T, residual)
    C = chords(s)[0]
    out = {}
    for name, v in (("threshold", h), ("robust", linear), ("chord", C.T@C@d)):
        v = v/(v@d)
        sd = np.sqrt(v@cov@v)
        margin = .5-kappa*support(s, v)
        out[name] = dict(margin=margin, sd=sd, separation=2*margin/sd)
    out["feasible_distance"] = norm(residual)
    out["solver_converged"] = bool(sol.success)
    assert 0. < out["robust"]["separation"] <= norm(residual)+1e-9
    return out


def compare(rows):
    lower = norm([r["robust"]["separation"] for r in rows])
    upper = norm([r["feasible_distance"] for r in rows])
    assert 0. < lower <= upper+1e-9 and abs(upper-lower) < 1e-5
    out = dict(distance=[lower, upper],
               minimax_error=[cdf_error(upper), cdf_error(lower)])
    for name in ("threshold", "robust", "chord"):
        # Unit separation per pass followed by arithmetic averaging.
        margin = np.mean([r[name]["margin"] for r in rows])
        sd = norm([r[name]["sd"] for r in rows])/3
        out[name] = dict(equal_margin=margin, equal_sd=sd, worst_error=cdf_error(2*margin/sd))
    assert out["chord"]["equal_margin"] < 0 < out["threshold"]["equal_margin"]
    return out
