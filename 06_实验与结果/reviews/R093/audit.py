"""Post-proof falsification checks. No finite surrogate is an actual D_R computation."""
import json
from math import cos, log, pi, sin, sqrt, tan
from pathlib import Path
import sys

import numpy as np
from scipy.special import exp1

from .exact import audit as exact_audit

WINDOWS = (7, 8, 63, 64, 255, 256, 1023, 1024, 4095, 4096)
RATIOS = (.5, 1., 1.1, 2., 8.)


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


def cheby_weights(q, count):
    # After exp(-(gamma-gamma0)) = y = 1-u^2, expand
    # 1/((1+qy)*sqrt(1-q^2 y)), and integrate (1-u^2)^(j+l).
    degree = 256
    coeff = [1.]
    a = 1.
    for j in range(1, degree):
        a *= q*q*(2*j-1)/(2*j)
        coeff.append(a-q*coeff[-1])
    i = np.arange(1., count+degree)
    integrals = np.r_[1., np.cumprod(2*i/(2*i+1))]
    # dy/sqrt(1-y) = -2 du cancels the endpoint singularity, retaining a 2.
    values = 2*(1+q)**2*np.correlate(integrals, coeff, "valid")[:count]
    values[0] *= .5
    require(q**degree < 1.e-30, "series budget")
    return values


def surrogate(a, w, ratio):
    # Maximize a.v over the cube with one linear slab. Start at the free
    # corner, order by price per unit mass, use at most one fractional switch.
    v = np.where(a < 0, -1., 1.)
    if v @ w < 0:
        w = -w
    budget = 1/ratio
    excess = w @ v - budget
    dual = 0.
    if excess > 0:
        use = np.flatnonzero(w*v > 0)
        costs = np.abs(a[use])/np.abs(w[use])
        for ix in use[np.argsort(costs, kind="stable")]:
            dual = abs(a[ix]/w[ix])
            moved = min(2*abs(w[ix]), excess)
            v[ix] -= moved/w[ix]
            excess -= moved
            if excess <= 0:
                break
    require(np.max(abs(v)) < 1+1.e-12 and abs(v @ w) <= budget+1.e-12, "box and slab")
    price = np.sum(abs(a-dual*w))+dual*budget
    return a.sum()-a @ v, dual, abs(price-a @ v)


def pole_check(q, h):
    # Mean on a small circle extracts the regular Laurent coefficient.
    z = -q+(1-q)*.3*np.exp(2j*pi*(np.arange(256)+.5)/256)
    b = sqrt(1-h*h)
    outer = sqrt(pi)*b*h/2*(1-z)**1.5/(1+z)**.5
    blaschke = (z+q)/(1+q*z)
    errors = []
    for s in (-1., -.95, -.4, 0., .4, .95, 1.):
        analytic = (blaschke-s)/(1-s*blaschke)
        observed = sqrt(pi/h)*np.mean(outer*analytic/blaschke)
        errors.append(abs(observed-pi*sqrt(q)*(1-s*s+2*(1-q)*s)))
    return float(max(errors))


def one_band(fraction):
    B = fraction*pi
    h, q = cos(B/2), tan(B/4)**2
    T = pi*(1-q*q)/sqrt(q)
    kappa = np.euler_gamma-log(h)
    alpha = (1-2*h+3*h*h)/(4*h)
    nmax = max(WINDOWS)
    c = cheby_weights(q, nmax)
    # Independent unscaled projection of omega/sin(omega) in the original angle.
    theta = pi*(np.arange(1024)+.5)/1024
    omega = 2*np.arcsin(sin(B/2)*np.sin(theta/2))
    orders = np.arange(32)
    projection = np.cos(np.outer(orders, pi-theta)) @ (omega/np.sin(omega))/512
    projection[0] *= .5
    normalization = float(np.max(abs(projection-c[:len(orders)]*q**orders)))
    lam, prev, row = [np.zeros(nmax) for _ in range(3)]
    row[0] = 1.
    checks = []
    err = {"pole": pole_check(q, h), "sine": 0., "dual": 0., "negative": 0.,
           "projection": normalization, "target": 0.}
    x = B*np.array([.031, .217, .753, .939, 1.])
    arg = -(np.cos(x)-h*h)/(1-h*h)
    arg[-1] = 1.
    for j in range(nmax):
        R = j+1
        lam[:R] += c[j]*row[:R]
        if R in WINDOWS:
            a = lam[:R]
            n = np.arange(1., R+1)
            predicted = np.sin((pi-x[:, None])*n) @ a
            direct = np.sin(x)*np.polynomial.chebyshev.chebval(arg, c[:R]*np.power(q, n-1))
            err["sine"] = max(err["sine"], float(np.max(abs(predicted-direct))))
            if R >= 255:
                err["target"] = max(err["target"], float(np.max(abs(predicted-x))))
            err["negative"] = max(err["negative"], float(np.sum(np.maximum(0., -a))))
            y = h*n*n/R
            w = 2*h*n/R*np.exp(-y)
            f = 2*np.exp(-y)/n
            # Strongest row-error test over every sign pattern.
            exact_w = sqrt(pi*R/h)*row[:R]
            adv = np.sign(exact_w-w)
            mismatch = float((exact_w-w) @ adv)
            problems = []
            for t in RATIOS:
                loss, mult, gap = surrogate(a, exact_w, t)
                err["dual"] = max(err["dual"], float(gap))
                cutoff = log(2/(1-1/t)) if t > 1 else float("inf")
                target_loss = 2*exp1(cutoff)
                target_mult = 1/cutoff
                problems.append(dict(t=t, loss=float(loss), loss_limit=float(target_loss),
                    multiplier=float(mult), multiplier_limit=target_mult,
                    vector_error=float(np.sum(abs(mult*exact_w-target_mult*w)))))
            checks.append(dict(R=R, weight_l1=float(np.sum(abs(a-f))),
                               moment_l1=mismatch, prefix_scaled=float(R*(a.sum()-log(R)-kappa)),
                               prefix_limit=alpha, slab=problems))
        if R < nmax:
            nxt = np.zeros_like(row)
            nxt[:R] = .5*(1-q)**2*row[:R] - q*q*prev[:R]
            nxt[1:R+1] += .25*(1+q)**2*row[:R]
            nxt[:R-1] += .25*(1+q)**2*row[1:R]
            if j == 0:
                nxt *= .5
            prev, row = row, nxt
    require(max(err.values()) < 1.e-10, "algebra tolerance")
    return dict(B_over_pi=fraction, T=T, errors=err, windows=checks)


def report():
    return dict(role="artificial coefficient and one-slab diagnostics only",
                exact_repairs=exact_audit(), bands=[one_band(f) for f in (.25, .5, .875)])


def main():
    result = report()
    raw = (json.dumps(result, separators=(",", ":"), allow_nan=False, sort_keys=True)+"\n").encode("ascii")
    if sys.argv[1:] == ["--save"]:
        with Path(__file__).with_name("checks.json").open("xb") as f:
            f.write(raw)
    elif not sys.argv[1:]:
        saved = json.loads(Path(__file__).with_name("checks.json").read_bytes())
        compare(result, saved)
    else:
        raise ValueError("use no flags, or --save once before the first audit")
    print(result["exact_repairs"], "exact repairs", len(raw), "bytes")
    for band in result["bands"]:
        last = band["windows"][-1]
        print(band["B_over_pi"], band["errors"], last)


def compare(a, b):
    if type(a) is list:
        for v, w in zip(a, b, strict=True):
            compare(v, w)
    elif type(a) is dict:
        require(a.keys() == b.keys(), "inventory")
        for k in a:
            compare(a[k], b[k])
    elif type(a) is float:
        require(abs(a-b) < 1.e-9, "saved numeric diagnostic")
    else:
        require(a == b, "saved field")


if __name__ == "__main__":
    main()
