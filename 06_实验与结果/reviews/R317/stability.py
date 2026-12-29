"""R317. Deterministic finite-sample inequalities; no images or draws."""
from fractions import Fraction as F
from math import ceil, expm1, factorial, sqrt
import json


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def normal(n):
    if n % 2:
        return 0
    return factorial(n) // (2**(n//2)*factorial(n//2))


def product(x, y):
    # Polynomials in independent normal variables and sqrt(epsilon).
    out = {}
    for i, a in x.items():
        for j, b in y.items():
            key = tuple(p+q for p, q in zip(i, j, strict=True))
            out[key] = out.get(key, F(0)) + a*b
    return out


def power(p, exponent):
    out = {(0, 0, 0): F(1)}
    for _ in range(exponent):
        out = product(out, p)
    return out


def mean(poly, eps=F(1)):
    acc = F(0)
    for (x, y, r), value in poly.items():
        moment = normal(x)*normal(y)
        if moment:
            check(r % 2 == 0, "odd radical survives")
            acc += value*moment*eps**(r//2)
    return acc


def hermite(s1, s2, eps):
    # W = Var((X_1+Z-h)/2 | slope). Average normal moments through degree 12.
    w = {(0, 0, 0): F(1), (0, 0, 2): -F(3, 8), (1, 0, 1): F(1, 2),
         (2, 0, 2): F(1, 4*s1), (0, 2, 2): F(1, 4*s2)}
    y = [normal(2*i)*mean(power(w, i), eps) for i in range(7)]
    check(y[0] == y[1] == 1, "standardized")
    h = [-15, 45, -15, 1]
    m = sum(z*y[i] for i, z in enumerate(h))
    v = sum(z*t*y[i+j] for i, z in enumerate(h) for j, t in enumerate(h)) - m*m
    check(m == (360*eps**2/s1 + 135*eps**3)/64, "sixth moment")
    check(v >= 720, "Hermite variance")
    return m, v


def experiment(eps):
    # The constant 9.16 rounds the square-root-density derivative bound upward.
    bound = F(916, 100)*eps**2/(1-3*eps/2)**2
    n_necessary = ceil((F(4, 5)/bound)**2)
    a, v = hermite(1, 2, eps)
    b, w = hermite(2, 1, eps)
    gap = a-b
    check(gap == F(45, 16)*eps**2, "sixth gap")
    ratio = max(v, w)/gap**2
    return dict(epsilon=str(eps), root_distance_upper=str(bound),
                necessary_n_for_error_10pct=n_necessary,
                error_lower_n_1e8=float(max(F(0), (1-10000*bound)/2)),
                H6_mean_gap=str(gap), H6_variances=[float(v), float(w)],
                H6_one_se_worst_n=ceil(ratio), H6_sufficient_n_for_error_10pct=ceil(40*ratio))


def main():
    # Marginal fourth moment of the centered heteroscedasticity.
    d = {(2, 0, 0): 1, (0, 2, 0): F(1, 2), (0, 0, 0): -F(3, 2)}
    fourth = mean(power(d, 4))
    check(fourth == F(279, 4), "centered fourth")
    u, v, w = F(4899, 1000), F(7746, 1000), F(8352, 1000)
    check(u*u > 24 and v*v > 60 and w*w > fourth, "square root enclosures")
    check((2*u+v)*w/16 < F(916, 100), "upward bound")
    # Almost frontal third projection. Marginal-only samples.
    t, n = F(1, 100), 10**6
    check(3/(1-F(5, 6)**2) < 10, "chi square")
    x = 10*n*t**4
    lower = (1-sqrt(expm1(float(x))))/2
    # Auxiliary rational lower bound using exp(x) <= 1+x+x^2/(2*(1-x/3)).
    check(0 < x < 1 and x + x*x/(2*(1-x/3)) < (1-2*F(337, 1000))**2, "tail")
    print(json.dumps(dict(near_normal=dict(t=str(t), n=n, error_lower=lower),
                          weak=[experiment(F(1, k)) for k in (10, 100, 1000)]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
