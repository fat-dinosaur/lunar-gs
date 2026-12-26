"""Certified finite-window and limiting half-grid bounds. Standard library only."""
from fractions import Fraction as Q
from functools import cache
from math import isqrt

S = Q(3, 4)
SCALE = 10**30
ERR = Q(2, SCALE)


def require(test):
    if not test:
        raise ArithmeticError("failed enclosure check")


def atan_at_inverse(n):
    # Stop before the first omitted term. The alternating error is < 1e-64.
    total = Q()
    term = Q(1, n)
    index = 1
    while abs(term) >= Q(1, 10**64):
        total += term / index
        term /= -(n*n)
        index += 2
    return total


pi0 = 16*atan_at_inverse(5) - 4*atan_at_inverse(239)
require(3 < pi0 < 4)
c0 = Q(isqrt(10**120 // (2*pi0)), 10**60)  # differs from 1/sqrt(2π) by < 2e-60
term = total = Q(1)
for k in range(1, 257):
    term *= Q(128, k)
    total += term
require(total > 10**55)  # exp(-128) < 1e-55


@cache
def normal(j):
    """Approximate Φ(t), φ(t) at x=j/2, t=x/σ. Each error below 1e-53."""
    if j < 0:
        cdf, density = normal(-j)
        return 1-cdf, density
    t = Q(j, 2)/S
    if t >= 16:
        return Q(1), Q()
    a = -t*t/2
    term = series = primitive = Q(1)
    k = 0
    while abs(term) >= Q(1, 10**58):
        k += 1
        term *= a/k
        series += term
        primitive += term/(2*k+1)
    return Q(1, 2)+c0*t*primitive, c0*series


def rounded(x):
    return Q(round(x*SCALE), SCALE)


@cache
def kernel(j):
    """K(j/2). All public approximations have absolute error ≤ ERR."""
    return rounded(normal(j+1)[0] - normal(j-1)[0])


@cache
def cdf(j):
    """CDF of Gaussian plus one centered uniform at j/2."""
    def primitive(k):
        value, density = normal(k)
        return Q(k, 2)*value + S*density

    # Avoid multiplying an approximate tail by arbitrarily large coordinates.
    if abs(j) >= 25:
        return Q(int(j > 0))
    return rounded(primitive(j+1)-primitive(j-1))


def spectral_check():
    k0, k1, k2 = (kernel(j) for j in (0, 2, 4))
    require(k0-ERR > Q(495, 1000))
    require(Q(229, 1000) < k1-ERR < k1+ERR < Q(230, 1000))
    require(Q(22, 1000) < k2-ERR < k2+ERR < Q(23, 1000))
    # Combining these bounds with Σ K(j)=1 gives λ_min(T)>1/16.


def solve(matrix, rhs):
    """Solve the rounded system over the rationals without modifying inputs."""
    n = len(rhs)
    rows = [a+[b] for a, b in zip(matrix, rhs, strict=True)]
    for i in range(n):
        require(rows[i][i] > 0)
        for j in range(i+1, n):
            factor = rows[j][i]/rows[i][i]
            for k in range(i+1, n+1):
                rows[j][k] -= factor*rows[i][k]
    w = [Q()]*n
    for i in reversed(range(n)):
        w[i] = (rows[i][n]-sum(rows[i][k]*w[k] for k in range(i+1, n)))/rows[i][i]
    for a, b in zip(matrix, rhs, strict=True):
        require(sum(x*y for x, y in zip(a, w, strict=True)) == b)
    return w


def parity(j):
    return -1 if j % 2 else 1


def finite(m):
    """Central contrast |y₁−y₀| or |z₁−z₀| ≤ U_m + C_m ε."""
    spectral_check()
    nodes = range(-m, m+1)
    n = len(nodes)
    matrix = [[kernel(2*(i-j)) for j in nodes] for i in nodes]
    weights = solve(matrix, [kernel(2*i-1) for i in nodes])
    norm = sum(map(abs, weights))
    weight_error = 16*n*ERR*(1+norm)  # ℓ1 via spectral inverse bound

    def moment(j):
        # Integrate sign(∏(x−k)(1/2−k)) against K(x−j/2).
        return parity(m)*(1-2*sum(parity(k+m)*cdf(2*k-j) for k in nodes))

    u = moment(1)-sum(w*moment(2*k) for k, w in zip(nodes, weights, strict=True))
    error = weight_error + (1+norm)*2*n*ERR
    require(0 < u-error < u+error < 1)
    return u+error, 2*(1+norm+weight_error)


def limiting():
    # t=1/2, x in [-12,13]. The two omitted tails total < 1e-54.
    value = sum(parity(k)*(cdf(2*k+1)-cdf(2*k-1)) for k in range(-12, 13))
    error = 50*ERR + Q(1, 10**54)
    require(0 < value-error < value+error < 1)
    return value-error, value+error


def decimal(x, up=True, digits=12):
    base = 10**digits
    value = -((-x*base)//1) if up else (x*base)//1
    return f"{value//base}.{value%base:0{digits}d}"


def bounds():
    lo, hi = limiting()
    result = {"square_limit": [decimal(lo, False, 18), decimal(hi, True, 18)]}
    for m in (1, 2, 4, 8, 12, 16):
        u, c = finite(m)
        require(u > hi)
        result[str(m)] = {"contrast_upper": decimal(u), "epsilon_factor": decimal(c)}
    return result


if __name__ == "__main__":
    import json

    print(json.dumps(bounds(), indent=2))
