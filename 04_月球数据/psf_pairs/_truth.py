"""E018. Whole-line blurred values and derivatives from rational parameters.

All internal approximations use integer arithmetic. See README.md for bounds.
Only the parameter-free normal response is cached across calls.
"""
from functools import lru_cache

import numpy as np


_S = 1 << 256
_C = 398942280401432677939946059934381868475858631164934657665925 * _S // 10**60
_Q = 1 << 48
_RADIANCE = 1 << 18


def _terms(num, den):
    """Floor recurrence for (num/den)**n / n! in units of 1/_S."""
    if not 0 <= num <= 72 * den or den <= 0:
        raise ValueError("Taylor argument outside the proved range")
    term = _S
    for n in range(321):
        yield n, term
        term = term * num // ((n + 1) * den)
        if term == 0:
            break


def _normal(k):
    """Scaled CDF and integrated CDF of N(0, (3/4)**2) at k/64."""
    if abs(k) >= 12 * 48:
        return (_S, k * _S // 64) if k > 0 else (0, 0)
    return _central(k)


@lru_cache(maxsize=1151)
def _central(k):
    exp = integral = 0
    for n, term in _terms(k * k, 2 * 48**2):
        sign = 1 - 2 * (n % 2)
        exp += sign * term
        integral += sign * (term // (2 * n + 1))
    cdf = _S // 2 + _C * k * integral // (48 * _S)
    density = _C * exp // _S
    return cdf, (k * cdf + 48 * density) // 64


def _step(k):
    """Response to a unit upward step at distance k/64, then its derivative."""
    p, h = _normal(k + 32)
    q, g = _normal(k - 32)
    return h - g, p - q


def _sincos(num, den):
    sin = cos = 0
    for n, term in _terms(abs(num), den):
        sign = 1 - (n & 2)
        if n % 2:
            sin += sign * term
        else:
            cos += sign * term
    return (-sin if num < 0 else sin), cos


def _transfer(w):
    """Gaussian times centered unit box in frequency space, omega = w/128."""
    if not 32 <= w <= 768:
        raise ValueError("frequency outside the proved range")
    sin, _ = _sincos(w, 256)
    exp = sum((-term if n % 2 else term)
              for n, term in _terms(9 * w * w, 32 * 128**2))
    return exp * sin * 256 // (_S * w)


def _quantize(v):
    # v is the sum of integer radiance codes times scaled responses.
    den = _RADIANCE * _S
    q = (v * _Q + den // 2) // den
    if abs(q) > _Q:
        raise ArithmeticError("value or derivative outside the physical bound")
    return q / _Q


def sample(scene, shift64):
    """Return 17 values and 17 spatial derivatives. All outputs lie on 2^-48."""
    edges, values = scene["edges64"], scene["values262144"]
    jumps = [(a, v - u) for a, u, v in zip(edges, values[:-1], values[1:], strict=True)]
    waves = [(amp * _transfer(w), w, p) for amp, w, p in scene["modes"]]
    y, dy = np.empty(17, dtype=np.float64), np.empty(17, dtype=np.float64)
    for j, i in enumerate(range(-8, 9)):
        x = i * 64 + shift64
        v, g = values[0] * _S, 0
        for edge, delta in jumps:
            cdf, kernel = _step(x - edge)
            v += delta * cdf
            g += delta * kernel
        for weight, w, p in waves:
            sin, cos = _sincos(w * x + p * 64, 128 * 64)
            v += weight * cos // _S
            g -= weight * w * sin // (128 * _S)
        y[j], dy[j] = _quantize(v), _quantize(g)
    return y, dy
