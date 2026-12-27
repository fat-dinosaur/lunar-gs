"""Single-grid model calculation for R135. No files from experiments are needed."""
import json
import math
from pathlib import Path
import sys
from functools import lru_cache
from fractions import Fraction as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import curvature as cur
from trace_check import np, N, values, need


@lru_cache(None)
def parameters():
    data = json.loads(cur.FILE.read_bytes())
    c = cur.certify(data)
    need(c == data["certificate"], "archive")
    val = lambda k: float(F(c[k]["num"], c[k]["den"]))
    b = np.asarray(data["columns"][:c["marginal_negative"]], dtype=float)
    a0, a1, _ = values()
    return (b/math.sqrt(c["Z_den"]), val("s_minus_lower"), val("exact_filter_weight"),
            val("exact_filter_noise_m2"), float((a0["W"]+a1["W"])/2))


def shape(y):
    """Explicit local weighted plane fits. Only 61 by 61 full windows are used."""
    xy = np.arange(5)
    q = 1/np.convolve(np.ones(61), np.ones(5))
    w = np.lib.stride_tricks.sliding_window_view(q, 5)
    s = w.sum(axis=1)
    centered = xy-((w@xy)/s)[:, None]
    variance = (w*centered**2).sum(axis=1)
    a = np.lib.stride_tricks.sliding_window_view(y, (5, 5))
    wx = w[None, :, None, :]
    wy = w[:, None, :, None]
    u, v = centered[None, :, None, :], centered[:, None, :, None]
    z = a*wx*wy
    tot = lambda x: x.sum(axis=(-2, -1))
    plane = (tot(z)/np.outer(s, s))[:, :, None, None]
    east = (tot(z*u)/np.outer(s, variance))[:, :, None, None]
    south = (tot(z*v)/np.outer(variance, s))[:, :, None, None]
    return float(((a-plane-east*u-south*v)**2*wx*wy).sum()/(N*N))


def estimate(y, M=None):
    """Estimate original W energy (m^2). M is an external bound on true K energy.

    y is the full 65x65 grid in metres. Do not infer M from this same grid.
    Without a bound the rule uses midpoint subtraction. No clipping to zero.
    """
    y = np.asarray(y)
    if y.shape != (N, N) or y.dtype.kind not in "uif" or not np.isfinite(y).all():
        raise ValueError("complete real 65 by 65 array expected")
    if M is not None and (not math.isfinite(M) or M < 0):
        raise ValueError("M must be finite and nonnegative")
    v, s, lam, noise, mid = parameters()
    with np.errstate(over="raise", invalid="raise"):
        y = y.astype(float)
        w = shape(y)
        if M is None or M >= s:
            result = w-mid
        else:
            delta = np.diff(y, n=2, axis=1)
            correction = ((delta@v.T)**2).sum()/delta.size
            result = float(w+lam*correction-noise-lam*M/2)
    if not math.isfinite(result):
        raise ArithmeticError("nonfinite reading")
    return result
