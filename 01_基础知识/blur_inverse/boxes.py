"""BI01 finite-neighborhood dual filters and certified NumPy batch envelopes."""
from fractions import Fraction as F
from functools import lru_cache
from math import ceil
from operator import index

import numpy as np

if __package__:
    from .exact import ExactLine, Q, TAPS, WIDTHS, adjoint, upper, validate
else:
    from exact import ExactLine, Q, TAPS, WIDTHS, adjoint, upper, validate

D = 1 << 37
LIMIT = (1 << 63)-1


@lru_cache(maxsize=100)
def _adj(n, taps):
    """Continuants and adjugate of the interior convolution matrix."""
    a, b, c = taps
    theta = [1, b]
    for _ in range(2, n+1):
        theta.append(b*theta[-1]-a*c*theta[-2])
    rows = []
    for j in range(n):
        rows.append(tuple((-c)**(i-j)*theta[j]*theta[n-i-1] if j <= i else
                          (-a)**(j-i)*theta[i]*theta[n-j-1] for i in range(n)))
    return theta[n], tuple(rows)


def _weights(n, start, width, halo, taps):
    left, right = max(0, start-halo), min(n, start+width+halo)
    det, adj = _adj(right-left, taps)
    if not det:
        raise ValueError("singular local principal block")
    rows = adj[start-left:start-left+width]
    local = [F(sum(col), det) for col in zip(*rows)]
    return [F(0)]*left+local+[F(0)]*(n-right)


def local_interval(y, start, width=1, halo=4, error=1, taps=TAPS):
    """Single unrounded dual, clipped to physical range. Conditional on feasibility."""
    y, taps, error = validate(y, taps, error)
    start, width, halo = map(index, (start, width, halo))
    if start < 0 or width <= 0 or start+width > len(y) or halo < 0:
        raise ValueError("invalid group or halo")
    u = _weights(len(y), start, width, halo, taps)
    d = [0]*(len(y)+2)
    d[1+start:1+start+width] = [1]*width
    hi = upper(y, d, u, error, taps)
    lo = -upper(y, [-a for a in d], [-v for v in u], error, taps)
    return max(F(0), lo), min(F(width), hi)


def inflated_error(error=1, psf_l1=0):
    """DC-preserving uncertainty. An outer relaxation, not a calibrated PSF."""
    if not isinstance(psf_l1, (int, F)) or isinstance(psf_l1, bool) or psf_l1 < 0:
        raise ValueError("use a nonnegative integer or Fraction for PSF L1 radius")
    _, _, e = validate([0], TAPS, error)
    return e+F(Q, 2)*psf_l1


def _cert(n, start, k, taps, error, u):
    """Fixed-point w can be arbitrary; account for the full residual after rounding."""
    s = sum(taps)
    w = [round(v*D) for v in u]
    kernel = [s*v for v in w]
    h = [-a for a in adjoint(w, taps)]
    for j in range(start+1, start+k+1):
        h[j] += D
    radius = ceil(error*sum(map(abs, kernel)))
    lo = Q*sum(min(a, 0) for a in h)-radius
    hi = Q*sum(max(a, 0) for a in h)+radius
    if Q*sum(map(abs, kernel))+max(abs(lo), abs(hi)) > LIMIT:
        raise OverflowError("dual outside exact int64 range")
    return kernel, lo, hi


class BoxPlan:
    """Reuse across rows. Last input axis has n code values. No input mutation."""
    def __init__(self, n=33, halo=4, error=1, taps=TAPS, psf_l1=0):
        n, halo = index(n), index(halo)
        if not 1 <= n <= 33 or halo < 0:
            raise ValueError("require 1..33 samples and a nonnegative halo")
        self.n, self.halo = n, halo
        _, self.taps, self.error = validate([0], taps, inflated_error(error, psf_l1))
        if Q*2*sum(map(abs, self.taps)) > LIMIT:
            raise OverflowError("use smaller equivalent tap integers")
        self.widths = tuple(k for k in WIDTHS if k <= n)
        bank = []
        self.skipped = 0
        for k in self.widths:
            for i in range(n-k+1):
                flux = [F(int(i <= j < i+k), sum(self.taps)) for j in range(n)]
                direct = _cert(n, i, k, self.taps, self.error, flux)
                bank.append(direct)
                for padding in sorted({0, halo}):
                    try:
                        u = _weights(n, i, k, padding, self.taps)
                        bank.append(_cert(n, i, k, self.taps, self.error, u))
                    except (ValueError, OverflowError):
                        # Singular or excessively ill-conditioned. Retain the flux bound.
                        self.skipped += 1
                        bank.append(direct)
        self.count = 1+len({0, halo})
        weights, lo, hi = zip(*bank)
        self.kernel = np.ascontiguousarray(np.array(weights, np.int64).T)
        self.lo, self.hi = np.array(lo, np.int64), np.array(hi, np.int64)
        for a in (self.kernel, self.lo, self.hi):
            a.flags.writeable = False
        self.trial = self._trial_matrix()

    def _trial_matrix(self):
        # Candidate only. Acceptance requires a direct, exact forward check.
        a, _, c = self.taps
        det, adj = _adj(self.n, self.taps)
        if not det:
            return None
        rows = []
        for v in adj:
            coeff = [sum(self.taps)*x for x in v]
            coeff[0] -= a*v[0]
            coeff[-1] -= c*v[-1]
            row = [round(F(D*x, det)) for x in coeff]
            if Q*sum(map(abs, row))+D > LIMIT:
                return None
            rows.append(row)
        trial = np.ascontiguousarray(np.array(rows, np.int64).T)
        trial.flags.writeable = False
        return trial

    def _codes(self, y):
        if np.ma.isMaskedArray(y):
            raise ValueError("masked values are not codes")
        v = np.asarray(y)
        if (v.ndim < 1 or v.shape[-1] != self.n or v.dtype.kind not in "iu"
                or np.any(v < 0) or np.any(v > Q)):
            raise ValueError("expected integer codes on the last axis")
        return v.astype(np.int64, copy=False)

    def feasible(self, y):
        """Exact for the specified nominal (possibly inflated-error) polytope."""
        values = self._codes(y)
        rows = values.reshape(-1, self.n)
        good = np.zeros(len(rows), dtype=bool)
        if self.trial is not None:
            z = np.clip((rows@self.trial+D//2)//D, 0, Q)
            z = np.concatenate((rows[:, :1], z, rows[:, -1:]), axis=1)
            a, b, c = self.taps
            res = a*z[:, :-2]+b*z[:, 1:-1]+c*z[:, 2:]-(a+b+c)*rows
            limit = min(LIMIT, int(self.error*(a+b+c)))
            good = (abs(res) <= limit).all(axis=1)
        for i in np.flatnonzero(~good):
            good[i] = ExactLine(rows[i], self.error, self.taps).feasible
        return good.reshape(values.shape[:-1])

    def outer(self, y):
        """Local bounds only. Caller must establish nonemptiness separately."""
        a = self._codes(y)
        raw = a@self.kernel
        shape = (*raw.shape[:-1], self.kernel.shape[1]//self.count, self.count)
        lo = (raw+self.lo).reshape(shape).max(axis=-1)
        hi = (raw+self.hi).reshape(shape).min(axis=-1)
        result, offset = {}, 0
        for k in self.widths:
            size = self.n-k+1
            s = slice(offset, offset+size)
            lower = np.maximum(0, lo[..., s])
            upper_ = np.minimum(k*D*Q, hi[..., s])
            if k > 1:
                for j in (0, 1):
                    sums = np.lib.stride_tricks.sliding_window_view(single[..., j], k, axis=-1)
                    if j == 0:
                        lower = np.maximum(lower, sums.sum(axis=-1))
                    else:
                        upper_ = np.minimum(upper_, sums.sum(axis=-1))
            pair = np.stack((lower, upper_), axis=-1)
            if k == 1:
                # Only used on valid inputs. Clipping prevents overflow even if
                # the caller bypasses feasibility checks on inconsistent rows.
                single = np.clip(pair, 0, D*Q)
            result[k] = pair.astype(np.float64)/(D*Q)
            offset += size
        return result

    def bounds(self, y):
        """Checked batch. Returns width -> [..., n-width+1, (lower, upper)]."""
        a = self._codes(y)
        if not self.feasible(a).all():
            raise ValueError("empty feasible set in at least one row")
        return self.outer(a)
