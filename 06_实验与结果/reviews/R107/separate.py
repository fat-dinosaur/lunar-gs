"""Verify whole-row witnesses against every exact integer-bin pair in both directions."""
import numpy as np

N = 33
E = 128*np.arange(N+1, dtype=np.int64)-64
I, J = np.triu_indices(N+1, 1)
Q = 4096


def weights(lo, hi):
    def sums(v):
        p = np.r_[np.int64(0), v.cumsum(dtype=np.int64)]
        return p[J]-p[I]
    return sums(hi), sums(Q-lo)


def screens(low, high):
    """Precompute the nontrivial pairs. No restriction to dyadic box lengths."""
    A, B = [weights(l, h) for l, h in zip(low, high)]
    for a, b in ((A, B), (B, A)):
        cap = np.minimum(9*a[0][:, None]+7*b[1], 9*a[1][:, None]+7*b[0])
        # e >= min(M*source_length, target_length) always covers the intersection.
        i, j = np.nonzero(cap < Q*np.minimum(9*(J-I)[:, None], 7*(J-I)))
        yield I[i], J[i], I[j], J[j], cap[i, j]


def mapped(p, q):
    """F(E) as a rational in units 1/128 m, from the exact affine pieces."""
    a = np.searchsorted(p, E, side="right")-1
    b = a+1
    if a.min() < 0 or b.max() >= len(p):
        raise ValueError("incomplete boxes")
    den = p[b]-p[a]
    return q[a]*den+(E-p[a])*(q[b]-q[a]), den


def permitted(h64, offsets, pairs):
    if abs(h64).max() > 256 or abs(np.diff(h64)).max() > 16:
        return False
    x = 128*np.arange(-8, 41, dtype=np.int64)
    p, q = x-h64+offsets[0], x+h64+offsets[1]
    for (src, dst), (i, j, k, l, cap) in zip(((p, q), (q, p)), pairs, strict=True):
        num, den = mapped(src, dst)
        left = np.maximum(num[i], E[k]*den[i])
        right = np.minimum(num[j], E[l]*den[j])
        width = right*den[i]-left*den[j]
        if np.any(7*Q*width > cap*128*den[i]*den[j]):
            return False
    return True


def separate(low, high, h64, offsets):
    """0341 row 14. Test a candidate, do not represent it as a same-code witness."""
    from fractions import Fraction as F
    from transfer import need, W, H, DELTA, transfer

    pairs = list(screens(low, high))
    need(permitted(h64, offsets, pairs), "base overlap failed")
    other = h64.copy()
    other[8+15:8+17] = (111, 95)
    need(permitted(other, offsets, pairs), "candidate failed an original overlap")
    x = 128*np.arange(-8, 41)
    p, q = x-other+offsets[0], x+other+offsets[1]

    def at(src, dst, i):
        a, b = mapped(src, dst)
        return F(int(a[i]), 128*int(b[i]))
    value = at(p, q, 15)
    past, before = at(p, q, 16), at(q, p, 16)
    need(past <= F(35, 2) and before >= F(27, 2), "outside tail boxes")
    a = F(Q-int(high[0, 15]), Q)-F(9*(Q-int(low[1, 17])), 7*Q)
    b = F(int(low[1, 16]), Q)-F(9*int(high[0, 14]), 7*Q)
    cap = F(33, 2)-b-F(7, 9)*a
    need(min(a, b) > 0 and value > cap, "independent separation")
    seed = np.full((1, N), H+DELTA, dtype=np.int64)
    it = [F(int(transfer(low[:, None], high[:, None], seed, t).u[0, 15]), W) for t in (1, 2)]
    need(it[1] < value <= it[0], "iteration separation")
    return dict(case="0341", row=14, pair_count=2*len(I)**2, original=h64.tolist(),
                candidate=other.tolist(), shifts_128=offsets, alpha=a, beta=b, F14_5=value,
                F15_5=past, inverse15_5=before, conditional_cap=cap, upper_rounds=it)
