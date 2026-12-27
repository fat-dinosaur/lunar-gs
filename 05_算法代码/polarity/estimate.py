"""R200 inversion only. Input is two vectors of log normalized positive box signals."""
import numpy as np
from itertools import combinations

DX = .5
X = np.arange(-16, 17)*DX
SCALE = 10**10
TRIPLES = np.array(list(combinations(range(len(X)), 3)), dtype=int)
I, J, K = TRIPLES.T
W = np.column_stack((K-J, I-K, J-I))
METHODS = ("plus", "minus", "polar", "pool", "balance", "pairs", "constant", "affine",
           "affine_flow", "ssd_plus", "ssd_minus", "ssd")


def design(first):
    g = first[2:]-first[:-2]  # 2*DX = 1 m
    gate = max(.002, .25*max(abs(g)))
    p, n = [np.flatnonzero(s*g >= gate) for s in (1, -1)]
    return g, p, n


def weights(g, p, n):
    """Influence vectors on the original interval, zeros outside the selected sets."""
    w = {}
    selected = np.sort(np.r_[p, n])
    def place(ids, u):
        a = np.zeros_like(g)
        a[ids] = u
        return a
    for name, ids in zip(("plus", "minus", "pool"), (p, n, selected)):
        if len(ids) >= 2:
            w[name] = place(ids, g[ids]/(g[ids] @ g[ids]))
    count = min(len(p), len(n))
    if count >= 2:
        u, v = w["plus"], w["minus"]
        w["polar"] = (u+v)/2
        beta = -v.sum()/(u.sum()-v.sum())
        w["balance"] = beta*u + (1-beta)*v
        a, b = [z[np.argsort(-abs(g[z]), kind="stable")[:count]] for z in (p, n)]
        coefficient = 1/(count*(g[a]-g[b]))
        w["pairs"] = place(a, coefficient)-place(b, coefficient)
    if len(selected):
        x, f = X[selected]/8., g[selected]
        columns = np.column_stack((np.ones_like(x), x, x*f))
        for size, name in enumerate(("constant", "affine", "affine_flow"), 1):
            basis = columns[:, :size]
            q, r = np.linalg.qr(basis, mode="reduced")
            if len(f) <= size or np.linalg.matrix_rank(r) != size:
                continue
            z = f-q@(q.T@f)
            if np.linalg.norm(z) > 1e-9*np.linalg.norm(f):
                # Re-orthogonalize for high condition numbers.
                z -= q@(q.T@z)
                w[name] = place(selected, z/(z@f))
    return w


def estimate(first, second):
    a, b = np.asarray(first, float), np.asarray(second, float)
    if a.shape != (35,) or b.shape != (35,) or not np.all(np.isfinite([a, b])):
        raise ValueError("expected two finite 35-sample log traces")
    g, p, n = design(a)
    coef = weights(g, p, n)
    y = (a-b)[1:-1]
    result = {name: float(w@y) for name, w in coef.items()}
    shifts = np.arange(-250, 251)*.001
    trial = np.interp(X[:, None]-shifts, np.arange(-17, 18)*DX, a)
    loss = (trial-b[1:-1, None])**2
    for label, ids in (("ssd_plus", p), ("ssd_minus", n)):
        if len(ids) >= 2:
            result[label] = float(shifts[np.argmin(loss[ids].sum(axis=0))])
    if min(len(p), len(n)) >= 2:
        result["ssd"] = .5*(result["ssd_plus"]+result["ssd_minus"])
    return dict(samples=[len(p), len(n)], methods={m: result.get(m) for m in METHODS},
                gain={k: float(abs(v).sum()) for k, v in coef.items()},
                leakage={k: float(v.sum()) for k, v in coef.items()})


def triple(z):
    return np.sum(W*z[TRIPLES], axis=1)


def half(y, g, h, low, high):
    """Eliminate the affine term exactly on integer inputs. Round quotient outwards."""
    a, b = triple(y), triple(g)
    r = np.sum(abs(W)*h[TRIPLES], axis=1)
    ok = b != 0
    if np.any(abs(a[~ok]) > r[~ok]):
        return None
    if ok.any():
        s = a[ok]*np.sign(b[ok])
        den = abs(b[ok])
        # Inputs are checked small enough for exact int64 and binary64 conversion.
        lo = float(np.max((s-r[ok])/den))
        hi = float(np.min((s+r[ok])/den))
        low = max(low, float(np.nextafter(lo, -np.inf)))
        high = min(high, float(np.nextafter(hi, np.inf)))
    return (low, high) if low <= high else None


def merge(parts):
    ans = []
    for a, b in sorted(pair for pair in parts if pair is not None):
        if ans and a <= ans[-1][1]:
            ans[-1] = (ans[-1][0], max(ans[-1][1], b))
        else:
            ans.append((a, b))
    return ans


def outer(first, second, *, regime, pointing_m=0.):
    """Conditional outer union for the centre. Empty means incompatible, not a sign."""
    data = np.asarray([first, second], float)
    if data.shape != (2, 35) or not np.all(np.isfinite(data)) or np.max(abs(data)) > 100:
        raise ValueError("unsupported log signals")
    if regime not in ("C", "V") or not 0 <= pointing_m <= 1:
        raise ValueError("regime C or V, bounded additive centre drift")
    a, b = np.rint(data*SCALE).astype(np.int64)
    # K*dx^2/8 + affine pre-box variation + allowance. Extra 4 units for rounding.
    h = np.full(len(X), 73750000+4, dtype=np.int64)
    if regime == "V":
        h += 320000000 + 32000000*abs(np.arange(-16, 17))
    y = (a-b)[1:-1]
    lower = half(y, 2*(a[2:]-a[1:-1]), h, -.25, 0.)
    upper = half(y, 2*(a[1:-1]-a[:-2]), h, 0., .25)
    bounds = merge([lower, upper])
    if pointing_m:
        pad = np.nextafter(float(pointing_m), np.inf)
        bounds = merge([(float(np.nextafter(l-pad, -np.inf)), float(np.nextafter(r+pad, np.inf)))
                        for l, r in bounds])
    status = ("conflict" if not bounds else "positive" if bounds[0][0] > 0 else
              "negative" if bounds[-1][1] < 0 else "abstain")
    return {"intervals_m": bounds, "status": status}
