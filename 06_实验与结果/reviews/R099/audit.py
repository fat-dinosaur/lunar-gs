"""R099 diagnostic. Backward moment recurrence and generating-function ODE.
All floating computations here are cross-checks, not interval certificates.
"""
import csv
import json
from pathlib import Path

from mpmath import mp

TABLE = Path(__file__).resolve().parents[3] / "01_基础知识/sampling_manuscript/weights.csv"
FIELDS = ("cost", "cost_minus_log", "kappa", "first", "scaled_remainder")


def moment(k, q):
    return mp.beta(k + 1, mp.mpf("0.5")) * mp.hyp2f1(
        mp.mpf("0.5"), k + 1, k + mp.mpf("1.5"), q*q)


def shifted_moments(n, q):
    # M_k has no pole factor (1+qx)^(-1), C_k below does.
    extra = int(mp.ceil((mp.dps + 4) * mp.log(10) / (-mp.log(q))))
    top = n + extra
    cur, nxt = moment(top, q), moment(top + 1, q)
    C = [mp.mpf(0)]*n
    val = mp.mpf(0)
    for k in range(top, 0, -1):
        prev = ((k + mp.mpf("0.5"))*(1 + q*q)*cur - (k+1)*q*q*nxt)/k
        nxt, cur = cur, prev
        val = prev - q*val
        if k <= n:
            C[k-1] = val
    assert abs(cur - 2*mp.atanh(q)/q) < mp.mpf("1e-45")
    return C


def differential_coefficients(n, q):
    # D=(1-z)^(-1/2)(1-q^2 z)^(-1/2)(1-qz)(1+qz)^2.
    # P D' = Q D. Build both polynomials by logarithmic differentiation.
    P, Q = [mp.mpf(1)], []
    for r, e in zip((1, q*q, q, -q), (mp.mpf("-0.5"), mp.mpf("-0.5"), 1, 2)):
        Q = [a - r*(b + e*c) for a, b, c in zip(Q+[0], [0]+Q, P)]
        P = [a - r*b for a, b in zip(P+[0], [0]+P)]
    D = [mp.mpf(1)]
    for k in range(1, n+1):
        D.append(mp.fsum((Q[j-1] - P[j]*(k-j))*D[k-j]
                         for j in range(1, min(4,k)+1))/k)
    return D


def recalculate(rows, dps):
    mp.dps = dps
    result = {}
    for band in sorted(set(row["B_over_pi"] for row in rows)):
        h = mp.cos(mp.pi*mp.mpf(band)/2)
        q, L = (1-h)/(1+h), 1-h*h
        group = {int(r["R"]): r for r in rows if r["B_over_pi"] == band}
        n = max(group)
        C = shifted_moments(n, q)
        D = differential_coefficients(n, q)
        kappa = mp.euler - mp.log(h)
        alpha = (1 - 2*h + 3*h*h)/(4*h)
        beta = (3 - 8*h + 9*h*h - 6*h**3)/(24*h)
        total = mp.mpf(0)
        for k in range(n):
            term = C[0]*(2*q/L) if k == 0 else C[k]*(D[k+1] + (k == 1)*q*q)
            total += term
            R = k + 1
            if R not in group:
                continue
            raw = total - mp.log(R)
            rem = R*R*(raw - kappa - alpha/R)
            values = (total, raw, kappa, alpha, rem)
            result[band, R] = (values, beta, term)
    return result


def run():
    with TABLE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    low = recalculate(rows, 58)
    high = recalculate(rows, 83)
    assert len(rows) == len(high) == 39
    margin, width, delta = mp.inf, mp.mpf(0), mp.mpf(0)
    last = []
    for row in rows:
        key = row["B_over_pi"], int(row["R"])
        values, beta, term = high[key]
        for name, val, other in zip(FIELDS, values, low[key][0]):
            lo, hi = (mp.mpf(row[name + s]) for s in ("_lo", "_hi"))
            assert lo < val < hi, (key, name)
            margin = min(margin, val-lo, hi-val)
            width = max(width, hi-lo)
            delta = max(delta, abs(val-other))
        if key[1] == 4096:
            last.append({"B/pi": key[0], "beta": mp.nstr(beta, 24),
                         "scaled_remainder": mp.nstr(values[-1], 24),
                         "gap": mp.nstr(values[-1]-beta, 12)})
    return {"mode": "diagnostic only", "precisions": [58, 83],
            "checked": len(rows)*len(FIELDS),
            "max_width": mp.nstr(width, 10), "min_margin": mp.nstr(margin, 12),
            "max_precision_change": mp.nstr(delta, 8), "at_R_4096": last}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
