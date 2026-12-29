"""R238. Exact finite window checks. Python 3.12, standard library only."""

import argparse
import json
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path


def vec(*values):
    return tuple(map(F, values))


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), F(0))


def sq(x):
    return dot(x, x)


def scale(x, s):
    return tuple(a * s for a in x)


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def sub(x, y):
    return add(x, scale(y, -1))


def combine(cols, weights):
    return tuple(dot(row, weights) for row in zip(*cols, strict=True))


# Separate projection route for predictions. Zero vectors are skipped.
def orth(cols):
    basis = []
    for v in cols:
        for q in basis:
            v = sub(v, scale(q, dot(q, v) / sq(q)))
        if sq(v):
            basis.append(v)
    return basis


def proj(cols, x):
    result = scale(x, 0)
    for q in orth(cols):
        result = add(result, scale(q, dot(q, x) / sq(q)))
    return result


def weight(J, B, c, penalty=F(0)):
    """Read the coefficient of every observation by rational row reduction.

    Reduce [A' A + diag(0, penalty) | A'] with A = [J B].
    Test the target row against the row space instead of picking a gauge.
    A penalty is used only on a single unit-length appearance column.
    """
    cols = J + B
    n = len(cols)
    rows = []
    for i, a in enumerate(cols):
        row = [dot(a, b) for b in cols]
        if i >= len(J):
            row[i] += penalty
        rows.append(row + list(a))
    residual = list(c) + [F(0)] * len(B)
    w = scale(cols[0], 0)
    r = 0
    for i in range(n):
        k = next((j for j in range(r, n) if rows[j][i]), None)
        if k is None:
            continue
        rows[k], rows[r] = rows[r], rows[k]
        row = scale(rows[r], 1 / rows[r][i])
        for j in range(r + 1, n):
            rows[j] = sub(rows[j], scale(row, rows[j][i]))
        w = add(w, scale(row[n:], residual[i]))
        residual = sub(residual, scale(row[:n], residual[i]))
        r += 1
    return None if any(residual) else w


HALF = F(1, 2)
SIG2 = HALF**2


def scalar(j, b, theta=F(1)):
    """Enumerate all four white sign noises, using distinct direct fits."""
    e = vec(1, 0)
    p, q = scale(e, j[0]), vec(0, j[1])
    d, s = sq(p), sq(q)
    w0 = weight([j], [], vec(1))
    w1 = weight([j], [e], vec(1))
    assert w0 == scale(j, 1 / (s + d))
    if not s:
        assert w1 is None
        return {"full": "unidentifiable"}
    assert w1 == scale(q, 1 / s)
    beta0, beta1 = dot(w0, b), dot(w1, b)
    tau2 = SIG2 * d / (s * (s + d))
    assert tau2 == SIG2 * sq(sub(w1, w0))
    mean = add(scale(j, theta), b)
    noise = list(product((-HALF, HALF), repeat=2))
    sweep = {1 - (d / (s + d))**k: k for k in range(4)}
    alphas = sorted(set(sweep) | {F(1), F(8, 9)})
    results = {}
    for alpha in alphas:
        if not alpha:
            w = w0
        else:
            lam = (1 - alpha) * s / (alpha * (s + d))
            w = weight([j], [e], vec(1), lam)
        assert w == add(w0, scale(sub(w1, w0), alpha))
        errors = []
        for eps in noise:
            y = add(mean, eps)
            estimate = dot(w, y)
            if alpha in sweep:
                x = dot(w0, y)
                for _ in range(sweep[alpha]):
                    appearance = dot(e, sub(y, scale(j, x)))
                    x = dot(j, sub(y, scale(e, appearance))) / sq(j)
                assert x == estimate
            errors.append(estimate - theta)
        bias, risk = sum(errors) / 4, sq(errors) / 4
        var = risk - bias**2
        assert bias == beta0 + alpha * (beta1 - beta0)
        assert var == SIG2 / (s + d) + alpha**2 * tau2
        results[str(alpha)] = {"bias": bias, "variance": var, "mse": risk}
    diff = results["1"]["mse"] - results["0"]["mse"]
    assert diff == beta1**2 - beta0**2 + tau2
    return results


def risk_examples():
    j = vec(1, 1)
    inside, outside = vec(2, 0), vec(1, -1)
    assert add(scale(j, 0), inside) == add(j, outside)
    a, b = scalar(j, inside, F(0)), scalar(j, outside, F(1))
    for alpha in a:
        assert a[alpha]["bias"] == b[alpha]["bias"] + 1
        assert a[alpha]["variance"] == b[alpha]["variance"]
    assert a["1"]["mse"] < a["0"]["mse"]
    assert b["1"]["mse"] > b["0"]["mse"]
    # b in span(e1), ||b|| <= 2. Every normalized estimator is (t, 1-t).
    optimum = F(1, 18)
    for k in range(-36, 37):
        t = F(k, 18)
        w = vec(t, 1 - t)
        worst = SIG2 * sq(w) + max(dot(w, scale(inside, i))**2 for i in (-1, 1))
        assert worst == F(17, 72) + F(9, 2) * (t - optimum)**2
    assert a["8/9"]["mse"] == F(17, 72)
    return {
        "inside": a, "cancelled": b, "no_bias": scalar(j, vec(0, 0)),
        "near": scalar(vec(1, F(1, 100)), inside),
        "lost": scalar(vec(1, 0), inside),
    }


def matched_fit():
    j, a, b = vec(1, 1, 0, 0), vec(1, 0, 0, 0), vec(0, 0, 1, 1)
    w0, w1 = weight([j], [], vec(1)), weight([j], [a, b], vec(1))
    ell = sub(w1, w0)
    out = {}
    for name, y in [("two_columns", vec(-1, 1, 1, 1)), ("opposite", b)]:
        g = sub(y, proj([j], y))  # both examples lie in span(j,a,b)
        total, delta = sq(g), dot(ell, y)
        by_direction = {}
        for k, m in product(range(-3, 4), repeat=2):
            if k == m == 0:
                continue
            col = add(scale(a, k), scale(b, m))
            w = weight([j], [col], vec(1))
            u = weight([col], [j], vec(1))
            residual = sub(y, add(scale(j, dot(w, y)), scale(col, dot(u, y))))
            gain = total - sq(residual)
            shift = dot(sub(w, w0), y)
            assert 0 <= gain <= total
            bound2 = gain * (1 - gain / total) * (sq(ell) - delta**2 / total)
            assert (shift - gain * delta / total)**2 == bound2  # 2D appearance
            if (k, m) in [(1, 0), (0, 1), (-2, 1), (-2, -1)]:
                by_direction[f"{k},{m}"] = {
                    "sse_gain": gain, "shift": shift,
                    "variance_over_sigma2": sq(w),
                }
        out[name] = by_direction
    a1, a2 = out["two_columns"]["1,0"], out["two_columns"]["0,1"]
    assert a1["sse_gain"] == a2["sse_gain"] == 2
    assert (a1["shift"], a2["shift"]) == (1, 0)
    plus, minus = out["opposite"]["-2,1"], out["opposite"]["-2,-1"]
    assert plus["sse_gain"] == minus["sse_gain"] == 1
    assert plus["variance_over_sigma2"] == minus["variance_over_sigma2"] == F(3, 4)
    assert plus["shift"] == -minus["shift"] == HALF
    return out


def multivariate():
    J = [vec(1, 1, 0, 0, 0), vec(0, 0, 1, 1, 0)]
    B = [vec(1, 0, 1, 0, 1), vec(1, 0, -1, 0, -1), vec(0, 0, 0, 0, 1)]
    targets = [vec(1, 0), vec(0, 1)]
    locked = [weight(J, [], c) for c in targets]
    full = [weight(J, B, c) for c in targets]
    L = [sub(w1, w0) for w1, w0 in zip(full, locked, strict=True)]
    assert len(orth(L)) == len(orth([proj(B, w) for w in locked])) == 2
    # One representative for every nonzero {-1,0,1}^3 vector up to sign.
    candidates = [combine(B, x) for x in product((-1, 0, 1), repeat=3)
                  if next((v for v in x if v), 0) == 1]
    checks = hits = 0
    for r in range(3):
        for subset in combinations(candidates, r):
            S = list(subset)
            D = [sub(v, proj(J, v)) for v in S]
            direct = [weight(J, S, c) for c in targets]
            predicted = [add(w, proj(D, l)) for w, l in zip(locked, L, strict=True)]
            assert direct == predicted
            for k in range(2):
                assert sq(L[k]) == sq(sub(direct[k], locked[k])) + sq(sub(full[k], direct[k]))
            checks += 1
            if direct == full:
                assert r == 2
                hits += 1
    assert hits
    # Rank loss for absolute heights, but the difference remains observable.
    K, A = [vec(1, 0, 1), vec(0, 1, -1)], [vec(1, 1, 0), vec(0, 0, 1)]
    assert all(weight(K, A, c) is None for c in targets)
    c = vec(1, -1)
    assert weight(K, A, c) == weight(K, A[1:], c) == vec(1, -1, 0)
    return {
        "locked": locked, "full": full, "min_dimension": len(orth(L)),
        "subsets": checks, "full_matches": hits,
        "difference_locked": weight(K, [], c), "difference_full": weight(K, A, c),
    }


def intervals():
    # A third pixel carries residual only. Profile residual at x is
    # (y2 - x)^2 + y3^2, attained by appearance y1-x in the first pixel.
    rho = F(5, 4)
    out = {}
    for y1 in (7, 6, 4):
        y = vec(y1, 2, F(3, 4))
        j, a = vec(1, 1, 0), vec(1, 0, 0)
        x0, x1 = [dot(weight([j], B, vec(1)), y) for B in ([], [a])]
        r = F(1)
        ends = (x1 - r, x1 + r)
        for t in ends:
            assert sq(sub(sub(y, scale(j, t)), scale(a, y1 - t))) == rho**2
        gain = min((t - x0)**2 - (t - x1)**2 for t in ends)
        keep = min(t**2 - (t - ends[0])**2 for t in ends)
        assert gain == abs(x1 - x0) * (abs(x1 - x0) - 2 * r)
        assert keep == ends[0]**2 == 1
        out[str(y1)] = {"locked": x0, "full": x1, "ends": ends,
                        "worst_gain_over_lock": gain, "safe_gain_over_zero": keep}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="regenerate summary.json")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain exact checks")
    results = {"risk": risk_examples(), "equal_fit": matched_fit(),
               "targets": multivariate(), "bounded": intervals()}
    output = json.dumps(results, ensure_ascii=False, indent=2, default=str) + "\n"
    path = Path(__file__).with_name("summary.json")
    if args.write:
        path.write_text(output, encoding="utf-8", newline="\n")
    elif path.read_text(encoding="utf-8") != output:
        raise ValueError("summary.json disagrees with exact computation")
    print("R238 exact checks passed", results["targets"]["subsets"], "restricted designs")


if __name__ == "__main__":
    main()
