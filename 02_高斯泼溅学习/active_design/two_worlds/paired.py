"""Synthetic optimal coverage diagnostic. No call to a release or scoring program."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import beta, binom

from geometry import N, plane, gram, rms, inner, noise_sd, losses, distance, tone, crater

HERE = Path(__file__).resolve().parent
SAMPLES = 4096
MM = .001
TAU = 1e-10
FLOOR = 1e-8
# Twenty optima: two binomial score tails, two false-count tails and one
# fixed-cut lower confidence endpoint each. Plus one shared-action lower endpoint.
TAIL = .05/101


def lower(k, n):
    return float(beta.ppf(TAIL, k, n-k+1)) if k else 0.


def upper(k, n):
    return float(beta.ppf(1.-TAIL, k+1, n-k)) if k < n else 1.


def winning(z, pos, neg):
    return (np.where(pos & (~neg | (z > 0)), z, -np.inf),
            np.where(neg & (~pos | (z < 0)), -z, -np.inf))


def frontier(right, wrong, alpha, q):
    """At most one eligible winner per Y. Invert at the fixed unknown optimum."""
    n = len(right)
    f = np.sort(wrong[np.isfinite(wrong)])[::-1]
    def count(allowed):
        # For a continuous score, no tie at a finite ordered false winner.
        cut = f[allowed] if allowed < len(f) else -np.inf
        return int((right > cut).sum())

    lo, hi = (int(x) for x in binom.ppf([TAIL, 1-TAIL], n, alpha))
    # At least lo false wins at the population cut implies cutoff <= f[lo-1].
    # If all population winners are used, the same lower bound holds.
    nr_low = int((right > f[lo-1]).sum()) if 0 < lo <= len(f) else (
        count(len(f)) if lo > len(f) else 0)
    nr_high = count(hi)
    quant = -ndtri(alpha)-q
    fixed = int((right >= quant).sum())
    return dict(empirical=count(int(alpha*n))/n, low=lower(nr_low, n),
                high=upper(nr_high, n), fixed_rule_count=fixed,
                fixed_rule_lower=lower(fixed, n), false_order_limits=[lo, hi],
                pure_test_cap=float(ndtr(ndtri(alpha)+2*q)))


def perturbed(x, seed):
    rng = np.random.default_rng(seed)
    sd = noise_sd()
    for _ in range(SAMPLES):
        white = rng.standard_normal((N, N))
        yield x+np.fft.ifft2(np.fft.fft2(white)*sd).real


def signs(mm, seed):
    u = tone()
    x = u*(mm*MM/rms(u))
    a = rms(x)
    align = gram(x)/a
    q = distance(x)
    score = np.fft.ifft2(np.fft.fft2(x)/noise_sd()**2).real/q
    records = []
    for y in perturbed(x, seed):
        b = plane(y)
        t = inner(b, align)
        ok = []
        for sign in (1, -1):
            base = losses(b, sign*x, sign*align)
            feasible = (a-sign*t >= MM-TAU) and (base[:2] > FLOOR).all()
            ok.extend([feasible, feasible and (base[2:] > FLOOR).all()])
        records.append((inner(score, y), *ok))
    data = np.array(records)
    result = dict(a_mm=mm, seed=seed, q=q)
    for name, j in (("two", 1), ("six", 2)):
        pos = data[:, j].astype(bool)
        neg = data[:, j+2].astype(bool)
        right, wrong = winning(data[:, 0], pos, neg)
        result[name] = dict(possible=int(pos.sum()), overlap=int((pos & neg).sum()),
                            wins=int(np.isfinite(right).sum()), errors=int(np.isfinite(wrong).sum()),
                            bounds={str(a0): frontier(right, wrong, a0, q) for a0 in (.05, .0125)})
    return result


def common(seed):
    f = crater()
    x0, x1, mid = 3.9995*f, 4.0005*f, 4*f
    a = rms(f)
    align = gram(f)/a
    d = distance(x1-x0)
    trial = np.array([losses(mid, x, align) for x in (x0, x1)])
    def gates(b):
        r = inner(align, b)
        lb = min(abs(r-h*a)-abs((4-h)*a) for h in (3.9995, 4.0005))
        signed = 4*a-r
        if min(signed, lb) < MM:
            return False
        base = np.array([losses(b, x, align) for x in (x0, x1)])
        return bool(((base-trial > FLOOR) & (base-trial >= .01*base)).all())

    k = sum(gates(plane(y)) for y in perturbed(x1, seed))
    tv = 2*ndtr(.5*d)-1
    return dict(seed=seed, distance=d, midpoint_A_m=4*a, difference_A_m=.001*a,
                best_equal_prior_accuracy=ndtr(.5*d), tv=tv, successes=k,
                both_lower=max(0., lower(k, SAMPLES)-tv))


def run():
    out = dict(n_per_point=SAMPLES, tail=TAIL, signs=[])
    for i, mm in enumerate((1, 10, 30, 50, 100)):
        row = signs(mm, 271010+i)
        out["signs"].append(row)
        print(mm, row["two"]["bounds"]["0.05"], flush=True)
    out["crater"] = common(271015)
    print(out["crater"], flush=True)
    return json.dumps(out, indent=2, allow_nan=False, sort_keys=True)+"\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = run()
    file = HERE/"paired.json"
    if args.write:
        with file.open("x", encoding="utf8", newline="\n") as f:
            f.write(data)
    elif json.loads(data) != json.loads(file.read_text(encoding="utf8")):
        raise RuntimeError("differs from archived numerical output")
