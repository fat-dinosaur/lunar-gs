"""R013: exact thresholds and descriptive calculations. No experimental data access."""
from csv import writer
from fractions import Fraction as Q
from functools import lru_cache
from io import StringIO
from itertools import product
from math import fsum, prod

import numpy as np

ALPHA = Q(1, 20)
LIMITS = {"robust": Q(1, 20), "init_mean": Q(1, 20),
          "anchor": Q(1, 40), "slope_half": Q(1, 40)}
TERMS = ("P", "M", "F", "PM", "PF", "MF")


@lru_cache(maxsize=64)
def tails(n, p=Q(1, 2)):
    """Integer convolution, including both impossible and certain tails."""
    p = Q(p)
    if not 0 <= p <= 1 or type(n) is not int or n < 1:
        raise ValueError("invalid binomial law")
    a, b = p.numerator, p.denominator
    weights = [1]
    for _ in range(n):
        weights = [(b-a)*x+a*y for x, y in zip(weights+[0], [0]+weights)]
    sums = [0]*(n+2)
    for j in reversed(range(n+1)):
        sums[j] = sums[j+1]+weights[j]
    return tuple(Q(t, b**n) for t in sums)


def holm(wins, n=128):
    if set(wins) != set(LIMITS) or not all(type(w) is int and 0 <= w <= n for w in wins.values()):
        raise ValueError("invalid comparison family")
    exact = tails(n)
    ordered = sorted(wins, key=lambda key: (-wins[key], key))
    result, alive, adjusted = {}, True, Q(0)
    for m, name in zip((4, 3, 2, 1), ordered):
        p = exact[wins[name]]
        alive = alive and p <= ALPHA/m
        adjusted = max(adjusted, min(1, m*p))
        if alive != (adjusted <= ALPHA):
            raise ArithmeticError("step-down disagreement")
        result[name] = dict(p=float(p), adjusted_p=float(adjusted), passed=alive)
    return result


def critical():
    return tuple(next(k for k, v in enumerate(tails(128)) if v <= ALPHA/m)
                 for m in (4, 3, 2, 1))


def power(p):
    """Four equal marginal joint-success probabilities. Independence is illustrative."""
    mass = tails(128, p)
    t = tuple(mass[j] for j in critical())
    bins = (t[0], t[1]-t[0], t[2]-t[1], t[3]-t[2], 1-t[3])
    # Bin number 0 meets rank 1, 1 meets rank 2 but not rank 1, etc.
    all_ind = sum(prod(bins[j] for j in x) for x in product(range(5), repeat=4)
                  if all(j <= i for i, j in enumerate(sorted(x))))
    return (*t, max(0, 4*t[0]-3), t[3], all_ind, t[0], 1-(1-t[0])**4)


def design_table():
    out = StringIO()
    csv = writer(out, lineterminator="\n")
    csv.writerow(("assumed_pi", "Pr_ge_78", "Pr_ge_77", "Pr_ge_76", "Pr_ge_74",
                  "all_lower", "all_upper", "all_independent", "all_identical", "any_independent"))
    for pct in (50, 52, 55, 58, 60, 62, 63, 64, 65, 67, 70, 75, 80, 90):
        p = Q(pct, 100)
        csv.writerow([format(float(x), ".13g") for x in (p, *power(p))])
    return out.getvalue()


def quantile(sorted_values, prob):
    # Order statistics with linear interpolation at (n-1)*p.
    pos = (len(sorted_values)-1)*prob
    i = int(pos)
    return float(sorted_values[i]+(pos-i)*(sorted_values[min(i+1, len(sorted_values)-1)]
                                          - sorted_values[i]))


def describe(data):
    values = sorted(x for x in data if x is not None)
    if not values:
        return dict(n=0, mean=None, median=None, p90=None, maximum=None)
    return dict(n=len(values), mean=fsum(values)/len(values), median=quantile(values, .5),
                p90=quantile(values, .9), maximum=values[-1])


@lru_cache(maxsize=2)
def draws(n):
    """Same registered PCG64 stream, used as block counts instead of row re-indexing."""
    rng = np.random.Generator(np.random.PCG64(601208))
    return rng.integers(0, n, size=(20000, n))


def bootstrap(data):
    n = len(data)
    avg = fsum(data)/n if n else None
    if n < 2:
        return dict(n=n, mean=avg, low=None, high=None)
    # Process one tile of multinomial weights at a time, never resample subunits.
    values = []
    for tile in np.array_split(draws(n), 20):
        ids = tile+np.arange(len(tile))[:, None]*n
        weights = np.bincount(ids.ravel(), minlength=len(tile)*n).reshape(-1, n)
        values.extend((np.einsum("ij,j->i", weights, np.asarray(data, dtype=float))/n).tolist())
    values.sort()
    return dict(n=n, mean=avg, low=quantile(values, .025), high=quantile(values, .975))


if __name__ == "__main__":
    from pathlib import Path
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true", help="rebuild the hypothetical power table")
    args = cli.parse_args()
    path = Path(__file__).with_name("power.csv")
    if args.write:
        path.write_text(design_table(), encoding="utf8", newline="\n")
    if path.read_text(encoding="utf8") != design_table():
        raise ValueError("power table differs")
    for j, k in enumerate(critical(), 1):
        print("rank", j, "k", k, "tail", float(tails(128)[k]), "previous", float(tails(128)[k-1]))
