"""Independent endpoint and finite-support checks, plus a post-hoc spatial relaxation."""
import csv
from fractions import Fraction
from itertools import combinations

import numpy as np

from audit import allowed, bad, cases, crop, error, merge, save
from replay import CACHE, D, SUITES, peak


def table(name, suite):
    with (CACHE/name).open(encoding="ascii", newline="") as stream:
        return [r for r in csv.DictReader(stream) if r["suite"] == suite]


def finite_support(x):
    # Make one proposed support arbitrarily high, all competing proposals negligible.
    eta = 2.**-40
    tiny = 1.e-32
    extra = -.004*np.log((1-eta)*(1-tiny))
    assert extra < 1.e-13 and -.004*np.log(max(tiny, 1.e-30)) > x["joint"].max()
    q = x["joint"].min(1, keepdims=True)
    for lower in (x["side"], x["side"]+.003, x["cap"]):
        assert np.array_equal((lower < q), (lower+extra < q))
    assert x["upper"].min() >= np.exp(-.16/.06)-1.e-15


def fixed_endpoint(suite, x):
    """Direct exact reevaluation of both sides at each published discontinuity."""
    def ticks(a):
        n, d = float(a).as_integer_ratio()
        assert scale % d == 0
        return n*(scale//d)

    scale = 1 << 100
    convert = np.frompyfunc(ticks, 1, 1)
    q = convert(x["joint"].min(1, keepdims=True))
    base = convert(x["side"])-q
    joint = convert(x["joint"])-q
    h = x["none"][:, None]
    truth = convert(x["y"][:, None])
    errs = abs(convert(D)-truth)
    rev = abs(convert(x["reverse"])-truth.ravel())
    y_bad, y_total = (rev > scale).sum(), rev.sum()
    rows = table("thresholds.csv", suite)
    assert len(rows) == 10
    for row in rows:
        name = row["family"]
        gap = base + (ticks(.003) if name in ("base", "fee") else 0)
        value = Fraction(row["exact"])*scale*(2 if name == "tables" else 1)
        assert value.denominator == 1
        assert row["relation"] == "gt"
        for step, prefix in ((0, "before"), (1, "after")):
            t = value.numerator+step
            admit = gap < t
            if name in ("base", "far"):
                admit &= D < h
            if name == "tables":
                admit |= (joint < t) | ((joint == t) & (D < h))
            low = np.where(admit | (D == h), errs, 20*scale).min(1)
            count, total = (low > scale).sum(), low.sum()
            assert count == int(row[prefix+"_bad"])
            assert abs(total/scale/len(low)-float(row[prefix+"_px"])) < 1e-14
            hit = count <= y_bad if row["goal"] == "bad" else total <= y_total
            assert hit == bool(step)


def neighbors(x, source, directions):
    """Clip to the scoring crop. Use no visibility information to form the offer set."""
    h, w = 48, 68
    if source == "zero":
        offer = allowed(x, source)
    else:
        offer = D == x[source][:, None]
    origin = offer.reshape(h, w, len(D))
    pad = np.pad(origin, ((1, 1), (1, 1), (0, 0)), constant_values=False)
    shifts = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
    pair = origin.copy()
    for name in directions:
        j, i = shifts[name]
        pair |= pad[1+j:h+1+j, 1+i:w+1+i]
    return pair.reshape(-1, len(D))


def main():
    rows = []
    for suite in SUITES:
        scenes = list(cases(suite))
        x = merge(scenes)
        finite_support(x)
        one = x["views"] == 1
        fixed_endpoint(suite, crop(x, one))
        frozen = error(x, allowed(x, "zero"))[one]
        for source in ("none", "witness", "zero"):
            for count in range(5):
                for directions in combinations("UDLR", count):
                    expanded = np.concatenate([neighbors(z, source, directions) for z in scenes])
                    e = error(x, expanded)[one]
                    rows.append(dict(suite=suite, source=source, shifts="".join(directions) or "-",
                                     n=len(e), oracle_bad=bad(e), oracle_px=e.mean(),
                                     forced_saved=((frozen > 1) & (e <= 1)).sum()))
    save("spatial.csv", rows)
    peak()


if __name__ == "__main__":
    main()
