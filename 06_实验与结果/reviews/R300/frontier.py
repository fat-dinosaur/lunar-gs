"""Exact event sweeps on stored binary64 arrays. Scores here are oracle diagnostics."""
from fractions import Fraction
from itertools import groupby
from math import fsum

import numpy as np

from audit import allowed, bad, cases, crop, error, merge, save
from replay import D, SUITES, peak

COST = 1 << 96
PX = 1 << 60


def integer(x, scale):
    a, b = float(x).as_integer_ratio()
    assert scale % b == 0
    return a*(scale//b)


def exact_errors(y, d):
    return [abs(integer(a, PX) - integer(b, PX)) for a, b in zip(y, d, strict=True)]


def closest(x, mask):
    return D[np.where(mask, abs(D-x["y"][:, None]), np.inf).argmin(1)]


def metrics(before, after, target):
    """Minimum point budget. Use new labels only where they improve oracle error."""
    benefit = [max(a-b, 0) for a, b in zip(before, after, strict=True)]
    recover = [a > PX >= b for a, b in zip(before, after, strict=True)]
    need = sum(a > PX for a in before) - sum(a > PX for a in target)
    excess = sum(before)-sum(target)
    assert need > 0 and excess > 0 and need <= sum(recover)
    order = sorted(range(len(before)), key=benefit.__getitem__, reverse=True)
    mandatory = [k for k in order if recover[k]][:need]
    used = set(mandatory)
    joint = mandatory + [k for k in order if k not in used]

    def first(indices, min_count):
        residual = excess
        for k, i in enumerate(indices, 1):
            residual -= benefit[i]
            if residual <= 0 and k >= min_count:
                return k
        raise ValueError("target unreachable")

    return dict(k_bad=need, k_mae=first(order, 0), k_both=first(joint, need),
                px_at_k_bad=(sum(before)-sum(benefit[j] for j in mandatory))/PX/len(before))


def events(x, policy, start):
    """Cost threshold, is strict, ray, attainable error after the event."""
    perturbed = policy == "tables"
    far = policy in ("far", "base")
    fee = integer(.003, COST) if policy in ("fee", "base") else 0
    d = [integer(v, PX) for v in D]
    for i, (a, b) in enumerate(zip(x["joint"], x["side"], strict=True)):
        q, h = integer(a.min(), COST), a.argmin()
        t = integer(x["y"][i], PX)
        for j, candidate in enumerate(d):
            e = abs(candidate-t)
            if j == h or (far and j > h) or e >= start[i]:
                continue
            gap, strict = integer(b[j], COST) + fee - q, True
            if perturbed:
                seed_gap = integer(a[j], COST)-q
                if seed_gap <= gap:
                    gap, strict = seed_gap, j > h
            assert gap > 0
            yield gap, strict, i, e


def threshold(x, policy, start, target):
    """Sweep all changes, grouping duplicate costs. Closed events are applied first."""
    values = start.copy()
    n = len(values)
    count, total = sum(v > PX for v in values), sum(values)
    goal_bad, goal_sum = sum(v > PX for v in target), sum(target)
    assert count > goal_bad and total > goal_sum
    found = set()
    denom = COST*(2 if policy == "tables" else 1)
    for (gap, strict), group in groupby(sorted(events(x, policy, start)), key=lambda row: row[:2]):
        old_count, old_total = count, total
        for _, _, i, e in group:
            if e < values[i]:
                total += e-values[i]
                count -= int(e <= PX < values[i])
                values[i] = e
        for tag, meets in (("bad", count <= goal_bad), ("mae", total <= goal_sum)):
            if meets and tag not in found:
                found.add(tag)
                f = Fraction(gap, denom)
                yield dict(family=policy, goal=tag, threshold=float(f), exact=str(f),
                           relation="gt" if strict else "ge", before_bad=old_count, after_bad=count,
                           before_px=old_total/PX/n, after_px=total/PX/n)
        if len(found) == 2:
            break
    assert len(found) == 2, (policy, found)


def radii(start, target):
    """Arbitrary continuous readout within rho of any admitted grid label."""
    goal = sum(e > PX for e in target)
    ranked = sorted(start, reverse=True)
    bad_radius = ranked[goal]-PX
    total = 0
    for k, e in enumerate(ranked, 1):
        total += e
        value = Fraction(total-sum(target), k)
        if k == len(start) or value >= ranked[k]:
            assert 0 < value <= e
            mae_radius = value
            break
    for tag, gap in (("bad", bad_radius), ("mae", mae_radius)):
        f = Fraction(gap, PX)
        assert tag != "mae" or sum(max(0, v-gap) for v in start) == sum(target)
        yield dict(goal=tag, radius_px=float(f), exact=str(f))


def continuous(x):
    """Linear interpolation of the cheaper eye, even when the minimizing eye switches."""
    d = [integer(v, PX) for v in D]
    for i, row in enumerate(x["side"]):
        q = integer(x["joint"][i].min(), COST)
        y = integer(x["y"][i], PX)
        loss = abs(integer(x["none"][i], PX)-y)
        attained = True
        g = [integer(v, COST)-q for v in row]
        for k in range(len(d)-1):
            a, b = g[k], g[k+1]
            if min(a, b) >= 0:
                continue
            lo, hi = d[k], d[k+1]
            if max(a, b) >= 0:
                zero = Fraction(a*hi-b*lo, a-b)
                if a >= 0:
                    lo = zero
                else:
                    hi = zero
            best = min(max(lo, y), hi)
            ok = (best > lo or a < 0) and (best < hi or b < 0)
            distance = abs(best-y)
            if distance < loss or (distance == loss and ok):
                loss, attained = distance, ok
        yield Fraction(loss, PX), attained


def readout(x, mask, start, target):
    y = x["y"]
    lo = np.where(mask, D, np.inf).min(1)
    hi = np.where(mask, D, -np.inf).max(1)
    linear = list(continuous(x))
    segments = [v for v, _ in linear]
    hull = exact_errors(y, y.clip(lo, hi))
    assert all(h <= e and Fraction(e-PX//2, PX) <= a <= Fraction(e, PX)
               for h, a, e in zip(hull, segments, start, strict=True))
    options = dict(zero=start, reverse=target, radius025=[max(0, v-PX//4) for v in start],
                   radius050=[max(0, v-PX//2) for v in start], hull=hull)
    for name, errors in options.items():
        yield dict(model=name, bad=sum(e > PX for e in errors), inf_px=sum(errors)/PX/len(y),
                   at_one=sum(e == PX for e in errors), open_min=0,
                   bad_plus_tol=sum(e > PX+PX//10**12 for e in errors),
                   bad_minus_tol=sum(e >= PX-PX//10**12 for e in errors))
    yield dict(model="linear", bad=sum(v > 1 or (v == 1 and not ok) for v, ok in linear),
               inf_px=fsum(segments)/len(y), at_one=sum(v == 1 for v in segments),
               open_min=sum(not ok for _, ok in linear),
               bad_plus_tol=sum(v > 1+Fraction(1, 10**12) for v in segments),
               bad_minus_tol=sum(v > 1-Fraction(1, 10**12) for v in segments))


def main():
    budgets, thresholds, outputs, radii_rows = [], [], [], []
    for suite in SUITES:
        full = merge(list(cases(suite)))
        x = crop(full, full["views"] == 1)
        target = exact_errors(x["y"], x["reverse"])
        nearest = exact_errors(x["y"], closest(x, allowed(x, "open")))
        for family in ("zero", "far", "fee", "base", "tables"):
            mask = allowed(x, "zero" if family == "tables" else family)
            start = exact_errors(x["y"], closest(x, mask))
            assert sum(e > PX for e in start) == bad(error(x, mask))
            thresholds.extend(dict(suite=suite, **r) for r in threshold(x, family, start, target))
            if family != "tables":
                for label, alt in (("grid", nearest), ("reverse", target)):
                    result = metrics(start, alt, target)
                    budgets.append(dict(suite=suite, family=family, permit=label, **result))
            if family == "zero":
                outputs.extend(dict(suite=suite, **r) for r in readout(x, mask, start, target))
                radii_rows.extend(dict(suite=suite, **r) for r in radii(start, target))
    save("budgets.csv", budgets)
    save("thresholds.csv", thresholds)
    save("readout.csv", outputs)
    save("radii.csv", radii_rows)
    peak()


if __name__ == "__main__":
    main()
