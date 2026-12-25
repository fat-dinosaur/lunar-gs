"""Synthetic long passes, disconnected edges, plateaus and applicability checks."""
from fractions import Fraction
from itertools import product

import numpy as np

from paired import combine, critical, critical_passes, paired


def fixtures():
    rows = []
    for p, n in enumerate((53, 53, 48)):
        i = np.arange(n)
        y = 1_737_000+(i*7+p) % 31-15
        a = y+(((i*17+4*p) % 13)-6)/8
        b = y+(((i*23+3*p) % 19)-9)/4
        edges = (i[:-1]+p) % (7+p) != 2
        rows.append(dict(a=a, b=b, y=y, edges=edges))
    return rows


def direct(entry, e, kind, metric):
    # Learn nothing from implementation internals: score two independent absolute
    # height arrays after perturbing the same y, then subtract their mean losses.
    def loss(v):
        if kind == "edge":
            v = np.diff(v)[entry["edges"]]
        return np.mean(abs(v) if metric == "mae" else v**2)

    truth = entry["y"]+e
    return loss(entry["b"]-truth)-loss(entry["a"]-truth)


def check_result(result, rows, u):
    errors = []
    for k, witnesses in ((0, result.argmin), (1, [np.zeros(len(r["y"])) for r in rows]),
                         (2, result.argmax)):
        for e in witnesses:
            assert max(abs(e)) <= float(u)+1e-12
        gaps = [direct(d, e, result.kind, result.metric) for d, e in zip(rows, witnesses, strict=True)]
        errors.append(abs(np.mean(gaps)-float(result.exact[k])))
    assert max(errors) < 1e-5
    return max(errors)


def critical_report(t):
    if t.nominal_exact:
        assert all(0 <= hi-lo <= 1e-6 for lo, hi in (t.tie, t.reverse))
        if t.nominal_exact > 0:
            assert t.at_tie_upper.exact[0] <= 0 and t.at_reverse_upper.exact[0] < 0
        else:
            assert t.at_tie_upper.exact[2] >= 0 and t.at_reverse_upper.exact[2] > 0
    else:
        assert t.reverse is None and t.tie == (0., 0.)
    return dict(nominal=t.nominal, tie=t.tie, reverse=t.reverse)


def long_checks():
    rows = fixtures()
    result = {}
    errors = []
    for kind in ("point", "edge"):
        entries = [({k: v for k, v in r.items() if k != "edges"} if kind == "point" else r)
                   for r in rows]
        for metric in ("mae", "mse"):
            for u in (.5, 1.):
                parts = [paired(**r, kind=kind, metric=metric, u=u) for r in entries]
                group = combine(parts)
                reverse = combine([p.reversed() for p in parts])
                assert reverse == group.reversed()
                for d, part in zip(rows, parts, strict=True):
                    for k, e in ((0, part.argmin), (2, part.argmax)):
                        errors.append(abs(direct(d, e, kind, metric)-float(part.exact[k])))
                errors.append(check_result(group, rows, u))
                pooled = sum(p.count*p.exact[1] for p in parts)/sum(group.count)
                snap = dict(counts=group.count, exact=group.exact, independent=group.independent_exact,
                            passwise=[r.exact for r in parts], pooled_nominal=pooled)
                if (kind, metric, u) == ("edge", "mae", .5):
                    snap.update(argmin=group.argmin_exact, argmax=group.argmax_exact)
                result[f"{kind}_{metric}_{u}"] = snap
        thr = critical_passes(entries, kind=kind)
        result[kind+"_critical"] = critical_report(thr)
        for strict, rng in ((False, thr.tie_exact), (True, thr.reverse_exact)):
            if rng is None:
                continue
            for above, radius in enumerate(rng):
                test = combine([paired(**r, kind=kind, u=radius) for r in entries])
                score = test.exact[0] if thr.nominal_exact > 0 else -test.exact[2]
                assert bool(above) == (score < 0 if strict else score <= 0)
        if thr.at_reverse_upper:
            errors.append(check_result(thr.at_reverse_upper, rows, thr.reverse_exact[1]))
    # Extreme fragmentation and directed order. Zero on unused vertices.
    cases = 0
    for d in rows:
        n = len(d["a"])
        i = np.arange(n-1)
        for edges in (i >= 0, (i == 0) | (i == n-2), i == n//2, i % 2 == 0):
            row = dict(d, edges=edges)
            for metric in ("mae", "mse"):
                a = paired(**row, metric=metric)
                b = paired(**{k: v[::-1] for k, v in row.items()}, metric=metric)
                assert a.exact == b.exact
                unused = ~(np.r_[False, edges] | np.r_[edges, False])
                for values, score in ((a.argmin, a.lower), (a.argmax, a.upper)):
                    assert np.all(values[unused] == 0)
                    errors.append(abs(direct(row, values, "edge", metric)-score))
                if not np.any(edges[1:] & edges[:-1]):
                    assert a.independent_exact == (a.exact[0], a.exact[2])
                cases += 1
    assert max(errors) < 1e-5
    result.update(extreme_masks=cases, replay_error_below_1e_5=True)
    return result


def counterexamples():
    z = [0, 0, 0]
    r = paired(z, [0, 1.5, 3], z)
    assert r.exact == (.5, 1.5, 1.5) and r.independent_exact == (-.5, 1.5)
    inner = paired(z, [0, .5, 1], z)
    box = []
    for e in product((-.5, .5), repeat=3):
        diff = np.diff(e)
        box.append(np.mean(abs(.5-diff)-abs(diff)))
    assert min(box) == 0 and inner.lower == -.5
    assert inner.argmin_exact == (Fraction(-1, 2), 0, Fraction(1, 2))
    point = critical([0, 10], [1, 11], [0, 0], kind="point")
    edge = critical([0, 0, 0, 10], [0, 1, 0, 11], [0]*4, edges=[True, False, True])
    for t, a, b in ((point, 1., 10.), (edge, .5, 5.)):
        assert t.tie[0] <= a <= t.tie[1] and t.reverse[0] <= b <= t.reverse[1]
    rev = critical([1, 11], [0, 10], [0, 0], kind="point")
    assert rev.tie_exact == point.tie_exact and rev.reverse_exact == point.reverse_exact
    # The linear MSE sensitivity cancels exactly on every internal vertex here.
    sq = paired([0]*53, list(range(53)), [0]*53, metric="mse")
    assert sq.exact == (Fraction(25, 26), 1, Fraction(27, 26))
    assert sq.independent_exact == (-1, 3)
    same = critical([1, 2, 3], [0, 1, 2], [0]*3)
    assert same.reverse is None
    return dict(shared_edge=dict(joint=r.exact, independent=r.independent_exact),
                interior=dict(joint=inner.exact, corner_min=min(box), argmin=inner.argmin_exact),
                plateau_point=critical_report(point), plateau_edge=critical_report(edge),
                equal_edge=critical_report(same),
                mse_ramp=dict(joint=sq.exact, independent=sq.independent_exact))


def validation():
    z = [0, 0, 0]
    tests = [
        ("no_edges", lambda: paired(z, z, z, edges=[False, False])),
        ("missing_pass", lambda: combine([paired(z, z, z)]*2)),
        ("mix_metrics", lambda: combine([paired(z, z, z)]*2+[paired(z, z, z, metric="mse")])),
        ("shape", lambda: paired(z, z, [0])),
        ("negative_u", lambda: paired(z, z, z, -1)),
        ("u_shape", lambda: paired(z, z, z, [0, 1])),
        ("bad_mask", lambda: paired(z, z, z, edges=[True])),
        ("numeric_mask", lambda: paired(z, z, z, edges=[1, 0])),
        ("active_nan", lambda: paired(z, z, [0, np.nan, 1])),
        ("invalid_bridge", lambda: paired(z, z, z, valid=[True, False, True])),
        ("point_edge_mix", lambda: paired(z, z, z, edges=[True]*2, kind="point")),
        ("nonpositive_tolerance", lambda: critical(z, z, z, tol=0)),
    ]
    for name, test in tests:
        try:
            test()
        except ValueError:
            continue
        raise AssertionError(name)
    inactive = paired(z, z, [np.nan, 0, 0], valid=[False, True, True])
    assert inactive.count == 1 and inactive.exact == (0, 0, 0)
    assert paired(["0.1"], ["0.2"], [0], 0, kind="point").exact[0] == Fraction(1, 10)
    return [name for name, _ in tests]
