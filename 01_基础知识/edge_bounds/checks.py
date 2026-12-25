"""Independent finite enumeration and end-to-end synthetic tests for EB01."""
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import inf, nextafter
from random import Random
import json

import bounds as eb


def _clipped(a, b, c):
    return min(abs(a-b), c)


@lru_cache(maxsize=None)
def _complete(residuals, missing, cap):
    # Direct finite grid of all missing predictions expressed as residuals.
    # Without a delivered anchor, translation symmetry lets the first residual be zero.
    if not residuals:
        residuals = (0,)
        missing -= 1
    lo, hi = 1000, -1
    for v in product(range(-17, 18), repeat=missing):
        loss = sum(_clipped(b, a, cap) for a, b in combinations(residuals+v, 2))
        lo = min(lo, loss)
        hi = max(hi, loss)
    return lo, hi


def _brute(rows, cap):
    n = len(rows)
    data = [r for r in rows if r[0] is not None]
    m = len(data)
    absent = cap*(n*(n-1)-m*(m-1))//2
    minima = {k: [10**4]*3 for k in eb.MODELS}
    maxima = {k: [-10**4]*3 for k in eb.MODELS}
    pairs = list(combinations(range(m), 2))
    edge_lo, edge_hi = [10**4]*len(pairs), [-10**4]*len(pairs)
    for ys in product(*[range(-9, 10) if y is None else [y] for _, _, y in data]):
        b = tuple(r[0]-y for r, y in zip(data, ys))
        g = tuple(r[1]-y for r, y in zip(data, ys))
        db, dg = 0, 0
        for e, (i, j) in enumerate(pairs):
            l, r = _clipped(b[i], b[j], cap), _clipped(g[i], g[j], cap)
            db += l
            dg += r
            edge_lo[e] = min(edge_lo[e], l-r)
            edge_hi[e] = max(edge_hi[e], l-r)
        if n > m:
            l1, u1 = _complete(b, n-m, cap)
            l2, u2 = _complete(g, n-m, cap)
        else:
            l1 = u1 = db
            l2 = u2 = dg
        # For each y, method-specific missing residuals may be chosen separately.
        for name, lb, ub, lg, ug in (
                ("service", db+absent, db+absent, dg+absent, dg+absent),
                ("latent", db, db+absent, dg, dg+absent),
                ("latent_point", l1, u1, l2, u2)):
            minima[name] = list(map(min, minima[name], [lb, lg, lb-ug]))
            maxima[name] = list(map(max, maxima[name], [ub, ug, ub-lg]))
    result = {}
    for k in eb.MODELS:
        extra = 0 if k == "service" else absent
        result[k] = tuple(z for p in zip(minima[k], maxima[k]) for z in p)+(
            sum(edge_lo)-extra, sum(edge_hi)+extra)
    return result


def enumeration(seed=27093):
    rng = Random(seed)
    cases = 0
    for n in (2, 3):
        for deliver in product((False, True), repeat=n):
            for known in product((False, True), repeat=n):
                for c in (1, 2, 3):
                    sample = [tuple(rng.randint(-2, 2) for _ in range(3)) for _ in range(n)]
                    rows = tuple((b if d else None, g if d else None, y if r else None)
                                 for d, r, (b, g, y) in zip(deliver, known, sample))
                    val = eb._frame(rows, c)
                    expected = _brute(rows, c)
                    assert val == expected, (rows, val, expected)
                    cases += 1
    # Exhaust a separate one-missing-reference family without using the optimized formulas.
    exhaustive = 0
    for b1, b2, g1, g2 in product(range(-2, 3), repeat=4):
        rows = ((b1, g1, 0), (b2, g2, 0), (0, 0, None))
        for c in (1, 2, 3):
            assert eb._frame(rows, c) == _brute(rows, c)
            exhaustive += 1
    return dict(seed=seed, all_mask_instances=cases, triangle_grid_instances=exhaustive,
                masks=80, cap_units=[1, 2, 3], unknown_ref_grid=[-9, 9],
                completion_residual_grid=[-17, 17])


def _tight(interval, lo, hi):
    l, h = interval
    assert Q(l) <= lo < Q(nextafter(l, inf)), (interval, lo)
    assert Q(h) >= hi > Q(nextafter(h, -inf)), (interval, hi)


def _query(y, cap, kind="service"):
    return y["all"]["caps"][str(cap)][kind]


def _mass(keys, w):
    return Q(w*len(keys)*(len(keys)-1)//2, eb._TOTAL)


def constants():
    by_orbit = defaultdict(list)
    triangle = Q()
    for orbit, _, keys, w in eb.FRAMES:
        by_orbit[orbit].append(_mass(keys, w))
        if len(keys) == 3:
            triangle += Q(w, eb._TOTAL)
    masses = {o: sorted(v, reverse=True)[:2] for o, v in by_orbit.items()}
    first = sum(v[0] for v in masses.values())
    two = sum(map(sum, masses.values()))
    assert triangle == Q(61, 2898) and first == Q(171, 10304) and two == 2*first
    return dict(triangle_one_edge=str(triangle), triangle_mass=str(3*triangle),
                maximum_endpoint_tightening=str(2*triangle),
                maximum_endpoint_corruption=str(2*first),
                maximum_width_corruption=str(2*two),
                largest_two_frame_masses={o: list(map(str, v)) for o, v in masses.items()})


def triangles():
    cancellation, shared_missing = {}, {}
    for c in eb.CAPS:
        b, g, r = [dict.fromkeys(eb.KEYS, 0) for _ in range(3)]
        for _, _, keys, _ in eb.FRAMES:
            if len(keys) == 3:
                a, d, x = keys
                b[d] = g[a] = c
                r[x] = None
        s = _query(eb.edge_bounds(b, g, r), c)
        _tight(s["gain"], 0, 0)
        _tight(s["edgewise_gain"], -Q(61*c, 1449), Q(61*c, 1449))
        assert s["strict_sign"] == "tie"
        cancellation[str(c)] = {k: s[k] for k in ("gain", "edgewise_gain", "one_bad_frame")}
        for _, _, keys, _ in eb.FRAMES:
            if len(keys) == 3:
                x = keys[-1]
                b[x] = g[x] = None
        report = eb.edge_bounds(b, g, r)
        a, p = _query(report, c, "latent"), _query(report, c, "latent_point")
        _tight(a["gain"], -Q(61*c, 1449), Q(61*c, 1449))
        _tight(p["gain"], -Q(61*c, 2898), Q(61*c, 2898))
        shared_missing[str(c)] = dict(latent=a["gain"], latent_point=p["gain"])
    return dict(cancellation=cancellation, missing_prediction=shared_missing)


def contamination():
    # Two equally heavy frames per orbit bear opposite observed gains.
    # All other frames have identical methods and cannot contribute any reference shift.
    b, g, r = [dict.fromkeys(eb.KEYS, 0) for _ in range(3)]
    by_orbit = defaultdict(list)
    for orbit, record, keys, w in eb.FRAMES:
        by_orbit[orbit].append((_mass(keys, w), record, keys))
    active = []
    for frames in by_orbit.values():
        a, d = sorted(frames, reverse=True)[:2]
        assert a[0] == d[0]
        for i, row in enumerate((a, d)):
            for j, k in enumerate(row[2]):
                b[k] = 20*j
                r[k] = b[k] if i else 0
        active.append((a, d))
    report = eb.edge_bounds(b, g, r)
    result = {}
    for c in eb.CAPS:
        # Enumerate all 3**8 choices of no replacement or a single worst frame.
        choices = []
        for a, d in active:
            def gain(row, target):
                w, _, keys = row
                # Compute literally from point predictions and the replacement references.
                pairs = list(combinations(keys, 2))
                total = 0
                for i, j in pairs:
                    y = target[j]-target[i]
                    total += _clipped(b[j]-b[i], y, c)-_clipped(g[j]-g[i], y, c)
                return total*w/len(pairs)
            choices.append((gain(a, r)+gain(d, r), gain(a, b)+gain(d, r), gain(a, r)+gain(d, g)))
        all_cases = [sum(q) for q in product(*choices)]
        l, u = min(all_cases), max(all_cases)
        assert len(all_cases) == 6561 and u == -l == Q(171*c, 5152)
        for model in eb.MODELS:
            s = _query(report, c, model)
            _tight(s["gain"], 0, 0)
            _tight(s["one_bad_frame"], l, u)
            _tight(s["one_bad_frame_free"], l, u)
        result[str(c)] = dict(baseline=s["gain"], one_bad_frame=s["one_bad_frame"],
                              choices=len(all_cases), width_exact=str(u-l))
    return result


def _mirror(a, b):
    for key in ("gain", "edgewise_gain", "one_bad_frame", "one_bad_frame_free"):
        assert a[key] == [-b[key][1], -b[key][0]]
    assert a["b"] == b["gs"] and a["gs"] == b["b"]


def _inside(a, b):
    return b[0] <= a[0] <= a[1] <= b[1]


def _validate(report, swapped):
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    for x, y in [(report["all"], swapped["all"]), *(
            (report["orbits"][o], swapped["orbits"][o]) for o in report["orbits"])]:
        assert sum(v["count"] for v in x["coverage"].values()) == x["edges"]
        assert abs(sum(v["weight"] for v in x["coverage"].values())-1.) < 1.e-14
        for cap, item in x["caps"].items():
            c = int(cap)
            for k in eb.MODELS:
                a = item[k]
                _mirror(a, y["caps"][cap][k])
                assert _inside(a["b"], [0, c]) and _inside(a["gs"], [0, c])
                assert _inside(a["gain"], a["edgewise_gain"])
                assert _inside(a["gain"], a["one_bad_frame"])
                assert _inside(a["one_bad_frame"], a["one_bad_frame_free"])
                assert _inside(a["one_bad_frame_free"], [-c, c])
                if k != "latent":
                    for name in ("gain", "one_bad_frame", "one_bad_frame_free"):
                        assert _inside(a[name], item["latent"][name])


def mixed(seed=27093):
    rng = Random(seed)
    b, g, r = {}, {}, {}
    for k in eb.KEYS:
        b[k] = rng.randint(-100, 100)/8 if rng.random() > .15 else None
        g[k] = rng.randint(-90, 90)/8 if b[k] is not None else None
        r[k] = rng.randint(-80, 80)/8 if rng.random() > .3 else None
    inputs = [b, g, r]
    snapshot = json.dumps(inputs)
    report = eb.edge_bounds(*inputs)
    assert json.dumps(inputs) == snapshot
    _validate(report, eb.edge_bounds(g, b, r))
    # Independent translations on each frame and within each field.
    translated = [{k: None if a[k] is None else a[k]+int(k.split("/")[1])*(1+index)
                   for k in reversed(eb.KEYS)} for index, a in enumerate(inputs)]
    assert report == eb.edge_bounds(*translated)
    # Explicitly re-evaluate all choices of one corrupted frame per orbit.
    # This check recomputes orbit totals rather than applying incremental bounds.
    for o, summary in report["orbits"].items():
        frames = [(tuple((b[k], g[k], r[k]) for k in keys), w)
                  for so, _, keys, w in eb.FRAMES if so == o]
        for c in eb.CAPS:
            exact = [eb._frame(vals, c) for vals, _ in frames]
            relaxed = [eb._frame(tuple((a, d, None) for a, d, _ in vals), c)
                       for vals, _ in frames]
            for model in eb.MODELS:
                limits = summary["caps"][str(c)][model]
                for free in (False, True):
                    bounds = []
                    for bad in range(-1, len(frames)):
                        lo, hi = 0, 0
                        for i, (vals, w) in enumerate(frames):
                            if i == bad and free:
                                h = c*len(vals)*(len(vals)-1)//2
                                l = -h
                            else:
                                result = relaxed[i] if i == bad else exact[i]
                                l, h = result[model][4:6]
                            lo += w*l
                            hi += w*h
                        bounds.append((lo, hi))
                    weight = Q(8, eb._TOTAL)
                    key = "one_bad_frame_free" if free else "one_bad_frame"
                    _tight(limits[key], Q(min(a for a, d in bounds))*weight,
                           Q(max(d for a, d in bounds))*weight)
    all_data = report["all"]
    return dict(seed=seed, coverage=all_data["coverage"], points=all_data["points"],
                masks=[all_data["delivered_points"], all_data["known_ref_points"]],
                cap5=all_data["caps"]["5"])


def extremes():
    zeros = dict.fromkeys(eb.KEYS, 0)
    none = dict.fromkeys(eb.KEYS)
    refused = eb.edge_bounds(none, none, zeros)
    unknown = eb.edge_bounds(zeros, zeros, none)
    for c in eb.CAPS:
        s = _query(refused, c)
        assert s["b"] == s["gs"] == [c, c] and s["gain"] == s["one_bad_frame"] == [0, 0]
        for cat in ("latent", "latent_point"):
            assert _query(refused, c, cat)["gain"] == [-c, c]
        u = _query(unknown, c)
        assert u["b"] == u["gs"] == [0, c] and u["gain"] == [0, 0]
    failures = 0
    for bad in (True, False, "0", float("nan"), inf, -inf, 1+2j, [], {}):
        try:
            eb.edge_bounds(zeros, zeros, {**zeros, eb.KEYS[0]: bad})
        except ValueError:
            failures += 1
    mismatch = dict(zeros)
    mismatch[eb.KEYS[0]] = None
    for bad in (mismatch, {}, {**zeros, "extra": 0}, {**zeros, 22: 0}, [], None):
        try:
            eb.edge_bounds(zeros, bad, zeros)
        except ValueError:
            failures += 1
    assert failures == 15
    # A loss difference which overflows or is cancelled by subtracting in binary64.
    _, _, keys, w = next(row for row in eb.FRAMES if len(row[2]) == 2)
    a, d = keys
    huge, tiny = 1.e308, nextafter(0., inf)
    b, g, r = map(dict, (zeros, zeros, zeros))
    b[a], b[d], g[a], g[d], r[a], r[d] = huge, 1., huge, 0., huge, 0.
    common = _query(eb.edge_bounds(b, g, r), 1)
    _tight(common["gain"], Q(w, eb._TOTAL), Q(w, eb._TOTAL))
    assert common["strict_sign"] == "gs" and common["identified_gain"] is not None
    b[d], b[a], g[a], r[a] = tiny, 0., 0., 0.
    sub = _query(eb.edge_bounds(b, g, r), 1)
    true = Q(tiny)*w/eb._TOTAL
    _tight(sub["gain"], true, true)
    assert sub["strict_sign"] == "gs" and sub["identified_gain"] == 0.
    b[a], b[d] = -huge, huge
    large = _query(eb.edge_bounds(b, g, r), 20)
    _tight(large["gain"], Q(w*20, eb._TOTAL), Q(w*20, eb._TOTAL))
    return dict(illegal_inputs_rejected=failures, no_delivery=_query(refused, 1),
                no_ref_same_prediction=_query(unknown, 1),
                cancellation=common["gain"], subnormal=sub["gain"], overflow=large["gain"])
