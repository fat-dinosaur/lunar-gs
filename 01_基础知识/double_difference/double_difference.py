"""DD01: fixed E008 diagnostic contrasts. Standard library only, no data access.

score(predictions, reference): six labelled prediction maps and a single reference
map, all keyed by the same 1,266 orbit/record/spot strings. Heights in metres,
None for unavailable. A positive loss gap favours gs. See README for support.
"""

from collections import defaultdict
from collections.abc import Mapping
from fractions import Fraction as F
from math import isfinite
from numbers import Real

__all__ = ["score", "keys"]

# Fixed, identity-only layout. Each token is first record : one digit per frame.
# Every frame contains spots 3 and 4. Nonzero digits identify the extra spot.
# Verified against published geometry by validate.py. No heights/coordinates here.
_SPEC = {
    "1028": (
        "13577:00 13592:00 13607:00 13622:00 13637:00 13652:00 13667:00 "
        "13682:00 13697:00 13712:00 13726:00 13741:00 13756:00 13771:00 "
        "13786:00 13801:00 13816:00 13831:00 13846:00 13861:00 13876:00 "
        "13891:00 13906:00 13921:00 13936:00 13951:00 13966:00 13981:00"
    ),
    "1723": (
        "13218:000 13240:000 13262:000 13284:000 13305:000 13327:000 13349:000 "
        "13371:000 13392:000 13414:000 13436:000 13458:000 13479:000 13507:002 "
        "13523:000 13545:000 13564:002 13588:000 13610:000 13632:000 13653:000 "
        "13675:000 13697:000 13719:000 13740:000 13762:000 13784:000 13806:000"
    ),
    "2593": (
        "80919:000 80927:000 80934:000 80942:000 80950:000 80958:000 80965:000 "
        "80973:000 80981:000 80991:050 80997:000 81004:000 81012:000 81020:000 "
        "81028:000 81035:000 81043:000 81051:000 81059:000 81066:000 81071:002 "
        "81082:000 81090:000 81100:010 81105:000 81113:000 81121:000 81126:002"
    ),
    "5200": (
        "12702:000 12746:100 12782:000 12822:000 12865:200 12902:000 12960:100 "
        "12982:000 13022:000 13062:000 13099:100 13142:000 13182:000 13237:100 "
        "13276:100 13302:000 13342:000 13365:100 13422:000 13462:000 13502:000 "
        "13561:100 13582:000 13622:000 13664:100 13699:100 13761:100 13782:000"
    ),
    "6243": (
        "12730:010 12770:010 12790:000 12815:001 12866:000 12908:000 12950:000 "
        "12993:010 13017:001 13058:001 13108:001 13135:002 13190:010 13210:000 "
        "13247:000 13286:000 13324:000 13363:000 13400:000 13438:000 13470:001 "
        "13514:000 13564:001 13590:000 13629:000 13667:000 13705:000 13743:000"
    ),
    "7460": (
        "80345:000 80379:000 80411:000 80447:000 80481:000 80515:000 80550:000 "
        "80585:000 80617:000 80650:000 80677:001 80719:000 80748:001 80787:000 "
        "80809:001 80855:000 80894:001 80915:001 80957:000 80991:000 81027:001 "
        "81059:000 81093:000 81127:000 81171:001 81195:000 81229:000 81263:000"
    ),
    "8155": (
        "81210:000 81215:0 81218:00 81221:000 81225:00 81228:000 81232:00 "
        "81235:000 81239:00 81243:0 81246:00 81249:001 81253:00 81256:020 "
        "81260:000 81264:00 81267:000 81271:000 81276:0 81279:000 81284:0 "
        "81287:00 81291:00"
    ),
    "8850": (
        "80312:100 80347:000 80384:000 80417:000 80454:000 80490:000 80527:000 "
        "80562:000 80597:000 80623:050 80669:000 80705:000 80741:000 80789:100 "
        "80812:000 80848:000 80884:000 80920:000 80956:000 80991:000 81027:000 "
        "81070:100 81099:000 81135:000 81171:000 81206:000 81228:100 81278:000"
    ),
}


def _layout(orbit):
    sites = []
    for item in _SPEC[orbit].split():
        lo, code = item.split(":")
        site = []
        for j, digit in enumerate(code):
            prefix = f"{orbit}/{int(lo)+j}/"
            site.append(tuple(prefix + s for s in ("34" if digit == "0" else "34" + digit)))
        sites.append(tuple(site))
    return tuple(sites)


def _design(sites):
    """Original weights within one orbit, before any missingness."""
    frames = []
    squares = []
    weight = {}
    eligible = sum(len(site) > 1 for site in sites)
    for site in sites:
        for frame in site:
            frames.append(frame)
            for k in frame:
                weight[k] = F(1, len(sites) * len(site) * len(frame))
        for left, right in zip(site, site[1:]):
            squares.append((left[:2] + right[:2], F(1, eligible * (len(site) - 1))))
    return tuple(frames), tuple(squares), weight


_DESIGNS = {orb: _design(_layout(orb)) for orb in _SPEC}
_KEYS = tuple(sorted(k for _, _, w in _DESIGNS.values() for k in w))
_ID = frozenset(_KEYS)


def keys():
    """Canonical key set, returned as an immutable ordered tuple."""
    return _KEYS


def _height(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("use finite heights in metres or None")
    return F(str(value))


def _column(m):
    if not isinstance(m, Mapping) or m.keys() != _ID:
        raise ValueError(
            "each map must contain the original 1266 keys; use None for a missing value"
        )
    return {k: _height(m[k]) for k in _KEYS}


def _input(predictions, reference):
    y = _column(reference)
    if not isinstance(predictions, Mapping):
        raise ValueError("expected six prediction dictionaries")
    if predictions.keys() == _ID:
        first = predictions[_KEYS[0]]
        if not isinstance(first, Mapping) or any(
            not isinstance(row, Mapping) or row.keys() != first.keys()
            for row in predictions.values()
        ):
            raise ValueError("all keyed prediction rows must have the same method names")
        predictions = {m: {k: predictions[k][m] for k in _KEYS} for m in first}
    if (
        len(predictions) != 6
        or not {"gs", "inverse"} <= predictions.keys()
        or not all(
            isinstance(k, str) and k and k == k.strip() and k != "reference" for k in predictions
        )
    ):
        raise ValueError("six named methods including gs and inverse required")
    return {m: _column(predictions[m]) for m in sorted(predictions)}, y


def _reduce(table, n, cols):
    """Rational elimination on at most 5 spot columns. Free potentials set to zero."""
    r = 0
    pivot = []
    for j in range(n):
        i = next((i for i in range(r, n) if table[i][j]), None)
        if i is None:
            continue
        table[r], table[i] = table[i], table[r]
        d = table[r][j]
        table[r] = [x / d for x in table[r]]
        for i in range(n):
            k = table[i][j]
            if i != r and k:
                table[i] = [x - k * y for x, y in zip(table[i], table[r])]
        pivot.append(j)
        r += 1
    if any(any(row[n:]) for row in table[r:]):
        raise ArithmeticError("inconsistent channel equations")
    beta = [[F(0)] * n for _ in range(cols)]
    for i, j in enumerate(pivot):
        for t in range(cols):
            beta[t][j] = table[i][n + t]
    return r, beta


def _project(frames, weight, active, columns):
    """Apply the SAME support-only linear map to all columns via a Schur complement."""
    used = [tuple(k for k in f if k in active) for f in frames]
    used = [f for f in used if f]
    n = 5
    table = [[F(0)] * (n + len(columns)) for _ in range(n)]
    for f in used:
        # All points in a frame share the same original weight, even after censoring.
        t = weight[f[0]] / len(f)
        for k in f:
            row = table[int(k[-1]) - 1]
            for h in f:
                row[int(k[-1]) - 1] += t
                row[int(h[-1]) - 1] -= t
                for j, z in enumerate(columns):
                    row[n + j] += t * (z[k] - z[h])
    rank, beta = _reduce(table, n, len(columns))
    projected = []
    for z, b in zip(columns, beta):
        out = {}
        for f in used:
            v = [z[k] - b[int(k[-1]) - 1] for k in f]
            mean = sum(v) / len(f)
            out.update((k, x - mean) for k, x in zip(f, v))
        projected.append(out)
    return len(active) - len(used) - rank, projected


def _T(z, corners):
    a, b, c, d = corners
    return (z[d] - z[c]) - (z[b] - z[a])


def _closure(frames, squares, weight, active, cols):
    items = [(ks, w) for ks, w in squares if all(k in active for k in ks)]
    mass = sum((w for _, w in items), F(0))
    rows = []
    for ks, w in items:
        a, b, y = (_T(z, ks) for z in cols)
        rows.append((a - y, b - y, y, w / mass))
    return dict(
        n=len(rows),
        total=len(squares),
        mass=mass,
        rank=len(rows),
        rows=rows,
        mode="closure",
        rate=None,
    )


def _rate(weight, coefficient):
    """Support of the weighted linear form per unit record-to-record change."""
    groups = defaultdict(list)
    for k, z in coefficient.items():
        _, record, spot = k.split("/")
        groups[spot].append((int(record), weight[k] * z))
    answer = F(0)
    for group in groups.values():
        last = None
        partial = F(0)
        for r, v in sorted(group):
            if last is not None:
                answer += abs(partial) * (r - last)
            partial += v
            last = r
        if partial:
            raise ArithmeticError("constant channel leakage")
    return answer


def _projection(frames, squares, weight, active, cols):
    rank, (a, b, y) = _project(frames, weight, active, cols)
    mass = sum((weight[k] for k in a), F(0))
    rows = [(a[k] - y[k], b[k] - y[k], y[k], weight[k] / mass) for k in a]
    rate = 2 * _rate(weight, {k: b[k] - a[k] for k in a}) / mass if mass else F(0)
    return dict(
        n=len(rows),
        total=len(weight),
        mass=mass,
        rank=rank,
        rows=rows,
        mode="projection",
        rate=rate,
    )


def _first_tie(rows, gap):
    """Exact first tie for closure MAE under Lipschitz channel errors."""
    if not gap:
        return F(0)
    sign = 1 if gap > 0 else -1
    # Each independent rectangle can move the true contrast by +/-2L.
    moves = [(a, b, w, 2 * sign * (1 if b > a else -1)) for a, b, _, w in rows if a != b]

    def value(t):
        return sign * sum(w * (abs(b - v * t) - abs(a - v * t)) for a, b, w, v in moves)

    knots = sorted({F(0)} | {x / v for a, b, w, v in moves for x in (a, b) if x * v > 0})
    i, j = 0, len(knots) - 1
    while j - i > 1:
        m = (i + j) // 2
        if value(knots[m]) <= 0:
            j = m
        else:
            i = m
    x, z = knots[i], knots[j]
    vx, vz = value(x), value(z)
    if not vx > 0 >= vz:
        raise ArithmeticError("tie not bracketed")
    return x + (z - x) * vx / (vx - vz)


def _finite(q):
    v = float(q)
    if not isfinite(v):
        raise ArithmeticError("result outside JSON numeric range")
    return v


def _summarize(parts):
    """Equal orbit weights. Only pool after each orbit has been normalized."""
    mode = parts[0]["mode"]
    total = sum(p["total"] for p in parts)
    n = sum(p["n"] for p in parts)
    rank = sum(p["rank"] for p in parts)
    count = len(parts)
    mass = sum(p["mass"] for p in parts) / count
    usable = all(p["rank"] > 0 for p in parts)
    result = dict(
        n=n,
        total=total,
        rank=rank,
        retained_weight=_finite(mass),
        status="missing" if not usable else "complete" if n == total else "partial",
        full=None,
        conditional=None,
    )
    if not usable:
        return result
    rows = [(a, b, y, w / count) for p in parts for a, b, y, w in p["rows"]]
    measure = abs if mode == "closure" else lambda v: v * v
    ga = sum(w * measure(a) for a, b, y, w in rows)
    cb = sum(w * measure(b) for a, b, y, w in rows)
    baseline = sum(w * measure(y) for a, b, y, w in rows)
    visible = sum(w * measure(b - a) for a, b, y, w in rows)
    gap = cb - ga
    if mode == "closure":
        tie = _first_tie(rows, gap)
    else:
        rate = sum(p["rate"] for p in parts) / count
        if gap and not rate:
            raise ArithmeticError("nonzero gap with zero contrast")
        tie = abs(gap) / rate if gap else F(0)
    stats = dict(
        gs=_finite(ga),
        control=_finite(cb),
        gap=_finite(gap),
        flat=_finite(baseline),
        separation=_finite(visible),
        visible=bool(visible),
        sign=(gap > 0) - (gap < 0),
        tie_m_per_record=_finite(tie),
    )
    result["full" if n == total else "conditional"] = stats
    return result


def score(predictions, reference):
    """Pure JSON-ready scoring on the locked E008 key set.

    predictions[method][key] or predictions[key][method], reference[key].
    All values finite metres or None. Missing values are never imputed.
    """
    pred, y = _input(predictions, reference)
    reports = {}
    for name in ("inverse", *sorted(set(pred) - {"gs", "inverse"})):
        cols = (pred["gs"], pred[name], y)
        data = {m: {} for m in ("closure", "projection")}
        for orbit, (frames, squares, w) in _DESIGNS.items():
            active = {k for k in w if all(z[k] is not None for z in cols)}
            for method in (_closure, _projection):
                part = method(frames, squares, w, active, cols)
                data[part["mode"]][orbit] = part
        reports[name] = {}
        for mode, items in data.items():
            tracks = {orb: _summarize([part]) for orb, part in items.items()}
            overall = _summarize(list(items.values()))
            overall["incomplete_orbits"] = [
                orb for orb, item in tracks.items() if item["status"] != "complete"
            ]
            reports[name][mode] = dict(by_orbit=tracks, equal_orbit=overall)
        reports[name]["all_keys_complete"] = reports[name]["projection"]["equal_orbit"][
            "n"
        ] == len(_KEYS)
    return dict(
        schema="DD01",
        primary="inverse",
        gap="control_minus_gs",
        units=dict(closure="MAE_m", projection="MSE_m2"),
        missing_keys={
            m: sum(v is None for v in z.values()) for m, z in {"reference": y, **pred}.items()
        },
        comparisons=reports,
    )
