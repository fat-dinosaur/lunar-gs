"""EB01. Pure full-denominator clipped same-frame risk envelopes, in metres."""
from itertools import combinations
from math import inf, isfinite, nextafter


CAPS = (1, 5, 20)
MODELS = ("service", "latent", "latent_point")
_TOTAL = 92736
# orbit, reciprocal edge weight, channels in each frame, then all frame records
_TABLE = """
1028 448 34 13577 13578 13592 13593 13607 13608 13622 13623 13637 13638
1028 448 34 13652 13653 13667 13668 13682 13683 13697 13698 13712 13713
1028 448 34 13726 13727 13741 13742 13756 13757 13771 13772 13786 13787
1028 448 34 13801 13802 13816 13817 13831 13832 13846 13847 13861 13862
1028 448 34 13876 13877 13891 13892 13906 13907 13921 13922 13936 13937
1028 448 34 13951 13952 13966 13967 13981 13982
1723 672 34 13218 13219 13220 13240 13241 13242 13262 13263 13264 13284
1723 672 34 13285 13286 13305 13306 13307 13327 13328 13329 13349 13350
1723 672 34 13351 13371 13372 13373 13392 13393 13394 13414 13415 13416
1723 672 34 13436 13437 13438 13458 13459 13460 13479 13480 13481 13507
1723 672 34 13508 13523 13524 13525 13545 13546 13547 13564 13565 13588
1723 672 34 13589 13590 13610 13611 13612 13632 13633 13634 13653 13654
1723 672 34 13655 13675 13676 13677 13697 13698 13699 13719 13720 13721
1723 672 34 13740 13741 13742 13762 13763 13764 13784 13785 13786 13806
1723 672 34 13807 13808
1723 2016 234 13509 13566
2593 672 34 80919 80920 80921 80927 80928 80929 80934 80935 80936 80942
2593 672 34 80943 80944 80950 80951 80952 80958 80959 80960 80965 80966
2593 672 34 80967 80973 80974 80975 80981 80982 80983 80991 80993 80997
2593 672 34 80998 80999 81004 81005 81006 81012 81013 81014 81020 81021
2593 672 34 81022 81028 81029 81030 81035 81036 81037 81043 81044 81045
2593 672 34 81051 81052 81053 81059 81060 81061 81066 81067 81068 81071
2593 672 34 81072 81082 81083 81084 81090 81091 81092 81100 81102 81105
2593 672 34 81106 81107 81113 81114 81115 81121 81122 81123 81126 81127
2593 2016 134 81101
2593 2016 234 81073 81128
2593 2016 345 80992
5200 672 34 12702 12703 12704 12747 12748 12782 12783 12784 12822 12823
5200 672 34 12824 12866 12867 12902 12903 12904 12961 12962 12982 12983
5200 672 34 12984 13022 13023 13024 13062 13063 13064 13100 13101 13142
5200 672 34 13143 13144 13182 13183 13184 13238 13239 13277 13278 13302
5200 672 34 13303 13304 13342 13343 13344 13366 13367 13422 13423 13424
5200 672 34 13462 13463 13464 13502 13503 13504 13562 13563 13582 13583
5200 672 34 13584 13622 13623 13624 13665 13666 13700 13701 13762 13763
5200 672 34 13782 13783 13784
5200 2016 134 12746 12960 13099 13237 13276 13365 13561 13664 13699 13761
5200 2016 234 12865
6243 672 34 12730 12732 12770 12772 12790 12791 12792 12815 12816 12866
6243 672 34 12867 12868 12908 12909 12910 12950 12951 12952 12993 12995
6243 672 34 13017 13018 13058 13059 13108 13109 13135 13136 13190 13192
6243 672 34 13210 13211 13212 13247 13248 13249 13286 13287 13288 13324
6243 672 34 13325 13326 13363 13364 13365 13400 13401 13402 13438 13439
6243 672 34 13440 13470 13471 13514 13515 13516 13564 13565 13590 13591
6243 672 34 13592 13629 13630 13631 13667 13668 13669 13705 13706 13707
6243 672 34 13743 13744 13745
6243 2016 134 12731 12771 12817 12994 13019 13060 13110 13191 13472 13566
6243 2016 234 13137
7460 672 34 80345 80346 80347 80379 80380 80381 80411 80412 80413 80447
7460 672 34 80448 80449 80481 80482 80483 80515 80516 80517 80550 80551
7460 672 34 80552 80585 80586 80587 80617 80618 80619 80650 80651 80652
7460 672 34 80677 80678 80719 80720 80721 80748 80749 80787 80788 80789
7460 672 34 80809 80810 80855 80856 80857 80894 80895 80915 80916 80957
7460 672 34 80958 80959 80991 80992 80993 81027 81028 81059 81060 81061
7460 672 34 81093 81094 81095 81127 81128 81129 81171 81172 81195 81196
7460 672 34 81197 81229 81230 81231 81263 81264 81265
7460 2016 134 80679 80750 80811 80896 80917 81029 81173
8155 184 34 81215 81243 81276 81284
8155 368 34 81218 81219 81225 81226 81232 81233 81239 81240 81246 81247
8155 368 34 81253 81254 81264 81265 81287 81288 81291 81292
8155 552 34 81210 81211 81212 81221 81222 81223 81228 81229 81230 81235
8155 552 34 81236 81237 81249 81250 81256 81258 81260 81261 81262 81267
8155 552 34 81268 81269 81271 81272 81273 81279 81280 81281
8155 1656 134 81251
8155 1656 234 81257
8850 672 34 80313 80314 80347 80348 80349 80384 80385 80386 80417 80418
8850 672 34 80419 80454 80455 80456 80490 80491 80492 80527 80528 80529
8850 672 34 80562 80563 80564 80597 80598 80599 80623 80625 80669 80670
8850 672 34 80671 80705 80706 80707 80741 80742 80743 80790 80791 80812
8850 672 34 80813 80814 80848 80849 80850 80884 80885 80886 80920 80921
8850 672 34 80922 80956 80957 80958 80991 80992 80993 81027 81028 81029
8850 672 34 81071 81072 81099 81100 81101 81135 81136 81137 81171 81172
8850 672 34 81173 81206 81207 81208 81229 81230 81278 81279 81280
8850 2016 134 80312 80789 81070 81228
8850 2016 345 80624
"""


def _frozen():
    rows = []
    for line in _TABLE.strip().splitlines():
        orbit, inv, spots, *records = line.split()
        units, remainder = divmod(_TOTAL, int(inv))
        if remainder or not units or len(spots) not in (2, 3):
            raise ValueError("invalid embedded weights")
        for record in records:
            keys = tuple(f"{orbit}/{record}/{s}" for s in spots)
            rows.append((orbit, record, keys, units))
    return tuple(sorted(rows))


FRAMES = _frozen()
KEYS = tuple(k for _, _, keys, _ in FRAMES for k in keys)
_KEY_SET = frozenset(KEYS)
_ORBITS = tuple(sorted({o for o, *_ in FRAMES}))
if len(FRAMES) != 612 or len(KEYS) != 1266 or len(_KEY_SET) != 1266 or len(_ORBITS) != 8:
    raise ValueError("invalid embedded keys")


def _check(b, gs, ref):
    scale = 1
    for values in (b, gs, ref):
        if (type(values) is not dict or values.keys() != _KEY_SET
                or any(type(k) is not str for k in values)):
            raise ValueError("exactly the 1266 frozen string keys required")
        for v in values.values():
            if v is None or type(v) is int:
                continue
            if type(v) is not float or not isfinite(v):
                raise ValueError("values must be finite JSON numbers or null")
            scale = max(scale, v.as_integer_ratio()[1])
    if any((b[k] is None) != (gs[k] is None) for k in KEYS):
        raise ValueError("b and gs must have identical delivery masks")

    def integer(v):
        if v is None:
            return None
        n, d = v.as_integer_ratio()
        return n*(scale//d)
    return {k: (integer(b[k]), integer(gs[k]), integer(ref[k])) for k in KEYS}, scale


def _out(n, den, upper):
    """Integer rational -> enclosing binary64 endpoint, including negative subnormals."""
    x = n/den
    a, d = x.as_integer_ratio()
    if upper and a*den < n*d:
        return nextafter(x, inf)
    if not upper and a*den > n*d:
        return nextafter(x, -inf)
    return x


def _limits(delivered, cap):
    """Unweighted sum over delivered edges, in exact common integer units."""
    b0 = g0 = radius = unknown = 0
    for (bi, gi, yi), (bj, gj, yj) in combinations(delivered, 2):
        if yi is not None and yj is not None:
            b0 += min(cap, abs((bj-bi)-(yj-yi)))
            g0 += min(cap, abs((gj-gi)-(yj-yi)))
        else:
            unknown += 1
            radius += min(cap, abs((bj-bi)-(gj-gi)))
    base = b0-g0
    relaxed = base-radius, base+radius
    if unknown != 2:
        # Two- or three-point complete graph. With <=1 fixed reference the
        # free references can align an entire method up to a common offset.
        return (b0, b0+unknown*cap, g0, g0+unknown*cap, *relaxed, *relaxed)
    # Exactly three delivered points and two known references.
    b, g, _ = next(t for t in delivered if t[2] is None)
    centers = [(b-bi+y, g-gi+y) for bi, gi, y in delivered if y is not None]
    cuts = {u+k for row in centers for u in row for k in (-cap, 0, cap)}

    def values(y):
        left = b0+sum(min(cap, abs(y-bi)) for bi, _ in centers)
        right = g0+sum(min(cap, abs(y-gi)) for _, gi in centers)
        return left, right, left-right
    left, right, gain = zip(*(values(y) for y in cuts))
    return min(left), max(left), min(right), max(right), min(gain), max(gain), *relaxed


def _frame(values, cap):
    """Each model returns b, gs, paired-gain and relaxed-edge endpoints in that order."""
    delivered = tuple(row for row in values if row[0] is not None)
    n, m = len(values), len(delivered)
    actual = _limits(delivered, cap)
    if n == m:
        return {kind: actual for kind in MODELS}
    bl, bu, gl, gu, lo, hi, el, eu = actual
    missing = cap*(n*(n-1)-m*(m-1))//2
    service = (bl+missing, bu+missing, gl+missing, gu+missing, lo, hi, el, eu)
    latent = (bl, bu+missing, gl, gu+missing, lo-missing, hi+missing, el-missing, eu+missing)
    point = latent
    if n == 3 and m == 2:
        # Missing residual must be reused. Triangle inequality adds one copy
        # of the kept edge's minimum loss, attainable at either kept endpoint.
        point = (2*bl, bu+missing, 2*gl, gu+missing, lo+bl-missing, hi-gl+missing,
                 el-missing, eu+missing)
    return dict(service=service, latent=latent, latent_point=point)


def _sign(lo, hi):
    if lo > 0:
        return "gs"
    if hi < 0:
        return "b"
    return "tie" if lo == hi == 0 else "undetermined"


def _format(values, den):
    def interval(i):
        return [_out(values[i], den, False), _out(values[i+1], den, True)]

    return dict(b=interval(0), gs=interval(2), gain=interval(4), edgewise_gain=interval(6),
                one_bad_frame=interval(8), one_bad_frame_free=interval(10),
                identified_gain=values[4]/den if values[4] == values[5] else None,
                strict_sign=_sign(values[4], values[5]),
                one_bad_frame_sign=_sign(values[8], values[9]))


def _summary(rows, den, scale):
    profile = {k: [0, 0] for k in ("delivered_known", "delivered_unknown",
                                    "refused_known", "refused_unknown")}
    delivered = known = points = 0
    sums = {(c, m): [0]*12 for c in CAPS for m in MODELS}
    for _, values, weight in rows:
        n = len(values)
        points += n
        delivered += sum(b is not None for b, _, _ in values)
        known += sum(y is not None for _, _, y in values)
        for i, j in combinations(values, 2):
            support = "delivered" if i[0] is not None and j[0] is not None else "refused"
            ref = "known" if i[2] is not None and j[2] is not None else "unknown"
            item = profile[f"{support}_{ref}"]
            item[0] += 1
            item[1] += weight
        for cap in CAPS:
            c = cap*scale
            actual = _frame(values, c)
            widened = _frame(tuple((b, g, None) for b, g, _ in values), c)
            worst = n*(n-1)//2*c
            for kind in MODELS:
                s = sums[cap, kind]
                a, w = actual[kind], widened[kind]
                for idx in range(8):
                    s[idx] += weight*a[idx]
                # Endpoints choose their own worst frame, with at most one per orbit.
                s[8] = min(s[8], weight*(w[4]-a[4]))
                s[9] = max(s[9], weight*(w[5]-a[5]))
                s[10] = min(s[10], weight*(-worst-a[4]))
                s[11] = max(s[11], weight*(worst-a[5]))
    if sum(k[1] for k in profile.values()) != den:
        raise ValueError("orbit mass mismatch")
    for s in sums.values():
        for i in range(8, 12):
            s[i] += s[4+i%2]
    counts = dict(points=points, delivered_points=delivered, known_ref_points=known,
                  frames=len(rows), edges=sum(v[0] for v in profile.values()))
    return counts, profile, sums


def _group(counts, profile, sums, mass, scale):
    coverage = {k: dict(count=n, weight=t/mass) for k, (n, t) in profile.items()}
    caps = {str(c): {m: _format(sums[c, m], mass*scale) for m in MODELS} for c in CAPS}
    return dict(**counts, coverage=coverage, caps=caps)


def edge_bounds(b, gs, ref):
    """Return strict JSON-compatible EB01 risk envelopes. Positive gain favors gs.

    Arguments are complete dict[str, int | float | None] in metres over KEYS.
    Shared omissions are allowed. Unavailable reference values are None. No I/O.
    """
    values, scale = _check(b, gs, ref)
    groups = {o: [] for o in _ORBITS}
    for orbit, record, keys, weight in FRAMES:
        groups[orbit].append((record, tuple(values[k] for k in keys), weight))
    mass = _TOTAL//8
    summaries = {o: _summary(rows, mass, scale) for o, rows in groups.items()}
    orbits = {o: _group(*s, mass, scale) for o, s in summaries.items()}
    counts, profile, sums = next(iter(summaries.values()))

    def total(i, key):
        return [sum(t) for t in zip(*(v[i][key] for v in summaries.values()))]
    overall = _group({k: sum(s[0][k] for s in summaries.values()) for k in counts},
                     {k: total(1, k) for k in profile}, {k: total(2, k) for k in sums},
                     _TOTAL, scale)
    return dict(schema="EB01", unit="m", direction="b_minus_gs", all=overall, orbits=orbits)
