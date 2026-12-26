"""Fixed, synthetic residuals on permitted geometry; never read observed heights."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction as F

import numpy as np

from channel import Problem
from verify import checked, saturation_orders


def scenarios(rows):
    pts = sorted({v for e in rows for v in (e.left, e.right)})
    frames = defaultdict(list)
    for i, e in enumerate(rows):
        frames[e.frame].append(i)
    tracks = defaultdict(list)
    for e in rows:
        if len(frames[e.frame]) == 1:
            tracks[e.weight].append(e.frame)
    signs = {}
    for v in tracks.values():
        ordered = sorted(v)
        for left, right in zip(ordered[0::2], ordered[1::2]):
            signs[left], signs[right] = -1, 1
    rng = np.random.default_rng(27051)
    # Synthetic pointwise residuals, keyed by geometry only.
    rough = {p: rng.integers(-16, 17, size=2) for p in pts}
    varied = {p: rng.integers(-5_000_000, 5_000_001, size=2) for p in pts}

    def point(name, frame, pt, c):
        if name == "coherent":
            return 0, int(c in (4, 5))
        if name == "opposite":
            return 0, signs.get(frame, 0)*int(c == 4)
        if name == "triangles":
            # Low auxiliary channel, middle channel 3 and high channel 4.
            return 0, ({3: F(5, 4), 4: F(5, 2)}.get(c, 0) if len(frames[frame]) == 3 else 0)
        if name == "rough":
            a, b = map(int, rough[pt])
            return F(a, 16), F(b, 8)+F(c % 2, 4)
        if name == "dense":
            a, b = map(int, varied[pt])
            return F(a, 10_000_000), F(b, 10_000_000)
        raise ValueError(name)

    for name in ("coherent", "opposite", "triangles", "rough", "dense"):
        data = []
        for e in rows:
            a0, b0 = point(name, e.frame, e.left, e.i)
            a1, b1 = point(name, e.frame, e.right, e.j)
            data.append(replace(e, a=a1-a0, b=b1-b0))
        yield name, Problem(data)


def validate_critical(p, crit):
    sign = p.nominal > 0
    top = p.bounds(p.saturation)
    assert top.exact
    for name in ("tie", "reverse"):
        r = crit[name]
        if r["status"] == "never":
            assert name == "reverse" and (top.low >= 0 if sign else top.high <= 0)
            continue
        assert r["status"] == "bracket" and r["upper"]-r["lower"] <= F(1, 100_000)
        for above, u in enumerate((r["lower"], r["upper"])):
            score = p.bounds(u)
            assert score.exact
            s = score.low if sign else -score.high
            assert bool(above) == (s <= 0 if name == "tie" else s < 0)


def run(rows):
    results = {}
    for name, p in scenarios(rows):
        orders = saturation_orders(p)
        critical = p.critical()
        assert critical["status"] == "strict_nominal"
        validate_critical(p, critical)
        rec = dict(nominal=p.nominal, separated_orders=orders, critical=critical, limits={})
        for u in (F(1, 2), F(1)):
            reports = checked(p, u)
            f, b, e = reports
            if name == "coherent":
                assert f.low < 0 and f.low == e.low
            if name == "opposite":
                assert f.low == 0 and b.low < 0 and critical["reverse"]["status"] == "never"
            if name == "triangles" and u == F(1, 2):
                assert f.low == b.low > 0 and e.low < 0
            record = {r.mode: [r.low, r.high] for r in reports}
            record.update(queries=f.queries, argmin=f.argmin, argmax=f.argmax)
            rec["limits"][str(u)] = record
        results[name] = rec
    return results
