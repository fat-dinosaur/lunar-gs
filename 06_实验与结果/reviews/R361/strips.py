"""在逐点光度误差界下求连续中心横移集合。闭区间、有理数、无循环填边。"""
from fractions import Fraction as F
from math import floor, ceil

if __package__:
    from .matcher import _clean, _q, Missing, read
else:
    from matcher import _clean, _q, Missing, read


def merge(pieces):
    out = []
    for lo, hi in sorted(pieces):
        if lo > hi:
            raise ValueError("区间方向颠倒")
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return tuple(out)


def intersect(p, q):
    """两个已合并、有序的闭区间并求交。"""
    i = j = 0
    parts = []
    while i < len(p) and j < len(q):
        lo = max(p[i][0], q[j][0])
        hi = min(p[i][1], q[j][1])
        if lo <= hi:
            parts.append((lo, hi))
        if p[i][1] < q[j][1]:
            i += 1
        else:
            j += 1
    return tuple(parts)


def _inverse(t, tolerance, hbox, band):
    """求所有与左强度相容的右坐标减基列。先检查整个待比区间。"""
    v = sorted(t.arm*x for x in band)
    a, b = t.base+hbox[0]+v[0], t.base+hbox[1]+v[1]
    read(t.row, a)
    read(t.row, b)
    out = []
    cuts = sorted({a, b, *range(ceil(a), floor(b)+1)})
    for l, u in zip(cuts, cuts[1:] or cuts):
        f, g = read(t.row, l)-t.left, read(t.row, u)-t.left
        if f == g:
            if abs(f) <= tolerance:
                out.append((l-t.base, u-t.base))
        else:
            x, y = sorted(l+(s*tolerance-f)*(u-l)/(g-f) for s in (-1, 1))
            if max(x, l) <= min(y, u):
                out.append((max(x, l)-t.base, min(y, u)-t.base))
    return merge(out)


def _sweep(g, hbox, band, tolerance):
    # 每条非竖直边界在 (h,k) 平面上写为 k=a+b*h。
    data = [(z.arm, _inverse(z, tolerance, hbox, band)) for z in g.taps]
    walls = {(band[0], F(0)), (band[1], F(0))}
    cuts = set(hbox)
    for arm, parts in data:
        for pair in parts:
            for x in pair:
                if arm:
                    walls.add((x/arm, -1/arm))
                elif hbox[0] <= x <= hbox[1]:
                    cuts.add(x)
    walls = list(walls)
    for i, (a, b) in enumerate(walls):
        for c, d in walls[:i]:
            if b != d:
                x = (c-a)/(b-d)
                if hbox[0] < x < hbox[1] and band[0] <= a+b*x <= band[1]:
                    cuts.add(x)

    def possible(h):
        valid = (band,)
        for arm, parts in data:
            if arm:
                local = tuple(((x-h)/arm, (y-h)/arm) for x, y in parts) if arm > 0 else tuple(
                    ((y-h)/arm, (x-h)/arm) for x, y in reversed(parts))
                valid = intersect(valid, local)
                if not valid:
                    return False
            elif not any(x <= h <= y for x, y in parts):
                return False
        return True

    partition = sorted(cuts)
    pts = [(x, x) for x in partition if possible(x)]
    for x, y in zip(partition, partition[1:]):
        if possible((x+y)/2):
            pts.append((x, y))
    return pts


def feasible(kernels, hbox, tolerance):
    """返回 (状态, 闭横移区间并, 是否只保证外包)。要求所有样本各自合格。"""
    hbox = tuple(map(_q, hbox))
    tolerance = _q(tolerance)
    if len(hbox) != 2 or hbox[0] > hbox[1] or tolerance < 0:
        raise ValueError("横移区间或误差界不合法")
    answer, outer, seen = (hbox,), False, False
    try:
        for group in kernels:
            seen = True
            g, wide = _clean(group)
            outer |= wide or any(x*x*g.a == g.b for pair in g.bands for x in pair)
            pieces = []
            for band in g.bands:
                pieces.extend(_sweep(g, hbox, band, tolerance))
            answer = intersect(answer, merge(pieces))
    except Missing:
        return "missing", (hbox,), True
    if not seen:
        return "missing", (hbox,), True
    if not answer:
        return "inconsistent", (), outer
    status = ("positive" if answer[0][0] > 0 else
              "negative" if answer[-1][1] < 0 else "keep")
    return status, answer, outer


def guarded(kernels, shifts, hbox, tolerance, margin=0):
    """同时要求中心误差严格减少和统一降分。返回状态、建议横移、条件可行集。"""
    if __package__:
        from .matcher import bounds
    else:
        from matcher import bounds

    d = tuple(map(_q, shifts))
    margin, groups = _q(margin), tuple(kernels)
    if len(hbox) != 2 or margin < 0 or not d or d[0] or len(set(d)) != len(d):
        raise ValueError("要求闭域、非负余量、互异候选且首项为零")
    if not all(_q(hbox[0]) <= x <= _q(hbox[1]) for x in d):
        raise ValueError("候选必须在搜索域内")
    region = feasible(groups, hbox, tolerance)
    status, pieces, _ = region
    if status not in ("positive", "negative"):
        return status, d[0], region
    good = [x for x in d if (0 < x < 2*pieces[0][0] or 2*pieces[-1][1] < x < 0)
            and bounds(groups, x, 0).high < -margin]
    if not good:
        return "keep", d[0], region
    best = min(good, key=lambda x: max(bounds(groups, x, y).high for y in d))
    return "replace", best, region
