"""Two physical single-sample counterexamples, plus a distinct box-only limit."""
from fractions import Fraction as F
from oracle import (np, T, U, X, Y, diff, CENTERS, audit, check, ticks, orbit_gap,
                    union, optimum, grade, digest, worst)
from paired_relief.sensor import observe
from shape_evidence.outer import outer

C = (16, 18)


def worlds(kind, period=41):
    x, y = np.meshgrid(np.arange(-8, 41, dtype=np.int64), np.arange(33, dtype=np.int64))
    d = np.maximum(abs(x-16), abs(y-18))
    if kind == "point":
        z = -3+2*(x-16)+2*(y-16)
        f = np.clip(9+12*(12-d), 0, 132)
        f[(x == 28) & (y == 6)] = 4
        f[(x == 27) & (y == 7)] = 14
        changed = (x == 27) & (y == 6)
        f[changed] = 0
        cuts = [(30, [27]), (6, [25])]
    elif kind == "edge":
        z = 7+2*(x-16)+2*(y-16)
        f = np.where(d == 12, 14, np.where(d < 12, np.minimum(132, 23+12*(11-d)), 0))
        f = np.minimum(f, 14+4*abs(x-16)+14*abs(y-7))
        changed = (x == 16) & (y == 7)
        cuts = [(29, [16]), (30, [4]), (7, [4, 8, 12, 20, 24, 28])]
    else:
        raise ValueError("example")
    j = np.arange(768, dtype=np.int64)
    a = ((j[None, :]+7*y[:, :1])//period) % 2 * 4096
    for row, positions in cuts:
        steps = (np.array(positions)+8)*16
        a[row] = 4096*((steps[:, None] <= j).sum(0) % 2)
    check(np.ptp(a, axis=1) == 4096, "constant row")
    return z, f+changed, f, a


def integrate(h, material, shifts):
    """Independent sum of brightness steps, all 35 boxes including the exterior."""
    right = np.arange(-1, 34, dtype=np.int64)*2048+1024
    pairs = []
    for s, offset in zip((-1, 1), shifts):
        rows = []
        for heights, row in zip(h, material):
            ix = np.flatnonzero(np.diff(row))+1
            cell, r = divmod(ix, 16)
            position = ((ix-128)*128 + 16*offset +
                        s*((16-r)*heights[cell]+r*heights[cell+1]))
            check(np.diff(position) > 0, "projection order")
            overlap = np.clip(right-position[:, None], 0, 2048)
            rows.append(2048*row[0]+((row[ix]-row[ix-1])[:, None]*overlap).sum(0))
        pairs.append(rows)
    boxes = np.stack(pairs)
    raw = boxes[:, :, :-2]+6*boxes[:, :, 1:-1]+boxes[:, :, 2:]
    return ((raw+8192)//16384).astype(np.int32), boxes


def sensor_pair(kind, sign, period=41):
    plane, nominal, bad, texture = worlds(kind, period)
    shifts = (-8*sign, 8*sign)
    noise = np.zeros((2, 33, 33), np.int64)
    captures = []
    for amplitude in (nominal, bad):
        h = sign*(plane+amplitude)
        obs = observe(h, texture, shifts, noise)
        for x, y in zip(obs, integrate(h, texture, shifts)):
            check(x == y, "independent imager")
        captures.append(obs)
    for x, y in zip(*captures):
        check(x == y, "distinguishable")
    z, t, t1 = [sign*U*f[:, 8:41] for f in (plane, nominal, bad)]
    check(np.count_nonzero(t-t1) == 1 and abs(t-t1).max() == U, "single edit")
    check(orbit_gap(sign*t, C) == 0 and orbit_gap(sign*t1, C) == U, "width")
    check(orbit_gap(sign*t1, C, "trend") <= 0, "broader family")
    a, b = map(ticks, outer(captures[0][0]).envelope_m())
    for f in (t, t1):
        check((a <= z+f) & (z+f <= b), "actual enclosure")
    return z, t, t1, a, b, captures[0]


def witness(kind, sign):
    z, good, bad, a, b, (image, raw) = sensor_pair(kind, sign)
    v, support, cases = audit(z, a, b, "soft")
    check(list(support.caps) == [(sign, CENTERS.index(C))], "unique center")
    valid = grade(v, support, good, C)
    invalid = grade(v, support, bad, C, hard=False)
    check(valid["both"] == invalid["both"] == 1, "joint metrics")
    loss = abs(bad-v)-abs(bad)
    eloss = abs(diff(bad-v))-abs(diff(bad))
    if kind == "point":
        check(loss[6, 27] == 3*U//4, "point loss not reproduced")
        check((a-z if sign > 0 else z-b)[30, 27] == 35*U//4, "point anchor")
    else:
        check(eloss[7, 4] == 3*U//4, "contrast loss not reproduced")
        check((a-z if sign > 0 else z-b)[29, 16] == 91*U//4, "edge anchor")
    alt = union(cases, "soft", U)
    revised = optimum(z, alt)
    check(worst(revised, alt) == (0, 0), "robust action")
    check(worst(v, alt) != (0, 0), "width test")
    change = grade(revised, alt, bad, C)
    return dict(example=kind, sign=sign, changed_xy=[27, 6] if kind == "point" else [16, 7],
                codes_sha256=digest(image), raw_sha256=digest(raw),
                max_point_loss_ticks=str(F(int(loss.max()), U)),
                max_edge_loss_ticks=str(F(int(eloss.max()), U)),
                nominal=valid, wrong_width=invalid, refit_plus_one=change)


def pairs():
    results = []
    for kind in ("point", "edge"):
        pair = [witness(kind, sign) for sign in (1, -1)]
        check(pair[0]["nominal"] == pair[1]["nominal"], "polarity symmetry")
        results.extend(pair)
    return results


def crossing(e):
    """Return exact endpoints and two explicit feasible fields in fine units."""
    c0, c1 = C, (17, 18)
    z = (X+Y-32)*U
    lo, hi = X*0, X*0+144*U
    anchors = [(27, 30, 8*U+e), (5, 30, 0), (25, 30, 14*U), (28, 30, U), (5, 29, U)]
    for x, y, h in anchors:
        lo[y, x] = hi[y, x] = h
    # Give the box the additional property that both envelope surfaces meet the row slope.
    D = abs(np.arange(33, dtype=np.int64)[:, None]-np.arange(33))*16*U
    a = ((z+lo)[:, :, None]-D).max(1)
    b = ((z+hi)[:, :, None]+D).min(1)
    check((a <= b) & (abs(b) <= 4*T) & (abs(a) <= 4*T), "propagated box")
    fields = []
    for x, y in (c0, c1):
        f = 6*U*(np.maximum(abs(X-x), abs(Y-y)) <= 12)
        for px, py, h in anchors+[(24, 30, 10*U), (25, 29, 10*U)]:
            f[py, px] = h
        if x == 16:
            f[30, 9], f[30, 8] = 0, 4*U
            f[29:31, 4] = 4*U
        else:
            f[30, 29] = 4*U
        check((a <= z+f) & (z+f <= b), "witness containment")
        check(orbit_gap(f, (x, y)) == (e if x == 16 else 0), "exact witness slack")
        fields.append(f)
    return z, a, b, fields


def switch():
    records = []
    for e in (0, 1, U//4, U):
        z, a, b, (bad, good) = crossing(e)
        v, support, cases = audit(z, a, b, "soft")
        check(len(support.caps) == (1 if e else 2), "branch count")
        check(v[30, 9] == (6*U if e else 0) and bad[30, 9] == 0, "jump")
        check(good[30, 9] == 6*U, "upper witness")
        corrected = union(cases, "soft", e)
        check(len(corrected.caps) == 2 and optimum(z, corrected)[30, 9] == 0, "restored")
        records.append(dict(extra_m=str(F(e, T)), nominal_centers=len(support.caps),
                            loss_m=str(F(int(v[30, 9]), T))))
    return records
