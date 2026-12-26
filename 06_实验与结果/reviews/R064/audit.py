"""R064. Independent E019 audit on formulas, artificial inputs and four development groups."""
import os
import sys
from pathlib import Path
from fractions import Fraction
from itertools import product
import json

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/f) for f in ("01_基础知识", "04_月球数据", "05_算法代码",
                                     "06_实验与结果/replication/E019")]
import numpy as np
from predict19 import infer
from paired_relief import generate
from shape_evidence import support

T = 1 << 40
U = T//64
Y, X = np.indices((33, 33), dtype=np.int64)
SIDES = [12, 20, 8, 24, 4, 28]
C = list(product(range(14, 19), repeat=2))
BRANCH = ("trend", "soft", "registered")
METHODS = ("direct1", *BRANCH)


def require(condition, why):
    if not np.all(condition):
        raise AssertionError(why)


def ticks(a):
    v = (a*T).astype(np.int64)
    require(v/T == a, "off lattice")
    return v


def dif(a):
    return a[..., SIDES]-a[..., [16]]


def d4(v):
    """All dihedral images of the last two axes."""
    for k in range(4):
        t = np.rot90(v, k, axes=(-2, -1))
        yield t
        yield t[..., ::-1]


def shapes():
    """Indicator sums of nested open balls, not radius clipping or square roots."""
    axes = [range(2), range(11, 14), range(2, 4), range(10, 13), range(-3, 4), range(-3, 4), range(4, 7)]
    params = list(product(*axes))
    require(tuple(params) == support.PARAMS and len(params) == 5292, "parameter labels")
    require(tuple(C) == support.CENTERS and support.SIGNS == (-1, 1), "center or sign order")
    y, x = np.indices((37, 37))-18
    d = np.maximum(abs(x), abs(y))
    maps = np.empty((len(params), 37, 37), np.int16)
    spill = 0
    for i, (square, radius, top, weight, a, b, small) in enumerate(params):
        def ball(p, q, r, box):
            return (abs(p) < r) & (abs(q) < r) if box else p*p+q*q < r*r
        main = sum(ball(x, y, r, square).astype(np.int16) for r in range(top+1, radius+1))
        sub = sum(ball(x-a, y-b, r, not square).astype(np.int16) for r in range(1, small+1))
        h = weight*main+(14-weight)*sub
        base = ball(x, y, radius, square)
        require((h[base] > 0).all() and (h[d >= radius] == 0).all(), "bounding square")
        spill += int((h[~base] > 0).any())
        maps[i] = h
    data, _, _, sums = support.templates()
    require(data.transpose(2, 0, 1) == maps, "template values")
    require(maps[:, x*x+y*y <= 4].sum(1) == sums, "template disk sums")
    require(len({m.tobytes() for m in maps}) == len(params), "template collision")
    require(maps[:, d >= 13] == 0, "nonzero exterior")
    require(maps.min() == 0 and maps.max()+96 <= 256, "height out of range")
    gradient, rise = 0, 0
    for v in (maps, maps.transpose(0, 2, 1)):
        for half in (v[:, :, 18:], v[:, :, 18::-1]):
            delta = np.diff(half, axis=-1)
            gradient = max(gradient, int(abs(delta).max()))
            rise = max(rise, int(delta.max()))
    require(gradient <= 14 and rise <= 4, "slope or rise")
    span = np.zeros_like(d)
    for transformed in d4(maps):
        span = np.maximum(span, (maps-transformed).max(0))
    require(span <= np.clip(36-4*d, 8, 24), "symmetry envelope")
    return np.ascontiguousarray(maps[:, 6:31, 6:31].transpose(1, 2, 0)), dict(
        unique_per_center=len(params), beyond_main_ball=spill, signed_total=2*len(C)*len(params),
        min_disk_sum=int(sums.min()), max_disk_sum=int(sums.max()), peak=int(maps.max()),
        slope=gradient, rise=rise, d4_by_radius=[int(span[d == k].max()) for k in range(14)])


def geometry(k):
    x, y = C[k]
    return (X-x)**2+(Y-y)**2 <= 4, np.maximum(abs(X-x), abs(Y-y))


def template_check(z, lo, hi, rec, bank):
    """All signed parameter masks and exact four support fields."""
    caps = {}
    inner = np.indices((25, 25))-12
    sums = bank[(inner**2).sum(0) <= 4].sum(0)
    fields = [np.full((33, n), a, dtype=np.int64) for n, a in
              ((33, 999), (33, -999), (6, 999), (6, -999))]
    for sign_idx, sign in enumerate((-1, 1)):
        l, u = (lo-z, hi-z) if sign > 0 else (z-hi, z-lo)
        for k, (x, y) in enumerate(C):
            _, d = geometry(k)
            sel = np.s_[y-12:y+13, x-12:x+13]
            test = np.zeros(5292, bool)
            if u.min() >= 0 and not (l[d > 12] > 0).any():
                # Compare in original ticks, avoid the predictor's ceil and uint8 bounds.
                test[:] = True
                for p, q in zip(*np.nonzero((l[sel] > 0) | (u[sel] < 144*U))):
                    vals = bank[p, q].astype(np.int64)*U
                    test &= (vals >= l[sel][p, q]) & (vals <= u[sel][p, q])
                    if not test.any():
                        break
            require(test == rec.support.mask[sign_idx, k], "incomplete template mask")
            if not test.any():
                continue
            caps[sign, k] = int(sums[test].max())*U
            # Construct the signed fields before taking the differences.
            vals = np.zeros((33, 33, test.sum()), np.int16)
            vals[sel] = sign*bank[:, :, test]
            delta = vals[:, SIDES, :]-vals[:, [16], :]
            for i, row in enumerate((vals, vals, delta, delta)):
                op = np.minimum if i % 2 == 0 else np.maximum
                fields[i] = op(fields[i], op.reduce(row, axis=-1))
    require(caps == rec.support.branches, "template caps")
    for v, out in zip(fields, (rec.support.low, rec.support.high, rec.support.dl, rec.support.dh)):
        require(v*U == out, "template support")
    return int(rec.support.mask.sum())


def endpoint(field, fee, transposed):
    """Relax actual local inequalities on the FULL field, no shortest path formula."""
    v = field.copy()
    for iteration in range(730):
        last = v.copy()
        for axis in (0, 1):
            for step in (-1, 1):
                near = np.arange(16, 16+step*16, step)
                t = v if axis == 0 else v.T
                a, b = (4, 14) if not transposed else (14, 4)
                t[near+step] = np.minimum(t[near+step], t[near]+a*U)
                t[near] = np.minimum(t[near], t[near+step]+b*U)
        low = v.copy()
        for rot in d4(v):
            low = np.minimum(low, rot+fee)
        v = low
        if np.array_equal(v, last):
            return v
    raise AssertionError("closure did not converge")


def continuous_check(z, lo, hi, rec):
    """Independent 33x33 centered propagation including exterior zeros."""
    d = np.maximum(abs(X-16), abs(Y-16))
    toll = np.clip(36-4*d, 8, 24) if rec.family == "soft" else 24
    caps = {}
    fields = []
    for sign in (-1, 1):
        l, u = (lo-z, hi-z) if sign > 0 else (z-hi, z-lo)
        if u.min() < 0:
            continue
        for k, (x, y) in enumerate(C):
            disk, rad = geometry(k)
            if (l[rad >= 13] > 0).any():
                continue
            crop = np.s_[y-12:y+13, x-12:x+13]
            # Embed in zeros with an explicit 4-cell collar in every direction.
            a = np.zeros_like(z)
            b = np.zeros_like(z)
            a[4:29, 4:29] = np.maximum(0, l[crop])
            b[4:29, 4:29] = u[crop]
            bottom, top = -endpoint(-a, toll*U, True), endpoint(b, toll*U, False)
            if (bottom > top).any():
                continue
            p, q = np.zeros_like(z), np.zeros_like(z)
            p[crop], q[crop] = bottom[4:29, 4:29], top[4:29, 4:29]
            caps[sign, k] = int(q[disk].sum())
            if sign < 0:
                p, q = -q, -p
            fields.append((p, q, p[:, SIDES]-q[:, [16]], q[:, SIDES]-p[:, [16]]))
    require(caps == rec.support.branches, "continuous caps or centers")
    for i, out in enumerate((rec.support.low, rec.support.high, rec.support.dl, rec.support.dh)):
        op = np.minimum if i % 2 == 0 else np.maximum
        value = op.reduce([v[i] for v in fields])
        if i >= 2:
            # Distance clipping by a nonnegative path cannot change the protected endpoint.
            clip = np.maximum if i == 2 else np.minimum
            value, out = clip(value, 0), clip(out, 0)
        require(value == out, "continuous action support")


def action_check(z, rec):
    """Use row distances from repeated min-plus squaring, including the zero anchor."""
    sup = rec.support
    cost = np.full((33, 34, 34), 1 << 49, np.int64)
    col = np.arange(33)
    cost[:, 33, :33] = np.maximum(0, sup.low)
    cost[:, :33, 33] = np.maximum(0, -sup.high)
    cost[:, 16, SIDES] = np.maximum(0, sup.dl)
    cost[:, SIDES, 16] = np.maximum(0, -sup.dh)
    cost[:, col[:-1], col[1:]] = T//4-np.diff(z, axis=1)
    cost[:, col[1:], col[:-1]] = T//4+np.diff(z, axis=1)
    cost[:, np.arange(34), np.arange(34)] = 0
    for _ in range(6):
        cost = (cost[:, :, :, None]+cost[:, None, :, :]).min(2)
    v = ticks(rec.height_m)-z
    require(v == cost[:, 33, :33]-cost[:, :33, 33], "action not maximal")
    p = np.column_stack((v, np.zeros(33, np.int64)))
    require(p[:, None, :]-p[:, :, None] <= cost, "infeasible action")
    require(abs(z+v) <= 4*T, "height limit")
    ratios = []
    for (sign, k), cap in sup.branches.items():
        disk, d = geometry(k)
        require(v[(d == 13) | (d == 14)] == 0, "ring movement")
        num = int(v[disk].sum())*sign
        require(0 <= num <= cap, "invalid numerator")
        if cap:
            ratios.append(Fraction(num, cap))
    require(min(ratios, default=None) == rec.guaranteed_fraction, "pre-seal ratio")
    return v


def gate(v, cert):
    """Predicted joint predicate; no true inputs."""
    height = 50*int(abs(v).sum()) >= 1089*T
    moved = np.count_nonzero(v) >= 55
    contrast = 100*int(abs(dif(v)).sum()) >= 198*T
    return bool(height and moved and contrast and cert is not None and cert >= Fraction(1, 4))


def evidence(initial, codes, bank):
    lo, hi, records = infer(codes, initial)
    z, lo, hi = map(ticks, (initial, lo, hi))
    for method in ("trend", "soft"):
        continuous_check(z, lo, hi, records[method])
    count = template_check(z, lo, hi, records["registered"], bank)
    before = {}
    last = np.zeros_like(z)
    prev = Fraction(0)
    for name in METHODS:
        rec = records[name]
        v = action_check(z, rec)
        cert = rec.guaranteed_fraction
        require(abs(v) >= abs(last), "pointwise order")
        if name != "direct1":
            require(cert >= prev, "nested guarantee")
            prev = cert
        before[name] = (v, gate(v, cert))
        last = v
    return z, lo, hi, records, count, before


def verify(data, world, bank):
    z, lo, hi, records, count, before = data
    t = ticks(world["truth_m"])
    x, y = world["metadata"]["center_xy"]
    k = C.index((x, y))
    disk, d = geometry(k)
    ring = (d == 13) | (d == 14)
    sign = -1 if world["level"].endswith("pit") else 1
    meta = world["metadata"]
    sx, sy = meta["satellite_xy"]
    j = support.PARAMS.index((int(meta["shape"] == "square"), meta["radius_m"],
                              meta["cap_radius_m"], meta["main_weight_64"],
                              sx-x, sy-y, meta["satellite_radius_m"]))
    require(records["registered"].support.mask[int(sign == 1), k, j], "lost true template")
    built = np.zeros_like(t)
    built[y-12:y+13, x-12:x+13] = bank[:, :, j].astype(np.int64)*U
    require(t == z+sign*built, "template mismatch")
    require((lo <= t) & (t <= hi), "truth outside box")
    require((t-z)[ring] == 0, "true ring")
    amp = sign*int((t-z)[disk].sum())
    require(amp >= 13*80*U, "true signal")
    summary = dict(level=world["level"], compatible=count)
    for name, (v, predicted) in before.items():
        rec = records[name]
        diff, target = dif(v), dif(t-z)
        for a, r in ((v, t-z), (diff, target)):
            require((np.minimum(0, r) <= a) & (a <= np.maximum(0, r)), "onefold violation")
        dh = int(abs(t-z).sum()-abs(t-z-v).sum())
        dc = int(abs(target).sum()-abs(target-diff).sum())
        require(dh == int(abs(v).sum()) and dc == int(abs(diff).sum()), "gain identity")
        if name == "direct1":
            continue
        require((sign, C.index((x, y))) in rec.support.branches, "lost true branch")
        r = Fraction(sign*int(v[disk].sum()), amp)
        cert = rec.guaranteed_fraction
        require(0 <= cert <= r <= 1, "invalid ratio")
        actual = (50*dh >= 1089*T and np.count_nonzero(v) >= 55 and 100*dc >= 198*T and r >= Fraction(1, 4))
        require(predicted == (actual and cert >= Fraction(1, 4)), "blind joint gate mismatch")
        summary[name] = [len(rec.support.branches), int(cert >= Fraction(1, 4)), int(actual), int(predicted)]
    return summary


def development(bank):
    rows = []
    for group in range(4):
        for scene in generate(bytes(range(32)), group):
            blind = evidence(scene["initial_m"], scene["codes"], bank)
            rows.append(dict(group=group, **verify(blind, scene, bank)))
    votes = {}
    for name in BRANCH:
        blocks = np.array([r[name] for r in rows]).reshape(4, 8, 4)[:, :4, 1:]
        votes[name] = dict(scenes=blocks.sum((0, 1)).tolist(), groups=blocks.min(1).sum(0).tolist())
    return dict(order=["signed_centers", "cert", "actual", "joint"], strong_totals_without_centers=votes, rows=rows)


if __name__ == "__main__":
    bank, templates = shapes()
    print(json.dumps(dict(templates=templates, development=development(bank)), sort_keys=True, indent=2))
