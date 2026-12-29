"""R300 score-side audit only. No estimator training or truth-informed predictions."""
import csv
from hashlib import sha256
import io

import numpy as np

from replay import ARMS, CACHE, D, HERE, SUITES, peak, records

FEES = (0., .003)
FAMILIES = ("open", "zero", "far", "fee", "base", "weighted", "actual")
ONE = "one"


def save(name, rows):
    assert rows
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.16g}" if isinstance(v, (float, np.floating)) else v
                         for k, v in row.items()})
    data = buf.getvalue().encode("ascii")
    (CACHE / name).write_bytes(data)
    if (HERE / name).exists():
        assert data == (HERE / name).read_bytes().replace(b"\r\n", b"\n"), name
    print(name, len(rows), sha256(data).hexdigest())


def cases(suite):
    for i in range(SUITES[suite]):
        with np.load(CACHE / f"{suite}-{i}.npz", allow_pickle=False) as data:
            x = dict(data)
        assert len(x["y"]) == 48*68
        assert (x["views"] == 1).any() == (i >= 2)
        assert (x["y"] >= 2).all() and (x["y"] <= 14).all()
        x["i"] = np.full_like(x["views"], i)
        yield x


def merge(cases):
    return {k: np.concatenate([x[k] for x in cases]) for k in cases[0]}


def crop(x, mask):
    return {k: a[mask] for k, a in x.items()}


def allowed(x, policy):
    h = x["none"][:, None]
    q = x["joint"].min(1, keepdims=True)
    if policy == "open":
        return np.ones_like(x["joint"], bool)
    cost = x["side"]
    if policy in ("fee", "base"):
        cost = cost+.003
    if policy in ("weighted", "actual"):
        cost = x["cap" if policy == "weighted" else "price"]
    assert policy in FAMILIES
    direction = (D < h) if policy in ("far", "base", "weighted", "actual") else D != h
    return (D == h) | (direction & (cost < q))


def error(x, mask):
    return np.where(mask, abs(D-x["y"][:, None]), np.inf).min(1)


def bad(e):
    return int((e > 1).sum())


def member(mask, d):
    return mask[np.arange(len(d)), (2*d-4).astype(int)]


def compare(row, **actual):
    for k, value in actual.items():
        tol = 5.01e-11 if isinstance(value, (float, np.floating)) else 0.
        assert abs(float(row[k])-value) <= tol, (row, k, value)


def verify(suite, scenes):
    """Cross-check published rows after independent reconstruction."""
    for i, data in [*enumerate(scenes), ("pool", merge(scenes))]:
        x = crop(data, data["views"] == 1)
        if not len(x["y"]):
            continue
        ref = lambda name: [r for r in records(name) if r["suite"] == suite and r["scene"] == str(i)]
        y, seed = x["y"], x["none"]
        rev = abs(x["reverse"]-y)
        wit = abs(x["witness"]-y)
        q = x["joint"].min(1)
        bounds = ref("bounds.csv")
        assert len(bounds) == 4
        for r in bounds:
            fee = float(r["fee"])
            far = bool(int(r["far_only"]))
            policy = {(.003, True): "base", (.003, False): "fee", (0., True): "far",
                      (0., False): "zero"}[fee, far]
            ok = allowed(x, policy)
            low = error(x, ok)
            extra = (~ok) & (x["side"]+fee < q[:, None]+1.e-12)
            if far:
                extra &= D < seed[:, None]
            assert not extra.any()
            compare(r, n=len(y), extra_labels=0, extra_improved=0, min_bad=bad(low),
                    min_px=low.mean(), reverse_bad=bad(rev), reverse_px=rev.mean(),
                    witness_bad=bad(wit), witness_px=wit.mean(),
                    reverse_saves=int(((low > 1) & (rev <= 1)).sum()))

        good = abs(D-y[:, None]) <= 1
        b, p = [np.where(good, x[k], np.inf).min(1) for k in ("side", "price")]
        group = np.select([b >= q, b+.003 >= q, p >= q, wit > 1], [0, 1, 2, 3], 4)
        near = seed-y > 1
        assert ((group[near] == 4) == (wit[near] <= 1)).all()
        ties = np.minimum.reduce([abs(b-q), abs(b+.003-q), abs(p-q)]) <= 1.e-12
        admission = ref("admission.csv")
        assert len(admission) == 3
        for r in admission:
            idx = dict(near=near, miss=near & (wit > 1),
                       rescued=near & (wit > 1) & (rev <= 1))[r["subset"]]
            names = ("path", "fee", "support", "competing", "repaired")
            counts = dict(zip(names, np.bincount(group[idx], minlength=5), strict=True))
            compare(r, n=idx.sum(), near_tie=ties[idx].sum(),
                    competitor_nearer=((group[idx] == 3) & (x["pick"][idx] > seed[idx])).sum(),
                    **counts)


def margins(x):
    h = x["none"][:, None]
    q = x["joint"].min(1, keepdims=True)
    alt = D != h
    assert (q <= .215).all() and .004*np.log(1.e30) > .215
    out = dict(s_max=x["max_support"].max(), u_max=x["upper"].max(),
               joint_margin=(x["joint"]-q)[alt].min(),
               error_cut_margin=abs(abs(x["y"][:, None]-D)-1).min())
    for name, cost in zip(("zero", "fee", "weighted", "actual"),
                          [x["side"], x["side"]+.003, x["cap"], x["price"]], strict=True):
        out[name+"_gap"] = abs(cost-q)[alt].min()
        assert out[name+"_gap"] > 1.e-12
    return out


def rank(suite, area, x):
    y = x["y"]
    fine = abs(x["none"]-y) <= .5
    last = None
    for name in FAMILIES:
        mask = allowed(x, name)
        assert mask.any(1).all()
        if name not in ("fee",) and last is not None:
            assert not (mask & ~last).any()
        last = mask
        if name != "open":
            for arm in ("witness", "panel", "unseen", "free"):
                if arm == "free" and name in ("far", "base", "weighted", "actual"):
                    continue
                if arm != "witness" and name == "actual" or arm == "unseen" and name == "weighted":
                    continue
                assert member(mask, x[arm]).all(), arm
        low = error(x, mask)
        inside = member(mask, x["reverse"])
        replay = D[np.where(mask, x["rev"], np.inf).argmin(1)]
        assert (replay[inside] == x["reverse"][inside]).all()
        e = abs(replay-y)
        assert (e >= low).all()
        rev = abs(x["reverse"]-y)
        yield dict(suite=suite, area=area, family=name, n=len(y),
                   labels=mask.sum(), oracle_bad=bad(low), oracle_px=low.mean(),
                   reverse_out=(~inside).sum(), reverse_out_good=((~inside) & (rev <= 1)).sum(),
                   forced_bad_saved=((low > 1) & (rev <= 1)).sum(),
                   reverse_bad_beatable=((low <= 1) & (rev > 1)).sum(),
                   restricted_bad=bad(e), restricted_px=e.mean(),
                   restricted_fine_delta_px=(e-abs(x["none"]-y))[fine].mean())


def arms(suite, area, x):
    zero = allowed(x, "zero")
    y = x["y"]
    ref = {r["arm"]: r for r in records("scores.csv")
           if r["scene"] == "pool" and r["suite"] == suite and r["area"] == area}
    assert len(ref) == len(ARMS)
    for a in ARMS:
        out = ~member(zero, x[a])
        e = abs(x[a]-y)
        compare(ref[a], n=len(y), mae_px=e.mean(), bad=bad(e))
        yield dict(suite=suite, area=area, arm=a, n=len(y), bad=bad(e), mae_px=e.mean(),
                   outside_zero=out.sum(), outside_good=(out & (e <= 1)).sum())


def main():
    stats, controls, witnesses = [], [], []
    for suite in SUITES:
        scenes = list(cases(suite))
        verify(suite, scenes)
        full = merge(scenes)
        for area, x in (("all", full), (ONE, crop(full, full["views"] == 1))):
            stats.append(dict(suite=suite, area=area, **margins(x)))
            controls.extend(rank(suite, area, x))
            witnesses.extend(arms(suite, area, x))
    save("margins.csv", stats)
    save("controls.csv", controls)
    save("membership.csv", witnesses)
    peak()


if __name__ == "__main__":
    main()
