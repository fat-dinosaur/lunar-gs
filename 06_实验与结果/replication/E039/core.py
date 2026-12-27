"""E039 published-data algebra. No camera or raw-input dependency."""
from hashlib import sha256
from math import isfinite, sqrt
from statistics import mean
import numpy as np

KS = range(-7, 8)
FACES = [m+p for m in "FTGP" for p in "ab"]
BASE = "CHJK"
CHANGES = ("CH", "CJ", "CK", "HK", "JK")
AXES = "EN"
PAIRS = ("TF", "GT", "PT", "GP")
ID = np.arange(4096)


def require(condition, *why):
    if not condition:
        raise ValueError(why)


def bits(flag):
    require(flag.shape == (4096,) and flag.dtype == bool, "mask dimensions")
    return np.packbits(flag, bitorder="little").tobytes().hex()


def places(s):
    flag = np.unpackbits(np.frombuffer(bytes.fromhex(s), np.uint8), bitorder="little").view(bool)
    require(bits(flag) == s, "mask coding")
    return ID[flag]


def digest(indices):
    return sha256(np.asarray(indices, "<i4").tobytes()).hexdigest()


def quad(ix):
    return np.bincount((ix % 64 >= 32).astype(int) + 2*(ix >= 2048), minlength=4).tolist()


def eligible(a, b):
    return len(a) == len(b) and len(a) >= 128 and min(quad(a) + quad(b)) >= 16


def ordered(ix, axis):
    require(axis in AXES, "axis")
    return np.sort(ix) if axis == "N" else ix[np.argsort((ix % 64)*64 + ix//64)]


def mapping(a, b, axis):
    """Full lookup. -1 is never a valid target. Floor first, then change sign."""
    require(len(a) == len(b), "marginal counts")
    p = np.full(4096, -1, int)
    p[ordered(a, axis)] = np.roll(ordered(b, axis), -(len(b)//2))
    require(np.array_equal(np.sort(p[a]), np.sort(b)), "bijection")
    return p


def transition(o, t, axis):
    po, pt = mapping(o, o, axis), mapping(t, t, axis)
    require(np.all(po[t] >= 0), "non-nested support")
    d = t[np.isin(po[t], t)]
    r = np.sort(po[d])
    pb = mapping(d, r, axis)
    legs = {"old": (d, po[d]), "D": (d, d), "R": (r, r),
            "swap": (d, pt[d]), "bridge": (d, pb[d])}
    meta = dict(outer=len(o), inner=len(t), D=len(d), R=len(r),
                xor=len(np.setxor1d(d, r)), shared=int(np.sum(po[t] == pt[t])),
                bridge_self=int(np.sum(pb[d] == d)))
    require(meta["shared"] <= len(d) and not np.any(pt[d] < 0), "survival")
    return legs, meta


def graph(masks):
    require(set(masks) == set(BASE), "mask names")
    ix = {s: places(masks[s]) for s in BASE}
    edges, counts = {}, {}
    for s, a in ix.items():
        edges[s+"I"] = (a, a)
        for axis in AXES:
            edges[s+axis] = (a, mapping(a, a, axis)[a])
    for o, t in CHANGES:
        for axis in AXES:
            key = o+t+axis
            legs, counts[key] = transition(ix[o], ix[t], axis)
            edges.update({key+"."+name: edge for name, edge in legs.items()})
    return edges, counts


def moments(signals, edges):
    # Nothing per pixel or absolute-intensity means leave this function.
    require(signals.shape == (2, 8, 4096) and np.isfinite(signals).all(), "signals")
    result = {}
    for tag, (a, b) in edges.items():
        if not len(a):
            result[tag] = None
            continue
        u, v = signals[0][:, a], signals[1][:, b]
        u, v = u-u.mean(axis=1, keepdims=True), v-v.mean(axis=1, keepdims=True)
        result[tag] = np.stack([(u*u).mean(1), (v*v).mean(1), (u*v).mean(1)], axis=1).tolist()
    return result


def score(edge, table):
    a, b = edge
    ok = eligible(a, b)
    require((not len(a)) == (table is None) and len(a) == len(b), "missing moment")
    rho = [None]*8
    if table is not None:
        require(np.shape(table) == (8, 3), "moment layout")
        for j, (u, v, c) in enumerate(table):
            require(all(map(isfinite, (u, v, c))) and min(u, v) >= 0 and
                    abs(c) <= sqrt(u*v)*(1+1e-12), "bad covariance")
            if ok and sqrt(min(u, v)) >= .003:
                rho[j] = max(-1., min(1., c/sqrt(u*v)))
    result = dict(n=len(a), space=int(ok))
    for i, name in enumerate("FTGP"):
        p = rho[2*i:2*i+2]
        result[name+"a"], result[name+"b"] = p
        result[name] = min(p) if None not in p else -1.
        result[name+"_ok"] = int(None not in p)
    for l, r in PAIRS:
        result[l+r] = result[l]-result[r]
        result[l+r+"_ok"] = result[l+"_ok"] * result[r+"_ok"]
    return result


def paired(rows, pair):
    good = [r[pair] for r in rows if r[pair+"_ok"]]
    l, r = pair
    missing = sum(not (z[l+"_ok"] or z[r+"_ok"]) for z in rows)
    return dict(n=len(rows), space=sum(z["space"] for z in rows),
                all=mean(z[pair] for z in rows), common=len(good),
                both=mean(good) if good else None, both_missing=missing,
                one_missing=len(rows)-len(good)-missing,
                wins=sum(d > 0 for d in good), losses=sum(d < 0 for d in good),
                ties=good.count(0.), up_all=sum(z[pair] > 0 for z in rows))


def matched(tab, keys, pair):
    ix = [k for k in KS if all(tab[k][t][pair+"_ok"] for t in keys)]
    return dict(k=ix, n=len(ix), means={t:mean(tab[k][t][pair] for k in ix) if ix else None
                                        for t in keys})


def verdict(enough, passed):
    return ("pass" if passed else "fail") if enough else "insufficient"


def decisions(tab, pair):
    require(sorted(tab) == list(KS), "15 windows")
    st = {t:paired([tab[k][t] for k in KS], pair) for t in tab[0]}
    masks, fixed = {}, {}
    for s in BASE:
        a, e, n = (st[s+t] for t in "IEN")
        require(a["common"] == e["common"] == n["common"], "permutation changed eligibility")
        capable = a["common"] >= 9
        original = a["all"] > 0 and (a["both"] or 0) > 0 and a["up_all"] >= 9
        higher = a["all"] > max(e["all"], n["all"])
        masks[s] = dict(identity=a, east=e, north=n, original=original, above_axes=higher,
                        gate=verdict(capable, original and higher and a["wins"] >= 9))
    for o, t in CHANGES:
        tests = {}
        for axis in AXES:
            key = o+t+axis
            old, d, r, swap, bridge = [key+"."+v for v in ("old", "D", "R", "swap", "bridge")]
            three = matched(tab, [old, d, r], pair)
            decomp = matched(tab, [o+axis, old, bridge, swap, t+axis], pair)
            enough = three["n"] >= 9
            passes = all(st[v]["all"] > max(0, st[old]["all"]) and
                         (st[v]["both"] or 0) > 0 and st[v]["wins"] >= 9 and
                         three["n"] > 0 and three["means"][v] > three["means"][old]
                         for v in (d, r))
            tests[axis] = dict(gate=verdict(enough, passes), joint=three, decomposition=decomp,
                               **{v.split(".")[1]:st[v] for v in (old, d, r, swap, bridge)})
        statuses = [v["gate"] for v in tests.values()]
        fixed[o+t] = dict(gate=verdict("insufficient" not in statuses, statuses == ["pass"]*2),
                          **tests)
    return dict(reordered=masks, fixed=fixed)
