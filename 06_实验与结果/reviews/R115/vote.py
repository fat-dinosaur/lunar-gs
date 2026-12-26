"""R115. Group-level E026 inference without SciPy or the original scorer."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb, fsum

from measure import FAMILIES, FLAGS, METHODS, NUMERIC, REGIMES, require

EVENTS = ("useful", "central", "shape")
RIVALS = ("calibrated", "segment", "no_phase")


def tail(won, lost):
    n = won+lost
    require(0 <= won <= n, "pair counts")
    return Fraction(sum(comb(n, k) for k in range(won, n+1)), 2**n)


def upper(fails, n):
    require(0 <= fails <= n and n > 0, "risk counts")
    if fails == n:
        return 1.
    lo, hi = 0., 1.
    for _ in range(60):
        p = (lo+hi)/2
        cdf = fsum(comb(n, k)*p**k*(1-p)**(n-k) for k in range(fails+1))
        if cdf > .05:
            lo = p
        else:
            hi = p
    return hi


def index(rows, n):
    require(n in (4, 64), "batch size")
    worlds = {}
    seen = set()
    for r in rows:
        key = (r["group"], r["family"], r["regime"])
        need = worlds.setdefault(r["case"], key)
        require(need == key, "case label changed")
        item = key+(r["method"],)
        require(item not in seen, "repeated method")
        seen.add(item)
    require(seen == set(product(range(n), FAMILIES, REGIMES, METHODS)), "world coverage")
    require(set(worlds) == {f"{i:04d}" for i in range(12*n)}
            and len(set(worlds.values())) == 12*n, "anonymous ids")


def aggregate(rows, n):
    index(rows, n)
    hard = defaultdict(list)
    safety = defaultdict(list)
    for row in rows:
        g, m, r = row["group"], row["method"], row["regime"]
        if m == "full":
            safety[g, r].append(row)
        if row["family"] != "smooth" and r in ("middle", "stress"):
            hard[g, m].append(row)
    votes = {k: {m: set() for m in METHODS} for k in EVENTS}
    groups, support = [], []
    for g in range(n):
        record = {"group": g}
        for r in REGIMES:
            s = safety[g, r]
            require(all(t["gap"] in (0, 1) for t in s), "missing safety decision")
            record[r+"_failure"] = int(any(t["worse"] or t["gap"] for t in s))
            record[r+"_miss"] = int(any(t["miss"] for t in s))
        for m in METHODS:
            sub = hard[g, m]
            hits = {k: {t["case"] for t in sub if t[k]} for k in EVENTS}
            require(hits["central"] | hits["shape"] <= hits["useful"], "missing same-scene gate")
            for k, ids in hits.items():
                if len(ids) >= 2:
                    votes[k][m].add(g)
                record[f"{m}_{k}_count"] = len(ids)
                record[f"{m}_{k}"] = int(g in votes[k][m])
            record[m+"_lossy"] = sum(t["lossy"] for t in sub)
            if m == "full":
                both = hits["central"] & hits["shape"]
                extra = dict(group=g, **{k: "|".join(sorted(v)) for k, v in hits.items()},
                             joint="|".join(sorted(both)), n_joint=len(both),
                             same_group=int(min(len(hits[k]) for k in EVENTS) >= 2),
                             lossy=record[m+"_lossy"])
                for k in EVENTS:
                    extra[k+"_families"] = len({t["family"] for t in sub if t[k]})
                support.append(extra)
        groups.append(record)
    return groups, votes, support


def decision(groups, votes, dev):
    n = len(groups)
    fails = sum(g["stress_failure"] for g in groups)
    u = upper(fails, n)
    pairs = {}
    full = votes["useful"]["full"]
    for m in RIVALS:
        rival = votes["useful"][m]
        pairs[m] = dict(gained=sorted(full-rival), lost=sorted(rival-full),
                        net=len(full)-len(rival), ties=n-len(full ^ rival))
    won, lost = (len(pairs["calibrated"][k]) for k in ("gained", "lost"))
    p = tail(won, lost)
    test = dict(gained=won, discordant=won+lost, p=float(p),
                reject=None if dev or u > .05 else p <= Fraction(1, 20))
    counts = {k: {m: len(v) for m, v in by.items()} for k, by in votes.items()}
    passes = None if dev else dict(H1=u <= .05, H2=len(full) >= 32 and won-lost >= 16,
                                   H3=counts["central"]["full"] >= 24, H4=counts["shape"]["full"] >= 16,
                                   H5=pairs["segment"]["net"] >= 8, H6=pairs["no_phase"]["net"] >= 4)
    return dict(failures=fails, upper=u, votes=counts, pairs=pairs, sign=test, passed=passes)


def stats(rows):
    n = len(rows)
    require(n > 0, "empty stratum")
    totals = {}
    for col in FLAGS:
        available = [r[col] for r in rows if r[col] != ""]
        totals[col] = sum(available) if len(available) == n else None
    return dict(n=n, **totals, **{c: fsum(r[c] for r in rows)/n for c in NUMERIC})


def evaluate(rows, dev):
    n = 4 if dev else 64
    groups, votes, support = aggregate(rows, n)
    summary = dict(id="E026", split="development" if dev else "evaluation", n=n,
                   scenes=n*12, rows=len(rows), **decision(groups, votes, dev))
    partitions = defaultdict(list)
    for row in rows:
        r, f, m = row["regime"], row["family"], row["method"]
        partitions[r, f, m].append(row)
        partitions[r, "all", m].append(row)
        if f != "smooth" and r != "nominal":
            partitions[m].append(row)
    summary["relief"] = {m: stats(partitions[m]) for m in METHODS}
    summary["details"] = {}
    for r in REGIMES:
        detail = {f: {m: stats(partitions[r, f, m]) for m in METHODS} for f in ("all",)+FAMILIES}
        for key in ("failure", "miss"):
            detail[key+"_groups"] = sum(g[r+"_"+key] for g in groups)
        summary["details"][r] = detail
    return groups, summary, support
