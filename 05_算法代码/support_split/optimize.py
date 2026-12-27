"""Finite bipartite optimization. All public masks index each phase from zero."""
from functools import lru_cache

A, B = (1 << 49) - 1, (1 << 36) - 1


def bits(x):
    while x:
        y = x & -x
        yield y.bit_length() - 1
        x ^= y


def union(seq):
    v = 0
    for x in seq:
        v |= x
    return v


def pack(a, b):
    n, m = a.bit_count(), b.bit_count()
    return {"a": format(a, "x"), "b": format(b, "x"), "n": [n, m],
            "total": n + m, "balance": min(36*n, 49*m)}


def optimum(rows, nb=36):
    """Kuhn augmentation plus alternating reachable set. Matching + complement certify equality."""
    na = len(rows)
    owner = [-1]*nb

    def augment(i):
        for j in bits(rows[i]):
            if j not in seen:
                seen.add(j)
                if owner[j] < 0 or augment(owner[j]):
                    owner[j] = i
                    return True
        return False

    for i in range(na):
        seen = set()
        augment(i)
    matching = [[i, j] for j, i in enumerate(owner) if i >= 0]
    a = ((1 << na) - 1) ^ union(1 << i for i, j in matching)
    while True:
        b = union(rows[i] for i in bits(a))
        new = a | union(1 << owner[j] for j in bits(b))
        if new == a:
            break
        a = new
    record = pack(a, ((1 << nb) - 1) ^ b)
    if record["total"] + len(matching) != na + nb:
        raise ArithmeticError("optimality gap")
    record["matching"] = matching
    return record


def quadrant_masks(xy):
    return [0 if x == 0 or y == 0 else 1 << (int(x > 0) + 2*int(y > 0)) for x, y in xy]


def _best(pairs):
    if not pairs:
        return None
    cand = [pack(a, b) for a, b in pairs]
    return {"count": max(cand, key=lambda c: (c["total"], c["balance"], c["b"])),
            "fair": max(cand, key=lambda c: (c["balance"], c["total"], c["b"]))}


def constrained(rows, qa, qb, limit=100000):
    """Sweep B in N-major order. Resolve A at its last neighbour. Each state keeps most B."""
    na, nb = len(rows), len(qb)
    full = (1 << na) - 1
    adj = [union(1 << i for i in range(na) if rows[i] >> j & 1) for j in range(nb)]
    future = [0]*(nb + 1)
    for j in range(nb - 1, -1, -1):
        future[j] = future[j+1] | adj[j]

    @lru_cache(8192)
    def corners(mask):
        return union(qa[i] for i in bits(mask))

    free = full ^ future[0]
    states = {(0, corners(free), 0, free.bit_count()): (0, 0)}
    peak = 1
    for j, neighbors in enumerate(adj):
        after = future[j+1]
        ending = future[j] ^ after
        nxt = {}
        for (blocked, a, b, n), (m, bm) in states.items():
            for yes in (0, 1):
                ban = blocked | neighbors if yes else blocked
                kept = ending & ~ban
                key = (ban & after, a | corners(kept), b | (qb[j] if yes else 0), n + kept.bit_count())
                value = (m + yes, bm | (yes << j))
                if value > nxt.get(key, (-1, 0)):
                    nxt[key] = value
                if len(nxt) > limit:
                    return {"complete": False, "peak": len(nxt)}
        states = nxt
        peak = max(peak, len(states))
    pairs = []
    for (blocked, a, b, n), (m, bm) in states.items():
        if a == b == 15:
            am = full & ~union(adj[j] for j in bits(bm))
            if blocked or am.bit_count() != n or bm.bit_count() != m:
                raise ArithmeticError("backtrace")
            pairs.append((am, bm))
    return {"complete": True, "peak": peak, "quadrants": _best(pairs)}


def orbits(n):
    parts = {}
    for i in range(n*n):
        y, x = divmod(i, n)
        key = tuple(sorted((abs(2*x - n + 1), abs(2*y - n + 1))))
        parts[key] = parts.get(key, 0) | (1 << i)
    return tuple(parts.values())


def dihedral(rows):
    """All B orbit subsets, maximal compatible A orbits. Both phases must have off-axis points."""
    a, b = orbits(7), orbits(6)
    off_axis = union(1 << i for i in range(49) if i//7 != 3 and i % 7 != 3)
    conflict = [union(rows[i] for i in bits(o)) for o in a]
    choices = []
    for mask in range(1, 1 << len(b)):
        bm = union(b[j] for j in bits(mask))
        am = union(o for o, f in zip(a, conflict) if not f & bm)
        if am & off_axis:
            choices.append((am, bm))
    return _best(choices)
