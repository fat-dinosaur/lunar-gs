"""R234. Exact finite examples and a read-only E043 summary check, standard library only."""
import csv
import hashlib
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import ceil, floor, prod
from pathlib import Path
from statistics import mean


def composite(z, a, *, stop=0):
    trans, moment = Q(1), Q(0)
    for depth, alpha in zip(z, a, strict=True):
        if trans * (1 - alpha) < stop:
            break
        moment += depth * alpha * trans
        trans *= 1 - alpha
    return (moment / (1 - trans) if trans != 1 else None), 1 - trans


def span(z, a):
    """One pass on an already depth-sorted list. Zero mass is missing."""
    mass = lag = gap = Q(0)
    last = z[0]
    for depth, alpha in zip(z, a, strict=True):
        lag += (depth - last) * mass
        gap += alpha * lag
        lag *= 1 - alpha
        mass += alpha * (1 - mass)
        last = depth
    return gap / mass if mass else None


def enumerate_hits(z, a):
    mass = near = far = Q(0)
    for hits in product((0, 1), repeat=len(z)):
        values = [x for x, h in zip(z, hits) if h]
        if not values:
            continue
        p = prod(x if h else 1 - x for x, h in zip(a, hits))
        mass += p
        near += p * min(values)
        far += p * max(values)
    return near / mass, far / mass, mass


def check(z, a):
    n = len(z)
    N, A = composite(z, a)
    R, B = composite(z[::-1], a[::-1])
    G = span(z, a)
    if not any(a):
        assert A == B == 0 and N is R is G is None
        return
    assert (N, R, A) == enumerate_hits(z, a) and A == B and R - N == G
    U, M = mean(z), sum(x * t for x, t in zip(z, a)) / sum(a)
    if len({x for x, t in zip(z, a) if t}) > 1:
        assert N < M < R
    else:
        assert N == M == R

    left = right = cross = Q(0)
    for k in range(1, n):
        d = z[k] - z[k-1]
        L = 1 - prod(1 - x for x in a[:k])
        H = 1 - prod(1 - x for x in a[k:])
        left += d * (L / A - Q(k, n))
        right += d * (Q(k, n) - 1 + H / A)
        cross += d * L * H
    assert (left, right, cross) == (U-N, R-U, A*G)

    def weighted_spans(r):
        return sum((z[c[-1]] - z[c[0]]) * prod(a[i] for i in c)
                   for c in combinations(range(n), r))
    e = weighted_spans(2) - A * G
    assert 0 <= e <= weighted_spans(3)
    if n <= 3:
        assert e == weighted_spans(3)
    for order in (range(n), range(n-1, -1, -1)):
        moment = sum(a[j] * (z[j]-M) * sum(a[i] for i in order[:k])
                     for k, j in enumerate(order))
        err = A * ((N if order[0] == 0 else R)-M) + moment
        triples = sum(prod(t) for t in combinations(a, 3))
        assert abs(err) <= (z[-1]-z[0]) * triples
    for t in (Q(10), Q(13), (N+R)/2, M):
        assert ((N-t)**2 + (R-t)**2)/2 == ((N+R)/2-t)**2 + G**2/4
        assert (abs(N-t)+abs(R-t))/2 == max(abs((N+R)/2-t), G/2)


def examples():
    z = (10, 12)
    for a, n, r in [
        ((Q(1, 5), Q(4, 5)), Q(242, 21), Q(250, 21)),
        ((Q(1, 3), Q(1, 2)), Q(11), Q(23, 2)),
        ((Q(1, 2), Q(1, 2)), Q(32, 3), Q(34, 3)),
        ((Q(4, 5), Q(1, 5)), Q(212, 21), Q(220, 21)),
    ]:
        check(z, a)
        assert (composite(z, a)[0], composite(z[::-1], a[::-1])[0]) == (n, r)
    n, mass = composite(z, (Q(1, 2),)*2)
    assert n < 11 < mass*n + (1-mass)*14
    raw = (Q(1, 256), Q(1), Q(1, 255))
    gated = tuple(min(Q(99, 100), x) if x >= Q(1, 255) else Q(0) for x in raw)
    assert gated == (0, Q(99, 100), Q(1, 255))
    assert span((10, 11, 12), gated) < span((10, 11, 12), raw)
    assert span(z, raw[:2]) > 0 == span(z, gated[:2])

    # Before the third term T = .009. The third would take T to .00009.
    z, a = (10, 10, 12), (Q(9, 10), Q(91, 100), Q(99, 100))
    n, _ = composite(z, a)
    r, _ = composite(z[::-1], a[::-1])
    ns, an = composite(z, a, stop=Q(1, 10000))
    rs, ar = composite(z[::-1], a[::-1], stop=Q(1, 10000))
    assert (ns, an, ar) == (10, Q(991, 1000), Q(9991, 10000))
    assert Q(1, 100) < n-ns < Q(2, 100) and 0 < rs-r < Q(2, 100)
    assert rs-ns > r-n == span(z, a)
    print("early stop, near shift (m), far shift (m):", n-ns, rs-r)


def e043():
    path = Path(__file__).resolve().parents[2] / "records/E043/trials.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "acb2fe46da2d2cc52f56460ddeb93d9331f8ccc37e202617c8b871bfd3b70fcc"
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 864
    print("E043 correct starts, 8 textures each, 160 steps (mm)")
    print("amp mode  near_MAE   far_MAE   lower    upper")
    for amp, mode in product((Q(0), Q(6, 5)), ("N", "N2", "R", "M")):
        pairs = []
        for seed in range(43001, 43009):
            row, = (r for r in rows if int(r["seed"]) == seed and r["mode"] == mode
                    and r["step"] == "160" and Q(r["amp"]) == Q(r["init"]) == amp)
            assert row["n_grid"] == row["reverse_n_grid"] == "6400"
            assert min(Q(row[k]) for k in ("minimum_weight", "reverse_minimum_weight")) >= Q(1, 10)
            a, b = (1000*Q(row[k]) for k in ("mae_grid", "reverse_mae_grid"))
            pairs.append((a, b, abs(a-b), a+b))
        u, v, lower, upper = (mean(c) for c in zip(*pairs))
        print(f"{float(amp):.1f} {mode:2s}", *(f"{float(x):9.5f}" for x in (u, v, lower, upper)))
        # Verify the printed table too. Round the bounds outwards to 0.01 mm.
        values = (round(u, 2), round(v, 2), floor(100*lower)/100, ceil(100*upper)/100)
        label = "坑" if amp else "平"
        line = f"| {label} | {mode} | " + " | ".join(f"{float(x):.2f}" for x in values) + " |"
        assert line in Path(__file__).with_name("README.md").read_text(encoding="utf8").splitlines()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    count = missing = 0
    for n in range(1, 5):
        for z in combinations_with_replacement(map(Q, (10, 11, 14)), n):
            for a in product((Q(0), Q(1, 5), Q(1, 2), Q(1)), repeat=n):
                check(z, a)
                count += 1
                missing += not any(a)
    print("grid: tested, missing:", count, missing)
    examples()
    e043()
