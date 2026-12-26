"""Continuous simplex material and a bounded height path for specified event flows."""
import sys
from pathlib import Path
from fractions import Fraction as F
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact import require


def realize(segments, speed, band, start, first=None, last=None):
    """Two unequal velocities. Return None if continuous realization is impossible.

    segments[e][sigma][c] is the required ground length of each color at each velocity.
    The two optional endpoint conditions select pure colors.
    """
    v = tuple(map(F, speed))
    low, high = map(F, band)
    cur = F(start)
    require(len(v) == 2 and v[0] < v[1] and low < high and low <= cur <= high, "geometry")
    nc = len(segments[0][0])
    events, links = [], []

    def allowed(x, direction, s):
        d = direction*v[s]
        return (x > low or d >= 0) and (x < high or d <= 0)

    for data in segments:
        w = [tuple(map(F, row)) for row in data]
        require(len(w) == 2 and all(len(a) == nc and min(a) >= 0 for a in w), "nonnegative flows")
        length = list(map(sum, w))
        require(sum(length) > 0, "empty segment")
        end = cur+sum(a*b for a, b in zip(length, v))
        support = [{c for c, amount in enumerate(row) if amount} for row in w]
        common = set.intersection(*(s for s in support if s))
        if not common or not low <= end <= high:
            return None
        left = {c: s for s in (0, 1) if allowed(cur, 1, s) for c in support[s]}
        right = {c: s for s in (0, 1) if allowed(end, -1, s) for c in support[s]}
        previous = events[-1][1] if events else ({first} if first is not None else left)
        options = left.keys() & set(previous)
        if not options or not right:
            return None
        links.append(min(options))
        events.append((left, right, cur, end, w, length, min(common)))
        cur = end
    links.append(last if last is not None else min(events[-1][1]))
    if links[-1] not in events[-1][1]:
        return None

    def vertex(c):
        return tuple(F(i == c) for i in range(nc))

    pieces = []
    for e, (left, right, x, y, w, length, bridge) in enumerate(events):
        i, j = left[links[e]], right[links[e+1]]
        eps = min(length[i], length[j])/4
        while not (low <= x+eps*v[i] <= high and low <= y-eps*v[j] <= high):
            eps /= 2
        remain = length[:]
        remain[i] -= eps
        remain[j] -= eps
        arcs = [(i, eps)]
        if v[0] < 0 < v[1]:
            h = x+eps*v[i]
            loop = min(-v[0]*remain[0], v[1]*remain[1])
            available, direction = max((h-low, (0, 1)), (high-h, (1, 0)))
            while loop:
                amount = min(available, loop)
                for s in direction:
                    dt = amount/abs(v[s])
                    arcs.append((s, dt))
                    remain[s] -= dt
                loop -= amount
        require(min(remain) >= 0, "time budget")
        arcs.extend((s, dt) for s, dt in enumerate(remain) if dt)
        arcs.append((j, eps))
        for t, (s, dt) in enumerate(arcs):
            a = vertex(links[e] if t == 0 else bridge)
            b = vertex(links[e+1] if t == len(arcs)-1 else bridge)
            avg = tuple(f/length[s] for f in w[s])
            eta = min(F(1, 4), min(z for z in avg if z)/2)
            plateau = tuple((z-eta*(u+r)/2)/(1-eta) for z, u, r in zip(avg, a, b))
            pieces.extend(((e, s, dt*eta, a, plateau), (e, s, dt*(1-2*eta), plateau, plateau),
                           (e, s, dt*eta, plateau, b)))
    return pieces


def audit(segments, speed, band, start, pieces):
    """Independent integration of all colors and two linear projections."""
    h = F(start)
    previous = None
    totals = [[[F(0)]*len(row) for row in seg] for seg in segments]
    reads = [[[F(0)]*len(seg[0]) for _ in range(2)] for seg in segments]
    for e, s, dt, l, r in pieces:
        require(dt > 0 and (previous is None or previous == l), "discontinuity")
        require(sum(l) == sum(r) == 1 and min(*l, *r) >= 0, "outside simplex")
        previous = r
        dh = dt*speed[s]
        h += dh
        require(band[0] <= h <= band[1], "outside strip")
        for c, (a, b) in enumerate(zip(l, r)):
            totals[e][s][c] += dt*(a+b)/2
            for j, projected in enumerate((dt-dh/2, dt+dh/2)):
                require(projected > 0, "projection fold")
                reads[e][j][c] += projected*(a+b)/2
    require(segments == totals, "flow mismatch")
    for e, seg in enumerate(segments):
        for j, sign in enumerate((-1, 1)):
            for c in range(len(seg[0])):
                want = sum((1+F(sign, 2)*speed[s])*seg[s][c] for s in (0, 1))
                require(want == reads[e][j][c], "wrong projection")


def main():
    speed = (-1, 1)
    band = (0, F(1, 8))
    # Enumerate all nonempty color supports for each velocity at both events.
    masks = [list(row) for row in product((0, 1), repeat=3) if any(row)]
    def normalized(row):
        return [F(v, 2*sum(row)) for v in row]
    count = 0
    for a, b, c, d in product(masks, repeat=4):
        segs = [[normalized(a), normalized(b)], [normalized(c), normalized(d)]]
        # Both intervals start and end at the lower boundary: arrive at -, depart at +.
        expected = all(any(i*j for i, j in zip(u, v)) for u, v in ((a, b), (a, d), (c, d)))
        path = realize(segs, speed, band, 0)
        require((path is not None) == expected, "support logic")
        if path:
            audit(segs, speed, band, 0, path)
            count += 1
    segs = [[[F(1, 4), F(1, 4)], [0, F(1, 2)]]]
    require(realize(segs, speed, band, 0, first=0) is None, "forbidden departure")
    audit(segs, speed, band, 0, realize(segs, speed, band, 0, first=1))
    for v in ((0, 1), (-1, 0), (-1, 1)):
        for seg in ([[0, 0], [1, 0]], [[0, 1], [0, 0]], [[0, 1], [1, 1]]):
            audit([seg], v, (-5, 5), 0, realize([seg], v, (-5, 5), 0))
    print("strip: accepted", count, "rejected", len(masks)**4-count, "plus 11 endpoint and velocity checks")


if __name__ == "__main__":
    main()
