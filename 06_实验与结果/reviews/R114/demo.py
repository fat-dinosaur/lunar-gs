"""Deterministic two-view checks. No dependency on data, solvers, seeds or new runs."""
import json
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from exact import System, require
from forest import Interval, feasible

M = F(9, 7)
SPEED = (1/M, M)
# A color bit and one extremal slope per variable. Lengths are in P coordinates.
MODE = list(product((0, 1), SPEED))
Q = 4096


def words(i, j):
    """All strict orders of the internal P and Q edges, including ties T."""
    if i == j == 0:
        yield ""
    for di, dj, char in ((1, 0, "P"), (0, 1, "Q"), (1, 1, "T")):
        if di <= i and dj <= j:
            for tail in words(i-di, j-dj):
                yield char+tail


def cells(word):
    i = j = 0
    result = [(i, j)]
    for ch in word:
        i += ch in "PT"
        j += ch in "QT"
        result.append((i, j))
    return result


def build(word, codes, *, noise=F(0)):
    # Both projections start at 0. Each full bin has width one.
    bins = cells(word)
    n = 4*len(bins)
    sys0 = System(n)
    for i in range(n):
        sys0.le({i: -1}, 0)
    for e in range(len(bins)):
        sys0.le({4*e+t: -1 for t in range(4)}, 0, strict=True)
    for view in (0, 1):
        require(bins[-1][view]+1 == len(codes[view]), "bin inventory")
        for i, code in enumerate(codes[view]):
            width, bright = {}, {}
            for e, ij in enumerate(bins):
                if ij[view] == i:
                    for t, (color, slope) in enumerate(MODE):
                        width[4*e+t] = slope if view else 1
                        if color:
                            bright[4*e+t] = Q*width[4*e+t]
            sys0.eq(width, 1)
            if code > 0:
                sys0.le({j: -v for j, v in bright.items()}, -code+F(1, 2)+noise)
            if code < Q:
                sys0.le(bright, code+F(1, 2)+noise, strict=True)
    return sys0


def pure(word, x):
    path = []
    for e in range(len(word)+1):
        for t, (color, slope) in enumerate(MODE):
            length = x[4*e+t]
            if length:
                path.append((length, slope, F(color), F(color)))
    return path


def smooth(path, eta):
    # Each internal endpoint is white. Dark plateaux receive two short ramps.
    require(0 < eta < F(1, 2), "ramp length")
    result = []
    for dx, k, c, end in path:
        require(c == end, "expected constant pieces")
        result.extend(((dx*eta, k, 1, c), (dx*(1-2*eta), k, c, c), (dx*eta, k, c, 1)))
    return result


def forward(path, shape, continuous):
    # Independently project each linear gray piece and integrate partial bins.
    image = [[F(0)]*n for n in shape]
    pos = [F(0), F(0)]
    prev = None
    for dx, slope, c, d in path:
        require(dx > 0 and 0 <= min(c, d) <= max(c, d) <= 1 and
                1/M <= slope <= M, "piece")
        if continuous and prev is not None:
            require(prev == c, "jump")
        prev = d
        for view, length in enumerate((dx, dx*slope)):
            for i in range(shape[view]):
                u, v = max(0, i-pos[view]), min(length, i+1-pos[view])
                if u < v:
                    image[view][i] += Q*(v-u)*(c+(d-c)*(v+u)/(2*length))
            pos[view] += length
    require(pos == list(shape), "end position")
    return image


def rounded(z):
    return min(Q, max(0, (z+F(1, 2))//1))


def event_check():
    codes = [[4096, 0], [4096, 768]]
    shape = tuple(map(len, codes))
    report = {}
    for w in words(*(n-1 for n in shape)):
        problem = build(w, codes)
        x, dual = problem.solve()
        require((x is not None) == (w == "QP"), "event order")
        if x is None:
            report[w] = dict(dual={i: v for i, v in enumerate(dual) if v})
            continue
        path = pure(w, x)
        raw = forward(path, shape, False)
        slack = min(code+F(1, 2)-val for r, a in zip(codes, raw)
                    for code, val in zip(r, a) if code < Q)
        eta = min(F(1, 4), slack/(2*Q))
        continuous = smooth(path, eta)
        after = forward(continuous, shape, True)
        for image in (raw, after):
            require([[rounded(v) for v in r] for r in image] == codes, "changed codes")
        report[w] = dict(primal=x, pure_path=path, eta=eta, image=raw, smooth_image=after)
    return report


def strict_check():
    # Incompatible codes for the same latent scalar. Closed relaxation meets at a tie.
    p = System(1)
    p.le({0: 1}, F(1, 2), strict=True)
    p.le({0: -1}, -F(1, 2))
    x, dual = p.solve()
    require(x is None and dual == (1, 1), "strict dual")
    q = System(1)
    q.le({0: 1}, F(1, 2))
    q.le({0: -1}, -F(1, 2))
    require(q.solve()[0] == [F(1, 2)], "closed tie")
    for k in (0, 1, 2048, Q-1, Q):
        for j in range(-40, 41):
            z = k+F(j, 32)
            possible = any(rounded(z+F(noise, 8)) == k for noise in range(-4, 5))
            require(possible == ((not k or z >= k-1) and (k == Q or z < k+1)), "noise union")
    return dict(dual=dual, tie=F(1, 2), noise_checks=405)


def compare():
    # Compare forest messages with full elimination on a fixed chain with parallel pieces.
    pieces = [(0, 0, 1, 1), (0, 0, 1, 2), (1, 0, 1, 1), (1, 1, 2, 1)]
    options = [Interval(0, 1, right=False), Interval(1, 1), Interval(1, 3, left=False)]
    count = 0
    for limits in product(options, repeat=4):
        p = System(len(pieces))
        for j in range(len(pieces)):
            p.le({j: -1}, 0)
            p.le({j: 1}, 1)
        for i, domain in enumerate(limits):
            side, index = divmod(i, 2)
            terms = {j: piece[2+side] for j, piece in enumerate(pieces) if piece[side] == index}
            p.le(terms, domain.hi, strict=not domain.right)
            p.le({j: -q for j, q in terms.items()}, -domain.lo, strict=not domain.left)
        expected = p.solve()[0] is not None
        require(expected == feasible(limits[:2], limits[2:], pieces), "different decisions")
        count += int(expected)
    return dict(accepted=count, rejected=81-count)


if __name__ == "__main__":
    record = dict(events=event_check(), strict=strict_check(), forest=compare())
    data = (json.dumps(record, default=str, indent=2)+"\n").encode()
    dest = HERE/"checks.json"
    require(sys.argv[1:] in ([], ["--record"]), "usage")
    if sys.argv[1:] and not dest.exists():
        with dest.open("xb") as stream:
            stream.write(data)
    require(data == dest.read_bytes(), "record mismatch")
    print("Three orders, continuous realization, strict alternative, 405 noise tests, forest", record["forest"])
