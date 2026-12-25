"""Exact rows for the four monotone cumulative lengths. No numerical library."""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import factorial, prod


def require(flag, message):
    if not flag:
        raise ValueError(message)


@dataclass(frozen=True)
class View:
    slope: F
    shift: tuple
    edges: tuple
    # Integral brightness bounds, not averages.
    mass: tuple


@dataclass(frozen=True)
class Instance:
    name: str
    views: tuple
    L: F = F(1, 2)
    H: F = F(1)
    other_queries: tuple = ()


def total(x):
    return sum(x, F())


def dot(a, b):
    return total(p*q for p, q in zip(a, b, strict=True))


def row(terms, rhs):
    out = {}
    for i, v in terms:
        out[i] = out.get(i, F())+v
    return {i: v for i, v in out.items() if v}, F(rhs)


def negated(r):
    a, b = r
    return {i: -v for i, v in a.items()}, -b


def holds(r, x):
    a, b = r
    return total(x[i]*v for i, v in a.items()) <= b


def weights(s, L):
    return (1-L*s, 1+L*s)*2


def event_box(u, s, shift, H, L):
    limits = [(u-t+s*h)/(1-s*q) for h in (-H, H) for q in (-L, L) for t in shift]
    return min(limits), max(limits)


def covers(n, arcs):
    # Bitset reachability and transitive reduction of a strict precedence DAG.
    reach = [0]*n
    for i, j in arcs:
        reach[i] |= 1 << j
    for j in range(n):
        flag = 1 << j
        for i in range(n):
            if reach[i] & flag:
                reach[i] |= reach[j]
    require(all(not (bits >> i & 1) for i, bits in enumerate(reach)), "precedence cycle")
    minimal = []
    for i, target in enumerate(reach):
        extra = 0
        for j in range(n):
            if target >> j & 1:
                extra |= reach[j]
        minimal.extend((i, j) for j in range(n) if (target & ~extra) >> j & 1)
    return reach, minimal


class Model:
    """z is relative to x=0. Order of channels: light +L, light -L, dark +L, dark -L."""
    def __init__(self, case):
        self.case = case
        H, L = case.H, case.L
        require(H >= 0 and L >= 0, "finite anchor and nonnegative slope bound")
        self.bounds = [(-H, H)]+[v.shift for v in case.views]
        self.events, self.channels, self.box, self.base = [], [], [], []
        self.query = {}
        self.routes = []
        self.zero = self.event(F(), F(), (F(), F()), None)
        self.query[F()] = self.zero
        for q in case.other_queries:
            if q not in self.query:
                self.query[q] = self.event(q, F(), (F(), F()), None)
        arcs = set()
        for k, view in enumerate(case.views):
            s = view.slope
            require(abs(s)*L < 1 and view.shift[0] <= view.shift[1], "view")
            require(len(view.mass)+1 == len(view.edges), "pixels")
            path = [self.event(u, s, view.shift, k+1) for u in view.edges]
            self.routes.append(path)
            for p, (low, high) in enumerate(view.mass):
                require(view.edges[p+1] > view.edges[p] and 0 <= low <= high <= view.edges[p+1]-view.edges[p],
                        "brightness interval")
                i, j = path[p:p+2]
                arcs.add((i, j))
                diff, _ = self.difference(i, j, (*weights(s, L)[:2], 0, 0))
                self.base.extend(((diff, high), negated((diff, low))))
        self.n = len(self.events)
        self.band = {}
        for i, j in combinations(range(self.n), 2):
            u, s, (a, b) = self.events[i]
            v, t, (c, d) = self.events[j]
            xi, xj = self.box[i], self.box[j]
            # Projection of j-i in the two images; the unknown height is h_j for w_s.
            band = [((F(1),)*4, xj[1]-xi[0], xi[1]-xj[0])]
            for slope, box in ((s, xj), (t, xi)):
                span = abs(s-t)*(H+L*max(map(abs, box)))
                band.append((weights(slope, L), v-u+b-c+span, u-v+d-a+span))
            if any(hi < 0 for w, hi, lo in band):
                arcs.add((j, i))
            elif any(lo < 0 for w, hi, lo in band):
                arcs.add((i, j))
            elif xi[0] == xi[1] == xj[0] == xj[1]:
                arcs.add((i, j))  # equality permitted, deterministic tie
            elif any(hi == 0 for _, hi, _ in band):
                arcs.add((j, i))
            elif any(lo == 0 for _, _, lo in band):
                arcs.add((i, j))
            else:
                self.band[i, j] = tuple(dict.fromkeys(band))
        self.reach, self.links = covers(self.n, arcs)
        self.band = {k: v for k, v in self.band.items() if not self.known(*k)}
        self.chainrows = self.order_rows(self.links)
        self.shuffles = factorial(self.n)//prod(factorial(len(p)) for p in self.routes)

    def known(self, i, j):
        return bool((self.reach[i] >> j | self.reach[j] >> i) & 1)

    def event(self, u, s, shift, col):
        k = len(self.events)
        box = event_box(u, s, shift, self.case.H, self.case.L)
        self.events.append((u, s, shift))
        self.box.append(box)
        self.channels.append(tuple(range(len(self.bounds), len(self.bounds)+4)))
        self.bounds.extend([(min(F(), box[0]), max(F(), box[1]))]*4)
        terms = list(zip(self.channels[k], weights(s, self.case.L)))+[(0, -s)]
        if col is not None:
            terms.append((col, F(1)))
        r = row(terms, u)
        self.base.extend((r, negated(r)))
        return k

    def difference(self, i, j, c):
        return row(list(zip(self.channels[j], c))+[(k, -v) for k, v in zip(self.channels[i], c)], 0)

    def order_rows(self, pairs):
        return [row([(p, 1), (q, -1)], 0) for i, j in pairs
                for p, q in zip(self.channels[i], self.channels[j])]

    def cut(self, code):
        # Sum of the strongest normalised positive and negative excursions.
        i, j, pos, neg, mask = code
        band = self.band[i, j]
        wp, p, _ = band[pos]
        wn, _, n = band[neg]
        require(0 <= mask < 16 and p > 0 and n > 0, "bad cut")
        c = tuple(wp[k]/p if mask >> k & 1 else -wn[k]/n for k in range(4))
        return self.difference(i, j, c)[0], F(1)

    def rows(self, splits=(), cuts=(), order=None):
        if order is not None:
            return self.base+self.order_rows(zip(order, order[1:]))
        return self.base+self.chainrows+self.order_rows(splits)+[self.cut(c) for c in cuts]

    def objective(self, terms=((F(0), F(1)),)):
        # Weighted sum of heights at query events; no candidate-dependent constraint.
        obj = [F()] * len(self.bounds)
        for q, coeff in terms:
            obj[0] += coeff
            for j, idx in enumerate(self.channels[self.query[q]]):
                obj[idx] += coeff*self.case.L*(-1)**j
        return tuple(obj)

    def orders(self):
        pred = [sum(1 << i for i in range(self.n) if self.reach[i] >> j & 1) for j in range(self.n)]
        def visit(left, done):
            if not left:
                yield done
            for k, before in enumerate(pred):
                bit = 1 << k
                if left & bit and not left & before:
                    yield from visit(left ^ bit, done+(k,))
        yield from visit((1 << self.n)-1, ())


def valid_point(m, x):
    if len(x) != len(m.bounds) or not all(lo <= u <= hi for (lo, hi), u in zip(m.bounds, x)):
        return False
    if not all(holds(r, x) for r in m.base):
        return False
    ordered = sorted(m.channels, key=lambda c: total(x[i] for i in c))
    return all(all(x[i] <= x[j] for i, j in zip(a, b)) for a, b in zip(ordered, ordered[1:]))


def physical_check(m, x):
    """Construct an exact broken line and re-integrate its native image pixels from scratch."""
    require(valid_point(m, x), "not a primal witness")
    h, L = x[0], m.case.L
    points = [tuple(x[i] for i in c) for c in m.channels]
    points.sort(key=sum)
    z = points[0]
    pos, height = total(z), h+L*(z[0]-z[1]+z[2]-z[3])
    pieces = []
    for q in points[1:]:
        for k in range(4):
            size = q[k]-z[k]
            if size:
                end, high = pos+size, height+size*L*(-1)**k
                pieces.append((pos, end, height, high, int(k < 2)))
                pos, height = end, high
        z = q
    for j, view in enumerate(m.case.views):
        xs = view.edges
        shift, s = x[j+1], view.slope
        masses = [F() for _ in view.mass]
        areas = [F() for _ in view.mass]
        k = 0
        for low, high, a, b, g in pieces:
            u, v = low-s*a+shift, high-s*b+shift
            require(v > u, "folded ray")
            while k < len(masses) and xs[k+1] <= u:
                k += 1
            p = k
            while p < len(masses) and xs[p] < v:
                length = max(F(), min(xs[p+1], v)-max(xs[p], u))
                masses[p] += g*length
                areas[p] += length
                p += 1
        for p, (a, b) in enumerate(view.mass):
            require(a <= masses[p] <= b and areas[p] == xs[p+1]-xs[p], "native pixel")
    return len(pieces)
