"""Integer piecewise-linear optimization over five shared channel corrections."""
from bisect import bisect_right
from collections import defaultdict
from heapq import heappop, heappush
from itertools import count


class Curve:
    """Continuous sum of signed capped absolute residuals, zero at both tails."""
    def __init__(self, events):
        knots, values, slopes, offsets = [], [], [0], [0]
        m = c = 0
        for x, jump in sorted(events.items()):
            if not jump:
                continue
            knots.append(x)
            values.append(m*x+c)
            m += jump
            c -= jump*x
            slopes.append(m)
            offsets.append(c)
        if m or c:
            raise ArithmeticError("nonzero terminal affine term")
        self.knots, self.slopes, self.offsets = knots, slopes, offsets
        # Table k is a sliding maximum over exactly 2**k knots.
        self.tables = {}
        for sign in (-1, 1):
            level = [(sign*y, x) for y, x in zip(values, knots)]
            table = [level]
            size = 1
            while 2*size <= len(knots):
                level = list(map(max, level, level[size:]))
                table.append(level)
                size *= 2
            self.tables[sign] = table

    def value(self, x):
        k = bisect_right(self.knots, x)
        return self.slopes[k]*x+self.offsets[k]

    def best(self, lo, hi, sign):
        """Exact best signed value and one optimizing coordinate on [lo,hi]."""
        left = bisect_right(self.knots, lo)
        right = bisect_right(self.knots, hi)
        best = max((sign*(self.slopes[left]*lo+self.offsets[left]), lo),
                   (sign*(self.slopes[right]*hi+self.offsets[right]), hi))
        if right > left:
            k = (right-left).bit_length()-1
            table = self.tables[sign][k]
            best = max(best, table[left], table[right-(1 << k)])
        return best


def curves(edges, cap):
    events = defaultdict(lambda: defaultdict(int))
    for e in edges:
        delta = events[e.i, e.j]
        # sign = comparator minus candidate. The cap contributes two extra knots.
        for r, w in ((e.b, e.weight), (e.a, -e.weight)):
            delta[r-cap] -= w
            delta[r] += 2*w
            delta[r+cap] -= w
    result = []
    for (i, j), updates in sorted(events.items()):
        fn = Curve(updates)
        if fn.knots:
            result.append((i, j, fn))
    return result


def restrict(bounds, i, j, cap):
    """Intersect closed difference matrix U with x[j]-x[i] <= cap."""
    if cap < -bounds[j][i]:
        raise ArithmeticError("empty branch")
    row = bounds[j]
    out = []
    for old in bounds:
        prefix = old[i]+cap
        if prefix >= old[j]:
            out.append(old)
        else:
            out.append(tuple(min(a, prefix+b) for a, b in zip(old, row)))
    return tuple(out)


MULT = 1024


def linear_max(u, gradient):
    """Exact maximizing potential for a zero-sum linear form over U.

    Negating x and transposing U swaps sources and destinations. At most
    two negative coefficients then remain, since there are five channels.
    """
    sources = [k for k, g in enumerate(gradient) if g < 0]
    sinks = [k for k, g in enumerate(gradient) if g > 0]
    if not sources:
        return u[0]  # zero objective, but a child can exclude equal biases
    reverse = len(sources) > len(sinks)
    if reverse:
        sources, sinks = sinks, sources
        u = tuple(zip(*u))
        gradient = [-g for g in gradient]
    i = sources[0]
    if len(sources) == 1:
        x = u[i]
    else:
        # Fix x_i=0 and x_j=t. Saturate the upper bounds for every sink.
        j = sources[1]
        needed = -gradient[i]
        for t, k in sorted((u[i][k]-u[j][k], k) for k in sinks):
            needed -= gradient[k]
            if needed <= 0:
                break
        x = tuple(min(a, b+t) for a, b in zip(u[i], u[j]))
    return tuple(-a for a in x) if reverse else x


def roof(f, lo, hi, sign):
    """Upper affine majorant on [lo,hi], in MULT-scaled units.

    Use a near-secant slope. The exact intercept comes from BOTH endpoints
    and ALL interior knots, so slope rounding has no effect on validity.
    """
    a, b = sign*f.value(lo), sign*f.value(hi)
    if lo == hi:
        return 0, MULT*a, lo
    slope = (MULT*(b-a)+(hi-lo)//2)//(hi-lo)
    c, peak = max((MULT*a-slope*lo, lo), (MULT*b-slope*hi, hi))
    if slope == 0:
        high, peak = f.best(lo, hi, sign)
        return 0, MULT*high, peak
    knots = f.tables[sign][0]
    left, right = bisect_right(f.knots, lo), bisect_right(f.knots, hi)
    for y, x in knots[left:right]:
        value = MULT*y-slope*x
        if value > c:
            c, peak = value, x
    return slope, c, peak


def extremum(functions, radius, sign, tolerance, limit):
    """Maximize sign * G. Return upper certificate, attained value, vector, splits.

    Integer roots and knots guarantee an integer extremizing vertex for the real
    problem. Thus the two integer children of a split suffice even at unit width.
    """
    root = tuple(tuple(0 if i == j else 2*radius for j in range(5)) for i in range(5))
    best_x = (0,)*5
    best = sign*sum(f.value(0) for i, j, f in functions)
    heap, serial = [], count()

    cache = [{} for _ in functions]

    def enqueue(u, parent=None, inherited=None):
        nonlocal best_x, best
        extrema = []
        box = 0
        for k, (i, j, f) in enumerate(functions):
            lo, hi = -u[j][i], u[i][j]
            if parent is not None and hi == parent[i][j] and lo == -parent[j][i]:
                top = inherited[k]
            else:
                top = f.best(lo, hi, sign)
            box += top[0]
            extrema.append(top)
        if box <= best:
            return
        # The sum of per-pair maxima ignores cycles. Add a second bound that
        # enforces their closure through a joint affine optimization.
        lines, gradient = [], [0]*5
        affine = 0
        for k, (i, j, f) in enumerate(functions):
            key = (-u[j][i], u[i][j])
            cut = cache[k].get(key)
            if cut is None:
                cut = cache[k][key] = roof(f, *key, sign)
            m, c, _ = cut
            lines.append(cut)
            gradient[i] -= m
            gradient[j] += m
            affine += c
        p = linear_max(u, gradient)
        affine += sum(v*g for v, g in zip(p, gradient))
        bound = min(box, affine//MULT)
        if bound <= best:
            return
        total, gap, decision = 0, -1, None
        for k, (i, j, f) in enumerate(functions):
            d = p[j]-p[i]
            value = sign*f.value(d)
            total += value
            m, c, _ = lines[k]
            slack = m*d+c-MULT*value
            if slack > gap and u[i][j]+u[j][i] > 0:
                gap, decision = slack, k
        if total > best:
            best, best_x = total, p
        if bound <= best:
            return
        if decision is None or gap <= 0:
            raise ArithmeticError("inconsistent branch bound")
        i, j, _ = functions[decision]
        lo, hi = -u[j][i], u[i][j]
        # Prefer an active bend of the affine bound. If the bend is at an
        # endpoint, try the feasible LP difference, then a balanced split.
        pivot = lines[decision][2]
        if not lo < pivot < hi:
            pivot = p[j]-p[i]
        if min(pivot-lo,hi-pivot)*8 < hi-lo:
            pivot = (lo+hi)//2
        heappush(heap, (-bound, next(serial), i, j, pivot, u, extrema))

    enqueue(root)
    steps = 0
    while heap and -heap[0][0] > best+tolerance and steps < limit:
        _, _, i, j, pivot, u, extrema = heappop(heap)
        enqueue(restrict(u, i, j, pivot), u, extrema)
        enqueue(restrict(u, j, i, -pivot-1), u, extrema)
        steps += 1
    bound = max(best, -heap[0][0]) if heap else best
    if max(best_x)-min(best_x) > 2*radius:
        raise ArithmeticError("invalid witness")
    shift = (max(best_x)+min(best_x))//2
    return bound, best, tuple(v-shift for v in best_x), steps
