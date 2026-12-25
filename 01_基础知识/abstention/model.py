"""AB01. Ordered continuous-terrain feasibility and proof verifier with exact rationals."""
from fractions import Fraction as Q
from itertools import combinations


def number(v):
    if type(v) not in (int, str):
        raise ValueError("use integers or rational strings, not rounded floats")
    return Q(v)


def interval(v):
    lo, hi = map(number, v)
    if lo > hi:
        raise ValueError("reversed interval")
    return lo, hi


class Expr:
    """Sparse affine scalar expression."""
    def __init__(self, const=0, terms=None):
        self.c = Q(const)
        self.a = terms or {}

    def __add__(self, other):
        if not isinstance(other, Expr):
            return Expr(self.c+other, self.a)
        out = self.a.copy()
        for i, v in other.a.items():
            out[i] = out.get(i, 0)+v
            if out[i] == 0:
                del out[i]
        return Expr(self.c+other.c, out)

    __radd__ = __add__

    def __mul__(self, scalar):
        return Expr(self.c*scalar, {i: scalar*v for i, v in self.a.items() if scalar*v})

    __rmul__ = __mul__

    def __neg__(self):
        return self*(-1)

    def __sub__(self, other):
        return self+(-other)

    def __rsub__(self, other):
        return -self+other

    def at(self, point):
        return self.c+sum(v*point[i] for i, v in self.a.items())

    def lower(self, box):
        return self.c+sum(v*box[i][int(v < 0)] for i, v in self.a.items())


class Model:
    def __init__(self, spec):
        self.L, self.H = number(spec["L"]), number(spec["H"])
        if self.L < 0 or self.H < 0:
            raise ValueError("negative slope or anchor bound")
        self.box, self.events, self.rows, self.views = [], [], [], []
        self.objective = Expr()
        self.geometry = []
        query = spec["queries"]
        if not query or len(spec["views"]) < 2:
            raise ValueError("at least one query and two views required")
        # Origin fixes two additive gauges for cumulative moments. No elevation is fixed.
        xs = sorted({Q(0), *(number(q["x"]) for q in query)})
        world = {x: self._event(x, Q(0), Expr(), abs(x), x == 0) for x in xs}
        self._chain(list(world.values()))
        for q in query:
            x, a, b, w = (number(q[k]) for k in ("x", "a", "b", "w"))
            if w < 0:
                raise ValueError("negative risk weight")
            h = self.events[world[x]][1]
            self.objective += w*((b-a)*2*h+a*a-b*b)
        for view in spec["views"]:
            s = number(view["s"])
            low, high = interval(view.get("shift", [0, 0]))
            delta = self._var(low, high)
            edges = list(map(number, view["edges"]))
            means = list(map(interval, view["mean"]))
            m = 1-abs(s)*self.L
            if (m <= 0 or not means or len(edges) != len(means)+1
                    or any(u >= v for u, v in zip(edges, edges[1:]))):
                raise ValueError("requires a monotone view and increasing pixel edges")
            ids = []
            for u in edges:
                limit = (abs(u)+max(abs(low), abs(high))+abs(s)*self.H)/m
                ids.append(self._event(u, s, delta, limit, False))
            self._chain(ids)
            for j, (lo, hi) in enumerate(means):
                dx, dh, da, db = self.delta(ids[j], ids[j+1])
                width = edges[j+1]-edges[j]
                light = da-s*db
                self.rows.extend([width*lo-light, light-width*hi])
            self.views.append((s, delta, edges, means, ids))
        # If a physical point projects on a known side of another boundary for
        # every admissible height, their order is certified before any LP.
        for i, j in combinations(range(len(self.events)), 2):
            ui, si, di = self.geometry[i]
            uj, sj, dj = self.geometry[j]
            # Sign of U_j(x_i)-u_j, equivalently u_i-U_i(x_j).
            for k in (i, j):
                expr = ui-uj+(si-sj)*self.events[k][1]+dj-di
                if expr.lower(self.box) >= 0:
                    self.rows.extend(self.order(j, i))
                    break
                if (-expr).lower(self.box) >= 0:
                    self.rows.extend(self.order(i, j))
                    break

    def _var(self, lo, hi):
        if lo == hi:
            return Expr(lo)
        i = len(self.box)
        self.box.append((lo, hi))
        return Expr(0, {i: Q(1)})

    def _event(self, u, s, delta, radius, anchor):
        top = self.H+self.L*radius
        height = self._var(-top, top)
        x = u+s*height-delta
        a = Expr() if anchor else self._var(-radius, radius)
        b = Expr() if anchor else self._var(-self.L*radius, self.L*radius)
        self.geometry.append((u, s, delta))
        self.events.append((x, height, a, b))
        return len(self.events)-1

    def _chain(self, ids):
        for i, j in zip(ids, ids[1:]):
            self.rows.extend(self.order(i, j))

    def delta(self, i, j):
        return tuple(b-a for a, b in zip(self.events[i], self.events[j]))

    def order(self, i, j):
        x, h, a, b = self.delta(i, j)
        return [-a, a-x, b-self.L*a, -b-self.L*a,
                h-b-self.L*(x-a), b-h-self.L*(x-a)]

    def positions(self, point):
        return [tuple(v.at(point) for v in e) for e in self.events]

    def conflict(self, point):
        # Ties require all four cumulative coordinates to agree.
        events = self.positions(point)
        ids = sorted(range(len(events)), key=lambda k: events[k][0])
        for i, j in zip(ids, ids[1:]):
            x, h, a, b = (t-u for u, t in zip(events[i], events[j]))
            if a < 0 or x < a or abs(b) > self.L*a or abs(h-b) > self.L*(x-a):
                return i, j
        return None

    def admissible(self, point, rows):
        return (len(point) == len(self.box)
                and all(l <= v <= u for v, (l, u) in zip(point, self.box))
                and all(row.at(point) <= 0 for row in rows))

    def witness(self, point):
        return self.admissible(point, self.rows) and self.conflict(point) is None

    def dual(self, rows, objective, weights):
        total = objective
        for key, raw in weights.items():
            i = int(key)
            weight = number(raw)
            if weight < 0 or not 0 <= i < len(rows):
                raise ValueError("invalid nonnegative dual multiplier")
            total = total+weight*rows[i]
        return total.lower(self.box)


def _report(lo, hi, scores, nodes, empty):
    if lo is None:
        if scores:
            raise ValueError("contradictory proofs of feasibility and emptiness")
        return dict(status="empty_model", nodes=nodes, empty_leaves=empty,
                    gain_outer=None, witness_extrema=None, sharp=False)
    if lo > hi or any(s < lo or s > hi for s in scores):
        raise ValueError("inconsistent primal/dual bounds")
    if not scores:
        status = "unresolved"
    elif lo == hi == 0:
        status = "tie"
    elif lo > 0:
        status = "improves"
    elif hi < 0:
        status = "worse"
    elif lo >= 0:
        status = "no_worse"
    elif hi <= 0:
        status = "no_better"
    elif min(scores) < 0 < max(scores):
        status = "reversible"
    elif min(scores) < 0:
        status = "can_harm"
    else:
        status = "unresolved"
    inner = [str(min(scores)), str(max(scores))] if scores else None
    return dict(status=status, gain_outer=[str(lo), str(hi)], witness_extrema=inner,
                sharp=inner == [str(lo), str(hi)], nodes=nodes, empty_leaves=empty)


def verify(spec, proof):
    """Validate every split, dual inequality and simultaneous physical witness. No solver."""
    model = Model(spec)
    nodes = empty = 0

    def read(node, rows, lo, hi):
        nonlocal nodes, empty
        nodes += 1
        if "empty" in node:
            if model.dual(rows, Expr(), node["empty"]) <= 0:
                raise ValueError("invalid infeasibility proof")
            empty += 1
            return None
        a = model.dual(rows, model.objective, node["lo"])
        b = -model.dual(rows, -model.objective, node["hi"])
        a, b = max(lo, a), min(hi, b)
        if a > b:
            empty += 1
            return None
        if "split" not in node:
            return a, b
        i, j = node["split"]
        if not (0 <= i < len(model.events) and 0 <= j < len(model.events) and i != j):
            raise ValueError("invalid partition")
        v1 = read(node["left"], rows+model.order(i, j), a, b)
        v2 = read(node["right"], rows+model.order(j, i), a, b)
        if v1 is None or v2 is None:
            return v1 or v2
        return min(v1[0], v2[0]), max(v1[1], v2[1])

    lo = model.objective.lower(model.box)
    hi = -(-model.objective).lower(model.box)
    span = read(proof["tree"], model.rows, lo, hi)
    scores = []
    for raw in proof["witnesses"]:
        point = list(map(number, raw))
        if not model.witness(point):
            raise ValueError("invalid physical witness")
        scores.append(model.objective.at(point))
    return _report(*(span or (None, None)), scores, nodes, empty)
