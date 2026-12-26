"""Small rational elimination with primal or strict alternative. Standard library only."""
from dataclasses import dataclass
from fractions import Fraction as F


def require(ok, text):
    if not ok:
        raise ValueError(text)


def dot(a, b):
    return sum((i*j for i, j in zip(a, b, strict=True)), F(0))


@dataclass(frozen=True)
class Line:
    a: tuple
    b: F
    strict: bool
    weights: tuple

    def scale(self, f):
        require(f > 0, "nonpositive row scale")
        return Line(tuple(f*t for t in self.a), f*self.b, self.strict,
                    tuple(f*t for t in self.weights))

    def cancel(self, other, k):
        v = other.scale(-self.a[k]/other.a[k])
        return Line(tuple(i+j for i, j in zip(self.a, v.a)), self.b+v.b, self.strict or v.strict,
                    tuple(i+j for i, j in zip(self.weights, v.weights)))


class System:
    """Variables are free. Add sign and bound rows explicitly."""
    def __init__(self, n):
        self.n = n
        self.rows = []

    def le(self, terms, limit, strict=False):
        require(all(0 <= k < self.n for k in terms), "term index")
        self.rows.append((tuple(F(terms.get(i, 0)) for i in range(self.n)), F(limit), strict))

    def eq(self, terms, rhs):
        self.le(terms, rhs)
        self.le({k: -v for k, v in terms.items()}, -rhs)

    def check(self, primal, dual):
        require((primal is None) != (dual is None), "expected exactly one certificate")
        if primal is not None:
            for a, b, strict in self.rows:
                value = dot(a, primal)
                require(value < b or (value == b and not strict), "bad primal")
            return
        require(len(dual) == len(self.rows) and min(dual) >= 0, "negative weight")
        for k in range(self.n):
            require(dot(dual, (a[k] for a, _, _ in self.rows)) == 0, "incomplete elimination")
        limit = dot(dual, (b for _, b, _ in self.rows))
        opened = any(v > 0 and s for v, (_, _, s) in zip(dual, self.rows))
        require(limit < 0 or (limit == 0 and opened), "not a contradiction")

    def solve(self):
        # Merge co-oriented rows. Use exact equalities as pivots when possible.
        rows = [Line(a, b, strict, tuple(F(i == j) for j in range(len(self.rows))))
                for i, (a, b, strict) in enumerate(self.rows)]
        stack = []
        while True:
            active = {}
            for r in rows:
                norm = next((abs(v) for v in r.a if v), None)
                if norm is None:
                    if r.b < 0 or (r.b == 0 and r.strict):
                        self.check(None, r.weights)
                        return None, r.weights
                    continue
                r = r.scale(1/norm)
                old = active.get(r.a)
                if old is None or (r.b, not r.strict) < (old.b, not old.strict):
                    active[r.a] = r
            if not active:
                break
            rows = list(active.values())
            pair = None
            for r in rows:
                v = active.get(tuple(-t for t in r.a))
                if v and not r.strict and not v.strict and r.b == -v.b:
                    pair = (r, v)
                    break
            if pair:
                k = next(i for i, q in enumerate(pair[0].a) if q)
            else:
                def cost(i):
                    lo = sum(r.a[i] < 0 for r in rows)
                    hi = sum(r.a[i] > 0 for r in rows)
                    return (lo*hi, i) if lo+hi else (len(rows)**2+1, i)
                k = min(range(self.n), key=cost)
            left = [r for r in rows if r.a[k] < 0]
            right = [r for r in rows if r.a[k] > 0]
            stack.append((k, left+right))
            rows = [r for r in rows if not r.a[k]]
            if pair:
                low, high = sorted(pair, key=lambda r: r.a[k])
                rows.extend(r.cancel(high, k) for r in left if r is not low)
                rows.extend(r.cancel(low, k) for r in right if r is not high)
            else:
                rows.extend(l.cancel(h, k) for l in left for h in right)
        x = [F(0)]*self.n
        for k, lines in reversed(stack):
            lo, hi = [], []
            for r in lines:
                (lo if r.a[k] < 0 else hi).append((r.b-dot(r.a, x))/r.a[k])
            x[k] = ((max(lo)+min(hi))/2 if lo and hi else
                    max(lo)+1 if lo else min(hi)-1)
        self.check(x, None)
        return x, None
