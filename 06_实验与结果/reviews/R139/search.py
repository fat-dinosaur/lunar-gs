"""Find candidate witnesses with binary64 arithmetic. No certification here."""
from json import dumps
from math import ceil, cos, floor, fsum, pi, prod, sin

SCALE = 10**15
TICKS = 10**12


def reference(n):
    return {r: (2 if r else 1) / (n * cos(r*pi/(2*n))) for r in range(n-1, -1, -2)}


def value(c, t):
    return fsum(a*cos(r*t) for r, a in c.items())


def corrected(n, h, b):
    c = h.copy()
    for j, x in enumerate(b):
        c[n-1-2*j] -= x/2
        c[n+1+2*j] = -x/2
    return c


def solve(rows):
    # Elementary elimination. Each row ends with the right hand side.
    for j in range(len(rows)):
        p = max(range(j, len(rows)), key=lambda i: abs(rows[i][j]))
        rows[j], rows[p] = rows[p], rows[j]
        pivot = rows[j][j]
        rows[j] = [v/pivot for v in rows[j]]
        for i, row in enumerate(rows):
            if i != j:
                rows[i] = [x-row[j]*y for x, y in zip(row, rows[j])]
    return [row[-1] for row in rows]


def restricted(n, h, ts):
    # Compute the optimal value and correction on just these k+1 points.
    y = [sin(t)**2 for t in ts]
    if len(set(y)) != len(y) or min(abs(cos(n*t)*cos(t)) for t in ts) < 1e-13:
        return -1.0, []
    weights = [1/(cos(n*t)*cos(t)*prod(y[i]-v for j, v in enumerate(y) if j != i))
               for i, t in enumerate(ts)]
    rows = [[cos(n*t)*cos((2*j+1)*t) for j in range(len(ts)-1)] +
            [1 if w > 0 else -1, value(h, t)] for t, w in zip(ts, weights)]
    answer = solve(rows)
    return abs(answer[-1]), answer[:-1]


def peaks(c):
    # Search *only*. A missed stationary point cannot validate an upper bound.
    def deriv(t):
        return fsum(-a*r*sin(r*t) for r, a in c.items())

    yield abs(value(c, 0)), 0.0
    yield abs(value(c, pi/2)), pi/2
    count = 10*max(c)
    t0, d0 = 0.0, 0.0
    for i in range(1, count+1):
        t1 = i*pi/(2*count)
        d1 = deriv(t1)
        if d0*d1 < 0 or d1 == 0:
            l, r = t0, t1
            for _ in range(48):
                mid = (l+r)/2
                if deriv(mid)*d0 > 0:
                    l = mid
                else:
                    r = mid
            t = (l+r)/2
            yield abs(value(c, t)), t
        t0, d0 = t1, d1


def exchange(n, k, h):
    ts = [round(n*i/(2*k+1))*pi/n for i in range(k+1)]
    for _ in range(100):
        lo, b = restricted(n, h, ts)
        hi, t = max(peaks(corrected(n, h, b)))
        if abs(hi-lo) < 5e-13:
            return lo, hi, b, ts
        options = [ts[:i]+[t]+ts[i+1:] for i in range(k+1)]
        ts = max(options, key=lambda s: restricted(n, h, s)[0])
    raise RuntimeError((n, k, ts, lo, hi))


def record(n, k):
    if k == n//2:
        return dict(N=n, k=k, kernel=2*n, lower=TICKS, upper=TICKS)
    h = reference(n)
    lo, hi, b, ts = exchange(n, k, h)
    return dict(N=n, k=k, b=[round(v*SCALE) for v in b],
                u=sorted(round(cos(t)*SCALE) for t in ts),
                lower=floor(lo*TICKS)-2, upper=ceil(hi*TICKS)+2)


def generate():
    return [record(n, k) for n, ks in ((4, range(3)), (7, range(4)), (64, (0, 1, 2, 3, 4, 32)))
            for k in ks]


if __name__ == "__main__":
    print("[\n" + ",\n".join("  "+dumps(row) for row in generate()) + "\n]")
