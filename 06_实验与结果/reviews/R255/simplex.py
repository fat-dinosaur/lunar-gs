"""R255 independent exact LP. Maximise c.x with A.x <= b, x>=0, b>=0."""
from fractions import Fraction as F
from math import gcd, lcm


def integers(values):
    """Return integer numerators followed by a positive common denominator."""
    den = lcm(*(v.denominator for v in values))
    return [v.numerator * (den // v.denominator) for v in values] + [den]


def maximum(c, constraints):
    """Slack basis at zero. Pivot by Bland's rule and verify primal/dual from scratch."""
    # Input rows are scaled by positive factors, as is the objective.
    source = [integers(row + [b])[:-1] for row, b in constraints]
    costs = integers(c)
    n, m = len(c), len(source)
    assert all(len(row) == n + 1 and row[n] >= 0 for row in source)

    # basic_i = (rhs - sum(column_j * nonbasic_j))/den, last row is the objective.
    tab = [row + [1] for row in source] + [[-v for v in costs[:-1]] + [0, 1]]
    basic, free = list(range(n, n+m)), list(range(n))
    while True:
        col = min((j for j in range(n) if tab[m][j] < 0), key=free.__getitem__, default=None)
        if col is None:
            break
        leaving = None
        for i in range(m):
            row = tab[i]
            if row[col] <= 0:
                continue
            if leaving is None:
                leaving = i
            else:
                prev = tab[leaving]
                if (row[n]*prev[col], basic[i]) < (prev[n]*row[col], basic[leaving]):
                    leaving = i
        if leaving is None:
            raise ArithmeticError("unbounded LP")
        basic[leaving], free[col] = free[col], basic[leaving]
        pivot = tab[leaving]
        p = pivot[col]
        pivot[col], pivot[-1] = pivot[-1], p
        for i, row in enumerate(tab):
            if i == leaving or not row[col]:
                continue
            t, row[col] = row[col], 0
            den = row[-1]*p
            new = [a*p - t*b for a, b in zip(row, pivot)]
            new[-1] = den
            g = gcd(*new)
            tab[i] = new if g == 1 else [v//g for v in new]

    # Reconstruct both sides, then check against the original scaled input.
    xd = lcm(*(tab[i][-1] for i in range(m) if basic[i] < n))
    x = [0]*n
    for i, var in enumerate(basic):
        if var < n:
            x[var] = tab[i][n]*(xd//tab[i][-1])
    y, yd = [0]*m, tab[m][-1]
    for j, var in enumerate(free):
        if var >= n:
            y[var-n] = tab[m][j]
    assert min(x) >= 0 and min(y) >= 0 and min(xd, yd) > 0
    ax = [sum(a*v for a, v in zip(row, x)) for row in source]
    assert all(val <= row[n]*xd for val, row in zip(ax, source))
    ya = [sum(a*v for a, v in zip(col, y)) for col in zip(*source)]
    assert all(ya[j] >= costs[j]*yd for j in range(n))
    cx = sum(a*v for a, v in zip(costs, x))
    assert cx*yd == ya[n]*xd == tab[m][n]*xd
    return F(cx, xd*costs[-1]), [F(v, xd) for v in x]
