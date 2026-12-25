"""Small sparse exact LP. Origin feasible. Coefficients and bounds are Fraction."""

from fractions import Fraction


def _subtract(row, multiple, other):
    for j, v in other.items():
        new = row.get(j, 0) - multiple * v
        if new:
            row[j] = new
        else:
            row.pop(j, None)


def solve(gain, constraints, pivot_limit):
    """Max gain @ x with x>=0, A x <= b. Return primal, dual and pivot count.

    Rows store basic = rhs - sum(a_j * nonbasic_j); objective stores reduced
    costs. All variables have explicit upper bounds. Bland's rule handles ties.
    """
    n = len(gain)
    costs = {j: a for j, a in enumerate(gain) if a}
    basis = {n + i: (b, a.copy()) for i, (a, b) in enumerate(constraints)}
    pivots = 0
    while True:
        enter = min((j for j, a in costs.items() if a > 0), default=None)
        if enter is None:
            break
        if pivot_limit is not None and pivots >= pivot_limit:
            raise RuntimeError("exact pivot budget exhausted, no certified optimum")
        pivots += 1
        ratio, leave = min(
            (b / a[enter], i)
            for i, (b, a) in basis.items()
            if a.get(enter, 0) > 0
        )
        _, old = basis.pop(leave)
        pivot = old.pop(enter)
        a = {j: c / pivot for j, c in old.items()}
        a[leave] = Fraction(1) / pivot
        for i, (b, row) in basis.items():
            if enter in row:
                scale = row.pop(enter)
                _subtract(row, scale, a)
                basis[i] = (b - scale * ratio, row)
        _subtract(costs, costs.pop(enter), a)
        basis[enter] = (ratio, a)
    x = tuple(basis[j][0] if j in basis else Fraction(0) for j in range(n))
    y = tuple(-costs.get(n + k, Fraction(0)) for k in range(len(constraints)))
    return x, y, pivots
