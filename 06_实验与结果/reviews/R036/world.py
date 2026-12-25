"""Construct a sharp cone witness in the full physical PC01 model."""
from itertools import product

from audit import (A, B, C, D, HALF, I, L, MC, Q, R, T, Z, dot, mul, plus, rho, sweep, w)
from edge import HIGH, LOW, XI, cone


def faces(z, p):
    """All planes have fixed normals, affine intercepts in z."""
    def height(a):
        return (z+dot(p, plus(a, mul(-1, XI))))/(1-dot(p, T))

    def point(a):
        return plus(plus(a, mul(-1, XI)), mul(height(a), T))

    def row(fun):
        c = fun(Z)
        return (fun((1, 0))-c, fun((0, 1))-c, -c)

    return ([row(lambda a: -p[j]*point(a)[j]) for j in (0, 1)] +
            [row(lambda a: height(a)-dot(R[i], plus(a, mul(-1, XI)))-Q('1.25')+B)
             for i in I])


def sectors(z):
    result = []
    for p in A:
        rows = faces(z, p)
        cells = sweep([rows[:2], *[[r] for r in rows[2:]]])
        total = sum(cells[1::2])
        missing = total-cells[-1]
        lost = [sum(t for k, t in enumerate(cells) if (k & 1 and not k & (1 << i)))
                for i in I]
        result.append((missing, total, lost))
    assert sum(a[1] for a in result) == 1
    # Independent 2-D integral in a, compared to the 1-D boundary integral.
    loss = tuple(sum(rho(i, w(p))*lost[i-1] for p, (_, _, lost) in zip(A, result))
                 for i in I)
    assert loss == cone(z, XI)
    return result, loss


def allocation(loss):
    """Mass in target chart, ordered --, -+, +-, ++."""
    f = MC-sum(loss)/3
    wx, wy = MC-f-loss[0], (loss[2]-loss[1])/2
    total = MC+dot(T, (wx, wy))
    posx, posy = (total+wx/L[0])/2, (total+wy/L[1])/2
    pp = Q('.24')
    ground = (total-posx-posy+pp, posy-pp, posx-pp, pp)
    masses = tuple(y*(1-dot(p, T)) for p, y in zip(A, ground))
    assert sum(masses) == MC
    for i in I:
        assert sum(rho(i, w(p))*m for p, m in zip(A, masses))-loss[i-1] == f
    return masses


def interval():
    """Enclose all capacities by inclusion and all losses by continuity."""
    delta = 2*(HIGH-LOW)/(1-dot(L, T))
    ranges = [(x-delta, x+delta) for x in cone(LOW, XI)]
    corners = [allocation(k) for k in product(*ranges)]
    bounds = [(20, 147, 149, 173), (66, 254, 256, 279),
              (5, 87, 89, 207), (50, 228, 228, 339)]
    for j, p in enumerate(A):
        inner, outer = [], []
        for (a, b, c), (d, e, f) in zip(faces(LOW, p), faces(HIGH, p)):
            assert a == d and b == e
            inner.append((a, b, min(c, f)))
            outer.append((a, b, max(c, f)))
        lower = sweep([inner[:2]])[1]
        outside_upper = sweep([outer[:2], inner[2:]])[1]
        min_mass = min(t[j] for t in corners)
        max_mass = max(t[j] for t in corners)
        assert outside_upper < min_mass <= max_mass < lower
        o, m, n, l = (Q(k, 1000) for k in bounds[j])
        assert outside_upper <= o < m <= min_mass <= max_mass <= n < l <= lower
        print("sector", j, "outside <=, mass in, area >=", outside_upper, min_mass,
              max_mass, lower)


def direct(z):
    result, loss = sectors(z)
    masses = allocation(loss)
    flux = [Q(0)]*4
    for (missing, total, lost), m, p in zip(result, masses, A):
        c = (m-missing)/(total-missing)
        assert 0 < c < 1
        print("sector", *p, "interior radiance", c)
        flux[0] += missing+c*(total-missing)
        for i in I:
            flux[i] += rho(i, w(p))*(missing-lost[i-1]+c*(total-missing))
    assert flux[0] == MC
    assert min(flux[1:]) == max(flux[1:]) <= C
    means = [Q('.999')*flux[0]+Q('.001')]+[Q('.999')*x/9 for x in flux[1:]]
    for i, value in enumerate(means):
        target = Q('.072') if i else Q('.72')
        assert abs(target-value) <= Q('.001')
        print("camera", i, "mean before error", value, "error", target-value)


def main():
    assert B == Q('.01')+Q('.025')
    # The target tail illuminates a second chart square at (100,0).
    # All source tails shift in the +x direction. Other marks cannot contribute.
    far_h = (HIGH+L[0]*(100+HALF)+L[1]*HALF)/(1-dot(L, T))
    near_h = (HIGH+sum(L)*(HALF+B))/(1-dot(L, T))
    assert 100-HALF-far_h-B > 4
    assert 100-HALF-B-near_h > 4
    assert max(abs(d[0]) for d in D) == 1
    assert all(abs(x) <= B for x in (*XI, *(B*t for n in R for t in n)))
    interval()
    sectors(LOW)
    sectors(HIGH)
    direct(Q('.609874621133'))


if __name__ == "__main__":
    main()
