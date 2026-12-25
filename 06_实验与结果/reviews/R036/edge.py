"""Exact transport of projected light along transverse sections, PC01 only."""
from itertools import combinations
from audit import (A, B, C, D, HALF, I, L, MC, N, Q, R, T, Z,
                   corners, dot, improvements, mul, plus)


def envelope(planes):
    """Integrate max of affine endpoint pairs on [0,1]."""
    cuts = {Q(0), Q(1)}
    for (a, b), (c, d) in combinations(planes, 2):
        if (a-c)*(b-d) < 0:
            cuts.add((c-a)/(b-a+c-d))
    xs = sorted(cuts)
    result = Q(0)
    for l, r in zip(xs, xs[1:]):
        x = (l+r)/2
        result += (r-l)*max(a+(b-a)*x for a, b in planes)
    return result


def edge_loss(i, side, z, xi):
    """Integral of positive protrusion on entry (-1) or exit (+1) edges."""
    loss = Q(0)
    for axis in (0, 1):
        if not D[i][axis]:
            continue
        sign = side*(1 if D[i][axis] > 0 else -1)
        ends = [plus(a, mul(-1, xi)) for a in corners(Z, HALF) if a[axis] == sign*HALF]
        weight = abs(dot(N[i], plus(ends[0], mul(-1, ends[1]))))
        planes = [(Q(0), Q(0))]
        for p in A:
            planes.append(tuple((z+dot(p, u))/(1-dot(T, p))-dot(R[i], u)-Q('1.25')+B
                                for u in ends))
        loss += weight*envelope(planes)
    return loss


def entry(z, xi):
    return tuple(edge_loss(i, -1, z, xi) for i in I)


def residual(z):
    return MC-C-max(sum(entry(z, xi)) for xi in corners(Z, B))/3


def cone(z, xi):
    return tuple(edge_loss(i, -1, z, xi)-edge_loss(i, 1, z, xi) for i in I)


XI = (B, -B)
LOW, HIGH = Q('.60987'), Q('.609875')


def penalty(xi):
    x, y = xi
    return (max(0, y-x)**2+max(0, -y-x)**2)*Q(1, 4)


def exact_residual(z):
    return MC-C-sum(cone(z, XI))/3


def isolate():
    # This is an exclusion proof only after the uniform corner estimates below.
    lo, hi = LOW, HIGH
    assert exact_residual(lo) > 0 > exact_residual(hi)
    while hi-lo > Q(1, 10**13):
        mid = (lo+hi)/2
        if exact_residual(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo, hi


def main():
    for j in range(47, 66):
        z = Q(j, 100)
        print("entry only", z, residual(z))
    assert residual(Q('.60813')) > 0 > residual(Q('.60814'))
    # Upper bound on exit loss decrease relative to XI.
    cap = (Q('.61')+sum(L)*(HALF+B))/(1-dot(L, T))
    assert HIGH < Q('.61') and cap < Q('1.25')-B
    length = HALF-Q('1.25')+B+cap
    assert 0 < B < length < HALF-B
    rate = (1+sum(L)/(1-dot(L, T)))*length
    assert 2*B*rate < Q('.016')
    ref = sum(entry(LOW, XI))
    assert ref > Q('.187')
    for xi in corners(Z, B):
        if xi != XI:
            bound = sum(entry(HIGH, xi))+penalty(xi)
            assert bound < Q('.167')
            assert bound+2*B*rate < ref
            print("competitor", *xi, "entry+penalty", bound)
    # Along the left edge the first term is active, and at most one negative
    # term can be active. The aggregate at XI is strictly increasing in z.
    assert (LOW+L[0]*(HALF+B))/(1+T[0]*L[0]) > Q('1.25')-HALF-2*B
    assert penalty(XI) == 0
    for z in (LOW, HIGH):
        print("threshold test", z, exact_residual(z))
    lo, hi = isolate()
    scale = 10**12
    assert exact_residual(lo) > 0 > exact_residual(hi)
    assert lo*scale//1 == hi*scale//1 == 609874621132
    print("root bracket", lo, hi, "floor at 12 decimal places", lo*scale//1)
    for b in (Q('.4'), Q('.92')):
        print("at conservative cutoff", LOW, b, *improvements(LOW, b))


if __name__ == "__main__":
    main()
