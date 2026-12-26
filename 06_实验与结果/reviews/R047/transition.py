"""Post-hoc exact classification on the integer reciprocal slope family."""
from fractions import Fraction as F
from feasibility import A, EPS, enclose


def shifted(bounds, target):
    a, b = bounds
    return (target-EPS*b)/(1-EPS), (target-EPS*a)/(1-EPS)


def budget(n):
    lo, hi = [0]*6, [0]*6
    for j in range(6):
        for i in range(6*n):
            s = F(i*i,n*n) + j*j
            if s >= 36:
                break
            low, high = enclose(s)
            copies = (1 if i == 0 else 2) * (1 if j == 0 else 2)
            for k,v in enumerate((1, i*i, j*j, i**4-i*i, j**4-j*j, (i*j)**2)):
                lo[k] += low*copies*v
                hi[k] += high*copies*v
    return [(F(l, hi[0]), F(r, lo[0])) for l,r in zip(lo, hi, strict=True)]


def axis(m, q):
    # Symmetric seven-point distribution. Interval arithmetic gives lower
    # bounds on every entry for every prior moment within its enclosure.
    a, b = m
    low, high = q
    w3 = F(1,65536)
    w2lo, w2hi = (low-144*w3)/24, (high-144*w3)/24
    w1lo, w1hi = (a-8*w2hi-18*w3)/2, (b-8*w2lo-18*w3)/2
    w0lo = 1-2*(w1hi+w2hi+w3)
    out = (w0lo, w1lo, w2lo, w3)
    assert min(out) > 0
    return out


def positive(budget):
    _, i, j, a, b, ij = budget
    mx, my = shifted(i,A), shifted(j,A)
    qx, qy = shifted(a,3*A*A-A), shifted(b,3*A*A-A)
    mxy = shifted(ij,A*A)
    wx, wy = axis(mx,qx), axis(my,qy)
    assert min(mx + my) > 0
    delta = max(abs(mxy[0] - mx[1]*my[1]), abs(mxy[1] - mx[0]*my[0]))
    basis = (F(1), F(1,2), F(0), F(0))
    floor = min(x*y-delta*basis[r]*basis[s]
                for r,x in enumerate(wx) for s,y in enumerate(wy))
    assert floor > 0
    return floor


def main():
    lower = []
    for n in range(1, 64):
        b = budget(n)
        if n <= 27:
            lower.append(positive(b))
            print(n, "strict core lower", f"{float(lower[-1]):.9g}", "spent Q upper",
                  f"{float(EPS*b[3][1]):.9g}")
        else:
            assert EPS*b[3][0] > 3*A*A-A
            print(n, "infeasible spent Q lower", f"{float(EPS*b[3][0]):.9g}")
    print("minimum certified core v", f"{float(min(lower)):.12g}")
    # For N >= 64 the two bands in the proof give a uniform contradiction.
    assert F(15,16)**4 / F(11,4)**2 > F(1,10)
    assert (64*F(8,9)**4)**9 > F(11,4)**32
    assert F(3,2)**4 - F(3,2)**2/64**2 > 5
    contradiction = EPS*64**4*(F(99,1000)+F(5,64))/(3*(2+F(1,64)))
    print("N>=64 lower", contradiction, float(contradiction))
    assert contradiction > 3*A*A-A


if __name__ == "__main__":
    main()
