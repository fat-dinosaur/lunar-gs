"""Integer/rational side conditions for R103 and R110. Run without inputs."""
from fractions import Fraction as F
from math import comb, factorial, prod

A = F(3, 5)
B = [F(x, 100) for x in (100, 4, 78, -40, 15)]
E0, E1 = F(27, 10), F(68, 25)


def check(test):
    if not test:
        raise ArithmeticError("failed inequality")


def product(p, q):
    w = [F(0)] * (len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            w[i+j] += x*y
    return w


def norms(slope):
    # Evaluate P and w^4 by Horner over Re/Im polynomials, w=A+(slope+i)*r.
    def norm(b):
        r, i = [b[0]], [F(0)]
        for coeff in b[1:]:
            tr, ti = product(r, [A, slope]), product(i, [A, slope])
            r, i = [x-y for x, y in zip(tr, [0]+i)], [x+y for x, y in zip(ti, [0]+r)]
            r[0] += coeff
        return [x+y for x, y in zip(product(r, r), product(i, i))]
    return norm([1, 0, 0, 0, 0]), norm(B)


def polynomials():
    w, p = norms(0)
    f = [x-y for x, y in zip([0, 0]+[r-s for r, s in zip(w, p)],
                              [F(7, 5)*r for r in w]+[0, 0])]
    check(f[1::2] == [0]*5)
    coeff = [F(-45927, 1953125), F(-55116369, 156250000),
             F(-1566727, 1562500), F(-245363, 62500), F(69, 625), 0]
    check(f[::2] == coeff and sum(c*100**j for j, c in enumerate(coeff)) > 0)
    w, p = norms(-1)
    q = [16*x-y for x, y in zip(w, p)]
    a = F(2, 5)
    right = [sum(q[j]*comb(j, k)*a**(j-k) for j in range(k, 9)) for k in range(9)]
    left = [sum(q[j]*a**j*comb(8-j, k-j) for j in range(k+1)) for k in range(9)]
    check(min(left+right) > 0)
    print("Q coefficient minima (left, right)", min(left), min(right))


def analytic():
    check(sum(abs(b)/A**j for j, b in enumerate(B)) < 7)
    check(7**2*2*4 < 8**3)
    check(2**4*2**3*F(6, 5)**6 < F(9, 2)**4)  # first segment
    check(1-A/7 > F(91, 100))
    h, d, dd = F(103, 100), F(56, 1000), F(19, 100)
    for k, cap in enumerate((h, d, dd)):
        check(sum(abs(b)*prod(range(j, j+k))*F(100, 91)**(j+k)/7**j
                  for j, b in enumerate(B)) < cap)
    check(h/2+d < A and 8*(h/4+d+dd)**4 < 1)
    check(A*F(4, 3) < F(85, 100) and h*F(4, 9) < F(1, 2))
    ell = F(3, 10)
    check(F(6, 5)*(ell+F(85, 100)*3*ell**2+15*ell**3/2)**2 < F(9, 10)**2)
    check(F(3, 2)*h+1+1 < 5 and 50000 < 2**250)
    check(F(7, 10)-F(55, 100) >= F(1, 10))
    check(B[2]-A*B[1]-B[1]**2/2 == F(472, 625))


def series(root, size, bits, lost, tail):
    # root^2 is the endpoint. Tangent tail <= 2^10 exp(-root^6/3).
    x = root**6/3
    m = x.numerator // x.denominator
    check(2*5**7*(E1*x/size)**size < F(1, 2**tail))
    check(2**10/E0**m < F(1, 2**tail))
    check(2*5**7*size**2*E1**(m+1) < 2**(bits-lost))


def rounding():
    e6 = sum(F(1, factorial(i)) for i in range(7))
    check(E0 < e6 < e6+F(8, 7*factorial(7)) < E1)
    series(F(5), 22000, 18000, 10000, 7000)
    series(F(49, 10), 17000, 15000, 7000, 6500)
    check(20*(4000+F(2**18000, 5**8001)) < 2**20)
    # Scalar series on a complex circle of radius 64 in the step variable.
    # For derivatives through degree 2 the geometric tail ratio is <= 1/32.
    base = 196 * 2**100 * E1**448 / 64**1101
    check(8*1101**2*base*F(32, 31) < F(1, 2**5800))
    check(196*1101**2*E1**8 < 2**100)
    check(8*1101**4*E1**26 < 2**100)
    check(3*196*441*E1**3080 < 2**4599)
    # Exact integral of each exponential polynomial, bounding exp(-31.2) by 2.7^-31.
    lost = sum(abs(B[j])/A**j*sum((52*A)**r/factorial(r) for r in range(j))
               for j in range(1, 5)) / E0**31
    check(lost < F(1, 10**9))
    print("reset contribution < 1e-9, local remainders < 2^-5800")


if __name__ == "__main__":
    polynomials()
    analytic()
    rounding()
    print("rational checks passed")
