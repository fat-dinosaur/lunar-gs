"""R137. An exact N=4 certificate and finite numerical cross-checks (stdlib)."""
from fractions import Fraction as F
from math import cos, sin, pi, fsum, isclose, copysign
from unittest import TestCase, main


def require(a):
    if not a:
        raise AssertionError("rational enclosure failed")


def exact():
    # t=pi(x+1/2)/4. a=cos(pi/8), b=sin(pi/8).
    rl, rh = F(1414213562, 10**9), F(1414213563, 10**9)
    require(rl**2 < 2 < rh**2)
    al, ah = F(92387953, 10**8), F(92387954, 10**8)
    bl, bh = F(38268343, 10**8), F(38268344, 10**8)
    require(4*al**2 < 2+rl < 2+rh < 4*ah**2)
    require(4*bl**2 < 2-rh < 2-rl < 4*bh**2)
    require(2*al-1/(4*bl) > F(1193,1000))
    # Direct proof of the Jensen bound, independent of the quintic below.
    top = 2*ah
    lower = 1/(1+1/(4*bl))
    require(1+(top-lower)**2/4 < F(1179,1000)**2)
    # Q(u)=-8u^5+B u^3-C u, u=cos t. Its derivative is quadratic in u^2.
    B, D = (8+4*al+4*bl,8+4*ah+4*bh), (1+2*al+4*bl,1+2*ah+4*bh)

    def derivative(x):
        return -40*x**4+3*B[0]*x*x-D[1], -40*x**4+3*B[1]*x*x-D[0]

    for left,right,sign in ((3556,3557,1),(9303,9304,-1)):
        l,h = F(left,10000),F(right,10000)
        require(all(sign*v < 0 for v in derivative(l)))
        require(all(sign*v > 0 for v in derivative(h)))
        require(-8*h**5+B[0]*l**3-D[1]*h > -F(102,100))
        require(-8*l**5+B[1]*h**3-D[0]*l < F(102,100))
    require(-F(102,100) < -8+B[0]-D[1] < -8+B[1]-D[0] < F(102,100))


def d(n,N):
    return -1 if (n+n//N)%2 else 1


def coeff(N):
    return fsum(1/cos(k*pi/(2*N)) for k in range(1-N,N,2))/N


def trig(N,t):
    return fsum(cos(k*t)/cos(k*pi/(2*N)) for k in range(1-N,N,2))/N


def kernel(x,N):
    if not x:
        return 1.
    return sin(pi*x)*sin(pi*x/N)*N/(pi*x)**2


class Cases(TestCase):
    def test_rational(self):
        exact()

    def test_samples(self):
        a,b=cos(pi/8),sin(pi/8)
        for n in range(-64,65):
            t=pi*(n+.5)/4
            p=(a-b)*cos(t)+(a+b-.5)*cos(3*t)-cos(5*t)/2
            u=cos(t)
            self.assertAlmostEqual(p,d(n,4),places=11)
            self.assertAlmostEqual(p, -8*u**5+(8+4*a+4*b)*u**3-(1+2*a+4*b)*u,places=11)

    def test_blocks(self):
        for N in range(2,35):
            c=coeff(N)
            for n in range(-2*N,2*N):
                self.assertEqual(d(-1-n,N),d(n,N))
                self.assertAlmostEqual(trig(N,(n+.5)*pi/N),d(n,N),places=10)
                self.assertEqual(copysign(1,kernel(-.5-n,N)),d(n,N))
            for j in range(101):
                t=j*pi/200
                C=cos(t)*fsum(1/(sin(t)+sin((r+.5)*pi/N)) for r in range(N))/N
                self.assertAlmostEqual(trig(N,t),sin(N*t)+cos(N*t)*C,places=10)
                self.assertLessEqual(abs(trig(N,t)),c+1.e-11)

    def test_switch(self):
        # Check the signs and the approach to the two limits. No limit is inferred.
        for N in [2,3,4,5,8,13]:
            for j in [-500,-499,499,500]:
                s=(-1)**((N+1)*j)
                val=s*fsum((1 if n>=0 else -1)*d(n,N)*kernel(j*N-.5-n,N)
                           for n in range(-1000*N,1000*N))
                self.assertTrue(isclose(val,copysign(coeff(N),j),abs_tol=.001))


if __name__=="__main__":
    main(verbosity=2)
