"""R129: exact arithmetic illustrations. No empirical inputs or optimization solver."""
from fractions import Fraction as F
from itertools import product
from unittest import TestCase, main


def diff(r, J, G):
    return (abs(G+J/2)-abs(G-J/2))/r


def minradius(d, lo, hi):
    r=max(lo,min(d/2,hi))
    return r*r-d*r


class Tests(TestCase):
    def test_absolute_identity(self):
        for i,j in product(range(-16,17),repeat=2):
            J,G=F(i,7),F(j,5)
            sign=(J*G>0)-(J*G<0)
            self.assertEqual(diff(F(1),J,G),sign*min(abs(J),2*abs(G)))
        self.assertEqual(diff(F(1),F(0),F(-1)),0)
        self.assertEqual(diff(F(1),F(-2),F(-1)),2)

    def test_interval_dual(self):
        for i,j,k in product(range(6),range(6),range(21)):
            lo,hi=sorted([F(i,3),F(j,3)])
            d=F(k,5)
            alpha=max(0,2*lo-d)
            beta=max(0,d-2*hi)
            self.assertEqual(minradius(d,lo,hi),
                             -(d+alpha-beta)**2/4+alpha*lo-beta*hi)

    def test_full_rank_failure(self):
        # In one dimension the shell is [1,2], q=0, v=1.
        # Every feasible point attains gain one, yet D(v)/U=1/2.
        for i in range(100):
            u=1+F(i,99)
            self.assertEqual(diff(u,u,u**2-u/2),1)
        # In two dimensions u_1=1, ||u||=2 is also possible.
        self.assertEqual(diff(F(2),F(1),F(7,2)),F(1,2))

    def test_nonattainment(self):
        # At the tangency a=l=U=1, p=(1/2,1), u=(1,0).
        self.assertEqual(diff(F(1),F(1),F(1,2)),1)
        for j in (0,1,10,10**20):
            x=F(j)+F(1,2)
            # sqrt(x^2+1)-x = 1/(sqrt(x^2+1)+x) in (0,1/(2x)).
            self.assertGreater(x*x+1,x*x)

    def test_energy_lift(self):
        # q=3e2, p=q+e1/2. With U=1 and u1>=1 the only u is e1.
        self.assertEqual(diff(F(1),F(1),F(1,2)),1)
        # Without the upper bound x=(1,3/2) witnesses even at w=0.
        norm2=1+F(3,2)**2
        self.assertEqual(3*F(3,2)-norm2,F(5,4))
        self.assertGreater(norm2,1)

    def test_amplification_branch(self):
        # u1=1, 1<=||u||<=2, q=6 e1, v=-2 e1.
        # D(-v)=2, D(p)=5. Largest guaranteed gain = 1.
        for i in range(101):
            r=1+F(i,100)
            self.assertGreaterEqual(diff(r,F(-2),r*r-5),1)
        self.assertEqual(diff(F(2),F(-2),F(-1)),1)

    def test_origin_discontinuity_guard(self):
        # E=R^3, A=[e1,e2], a=(-1/2,1/2), L=1, p=-2 e1.
        # For theta>0 dual optimum is -theta/2; supremum zero.
        for i in (1,2,3,4,100,10**10):
            t=F(1,i)
            z1,z2=2-t,t
            f=1-t+(z2-z1)/2-((z1-2)**2+z2**2)/(4*t)
            self.assertEqual(f,-t/2)
            self.assertLess(f,0)


if __name__=="__main__":
    main(verbosity=2)
