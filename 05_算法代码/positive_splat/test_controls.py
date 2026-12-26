import unittest
import numpy as np

from phase_controls import basis, fast, FAST
from camera import Camera, lattice, material, PHASE, STEPS, area_nodes
from moment import VAR


class TestControls(unittest.TestCase):
    def test_stencil(self):
        x=np.arange(-1.,3.)
        for s in np.linspace(-1.2,1.8,14):
            a,b,c=basis(s)
            for k in range(4):
                d=k*s**max(0,k-1)
                dd=k*(k-1)*s**max(0,k-2)
                np.testing.assert_allclose(np.array([a,b,c])@x**k,[s**k,d,dd],atol=3e-14)

    def test_response(self):
        for k in FAST:
            for v in range(3):
                cam=Camera(2,1,v)
                h=.5
                pts=lattice(h)
                mat=material(pts)[0]
                for p in (0,1,3):
                    q=cam.project(np.array(PHASE[p])*h)[0]
                    eps=h*1.e-5
                    y=[]
                    for t in (-eps,0.,eps):
                        ker=fast(*cam.project(pts,t)[:2],q,h,k)
                        y.append(ker.apply(mat))
                    self.assertLess(abs((y[2][0]-y[0][0])/(2*eps)-y[1][1]),2.e-8)

    def test_affine(self):
        A=np.array([[1.2,.3],[-.17,.95]])
        b=np.array([.15,-.2])
        dA=np.array([[.1,-.13],[.018,-.01]])
        db=np.array([-.6,.25])
        h=.5
        g=lattice(h)
        P=g@A.T+b
        dP=g@dA.T+db
        x=h*np.array([-.45,.1])
        q=A@x+b
        v=np.linalg.solve(A,-(dA@x+db))
        for m in FAST:
            f=fast(P,dP,q,h,m)
            for k in range(2):
                u=g[...,k]
                np.testing.assert_allclose(f.apply(u**3),
                    (x[k]**3+3*VAR*h*h*x[k],3*(x[k]**2+VAR*h*h)*v[k]),atol=1.e-13)
            np.testing.assert_allclose(f.apply(g[...,0]*g[...,1]),
                                        (x[0]*x[1],x[0]*v[1]+x[1]*v[0]),atol=1.e-13)


if __name__=="__main__":
    unittest.main()
