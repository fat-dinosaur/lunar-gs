"""Finite differences and independent NumPy reference. No E047 textures or scan."""
import os
import unittest
import numpy as np
from plane import Matcher

def pred(x,r,cubic):
    k=np.floor(x).astype(int)
    t=x-k
    j=np.arange(len(t))
    if not cubic:
        return (1-t)*r[j,k]+t*r[j,k+1]
    def kern(s):
        a=abs(s)
        return np.where(a<1,1.5*a**3-2.5*a**2+1,-.5*a**3+2.5*a**2-4*a+2)
    return sum(r[j,k+q]*kern(t-q) for q in (-1,0,1,2))

def brute(z,mode,d,rows,cols,left,right,geom,cubic):
    x=(cols-25)/3
    y=(rows-9)/3
    q=np.c_[np.ones_like(x),x,y][:,:len(z)]
    base=d[9,25] if geom=='P' else d[rows,cols]
    u=cols-base-q@z
    b=pred(u,right[rows],cubic)
    a=left[rows,cols]
    w=np.exp(-.5*(x**2+y**2)/.36);w/=w.sum()
    if mode=='B':
        design=np.c_[a,np.ones_like(a)]
        co=np.linalg.lstsq(np.sqrt(w[:,None])*design,np.sqrt(w)*b,rcond=None)[0]
        g=co[0].clip(.5,2.)
        b=b-(w@b-g*(w@a));a=g*a
    elif mode=='C':
        def scale(k):
            t=k-w@k
            return t/np.sqrt(w@t**2)
        a=scale(a);b=scale(b)
    return np.sqrt(w)*(b-a)

def fixture():
    y,x=np.mgrid[:19,:43]
    left=.4+.09*np.cos(.8*x+.4*y)+.03*np.sin(y-x/5)+.05*np.sin(x*1.3+.21*y)
    r=np.roll(left,-6,axis=1)
    q=np.zeros_like(y,bool);q[9,25]=True
    photo=np.stack([left,1.33*r+.08])
    valid=np.ones_like(photo,dtype=bool)
    return photo,6.27+.02*(x-25)-.03*(y-9),valid,q

class TestMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=Matcher(os.environ['PLANE_LIB'])

    def test_step(self):
        photo,d,valid,q=fixture()
        for geo in 'PDU':
            for mode in 'FBC':
                for cubic in (False,True):
                    a=self.m.fit(photo,d,valid,q,geo,mode,cubic=cubic,steps=1)
                    rows,cols=np.mgrid[6:13,22:29]
                    def func(z):
                        return brute(z,mode,d,rows.ravel(),cols.ravel(),*photo,geo,cubic)
                    t=np.zeros(1 if geo=='U' else 3)
                    res=func(t)
                    j=np.array([(func(t+eps)-func(t-eps))/2.e-5 for eps in np.eye(len(t))*1.e-5]).T
                    h=j.T@j
                    prop=np.linalg.solve(h+np.eye(len(t))*(1.e-12+.02*np.trace(h)/len(t)),-j.T@res)
                    prop*=min(1,.6/np.linalg.norm(prop,1))
                    nxt=func(prop)
                    if nxt@nxt>=res@res:
                        prop=t
                    got=np.array([a['d'][0]-d[9,25],3*a['sx'][0],3*a['sy'][0]])[:len(t)]
                    np.testing.assert_allclose(a['before'][0],res@res,atol=1.e-11)
                    np.testing.assert_allclose(got,prop,rtol=1e-6,atol=1.e-7)
                    np.testing.assert_allclose(a['after'][0],func(prop)@func(prop),atol=1e-7)

    def test_exact(self):
        photo,d,valid,q=fixture()
        for light in ('B','C'):
            for interp in (False,True):
                a=self.m.fit(photo,d,valid,q,'P',light,cubic=interp)
                np.testing.assert_allclose(a['d'],6,atol=1e-5)
                np.testing.assert_allclose(a['sx'],0,atol=1e-5)
                np.testing.assert_allclose(a['sy'],0,atol=1e-5)
                self.assertLess(a['after'][0],1.e-11)

    def test_gate(self):
        photo,d,valid,q=fixture()
        a=self.m.fit(photo,d,valid,q,budget=.05)
        self.assertLessEqual(abs(a['d'][0]-d[q][0]),.050000001)
        self.assertGreater(a['clipped'][0],0)
        valid[1]=False
        a=self.m.fit(photo,d,valid,q)
        self.assertEqual(a['skip'][0],1)
        self.assertEqual(a['d'][0],d[q][0])
        valid[1]=True
        photo[0]=.3
        self.assertEqual(self.m.fit(photo,d,valid,q)['skip'][0],2)
        with self.assertRaises(ValueError):
            self.m.fit(photo,d*0,valid,q)
        with self.assertRaises(ValueError):
            self.m.fit(photo,d,valid,q,radius=11)
        with self.assertRaises(ValueError):
            self.m.fit(photo,d,valid,q,budget=np.nan)

    def test_borders(self):
        photo,d,valid,q=fixture()
        q[:]=True
        valid[1,::3,11::2]=False
        d[:]=6.4
        a=self.m.fit(photo,d,valid,q,'D','C')
        self.assertTrue(np.all(a['after']<=a['before']))
        self.assertTrue(np.all(a['travel']<=1.6000000001))
        self.assertTrue(np.all(a['d'][a['skip']>0]==d[q][a['skip']>0]))
        self.assertGreater((a['skip']==0).sum(),500)

if __name__=='__main__':
    unittest.main()
