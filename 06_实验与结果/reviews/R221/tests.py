"""R221 numerical and decision checks, with a second ray intersection in EN."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from engine import A,B,S,V,X,k,SHIFTS,b,axes,setup,boxes,Trial,MATS,LAWS,NAMES
from fit import gates


def direct(j,ratio,i,ray,law,mat,offset,move=0.,height=0.,flat=False):
    phase,amp = setup(j,ratio)
    u = ray-offset
    x = u
    def angles(y):
        return (y-move)@B.T*k+phase
    if flat:
        return np.ones(ray.shape[:-1])
    for _ in range(14):
        x = u+(np.sin(angles(x))@amp/k+height)[...,None]*A[i]
    angle = angles(x)
    slope = (np.cos(angle)*amp)@B
    normal = np.concatenate([-slope,np.ones(slope.shape[:-1]+(1,))],axis=-1)
    normal /= np.linalg.norm(normal,axis=-1,keepdims=True)
    si,vi = normal@S[i],normal@V[i]
    L,T = si/S[i,2],si*(S[i,2]+V[i,2])/(S[i,2]*(si+vi))
    albedo = (1.,1+.12*np.sin(angle).sum(axis=-1),
              1+.12*np.cos(angle[...,0]),1-.12*np.cos(angle[...,0]))[mat]
    return (L,T,(L+T)*.5)[law]*albedo


class Checks(unittest.TestCase):
    def test_same_images(self):
        for j,ratio in ((0,(1,3)),(4,(1,1)),(11,(3,1))):
            for i in (0,1):
                for law,mat in ((0,1),(1,2),(2,3)):
                    u = X[:,None,:]+boxes(5)[0]
                    ref = direct(j,ratio,i,u,law,mat,i*4*b)
                    alt = direct(j,ratio,i,u,law,mat,0,4*A[0],4)
                    self.assertLess(np.max(abs(ref-alt)),2e-14)

    def test_photometry_and_sign(self):
        j,ratio = 2,(3,1)
        phase,amp = setup(j,ratio)
        off,w = boxes(3)
        for mode in ("small","big","zero","six"):
            sc = Trial(j,ratio,mode)
            for idx in range(sc.num):
                d = (0,0,4,-4,8,4)[idx]
                move = 4*A[0] if idx==5 else 0
                z = np.sin(k*(X-move)@B.T+phase)@amp/k+d
                if idx==1:
                    z[:] = 0.
                left,one,two,right = sc.anonymous(idx,1,2)
                p = np.array([.32,-.68])
                val,grad = right(p,True)
                for i in (0,1):
                    u = (X-z[:,None]*A[i])[:,None,:]+off
                    obs = direct(j,ratio,i,u+i*(p@axes),2,1,i*SHIFTS[mode])@w
                    np.testing.assert_allclose(obs,np.exp((left,val)[i]),rtol=0,atol=1e-13)
                    for law in (0,1):
                        pred = direct(j,ratio,i,u,law,0,0,move,d,idx==1)@w
                        np.testing.assert_allclose(pred,(one,two)[i][:,law],rtol=0,atol=1e-13)
                for coord in range(2):
                    dp = np.eye(2)[coord]*1e-5
                    np.testing.assert_allclose(grad[:,coord],(right(p+dp)-right(p-dp))/2e-5,
                                               rtol=0,atol=2e-10)

    def test_decision(self):
        def row(x,r):
            return dict(x=x,rms=r,rec=[r,r])
        winner = [row([.5,.75,0],.008) for _ in range(3)]
        second = [row([.5,0,0],.016) for _ in range(3)]
        rows = [winner,second]
        self.assertEqual(gates(rows)["new"]["index"],0)
        winner[0]["x"][1] = .76
        self.assertEqual(gates(rows)["old"]["index"],0)
        self.assertEqual(gates(rows)["new"]["reason"],"edge")
        winner[1]["x"][1] = -.76
        self.assertIn("edge",gates(rows)["old"]["reason"])
        rows = [[row([0,0,0],v) for _ in range(3)] for v in (0.,1e-10)]
        self.assertIsNone(gates(rows)["old"]["index"])
        self.assertIsNone(gates(rows)["new"]["index"])


if __name__=="__main__":
    unittest.main(verbosity=2)
