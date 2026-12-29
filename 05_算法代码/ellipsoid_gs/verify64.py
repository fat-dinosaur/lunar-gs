"""Torch CPU regression against the full joint covariance; no observation files."""
import numpy as np
import torch
from field import Rig
from train_core import rotation
from ray import moments,footprint


def main():
    torch.manual_seed(64)
    k=Rig(115,97,118.,117.,57.,48.,.29)
    N=111
    x=torch.randn(N,3,dtype=torch.double)
    x[:,2]=torch.rand(N,dtype=torch.double)*7+2
    q=torch.randn(N,4,dtype=torch.double)
    s=torch.rand(N,3,dtype=torch.double)*.03+.001
    for eye in (0,1):
        S,bx,by,v,m=moments(x,rotation(q),s,eye,k)
        Q=rotation(q).numpy()
        cov=(Q*s.numpy()[:,None,:]**2)@Q.transpose(0,2,1)
        for j,xyz in enumerate(x.numpy()):
            X,Y,Z=xyz-[eye*k.base,0.,0.]
            p=np.array([X/Z,Y/Z,1.])
            J=np.array([[k.fx/Z,0.,-k.fx*X/Z**2],[0.,k.fy/Z,-k.fy*Y/Z**2]])
            b=cov[j,2]@J.T@np.linalg.inv(J@cov[j]@J.T)
            np.testing.assert_allclose([bx[j],by[j]],b,atol=1.e-12)
            np.testing.assert_allclose(v[j],1./(p@np.linalg.inv(cov[j])@p),atol=1.e-14)
            np.testing.assert_allclose(m[j],p@cov[j]@p/(p@p),atol=1.e-14)
    x.requires_grad_()
    q.requires_grad_()
    s.requires_grad_()
    def read(x,q,s):
        return torch.cat(moments(x,rotation(q),s,1,k)[1:])
    assert torch.autograd.gradcheck(read,(x[:3],q[:3],s[:3]),eps=1.e-7,atol=1.e-6)
    a=torch.tensor([8.,8.])
    valid=torch.ones(k.height,k.width)
    sig=(a*0+.7,a*0,a*0+.7)
    idx,px,py,_,wt,*_=footprint(a,a,torch.tensor([4.,3.]),torch.tensor([.8,.6]),sig,k,valid,1)
    np.testing.assert_equal(idx.numpy(),[1,0])
    np.testing.assert_allclose(wt.numpy(),np.array([.6,.32])/.92,rtol=1.e-6)
    print('222 geometry cases, noncentral gradcheck, unoccluded and rear weight OK')


if __name__=='__main__':
    main()
