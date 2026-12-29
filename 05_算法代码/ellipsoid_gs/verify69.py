"""Reference-free checks for E069. Test only the interior of each discrete support region."""
import torch
from anchor69 import build_weights, penalty


def run():
    torch.set_num_threads(1)
    torch.manual_seed(69)
    left=torch.rand(32,48)
    images=torch.stack((left,torch.roll(left,-4,1)))
    ok=torch.ones_like(images,dtype=torch.bool)
    prior=torch.full_like(left,4.)
    prior[:2,:]=float('nan')
    prior[3,8]=0.
    d,g,gate,u,s=build_weights(prior,ok,images,ok)
    assert gate[10,10]>.25 and gate[:,0].sum()==0 and not gate[3,8]
    assert torch.equal(s.flatten().sort().values,gate.flatten().sort().values)
    torch.testing.assert_close(u.sum(),gate.sum())
    assert not (u[~g]>0).any() and not (s[~g]>0).any()
    assert gate.sum()>0 and not gate.requires_grad
    assert torch.equal(s,build_weights(prior,ok,images,ok)[-1])
    assert build_weights(prior,ok,images,torch.zeros_like(ok))[2].count_nonzero()==0
    for metres in (False,True):
        z=torch.tensor([3.,6.],dtype=torch.double,requires_grad=True)
        w=torch.tensor([.5,.25],dtype=torch.double,requires_grad=True)
        def loss(w,z):
            return penalty(z.new_tensor([5.]),z.new_ones(1),w.sum().view(1),(w*z).sum().view(1),16.,metres)[0]
        assert loss(w,z)>0 and torch.autograd.gradcheck(loss,(w,z))
        gw,gz=torch.autograd.grad(loss(w,z),(w,z))
        assert gz.min()>0 and gw[0]<0 and gw[1]>0
        torch.testing.assert_close(loss(w*.9,z),loss(w,z))
        assert loss(w*.25,z)==0
        assert loss(w,torch.full_like(z,3.2))<1.e-22
    print('pass: support, NaN prior, equal weight budget, deterministic permutation, metric and disparity gradients')


if __name__=='__main__':
    run()
