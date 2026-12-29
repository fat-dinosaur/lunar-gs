"""Small CPU tests for E065 prior to opening any real scores."""
from types import SimpleNamespace
import torch
from patch65 import patch_term, terms
from ray import auxiliary

torch.set_num_threads(1)
torch.manual_seed(5)
k=SimpleNamespace(width=32,height=24,fx=40.,fy=40.,cx=16.,cy=12.,base=.2)
left=torch.rand(k.height,k.width,dtype=torch.float64)
images=torch.stack([left,torch.roll(left,-3,1)])
support=torch.ones_like(images,dtype=torch.bool)
valid=support.float()
good=torch.ones(12,dtype=torch.bool)


def call(disparity,eye,pair=images,mask=support,spread=0.):
    return patch_term(disparity,torch.full_like(disparity,spread),good,4,4,eye,k,pair,mask)


for side in (0,1):
    d=torch.full((12,),3.,dtype=torch.float64)
    value,gate=call(d,side)
    assert gate.count_nonzero()==9 and gate.max()>.7 and not gate.requires_grad
    assert 0<=value<1.e-4 and call(d,side,mask=~support)[1].sum()==0
    assert call(d,side,pair=torch.ones_like(images))[1].sum()==0
    assert call(d,side,pair=torch.stack([images[0],1-images[1]]))[1].sum()==0
    assert torch.allclose(call(d,side,spread=.25)[1],gate*.5)
    # In saturated basin the lagged gate is invariant under sufficiently small disparity shifts.
    d.fill_(3.08).requires_grad_()
    loss,g=call(d,side)
    assert torch.equal(g,gate)
    assert torch.autograd.grad(loss,d)[0].sum()>0
    assert torch.autograd.gradcheck(lambda v: call(v,side)[0],(d,),eps=1.e-6,atol=1.e-7)
    # A repeating pattern can have a high gate at an incorrect disparity.
    periodic=images[0,:,:4].repeat(1,8)
    pair=torch.stack([periodic,torch.roll(periodic,-3,1)])
    assert call(d.detach().fill_(7.),side,pair=pair)[1].max()>.7


class Mock:
    def xyz(self):
        u,v,d=self.p.unbind(1)
        z=k.fx*k.base/d
        return torch.stack(((u-k.cx)*z/k.fx,(v-k.cy)*z/k.fy,z),1)


model=Mock()
model.k=k
model.p=torch.tensor([[12.,12.,3.08],[12.1,12.1,2.97]],requires_grad=True)
model.q=torch.tensor([[1.,0.,.15,0.],[1.,0.,.01,0.]],requires_grad=True)
model.s=torch.tensor([[-2.,-2.,-4.],[-2.,-2.,-4.]],requires_grad=True)
model.a=torch.tensor([[2.],[1.]],requires_grad=True)
for eye in (0,1):
    for step in (37,38):
        old=auxiliary(model,eye,images.float(),valid,step,'D',support)
        outputs={m:terms(model,eye,images.float(),valid,step,m,support)
                 for m in ('D','DP','DT','PDSA')}
        assert torch.allclose(old,outputs['D'][0],atol=1.e-9)
        assert outputs['DT'][0]>=old and outputs['DT'][0]==outputs['PDSA'][0]
        assert outputs['D'][0]==outputs['DP'][0] and outputs['PDSA'][1]==outputs['DP'][1]
        assert outputs['D'][1]==outputs['DT'][1]==0
        grads=torch.autograd.grad(sum(outputs['PDSA'][:2]),(model.p,model.q,model.s,model.a),allow_unused=True)
        assert grads[3] is None and all(torch.isfinite(a).all() for a in grads[:3])
        if eye==0 and step==37:
            assert all(a.abs().sum()>0 for a in grads[:3])
print('E065 pass. Two eyes, both signs, constant, empty, anticorrelation, lagged gradient, periodic alias, factorial controls.')
