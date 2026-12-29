"""Local, reference-free gradient controls for E068. FP32 Adam on CPU."""
from types import SimpleNamespace
import numpy as np
import torch
from neo68 import _rewrite_grad_for_adam, _remap_lineage, _compute_binocular_lock
from update68 import ARMS, update


def step_test():
    p=torch.zeros((100,2),dtype=torch.float64)
    opt=torch.optim.Adam([p],lr=.01,eps=1.e-10)
    p.grad=torch.ones_like(p)*1.e-6
    opt.step()
    p.grad.fill_(1.e-6)
    target=torch.linspace(-.3,.3,p.numel(),dtype=p.dtype).reshape_as(p)
    old=p.clone()
    _rewrite_grad_for_adam(p,target,opt,p.grad.clone())
    opt.step()
    torch.testing.assert_close((old-p)/.01,target,atol=1.e-12,rtol=1.e-10)
    # Nonzero residual from the fallback-dependent safety cap.
    p2=torch.zeros(1,dtype=torch.float64)
    op=torch.optim.Adam([p2],lr=.01,eps=1.e-10)
    p2.grad=torch.full_like(p2,1.e-6)
    op.step()
    old=p2.clone()
    p2.grad.zero_()
    _rewrite_grad_for_adam(p2,torch.zeros_like(p2),op,p2.grad.clone())
    op.step()
    assert abs(float((old-p2)/.01))>.1
    print('nonzero residual for zero target',float((old-p2)/.01))


def example():
    p=torch.tensor([[18.,12.,3.],[12.,12.,3.]])
    q=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
    s=torch.full_like(p,-5.)
    a=torch.tensor([[5.],[1.]])
    c=torch.zeros_like(a)
    params=(p,q,s,a,c)
    opt=torch.optim.Adam([{'params':[v],'lr':r} for v,r in zip(params,(.035,.006,.018,.04,.035))],eps=1e-10)
    meta={'id':np.arange(2),'parent':np.full(2,-1),'born':np.zeros(2,dtype=int)}
    return SimpleNamespace(p=p,q=q,s=s,a=a,c=c,params=params,opt=opt,meta=meta)


def main():
    torch.manual_seed(8)
    torch.set_num_threads(1)
    step_test()
    ix,ok,px,child=_remap_lineage(np.array([5,2,9]),np.array([9,12]),np.array([-1,2]))
    assert ix.tolist()==[2,-1] and px.tolist()==[-1,1]
    image=torch.rand(24,32)
    images=torch.stack([image,torch.roll(image,-3,1)])
    support=torch.ones_like(images,dtype=torch.bool)
    assert _compute_binocular_lock(example(),images,support,{}).min()>.3
    assert _compute_binocular_lock(example(),images,~support,{}).sum()==0
    values={}
    for mode in ARMS:
        model=example()
        stats=[]
        ctx={}
        for step in range(1,11):
            for j,v in enumerate(model.params):
                v.grad=torch.full_like(v,1e-5*(j+1))
            update(model,step,mode,ctx,images,support,stats)
        assert all(torch.isfinite(v).all() for v in model.params)
        values[mode]=stats
    assert values['X'][-1]['blocks']['p']['error_rms']<1.e-4
    assert abs(values['J'][0]['blocks']['p']['rms']/values['D'][0]['blocks']['p']['rms']-.0975)<.0001
    assert values['K'][0]['blocks']['p']['rms']<values['J'][0]['blocks']['p']['rms']
    print('pass: exact interior, saturation, topology, valid support, all nine update rules')


if __name__=='__main__':
    main()
