"""R370 CPU-only restart smoke test. Run from the project checkout with py312."""
from types import FunctionType
import io
import json
import sys

import numpy as np
import torch
from experiment import algo, fixture, read
import train_core


def cpu(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cpu',dtype=torch.float32)


class Device:
    """Override only the CUDA constructor arguments for the CPU fixture."""
    def __getattr__(self,k):
        return getattr(torch,k)

    def zeros(self,*args,**kwargs):
        return torch.zeros(*args,**dict(kwargs,device='cpu'))

    @property
    def optim(self):
        return self

    def Adam(self,*args,**kwargs):
        return torch.optim.Adam(*args,**dict(kwargs,fused=False))


class CPUModel(train_core.Model):
    fn = train_core.Model.__init__
    __init__ = FunctionType(fn.__code__,dict(fn.__globals__,torch=Device(),tensor=cpu),
                            fn.__name__,fn.__defaults__,fn.__closure__)


def camera(k,eye):
    """Tiny dense analytic rasterizer for the train_step call, not DGR."""
    y,x = torch.meshgrid(torch.arange(k.height),torch.arange(k.width),indexing='ij')
    pixels = torch.stack((x,y),-1).float()
    def raster(*,means3D,means2D,opacities,colors_precomp,scales,rotations):
        x,y,z = means3D.unbind(1)
        x = x-eye*k.base
        u,v = k.fx*x/z+k.cx, k.fy*y/z+k.cy
        pad = torch.zeros_like(z)
        j = torch.stack([k.fx/z,pad,-k.fx*x/z**2,pad,k.fy/z,-k.fy*y/z**2],1).reshape(-1,2,3)
        axes = j @ (train_core.rotation(rotations)*scales[:,None,:])
        precision = torch.linalg.inv(axes @ axes.transpose(1,2)+.3*torch.eye(2))
        uv = torch.stack((u,v),1)+means2D[:,:2]
        delta = pixels[None]-uv[:,None,None,:]
        w = torch.exp(-.5*torch.einsum('nhwi,nij,nhwj->nhw',delta,precision,delta))
        alpha = (opacities[:,0,None,None]*w).clamp_max(.99)
        image = torch.zeros(3,k.height,k.width)
        trans = torch.ones_like(x[0]).expand(k.height,k.width)
        for i in torch.argsort(z):
            image = image+colors_precomp[i,:,None,None]*(trans*alpha[i])
            trans = trans*(1-alpha[i])
        return image, torch.ones_like(z)
    return raster


def test():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    k,state,left,right,vl,vr,_,_ = fixture('restart')
    model = CPUModel(k,state)
    # Supply real nonzero Adam history without changing the initial field.
    model.opt.zero_grad(set_to_none=True)
    sum(p.sum() for p in model.params).backward()
    original = [p.detach().clone() for p in model.params]
    model.opt.step()
    with torch.no_grad():
        for p,v in zip(model.params,original):
            p.copy_(v)
        model.heat.fill_(1.)
        model.seen.fill_(1.)
    assert len(model.opt.state)==5
    fresh, update = algo.restart(model,left,right,valid_left=vl,valid_right=vr)
    assert (update.delta_px==1).all()
    assert not fresh.opt.state and not fresh.heat.any() and not fresh.seen.any()
    for p,v in zip(model.params,original):
        assert torch.equal(p,v) and p.grad is not None
    for p,v in ((model.c,fresh.c),(model.a,fresh.a),(model.p[:,:2],fresh.p[:,:2])):
        assert torch.equal(p,v)
    for key, arr in model.meta.items():
        np.testing.assert_array_equal(arr,fresh.meta[key])
    _,s = algo.project(k,update.state)
    restored = fresh.export()
    _,t = algo.project(k,restored)
    err = float(np.max(np.linalg.norm(t-s,axis=(1,2))/np.linalg.norm(s,axis=(1,2))))
    assert err<1.e-5
    previous = [p.detach().clone() for p in fresh.params]
    loss = fresh.train_step([camera(k,i) for i in range(2)],cpu(np.stack((left,right))),
                            cpu(np.stack((vl,vr))))
    shifts = [float((p.detach()-q).abs().max()) for p,q in zip(fresh.params,previous)]
    assert torch.isfinite(loss) and all(np.isfinite(shifts)) and min(shifts)>0
    assert len(fresh.opt.state)==5
    with io.BytesIO() as buf:
        np.savez(buf,**fresh.export())
        buf.seek(0)
        after = read(buf)
    assert all(np.array_equal(after[key],model.meta[key]) for key in model.meta)
    assert not torch.cuda.is_initialized()
    return dict(torch=torch.__version__,moved=int(np.count_nonzero(update.delta_px)),
                projection_relative_error=err,pre_step_mse=float(loss),
                max_abs_one_step_p_q_s_a_c=shifts, lineage_preserved=True)


if __name__=='__main__':
    print(json.dumps(test(),allow_nan=False,indent=2))
