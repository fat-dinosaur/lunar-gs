"""One-key intervention. Pinned native and local research-only reverse-order variant."""
import os, hashlib, sys, importlib.util
from pathlib import Path
import torch
from torch.nn.functional import normalize
import numpy as np
from render41 import Cloud, cuda, cameras, load_graphdeco
from scene41 import K, surface, starting

REVERSE='aa878ace4c4a47069cc2dd137ce89b11159309090cf19340a7eeedcf720cb24d'

def need(v,why):
    if not v:
        raise RuntimeError(why)

def both():
    gs=load_graphdeco()
    home=Path(os.environ['LUNAR_REVERSE']).resolve()/'reverse_dgr'
    need(hashlib.sha256((home/'_C.pyd').read_bytes()).hexdigest()==REVERSE,'reverse binary drift')
    need((home/'__init__.py').read_bytes()==Path(gs.__file__).read_bytes(),'package mismatch')
    spec=importlib.util.spec_from_file_location('reverse_dgr',home/'__init__.py')
    rev=importlib.util.module_from_spec(spec)
    sys.modules['reverse_dgr']=rev
    spec.loader.exec_module(rev)
    need(Path(rev._C.__file__).resolve()==home/'_C.pyd' and rev._C is not gs._C,'binary alias')
    return {'N':gs,'R':rev}

def bytes_field(buf,fields):
    # Only read specified populated bytes at the layout of 9c5c202.
    offset=0
    for size,kind in fields:
        offset=(offset+127)//128*128
        if kind:
            yield buf[offset:offset+size].view(kind).cpu().numpy().copy()
        offset+=size

def inspect(rgb,n):
    ctx=rgb.grad_fn
    geom,bins,_=ctx.saved_tensors[-3:]
    p=ctx.num_rendered
    z,xy,conic=bytes_field(geom,[(4*n,torch.float32),(3*n,None),(4*n,None),
            (8*n,torch.float32),(24*n,None),(16*n,torch.float32)])
    idx,raw,key,uns=bytes_field(bins,[(4*p,torch.int32),(4*p,torch.int32),
                            (8*p,torch.int64),(8*p,torch.int64)])
    need(np.isfinite(z).all() and np.all(z>0),'fixture behind camera')
    need(np.all(idx>=0) and np.all(idx<n) and len(idx)>=n,'tile list')
    order=np.argsort(uns,kind='stable')
    np.testing.assert_array_equal(uns[order],key)
    np.testing.assert_array_equal(raw[order],idx)
    return z,xy,conic,raw,uns

def fixtures(mod):
    cam={tag:cameras(K,g) for tag,g in mod.items()}
    # Central sheet is visible to both cameras. Intentionally include ties.
    u,v=K.grid()
    uv=(slice(31,65),slice(62,98))
    z=surface(u,v,.6)
    cl=Cloud(cuda(starting(z)[uv]),cuda(np.full(u[uv].shape,.4)),cuda(z[uv]/K.fx))
    tests={}
    for i in (0,1):
        views=[inspect(cl.render(cam[d][i]),len(cl.x)) for d in ('N','R')]
        for a,b in zip(views[0][:-1],views[1][:-1]):
            np.testing.assert_array_equal(a,b)
        dep,_,_,ids,kn=views[0]
        kr=views[1][-1]
        np.testing.assert_array_equal(kn&0xffffffff,dep[ids].view('u4'))
        need(len(np.unique(ids))==len(cl.x),'invisible fixture')
        need(np.all((kn^kr)==0xffffffff),'key changed outside low bits')
        tests['keys_'+str(i)]=len(kn)

    for mode,zlist,uvals in [('near',[30,31],[80,80]),('tie',[30,30],[80,80]),
                              ('split',[30,31],[80,90]),('one',[30],[80])]:
        pos=K.xyz(np.array(uvals),np.array([47]*len(zlist)),np.array(zlist))
        c0=[.2,.8][:len(zlist)]
        cloud=Cloud(cuda(pos),cuda(c0),cuda(np.array(zlist)/K.fx),opacity=.6)
        for d in ('N','R'):
            pix=cloud.render(cam[d][0])[0]
            rgb=pix[47,80]
            weights=torch.autograd.grad(rgb,cloud.c,retain_graph=True)[0][:,0]/.16
            expected={'near':([.6,.24] if d=='N' else [.24,.6]),'tie':[.6,.24],
                      'split':[.6,0],'one':[.6]}[mode]
            np.testing.assert_allclose(weights.detach().cpu().numpy(),expected,rtol=0,atol=2e-6)
            need(abs(float(rgb.detach())-np.dot(expected,c0))<2e-6,'color value')
            tests[mode+'_'+d]=float(rgb.detach())
            if d=='N':
                prev=pix.detach()
            elif mode!='near':
                need(torch.equal(prev,pix.detach()),'image differs without a swap')
            if mode=='near':
                # Shift a center sideways without any order transition.
                grad=float(torch.autograd.grad(pix[47,81],cloud.x)[0][0,0])
                with torch.no_grad():
                    orig=cloud.x[0,0].clone()
                    values=[]
                    for t in [.001,-.001]:
                        cloud.x[0,0]=orig+t
                        values.append(float(cloud.render(cam[d][0])[0,47,81]))
                    cloud.x[0,0]=orig
                fd=(values[0]-values[1])/.002
                tests['dx_'+d]=[grad,fd]
                need(abs(grad-fd)<.00035 and abs(grad)>.01,'fixed-order derivative')
    return tests

if __name__=='__main__':
    print(fixtures(both()))
