"""E065. Same full-field photometric learner, with detached ray assignments."""
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize
from train_core import Model, tensor
from train import (ROOT,HERE,REC,load_graphdeco,observations,cameras,create,need,PHASE,
                   metrics,checkpoint,source,sha,save,files)
from patch65 import terms, inspect_gate

ARMS=('D','DT','DP','PDSA')


def sources():
    src=source()
    for p in (HERE/'ray.py',HERE/'train65.py',HERE/'patch65.py',REC.parent/'protocols/E065_厚度与补丁.md',
              REC.parent/'protocols/E065.json',REC/'E064/predictions.json'):
        src[p.relative_to(ROOT).as_posix()]=sha(p)
    return src


def norms(tensors):
    return [0. if x is None else float(torch.linalg.vector_norm(x.detach())) for x in tensors]


def advance(model,mode,step,cams,images,ok,support,stats):
    model.opt.zero_grad(set_to_none=True)
    total=0.
    screens=[]
    for eye,cam in enumerate(cams):
        screen=torch.zeros_like(model.p,requires_grad=True)
        image,radii=model.render(cam,screen)
        total=total+.5*((image[0]-images[eye]).square()*ok[eye]).sum()/ok[eye].sum()
        screens.append((eye,screen,radii))
    total.backward()
    for eye,screen,rad in screens:
        model.sensitivity(eye,screen.grad,rad)
    penalty=0.
    log=step in (10,60,120)
    if log:
        diag=dict(step=step,photo=float(total.detach()),photo_L2=norms(p.grad for p in model.params))
        grads=[[torch.zeros_like(p) for p in model.params] for _ in range(2)]
        losses=[0.,0.]
    for eye in range(2):
        a,b,_,_,_=terms(model,eye,images,ok,step,mode,support)
        if log:
            for i,term in enumerate((a,b)):
                losses[i]+=float(term.detach())
                if term.requires_grad:
                    gs=torch.autograd.grad(term,model.params,retain_graph=True,allow_unused=True)
                    for target,h in zip(grads[i],gs,strict=True):
                        if h is not None:
                            target.add_(h.detach())
        reg=a+b
        reg.backward()
        penalty=penalty+reg.detach()
    if log:
        diag.update(compact=losses[0],patch=losses[1],compact_L2=norms(grads[0]),patch_L2=norms(grads[1]))
        stats['gradients'].append(diag)
    model.opt.step()
    with torch.no_grad():
        model.p[:,2].clamp_(48.,396.)
        model.q.copy_(normalize(model.q,dim=1))
        model.s.clamp_(-11.,-1.5)
        model.a.clamp_(-9.,9.)
        model.c.clamp_(-9.,9.)
    return total.detach(),penalty


def train65(k,data,cam,images,ok,support,arm,path):
    path.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    model=Model(k,data)
    stats=dict(method=arm,phases={},changes=[],trace=[],gradients=[])
    packed,valid=tensor(images),tensor(ok)
    need(valid.shape==support.shape==packed.shape and bool((valid.sum((1,2))>0).all()),'input')
    for j in range(121):
        if j>0:
            val,reg=advance(model,arm,j,cam,packed,valid,support,stats)
            if j%10==0 or j==1:
                stats['trace'].append([j,float(val),float(reg)])
            if j in (40,80):
                before=metrics([model.read(c) for c in cam],images,ok)
                prev=model.export()
                model,event=model.evolve('axis',j)
                event['before']=before
                event['after']=metrics([model.read(c) for c in cam],images,ok)
                after=model.export()
                lost=np.setdiff1d(prev['id'],after['id'])
                parent=after['parent'][after['born']==j]
                np.savez(path/('change'+str(j)+'.npz'),gone=np.setdiff1d(lost,parent),
                         parent=parent,children=after['id'][after['born']==j])
                need(len(lost)==event['removed']+event['split'] and
                     len(parent)==2*event['split'],'lineage')
                stats['changes'].append(event)
        if j in PHASE:
            name=PHASE[j]
            stats['phases'][name]=checkpoint(path,name,model,cam,images,ok,data)
            if j in (0,120) and arm=='PDSA':
                np.savez(path/(name+'_gate.npz'),gate=inspect_gate(model,packed,valid,support))
            save(path/'stats.json',stats)
    torch.cuda.synchronize()
    stats['training_and_io_seconds']=time.perf_counter()-t
    stats['max_allocated']=torch.cuda.max_memory_allocated()
    stats['max_reserved']=torch.cuda.max_memory_reserved()
    save(path/'stats.json',stats)
    print(arm,round(stats['training_and_io_seconds'],1),round(stats['max_reserved']/2**20),
          stats['trace'][-1],flush=True)


def main(inp,out):
    need(not out.exists(),'new run')
    torch.manual_seed(62)
    np.random.seed(62)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    gs=load_graphdeco()
    k,d,images,ok=observations(inp)
    with np.load(inp,allow_pickle=False) as src:
        masks=np.stack([src['valid_'+v][408:793,326:1607] for v in ('left','right')])
        support=tensor(masks).bool()
    cams=cameras(k,gs)
    initial=create(k,d,images[0])
    out.mkdir(parents=True)
    cfg=dict(camera=vars(k),method=list(ARMS),inputs=sha(inp),code=sources(),numpy=np.__version__,
             torch=torch.__version__,opencv=cv2.__version__,device=torch.cuda.get_device_name(),seed=62)
    save(out/'settings.json',cfg)
    for arm in ARMS:
        train65(k,initial,cams,images,ok,support,arm,out/arm)
    save(out/'predictions.json',dict(config=cfg,files=files(out)))
    print(sha(out/'predictions.json'))


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('A30_INPUT NEW_RUN')
    main(*map(Path,sys.argv[1:]))
