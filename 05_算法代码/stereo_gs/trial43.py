"""E043 development: reverse only the sort key in training. All endpoints measured with N."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from scene41 import K, surface, masks, r2, train_targets, starting, stereo
from render41 import Cloud, cuda, cameras
from score41 import score
from order43 import both, fixtures, need, REVERSE

SEEDS=tuple(range(41001,41005))+tuple(range(43001,43009))
CASES=((0.,-.6),(0.,0.),(0.,.6),(1.2,.6),(1.2,1.2),(1.2,1.8))
MODES=('N','R','N2','M')
STEPS=(0,1,10,40,80,160)
SCRIPTS=('scene41.py','render41.py','score41.py','order43.py','trial43.py','build43.ps1')

def save(p,obj):
    p.write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n','utf8',newline='\n')

def arr(t):
    return t.detach().cpu().numpy().copy()

def pair(c,cams):
    return torch.stack([c.render(cam)[0] for cam in cams])

def mean_contrast(x,labels):
    return float(x[labels['core']].double().mean()-x[labels['rim']].double().mean())

def influence(cloud,cams,photos,mask):
    """Separate effects of changing projected Jacobian and residual at the same parameters."""
    labels={k:cuda(m.ravel()).bool() for k,m in masks().items()}
    output={m:pair(cloud,cams[m]) for m in ('N','R')}
    result={}
    fields={}
    for J in ('N','R'):
        for r in ('N','R'):
            v=2.*(output[r].detach()-photos)*mask/mask.sum()
            g=torch.autograd.grad(output[J],cloud.x,grad_outputs=v,retain_graph=True)[0]
            descent=-g[:,2]
            fields[J+r]=arr(descent.reshape(K.height,K.width))
            result['g_'+J+r]=mean_contrast(descent,labels)
            result['gz_abs_'+J+r]=float(descent[labels['core']].abs().mean())
            result['adam_'+J+r]=mean_contrast(.009375*descent/(1.e-8+descent.abs()),labels)
    return result,fields

def render_labels(c,cam,roi):
    label_map=cuda(np.stack([roi['core'],roi['rim'],np.ones_like(roi['core'])],axis=2).reshape(-1,3))
    w=cam(means3D=c.x,means2D=torch.zeros_like(c.x),opacities=c.a.sigmoid(),
        colors_precomp=label_map,scales=c.s.exp(),rotations=normalize(c.q,dim=1))[0]
    return arr(w)

def snapshot(cloud,cams,photos,mask):
    xyz=arr(cloud.x.reshape(K.height,K.width,3))
    alpha=arr(cloud.a.sigmoid().reshape(K.height,K.width))
    sigma=arr(cloud.s.exp().reshape(K.height,K.width,3))
    state={'xyz':xyz,'alpha':alpha,'sigma':sigma,'quat':arr(cloud.q),'gray':arr(cloud.c.sigmoid())}
    stats={}
    roi=masks()
    for region in ('core','rim'):
        stats['opacity_'+region]=float(np.mean(alpha[roi[region]],dtype=float))
        for k,axis in enumerate('xyz'):
            stats['s'+axis+'_'+region]=float(np.mean(sigma[roi[region],k],dtype=float))
    for d in ('N','R'):
        pred=pair(cloud,cams[d])
        losses=((pred-photos)**2*mask).sum((1,2))/mask.sum((1,2))
        stats['mseL_'+d],stats['mseR_'+d]=arr(losses).astype(float).tolist()
        z,w,h=cloud.read(cams[d][0])
        for key,val in zip(('z','w','h'),(z,w,h)):
            state[d+key]=arr(val)
        a=render_labels(cloud,cams[d][0],roi)
        need(float(np.max(abs(a[2]-state[d+'w'])))<1e-5,'marker sum')
        for j,k in enumerate(('core','rim')):
            stats['within_'+k+'_'+d]=float(np.mean(a[j][roi[k]],dtype=float))
    return stats,state

def train(cams,images,z_start,mode,steps=160):
    photos=cuda(images)
    mask=cuda(train_targets())
    cl=Cloud(cuda(starting(z_start)),photos[0],cuda(z_start/K.fx))
    opt=cl.adam(.009375)
    views={'N':('N',),'R':('R',),'N2':('N',),'M':('N','R')}[mode]
    frozen,grads=influence(cl,cams,photos,mask)
    hist=[]
    for step in range(steps+1):
        opt.zero_grad(set_to_none=True)
        total=0.
        for d in views:
            residual=(pair(cl,cams[d])-photos)*mask
            total=total+residual.square().sum()/mask.sum()
        total=total/len(views)
        hist.append(total.detach())
        if step<steps:
            total.backward()
        if step in STEPS or step==steps:
            with torch.no_grad():
                stats,fields=snapshot(cl,cams,photos,mask)
                stats['loss']=float(total)
                if step==0:
                    stats.update(frozen)
                    fields.update(grads)
                if step==steps:
                    fields['history']=arr(torch.stack(hist))
                yield step,stats,fields
        if step<steps:
            opt.step()

def metrics(state,amp):
    xyz=state['xyz']
    out=score(state['Nz'],state['Nw'],state['Nh'],xyz,amp)
    rev=score(state['Rz'],state['Rw'],state['Rh'],xyz,amp)
    for metric in ('error','depth','mae_grid','mae_local','minimum_weight','n_grid','n_core','n_rim'):
        out['reverse_'+metric]=rev.get(metric)
    valid=state['Nw']>=.1
    rr=r2(*K.grid())
    err=state['Nz'].astype(float)-surface(*K.grid(),amp)
    grid=masks()['grid']
    for k,reg in [('grid_all',grid),('inside',grid&(rr<=1)),
                  ('buffer',grid&(rr>1)&(rr<=1.35**2)),('outer',grid&(rr>1.35**2))]:
        a=err[valid&reg]
        out['mae_'+k]=float(np.abs(a).mean()) if a.size else None
        out['bias_'+k]=float(a.mean()) if a.size else None
    return out

def one(cams,seed,ij,mode,path,steps=160):
    amp,init=CASES[ij]
    images=stereo(seed,amp)
    z_start=surface(*K.grid(),init)
    trace=list(train(cams,images,z_start,mode,steps))
    rows=[]
    for t,stats,d in trace:
        rows.append(dict(seed=seed,case=ij,amp=amp,init=init,mode=mode,step=t,**stats,**metrics(d,amp)))
    if path:
        np.savez(path/'state.npz',**{k+'_'+str(t):v for t,_,d in trace
                                    for k,v in d.items() if t in (0,steps) or k in ('xyz','Nz','Nw')})
        save(path/'trace.json',rows)
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--batch',choices=['old','new','all'],default='all')
    args=p.parse_args()
    mods=both()
    tests=fixtures(mods)
    cams={k:cameras(K,g) for k,g in mods.items()}
    if args.smoke:
        for m in MODES:
            rows=one(cams,41000,2,m,None,10)
            a=rows[0]
            delta=rows[1]['center_depth']-a['center_depth']
            pred={'N':a['adam_NN'],'N2':a['adam_NN'],'R':a['adam_RR']}.get(m)
            if pred is not None:
                need(abs(pred-delta)<3.e-6,'initial Adam check')
            print(m,a['loss'],rows[-1]['loss'],pred,delta)
        print(tests)
        return
    out=args.out
    if not out:
        p.error('provide a fresh output')
    out.mkdir(parents=True)
    h=Path(__file__).resolve().parent
    save(out/'settings.json',dict(steps=STEPS,cases=CASES,modes=MODES,batch=args.batch,reverse=REVERSE,
            fixtures=tests,python=sys.version,torch=torch.__version__,device=torch.cuda.get_device_name(0),
            code={p:hashlib.sha256((h/p).read_bytes()).hexdigest() for p in SCRIPTS}))
    for s in SEEDS:
        if (args.batch=='old' and s>=43000) or (args.batch=='new' and s<43000):
            continue
        start=time.perf_counter()
        for j in range(len(CASES)):
            for m in MODES:
                path=out/f'{s}-{j}-{m}'
                path.mkdir()
                try:
                    one(cams,s,j,m,path)
                except Exception as e:
                    (path/'failure.txt').write_text(str(e),'utf8')
                    raise
        print('completed',s,round(time.perf_counter()-start,1),'s, peak',
              round(torch.cuda.max_memory_allocated()/2**20,2),'MiB',flush=True)

if __name__=='__main__':
    main()
