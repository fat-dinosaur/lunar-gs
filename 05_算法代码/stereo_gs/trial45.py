"""E045. Factorial learning switches over opacity, shape, appearance and xyz."""
import argparse, itertools, time, hashlib, sys
from pathlib import Path
import torch
import numpy as np
from render41 import Cloud, cameras, cuda, calibrated_loss
from order43 import both, fixtures, need
from trial43 import CASES, STEPS, SEEDS, SCRIPTS, save, arr
from scene41 import K, masks, r2, stereo, surface, starting, train_targets
from score41 import score

FACTORS=list(itertools.product((0,1),repeat=4))
PLANS=[int(''.join(str(b) for b in bits),2) for bits in FACTORS]
SOURCES=SCRIPTS+('trial45.py',)

def construct(z,photos,code):
    a,s,c,x=FACTORS[code]
    cl=Cloud(cuda(starting(z)),photos[0],cuda(z/K.fx))
    for v,b in zip(cl.parameters(),[x,c,a,s,s]):
        v.requires_grad_(bool(b))
    if x:
        return cl,cl.adam(.009375),None,None
    # Reuse Cloud.adam group order, substituting an independent z increment.
    ref=cl.initial
    direction=ref/ref[:,2:]
    dz=torch.zeros_like(ref[:,2:]).requires_grad_()
    cl.x=dz
    opt=cl.adam(.009375)
    cl.x=ref+direction*dz
    return cl,opt,direction,dz

def train(cams,photos,start,code,n,steps):
    mask=cuda(train_targets())
    cl,opt,direction,dz=construct(start,photos,code)
    flags=FACTORS[code]
    frozen=[(p,p.detach().clone()) for p,b in zip(cl.parameters()[1:],
          (flags[2],flags[0],flags[1],flags[1])) if not b]
    checkpoints={}
    for t in range(steps+1):
        if dz is not None:
            cl.x=cl.initial+direction*dz
        opt.zero_grad(set_to_none=True)
        loss=calibrated_loss(cl,cams[n],photos,mask)
        if t in STEPS or t==steps:
            checkpoints['loss_'+str(t)]=loss.detach()
        if t==0:
            need(torch.equal(cl.x,cl.initial),'changed starting xyz')
        if t==steps:
            break
        loss.backward()
        opt.step()
    need(all(torch.equal(p,v) for p,v in frozen),'changed locked parameter')
    with torch.no_grad():
        need(bool(torch.isfinite(cl.x).all()) and float(cl.x[:,2].min())>.21,'invalid centers')
        pos=cl.x.reshape(K.height,K.width,3)
        z,w,h=cl.read(cams['N'][0])
        dxyz=cl.x-cl.initial
        rays=cl.x[:,:2]/cl.x[:,2:]
        rays0=cl.initial[:,:2]/cl.initial[:,2:]
        drift=(rays-rays0).norm(dim=-1)*K.fx
        t0=arr(torch.stack(list(checkpoints.values()))).astype(float).tolist()
        diag=dict(zip(checkpoints,t0))
        diag.update(read_mse=float(calibrated_loss(cl,cams['N'],photos,mask)),
            move_z=float(dxyz[:,2].abs().mean()),move_ray_px=float(drift.mean()),
            max_ray_px=float(drift.max()),mean_opacity=float(cl.a.sigmoid().mean()),
            mean_axis_m=float(cl.s.exp().mean()))
        if dz is not None:
            need(diag['max_ray_px']<.00004,'left ray drift')
        return diag,dict(xyz=arr(pos),z=arr(z),w=arr(w),h=arr(h))

def summarize(state,amp):
    z,w,h,xyz=[state[k] for k in ('z','w','h','xyz')]
    m=score(z,w,h,xyz,amp)
    ret={k:m.get(k) for k in ('depth','error','center_depth','center_error',
         'mae_grid','mae_local','center_mae_grid','minimum_weight','n_core','n_rim','n_grid')}
    region=(w>=.1)&masks()['grid']&(r2(*K.grid())>1.35**2)
    ret['mae_outer']=float(abs(z[region].astype(float)-30.).mean()) if region.any() else None
    return ret

def one(cams,code,s,j,d,steps=160):
    a,i=CASES[j]
    photos=cuda(stereo(s,a))
    z=surface(*K.grid(),i)
    stats,state=train(cams,photos,z,code,d,steps)
    return dict(seed=s,case=j,code=code,mode=d,**summarize(state,a),**stats),state

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    gs=both()
    fixtures(gs)
    cams={d:cameras(K,g) for d,g in gs.items()}
    if a.smoke:
        for mode in ('N','R'):
            rows=[one(cams,c,41000,2,mode,3)[0] for c in PLANS]
            need(len(set(r['loss_0'] for r in rows))==1,'initial images')
            need(all(r['move_z']>0 for r in rows),'inactive')
            print(mode,rows[0]['loss_0'],max(r['max_ray_px'] for r in rows[::2]))
        return
    if not a.out:
        p.error('fresh directory needed')
    root=a.out
    here=Path(__file__).resolve().parent
    info=dict(cases=CASES,steps=STEPS,factors=FACTORS,order='ASCX',training='E043',
              python=sys.version,torch=torch.__version__,device=torch.cuda.get_device_name(0),
              code={f:hashlib.sha256((here/f).read_bytes()).hexdigest() for f in SOURCES})
    if a.resume:
        import json
        need(json.loads((root/'settings.json').read_text('utf8'))==json.loads(json.dumps(info)),
             'resume on matching sources only')
    else:
        root.mkdir(parents=True)
        save(root/'settings.json',info)
    for s in SEEDS[4:]:
        start=time.perf_counter()
        # An interrupted trajectory is repeated from scratch, never used as an endpoint.
        for c in PLANS:
            for j in range(6):
                for m in ('N','R'):
                    tag=f'{s}-{c}-{j}-{m}'
                    record=root/(tag+'.json')
                    if a.resume and record.is_file():
                        continue
                    row,state=one(cams,c,s,j,m)
                    if s==43001 or c in (0,7,15):
                        np.savez(root/(tag+'.npz'),**state)
                    tmp=root/(tag+'.tmp')
                    save(tmp,row)
                    tmp.replace(record)
        print(s,round(time.perf_counter()-start,1),'s',round(torch.cuda.max_memory_allocated()/2**20,2),
              'MiB',flush=True)
if __name__=='__main__':
    main()
