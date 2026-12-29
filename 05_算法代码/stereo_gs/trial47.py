"""E047. Compare common-gradient steps with matched movement, sham, and stereo."""
import argparse, os, time, sys, hashlib, json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import grid_sample

from order43 import both, fixtures, need
from render41 import Cloud, calibrated_loss, cuda, cameras
from scene41 import K, train_targets, starting, surface, stereo, masks, r2
from trial43 import CASES, STEPS, save, arr
from score41 import score, depth_summary

HERE=Path(__file__).resolve().parent
PKG=HERE.parent/'terrain_splat/src'
sys.path.insert(0,str(PKG))
from terrain_splat.consensus import common_gradient, signed_vote, update, match_movement

ARMS=('G','N','M','A','B','P','S','T')
SEEDS=range(47001,47013)
CODE=[HERE/k for k in ('scene41.py','score41.py','render41.py','build43.ps1','order43.py','trial43.py','trial47.py')]
CODE.extend(PKG/'terrain_splat'/f for f in ('__init__.py','consensus.py'))

def sample_cost(images,mask,d):
    u,v=K.grid()
    x=cuda(u)-d.view(K.height,K.width)
    grid=torch.stack((2*(x+.5)/K.width-1,2*(cuda(v)+.5)/K.height-1),dim=-1)
    right=grid_sample(images[1][None,None],grid[None],align_corners=False)[0,0]
    return ((images[0]-right).square()*mask[0]*(x>=5)*(x<91)).sum()

def fit(images,z0,cams,method,budget=None,steps=160):
    photos=cuda(images)
    mask=cuda(train_targets())
    total=mask.sum()
    d0=cuda(K.fx*K.base/z0).reshape(-1,1)
    delta=torch.zeros_like(d0,requires_grad=True)
    stepsizes=[]
    losses=[]
    keep=[]
    if method!='T':
        c=Cloud(cuda(starting(z0)),photos[0],cuda(z0/K.fx))
        c.x.requires_grad_(False)
        optim=c.adam(0.)
        appearance=c.parameters()[1:]
    if method in ('P','S'):
        rand=torch.Generator(device='cuda').manual_seed(2939301)
    for it in range(steps+1):
        if method=='T':
            value=sample_cost(photos,mask,d0+delta)
            if it<steps:
                movement=update(torch.autograd.grad(value,delta)[0])
            losses.append(value.detach()/mask[0].sum())
        else:
            c.x=c.initial*(d0/(d0+delta))
            optim.zero_grad(set_to_none=True)
            near=calibrated_loss(c,cams['N'],photos,mask)
            if method!='N':
                rev=calibrated_loss(c,cams['R'],photos,mask)
                losses.append((near.detach()+rev.detach())*.5)
            else:
                losses.append(near.detach())
            if it<steps:
                gn=torch.autograd.grad(near,(delta,*appearance),retain_graph=method!='N')
                if method=='N':
                    for p,g in zip(appearance,gn[1:]):
                        p.grad=g
                    movement=update(total*gn[0])
                else:
                    gr=torch.autograd.grad(rev,(delta,*appearance))
                    for p,g,h in zip(appearance,gn[1:],gr[1:]):
                        p.grad=(g+h)*.5
                    a,b=total*gn[0],total*gr[0]
                    avg=(a+b)*.5
                    if method=='G':
                        movement=update(common_gradient(a,b))
                    elif method=='A':
                        movement=update(signed_vote(a,b))
                    elif method=='M':
                        movement=update(avg)
                    elif method=='B':
                        movement=match_movement(update(avg),budget[it].abs().double().sum())
                    elif method=='P':
                        perm=torch.randperm(len(d0),generator=rand,device='cuda')
                        movement=-avg.sign()*budget[it][perm].abs()
                    elif method=='S':
                        # Permute only among positions with a usable local gradient.
                        good=torch.nonzero(avg.flatten()!=0).flatten()
                        perm=good[torch.randperm(len(good),generator=rand,device='cuda')]
                        mags=torch.sort(budget[it].abs().flatten(),descending=True).values
                        movement=torch.zeros_like(avg)
                        movement[perm,0]=-avg[perm,0].sign()*mags[:len(perm)]
                    else:
                        raise ValueError(method)
        if it<steps:
            if method!='T':
                optim.step()
            with torch.no_grad():
                delta.add_(movement)
                stepsizes.append(movement.detach())
    with torch.no_grad():
        trace=torch.stack(stepsizes)
        lengths=trace.double().abs().sum((1,2))
        need(torch.isfinite(trace).all() and trace.abs().max()<=.010001,'invalid step')
        need(torch.isfinite(delta).all() and (d0+delta).min()>28,'invalid disparity')
        cost=torch.stack(losses)
        steps_mask=sorted({t for t in STEPS if t<=steps}|{steps})
        stats={'move_sum':float(lengths.sum()),'zero_step_rate':float((trace==0).float().mean()),
               'net_abs':float(delta.abs().mean()),'initial_loss':float(cost[0]),'loss':float(cost[-1]),
               **{'loss_at_'+str(t):float(cost[t]) for t in steps_mask}}
        if budget is not None:
            plan=budget.double().abs().sum((1,2))
            stats['budget_gap']=float((abs(lengths-plan)/plan.clamp_min(1e-14)).max())
            stats['movement_fraction']=float(lengths.sum()/plan.sum().clamp_min(1e-14))
        if method=='T':
            xyz=cuda(starting(z0)).reshape(-1,3)*(d0/(d0+delta))
            state={'xyz':arr(xyz).reshape(K.height,K.width,3)}
        else:
            zn,w,h=c.read(cams['N'][0])
            state={'xyz':arr(c.x).reshape(K.height,K.width,3),'z':arr(zn),'w':arr(w),'h':arr(h)}
            stats['normal_render_mse']=float(calibrated_loss(c,cams['N'],photos,mask))
            stats['alpha']=float(c.a.sigmoid().mean())
        state.update(motion=arr(lengths),losses=arr(cost))
        return stats,state,trace if method=='G' else None

def extract(state,amp,z0):
    ref=surface(*K.grid(),amp)
    v=state['xyz'][:,:,2].astype(float)
    m=masks()
    out={}
    roi={'grid':m['grid'],'inside':r2(*K.grid())<=1,
         'outer':m['grid']&(r2(*K.grid())>1.35**2)}
    for k,r in roi.items():
        out['mae_'+k]=float(np.abs(v[r]-ref[r]).mean())
        out['start_'+k]=float(np.abs(z0[r]-ref[r]).mean())
        out['bias_'+k]=float((v[r]-ref[r]).mean())
        out['move_'+k]=float(np.abs(v[r]-z0[r]).mean())
    ids=depth_summary(v,ref,np.ones_like(v,bool))
    out.update(center_error=ids['error'],center_depth=ids['depth'],target=ids['target'])
    if 'z' in state:
        q=score(state['z'],state['w'],state['h'],state['xyz'],amp)
        for k in ('depth','error','mae_grid','n_grid','n_core','n_rim','minimum_weight'):
            out['read_'+k]=q.get(k)
    return out

def group(s,j,cams,out=None,n=160):
    amp,init=CASES[j]
    observations=stereo(s,amp)
    z0=surface(*K.grid(),init)
    records=[]
    budget=None
    for tag in ARMS:
        st,fields,motion=fit(observations,z0,cams,tag,budget if tag in ('B','P','S') else None,steps=n)
        if tag=='G':
            budget=motion
        entry=dict(seed=s,case=j,mode=tag,**st,**extract(fields,amp,z0))
        if out is None:
            print(tag,st['loss'],st.get('budget_gap'),round(entry['mae_grid'],5))
        else:
            np.savez(out/(tag+'.npz'),**fields)
        records.append(entry)
    for r in records[:-1]:
        need(abs(r['initial_loss']-records[0]['initial_loss'])<1e-8 or r['mode']=='N','initial loss')
    if out is not None:
        save(out/'rows.tmp',records)
        (out/'rows.tmp').replace(out/'rows.json')
    return records

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    gs=both()
    fixtures(gs)
    cams={k:cameras(K,v) for k,v in gs.items()}
    if a.smoke:
        r=group(47000,5,cams,n=16)
        need(next(q for q in r if q['mode']=='B')['budget_gap']<=1e-4,'B check')
        return
    if not a.out:
        p.error('fresh folder required')
    home=a.out
    metadata=dict(seeds=list(SEEDS),methods=ARMS,steps=160,cases=CASES,limit=.01,scale=.005,
        device=torch.cuda.get_device_name(0),torch=torch.__version__,python=sys.version,
        code={p.relative_to(HERE.parents[1]).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in CODE})
    if not a.resume:
        home.mkdir(parents=True)
        save(home/'settings.json',metadata)
    else:
        need(json.loads((home/'settings.json').read_text('utf8'))==json.loads(json.dumps(metadata)),
             'resume requires identical inputs')
    for s in SEEDS:
        t=time.perf_counter()
        for j in range(6):
            batch=home/f'{s}_{j}'
            if a.resume and (batch/'rows.json').exists():
                continue
            batch.mkdir(exist_ok=a.resume)
            group(s,j,cams,batch)
        print('done',s,round(time.perf_counter()-t,1),'seconds',
            round(torch.cuda.max_memory_allocated()/2**20,2),'MiB peak',flush=True)

if __name__=='__main__':
    main()
