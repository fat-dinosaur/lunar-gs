"""Photo-only E049 training: no reference, no ROI defined by a scan, no cross-station input."""
from pathlib import Path
import hashlib, os, sys, time, argparse, json
import numpy as np
import torch
import torch.nn.functional as F
from scene41 import Pair
from render41 import cameras, cuda, Cloud, calibrated_loss
from order43 import both, fixtures, need
from trial43 import arr, save
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PKG=HERE.parent/'terrain_splat/src'
sys.path.insert(0,str(PKG))
from terrain_splat.consensus import common_gradient, update
REC=ROOT/'06_实验与结果/records'
CASES=tuple(f'{site}_{angle}' for site in 'ABC' for angle in (30,270))
TOPS=tuple(range(80,1100,192))
HEIGHT=96
STEPS=80
ARMS=('X','N','M','G')
SOURCES=[HERE/p for p in ('scene41.py','render41.py','order43.py','trial43.py','score41.py','trial49.py',
                          'build43.ps1')]+[PKG/'terrain_splat'/p for p in ('__init__.py','consensus.py')]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def get_locked(f,sha):
    need(digest(f)==sha,'input signature error '+str(f.name))
    with np.load(f,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}

def arrays(p42,p44,key,source):
    m=json.loads((REC/'E044/predictions.json').read_text('utf8'))['views'][key]
    name=key+'.npz'
    pair=get_locked(p42/'inputs'/name,m['input_sha256'])
    d=get_locked(p42/'predictions'/name,m['sgbm_sha256'])['disparity_px']
    if source=='photo':
        a=get_locked(p44/name,m['prediction_sha256'])['disparity_px']
        need(np.array_equal(np.isfinite(a),np.isfinite(d)),'inconsistent support')
        d=a
    need(d.shape==(1216,1936) and np.nanmin(d)>3 and np.nanmax(d)<400,'input range')
    return pair,d

def crop(pair,d,top):
    K=pair['K']
    f,g,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    b=float(pair['baseline_m'])
    k=Pair(d.shape[1],HEIGHT,float(f),float(g),float(cx),(HEIGHT-1)*.5,b)
    sl=slice(top,top+HEIGHT)
    views=('left','right')
    imgs=np.stack([np.sqrt(pair[t][sl].astype(np.float32)/4095.) for t in views])
    val=np.stack([pair['valid_'+t][sl] for t in views])
    mask=val[0]&np.isfinite(d[sl])
    v,u=np.nonzero(mask)
    z=f*b/d[sl][v,u].astype(float)
    xyz=k.xyz(u,v,z)
    shear=(top+k.cy-cy)/g
    need(mask.any() and np.isfinite(imgs).all() and abs(f-g)<1e-5,'invalid calibration')
    need(np.max(abs((xyz[:,1]/z+shear)*g+cy-v-top))<1e-9,'vertical reprojection')
    need(np.max(abs(((xyz[:,0]-b)/z)*f+cx-u+d[sl][v,u]))<1e-9,'right reprojection')
    return k,cuda(imgs),cuda(val),cuda(mask).bool(),cuda(xyz),cuda(d[sl][mask,None]),float(shear)

def dense(v,mask):
    field=torch.full(mask.shape,float('nan'),device=mask.device)
    field[mask]=v.flatten()
    return field

def local_shift(photos,valid,d0,mask):
    """Bilinear interpolation plus 7x7 damped local horizontal displacement, no labels."""
    l,r=photos
    h,w=l.shape
    x=torch.arange(w,device=l.device).expand(h,w).float()
    v=torch.arange(h,device=l.device).view(h,1)
    start=dense(d0,mask).nan_to_num()
    d=start.clone()
    def aggregate(z):
        return F.avg_pool2d(z[None,None],7,stride=1,padding=3,divisor_override=1)[0,0]
    for _ in range(3):
        a=x-d
        j=torch.floor(a).long().clamp(0,w-2)
        support=mask&(a>=0)&(a<w-1)&(valid[1,v,j]>0)&(valid[1,v,j+1]>0)
        l0=r[v,j]
        grad=r[v,j+1]-l0
        e=l0+(a-j)*grad-l
        num=aggregate(e*grad*support)
        den=aggregate(grad.square()*support)
        step=(num/(den+.0004)).clamp(-.4,.4)
        d=start+(d-start+step*support).clamp(-.8,.8)
    return d[mask].view(-1,1)

def initialize(k,photos,mask,xyz):
    return Cloud(xyz,photos[0][mask],xyz[:,2]/k.fx)

def origin(obs,cams):
    k,photos,valid,mask,xyz,d0,shear=obs
    fb=k.fx*k.base
    with torch.no_grad():
        cl=initialize(k,photos,mask,xyz)
        z,w,_=cl.read(cams['N'][0])
        _,wr,_=cl.read(cams['N'][1])
        support=(torch.stack((w,wr))>=.1).float()*valid
        need(bool((support.sum((1,2))>0).all()),'empty photometric mask')
        t=local_shift(photos,valid,d0,mask)
        need(float((t-d0).abs().max())<.801,'shift out of bounds')
        ans=dict(mask=arr(mask),raw=arr(xyz[:,2]),start=arr(d0[:,0]),zero=arr(z),weight=arr(w),
                 patch=arr(fb/t[:,0]),shear=shear)
        return support,ans

def train(obs,cams,support,method,steps=STEPS):
    k,photos,valid,mask,xyz,d0,shear=obs
    cl=initialize(k,photos,mask,xyz)
    cl.x.requires_grad_(False)
    opt=cl.adam(0.)
    app=cl.parameters()[1:]
    delta=torch.zeros_like(xyz if method=='X' else d0,requires_grad=True)
    total=support.sum()
    h=[]
    for t in range(steps+1):
        opt.zero_grad(set_to_none=True)
        dd=delta[:,-1:]
        scale=d0/(d0+dd)
        pos=xyz*scale
        if method=='X':
            new_xy=pos[:,:2]+delta[:,:2]*pos[:,2:]/k.fx
            pos=torch.cat([new_xy,pos[:,2:]],1)
        cl.x=pos.contiguous()
        normal=calibrated_loss(cl,cams['N'],photos,support)
        if method in ('N','X'):
            reverse=None
            h.append(normal.detach())
        else:
            reverse=calibrated_loss(cl,cams['R'],photos,support)
            h.append(.5*(normal.detach()+reverse.detach()))
        if t==steps:
            break
        gn=torch.autograd.grad(normal,(delta,*app),retain_graph=reverse is not None)
        if reverse is None:
            action=update(total*gn[0])
            for p,g in zip(app,gn[1:]):
                p.grad=g
        else:
            gr=torch.autograd.grad(reverse,(delta,*app))
            a,b=total*gn[0],total*gr[0]
            action=update(.5*(a+b) if method=='M' else common_gradient(a,b))
            for p,g,r in zip(app,gn[1:],gr[1:]):
                p.grad=(g+r)*.5
        opt.step()
        with torch.no_grad():
            delta.add_(action)
    with torch.no_grad():
        z,w,_=cl.read(cams['N'][0])
        history=torch.stack(h)
        need(torch.isfinite(history).all() and torch.isfinite(z).all()
             and torch.isfinite(w).all() and torch.isfinite(cl.x).all(),'nonfinite')
        need(float(delta.abs().max())<=steps*.01001,'coordinate budget error')
        # Retain the complete trainable field in the strip coordinate chart.
        state=dict(pos=arr(cl.x),dxyz_px=arr(delta),z=arr(z),weight=arr(w),history=arr(history),
                   logit_a=arr(cl.a),logit_c=arr(cl.c),log_s=arr(cl.s),quat=arr(cl.q))
        logs=dict(first=float(history[0]),last=float(history[-1]),normal=float(normal),
                  shift=float(dd.abs().mean()),max_shift=float(dd.abs().max()))
        return state,logs

def strip(gs,pair,d,key,kind,top,path,steps):
    obs=crop(pair,d,top)
    k=obs[0]
    cams={t:cameras(k,m) for t,m in gs.items()}
    support,raw=origin(obs,cams)
    out={'files':{},'fit':{},'key':key,'source':kind,'top':top,'count':int(obs[3].sum()),
         'pixel_count':arr(support.sum((1,2))).astype(int).tolist()}
    def keep(name,data):
        if path is not None:
            p=path/(name+'.npz')
            np.savez(p,**data)
            out['files'][p.name]=digest(p)
    keep('init',raw)
    for tag in ARMS:
        state,info=train(obs,cams,support,tag,steps)
        keep(tag,state)
        out['fit'][tag]=info
        del state
    need(abs(out['fit']['N']['first']-out['fit']['X']['first'])<1e-7,'X start')
    need(abs(out['fit']['G']['first']-out['fit']['M']['first'])<1e-7,'G start')
    if path is not None:
        save(path/'done.tmp',out)
        (path/'done.tmp').replace(path/'done.json')
    return out

def smoke(gs):
    # Independent analytic fronto-parallel fixture, not used in real data selection.
    K=np.array([[2073.,0,966.3],[0,2073.,600.1],[0,0,1.]])
    y,x=np.mgrid[0:1216,0:1936]
    l=np.asarray(1000+800*np.sin(x/5.)+50*np.cos(y/2.),np.uint16)
    valid=np.ones(l.shape,bool)
    pair={'left':l,'right':np.roll(l,-128,axis=1),'K':K,'baseline_m':.302,
          'valid_left':valid,'valid_right':valid}
    d=np.full(l.shape,128.,dtype=np.float32)
    d[:,:128]=np.nan
    k,photo,v,mask,xyz,d0,s=crop(pair,d,TOPS[0])
    z=k.fx*k.base/128
    need(abs(xyz[:,2]-z).max()<1e-5,'initialization')
    shift=local_shift(photo,v,d0,mask)
    need(float(abs(d0-shift).max())<1.e-5,'stereo check at true displacement')
    for top in (TOPS[0],TOPS[-1]):
        v=strip(gs,pair,d,'plane','test',top,None,4)
        print(top,v['count'],v['fit'],flush=True)
    print('peak MiB',torch.cuda.max_memory_allocated()/2**20)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--inputs',type=Path)
    p.add_argument('--corrected',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    mods=both()
    fixtures(mods)
    if a.smoke:
        smoke(mods)
        return
    if not (a.out and a.inputs and a.corrected):
        p.error('specify --inputs E042-run --corrected E044-predictions --out FRESH')
    meta=dict(keys=CASES,tops=TOPS,height=HEIGHT,steps=STEPS,arms=ARMS,
              device=torch.cuda.get_device_name(0),python=sys.version,torch=torch.__version__,
              code={f.relative_to(ROOT).as_posix():digest(f) for f in SOURCES})
    path=a.out
    if a.resume:
        need(json.loads((path/'settings.json').read_text('utf8'))==json.loads(json.dumps(meta)),
             'settings changed')
    else:
        path.mkdir(parents=True)
        save(path/'settings.json',meta)
    for key in CASES:
        for source in ('sgbm','photo'):
            pair,d=arrays(a.inputs,a.corrected,key,source)
            for top in TOPS:
                tag=f'{key}_{source}_{top}'
                name=path/tag
                if a.resume and (name/'done.json').is_file():
                    log=json.loads((name/'done.json').read_text('utf8'))
                    need(all(digest(name/k)==v for k,v in log['files'].items()),'incomplete restore')
                    continue
                name.mkdir(exist_ok=a.resume)
                t=time.perf_counter()
                info=strip(mods,pair,d,key,source,top,name,STEPS)
                print(tag,info['count'],round(time.perf_counter()-t,1),'s',round(
                      torch.cuda.max_memory_allocated()/2**20,1),'MiB peak',flush=True)
if __name__=='__main__':
    main()
