"""Train, export and reload the E062 volume fields without loading any reference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import scipy

from field import create, read, Rig, validate, covariance
from train_core import Model, tensor, array

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SRC=HERE.parent
REC=ROOT/'06_实验与结果/records'
ST=SRC/'stereo_gs'
sys.path[:0]=[str(SRC/'terrain_splat/src'),str(ST)]
from terrain_splat.dual import stereo
from render41 import cameras, load_graphdeco
from lock49 import sha, save, load, need

ARMS=('fixed','photo','axis','adaptive')
PROTOCOL=REC.parent/'protocols/E062_体高斯.md'
FILES=(HERE/'field.py',HERE/'train_core.py',HERE/'train.py',SRC/'terrain_splat/src/terrain_splat/dual.py',
       ST/'render41.py',ST/'lock49.py',SRC/'official_probe/evidence.json',REC/'E044/predictions.json',
       PROTOCOL,REC.parent/'protocols/E062.json')
PHASE={0:'init',60:'mid',120:'final'}


def source():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in FILES}


def observations(path):
    m=load(REC/'E044/predictions.json')['views']['A_30']
    need(sha(path)==m['input_sha256'],'A_30 input')
    with np.load(path,allow_pickle=False) as a:
        l,r,v,w=[a[k] for k in ('left','right','valid_left','valid_right')]
        K=a['K']
        b=float(a['baseline_m'])
    d=stereo(l,r,v,w)
    sl=np.s_[408:793,326:1607]
    k=Rig(1281,385,float(K[0,0]),float(K[1,1]),float(K[0,2])-326,float(K[1,2])-408,b)
    images=np.sqrt(np.stack([l[sl],r[sl]]).astype(np.float32)/4095.)
    ok=np.stack([v[sl],w[sl]]).astype(bool)
    ok[0,:,:368]=False
    ok[1,:,-368:]=False
    need(d[sl].shape==images[0].shape==(385,1281),'region')
    return k,d[sl],images,ok


def describe(state):
    xyz,q,s=state['xyz'],state['quat'],state['scale']
    eig=np.linalg.eigvalsh(covariance(q,s))
    need(eig.min()>0,'non-positive covariance')
    return dict(count=len(xyz),steps=int(state['born'].max()),
                axis_mm=np.percentile(np.sort(s,axis=1)*1000,[5,50,95],axis=0).tolist(),
                ratio=np.percentile(s.min(1)/s.max(1),[5,50,95]).tolist(),
                alpha=float(state['alpha'].mean()),gray=float(state['gray'].mean()),
                depth_m=np.percentile(xyz[:,2],[5,50,95]).tolist(),min_variance=float(eig.min()))


def metrics(frames,images,ok):
    def one(i):
        view=frames[i]
        use=ok[i]
        mse=float(np.mean(np.square(view['image'][use].astype(float)-images[i][use])))
        return dict(n=int(use.sum()),mse=mse,psnr=float(-10*np.log10(max(1.e-14,mse))),
                    coverage=int((view['alpha'][use]>=.5).sum()))
    return [one(i) for i in range(2)]


def checkpoint(path,phase,model,cam,images,ok,init):
    state=model.export()
    np.savez(path/(phase+'.npz'),**state)
    disk=read(path/(phase+'.npz'))
    check=Model(model.k,disk)
    views=[model.read(c) for c in cam]
    back=[check.read(c) for c in cam]
    # Reconstructing transformed parameters can perturb depth ties. Report this separately.
    diff={}
    for j in range(2):
        for key,value in views[j].items():
            need(np.isfinite(value).all() and np.isfinite(back[j][key]).all(),'finite frame')
            dist=abs(value-back[j][key])
            diff[str(j)+key]=[int((dist>1.e-5).sum()),float(dist.mean()),float(dist.max())]
            if key=='image':
                need(float(dist.mean())<.002,'reload intensity mismatch')
    # Authoritative measurements are always from the reloaded export.
    np.savez(path/(phase+'_view.npz'),**back[0])
    np.savez(path/(phase+'_right.npz'),**back[1])
    v=disk['id']<len(init['id'])
    i=disk['id'][v]
    delta=dict(kept=len(i))
    for key in ('xyz','scale','alpha','gray'):
        delta[key]=np.mean(np.abs(disk[key][v]-init[key][i]),axis=0).tolist()
    dot=np.sum(disk['quat'][v].astype(float)*init['quat'][i],axis=1)
    delta['rotation_deg']=float(np.mean(2*np.degrees(np.arccos(np.clip(abs(dot),0.,1.)))))
    return dict(shape=describe(disk),movement=delta,photo=metrics(back,images,ok),reload=diff)


def fit(k,initial,cam,images,ok,arm,path):
    path.mkdir(parents=True)
    torch.cuda.reset_peak_memory_stats()
    first=time.perf_counter()
    model=Model(k,initial)
    obs,mask=tensor(images),tensor(ok)
    stats={'method':arm,'phases':{},'changes':[],'trace':[]}
    for j in range(121):
        if j>0:
            val=model.train_step(cam,obs,mask)
            if j%10==0 or j==1:
                stats['trace'].append([j,float(val)])
            if j in (40,80):
                before=metrics([model.read(c) for c in cam],images,ok)
                prev=model.export()
                model,event=model.evolve(arm,j)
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
            stats['phases'][name]=checkpoint(path,name,model,cam,images,ok,initial)
            save(path/'stats.json',stats)
            m=stats['phases'][name]
            print(arm,j,m['shape']['count'],[round(z['psnr'],3) for z in m['photo']],flush=True)
    torch.cuda.synchronize()
    stats['training_and_io_seconds']=time.perf_counter()-first
    stats['max_allocated']=torch.cuda.max_memory_allocated()
    stats['max_reserved']=torch.cuda.max_memory_reserved()
    save(path/'stats.json',stats)
    return stats


def files(path):
    return {f.relative_to(path).as_posix():sha(f) for f in sorted(path.rglob('*'))
            if f.is_file() and f.name!='predictions.json'}


def train(inp,out,external=None,arm=None):
    need(not out.exists(),'new run only')
    np.random.seed(62)
    torch.manual_seed(62)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    gs=load_graphdeco()
    k,d,images,ok=observations(inp)
    cams=cameras(k,gs)
    if external is None:
        data=create(k,d,images[0])
        init='photo-stereo'
    else:
        with np.load(external,allow_pickle=False) as f:
            data={name:f[name] for name in ('xyz','scale','quat','alpha','gray')}
        n=len(data['xyz'])
        data.update(id=np.arange(n,dtype=np.int64),parent=np.full(n,-1,np.int64),born=np.zeros(n,np.int64))
        validate(data)
        init=sha(external)
    variants=(arm,) if arm else ARMS
    cfg=dict(camera=vars(k),method=list(variants),initial=init,inputs=sha(inp),
             code=source(),numpy=np.__version__,torch=torch.__version__,scipy=scipy.__version__,
             opencv=cv2.__version__,device=torch.cuda.get_device_name(),seed=62)
    out.mkdir(parents=True)
    save(out/'settings.json',cfg)
    for variant in variants:
        fit(k,data,cams,images,ok,variant,out/variant)
    save(out/'predictions.json',dict(config=cfg,files=files(out)))
    print(sha(out/'predictions.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('image',type=Path)
    ap.add_argument('new_run',type=Path)
    ap.add_argument('--init',type=Path)
    ap.add_argument('--arm',choices=ARMS)
    a=ap.parse_args()
    train(a.image,a.new_run,a.init,a.arm)
