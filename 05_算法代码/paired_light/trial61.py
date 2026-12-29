"""E061 calibrated Gaussian predictions, no reference or terrain mask."""
from pathlib import Path
import sys
import time
import numpy as np

from trial60 import TOPS, STATIONS, need, save, load, sha, open_file, classic, load_images, HERE, ROOT, REC, LIB
SRC = HERE.parent/'terrain_splat/src'
sys.path.insert(0,str(SRC))
from terrain_splat import dual, surfel

ARMS = ('G','I','P','U','C','A','T','Q','noc','nofix','wider')
BASE = ('M','H','N0','N4','edge')
FILES = [HERE/'trial61.py', HERE/'trial60.py', HERE/'trial59.py',
         HERE.parent/'local_plane/trial51.py', HERE.parent/'stereo_gs/lock49.py',
         *[SRC/'terrain_splat'/f for f in ('dual.py','surfel.py','tangent.py')],
         LIB/'cpu_stereo.py', REC/'E044/predictions.json', REC/'E060/predictions.json',
         REC.parent/'protocols/E061_两灯面元.md', REC.parent/'protocols/E061.json']

def source():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in FILES}

def signature(out):
    s=load(out/'settings.json')
    need(s['arms']==list(ARMS) and s['code']==source(),'settings')
    entries={}
    for station in STATIONS:
        cfg=load(out/(station+'.json'))
        need(cfg['station']==station and cfg['fb']>0,'camera')
        for top in TOPS:
            key=f'{station}_{top}'
            for suff in ('.npz','_cloud.npz'):
                need(sha(out/(key+suff))==cfg['files'][key+suff],'file '+key+suff)
        entries[station]=cfg
    return dict(settings=s,stations=entries)

def lift_and_verify(field, cam, top, dest):
    mask=np.isfinite(field.center)
    mask[:16]=False
    mask[80:]=False
    uv, cloud=field.surface(cam,row=top,select=mask)
    xyz,n,V=cloud.xyz,cloud.normal,cloud.covariance
    need(np.isfinite(xyz).all() and (xyz[:,2]>0).all() and len(uv)==int(mask.sum()),'coordinates')
    back=xyz[:,:2]/xyz[:,2:]*[cam.fx,cam.fy]+[cam.cx,cam.cy]
    e=float(np.abs(back-uv).max())
    d,g,P=field.center[mask],field.slope[mask],field.precision[mask]
    idx=np.arange(0,len(uv),199)
    duv=np.array([1.,-1.])
    x=(uv[idx]+duv-[cam.cx,cam.cy])/[cam.fx,cam.fy]
    r=np.column_stack((x,np.ones(len(idx))))
    z=(n[idx]*xyz[idx]).sum(1)/(n[idx]*r).sum(1)
    dx=z[:,None]*r-xyz[idx]
    direct=np.exp(-.5*np.einsum('ni,nij,nj->n',dx,np.linalg.pinv(V[idx],hermitian=True),dx))
    dp,w=surfel.intersect(duv,d[idx],g[idx],P[idx])
    ep=float(np.abs(dp-cam.fx*cam.baseline/z).max())
    ew=float(np.abs(w-direct).max())
    need(e<1e-8 and ep<1e-8 and ew<1e-8,'explicit ray check')
    np.savez(dest,uv=uv,xyz=xyz,normal=n,covariance=V,center=d,slope=g,precision=P,
             reliability=field.reliability[mask],moved=field.moved[mask])
    return dict(n=len(uv),rays=len(idx),uv_px=e,disparity_px=ep,kernel=ew,
                repairs=int(field.moved[mask].sum()))

def forward(a,b,cam,top,out):
    f=dual.fit(a,b)
    controls={'G':dual.readout(f),'I':dual.readout(f,kernel='round'),
              'P':dual.readout(f,kernel='compact'),'U':dual.readout(f,kernel='equal'),
              'C':f.center,'A':f.average,'T':f.anchor,
              'Q':np.where(abs(a-b)<=1,(a+b)*.5,np.fmax(a,b)),
              'noc':dual.readout(dual.fit(a,b,confidence=False)),
              'nofix':dual.readout(dual.fit(a,b,repair=False)),
              'wider':dual.readout(f,radius=2)}
    for k in ARMS:
        v=controls[k]
        need(np.array_equal(np.isfinite(v),np.isfinite(a)|np.isfinite(b)) and
             (v[np.isfinite(v)]>0).all(),'support '+k)
    np.savez(str(out)+'.npz',**{k:controls[k][16:80] for k in ARMS})
    return lift_and_verify(f,cam,top,str(out)+'_cloud.npz')

def run(base,out):
    need(not out.exists(),'fresh destination required')
    out.mkdir(parents=True)
    save(out/'settings.json',dict(arms=list(ARMS),code=source(),numpy=np.__version__,opencv=classic.cv.__version__))
    before=load(REC/'E044/predictions.json')['views']
    for s in STATIONS:
        start=time.perf_counter()
        images=load_images(base,s)
        ds=[]
        cam=None
        for lamp,items in zip(('30','270'),zip(*images,strict=True),strict=True):
            k=s+'_'+lamp
            with open_file(base/'inputs'/(k+'.npz'),before[k]['input_sha256']) as inp:
                K=inp['K']
                cur=dual.Camera(float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2]),float(inp['baseline_m']))
                need(cam in (None,cur),'camera mismatch')
                cam=cur
            d=dual.stereo(*items)
            with open_file(base/'predictions'/(k+'.npz'),before[k]['sgbm_sha256']) as old:
                need(np.array_equal(d,old['disparity_px'],equal_nan=True),'E042 check '+k)
            ds.append(d.astype(float))
        cfg=dict(station=s,fb=cam.fx*cam.baseline,camera=vars(cam),files={},clouds={})
        for top in TOPS:
            name=f'{s}_{top}'
            sl=slice(top,top+96)
            cfg['clouds'][name]=forward(ds[0][sl],ds[1][sl],cam,top,out/name)
            for suff in ('.npz','_cloud.npz'):
                cfg['files'][name+suff]=sha(out/(name+suff))
        save(out/(s+'.json'),cfg)
        print(s,round(time.perf_counter()-start,2),flush=True)
    save(out/'predictions.json',signature(out))
    print(sha(out/'predictions.json'))

if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('E042_RUN NEW_RUN')
    with classic.cpu_only():
        run(*map(Path,sys.argv[1:]))
