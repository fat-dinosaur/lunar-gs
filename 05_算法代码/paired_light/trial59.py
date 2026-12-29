"""E059. Station predictions from locked stereo outputs and photographs, no scan or ROI."""
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'local_plane'))
from trial51 import ROOT,REC,KEYS,TOPS,inputs,need,save,load,sha
STATIONS='ABC'
LIGHT=('30','270')
DIRECTIONS={'Xm':(0,-1),'Xp':(0,1),'Ym':(-1,0),'Yp':(1,0)}
SCORES='bsgrw'
ARMS=('L','R',*SCORES,*['p'+x for x in SCORES],'M','F','H',*DIRECTIONS)
LOCKED=('E044','E046','E051')

def open_file(path,expected):
    need(sha(path)==expected,'hash '+path.name)
    return np.load(path,allow_pickle=False)

def light(base,pc,k):
    img,ok,fb,disp=inputs(base,None,k,'sgbm')
    records=load(REC/'E051/predictions.json')['records']
    result=[]
    for top in TOPS:
        sl=slice(top+16,top+80)
        name=k+'_sgbm_'+str(top)
        d=disp[sl]
        active=np.isfinite(d)&ok[0,sl]
        need(np.array_equal(active,np.isfinite(d)),'invalid disparity')
        p=np.full_like(d,np.nan)
        with open_file(pc/name/'PC.npz',records[name]['files']['PC.npz']) as a:
            p[active]=a['d']
        need(np.isfinite(p[active]).all() and np.all(abs(p[active]-d[active])<.8000001),'refinement')
        result.append((d.copy(),p,features(img[:,top:top+96],ok[:,top:top+96],d)))
    return fb,result

def features(img,valid,d):
    # x maps to x-d in the right image. Windows do not wrap at the sensor edge.
    offsets=np.arange(-4,5)
    h,w=d.shape
    need(img.shape==(2,h+32,w) and valid.shape==img.shape,'size')
    out=np.full((len(SCORES),h,w),-3.,float)
    rows,cols=np.nonzero(np.isfinite(d))
    out[:,rows,cols]=-2.
    u=cols-d[rows,cols]
    keep=(cols>=4)&(cols+4<w)&(u>=4)&(np.floor(u)+5<w)
    rows,cols,u=rows[keep],cols[keep],u[keep]
    for start in range(0,len(u),4096):
        index=slice(start,start+4096)
        y,x,v=rows[index],cols[index],u[index]
        j=np.floor(v).astype(int)
        f=(v-j)[:,None,None]
        yy=y[:,None,None]+16+offsets[None,:,None]
        l=x[:,None,None]+offsets
        r=j[:,None,None]+offsets
        use=(valid[0,yy,l]&valid[1,yy,r]&valid[1,yy,r+1]).all((1,2))
        a=img[0,yy,l].astype(float)
        b=(1-f)*img[1,yy,r]+f*img[1,yy,r+1]
        def stats(window):
            mean=window.mean((1,2))
            z=window-mean[:,None,None]
            z[np.ptp(window,axis=(1,2))==0]=0.
            return mean,z,np.sqrt((z*z).mean((1,2))),np.sqrt((np.diff(window,axis=2)**2).mean((1,2)))
        ma,aa,sa,ga=stats(a)
        mb,bb,sb,gb=stats(b)
        den=sa*sb
        corr=np.divide((aa*bb).mean((1,2)),den,out=np.zeros_like(sa),where=den>0).clip(-1.,1.)
        g=np.minimum(ga,gb)
        out[:,y[use],x[use]]=np.stack([np.minimum(ma,mb),np.minimum(sa,sb),g,corr,
                                       g*np.maximum(0,corr)**2])[:,use]
    return out

def main_choice(p,q,score,alt):
    v=np.where(score>=alt,p,q)
    return np.where(abs(p-q)<=1.,.5*(p+q),v)

def shifted(x,dy,dx,fill):
    moved=np.roll(x,(dy,dx),axis=(-2,-1))
    if dx:
        moved[...,0 if dx>0 else -1]=fill
    if dy:
        moved[...,0 if dy>0 else -1,:]=fill
    return moved

def choose(a,b):
    d,p,left=a
    e,q,right=b
    out={'L':np.where(np.isfinite(d),d,e),'R':np.where(np.isfinite(e),e,d)}
    for i,mode in enumerate(SCORES):
        take=left[i]>=right[i]
        out[mode]=np.where(take,d,e)
        out['p'+mode]=np.where(take,p,q)
    out['M']=main_choice(p,q,left[-1],right[-1])
    u=np.isfinite(d)|np.isfinite(e)
    need(all(np.array_equal(np.isfinite(t),u) for t in out.values()),'support')
    # Shift for the second single-lamp measurement including its local image statistics.
    for mode,(dy,dx) in DIRECTIONS.items():
        z=shifted(q,dy,dx,np.nan)
        alt=shifted(right[-1],dy,dx,-3.)
        val=main_choice(p,z,left[-1],alt)
        # A shifted measurement cannot be created at an out-of-band address.
        edge=shifted(np.zeros_like(p,bool),dy,dx,True)
        back=u&(edge|~np.isfinite(val))
        out[mode]=np.where(u&~back,val,out['M'])
        out['fall_'+mode]=back
        need(np.array_equal(np.isfinite(out[mode]),u),'shift coverage')
    out.update(d0=d,d1=e,p0=p,p1=q,w0=left[-1],w1=right[-1])
    return out

def signature(run):
    s=load(run/'settings.json')
    need(s['arms']==list(ARMS) and s['tops']==list(TOPS),'settings')
    need(all(sha(ROOT/k)==h for k,h in s['code'].items()),'settings changed')
    stations={}
    for station in STATIONS:
        m=load(run/(station+'.json'))
        need(m['station']==station and m['fb']>0,'station')
        for top in TOPS:
            tag=f'{station}_{top}.npz'
            need(sha(run/tag)==m['files'][tag],'mismatch '+tag)
        stations[station]=m
    return dict(settings=s,stations=stations)

def run(base,old,pc,out):
    need(not out.exists(),'new run required')
    out.mkdir(parents=True)
    files=[HERE/'trial59.py',HERE/'check59.py',HERE.parent/'local_plane/trial51.py',
           HERE.parent/'stereo_gs/lock49.py',REC.parent/'protocols/E059_同位互补.md']
    files+=[REC/k/'predictions.json' for k in LOCKED]
    save(out/'settings.json',dict(arms=list(ARMS),tops=list(TOPS),numpy=np.__version__,
         code={p.relative_to(ROOT).as_posix():sha(p) for p in files}))
    for station in STATIONS:
        t=time.perf_counter()
        first,a=light(base,pc,station+'_30')
        second,b=light(base,pc,station+'_270')
        need(first==second,'calibration')
        data=load(REC/'E046/predictions.json')['stations'][station]['predictions']
        old_d={}
        for mode in ('F','H'):
            with open_file(old/f'{station}_{mode}.npz',data[mode]['sha256']) as arr:
                old_d[mode]=arr['disparity_px'].astype(float)
        fields={}
        for top,x,y in zip(TOPS,a,b,strict=True):
            ans=choose(x,y)
            for mode,full in old_d.items():
                ans[mode]=full[top+16:top+80]
            tag=f'{station}_{top}.npz'
            np.savez(out/tag,**ans)
            fields[tag]=sha(out/tag)
        save(out/(station+'.json'),dict(station=station,fb=first,files=fields))
        print(station,round(time.perf_counter()-t,3),'s',flush=True)
        del a,b,old_d
    save(out/'predictions.json',signature(out))
    print(sha(out/'predictions.json'))

if __name__=='__main__':
    if len(sys.argv)!=5:
        raise SystemExit('trial59.py E042_RUN E046_PREDICTIONS E051_RUN NEW_RUN')
    run(*map(Path,sys.argv[1:]))
