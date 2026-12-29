"""E059. Scoring only after the exact forecast lock matches. No feedback to predictions."""
from pathlib import Path
import sys
import numpy as np
from trial59 import signature,STATIONS,DIRECTIONS,TOPS,LIGHT,ARMS,REC,need,open_file,load,save
sys.path.insert(1,str(REC.parent/'reviews/R278'))
from terrain278 import masks
AREAS=('full','lower','upper')
AXES={'x4':(2,4),'y4':(1,4),'x16':(2,16),'y16':(1,16)}
ALL=('raw','pc','best',*ARMS)
HOME=REC/'E059'

def crop(x):
    return np.stack([x[top+16:top+80,400:1904] for top in TOPS])

def layers(d,z,dt,zt):
    return np.where(~np.isfinite(d),3,np.where(abs(z-zt)>1,2,np.where(abs(d-dt)<=1,0,1)))

def extract(run,station):
    arr={}
    for top in TOPS:
        with np.load(run/f'{station}_{top}.npz',allow_pickle=False) as pkt:
            for name in pkt.files:
                arr.setdefault(name,[]).append(pkt[name][:,400:1904])
    return {name:np.stack(v) for name,v in arr.items()}

def score_station(base,run,station,config):
    fb=config['stations'][station]['fb']
    data=extract(run,station)
    with open_file(base/'eval'/(station+'.npz'),load(REC/'E042/scores.json')[station]['reference_sha256']) as info:
        q=crop(info['q']).astype(bool)
        dt,zt=(crop(info[key]).astype(float) for key in ('disparity_px','depth_m'))
    need(np.all(np.isfinite(dt[q])&np.isfinite(zt[q])),'truth')
    area=masks(station)
    areas={'full':q,'lower':q&crop(area['lower']),'upper':q&crop(area['upper'])}
    d=[data[j] for j in ('d0','d1')]
    zs=[]
    for i,label in enumerate(LIGHT):
        k=station+'_'+label
        with open_file(base/'run/predictions'/(k+'.npz'),load(REC/'E044/predictions.json')['views'][k]['sgbm_sha256']) as a:
            need(np.array_equal(d[i],crop(a['disparity_px']),equal_nan=True),'locked disparity')
            zs.append(crop(a['depth_m']).astype(float))
    cls=[layers(j,h,dt,zt) for j,h in zip(d,zs,strict=True)]
    available=[c!=3 for c in cls]
    union=available[0]|available[1]
    double=available[0]&available[1]
    truth_best=np.where(np.nan_to_num(abs(zs[0]-zt),nan=np.inf)<=
                        np.nan_to_num(abs(zs[1]-zt),nan=np.inf),d[0],d[1])
    all_rows=[]
    for i,tag in enumerate(('30','270','U')):
        use=union if tag=='U' else available[i]
        # U is counted once. Its baseline, if required, always prioritizes 30 degrees.
        j=i%2
        base_d=data['L'] if tag=='U' else d[j]
        base_z=np.where(available[0],zs[0],zs[1]) if tag=='U' else zs[j]
        c0=layers(base_d,base_z,dt,zt)
        need(np.array_equal((c0!=3)&q,use&q),'class validity')
        p=np.where(available[0],data['p0'],data['p1']) if tag=='U' else data['p'+str(j)]
        for mode in ALL:
            h=dict(raw=base_d,pc=p,best=truth_best).get(mode,data.get(mode))
            need(np.isfinite(h[use&q]).all() and (h[use&q]>0).all(),'missing '+mode)
            # Use archived E042 depth for any unchanged raw output to protect exact threshold ties.
            z=fb/h
            for u in (0,1):
                z=np.where(h==d[u],zs[u],z)
            cat=layers(h,z,dt,zt)
            error=z-zt
            for key,roi in areas.items():
                sel=roi&use
                fine=sel&(c0==0)
                bad=sel&(c0==2)
                # U baseline has only one counterpart when both lights are live.
                opposite=np.where(available[0],cls[1],3) if tag=='U' else cls[1-j]
                row=dict(pair=station+'_'+tag,area=key,method=mode,q=int(roi.sum()),n=int(sel.sum()),
                    both=int((roi&double).sum()),only30=int((roi&available[0]&~available[1]).sum()),
                    only270=int((roi&available[1]&~available[0]).sum()),none=int((roi&~union).sum()),
                    n_f=int(fine.sum()),n_g=int(bad.sum()),deep=int((bad&(base_z>zt)).sum()),
                    limit65=int((bad&(base_d<=65)&(base_d>=64)).sum()),
                    at64=int((bad&(base_d==64)).sum()))
                for k,name in enumerate(('fine','mid','bad','missing')):
                    row['other_'+name]=int((bad&(opposite==k)).sum())
                def count(x):
                    return int((sel&x).sum())
                row.update(gross=count(cat==2),fine=count(cat==0),keep_bad=count(bad&(cat==2)),
                    gross_fine=count(bad&(cat==0)),new_bad=count((c0!=2)&(cat==2)),
                    fine_bad=count(fine&(cat==2)),fine_lost=count(fine&(cat!=0)),
                    changed=count(abs(h-base_d)>1.e-8),mae_mm=float(abs(error[sel]).mean()*1000),
                    mae_f_mm=float(abs(error[fine]).mean()*1000),px_mae=float(abs(h[sel]-dt[sel]).mean()),
                    back=count(data['fall_'+mode]) if mode in DIRECTIONS else 0)
                if tag!='U':
                    for k,(axis,step) in AXES.items():
                        a,b=[slice(None)]*3,[slice(None)]*3
                        a[axis]=slice(step,None)
                        b[axis]=slice(None,-step)
                        a,b=tuple(a),tuple(b)
                        valid=fine[a]&fine[b]
                        gap=error[a][valid]-error[b][valid]
                        row[k+'_n']=len(gap)
                        row[k+'_mm']=float(abs(gap).mean()*1000) if len(gap) else None
                all_rows.append(row)
    return all_rows

def run_score(base,run,out):
    lock=load(HOME/'predictions.json')
    need(signature(run)==lock,'forecast lock')
    rows=[]
    for station in STATIONS:
        rows+=score_station(base,run,station,lock)
        print(station,len(rows),flush=True)
    need(not out.exists(),'new scores only')
    save(out,dict(rows=rows))

if __name__=='__main__':
    if len(sys.argv)!=4:
        raise SystemExit('score59.py POLAR RUN SCORES_JSON')
    run_score(*map(Path,sys.argv[1:]))
