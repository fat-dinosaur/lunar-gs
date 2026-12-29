"""E049. Open reference scans only after the public prediction lock matches."""
from pathlib import Path
import sys, numpy as np
from lock49 import ARMS, INIT, KEYS, TOPS, REC, load, need, save, sha, signature

CENTERS=('raw','T','X','N','M','G','oracle')
RENDER=('raw','zero','X','N','M','G')
STRATA=('all','fine','mid','gross','start_fine','start_mid','start_gross','jump','smooth','unknown')

def opened(p,h):
    need(sha(p)==h,'hash error '+str(p.name))
    return np.load(p,allow_pickle=False)

def borders(z,q):
    count=np.zeros_like(z,dtype=np.int8)
    jump=np.zeros_like(q,dtype=bool)
    for axis in (0,1):
        for shift in (-1,1):
            valid=np.roll(q,shift,axis)
            sl=[slice(None)]*2
            sl[axis]=0 if shift==1 else -1
            valid[tuple(sl)]=False
            count+=valid
            jump|=valid&(np.abs(np.roll(z,shift,axis)-z)>.25)
    return np.where(jump,1,np.where(count==4,0,2))

def groups(d,z,dref,zref):
    return np.where(abs(z-zref)>1,2,np.where(abs(d-dref)<=1,0,1))

def best(fb,d,z):
    need(fb>0 and (z>0).all() and (d>.8).all(),'geometry domain')
    return z.clip(fb/(d+.8),fb/(d-.8))

def metrics(z,truth,dref,fb,mask,raw,base,ident):
    n=int(mask.sum())
    if not n:
        return dict(n=0)
    err=(z-truth)[mask]
    a=abs(err)
    d=abs(fb/z[mask]-dref[mask])
    good=abs(raw[mask]-truth[mask])<=.02
    bad=abs(raw[mask]-truth[mask])>1
    med,p95=np.quantile(a,[.5,.95])
    return dict(n=n,mae=float(a.mean()),median=float(med),p95=float(p95),
                bias=float(err.mean()),d_mae=float(d.mean()),d_gt1=int((d>1).sum()),
                d_gt2=int((d>2).sum()),lt100=int((a<=.10).sum()),
                lt20=int((a<=.02).sum()),gross=int((a>1).sum()),
                new_gross=int(((~bad)&(a>1)).sum()),orig_gross=int(bad.sum()),
                remain_gross=int((bad&(a>1)).sum()),orig20=int(good.sum()),
                keep20=int((good&(a<=.02)).sum()),
                e042_keep20=int(((abs(base[mask]-truth[mask])<=.02)&(a<=.02)).sum()),
                change_abs=float(abs(z[mask]-raw[mask]).mean()),
                center_minus_raw=float((ident[mask]-raw[mask]).mean()),
                read_minus_center=float((z[mask]-ident[mask]).mean()),
                mixing_abs=float(abs(z[mask]-ident[mask]).mean()))

def masks(data,domain):
    fixed=groups(data['d42'],data['z42'],data['dref'],data['truth'])
    second=groups(data['start'],data['raw'],data['dref'],data['truth'])
    edge=data['border']
    regions=(domain, fixed==0,fixed==1,fixed==2,second==0,second==1,second==2,
             edge==1,edge==0,edge==2)
    return {k:domain&r for k,r in zip(STRATA,regions,strict=True)}

def unit(key,source,base,src):
    station=key[0]
    info=load(REC/'E044/predictions.json')['views'][key]
    entry=load(REC/'E042/scores.json')[station]
    with opened(base/'eval'/(station+'.npz'),entry['reference_sha256']) as scan:
        q=scan['q'].astype(bool)
        z=scan['depth_m'].astype(float)
        d=scan['disparity_px'].astype(float)
    need((z[q]>0).all() and np.isfinite(z[q]).all() and (d[q]>0).all(),'reference')
    edge=borders(z,q)
    with opened(base/'run/predictions'/(key+'.npz'),info['sgbm_sha256']) as p:
        z42=p['depth_m'].astype(float)
        d42=p['disparity_px'].astype(float)
    with opened(base/'run/inputs'/(key+'.npz'),info['input_sha256']) as p:
        K=p['K']
        fb=float(K[0,0])*float(p['baseline_m'])
        valid=p['valid_left'].astype(bool)
    coverage={m:dict(on_initial=0,on_q=0) for m in RENDER[1:]}
    traces=[]
    bins=[]
    total_q,total_init=0,0
    for top in TOPS:
        b=src/f'{key}_{source}_{top}'
        log=load(b/'done.json')
        sl=slice(top,top+96)
        target=q[sl].copy()
        target[:16]=False
        target[80:]=False
        with np.load(b/'init.npz',allow_pickle=False) as a:
            support=a['mask'].astype(bool)
            need(np.array_equal(support,valid[sl]&np.isfinite(z42[sl])),'mask')
            need(np.array_equal(support&target,target&np.isfinite(z42[sl])),'initial q')
            total_q+=int(target.sum())
            total_init+=int(support.sum())
            mask=target&support
            i=target[support]
            raw=a['raw'][i].astype(float)
            start=a['start'][i].astype(float)
            need(np.allclose(fb/raw,start,rtol=2.e-7),'z inverse')
            if source=='sgbm':
                need(np.array_equal(start,d42[sl][mask]),'initial d42')
            truth=z[sl][mask]
            p=dict(raw=raw,start=start,T=a['patch'][i].astype(float),
                   truth=truth,dref=d[sl][mask],border=edge[sl][mask],
                   z42=z42[sl][mask],d42=d42[sl][mask],oracle=best(fb,start,truth))
            p['v_raw']=raw
            p['v_zero']=a['zero'][mask].astype(float)
            w={'zero':a['weight']}
        need(np.all(abs(fb/p['T']-start)<.8002),'T shift')
        for m in ARMS:
            with np.load(b/(m+'.npz'),allow_pickle=False) as a:
                disp=a['dxyz_px']
                xy=a['pos']
                need(disp.shape==(log['count'],3 if m=='X' else 1),'dof')
                need(float(abs(disp).max())<=.8002,'budget')
                need(np.allclose(fb/xy[i,2].astype(float),start+disp[i,-1],rtol=4.e-7),'pos')
                p[m]=xy[i,2].astype(float)
                p['v_'+m]=a['z'][mask].astype(float)
                w[m]=a['weight']
                hist=a['history']
                line=log['fit'][m]
                need(len(hist)==81 and hist[0]==line['first'] and hist[-1]==line['last'],'history')
                traces.append(dict(pair=key,init=source,mode=m,y=top,count=log['count'],**line))
        common=np.ones(len(raw),bool)
        for m,weight in w.items():
            ok=(weight>=.1)
            coverage[m]['on_initial']+=int((ok&mask).sum())
            coverage[m]['on_q']+=int((ok&target).sum())
            common&=ok[mask]
        p['common']=common
        bins.append(p)
    data={k:np.concatenate([b[k] for b in bins]) for k in bins[0]}
    rows=[]
    for kind,methods,dom in (('center',CENTERS,np.ones_like(data['common'])),
                             ('read',RENDER,data['common'])):
        regions=masks(data,dom)
        for m in methods:
            ident=data['raw' if m=='zero' else m]
            pred=data[('v_' if kind=='read' else '')+m]
            need(np.isfinite(pred[dom]).all() and (pred[dom]>0).all(),'invalid depth')
            if kind=='center':
                need(np.all(abs(pred-data['truth'])+1.e-4>=abs(data['oracle']-data['truth'])),
                     'clipped lower bound')
            for st,region in regions.items():
                row=metrics(pred,data['truth'],data['dref'],fb,region,data['raw'],data['z42'],ident)
                rows.append(dict(pair=key,init=source,view=kind,mode=m,layer=st,**row))
    cov=dict(pair=key,init=source,q=total_q,fixed=len(data['raw']),intersect=int(data['common'].sum()),
             kernels=total_init,fb=fb,**{m+'_'+l:x for m,p in coverage.items() for l,x in p.items()})
    return rows,cov,traces

def evaluate(base,src,dest):
    need(signature(src)==load(REC/'E049/predictions.json'),'predictions do not match')
    rows,cov,tr=[],[],[]
    for key in KEYS:
        for source in INIT:
            r,c,t=unit(key,source,base,src)
            rows.extend(r)
            cov.append(c)
            tr.extend(t)
            print(key,source,c['q'],c['fixed'],c['intersect'],flush=True)
    save(dest,dict(trials=rows,coverage=cov,traces=tr,numpy=np.__version__))

if __name__=='__main__':
    if len(sys.argv)!=4 or Path(sys.argv[3]).exists():
        raise SystemExit('E042_LOCAL E049_TRAIN_DIR FRESH_FILE')
    evaluate(*map(Path,sys.argv[1:]))
