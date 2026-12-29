"""Post-hoc stratification on locked E042 single-pair positions, for E044/E046."""
from pathlib import Path
import sys,csv,hashlib,json
import numpy as np
REC=Path(__file__).resolve().parents[2]/'records'

def load(name):
    return json.loads((REC/name).read_text('utf8'))

def read(p,sha):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise ValueError('signature mismatch: '+p.name)
    return np.load(p,allow_pickle=False)

def run(p42,p44,p46):
    records=[]
    for a in 'ABC':
        pred=load('E046/predictions.json')['stations'][a]['predictions']
        scores=load('E042/scores.json')[a]
        scan=read(p42/'eval'/(a+'.npz'),scores['reference_sha256'])
        q=scan['q']
        g=scan['depth_m'].astype(float)
        dg=scan['disparity_px'].astype(float)
        for l in ('30','270'):
            name=a+'_'+l
            meta=load('E044/predictions.json')['views'][name]
            orig=read(p42/'run/predictions'/(name+'.npz'),meta['sgbm_sha256'])
            fixed=read(p44/(name+'.npz'),meta['prediction_sha256'])
            z=orig['depth_m'].astype(float)
            d=orig['disparity_px'].astype(float)
            valid=q&np.isfinite(z)
            gap=np.abs(z-g)
            rows={'all':valid,'fine':valid&(abs(d-dg)<=1)&(gap<=1),
                  'mid':valid&(abs(d-dg)>1)&(gap<=1),'gross':valid&(gap>1)}
            assert sum(int(m.sum()) for k,m in rows.items() if k!='all')==valid.sum()
            for mode in ('original','photo','F','H'):
                data=orig if mode=='original' else fixed if mode=='photo' else read(
                    p46/(a+'_'+mode+'.npz'),pred[mode]['sha256'])
                z1=data['depth_m'].astype(float)
                d1=data['disparity_px'].astype(float)
                if not np.all(np.isfinite(z1[valid])&np.isfinite(d1[valid])):
                    raise ValueError('lost measured points')
                err=abs(z1-g)
                for k,mask in rows.items():
                    e=err[mask]
                    n=len(e)
                    records.append(dict(view=name,method=mode,start=k,n=n,
                        mae_mm=1000*float(np.mean(e)) if n else None,
                        median_mm=1000*float(np.median(e)) if n else None,
                        p95_mm=1000*float(np.quantile(e,.95)) if n else None,
                        err_gt1m=int((e>1).sum()),err_le100mm=int((e<=.1).sum()),
                        d_le_px=int((abs(d1[mask]-dg[mask])<=1).sum())))
    return records

if __name__=='__main__':
    rows=run(*[Path(t) for t in sys.argv[1:4]])
    with Path(sys.argv[4]).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for k in ('all','fine','mid','gross'):
        for m in ('original','photo','F','H'):
            r=[v for v in rows if v['method']==m and v['start']==k]
            means=[v['mae_mm'] for v in r if v['n']]
            print(k,m,sum(v['n'] for v in r),len(means),round(float(np.mean(means)),2),
                  sum(v['err_gt1m'] for v in r),sum(v['err_le100mm'] for v in r))
