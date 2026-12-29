"""Paired differences from the frozen E049 tables. No training or scan access."""
from pathlib import Path
import csv
import numpy as np
HERE=Path(__file__).resolve().parent
TABLE=HERE.parents[1]/'records/E049/trials.csv'
KEYS=tuple(f'{p}_{a}' for p in 'ABC' for a in (30,270))
INITS=('sgbm','photo')
MODES=('zero','X','N','M','G')
STRATA=('fine','mid','gross')

def extract():
    with TABLE.open('r',encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['view']=='read']
    out=[]
    for src in INITS:
        for key in KEYS:
            a={(r['mode'],r['layer']):r for r in rows if r['init']==src and r['pair']==key}
            n=int(a['raw','all']['n'])
            for m in MODES:
                delta={}
                for s in ('all',*STRATA):
                    b=a['raw',s]
                    h=a[m,s]
                    if b['n']!=h['n']:
                        raise ValueError('bad counts')
                    delta[s]=1000*int(h['n'])/n*(float(h['mae'])-float(b['mae']))
                np.testing.assert_allclose(delta['all'],sum(delta[k] for k in STRATA),rtol=0,atol=1e-9)
                r=a[m,'all']
                out.append(dict(source=src,key=key,mode=m,n=n,new=int(r['new_gross']),
                                rescued=int(r['orig_gross'])-int(r['remain_gross']),**delta))
    return out

def sensitivity(data):
    rows=[]
    for i in INITS:
        for m in MODES:
            for omit in ('none','A','B','C'):
                pool=[r for r in data if r['mode']==m and r['source']==i and r['key'][0]!=omit]
                rows.append(dict(source=i,mode=m,omitted=omit,count=len(pool),
                            better=sum(r['all']<0 for r in pool),mean_mm=np.mean([r['all'] for r in pool]),
                            pooled_mm=np.average([r['all'] for r in pool],weights=[r['n'] for r in pool])))
    return rows

def write(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
