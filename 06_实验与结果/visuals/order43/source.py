"""Extract centerline bands from the signed E043 endpoints. No smoothing or selection by error."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REC=HERE.parents[1]/'records/E043'

def load():
    with (REC/'trials.csv').open(encoding='utf8',newline='') as f:
        return {(int(r['seed']),int(r['case']),r['mode'],int(r['step'])):r for r in csv.DictReader(f)}

def curves(folder,out):
    trial=load()
    lines=[]
    yy,xx=np.mgrid[46:50,55:105]
    ref=np.maximum(1-((xx-79.5)**2+(yy-47.5)**2)/256.,0)**2
    for j in (3,5):
        for s in range(43001,43009):
            q=[]
            for m in ('N','R'):
                p=folder/f'{s}-{j}-{m}'/'state.npz'
                if hashlib.sha256(p.read_bytes()).hexdigest()!=trial[s,j,m,160]['array_sha256']:
                    raise RuntimeError(str(p))
                with np.load(p,allow_pickle=False) as d:
                    a=d['Nw_160'][yy,xx]
                    if not (a>=.1).all():
                        raise ValueError('incomplete support')
                    q.append(d['Nz_160'][yy,xx].astype(float)-30.)
            for x,r,n,t in zip(xx[0],ref.mean(0),q[0].mean(0),q[1].mean(0)):
                lines.append((j,s,x,x-79.5,1.2*r,(.6 if j==3 else 1.8)*r,n,t))
    with out.open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('case seed x dx reference initial_analytic near_first far_first'.split())
        w.writerows(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('array_folder',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    curves(args.array_folder,args.output)
