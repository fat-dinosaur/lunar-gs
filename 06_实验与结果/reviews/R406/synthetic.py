"""Independent stress scenes and exact one-kernel counterfactual checks."""
import sys
import json
from io import BytesIO
from pathlib import Path
from time import perf_counter
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'R401'),str(HERE/'audit')]
import work82 as w
import numpy as np
import shape86 as m
import shape86_read as metric
from scenes import cases
from check import check


def changed(state, other, i):
    a = dict(state)
    for key in ('scale','quat'):
        a[key] = state[key].copy()
        a[key][i] = other[key][i]
    return a


def one_loss(data,base,state,e):
    domain = data.masks()[0][e]
    pred,_ = m.read.render(data.camera,state,e,domain)
    return metric.diagnostics(data,base,state,e,pred,domain)['objective']


def counter(data,base):
    k = data.camera
    n = len(base['id'])
    b = np.tile(m.BRIDGE,(n,1))
    start,_ = m.write(k,base,b)
    ix = np.flatnonzero(base['born']==1)
    # Include near the central edge, two borders and a cycle of shapes.
    ids = np.unique([ix[0],ix[-1],ix[n//3 % len(ix)],ix[len(ix)//2],
                     ix[np.argmin(abs(ix-n//2-30))]])
    errors = []
    for eye in range(2):
        widths = m.BOTH if eye else m.X
        cost,_ = m.effects(data,start,eye,data.masks()[0][eye])
        old = one_loss(data,base,start,eye)
        for j,i in enumerate(ids):
            v,l = (j+1)%len(m.X),(j+2)%len(widths)
            a = b.copy()
            a[i,eye] = widths[l]
            a[i,2] = m.X[v]
            variant,_ = m.write(k,base,a)
            true = one_loss(data,base,changed(start,variant,i),eye)-old
            errors.append(abs(true-cost[v,l,i]))
    return len(errors),float(max(errors))


def trial(name,data,D,truth):
    k,mask = data.camera,data.masks()[0]
    p = m.make.pack(data,D,slope=m.make.gradient(D))
    seed = m.make.lift(data,p)
    h = seed['born'].reshape(D.shape)==1
    solutions,cost = m.optimise(data,seed)
    # The estimator never receives name or truth.
    rows = {}
    for role in m.ORDER[:8]:
        state,target = m.propose(data,p,seed,role,solutions)
        buffer = BytesIO()
        np.savez(buffer,**state)
        buffer.seek(0)
        disk = m.field.read(buffer)
        check(k,seed,disk,target)
        widths = np.tile(m.BRIDGE,(D.size,1)) if role=='bridge' else solutions.get(role)
        direct = metric.params_after(p,role,h,widths)
        metric.native_check(k,disk,direct,target)
        left, _ = m.read.render(k,disk,0,mask[0])
        right,_ = m.read.render(k,disk,1,mask[1])
        rows[role] = dict(H_mae_mm=float(1000*abs(left['z'][data.cut]-truth)[h].mean()),
                          O_mae_mm=float(1000*abs(left['z'][data.cut]-truth)[~h].mean()),
                          right_half=int((mask[1]&(right['alpha']>=.5)).sum()),
                          right_any=int((mask[1]&(right['alpha']>1.e-6)).sum()),
                          right_mse=float(np.mean((right['image']-data.gray[1]/255.)[mask[1]]**2)))
    # Same projected marginals at very different thickness.
    a,goal = m.write(k,seed,solutions['dual'],rho=.999)
    check(k,seed,a,goal)
    primary,_ = m.write(k,seed,solutions['dual'])
    diff = []
    for e in range(2):
        x,_ = m.read.render(k,a,e,mask[e])
        y,_ = m.read.render(k,primary,e,mask[e])
        diff.append(max(float(abs(x[n]-y[n]).max()) for n in ('image','alpha','z')))
    count,err = counter(data,seed)
    return dict(name=name,H=int(h.sum()),O=int((~h).sum()),same_conics=diff,exact_error=err,
                votes=count,direct_H_mm=float(1000*abs(p['z']-truth)[h].mean()),roles=rows)


if __name__=='__main__':
    results = []
    for item in cases():
        q = trial(*item)
        results.append(q)
        print(q['name'],q['votes'],q['exact_error'],q['same_conics'],flush=True)
    if len(sys.argv)>1:
        w.save_json(Path(sys.argv[1]),dict(artificial=True,results=results))
    assert max(x['exact_error'] for x in results)<1.e-6
