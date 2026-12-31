"""Unseal generated truth only after matching the committed prediction lock."""
from pathlib import Path
from collections import Counter
import csv
import sys
import json
import numpy as np
from predict import KEYS, K, read_pair, digest, model, write, load, source
from hard import L, naive, HERE, field, m

sys.path.insert(0,str(HERE.parent/'R386'/'checks'))
import assign


def table(path, rows):
    with path.open('x',encoding='utf8',newline='') as f:
        wr = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def verify(inputs,out):
    assert digest(HERE/'lock/predictions.json')==digest(out/'predictions.json')
    seal = load(out/'predictions.json')
    assert seal['source']==source() and sorted(seal['files'])==KEYS
    for name in KEYS:
        doc = seal['files'][name]
        assert digest(inputs/(name+'.npz'))==doc['pair']
        assert set(doc['records'])==set(model.ARMS)
        for mode,fp in doc['records'].items():
            assert fp==[digest(out/(name+'_'+mode+s+'.npz')) for s in ('','_log')]


def readtruth(f):
    with np.load(f,allow_pickle=False) as data:
        targets = data['target_idx']
        kind = str(data['kind'].item())
        t = {key:data[key] for key in field.KEYS}
    field.validate(t)
    xyz = t['xyz'][targets].astype(float)
    track = np.column_stack([K.project(xyz),K.fx*K.base/xyz[:,2]])
    return naive.render(K,t),track,kind


def losses(truth,before,after):
    W,Z = truth['alpha'],truth['z']
    admissible = W>=.25
    old, new = before['alpha']>1.e-6, after['alpha']>1.e-6
    gap = abs(before['z']-Z)
    cost = np.where(new,np.minimum(.5, abs(after['z']-Z)),.5)
    change = abs(after['z']-before['z'])
    for label,subset in (('point',True),('blank',~old),('wrong',old & (gap>.04)),
                         ('correct',old & (gap<=.04)),('pledged',before['alpha']>=.25),
                         ('wrong_pledged',(before['alpha']>=.25)&(gap>.04))):
        use = admissible & subset
        yield dict(domain=label,n=int(use.sum()),loss_m=float(cost[use].sum()),
                   missing=int((use & ~new).sum()), changed=int((use & (change>1.e-8)).sum()))
    diff = lambda a:a[:,:,4:]-a[:,:,:-4]
    both = lambda x:x[:,:,4:]&x[:,:,:-4]
    use = both(admissible)
    v = np.where(both(new),np.minimum(.5,abs(diff(after['z'])-diff(Z))),.5)
    yield dict(domain='edge',n=int(use.sum()),loss_m=float(v[use].sum()),
               missing=int((use&~both(new)).sum()),changed=int((use & (abs(
                   diff(after['z'])-diff(before['z']))>1.e-8)).sum()))


def audit(old, state, mode, base, view, proof):
    frame = L.compose(K,state)
    use = (view['alpha']>1.e-6)&(frame.W>1.e-6)
    assert np.array_equal(view['alpha']>1.e-6,frame.W>1.e-6)
    err = [float(abs(a-b).max(initial=0)) for a,b in
           ((view['image'],frame.C),(view['alpha'],frame.W),(view['z'][use],frame.Z[use]))]
    assert max(err[:2])<=1.e-8 and err[2]<=1.e-7
    # Independent original-baseline comparison on full reread, with signed edge differences.
    p = base['alpha']>=.25
    edge = p[:,:,4:] & p[:,:,:-4]
    change = view['z']-base['z']
    x = float(abs(change[p]).max(initial=0))
    y = float(abs((change[:,:,4:]-change[:,:,:-4])[edge]).max(initial=0))
    ok = x<=.04 and y<=.02
    assert ok==proof['ok'] and (ok or mode not in model.PROTECTED)
    n = len(old['id'])
    if n < len(state['id']):
        assert L.physical({k:state[k][n:] for k in ('scale','quat','xyz')}).all()
        assert np.all(state['alpha'][n:]>=m.MIN)
        assert np.all(state['gray'][n:].astype(float)>=m.LOW)
        assert np.all(state['gray'][n:].astype(float)<=m.HIGH)
        assert np.all(view['visibility'][n:]*state['alpha'][n:,None]>=.03)
    return dict(point_m=x,edge_m=y,within=int(ok),error=max(err))


def score(data,out,dest):
    verify(data/'inputs',out)
    dest.mkdir(exist_ok=False)
    rows,metrics,decisions,geometry = [],[],[],[]
    for name in KEYS:
        photos, old = read_pair(data/'inputs'/(name+'.npz'))
        truth, targets, kind = readtruth(data/'truth'/(name+'.npz'))
        based = naive.render(K,old)
        common = None
        for mode in model.ARMS:
            path = out/(name+'_'+mode+'.npz')
            state = field.read(path)
            n = len(old['id'])
            with np.load(out/(name+'_'+mode+'_log.npz'),allow_pickle=False) as f:
                log = json.loads(f['trace'].tobytes())
            if common is None:
                common = log['anchors']
            assert log['anchors']==common
            view = naive.render(K,state)
            record = audit(old,state,mode,based,view,log['protection'])
            immutable = old
            if mode=='retint':
                assert len(state['id'])==n
                immutable = dict(old,gray=state['gray'].copy())
            result = assign.evaluate(K,immutable,state,targets)
            assert assign.flow(K,immutable,state,targets)==result['tp']
            pairs = {q:(j,t) for q,j,t in result.pop('pairs')}
            info = log['trace']
            assert result['added']==sum(t['reason']=='birth' for t in info)
            gain = float(((based['image']-photos)**2-(view['image']-photos)**2).sum())
            assert abs(log['gain']-gain)<1.e-7
            hashes = [a for a in model.ARMS if digest(out/(name+'_'+a+'.npz'))==digest(path)]
            row = dict(pair=name,kind=kind,method=mode,**result,**record,gain=gain,
                       anchors=len(common),identical='|'.join(hashes))
            for key in ('legal','split','formal_only'):
                row[key] = sum(i.get(key,0) for i in info)
            rows.append(row)
            for metric in losses(truth,based,view):
                metrics.append(dict(pair=name,method=mode,**metric))
            for t in info:
                decisions.append(dict(pair=name,method=mode,**{j:t.get(j,'') for j in
                    ('u','v','d','size','alpha','gray','reason','fit','min_visible','uid',
                     'legal','split','formal_only','feasible','margins')}))
            for i in range(n,len(state['id'])):
                pos = state['xyz'][i:i+1].astype(float)
                u,v = K.project(pos)[0]
                d = K.fx*K.base/pos[0,2]
                err = np.maximum(abs(targets[:,2]-d), np.hypot(targets[:,0]-u,targets[:,1]-v))
                geometry.append(dict(pair=name,method=mode,uid=int(state['id'][i]),u=u,v=v,d=d,
                     target=pairs.get(i-n,('',))[0],closest=float(err.min()) if err.size else None,
                     alpha=float(state['alpha'][i]),gray=float(state['gray'][i]),
                     support_left=float(view['visibility'][i,0]),support_right=float(view['visibility'][i,1]),
                     scales=state['scale'][i].tolist(),quat=state['quat'][i].tolist()))
    table(dest/'all.csv',rows)
    table(dest/'metrics.csv',metrics)
    table(dest/'decisions.csv',decisions)
    if geometry:
        table(dest/'geometry.csv',geometry)
    totals = {}
    for mode in model.ARMS:
        r = [a for a in rows if a['method']==mode]
        tab = {key:sum(a[key] for a in r) for key in
               ('nt','added','tp','fp','fn','legal','split','formal_only','within','gain')}
        tab['f1'] = 2*tab['tp']/(tab['nt']+tab['added'])
        tab['cases'] = len(r)
        tab['by_reason'] = dict(Counter(a['reason'] for a in decisions if a['method']==mode))
        tab['max_error'] = max(a['error'] for a in r)
        tab['max_change_mm'] = [1000*max(a[j] for a in r) for j in ('point_m','edge_m')]
        domains = {}
        for group in dict.fromkeys(a['domain'] for a in metrics):
            v = [a for a in metrics if a['domain']==group and a['method']==mode]
            q = {x:sum(a[x] for a in v) for x in ('loss_m','n','missing','changed')}
            q['mean_mm'] = q['loss_m']*1000/q['n'] if q['n'] else None
            domains[group] = q
        tab['metrics'] = domains
        totals[mode] = tab
        print(mode,tab['tp'],tab['fp'],tab['fn'],tab['within'],tab['split'],
              domains['point']['mean_mm'],domains['edge']['mean_mm'])
    write(dest/'totals.json',totals)


if __name__=='__main__':
    score(*map(Path,sys.argv[1:]))
