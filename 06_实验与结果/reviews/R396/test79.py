"""R396 additional synthetic budget, query subdivision and pipeline checks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import birth79 as run
from birth79 import b, tile, naive, pack, load, field, need
import numpy as np
import equiv


def forced():
    name,k,src,im,ok = next(equiv.scenes())
    _, ref = equiv.run(b, k, src, im, ok)
    s, cells = tile.prepare(k,im,src,ok)
    banks = {}
    p, old, z = tile.propose_all(s,src,banks.__setitem__,lambda: None,cap=700,height=120)
    equiv.same((ref['banks'], ref['pool'], ref['tint'], ref['cells']),
               (banks, p, old, cells), 'split')
    assert s.index.stats['fallback_queries'] > 0 and s.index.stats['max_resident'] <= 700
    assert s.index.events == len(b.prepare(k,im,src,ok)[0].index.key)-1
    print('split', s.index.events, len(z['tiles']), s.index.stats)
    return k,src,im,ok


def pipeline(k,src,im,ok):
    # Fake only the inputs and paths. All real checks below the boundary execute.
    cfg = dict(camera=vars(k), methods=list(b.ARMS), code={})
    def fake(*args):
        return cfg,k,im,ok,src
    with TemporaryDirectory(dir=HERE) as tmp:
        parent = Path(tmp)
        out = parent/'E079'/'r396-lock'
        view = naive.render(k,src)
        for eye, label in enumerate(('view','right')):
            pack(parent/('base_'+label+'.npz'),
                 **{x:view[x][eye] for x in ('image','alpha','z')})
        choice = parent/'selection.json'
        with patch.object(run,'inputs',fake), patch.object(run,'CHOICE',choice), \
                patch.object(run,'RECORD',parent/'candidates.json'):
            run.run('select',None,parent,out)
            choice.write_bytes((out/'selection.json').read_bytes())
            run.run('audit',None,parent,out)
            doc = load(out/'candidates.json')
            assert doc['roles']['guard']['moves'] == 4 and len(doc['roles'])==8
            assert doc['opportunities']['legal']==810 and doc['status']=='cpu_verified'
            assert all(q['naive_error']<=1e-7 for q in doc['roles'].values())
            try:
                run.run('select',None,parent,out)
            except ValueError:
                pass
            else:
                raise AssertionError('reopened')
            print('pipeline', len(doc['files']), doc['parent_error'])


def heavy():
    # Every old splat covers both canvases. Old colour zero, opacity not zero.
    k = field.Rig(400,100,400.,400.,199.5,49.5,.2)
    n = 410
    f = dict(xyz=np.tile(np.array([0.,0.,1.],'f4'),(n,1)),
             scale=np.full((n,3),.2,'f4'),quat=np.tile(np.array([1,0,0,0],'f4'),(n,1)),
             alpha=np.full(n,.001,'f4'),gray=np.zeros(n,'f4'),id=np.arange(n)[::-1].copy(),
             parent=np.full(n,-1,'i8'),born=np.zeros(n,'i8'))
    # The far-right edge of the right image projects 279.5 px from its mean.
    # Increase the margin along x to ensure every border pixel is supported.
    f['scale'][:,0] = .21
    extra = equiv.layers(k, [(120,12,68,2,.8,.9,410),(241,53,84,2,.6,.85,411),
                             (377,85,101,1.25,.7,.8,412)])
    whole = {j:np.concatenate((f[j],extra[j])) for j in field.KEYS}
    obs = naive.render(k,whole)['image']
    s,cells = tile.prepare(k,obs,f,np.ones_like(obs,bool))
    assert s.index.events==2*n*k.width*k.height==32_800_000
    assert len(cells)==3
    pool,_,z = tile.propose_all(s,f,lambda j,y:None,lambda:None)
    assert s.index.stats['max_resident'] <= b.MAX_EVENTS
    assert len(s.index.batches)>=2
    chosen,_ = b.choose(s,pool['joint'],'joint')
    q = b.alg.append(f,chosen,step=121)
    err = float(abs(b.prediction(s,chosen)-naive.render(k,q)['image']).max())
    assert len(chosen)==3 and err<=1e-7
    print('heavy',s.index.events, len(z['tiles']), s.index.stats, sum(z['legal']),err)


if __name__=='__main__':
    run.code()
    need(run.prior.config()['code']==load(run.c.REC/'E078/candidates.json')['code'],'config')
    pipeline(*forced())
    heavy()
    print('single process',run.Limits()())
