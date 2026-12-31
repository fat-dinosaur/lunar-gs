"""R389. Only tiny artificial fields, in an isolated directory removed on return."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'))
import birth78_run as app
from birth78_run import b, alg, naive, pack, load
import numpy as np

K = b.field.Rig(148,54,400.,400.,73.2,27.,.15)


def layers(records):
    rows = []
    for u,v,d,s,a,y in records:
        item = b.one._geometry(K,u,v,np.array([float(d)]),s)
        item.update(alpha=np.array([a],'f4'),gray=np.array([y],'f4'))
        rows.append(item)
    f = {key:np.concatenate([x[key] for x in rows]) for key in rows[0]}
    n = len(records)
    f.update(id=np.arange(3,3+n*4,4,dtype='i8'),parent=np.full(n,-1,'i8'),born=np.zeros(n,'i8'))
    return f


def split(f,n):
    return {k:v[:n].copy() for k,v in f.items()}


def old_test():
    # Two old kernels at equal depth. The first is dark, the second changes by +.25.
    src = layers([(94,22,60,2,.5,1.),(94,22,60,2,.5,.25)])
    actual = split(src,2)
    actual['gray'][1] += .25
    im = naive.render(K,actual)['image']
    s,_ = b.prepare(K,im,src,np.ones(im.shape,bool))
    s.anchors = [(94,22)]
    winner = b.retint(s,src)[0]
    assert winner['id']==7 and winner['gray']==.5 and winner['reason']=='pass'
    p = 22*K.width+94
    x = s.index.key
    j = np.searchsorted(x,p*3+1)
    assert np.isclose(s.index.trans[j],.5) and np.isclose(s.index.query(p,1.)[0],.25)
    np.testing.assert_allclose(s.residual[0,22,94],.0625,atol=1.e-10)
    return winner['gain']


def collision(src):
    obs = naive.render(K,src)['image']
    s,_ = b.prepare(K,obs,src,np.ones_like(obs,bool))
    atoms = []
    for d,center in ((63.,100),(65.,101),(65.,100)):
        row = b.one._geometry(K,center,25,np.array([d]),2.)
        p,g,x,back = b.cache.windows(s.index,row)
        hit = g>0
        r = {key:v[0] for key,v in row.items()}
        r.update(alpha=.75,gray=.875)
        atoms.append(alg.Atom(r,p[hit],.75*x[hit]*(.875-back[hit]),g[hit]*.75,{}))
    def draw(items):
        return naive.render(K,alg.append(src,items,step=121))['image']
    ref = draw(atoms)
    diff = float(abs(ref-b.prediction(s,atoms)).max())
    assert diff<1.e-10
    pixels,_,indices,remove = alg.changes(atoms)
    for i,q in enumerate(indices):
        delta = ref-draw(atoms[:i]+atoms[i+1:])
        estimate = np.zeros_like(delta)
        estimate.ravel()[pixels[q]] = remove[i]
        np.testing.assert_allclose(delta,estimate,atol=1.e-10)
    return diff


def pipeline(src,full):
    im = naive.render(K,full)['image']
    ok = np.ones_like(im,bool)
    cfg = dict(camera=vars(K),methods=list(b.ARMS))
    def fake(photo,old):
        return cfg,K,im,ok,src
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        ref = naive.render(K,src)
        for eye,tag in enumerate(('view','right')):
            pack(root/f'base_{tag}.npz',**{k:ref[k][eye] for k in ('image','alpha','z')})
        folder = root/'new'
        with patch.object(app,'inputs',fake),patch.object(app,'HOME',folder):
            app.select(None,root,folder)
            app.audit(None,root,folder)
        doc = load(folder/'candidates.json')
        assert set(doc['roles'])==set(b.ARMS) and doc['roles']['guard']['moves']>0
        bank = app.arrays(folder/'bank/000.npz')
        s,_ = b.prepare(K,im,src,ok)
        # Direct stereo canvas SSE comparison across the entire bank of the first anchor.
        d = s.residual[:,::2]
        max_gap = 0.
        for j,(gain,a,y) in enumerate(bank['joint']):
            row = {k:bank[k][j] for k in b.field.KEYS[:3]}
            row.update(alpha=a,gray=y)
            q = alg.append(src,[alg.Atom(row,None,None,None,{})],step=121)
            raw = naive.render(K,q)['image']
            true = (d*d).sum()-((im[:,::2]-raw[:,::2])**2).sum()
            max_gap = max(max_gap,float(abs(true-gain)))
        assert max_gap<1.e-7
        a = b.nominate(s,0,bank,'ncc')
        assert a is not None and a.info['nomination']==bank['ncc'].max()
        far = abs(bank['ds']-a.info['d'])>1
        assert a.info['far']==max(0.,bank['joint'][far,0].max())
        # Identical attempts can both pass in isolation yet cannot each earn the same residual.
        main = b.nominate(s,0,bank,'joint')
        other = alg.Atom(main.row,main.pixel,main.delta,main.opacity,dict(main.info,anchor=1))
        s.residual.fill(0.)
        s.residual.ravel()[main.pixel] = main.delta
        chosen,log = b.choose(s,[main,other],'guard')
        assert len(chosen)==1 and log[1]['reason']=='conflict' and log[1]['recheck']
        assert len(b.choose(s,[main,other],'joint')[0])==2
        reject = alg.Atom(main.row,main.pixel,main.delta,main.opacity,
                          dict(main.info,far=.95*main.info['gain']))
        assert b.choose(s,[reject],'ncc')[1][0]['reason']=='rival'
        assert len(b.choose(s,[reject],'ncc_raw')[0])==1
        empty,_ = b.prepare(K,im,src,np.zeros_like(ok))
        assert empty.anchors==[]
        return dict(candidates=len(bank['ds']),worst=max_gap,
                    moves={k:v['moves'] for k,v in doc['roles'].items()})


if __name__=='__main__':
    naive.selftest()
    f = layers([(102,24,65,2,.45,.2),(92,37,62,2,.5,.7),(89,8,60,1.25,.8,.6),
                (100,25,63,2,.85,.95),(82,35,58,2,.8,.9)])
    base = split(f,3)
    print('same-depth retint',old_test(),'overlap',collision(base))
    print('pipeline',pipeline(base,f))
