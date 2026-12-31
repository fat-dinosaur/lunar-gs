"""E080 pre-admission. Artificial fields only. No E078/E079 material or experiment entry point."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[2]/'05_算法代码/ellipsoid_gs'), str(HERE.parent/'R396')]
import birth80 as run
from birth80 import b, tile as t, naive, c, need, np
import equiv
import brute
import test79
import oracle


def rejects(fn):
    try:
        fn()
    except (ValueError,TypeError,OverflowError):
        return 1
    raise AssertionError('unsafe value not rejected')


def numeric():
    p = np.array([158124,158125,392851,493185,986369],dtype='i4')
    r = np.array([1604,13580,6706,13580,0],dtype='i4')
    prod = np.multiply(p,13581,dtype='i4')
    wide = t.encode(p,r,986370,13581)
    expected = np.asarray([int(x)*13581+int(y) for x,y in zip(p,r)],dtype='i8')
    late = prod.astype('i8')+r.astype('i8')
    latest = np.add(prod,r,dtype='i4').astype('i8')
    assert wide.dtype==np.int64 and np.array_equal(wide,expected)
    assert (late[1:]!=expected[1:]).all() and late[0]==wide[0] and latest[0]!=wide[0]
    assert prod[1]==-2147471671 and prod[2]==1040342135
    assert t.encode([2**63-2],[0],2**63-1,1)[0]==2**63-2
    count = sum(rejects(lambda: t.encode(*args)) for args in [
        ([-1],0,4,1),(4,0,4,1),(0,-1,4,1),(0,1,4,1),(1.,0,4,1),(True,0,4,1),
        (0,0,2**62,2),(0,0,0,4),(0,0,1,2**63),(np.array([2**64-1],dtype='u8'),0,4,1)])
    count += sum(rejects(lambda:t.flatten(*x,385,1281))
                 for x in [(2,0,0),(0,-1,0),(0,385,0),(1,0,1281),(True,0,0)])
    for keys in ([-1,4],[0,3],[1,4],[2,0,4],[0,0,4]):
        count += rejects(lambda:t.Index(None,np.ones(1),np.array(keys,'i8'),np.ones(len(keys)),
                          np.zeros(len(keys)),np.ones(2),None,np.ones(2,bool)))
    return dict(pixel=p.tolist(),rank=r.tolist(),wide=wide.tolist(),late=late.tolist(),
                latest=latest.tolist(),rejected=count,int_bits=np.dtype(int).itemsize*8,
                intp_bits=np.dtype(np.intp).itemsize*8)


def large():
    field,camera,q = oracle.fixture()
    ref = oracle.Oracle(field,camera)
    cam = dict(camera)
    cam['base'] = cam.pop('baseline_m')
    k = b.field.Rig(**cam)
    s = t.Streaming(k,field,lambda:None)
    s.settings(t.CAP,lambda:None)
    s.mask = np.ones(len(s.counts),bool)
    idx = s.active = s._index(s.mask)
    points = q['eye'],q['u'],q['v'],q['z']
    direct = np.array([ref.direct(*x) for x in zip(*points,q['alpha'],q['gray'])])
    expect = ref.query(*points)
    assert np.array_equal(np.searchsorted(s.depth,q['z'],side='right'),expect['rank'])
    errors = dict(image=float(np.max(abs(ref.image()-s.image))))
    for dt in (np.int32,np.int64):
        p = t.flatten(q['eye'].astype(dt),q['v'].astype(dt),q['u'].astype(dt),385,1281).astype(dt)
        for chunk in (1,48):
            tb = [s.query(p[i:i+chunk],q['z'][i:i+chunk]) for i in range(0,len(p),chunk)]
            T,B = [np.concatenate(a) for a in zip(*tb)]
            y = s.image.ravel()[p]+T*q['alpha']*(q['gray']-B)
            errors[dt.__name__+'_'+str(chunk)] = float(np.max(abs(
                np.array([y,T,B])-np.array([direct,expect['T'],expect['B']]))))
    # Emulate the narrow multiply explicitly, including when the platform default is 64 bits.
    late = np.multiply(p.astype('i4'),13581,dtype='i4').astype('i8')+expect['rank']
    slot = np.searchsorted(idx.key,late)
    seen = (idx.key[slot]//13581)==p
    bad_t = np.where(seen,idx.trans[slot],idx.end[p])
    bad_b = np.where(seen,idx.suffix[slot],0.)
    wrong = s.image.ravel()[p]+bad_t*q['alpha']*(q['gray']-bad_b)
    hot = int(np.flatnonzero((q['name']=='bright')&(q['z']==3))[0])
    assert abs(wrong[hot]-direct[hot])>.7
    rejected = sum(rejects(lambda:s.query(x,z)) for x,z in [([-1],1.),([986370],1.),
                    ([0],np.nan),([0],-1.),([0],np.inf)])
    # Force the same requests through the pixel-subdivision route.
    s.active = None
    s.lazy = True
    s.settings(int(s.counts.max()),lambda:None)
    T,B = s.query(p.astype('i4'),q['z'])
    errors['lazy'] = float(np.max(abs(np.array([T,B])-np.array([expect['T'],expect['B']]))))
    assert s.stats['fallback_queries']==1
    s.lazy = False
    s.active = idx
    # Real window construction, one row and 48 rows including both eyes and padding.
    for count in (1,48):
        ds = np.linspace(60,190,count)
        geom = b.one._geometry(k,562,123,ds,1.25)
        pix,g,x,back = t.windows(s,geom)
        assert pix.dtype==np.int64 and (pix[g==0]==0).all()
        mask = g>0
        e,v,u = np.unravel_index(pix[mask],s.image.shape)
        z = np.broadcast_to(geom['xyz'][:,2,None,None],pix.shape)[mask]
        truth = ref.query(e,u,v,z)
        errors['windows_'+str(count)] = max(float(np.max(abs(x[mask]-g[mask]*truth['T']))),
                                            float(np.max(abs(back[mask]-truth['B']))))
    assert max(errors.values())<=1.e-7
    return dict(gap=errors,hot_old=float(wrong[hot]),hot_new=float(direct[hot]),
                old_misses=int((abs(wrong-direct)>1.e-7).sum()),rejected=rejected,oracle=oracle.selfcheck())


def adapt(pool):
    # Only the address representation changed. Widen the oracle's carrier without any reduction.
    for seq in pool.values():
        for a in seq:
            if a is not None:
                old = a.pixel
                a.pixel = old.astype('i8')
                assert np.array_equal(old,a.pixel)


def small():
    results = {}
    for name,k,src,im,ok in equiv.scenes():
        x,a = equiv.run(b,k,src,im,ok)
        y,h = equiv.run(t,k,src,im,ok)
        adapt(a['pool'])
        equiv.same(a,h,name)
        ref = naive.render(k,src)
        gaps = []
        for key in b.ARMS:
            v = equiv.arm(k,src,x,a,key,ref)
            w = equiv.arm(k,src,y,h,key,ref)
            equiv.same(v,w,key)
            gaps.append(v['gap'])
        results[name] = [len(a['cells']),sum(a['legal']),max(gaps)]
        if name=='stack':
            equiv.same(equiv.collision(x,a),equiv.collision(y,h),'conflict')
            st,cells = t.prepare(k,im,src,ok)
            banks = {}
            ps,tint,z = t.propose_all(st,src,banks.__setitem__,lambda:None,cap=700,height=120)
            equiv.same((a['banks'],a['pool'],a['tint'],a['cells']),(banks,ps,tint,cells),'split')
            assert st.index.stats['fallback_queries'] and st.index.stats['max_resident']<=700
            results['forced'] = st.index.stats
            results['pipeline'] = pipeline(k,src,im,ok)
    assert results['empty'][0]==0 and results['stack'][1]+results['ends'][1]==2904
    return results


def pipeline(k,src,im,ok):
    cfg = dict(camera=vars(k),methods=list(b.ARMS))
    with TemporaryDirectory(dir=HERE) as tmp:
        root = Path(tmp)
        runpath = root/'E080/r399-lock'
        v = naive.render(k,src)
        for e,tag in enumerate(('view','right')):
            c.pack(root/f'base_{tag}.npz',**{k:v[k][e] for k in ('image','z','alpha')})
        with patch.object(run,'inputs',lambda *_:(cfg,k,im,ok,src)),patch.object(run,'CHOICE',root/'selection.json'),              patch.object(run,'RECORD',root/'candidates.json'),redirect_stdout(StringIO()):
            run.run('select',None,root,runpath)
            run.CHOICE.write_bytes((runpath/'selection.json').read_bytes())
            run.run('audit',None,root,runpath)
            assert rejects(lambda:run.run('select',None,root,runpath))
        record = c.load(runpath/'candidates.json')
        assert record['roles']['guard']['moves']==4 and len(record['roles'])==8
        for i,(a,d) in enumerate(((2.e-9,0.),(0.,1.01e-7),(np.nan,np.inf))):
            loc = root/f'fault{i}'
            loc.mkdir()
            ref = np.zeros((2,4,5))
            one,other = ref.copy(),ref.copy()
            one[0,1,1],other[1,2,3] = a,d
            assert rejects(lambda:run.diagnostic(loc,ref,one,other))
            log = c.load(loc/'diagnostic.json')
            assert log['A']['ok']==(i==1) and log['B']['ok']==(i==0)
            assert (loc/'mismatch.npz').is_file()
        return dict(faults=3,roles=8,files=len(record['files']))


def run_all():
    if not __debug__:
        raise RuntimeError('enable assertions')
    log = dict(numeric=numeric(),large=large(),small=small())
    with redirect_stdout(StringIO()) as out:
        t.private(brute.main,t=t,edge=t.private(brute.edge,t=t))()
    log['independent_canvas'] = json.loads(out.getvalue())
    with redirect_stdout(StringIO()) as out:
        t.private(test79.heavy,tile=t)()
    log['heavy'] = out.getvalue().strip()
    log.update(source=run.code(),resource=run.Limits()(),accepted=True)
    print(json.dumps(log,ensure_ascii=False,allow_nan=False,indent=1,sort_keys=True))


if __name__=='__main__':
    run_all()
