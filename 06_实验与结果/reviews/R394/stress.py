"""D28 boundary tests, cumulative budgets and a synthetic camera-scale proxy."""
from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from hard import L, m, naive, reload, write, independent, HERE, field
from predict import K, model, peak


def boundary():
    p = np.array([158124,158125,493184,493185,986369],dtype=np.int32)
    vals = L.safe.encode(p,np.int32(13580),986370,13581)
    assert vals.dtype==np.int64 and list(vals)==[int(x)*13581+13580 for x in p]
    r = p//1281
    assert np.array_equal(p,L.safe.flatten(r//385,r%385,p%1281,385,1281))
    try:
        L.safe.encode(np.array([0]),0,2**61,17)
        raise AssertionError('missed overflow')
    except OverflowError:
        pass
    bad = L.geo(K,110,24,[64.],2.)
    bad['scale'][0,0] = 1.e-10
    assert not L.physical(bad).any()
    # End-point outside footprint, but +4 edge crosses it from the left.
    base = np.ones((2,2,8))
    def frame(z):
        return L.Frame(0*base,base,z,z)
    rule = m.Rule.make(frame(base),base>0,.04,.02)
    once = base.copy()
    once[0,0,5] += .015
    coeff = rule.coefficients(frame(once),np.array([5]),np.array([0.]),np.array([.015]))
    domain = m.intervals(coeff,0.,.95)
    assert len(domain)==1 and abs(domain[0][1]-1/3)<1e-12
    assert rule.check(frame(once))['ok'] and not rule.check(frame(2*once-base))['ok']
    return vals.tolist()


def proxy():
    k = field.Rig(1281,385,1240.,1230.,640.,192.,.72)
    rng = np.random.default_rng(394)
    n = 13580
    ds = rng.uniform(48,396,n)
    uv = rng.uniform([40.,4.],[1276.,381.],(n,2))
    ds[:3] = 160.
    uv[:3] = [672,227]
    xyz = k.inverse(uv,ds)
    quat = rng.normal(size=(n,4))
    quat /= np.linalg.norm(quat,axis=1)[:,None]
    old = dict(xyz=xyz.astype('f4'),scale=(rng.uniform(.65,1.95,(n,3))*xyz[:,2:]/k.fx).astype('f4'),
               quat=quat.astype('f4'),alpha=rng.uniform(.1,.65,n).astype('f4'),
               gray=rng.uniform(.03,.85,n).astype('f4'),id=rng.permutation(n).astype('i8'),
               parent=np.full(n,-1,'i8'),born=np.zeros(n,'i8'))
    scene = old
    for u,v,d in ((936,342,282),(1123,141,122)):
        scene = L.append(scene,L.row(L.geo(k,u,v,[d],2.),0,.87,.95))
    obs = naive.render(k,scene)['image']
    start = perf_counter()
    out,log = model.insert(k,obs,old,limits=(48.,396.),budget=2)
    seconds = perf_counter()-start
    with TemporaryDirectory(dir=HERE) as tmp:
        disk = reload(Path(tmp)/'out.npz',out)
        z = L.compose(k,disk)
        err, _ = independent(k,old,disk,z)
    assert len(log['anchors'])==2 and log['protection']['ok']
    # At a late pixel with tied old layers, probe a fixed single insertion directly,
    # even if the blind protection prevents every such update.
    geom = L.geo(k,672,227,[160.],1.25)
    q, = L.sweep(k,old,geom)
    before = naive.render(k,old)
    physical = L.append(old,L.row(geom,0,.5,.5))
    after = naive.render(k,physical)
    errors = {}
    for name,a in (('image',q.x*(.5-q.back)),('alpha',q.dw),
                   ('moment',q.dm)):
        change = np.zeros_like(obs)
        change.ravel()[q.pixel] = .5*a
        if name=='moment':
            x,y = (v['alpha']*v['z'] for v in (before,after))
            keep = (before['alpha']>1.e-6)&(after['alpha']>1.e-6)
        else:
            x,y = before[name],after[name]
            keep = np.ones_like(obs,bool)
        errors[name] = float(abs((y-x-change)[keep]).max())
        assert errors[name] < 1.e-8
    assert peak()<1.3*2**30
    return dict(artificial=True, seconds=seconds, final_error=err, peak=peak(), direct=errors,
                n=n,legal=sum(t['legal'] for t in log['trace']),added=len(out['id'])-n,
                reasons=[t['reason'] for t in log['trace']])


if __name__=='__main__':
    record = dict(encoded=boundary(), proxy=proxy())
    print(record)
    if len(sys.argv)>1:
        write(Path(sys.argv[1]),record)
