"""R394 paired rays with an interior forbidden gap. Synthetic only."""
from pathlib import Path
import sys
import json
import tempfile
import numpy as np
HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]/'05_算法代码/ellipsoid_gs'
sys.path[:0] = [str(CODE),str(HERE.parent/'R389')]
import permit81 as m
import permit81_layers as L
import naive
import field


def write(path,obj):
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(obj,f,sort_keys=True,indent=1,allow_nan=False,ensure_ascii=False)
        f.write('\n')


def reload(path, scene):
    with path.open('xb') as f:
        np.savez(f,**scene)
    disk = field.read(path)
    for key in field.KEYS:
        assert scene[key].dtype==disk[key].dtype and scene[key].tobytes()==disk[key].tobytes()
    return disk


def independent(k, old, scene, frame):
    other = naive.render(k, scene)
    err = max(float(np.max(abs(a-b))) for a,b in
              zip([frame.C,frame.W,frame.Z],[other['image'],other['alpha'],other['z']]))
    assert err < 1.e-8
    eig = np.linalg.eigvalsh(field.covariance(scene['quat'].astype(float),
                                             scene['scale'].astype(float)))
    assert eig.min()>0
    return err, other


def run(dest):
    k = field.Rig(160,56,180.,180.,79.5,27.5,.36)
    old = dict(L.geo(k,110,24,[60.],28.),alpha=np.array([.25],'f4'),gray=np.array([.35],'f4'),
               id=np.array([0]),parent=np.array([-1]),born=np.array([0]))
    geom = L.geo(k,108,24,[64.,80.],2.9)
    target = L.append(L.append(old,L.row(geom,0,.78,.94)),L.row(geom,1,.9,.98))
    photo = naive.render(k,target)['image']
    base = L.compose(k,old)
    active = np.zeros_like(base.C,bool)
    active[0,24,[108,112]] = True
    active[1,24,[44,48]] = True
    rule = m.Rule.make(base,active,.0645,.0198)
    r = photo-base.C
    report = {}
    for i, slot in enumerate(L.sweep(k,old,geom)):
        coeff = rule.coefficients(base,slot.pixel,slot.dw,slot.dm)
        parts = m.intervals(coeff,0.,m.CAP)
        args = (r.ravel()[slot.pixel], slot.x, slot.back)
        values = {}
        for name,limits in (('joint',[(0.,m.CAP)]),('permit',parts),('prefix',m.prefix(coeff))):
            opt = m.stored(*args,limits)
            if opt is None:
                values[name] = None
                continue
            a,c,gain = opt
            scene = L.append(old,L.row(geom,i,a,c))
            disk = reload(dest/f'{name}{i}.npz',scene)
            frame = L.compose(k,disk)
            err, full = independent(k,old,disk,frame)
            ok = rule.check(frame)
            measured = float(np.sum(r*r)-np.sum((photo-full['image'])**2))
            assert abs(measured-gain)<1e-8
            if name!='joint':
                assert ok['ok']
            values[name] = dict(a=a,c=c,gain=measured,geometry=ok,reload_error=err,
                                visibility=full['visibility'][-1].tolist())
        probes = {}
        for a in [.475,.78,.95]:
            scene = L.append(old,L.row(geom,i,a,.94))
            probes[str(a)] = rule.check(L.compose(k,scene))
        report['AB'[i]] = dict(parts=parts, probes=probes, values=values)
    for mode in ('joint','prefix','permit'):
        which = max('AB',key=lambda t:(report[t]['values'][mode] or {'gain':0})['gain'])
        report[mode] = dict(name=which, result=report[which]['values'][mode])
    report['post'] = report[report['joint']['name']]['values']['permit']
    return report


if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        result = run(Path(folder))
    print(json.dumps(result,ensure_ascii=False))
    if len(sys.argv)>1:
        write(Path(sys.argv[1]),result)
