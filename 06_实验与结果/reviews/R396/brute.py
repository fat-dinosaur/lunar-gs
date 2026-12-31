"""R396. In-memory synthetic rerenders, independent of the insertion equations."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'R389'), str(HERE.parents[2] / '05_算法代码' / 'ellipsoid_gs')]
import naive
import birth78 as b
import tile79 as t


def render(k, f):
    return naive.render(k, f)['image']


def fixture():
    k = b.field.Rig(109, 41, 128., 120., 54., 20., .75)
    # u, v, disparity, three projected scale factors, rotation, alpha, gray, id
    rows = np.array([
        [53, 8, 48, 1.7, 1.1, .7, .3, .68, .18, 87],
        [86, 8, 64, 2.0, 1.7, .6, .1, .79, .82, 51],
        [86, 8, 64, .9, 1.2, .7, -.4, .83, .38, 10],
        [69, 22, 53, 2.2, 1.9, 1, .2, .59, .16, 34],
        [90, 24, 79, 1.3, 2., .9, .5, .48, .27, 63],
        [99, 36, 70, 2., 1.4, .8, -.7, .21, .38, 5],
        [49, 34, 49, 2., .9, .9, .14, .38, .4, 8],
    ])
    n = len(rows)
    z = k.fx*k.base/rows[:, 2]
    xy = (rows[:, :2]-[k.cx, k.cy])*z[:, None]/[k.fx, k.fy]
    q = np.zeros((n, 4))
    q[:, 0], q[:, 3] = np.cos(rows[:, 6]), np.sin(rows[:, 6])
    src = dict(xyz=np.c_[xy, z].astype('f4'), scale=(rows[:, 3:6]*z[:, None]/k.fx).astype('f4'),
               quat=q.astype('f4'), alpha=rows[:, 7].astype('f4'), gray=rows[:, 8].astype('f4'),
               id=rows[:, 9].astype('i8'), parent=np.full(n, -1), born=np.zeros(n, 'i8'))
    target = {a: x.copy() for a, x in src.items()}
    target['gray'][:2] = [.87, .09]
    # Separate inserted peaks. None of these numbers are passed to the search.
    for u, v, d, a, c in [(68, 22, 57.5, .74, .92), (91, 24, 74.5, .88, .77),
                          (99, 36, 70., .81, .84)]:
        geom = b.one._geometry(k, u, v, np.array([d]), 1.25)
        target = add(target, dict(**{key: x[0] for key, x in geom.items()}, alpha=a, gray=c))
    images = render(k, target)
    e, y, x = np.indices(images.shape)
    valid = ((31*e+23*y+13*x+7) % 113 != 0) & (y != 0)
    images[~valid] = np.nan
    return k, src, images, valid


def add(src, row):
    item = dict(row, id=int(src['id'].max())+1, parent=-1, born=121)
    return {a: np.concatenate([x, np.array([item[a]], dtype=x.dtype)]) for a, x in src.items()}


def close(x, y, atol=1e-10):
    error = float(np.max(np.abs(np.asarray(x)-y)))
    if not error <= atol:
        raise AssertionError((error, atol))
    return error


def check_batch(k, s, src, atoms, target, valid):
    # Materialize the field in commit order. Deletion preserves the remaining ids.
    field = src
    for a in atoms:
        field = add(field, a.row)
    joint = render(k, field)
    error = close(joint, b.prediction(s, atoms))
    gate = b.alg._check(s, atoms)
    p, _, q, effects = b.alg.changes(atoms)
    gains = []
    for i, (_, stats) in enumerate(gate):
        trimmed = {a: np.delete(x, len(src['id'])+i, axis=0) for a, x in field.items()}
        minus = render(k, trimmed)
        delta = np.zeros_like(joint)
        delta.ravel()[p[q[i]]] = effects[i]
        diff = np.where(valid, (minus-target)**2-(joint-target)**2, 0.)
        group = [float(eye[r::2].sum()) for eye in diff for r in [0, 1]]
        error = max(error, close(joint-minus, delta), close(group, stats['gain']))
        gains.append(group)
    return error, np.array(gains)


def edge():
    # Set the exact projected variance to ~1 at the principal point, q=16 at +4 px.
    out = []
    for fac in [1.-1e-10, 1., 1.+1e-10]:
        k = b.field.Rig(73, 15, 128.*np.sqrt(.7)*fac, 116., 60., 6., 1.)
        f = dict(xyz=np.array([[0., 0., 2.]], 'f4'), scale=np.full((1, 3), 1/64, 'f4'),
                 quat=np.array([[1., 0., 0., 0.]], 'f4'), alpha=np.array([.8], 'f4'),
                 gray=np.array([.7], 'f4'), id=np.array([9]), parent=np.array([-1]), born=np.array([0]))
        img = render(k, f)
        s, _ = t.prepare(k, img, f, np.ones_like(img, bool))
        val = [float(x[0, 6, 64]) for x in (img, s.index.image)]
        out.append(val)
        if fac != 1.:
            close(*val)
            assert (val[0] > 0) == (fac > 1.)
    return out


def main():
    k, src, photos, valid = fixture()
    s, _ = t.prepare(k, photos, src, valid)
    base = render(k, src)
    out = dict(anchors=s.anchors, old_error=close(base, s.index.image), masked=int((~valid).sum()))
    banks = {}
    pool, tint, details = t.propose_all(s, src, banks.__setitem__, lambda: None, height=4)
    assert len(banks) == len(s.anchors) >= 2
    mask = valid.copy()
    mask[:, 1::2] = False
    sse = lambda img: float(np.sum((img[mask]-photos[mask])**2))
    loss = sse(base)
    n = 0
    err = {'joint': 0., 'color': 0.}
    for j, bank in banks.items():
        for dt in (np.float32, np.float64):
            d = dt(k.fx*k.base)/bank['xyz'][:, 2].astype(dt)
            assert np.all((d >= 48.) & (d <= 396.))
            assert np.all(abs(d-bank['ds']) < 1e-4)
        for i in range(len(bank['ds'])):
            n += 1
            row = {a: bank[a][i] for a in ['xyz', 'scale', 'quat']}
            for mode in err:
                gain, a, c = bank[mode][i]
                candidate = add(src, dict(row, alpha=a, gray=c))
                actual = loss-sse(render(k, candidate))
                err[mode] = max(err[mode], close(actual, gain))
    assert n >= 200 and n == sum(details['legal'])
    out.update(count=n, gain_error=err)
    retints = []
    visibility = naive.render(k, src)['visibility']
    for i in [0, 1]:
        uid = int(src['id'][i])
        j = next(j for j, a in enumerate(tint) if a.get('id') == uid)
        assert (np.all(visibility[i] == 1.) if i == 0 else np.all(visibility[i] < 1.))
        def recolor(c):
            gray = src['gray'].copy()
            gray[i] = c
            return render(k, dict(src, gray=gray))
        black = recolor(0.)
        w = (recolor(1.)-black)[mask]
        c = np.float32(np.clip(w @ (photos-black)[mask]/(w @ w), .0002, .9998))
        close(c, tint[j]['gray'], float(np.spacing(c)))
        actual = loss-sse(recolor(tint[j]['gray']))
        retints.append(dict(id=uid, visibility=visibility[i].tolist(), gray=float(c),
                            gain=actual, error=close(actual, tint[j]['gain'])))
    out['retint'] = retints
    for mode in ('guard', 'joint'):
        atoms, _ = b.choose(s, pool['joint'], mode)
        assert len(atoms) >= 2
        e, g = check_batch(k, s, src, atoms, photos, valid)
        out[mode] = dict(inserted=len(atoms), max_error=e, min_gain=float(g.min()))
        if mode == 'guard':
            first = atoms[0]
    copies = [b.alg.Atom(first.row, first.pixel, first.delta, first.opacity, dict(first.info, anchor=j))
              for j in range(2)]
    kept, log = b.choose(s, copies, 'guard')
    assert len(kept) == 1 and log[1]['reason'] == 'conflict'
    e, g = check_batch(k, s, src, copies, photos, valid)
    assert np.all(g < 0)
    out['conflict'] = dict(removed=len(copies)-len(kept), failed=log[1]['failed'],
                           max_error=e, duplicate_gain=g.tolist())
    empty, _ = t.prepare(k, np.full_like(photos, np.nan), src, np.zeros_like(valid))
    assert not empty.anchors
    out['boundary'] = edge()
    print(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2, default=int))


if __name__ == '__main__':
    main()
