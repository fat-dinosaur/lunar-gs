"""Independent geometry and identity checks. Never opens photos or evaluation data."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import CAMERA, HERE, POLAR, require, verify
import numpy as np
from field import anchor, demo, sample, validate
from plate import basis, projected


def geometry():
    # Reference orientation from the axis-angle formula, independent of wxyz expansion.
    q = np.arange(1., 5.)/np.sqrt(30)
    x, y, z = a = q[1:]/np.linalg.norm(q[1:])
    c = 2*q[0]**2-1
    r = c*np.eye(3)+(1-c)*np.outer(a, a)+np.sqrt(1-c*c)*np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    mean = np.array([.32, -.12, 3.5])
    scale = np.array([.09, .035, .16])
    p, axes, radii, angle = projected(dict(q=q, p=mean, s=scale), np.zeros(3))
    b = basis()
    np.testing.assert_allclose(p, 1000*b@mean, atol=1e-10)
    np.testing.assert_allclose(axes, (1000*b@r*scale)[:2], atol=1e-10)
    co, si = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    u = np.array([[co, -si], [si, co]])*radii
    np.testing.assert_allclose(u@u.T, axes@axes.T, atol=1e-9)
    # The tangent-ray discriminant vanishes along the apparent contour.
    k = CAMERA
    inv = np.linalg.inv([[k['fx'], 0, k['cx']], [0, k['fy'], k['cy']], [0, 0, 1]])
    w = (r/scale**2)@r.T
    expect = [[829.689170, 120.347752, 6057.036402, 3000.048229, 5396.488232, 93.514361, 52.044106],
              [650.991740, 120.347752, 6101.719410, 3114.335538, 5396.488232, 94.251461, 51.135797]]
    for t, baseline in enumerate((0, k['baseline'])):
        v = mean-[baseline, 0, 0]
        d = inv.T@(np.outer(w@v, w@v)-(v@w@v-1)*w)@inv
        h = -np.linalg.solve(d[:2, :2], d[:2, 2])
        shape = -(d[2, 2]+d[2, :2]@h)*np.linalg.inv(d[:2, :2])
        values, vectors = np.linalg.eigh(shape)
        out = np.r_[h, shape[np.triu_indices(2)], np.sqrt(values[::-1])]
        np.testing.assert_allclose(out, expect[t], atol=2e-6, rtol=0)
        theta = np.arange(4096)*2*np.pi/4096
        xy = h[:, None]+(vectors*np.sqrt(values))@[np.cos(theta), np.sin(theta)]
        rays = inv@np.vstack([xy, np.ones_like(theta)])
        near = rays*((v@w@rays)/np.sum(rays*(w@rays), axis=0))-v[:, None]
        err = np.max(abs(np.sum(near*(w@near), axis=0)-1))
        require(err < 1e-9, 'tangency error')
        print(('left', 'right')[t], 'max unit-ellipsoid residual', err)


def schema():
    for key, bad in [('id', 1), ('scale', 0.), ('quat', .33), ('xyz', np.nan),
                     ('gray', -.1), ('alpha', 1.1), ('parent', -2)]:
        f = demo(0)
        f[key][0] = bad
        try:
            validate(f)
        except ValueError:
            continue
        raise ValueError('accepted invalid '+key)
    f = demo(0)
    f['xyz'][:] = [0, 0, -1]
    require(f['id'][anchor(f, CAMERA)] == 0, 'fallback and tie')
    f['id'] += 2**53
    one = sample(f, f['xyz'][0])
    two = sample({k: v[::-1] for k, v in f.items()}, f['xyz'][0])
    for x, y in zip(one, two):
        np.testing.assert_array_equal(x, y)
    print('schema, tie and ID ordering passed')


def real(folder, receipt):
    verify(folder, receipt)
    summary = json.loads((HERE/'summary.json').read_text(encoding='utf-8'))
    previous, k = set(), CAMERA
    for i, name in enumerate(POLAR):
        with np.load(folder/(name+'.npz'), allow_pickle=False) as f:
            xyz, ids, parent, born = f['xyz'].astype(float), f['id'], f['parent'], f['born']
        current = set(ids.tolist())
        s = summary['frames'][i]
        require(len(current) == s['n'] == len(ids), 'count')
        if previous:
            require((len(current-previous), len(previous-current)) == (s['added'], s['removed']), 'ID sets')
        previous = current
        if not i:
            require(np.min(xyz[:, 2]) > 0, 'initial camera depth')
            u, v = xyz[:, :2].T/xyz[:, 2]*np.array([[k['fx']], [k['fy']]])
            dist = np.hypot(u+k['cx']-640, v+k['cy']-192)
            index = min(range(len(ids)), key=lambda j: (dist[j], ids[j]))
            require(str(ids[index]) == summary['focus'] == '22721', 'initial focus')
            origin = xyz[index]
        near = np.argsort(np.linalg.norm(xyz-origin, axis=1))[:88]
        if i:
            children = np.flatnonzero(parent == 22721)
            require(22721 not in current and set(ids[children]) == {47897, 47898}
                    and set(born[children]) == {40} and set(children) <= set(near), 'family')
            pts = xyz[children]
            def gap(x):
                return np.linalg.norm(x[1]-x[0])
            distances = [gap(pts)*1000, gap(pts[:, 2])*1000]
            for base in (0, k['baseline']):
                distances.append(gap((pts[:, :2]-[base, 0])/pts[:, 2:]*[k['fx'], k['fy']]))
            target = [[7.91, 3.81, 3.31, 3.29], [31.64, 30.70, 3.65, 3.79]][i-1]
            np.testing.assert_allclose(distances, target, atol=.005, rtol=0)
            print(name, '3D mm, abs delta Z mm, left px, right px', np.round(distances, 4))
    print('verified E062 files, counts, anchor and direct children')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--polar', type=Path)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    require(bool(args.polar) == bool(args.receipt), 'supply --polar with --receipt')
    geometry()
    schema()
    if args.polar:
        real(args.polar, args.receipt)
