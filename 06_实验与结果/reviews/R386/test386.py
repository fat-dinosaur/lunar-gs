"""Independent numerical checkpoints. No challenge inputs read."""
import sys
import unittest
from pathlib import Path
import numpy as np
from common import CAM as c, BOUNDS, alg, one, cache, field, save
from checks import naive, assign


def sample(cam, rng, n, ties=False):
    d = rng.uniform(49, 85, n)
    if ties:
        d[:3] = 64.
    u = rng.uniform(72, cam.width-3, n)
    v = rng.uniform(1, cam.height-2, n)
    if ties:
        u[:3], v[:3] = (113, 111, 112), (28, 28, 27)
    xyz = cam.inverse(np.stack([u, v], 1), d)
    shape = xyz[:, 2, None]/cam.fx*rng.uniform(.6, 2., (n, 3))
    quat = rng.normal(size=(n, 4))
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    out = dict(xyz=xyz.astype('f4'), scale=shape.astype('f4'), quat=quat.astype('f4'),
               alpha=rng.uniform(.08, .95, n).astype('f4'),
               gray=rng.uniform(.05, .95, n).astype('f4'),
               id=rng.permutation(n).astype('i8'), parent=np.full(n, -1, 'i8'),
               born=np.zeros(n, dtype='i8'))
    field.validate(out)
    return out


def atom(index, u, v, d, size, a, gray):
    geo = one._geometry(index.cam, u, v, np.array([d]), size)
    p, g, x, b = cache.windows(index, geo)
    ok = g > 0
    a, gray = float(np.float32(a)), float(np.float32(gray))
    row = {k: y[0] for k, y in geo.items()}
    row.update(alpha=a, gray=gray)
    return alg.Atom(row, p[ok], a*x[ok]*(gray-b[ok]), g[ok]*a, {})


def scatter(index, atoms):
    p, joint, idx, d = alg.changes(atoms)
    result = index.image.copy()
    result.ravel()[p] += joint
    return result, p, idx, d


CHECKS = {}


class Test(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(386)
        self.old = sample(c, self.rng, 37, True)
        self.index = cache.build(c, self.old)
        self.stamps = [atom(self.index, 112+i, 28, d, 2., .7, b)
                       for i, (d, b) in enumerate(((64., .1), (64., .9), (83., .6),
                                                   (53., .7), (48., .02)))]

    def test_gains(self):
        base = naive.render(c, self.old)
        target = self.rng.random(base.shape)
        maxerr = float(np.max(abs(self.index.image-base)))
        maxgain = 0.
        for group in [[x] for x in self.stamps]+[self.stamps[:2], self.stamps]:
            scene = alg.append(self.old, group)
            pred, p, idx, d = scatter(self.index, group)
            maxerr = max(maxerr, float(abs(pred-naive.render(c, scene)).max()))
            for j in range(len(group)):
                without = alg.append(self.old, group[:j]+group[j+1:])
                minus = pred.copy()
                minus.ravel()[p[idx[j]]] -= d[j]
                maxerr = max(maxerr, float(abs(minus-naive.render(c, without)).max()))
            addition = {k: v[len(self.old[k]):] for k, v in scene.items()}
            gain = naive.verify_gain(c, self.old, addition, target)
            test = ((target-base)**2-(target-pred)**2).reshape(2, 32, 2, -1).sum((1, 3))
            maxgain = max(maxgain, float(abs(test-gain).max()))
        CHECKS.update(pixel_max=maxerr, sse_max=maxgain,
                      tail_max=float(abs(naive.render(c, scene, cut=np.inf)-pred).max()))
        self.assertLessEqual(maxerr, 1.e-9)
        self.assertLessEqual(maxgain, 1.e-7)

    def test_impenetrable_and_cap(self):
        state = self.old
        state['alpha'][0] = 1
        state['xyz'][0] = [0., 0., .4]
        k = field.Rig(160, 64, 180., 175., 80., 32., .36)
        idx = cache.build(k, state)
        self.assertEqual(idx.query(np.array([80+k.width*32]), .6)[0][0], 0)
        self.assertLess(abs(idx.image-naive.render(k, state)).max(), 1.e-9)
        with self.assertRaises(MemoryError):
            cache.build(k, state, max_events=1)

    def test_no_odd_leak(self):
        data = scatter(self.index, self.stamps)[0]
        params = dict(bounds=BOUNDS, methods=('joint', 'ncc', 'fixed', 'color', 'flat'), budget=2)
        a, _ = alg.compare(c, data, self.old, **params)
        data[:, 1::2] = self.rng.random(data[:, 1::2].shape)
        b, _ = alg.compare(c, data, self.old, **params)
        for mode in a:
            for k in field.KEYS:
                np.testing.assert_array_equal(a[mode][0][k], b[mode][0][k])
        self.assertGreater(len(a['joint'][0]['id']), len(self.old['id']))

    def test_empty_impulse(self):
        for new in (False, True):
            z = self.index.image.copy()
            if new:
                z[0, 32, 112] = 1.
            output, log = alg.insert(c, z, self.old, bounds=BOUNDS)
            self.assertEqual(len(output['id']), len(self.old['id']))
            self.assertEqual(bool(log['grids']), new)

    def test_assignment(self):
        atoms = self.stamps[:2]
        end = alg.append(self.old, atoms)
        target = np.array([[112.2, 28., 64.], [111.3, 28., 64.]])
        self.assertEqual(assign.evaluate(c, self.old, end, target)['tp'], 2)
        self.assertEqual(assign.flow(c, self.old, end, target), 2)
        end['gray'][0] = 1.
        with self.assertRaises(ValueError):
            assign.evaluate(c, self.old, end, target)


if __name__ == '__main__':
    p = unittest.main(argv=sys.argv[:1], exit=False)
    print(CHECKS)
    if not p.result.wasSuccessful():
        raise SystemExit(1)
    if len(sys.argv) == 2:
        save(Path(sys.argv[1]), CHECKS)
