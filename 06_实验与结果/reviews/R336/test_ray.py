"""人工双精度验收。仅依赖 torch、numpy 和同目录代码。"""
import math
import unittest
import numpy as np
import torch

from ray import cast, extinction_from_alpha, State
from independent.quadrature import integral, self_test


def f(x):
    return torch.as_tensor(x, dtype=torch.float64)


def eye(n=1):
    return f(np.broadcast_to(np.eye(3), (n, 3, 3)).copy())


def pose(w):
    x, y, z = w.unbind(-1)
    h = x * 0
    return torch.matrix_exp(torch.stack([h, -z, y, z, h, -x, -y, x, h], -1).reshape(-1, 3, 3))


def scene():
    return (f([[.15,-.18,.2],[3,4,0]]), f([[.21,.01,2.4],[0,0,1.]]),
            f([[.45,.04,4.5],[.08,.2,.5]]), f([[.6,-.4,.1],[-.35,.35,.16]]),
            f([[1.3,.67,.74],[.8,.67,1.2]]), f([.33,.8]), f([.23,.11]))


class TestRay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    def test_masks_and_shared_grad(self):
        c = f([[0,0,4],[3,0,4],[0,0,-3],[0,0,1],[2,0,4],[2,0,0],[0,0,2],[0,0,-2]])
        d = f([[0,0,1]]).requires_grad_()
        c.requires_grad_()
        o = f([[0,0,0]])
        r = cast(o, d, c, eye(8), torch.ones_like(c), f([.8]*8))
        states = [State.FRONT, State.MISS, State.PAST, State.CUT, State.TOUCH,
                  State.TOUCH, State.FRONT, State.PAST]
        self.assertEqual(r.state.tolist(), [states])
        self.assertEqual(r.train_front.tolist(), [[True]+[False]*7])
        self.assertEqual(r.entry.tolist(), [[2., 0., 0., 0., 0., 0., 0., 0.]])
        self.assertEqual(r.exit.tolist(), [[6., 0., 0., 3., 0., 0., 4., 0.]])
        self.assertEqual(r.boundary.tolist(), [[False]*4+[True]*4])
        for a in vars(r).values():
            self.assertTrue(a.isfinite().all())
        gd, gc = torch.autograd.grad(r.point[0,0,0], (d, c), retain_graph=True)
        torch.testing.assert_close(gd, f([[2,0,0]]), rtol=0, atol=1.e-14)
        self.assertTrue((gc[1:] == 0).all())
        # 明确累加占位和边界值，要求无效及边界表面梯度均为零。
        bad = (r.normal.sum(-1)+r.point.sum(-1)+r.entry+r.exit)[0, [1,2,4,5,6,7]].sum()
        self.assertTrue(all((v == 0).all() for v in torch.autograd.grad(bad, (d,c), retain_graph=True)))
        self.assertGreater(r.tau[0, 1].item(), 0.)
        self.assertNotEqual(torch.autograd.grad(r.tau[0, 1], c)[0][1, 0].item(), 0.)

    def test_near_tangent(self):
        y = f([.6, 1., 1.1, math.sqrt(1.-1.e-8)]).requires_grad_()
        c = torch.stack([0*y+3, y, 0*y], 1)
        r = cast(f([[0,0,0]]), f([[1,0,0]]), c, eye(4), f([[1,1,1]]*4),
                 f([1]*4), level=1.)
        self.assertEqual(r.train_front.tolist(), [[True,False,False,False]])
        self.assertGreater(r.entry[0, 3].item(), 0)
        torch.testing.assert_close(torch.autograd.grad(r.entry.sum(), y)[0],
                                   f([.75,0,0,0]), rtol=0, atol=1.e-12)
        self.assertEqual(r.state[0, 1].item(), State.TOUCH)

    def test_dimensional(self):
        o, d, c, w, s, alpha, near = scene()
        def run(scale):
            return cast(o*scale, d*scale, c*scale, pose(w), s*scale,
                        extinction_from_alpha(s*scale, alpha), near=near*scale)
        base = run(1.)
        self.assertEqual(base.state.tolist(), [[State.FRONT, State.CUT],[State.MISS, State.MISS]])
        self.assertTrue(base.train_front.any())
        for scale in (1.e-3, 1000.):
            other = run(scale)
            for field, x in vars(base).items():
                y = getattr(other, field)
                if field in ('entry','exit','length','peak','point'):
                    y = y / scale
                torch.testing.assert_close(x, y, atol=1.e-11, rtol=0)
        along = (d[0]/d[0].norm()) @ base.normal[0,0]
        self.assertLess(float(along), 0.)
        self.assertLess(abs(float(base.normal[0,0].norm())-1), 1.e-12)

    def test_smooth_gradcheck(self):
        parameters = tuple(v.requires_grad_() for v in scene())
        def compute(o, d, c, w, s, alpha, near):
            result = cast(o, d, c, pose(w), s, extinction_from_alpha(s, alpha), near=near)
            active = result.train_front
            assert active.sum() == 1 and not result.boundary.any()
            return (result.entry[active], result.point[active], result.normal[active],
                    result.exit[result.exit > 0], result.radius2, result.peak,
                    result.length, result.tau, result.opacity, result.transmission,
                    result.total_transmission)
        self.assertTrue(torch.autograd.gradcheck(compute, parameters, eps=1.e-6,
                                                atol=1.e-5, rtol=1.e-4, fast_mode=False))

    def test_projection(self):
        v = f(1/3).requires_grad_()
        d = torch.stack([v, v*0, 1+v*0])[None]
        out = cast(f([[0,0,0]]), d, f([[0,0,3]]), eye(), f([[1,1,1]]), f([1]), level=1.)
        depth = out.point[0, 0, 2]
        self.assertAlmostEqual(depth.item(), 2.4, places=12)
        self.assertAlmostEqual(torch.autograd.grad(depth, v)[0].item(), 5.76, places=11)
        # 任意旋转的隐式切平面导数，再与针孔像素微分复合。
        o, _, c, w, s, a, near = scene()
        k = f([[1/300,0],[0,1/280],[0,0]])
        uv = f([25., 1.])
        def hit(pixel):
            raw = k@pixel + f([0.,0.,1.])
            return cast(o[:1], raw[None], c[:1], pose(w[:1]), s[:1], a[:1], near=near[0])
        r = hit(uv)
        self.assertTrue(r.train_front.item())
        raw, n = k@uv+f([0.,0.,1.]), r.normal[0,0]
        u = raw / raw.norm()
        tangent = eye()[0] - torch.outer(u,n)/(u@n)
        expected = tangent @ (eye()[0]-torch.outer(u,u)) @ k * (r.entry.item()/raw.norm())
        actual = torch.autograd.functional.jacobian(lambda x: hit(x).point[0,0], uv)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1.e-12)

    def test_integrals_and_roots(self):
        self_test()
        rng = np.random.default_rng(336)
        origin = rng.uniform(-1.,1.,(7,3))
        center = rng.uniform(-2.,2.,(5,3)) + [0,0,3]
        direction = rng.normal(size=(7,3))
        direction[:5] = center-origin[:5] + rng.normal(scale=.12,size=(5,3))
        axes = rng.uniform(.16,1.25,(5,3))
        rot = pose(f(rng.normal(size=(5,3)))).numpy()
        near = np.linspace(.15,2.,7)
        r = cast(*map(f, (origin, direction, center, rot, axes, np.ones(5))), near=f(near))
        max_len = max_root = 0.
        counts = {s.name: 0 for s in State}
        for i, j in np.ndindex(7,5):
            length = integral(origin[i], direction[i], center[j], rot[j], axes[j], near[i])
            max_len = max(max_len, abs(length-r.length[i,j].item()))
            d = direction[i]/np.linalg.norm(direction[i])
            A = rot[j] @ np.diag(axes[j]**-2) @ rot[j].T
            a = origin[i]-center[j]
            roots = np.roots([d@A@d, 2*d@A@a, a@A@a-4])
            state = State.MISS
            if np.isreal(roots).all():
                low, high = sorted(roots.real)
                state = State.PAST if high <= near[i] else State.CUT if low < near[i] else State.FRONT
                if state in (State.FRONT, State.CUT):
                    max_root = max(max_root, abs(r.exit[i,j].item()-high))
                if state == State.FRONT:
                    point = origin[i]+low*d
                    normal = A@(point-center[j])
                    np.testing.assert_allclose(r.normal[i,j].numpy(), normal/np.linalg.norm(normal),
                                               atol=1.e-10, rtol=0)
                    max_root = max(max_root, abs(r.entry[i,j].item()-low))
            self.assertEqual(r.state[i,j].item(), state)
            counts[state.name] += 1
        print('35 pairs', counts, 'max abs integral', max_len, 'max abs root', max_root)
        self.assertGreater(counts['FRONT'], 0)
        self.assertLess(max_len, 1.e-9)
        self.assertLess(max_root, 1.e-9)

    def test_opacity_and_tail(self):
        s = f([[1,2,4]])
        d = f([[1,1,1],[1,2,4]])
        beta = extinction_from_alpha(s, f([.6]))
        r = cast(-40*d, d, f([[0,0,0]]), eye(), s, beta)
        torch.testing.assert_close(r.opacity[:,0], f([.6,1-.4**1.75]), rtol=0, atol=1.e-12)
        near = f([0.,9.]).requires_grad_()
        beam = f([[0,0,1]]*2)
        args = (0*beam, beam, f([[0,0,0]]), eye(), f([[1,1,1]]), f([1.]))
        x = cast(*args, near=near)
        y = cast(*args, near=near, level=10.)
        self.assertTrue(torch.equal(x.tau, y.tau))
        self.assertAlmostEqual(x.length[0].item(), math.sqrt(math.pi/2), places=14)
        self.assertGreater(x.opacity[1].item(), 0.)
        self.assertEqual(x.transmission[1].item(), 1.)
        torch.testing.assert_close(torch.autograd.grad(x.length.sum(), near)[0],
                                   -torch.exp(-.5*near**2), rtol=1.e-12, atol=0.)
        opaque = cast(*args[:-1], f([1000.]))
        self.assertEqual(opaque.transmission[0].item(), 0.)
        self.assertTrue(torch.isfinite(opaque.tau).all())

    def test_domain_and_precision(self):
        args = [f([[0,0,0]]), f([[1,0,0]]), f([[4,0,0]]), eye(), f([[1,1,1]]), f([1])]
        for i, val in [(1, f([[0,0,0]])), (4, f([[1,-1,1]])), (5, f([-.1])),
                       (3, -eye()), (2, f([[math.nan,0,0]])), (0,args[0].float())]:
            v = args.copy()
            v[i] = val
            with self.assertRaises(ValueError):
                cast(*v)
        for k in [-.1, 1., math.inf]:
            with self.assertRaises(ValueError):
                extinction_from_alpha(args[4], f([k]))
        for option in (dict(near=-1), dict(level=0), dict(guard=-1)):
            with self.assertRaises(ValueError):
                cast(*args, **option)
        args[4] = f([[1.e-8, 2.e-8, 3.e-8]])
        thin = cast(*args)
        self.assertTrue(thin.train_front.item())
        self.assertLess(abs(thin.entry.item()-(4-2.e-8)), 1.e-14)
        args[2] = f([[1.e10,0,0]])
        lost = cast(*args)
        self.assertTrue(lost.boundary.item())
        self.assertEqual(lost.entry.item(), lost.exit.item())  # 两根的距离小于该处一个 ulp
        self.assertFalse(lost.train_front.item())


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('checks required')
    unittest.main(verbosity=2)
