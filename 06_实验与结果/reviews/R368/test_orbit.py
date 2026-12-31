"""R368 独立合成见证。只在内存中构造椭球和灰度块。"""
from io import BytesIO
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from build import orbit as o, lift74
from replay import decode, parameters, raster, screen

CAM = dict(fx=100., fy=100., cx=40., cy=12., width=81, height=25, base=.4)


def pack(xyz, matrices, alpha, gray):
    val, R = np.linalg.eigh(np.asarray(matrices))
    R[:, :, 0] *= np.sign(np.linalg.det(R))[:, None]
    q = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    return dict(xyz=np.array(xyz, "f"), scale=np.sqrt(val).astype("f"), quat=q.astype("f"),
                alpha=np.array(alpha, "f"), gray=np.array(gray, "f"))


def one(rho):
    # δX=.02 L, δY=.02 V, δZ=.1(R−L) 在轴上 d=20 px。
    s = [[.0004, 0, .002*(rho-1)], [0, .0004, 0], [.002*(rho-1), 0, .02*(1-rho)]]
    return pack([[0, 0, 2]], [s], [.75], [.4])


def slopes(scene):
    stream = BytesIO()
    np.savez(stream, **scene)
    stream.seek(0)
    return lift74.lift(stream, CAM)["volume"][12, 40]


def witness():
    # 人工光度条带是两次调用共用的外部证据，不是单色高斯自己的渲染。
    left, right = np.zeros((2, 81))
    offset = np.array([-2, 0, 2])
    left[40+offset] = [.1, .5, .9]
    right[19:22], right[11:14] = [.1, .5, .9], [.9, .5, .1]
    seed = one(.5)
    rows = {}
    for arm in ("trained", "flip"):
        state, _ = o.update(seed, CAM, arm)
        grad = slopes(state)
        candidates = np.array([20, 28])
        sample = 40-candidates[:, None] + offset*(1-grad[0])
        error = ((np.interp(sample, np.arange(81), right)-left[40+offset])**2).sum(1)
        rows[arm] = dict(gradient=grad.tolist(), costs=error.tolist(),
                         winner=int(candidates[error.argmin()]))
    return rows


def layers():
    # A 的中心视差 20，B 为 21，B 的左右条件斜率取使左眼视差斜率为 0 的值。
    # δR = δL + √3 η，故 B 的两横向方差为 1、4，Cov(L,R)=1。
    a = one(.5)
    z = 40/21
    B = np.diag([(z/100)**2, (z/100)**2, 3*(z/21)**2])
    src = pack([[0, 0, 2], [0, 0, z]], [decode(a)[0], B], [.75, .75], [.2, .8])
    alternate = o.update(src, CAM, requested=[-.5, np.nan])[0]
    out = []
    for scene in (src, alternate):
        s = decode(scene)
        _, g, _, _, _ = parameters(scene, s, CAM)
        d = 40/scene["xyz"][:, 2].astype(float)+g[:, 0]
        _, C = screen(scene, s, CAM, 0, False)
        delta = np.array([1., 0.])
        alpha = scene["alpha"]*np.exp(-.5*(delta @ np.linalg.inv(C+.30*np.eye(2)) @ delta))
        i, j = np.argsort(-d)
        gray = scene["gray"]
        out.append(dict(disparities=d.tolist(), front=int(i),
                        pixel_center_order=float(raster(scene, s, CAM, 0)[0, 12, 41]),
                        pixel_local_order=float(alpha[i]*gray[i]+(1-alpha[i])*alpha[j]*gray[j])))
    return out


class Orbit(unittest.TestCase):
    def test_signed_pair_and_frame(self):
        src = one(.5)
        sign, diag = o.update(src, CAM, "flip")
        self.assertTrue(diag["applied"][0])
        for s, want in ((src, .5), (sign, -.5)):
            rho, g, t, _, _ = parameters(s, decode(s), CAM)
            assert_allclose(rho, want, atol=2e-6)
            assert_allclose(g[0], [1-want, 0], atol=2e-6)
            assert_allclose(t, .75, atol=2e-6)
            for eye in (0, 1):
                center, cov = screen(s, decode(s), CAM, eye, False)
                assert_allclose(center[0], [40-20*eye, 12])
                assert_allclose(cov[0], np.eye(2), atol=2e-6)
                a = raster(src, decode(src), CAM, eye)
                b = raster(s, decode(s), CAM, eye)
                assert_allclose(a, b, atol=2e-6)
        result = witness()
        self.assertEqual([result[k]["winner"] for k in ("trained", "flip")], [20, 28])

    def test_signed_spectrum_hand_case(self):
        # 横向基线对称，两核同谱同体积，侧向主轴与轴深主轴交换。
        camera = dict(CAM, base=2., width=400)
        src = pack([[1, 0, 1]], [np.diag([.9, .5, .1])*.0001], [.4], [.8])
        dst, action = o.update(src, camera, "flip")
        self.assertTrue(action["applied"][0])
        assert_allclose(np.sort(src["scale"]), np.sort(dst["scale"]), rtol=2e-6)
        assert_allclose(decode(dst)[0], np.diag([.1, .5, .9])*.0001, atol=1e-11)
        for eye in (0, 1):
            assert_allclose(screen(src, decode(src), camera, eye, False)[1],
                            screen(dst, decode(dst), camera, eye, False)[1], atol=1e-6)

    def test_counterfactual_is_marginal_only(self):
        a, z = one(-.25), one(.85)
        for name in ("thin", "ordered", "neutral"):
            m = o.family(a, CAM)
            first = o.target(m, name)
            del m["rho"]
            assert_array_equal(first, o.target(m, name))
            A, ad = o.update(a, CAM, name)
            Z, zd = o.update(z, CAM, name)
            self.assertTrue(ad["applied"][0] and zd["applied"][0])
            assert_allclose(decode(A), decode(Z), atol=1.e-8, rtol=2.e-6)
            if name != "neutral":
                self.assertGreater(o.family(A, CAM)["rho"][0], 0)

    def test_rank_two_limit(self):
        m = o.family(one(.5), CAM)
        for rho in (-1, 1):
            eig = np.linalg.eigvalsh(m["base"][0]+rho*m["direction"][0])
            self.assertAlmostEqual(eig[0], 0, places=13)
            self.assertGreater(eig[1], 0)
            _, info = o.update(one(.5), CAM, requested=[rho])
            self.assertFalse(info["applied"][0])
        # 左眼加单位像素方差再条件化：变号不再保条件厚度。
        for rho, expect in ((.5, .9), (-.5, 2.1)):
            cov = np.array([[2., 1.], [1., 1.]])
            c = np.array([1-rho, 0.])
            self.assertAlmostEqual(2*(1-rho)-c@np.linalg.solve(cov+np.eye(2), c), expect)

    def test_scale_box_matches_direct_spectrum(self):
        rng = np.random.default_rng(368)
        N = 47
        x = rng.uniform([-.5, -.3, 1.5], [.5, .3, 4], (N, 3))
        R = Rotation.random(N, random_state=rng).as_matrix()
        lengths = np.exp(rng.uniform(-10.5, -1.6, (N, 3)))
        s = pack(x, (R*lengths[:, None, :]**2) @ R.transpose(0, 2, 1),
                 np.full(N, .6), np.full(N, .5))
        m = o.family(s, CAM)
        self.assertTrue(np.all(m["lo"] <= m["rho"]+1e-8))
        self.assertTrue(np.all(m["rho"] <= m["hi"]+1e-8))
        for rho in np.linspace(-.9999, .9999, 61):
            eig = np.linalg.eigvalsh(m["base"]+rho*m["direction"])
            direct = (eig[:, 0] >= o.S_MIN**2) & (eig[:, 2] <= o.S_MAX**2)
            assert_array_equal(direct, (m["lo"] <= rho) & (rho <= m["hi"]))

    def test_frustum_and_box_rejections(self):
        s = one(.5)
        s["xyz"][0, 0] = 3
        out, action = o.update(s, CAM, "ordered")
        self.assertEqual(action["reason"][0], "frustum")
        assert_array_equal(out["scale"], s["scale"])
        _, bad = o.update(one(.5), dict(CAM, base=.04), "flip")
        self.assertEqual(bad["reason"][0], "out_of_bounds")
        bad_q = one(.5)
        bad_q["quat"] = np.array([[1, 0, 0, 0]])
        with self.assertRaises(ValueError):
            o.update(bad_q, CAM)

    def test_geometry_step_and_wrong_evidence(self):
        old = one(.25)
        offsets = np.array([[[-2., 0.], [0., 0.], [2., 0.]]])
        obs = offsets[:, :, 0]*.75
        w = np.ones_like(obs)
        new, info = o.fit_correspondences(old, CAM, offsets, obs, w)
        self.assertTrue(info["applied"][0])
        self.assertLess(info["loss_after"][0], 1e-10)
        self.assertAlmostEqual(o.family(new, CAM)["rho"][0], .75, places=5)
        for eye in (0, 1):
            assert_allclose(screen(old, decode(old), CAM, eye, False)[1],
                            screen(new, decode(new), CAM, eye, False)[1], atol=2e-6)
        same, no = o.fit_correspondences(old, CAM, offsets*0, obs, w)
        self.assertFalse(no["applied"][0])
        assert_array_equal(same["scale"], old["scale"])
        wrong, _ = o.fit_correspondences(new, CAM, offsets, obs/3, w)
        self.assertAlmostEqual(o.family(wrong, CAM)["rho"][0], .25, places=5)

    def test_occlusion_and_order(self):
        original, swapped = layers()
        self.assertEqual((original["front"], swapped["front"]), (1, 0))
        self.assertAlmostEqual(original["pixel_center_order"], swapped["pixel_center_order"], places=6)
        self.assertGreater(original["pixel_local_order"]-swapped["pixel_local_order"], .1)
        S = np.eye(3)*1e-4
        s = pack([[0., 0., 2.], [0., 0., 4.]], [S, S], [.5, .5], [.2, .8])
        assert_allclose(raster(s, decode(s), CAM, 0)[:, 12, 40], [.30, .75, 8/3])
        s["xyz"][1, 2] = 2
        s["gray"] = s["gray"][::-1].copy()
        assert_allclose(raster(s, decode(s), CAM, 0)[:, 12, 40], [.45, .75, 2.])
        three = pack([[0., 0., 2.]]*3, [S]*3, [.99, .98, .6], [.2, .8, .3])
        self.assertAlmostEqual(raster(three, decode(three), CAM, 0)[1, 12, 40], .9998)
        # 同样的两眼足迹，若加入核内深度截断，左右照片未必等价。
        from statistics import NormalDist
        a = NormalDist().cdf((1-.5)/np.sqrt(.75))
        b = NormalDist().cdf((1+.5)/np.sqrt(.75))
        self.assertGreater(b-a, .2)

    def test_reject_incompatible_or_empty(self):
        A, _ = o.design(one(.5)["xyz"], CAM)
        with self.assertRaises(ValueError):
            o.marginal_family(A, np.eye(2)[None], (np.eye(2)*2)[None])
        with self.assertRaises(ValueError):
            o.update(one(.5), CAM, requested=[.1, .2])
        no, flag = o.update(one(.5), CAM, requested=[np.nan])
        self.assertFalse(flag["applied"][0])
        assert_array_equal(no["quat"], one(.5)["quat"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
