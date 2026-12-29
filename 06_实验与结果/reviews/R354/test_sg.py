"""R354 合成故障、边界及解析算例，不需实拍输入。"""
import unittest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import sgzer as z


def make(u, v, d, alpha, image):
    depth = z.FB/d
    xyz = np.column_stack([(u-z.b.CX)*depth/z.b.F, (v-z.b.CY)*depth/z.b.F, depth])
    return dict(xyz=xyz.astype("f"), scale=np.full_like(xyz, .005, dtype="f"),
                quat=np.tile(np.array([1., 0, 0, 0], "f"), (len(u), 1)),
                alpha=np.full(len(u), alpha, "f"), gray=image[v, u])


def plane(x, y):
    return 80+.12*(x-130)+.15*(y-20)


def fault():
    # 按提议给定的解析辐射和视差重新构造右图，未读取或执行提议源码。
    def wave(x, y):
        return (.45+.15*np.sin(.55*x+.2*y)+.12*np.cos(.91*x-.37*y)
                +.10*np.sin(.31*x+.63*y))
    y, x = np.indices((41, 201), dtype=float)
    inverse = (x+plane(0, y)) / (1-.12)
    l, r = wave(x, y).astype("f"), (.85*wave(inverse, y)+.10).astype("f")
    l[30:] = r[30:] = .05
    valid = np.ones_like(l, bool)
    hu, hv = np.mgrid[8:25:8, 105:170:15][::-1].reshape(2, -1)
    hd = plane(hu, hv)
    hd[0] += 50
    su, sv = np.mgrid[10:24:6, 110:165:10][::-1].reshape(2, -1)
    su = np.r_[su, np.arange(115, 155, 5), su[:2]]
    sv = np.r_[sv, np.repeat(34, 8), sv[:2]]
    return ((l, r, valid, valid.copy()), make(hu, hv, hd, .8, l),
            make(su, sv, plane(su, sv)+45, .18, l))


def diagnose():
    pair, h, s = fault()
    out, stats, (hi, si, _, _) = z.run(pair, h, s)
    u, v, d = z.pixels(out["xyz"])
    err = abs(d-plane(u, v))
    return dict(**stats, bad_hard_kept=bool(0 in hi), dark_kept=int((v >= 30).sum()),
                left_repeats=len(u)-len(np.unique(z.keys(out["xyz"]))),
                max_disparity_error=float(err.max()), soft_indices=si.tolist())


class SGTest(unittest.TestCase):
    def test_fault(self):
        a = diagnose()
        self.assertFalse(a["bad_hard_kept"])
        self.assertEqual(a["dark_kept"], 0)
        self.assertEqual((a["hard_valid"], a["soft_valid"], a["removed"]), (14, 20, 4))
        self.assertAlmostEqual(a["max_disparity_error"], .161181625, delta=.0001)
        self.assertGreater(a["max_disparity_error"], .15)

    def test_coordinates_and_masks(self):
        pair, _, _ = fault()
        l, r, ml, mr = pair
        u, v = np.array([135]), np.array([14])
        labels = np.array([[63., 80., 155.]])
        def scores():
            return z.correlation((l, r, ml, mr), u, v, labels, np.zeros((1, 2)))[0]
        assert_array_equal(np.isfinite(scores()), [False, True, False])
        # 即使横向权为零，原提案也要求右插值的第二端有效。
        mr[14, 59] = False
        self.assertFalse(np.isfinite(scores()[1]))
        mr[14, 59] = True
        ml[11, 132] = False
        self.assertFalse(np.isfinite(scores()[1]))

    def test_valid_wrong_anchor(self):
        # 将错锚放在两眼都能看见、相关近一的位置，单独检验中位门。
        row, col = np.indices((35, 260))
        img = np.where(col%2, .25, .75).astype("f")
        mask = np.ones_like(img, bool)
        u = np.array([160, 145, 160, 175, 145, 175, 145, 160, 175])
        v = np.array([17, 7, 7, 7, 17, 17, 27, 27, 27])
        h = make(u, v, np.array([130]+[80]*8), .8, img)
        keep, rho = z.scaffold((img, img, mask, mask), h)
        self.assertGreater(rho[0], .99)
        assert_array_equal(keep, [False]+[True]*8)

    def test_rank_deficiency(self):
        query = (np.array([0.]), np.array([0.]))
        line = (np.full(9, 100.), np.arange(-4, 5), np.full(9, 100.))
        assert_allclose(z.fit(query, line)[0], [94, .35, 0, 28], atol=1e-9)
        with self.assertRaises(ValueError):
            z.fit(query, (np.array([]),)*3)
        a, b = np.indices((3, 3)).reshape(2, -1)-1
        grid = (a, b, 100+.1*a+.2*b)
        assert_allclose(z.fit(query, grid)[0], [100, .1, .2, 8], atol=.002)

    def test_low_variance(self):
        l = np.zeros((9, 200))
        l[1:8, 137:144] = np.arange(49).reshape(7, 7)-24
        l = .5+l*.02/l[1:8, 137:144].std()
        mask = np.ones_like(l, bool)
        def rho(gain):
            r = np.roll(l, -80, axis=1)*gain
            return z.correlation((l, r, mask, mask), np.array([140]), np.array([4]),
                                 np.array([[80.]]), np.zeros((1, 2)))[0, 0]
        self.assertAlmostEqual(rho(1), .8)
        self.assertAlmostEqual(rho(.5), np.sqrt(.4))

    def test_near_double_peak(self):
        # 同一个锚出现两个间隔为 2 的等高峰。原规则接受，扩大竞争集则拒绝。
        l = np.full((15, 230), .5)
        r = l.copy()
        l[:, 197:204] = (np.arange(-3, 4)%2 == 0)
        r[:, 95:104] = (np.arange(-5, 4)%2 == 0)
        valid = np.ones_like(l, bool)
        grid = np.arange(92, 109)[None, :]
        s = z.correlation((l, r, valid, valid), np.array([200]), np.array([7]),
                          grid, np.zeros((1, 2)))
        self.assertEqual(s[0, 8], s[0, 10])
        self.assertTrue(z.peak(grid, s)[2][0])
        self.assertLess(s.max()-s[abs(grid-100) >= 2].max(), .08)

    def test_parabolic_peak(self):
        g = np.arange(64, 71)[None, :]
        a = np.array([[.1, .3, .81, .92, .89, .2, .1]])
        d, _, ok = z.peak(g, a)
        self.assertTrue(ok[0])
        self.assertAlmostEqual(d[0], 67+2/7)
        for arr in ([.9, .7, .6, 0, 0, 0, 0],
                    [.1, .3, -np.inf, .92, .89, .2, .1],
                    [-np.inf, .3, .81, .92, .89, .2, -np.inf]):
            self.assertFalse(z.peak(g, np.array([arr]))[2][0])

    def test_same_right(self):
        f = make(np.array([140, 141]), np.array([4, 4]), np.array([80, 81]), .8,
                 np.zeros((8, 160), "f"))
        assert_array_equal(z.unique_right(f["xyz"], np.array([.83, .825])), [0])
        assert_array_equal(z.unique_right(f["xyz"], np.array([.82, .825])), [1])
        assert_array_equal(z.unique_right(f["xyz"], np.array([.82, .82])), [0])

    def test_scale(self):
        gray = np.full((10, 200), 1/3, "f")
        field = make(np.array([145]), np.array([5]), np.array([100]), .18, gray)
        field["quat"][0] = np.array([1, 0, 0, 1])/np.sqrt(2)
        field["scale"][0] = [.004, .008, .012]
        new = z.retarget(field, np.array([80.]), np.array([.825]), gray)
        assert_allclose(new["xyz"], field["xyz"]*1.25, rtol=2e-7)
        assert_allclose(new["scale"][0], [.005, .010, .015], rtol=2e-7)
        assert_array_equal(new["quat"], field["quat"])
        assert_allclose(new["alpha"], .65)
        assert_allclose(new["gray"], 1/3)

    def test_blocked(self):
        pair, h, s = fault()
        for mode in z.MODES:
            small = z.run(pair, h, s, mode, budget=304)[0]
            full = z.run(pair, h, s, mode)[0]
            for key in z.FIELDS:
                assert_array_equal(small[key], full[key])


if __name__ == "__main__":
    unittest.main(verbosity=2)
