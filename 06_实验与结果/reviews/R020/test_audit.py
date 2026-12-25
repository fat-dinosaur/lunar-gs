"""封存内容只读。用内存小例做阴性对照与边界测试。"""
import io
import unittest

import numpy as np

from audit import classify, verify_mode, veto_gap
from chain import E, S, archive, array_id, check_index, encoded, sha, unpack
from kernels import clearance, envelope, supported, weights
from support import orientation, same


def peak(h, score):
    return dict(height_m=h, bias_px=0., score=score)


class Controls(unittest.TestCase):
    def test_01_identity(self):
        bindings = [dict(key=i) for i in "123"]
        index = [dict(binding=b, signature=sha(encoded(b))) for b in bindings]
        check_index(index, bindings)
        with self.assertRaises(ValueError):
            check_index(index[::-1], bindings)
        index[0]["signature"] = index[1]["signature"]
        with self.assertRaises(ValueError):
            check_index(index, bindings)
        with self.assertRaises(ValueError):
            unpack('{"maps": 0, "maps": 1}')

    def test_02_arrays(self):
        import warnings
        import zipfile
        buf = io.BytesIO()
        np.savez(buf, h=E)
        with self.assertRaises(ValueError):
            archive(buf.getvalue(), ["h", "g"])
        with warnings.catch_warnings(), zipfile.ZipFile(buf, "a") as z:
            warnings.simplefilter("ignore", UserWarning)
            z.writestr("h.npy", z.read("h.npy"))
        with self.assertRaises(ValueError):
            archive(buf.getvalue(), ["h"])
        a = np.array([np.nan, 0.])
        self.assertNotEqual(array_id(a), array_id(a.reshape(2, 1)))
        self.assertNotEqual(array_id(a), array_id(a.view(np.int64)))
        a2 = a.copy()
        a2.view(np.uint64)[0] ^= np.uint64(1)
        self.assertNotEqual(array_id(a), array_id(a2))

    def test_03_mask(self):
        a = np.ones((97, 97), bool)
        b = a.copy()
        b[48, 64] = False
        with self.assertRaises(ValueError):
            same(a, b, "missing single node")
        self.assertEqual(clearance(b), 30.)
        self.assertFalse(supported(clearance(b), 40))
        self.assertFalse(supported(80., 40, 50))
        self.assertTrue(supported(80.0001, 40, 50))
        self.assertEqual(clearance(~a), 0.)

    def test_04_qualification(self):
        self.assertEqual(classify(True, -20, 1, 7528, True), (True, False))
        for q in [(True, 0, 0, 7527, True), (True, -40, 4, 9409, True),
                  (False, 60, 9, 9409, True), (True, 0, 0, 9409, False)]:
            self.assertEqual(classify(*q), (False, False))
        for dz, db in [(40.001, 0), (0, -4.001)]:
            self.assertEqual(classify(True, dz, db, 9409, True), (False, True))

    def test_05_competition(self):
        q = peak(0, 1)
        self.assertFalse(verify_mode(dict(refined=[q], coarse=[q], first_m=-200, last_m=200,
                                          gap=2, edge_m=200, status="ok")))
        self.assertIsNone(veto_gap(q, [None, peak(20, .97)]))
        self.assertLess(veto_gap(q, [peak(64, .99)]), .075)
        # 按粗分排序，前五与第六精搜后顺序颠倒。
        rivals = [peak(i*160, .65) for i in range(1, 6)]+[peak(960, .99)]
        self.assertGreater(veto_gap(q, rivals[:5]), .075)
        self.assertLess(veto_gap(q, rivals), .075)

    def test_06_unresolved_peak(self):
        # 2 m 格上主层 0、邻层 2 相差千分之一，邻层并非单独局部极大。
        h = np.arange(-12, 13, 2)
        scores = np.array([.2, .1, .1, .1, .1, .3, .9, .899, .3, .1, .1, .1, .2])
        local = scores >= np.maximum(np.r_[-np.inf, scores[:-1]], np.r_[scores[1:], -np.inf])
        d = abs(h-h[scores.argmax()])
        rivals = (d >= 12) | (local & (d >= 4))
        self.assertAlmostEqual(scores.max()-scores[rivals].max(), .7)
        self.assertAlmostEqual(scores.max()-scores[7], .001)

    def test_07_orientation_and_overlap(self):
        y, x = np.indices((2, 5), dtype=float)
        q = np.stack([x, y], axis=2)[None, ...]
        self.assertTrue(orientation(q)[0].all())
        # 折叠及仅三个有限角点的反向三角形。
        folded = q.copy()
        folded[0, :, 1, 0] = 0.
        folded[0, 0, 0] = np.nan
        self.assertFalse(orientation(folded)[0][:, :2].any())
        # 第 2 列缺失，两侧局部正向，仍可能在同一观测位置重叠。
        q[0, :, 2] = np.nan
        q[0, :, 3:, 0] -= 3.
        kept, info = orientation(q)
        self.assertEqual(info["reversed_cells"], 0)
        self.assertTrue(kept[:, [0, 1, 3, 4]].all())
        self.assertTrue(np.array_equal(q[0, :, :2], q[0, :, 3:]))

    def test_08_affine(self):
        z = 2+.1*E-.3*S
        for gaussian in (False, True):
            self.assertAlmostEqual(weights(40, gaussian)@z.ravel(), 2, places=10)
        self.assertAlmostEqual(weights(40, False, 1)@z.ravel(), 7, places=10)
        self.assertAlmostEqual(weights(40, False, 3)@z.ravel(), -13, places=10)
        self.assertTrue(np.allclose(envelope(z), 2+np.array([-1, 1])*70*np.sqrt(.1), atol=1e-10, rtol=0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
