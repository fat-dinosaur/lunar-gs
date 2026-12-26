"""Analytic tilted plane. Generate data without using audit projection functions."""
from dataclasses import replace
import os
from pathlib import Path
import sys
import unittest

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from geometry import evaluate, forward, make_frame, perturb, sample


def plane(kind, shift=.5, dtype=np.float32):
    K = np.array([[222., 0, 96], [0, 222., 96], [0, 0, 1]])
    v, u = np.mgrid[:192, :192]
    x = (u + shift - 96)/222.
    y = (v + shift - 96)/222.
    frames = []
    # Equation 0.31*X - 0.13*Y + Z = 8000, camera B has both translation and yaw.
    for angle, C in [(0., [0, 0, 0]), (-.142, [1257.75, 61.3, 224.7])]:
        c, s = np.cos(angle), np.sin(angle)
        T = np.eye(4)
        T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        T[:3, 3] = C
        z = (8000 - (.31*C[0]-.13*C[1]+C[2]))/(.31*(c*x+s)-.13*y+c-s*x)
        d = z if kind == "Z" else z*np.sqrt(1+x*x+y*y)
        frames.append(make_frame(K, T, d.astype(dtype), dtype))
    return frames


class Check(unittest.TestCase):
    def test_both_definitions_can_win(self):
        for kind in ("Z", "D"):
            for shift in (.5, 0.):
                label = kind + ("05" if shift else "0")
                a, b = plane(kind, shift)
                for s, t in ((a, b), (b, a)):
                    report = evaluate(s, t)
                    self.assertGreater(report["common"], 1024)
                    scores = {k: v["abs_m"] for k, v in report["main"].items()}
                    self.assertEqual(min(scores, key=scores.get), label)
                    self.assertLess(scores[label], .05)
                    self.assertLess(report["main"][label]["roundtrip_px"], .001)
                    self.assertLess(report["sensitivity"]["edge32"]["n"], report["common"])

    def test_half_and_control(self):
        a, b = plane("Z", dtype=np.float16)
        out = evaluate(a, b)
        self.assertLess(out["main"]["Z05"]["abs_m"], 4.)
        ctl = out["sensitivity"]["negative"]
        self.assertGreater(ctl["reversed"], 10*ctl["Z05"])
        self.assertGreater(out["sensitivity"]["half_up"]["Z05"], out["main"]["Z05"]["abs_m"])
        q = make_frame(np.eye(3), np.eye(4), [[8192.]])
        self.assertEqual(float(perturb(q, 1).d[0, 0]), 8196)
        self.assertEqual(float(perturb(q, -1).d[0, 0]), 8190)

    def test_invalid_depth_and_borders(self):
        a, b = plane("Z")
        d = a.d.copy()
        d[5, 5], d[6, 6], d[7, 7] = np.inf, 0, -1
        f = make_frame(a.K, a.T, d, np.float32)
        self.assertEqual(int(np.isnan(f.d).sum()), 3)
        keep, *_ = sample(f, np.array([[4., 4.], [191., 1.], [-.01, 1.], [189., 1.]]))
        self.assertEqual(keep.tolist(), [False, False, False, True])
        empty = replace(a, d=np.full_like(a.d, np.nan))
        result = evaluate(empty, b)
        self.assertEqual(result["common"], 0)
        self.assertIsNone(result["main"]["Z05"])
        self.assertIsNone(result["sensitivity"]["negative"]["reversed"])

    def test_invalid_orientation(self):
        T = np.eye(4)
        T[1, 1] = -1
        with self.assertRaises(ValueError):
            make_frame(np.eye(3), T, [[1.]])

    def test_occlusion_sign_and_wrong_pose(self):
        a, b = plane("Z")
        far = replace(b, d=b.d*2)
        near = replace(b, d=b.d/2)
        uv = np.array([[80, 80], [90, 90]])
        self.assertTrue((forward(a, far, uv, "Z", .5).relative < -.01).all())
        self.assertTrue((forward(a, near, uv, "Z", .5).relative > .01).all())
        T = b.T.copy()
        T[2, 3] = 20000.
        self.assertFalse(forward(a, replace(b, T=T), uv, "Z", .5).valid.any())


if __name__ == "__main__":
    unittest.main()
