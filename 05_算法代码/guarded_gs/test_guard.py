"""Analytic tests independent of the development generator and its labels."""
from fractions import Fraction as F
import inspect
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from guarded_gs import predict
from guarded_gs.inverse import box_bounds, Inconsistent, DET
from certified_patch import Outer, T, scan, shorten
from relief_update import refine


def exact_line(c, errors, halo_left, halo_right):
    # Direct rational Gaussian elimination, not the production inverse formula.
    b = [8*(F(int(code))-e) for code, e in zip(c, errors)]
    b[0] -= halo_left
    b[-1] -= halo_right
    diag = [F(6)]*len(b)
    for i in range(1, len(b)):
        diag[i] -= 1/diag[i-1]
        b[i] -= b[i-1]/diag[i-1]
    result = [F(0)]*(len(b)+1)
    for i in reversed(range(len(b))):
        result[i] = (b[i]-result[i+1])/diag[i]
    return result[:-1]


def frame(row=2048):
    return np.broadcast_to(np.asarray(row, dtype=np.int32), (2, 33, 33)).copy()


def observed(extended):
    x = np.asarray(extended, dtype=np.int64)
    y = x[..., :-2]+6*x[..., 1:-1]+x[..., 2:]
    if (y % 8).any():
        raise ArithmeticError("test requires exact codes")
    return (y//8).astype(np.int32)


def clean_step():
    # Common binary material step at x=16, h=1; projections 15.5 and 16.5.
    x = np.arange(-1, 34)
    data = np.stack([np.where(x >= edge, 3968, 128) for edge in (16, 17)])
    return np.repeat(observed(data)[:, None, :], 33, axis=1)


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z = np.full((33, 33), .125, dtype=np.float64)

    def test_unknown_halos_and_tight_noise(self):
        c = frame()
        coarse, tight = box_bounds(c)
        lo, hi = tight
        self.assertGreater(DET, 2**63)
        self.assertTrue((coarse[0] <= lo).all() and (hi <= coarse[1]).all())
        for left in (0, 4096):
            for right in (0, 4096):
                for sign in (-1, 1):
                    errors = [F(sign*(-1)**j) for j in range(33)]
                    x = exact_line(c[0, 0], errors, left, right)
                    for j, v in enumerate(x):
                        self.assertLessEqual(int(lo[0, 0, j]), v)
                        self.assertLessEqual(v, int(hi[0, 0, j]))
        self.assertGreater(hi[0, 0, 0]-lo[0, 0, 0], 600)
        self.assertLessEqual(hi[0, 0, 16]-lo[0, 0, 16], 6)

    def test_fractional_codes_and_full_error(self):
        row = [F((j*1573) % 4096, 1)+F(1, 7) for j in range(35)]
        values = [(l+6*x+r)/8 for l, x, r in zip(row, row[1:], row[2:])]
        c = frame([int(y)+int(i % 2 == 1) for i, y in enumerate(values)])
        lo, hi = box_bounds(c)[1]
        for j, raw in enumerate(row[1:-1]):
            self.assertTrue(int(lo[0, 0, j]) <= raw <= int(hi[0, 0, j]))
        for code, truth in ((-1, 0), (4097, 4096)):
            lo, hi = box_bounds(frame(code))[1]
            self.assertTrue(np.all(lo == truth) and np.all(hi == truth))

    def test_bad_codes_fail_before_arithmetic(self):
        for val in (-2, 4098, -(2**31), 2**31-1):
            c = frame()
            c[1, -1, -1] = val
            with self.assertRaises(ValueError):
                predict(c, self.z)
        with self.assertRaises(TypeError):
            predict(frame().astype(np.int64), self.z)
        with self.assertRaises(TypeError):
            predict(frame(), self.z.astype(np.float32))
        with self.assertRaises(TypeError):
            predict(frame(), self.z, verified_nonempty=1)
        for init in (self.z[:-1], self.z*np.nan, self.z+70):
            with self.assertRaises(ValueError):
                predict(frame(), init)
        with self.assertRaises(ValueError):
            predict(frame()[:, :, :-1], self.z)

    def test_contradiction_no_unsafe_action(self):
        c = frame(np.where(np.arange(33) % 2, 4096, 0))
        with self.assertRaises(Inconsistent):
            box_bounds(c)
        out = predict(c, self.z, verified_nonempty=True)
        for key in ("guard", "single", "loose"):
            np.testing.assert_array_equal(out[key], self.z)
        self.assertTrue(np.isnan(out["lower"]).all() and np.isnan(out["upper"]).all())

    def test_wrong_kernel_nonempty_example(self):
        # The same codes also arise without blur if the clean boxes equal c.
        ideal = np.where(np.arange(-1, 34) % 2, 4096, 0)
        c = frame(observed(ideal))
        lo, hi = box_bounds(c)[1]
        self.assertTrue(((lo <= ideal[1:-1]) & (ideal[1:-1] <= hi)).all())
        self.assertTrue(((c < lo) | (c > hi))[..., 16].all())
        # A caller without independent optical verification must default to keeping z.
        out = predict(c, self.z)
        np.testing.assert_array_equal(out["guard"], self.z)

    def test_periodic_both_worlds_and_isolated_points(self):
        # Two 4 m periodic materials separated by 2 m with h=+2 or -2.
        ext = np.arange(-1, 34)
        pattern = np.array([128, 128, 3968, 3968])
        worlds = []
        for h, offset in ((2, 0), (-2, 2)):
            data = np.stack([pattern[(ext-s*h//2-offset) % 4] for s in (-1, 1)])
            worlds.append(np.repeat(observed(data)[:, None, :], 33, axis=1))
        np.testing.assert_array_equal(*worlds)
        outer = scan(*box_bounds(worlds[0])[1], shift_m=("1/16", "1/16"))
        for row in outer.rows:
            for p in row:
                for z in (-2*T, 2*T):
                    self.assertTrue(any(a <= z <= b for a, b in p))
        self.assertTrue(any(len(p) > 1 for p in outer.rows[0]))
        z = np.array([[.125, .125, .125]])
        o = Outer(((((-T, -T), (T, T)), ((T, T),), ((0, 0),)),))
        y = shorten(o, z, np.array([[.5, 1.5, -.5]]), verified_nonempty=True)
        np.testing.assert_array_equal(y, [[.125, 1., 0.]])

    def test_public_contract_and_absolute_proposal(self):
        self.assertEqual(str(inspect.signature(predict)),
                         "(codes, initial_m, *, verified_nonempty=False)")
        c, z = clean_step(), self.z.copy()
        reference = refine(c.astype(np.float32)/4096, z.copy(), np.array([[-.5, 0.], [.5, 0.]]),
                           gsd_m=1., steps=40, device="cpu")
        off = predict(c, z)
        on = predict(c, z, verified_nonempty=True)
        self.assertEqual(tuple(on), ("proposal", "half", "loose", "single", "guard", "lower", "upper"))
        for k, a in on.items():
            self.assertEqual(a.shape, (33, 33))
            self.assertEqual(a.dtype, np.float64)
            self.assertTrue(np.isfinite(a).all())
            self.assertFalse(np.shares_memory(a, z))
            self.assertFalse(any(np.shares_memory(a, b) for j, b in on.items() if k != j))
        np.testing.assert_array_equal(on["proposal"], reference["residual_m"])
        np.testing.assert_array_equal(on["half"], (z+on["proposal"])/2)
        for name in ("guard", "single", "loose"):
            np.testing.assert_array_equal(off[name], z)
            self.assertTrue((on[name] >= z).all() and (on[name] <= 1).all())
        self.assertTrue((on["lower"] <= 1).all() and (on["upper"] >= 1).all())
        # A valid interval cannot rescue a GS proposal pointing the wrong way.
        self.assertGreater(on["lower"][16, 16], z[16, 16])
        self.assertLess(on["proposal"][16, 16], z[16, 16])
        self.assertEqual(on["guard"][16, 16], z[16, 16])
        expected = np.maximum(z, np.minimum(on["proposal"], on["lower"]))
        np.testing.assert_array_equal(on["guard"], expected)
        # Independently test both permitted steps with a controlled proposal.
        exact = scan(*box_bounds(c)[1], shift_m=("1/16", "1/16"))
        for target in (.25, 2.):
            value = shorten(exact, z, np.full_like(z, target), verified_nonempty=True)
            self.assertEqual(value[16, 16], min(target, on["lower"][16, 16]))
        for name in ("lower", "upper", "proposal", "half"):
            np.testing.assert_array_equal(on[name], off[name])
        np.testing.assert_array_equal(c, clean_step())
        np.testing.assert_array_equal(z, self.z)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    unittest.main()
