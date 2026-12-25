"""Analytic input checks for the optional NaN geometry wrapper only."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relief_inverse import refine as inverse
from relief_inverse.masked import refine
from relief_update import refine as forward


class MissingSlopes(unittest.TestCase):
    def test_dense_and_global_masks(self):
        y, x = np.mgrid[:97, :97]
        images = np.stack([np.sin(x*.7+y*.3), np.cos(y*.2+x*.4)])
        images[0, 10, 11] = np.nan
        z = np.full(x.shape, 1.2)
        z[44, 45] = np.nan
        s = np.array([[-.3, -.1], [.1, .03]])
        field = np.broadcast_to(s[:, None, None], (2, 97, 97, 2)).copy()
        field[1, 42:46, 44:48, 1] = np.nan
        missing = np.isnan(field).any(axis=(0, 3))
        for fn in (inverse, forward):
            common = dict(solver=fn, steps=3)
            finite = refine(images, z, s, **common)
            for key, a in fn(images, z, s, steps=3).items():
                np.testing.assert_array_equal(finite[key], a)
            out = refine(*map(torch.as_tensor, (images, z, field)), **common)
            self.assertTrue(out["valid"].any())
            self.assertFalse(out["valid"][missing].any() or out["usable"][missing].any())
            np.testing.assert_array_equal(out["init_m"], z)
            np.testing.assert_array_equal(out["residual_m"][missing], z[missing])
            np.testing.assert_array_equal(out["delta_m"], out["residual_m"]-z)
            if fn is inverse:
                self.assertFalse(out["matched"][missing].any())
                self.assertTrue(np.isnan(out["warped"][:, missing]).all())
                self.assertTrue((out["inverse_weight"][:, missing] == 0).all())
            empty = refine(images, z, [[np.nan, 0.], [-.1, .3]], **common)
            self.assertFalse(empty["valid"].any())
            np.testing.assert_array_equal(empty["residual_m"], z)
        self.assertEqual(np.isnan(field).sum(), 16)
        self.assertEqual(np.isnan(z).sum(), 1)


if __name__ == "__main__":
    unittest.main()
