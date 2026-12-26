"""Standalone artificial checks. No dependency on a predictor or generator."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape import summarise

KEYS = ("truth_detail_rms_m", "aligned_detail_m", "unmatched_rms_m", "detail_rmse_m")
S, E = (np.indices((65, 65), dtype=float) - 32) * 1.5
X = np.cos(2*np.pi*E/9)
Z = np.sin(2*np.pi*S/10.5)
A = 5.75 + .4*S - .3*E
B = -9.36 + 1.2*E - .37*S


def values(x, y):
    rec = summarise(x, y)
    if tuple(rec) != KEYS or not all(type(f) is float and math.isfinite(f) for f in rec.values()):
        raise AssertionError("invalid scalar contract")
    return np.array(list(rec.values()))


def reference(x, y):
    """Separate weighted lstsq for each patch. Compute R directly from differences."""
    grid = np.stack([x, y], axis=-1)
    coverage = np.zeros_like(x)
    for i, j in np.ndindex(61, 61):
        coverage[i:i+5, j:j+5] += 1
    total = np.zeros_like(coverage)
    blocks = []
    for i, j in np.ndindex(61, 61):
        idx = np.s_[i:i+5, j:j+5]
        share = 1/coverage[idx]
        total[idx] += share
        w = np.sqrt(share).reshape(25, 1)
        mat = w*np.column_stack([np.ones(25), S[idx].ravel(), E[idx].ravel()])
        z = w*grid[idx].reshape(25, 2)
        blocks.append(z - mat @ np.linalg.lstsq(mat, z, rcond=None)[0])
    np.testing.assert_allclose(total, 1., rtol=0., atol=8e-16)
    u, v = (np.concatenate(blocks)/65).T
    a = np.linalg.norm(u)
    b = (u @ v)/a
    return a, b, np.linalg.norm(v-b*u/a), np.linalg.norm(v-u)


class Cases(unittest.TestCase):
    def test_independent_projection(self):
        x, y = X+Z+.001*E*S+A, B+np.sign(E+S*2)
        x[0, 0] += 3
        y[-1, 0] -= 8
        np.testing.assert_allclose(values(x, y), reference(x, y), rtol=0, atol=2e-14)

    def test_scale_sign_and_nuisance(self):
        a = values(X, X)[0]
        for k in (-1., 0., .5, 1., 1.5):
            np.testing.assert_allclose(values(X+A, k*X+B), [a, k*a, 0, abs(1-k)*a],
                                       rtol=0, atol=2e-14)

    def test_flat_and_weak(self):
        np.testing.assert_array_equal(values(A, B), 0.)
        r = values(X, A)[0]
        np.testing.assert_allclose(values(A, X+B), [0., 0., r, r], rtol=0, atol=2e-14)
        for k in (1.e-200, 1.e-8, 1.e150):
            np.testing.assert_allclose(values(k*X, -k*X)/k, [r, -r, 0., 2*r], rtol=0, atol=2e-14)
        self.assertGreater(values(A+1.e-8*X, B)[0], 0.)

    def test_orthogonal_and_translation(self):
        a, c = values(X, X)[0], values(Z, Z)[0]
        for sign in (-1., 1.):
            np.testing.assert_allclose(values(X, .25*X+sign*Z), [a, .25*a, c, np.hypot(.75*a, c)],
                                       rtol=0, atol=2e-14)
        # Local detail is phase-sensitive. A quarter wave shift of an even wave is odd.
        y = np.cos(2*np.pi*E/6)
        delayed = np.cos(2*np.pi*(E-1.5)/6)
        _, b, c, _ = values(y, delayed)
        self.assertLess(abs(b), 2e-14)
        self.assertGreater(c, .1)

    def test_energy_and_symmetry(self):
        x, y = X+Z, np.tanh((S-E)/3.)
        a, b, c, r = values(x, y)
        self.assertAlmostEqual(r**2, (a-b)**2+c**2)
        self.assertAlmostEqual(r, values(y, x)[3])
        self.assertLessEqual(r, np.sqrt(np.mean((x-y)**2)))
        for transform in (np.flipud, np.fliplr, np.transpose, np.rot90):
            np.testing.assert_allclose(values(transform(x), transform(y)), [a,b,c,r], rtol=0, atol=2e-14)

    def test_boundaries_and_inputs_unchanged(self):
        x = np.zeros_like(X)
        x[0, 0] = 1.
        x.flags.writeable = False
        y = np.asfortranarray(Z)
        copy = y.copy()
        a, _, _, _ = values(x, y)
        self.assertTrue(0 < a < 1/65)
        np.testing.assert_array_equal(y, copy)
        self.assertFalse(x.flags.writeable)
        np.testing.assert_allclose(values(x[:, ::-1], y[:, ::-1]), values(x, y), rtol=0, atol=2e-14)

    def test_invalid(self):
        for z in (X[:64], X[None, ...], X.astype(complex), X.astype(bool), np.ma.array(X),
                  np.full_like(X, np.nan), np.full_like(X, np.inf)):
            for a, b in ((X, z), (z, X)):
                with self.assertRaises(ValueError):
                    summarise(a, b)


if __name__ == "__main__":
    unittest.main()
