"""Analytical and protocol checks. Never open the synthetic split here."""
import unittest
import numpy as np
import torch
from protocol import HERE, hashes
from relief_adaptive import adaptive as gate
from evaluate import score


def plane(n=37):
    y, x = np.mgrid[:n, :n]
    slopes = np.array([[-.33, -.006], [.17, .018]])
    frames = np.stack([.5+.1*np.sin(.75*(x-a)-.2*(y-b))+.05*np.cos(.4*(x-a)+.32*(y-b))
                       for a, b in slopes])
    return frames, np.zeros_like(x, dtype=float), slopes


class Gate(unittest.TestCase):
    def test_raw_split(self):
        rng = np.random.default_rng(53)
        im, z, slopes = plane()
        for split in (0, 1):
            for p in (0, 1):
                alt = im.copy()
                view = alt[:, (1-p)::2] if split == 1 else alt[:, :, (1-p)::2]
                view[:] = rng.normal(size=view.shape)
                a, b = [gate._fold(data, z, slopes, 2., split, p) for data in (im, alt)]
                for first, second in zip(a, b):
                    np.testing.assert_array_equal(first, second)
                # The held-out score is allowed to change.
                other = [gate._fold(data, z, slopes, 2., split, 1-p)[0] for data in (im, alt)]
                self.assertGreater(np.max(np.abs(other[0]-other[1])), .001)

    def test_reliability(self):
        im, z, s = plane()
        a = gate.evidence(im, z, s)
        b = gate.evidence(im[::-1], z, s[::-1])
        np.testing.assert_allclose(a["weight"], b["weight"], atol=1.e-10)
        self.assertGreater(a["weight"][15:22, 15:22].mean(), .9)
        for image, geom in ((im*0, s), (im*np.nan, s), (im, s*0)):
            result = gate.evidence(image, z, geom)
            self.assertFalse(result["weight"].any())
            self.assertFalse(result["simple"].any())
        im[:, 14:20, 12:25] = np.nan
        z[10, 21] = np.nan
        d = gate.evidence(im, z, s)
        for y, x in [(10, 21), (16, 16), (0, 17)]:
            self.assertFalse(d["safe"][y, x])
            self.assertEqual(d["weight"][y, x], 0.)

    def test_blocks(self):
        rng = np.random.default_rng(802)
        v = rng.random((31, 31)) > .2
        g = rng.random(v.shape)
        base = np.ones_like(g)
        d = gate._blocks(g, base, g, v)
        window = np.s_[8:23, 8:23]
        self.assertAlmostEqual(d["support"][15, 15], v[window].mean())
        self.assertAlmostEqual(d["gain"][15, 15], g[window][v[window]].mean())
        g[:] = .05
        v[:] = True
        d = gate._blocks(g, base, g, v)
        self.assertAlmostEqual(d["weight"][15, 15], .05/(.25*1.0004), places=7)
        self.assertEqual(d["simple"][15, 15], 0.)
        self.assertFalse(gate._blocks(-g, base, g, v)["weight"].any())

    def test_all_methods_and_api(self):
        im, z, s = plane()
        z[13, 13] = np.nan
        im[0, 8:10, 15] = np.nan
        before = hashes(dict(im=im, z=z, s=s))
        result = gate.compare(im, z, s)
        self.assertEqual(hashes(result), hashes(gate.compare(im, z, s)))
        for m in ("gs", "inv"):
            out = gate.refine(torch.from_numpy(im), z, s, method=m)
            np.testing.assert_array_equal(out["residual_m"], result["adaptive_"+m])
            self.assertTrue(np.isnan(out["residual_m"][13, 13]))
            self.assertLessEqual(np.nanmax(abs(out["delta_m"])), 2.5)
            fixed = out["weight"] == 0.
            np.testing.assert_array_equal(out["residual_m"][fixed], z[fixed])
        self.assertEqual(before, hashes(dict(im=im, z=z, s=s)))
        with self.assertRaises(TypeError):
            gate.refine(im, z, s, target=z)
        with self.assertRaises(ValueError):
            gate.refine(im, z, s, device="cuda")
        with self.assertRaises(ValueError):
            gate.refine(im, z, s, method="anything")

    def test_score_origin(self):
        y, x = np.mgrid[-24:25, -24:25]
        r = np.hypot(x, y)/7
        z = np.zeros_like(r)
        a = score(z+3, z, r)
        self.assertEqual((a["mae_m"], a["local_m"], a["depth_m"]), (3., 0., 0.))
        b = score(x*.5, z, r)
        self.assertAlmostEqual(b["local_m"], .75)
        z[r <= .35] = -1.
        c = score(z*0, z, r)
        self.assertEqual(c["depth_bias_m"], -1.)
        self.assertEqual(c["depth_m"], 1.)
        self.assertEqual(c["true_depth_m"], 1.)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
