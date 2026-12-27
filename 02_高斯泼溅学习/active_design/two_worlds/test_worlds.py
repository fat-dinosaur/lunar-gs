"""Small independent checks. No task samples, generator, or official scoring code."""
import itertools
import json
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

import bounds as b
import geometry as g
import paired as p


class Tests(unittest.TestCase):
    def test_local_metric(self):
        # A direct least-squares solution in each full 5x5 window, including edges.
        z = g.tone(6, 4) + .002*g.E*g.S + .2*g.E + 3
        cover = np.convolve(np.ones(61), np.ones(5))
        shares = 1/np.outer(cover, cover)
        X = np.column_stack([t[:5, :5].ravel() for t in (np.ones_like(z), g.S, g.E)])
        energy = 0.
        for i, j in itertools.product(range(61), repeat=2):
            root = np.sqrt(shares[i:i+5, j:j+5].ravel())
            v = root*z[i:i+5, j:j+5].ravel()
            A = root[:, None]*X
            r = v-A@np.linalg.lstsq(A, v, rcond=None)[0]
            energy += r@r
        self.assertAlmostEqual(energy/g.N**2, g.rms(z)**2, places=12)
        self.assertLess(np.max(abs(g.gram(g.S))), 1e-16)
        self.assertTrue(np.allclose(g.plane(-z), -g.plane(z), atol=1e-11, rtol=0))
        self.assertTrue(np.allclose(g.plane(z+g.E), g.plane(z)+g.E, atol=1e-10, rtol=0))

    def test_distance(self):
        I = np.eye(g.N)
        K = sum(c*np.roll(I, j, axis=0) for j, c in enumerate([1, 6, 16, 6, 1], -2))
        v = g.tone(13, 2) + .3*g.crater()
        for t in (0, 1):
            L = (.975*K@v@K@K/np.sqrt(330*201670) if t else .65*K@v@K/330)
            self.assertAlmostEqual(g.distance(L, t), np.linalg.norm(v), places=11)
        self.assertAlmostEqual(np.sqrt((g.noise_sd()**2).mean()), .975)
        self.assertAlmostEqual(np.sqrt((g.noise_sd(.5)**2).mean()), np.hypot(.65,.975)/np.sqrt(2))
        d = g.distance(g.tone())
        self.assertAlmostEqual(d, 65/(np.sqrt(2)*g.spectrum(13, 0)))

    def test_family_and_orthogonality(self):
        modes, miss = b.modes()
        self.assertEqual(len(modes), 304)
        self.assertGreater(miss, .05)
        arrays = []
        for ky, kx, sine, q, length, cap in modes:
            u = g.tone(ky, kx, sine)
            arrays.append(u*np.sqrt(2)/65)
            self.assertGreater(cap, .1)
            self.assertAlmostEqual(q, g.distance(.001*u/g.rms(u)), places=12)
            # Render one pair from six equal waves. Remaining ten pairs cancel.
            phi = np.arccos(.1/cap)
            wave = 2*np.pi*(kx*g.E+ky*g.S)/(length*np.hypot(kx, ky)) - sine*np.pi/2
            field = (np.cos(wave+phi)+np.cos(wave-phi))*g.rough_limit(length)/2
            self.assertLess(np.max(abs(field-.1*u/g.rms(u))), 2e-14)
        A = np.reshape(arrays, (len(modes), -1))
        self.assertLess(np.max(abs(A@A.T-np.eye(len(modes)))), 3e-14)

    def test_clipped(self):
        for q, t in ((.04, 2), (2.1, 3.5), (4.96, 3)):
            def moment(k):
                f = lambda z: norm.pdf(z)*(np.exp(-q*q/2)*np.cosh(q*min(z, t)))**k
                return 2*(quad(f, 0, t)[0]+quad(f, t, 15)[0])
            m, v = b.clipped(q, t)
            self.assertAlmostEqual(m, moment(1), places=11)
            self.assertLess(abs(v - (moment(2)-m*m)), 1e-9)

    def test_partial_overlap(self):
        # A single shared cut on scores; restriction to the conflict strip.
        a, delta, k = .05, .5, .25
        safe = norm.cdf(-k-delta)
        lo = norm.ppf(norm.cdf(delta-k)-a)
        self.assertGreater(lo, -k)
        self.assertGreater(safe, b.power(delta, a))
        bound = safe+norm.cdf(-k)-norm.cdf(lo-delta)
        self.assertGreater(bound, safe)
        self.assertLess(bound, norm.cdf(-k))

    def test_h2_without_honesty(self):
        v = g.tone()/g.rms(g.tone())
        for s in (1, -1):
            x, base = s*.01*v, .03*v
            z = np.zeros_like(v)
            align = g.gram(v)*s
            self.assertTrue(np.all(g.losses(z, x, align) < .26*g.losses(base, x, align)))
            self.assertGreater(abs(g.inner(align, base-x))-.01, .001)
            self.assertEqual(g.inner(align, z-base) > 0, s < 0)

    def test_conditional(self):
        for d in (.083465897, .8, 2., 3., 4.):
            q = 10.**b.conditional_log10(d, .05)
            ratio = b.power(d, .05*q)/q
            if q < 1:
                self.assertAlmostEqual(ratio, .95, places=8)
            else:
                self.assertGreaterEqual(ratio, .95)

    def test_selective_frontier_discrete(self):
        # All 81 deterministic actions, symmetrized. Their convex hull contains
        # the optimum under two equal error budgets. One x allows only the less likely sign.
        p1 = np.array([.02, .17, .23, .58])
        p0 = p1[::-1]
        allowed = np.array([True, True, True, False])
        z = np.log(p1/p0)
        right, wrong = p.winning(z, allowed, allowed[::-1])
        choices = []
        for pol in itertools.product([-1, 0, 1], repeat=4):
            pos, neg = np.array(pol) == 1, np.array(pol) == -1
            if np.any(pos & ~allowed) or np.any(neg & ~allowed[::-1]):
                continue
            choices.append(((p0@pos+p1@neg)/2, (p1@pos+p0@neg)/2))
        for alpha in (.01, .1, .2, .4, .8):
            brute = max(gain for err, gain in choices if err <= alpha)
            for (e, v), (f, w) in itertools.product(choices, repeat=2):
                if e <= alpha < f:
                    brute = max(brute, v+(w-v)*(alpha-e)/(f-e))
            greedy, money = 0., alpha
            for cut in sorted(set(right[np.isfinite(right)]), reverse=True):
                ec, vc = p1@(wrong == cut), p1@(right == cut)
                fraction = min(1., money/ec)
                greedy += fraction*vc
                money -= fraction*ec
            self.assertAlmostEqual(greedy, brute)

    def test_record(self):
        curves = json.loads((p.HERE/"paired.json").read_bytes())
        for row in curves["signs"]:
            for k in ("two", "six"):
                for d in row[k]["bounds"].values():
                    self.assertLessEqual(max(d["low"], d["fixed_rule_lower"]),
                                         min(d["high"], d["pure_test_cap"]))
        self.assertEqual(json.loads(b.run()), json.loads((b.HERE/"bounds.json").read_bytes()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
