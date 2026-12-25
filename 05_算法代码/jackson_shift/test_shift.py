"""Artificial-only unit, counterexample, end-to-end and witness replay checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .bounds import PAIRS, envelope, extrema, combined, geometry
from .inputs import AXIS, MID, ORBITS, _encode
from .score import shift_summary
from .synthetic import artificial, HERE, SEED

X, Y = (v.ravel() for v in np.meshgrid(AXIS, AXIS))


def pair_tables(a, b, w=1.):
    arr = np.zeros((1, 10, 289))
    arr[0, 2], arr[0, 3] = a, b
    return envelope(geometry(3), arr, np.array([w]), np.zeros((1, 10)))


class Analytical(unittest.TestCase):
    def test_nodes_and_order(self):
        for r, n in ((3, 49), (6, 197)):
            g = geometry(r)
            self.assertEqual((len(g.nodes), g.nodes[0]), (n, MID))
            self.assertEqual(set(g.nodes), set(np.flatnonzero(np.hypot(X, Y) <= r)))
            self.assertTrue(np.isin(g.nodes, g.tri).all())

    def test_common_vs_independent(self):
        g = geometry(3)
        pieces = [pair_tables(2.+s*.2*X, 1.8, .5) for s in (1, -1)]
        np.testing.assert_allclose(combined(g, pieces, True)[:, 0], [.2, .2], atol=1.e-12)
        np.testing.assert_allclose(combined(g, pieces, False)[:, 0], [-.4, .8], atol=1.e-12)
        # Separate method extrema or separate endpoint offsets would allow a false reversal.
        np.testing.assert_allclose(extrema(g, pair_tables(2.+.2*X, 1.8+.2*X))[:, 0], [.2, .2])
        self.assertLess((2.-.6)-(1.8+.6), 0)
        a, b = .2*X, .2*X+.15
        np.testing.assert_allclose(extrema(g, pair_tables(b-a, .1))[:, 0], [.05, .05])
        self.assertLess(abs(b[MID]-a[MID+1])-.1, 0.)

    def test_zeros_caps_and_signs(self):
        g = geometry(3)
        d = X-.21
        for sign in (-1, 1):
            a, b = sign*(5+d), 2.2+.5*d
            m = extrema(g, pair_tables(a, b))[:, 0]
            self.assertLess((np.minimum(abs(a), 5)-abs(b))[g.nodes].max(), 2.8)
            self.assertGreaterEqual(m[1]+1.e-12, 2.8)
            self.assertLessEqual(m[0], 1.195+1.e-12)
        self.assertLessEqual(extrema(g, pair_tables(d, 0))[0, 0], 1.e-12)
        np.testing.assert_allclose(extrema(g, pair_tables(d, -d))[:, 0], 0., atol=1.e-12)
        np.testing.assert_allclose(extrema(g, pair_tables(13.+X, 2.))[:, 0], [3., 3.])

    def test_disk_not_square(self):
        g = geometry(3)
        h = extrema(g, pair_tables(2.+.1*X+.2*Y, 1.))[:, 0]
        np.testing.assert_allclose(h, [1-3*np.hypot(.1, .2), 1+3*np.hypot(.1, .2)], atol=1.e-12)

    def test_random_interiors_with_allowance(self):
        rng = np.random.default_rng(SEED)
        for radius in (3, 6):
            g = geometry(radius)
            for i in range(6):
                x = rng.normal(0., 6., (9, 10, 289))
                err = rng.random((9, 10))*.11
                w = rng.uniform(size=9)
                w /= w.sum()
                lo, hi = extrema(g, envelope(g, x, w, err))
                theta = rng.random(800)*(2*np.pi)
                length = radius*np.sqrt(rng.random(800))
                length[:100] = radius
                east = 8+length*np.cos(theta)/.75
                south = 8+length*np.sin(theta)/.75
                c, r = np.minimum(15, east.astype(int)), np.minimum(15, south.astype(int))
                u, v = east-c, south-r
                k = 17*r+c
                z = ((1-np.maximum(u, v))*x[:, :, k]+np.minimum(u, v)*x[:, :, k+18]
                     +abs(u-v)*x[:, :, k+np.where(u < v, 17, 1)])
                z += err[:, :, None]*rng.choice([-1., 1.], z.shape)
                risks = np.einsum("i,ijk->jk", w, np.minimum(5., abs(z)))
                for j, (a, b) in enumerate(PAIRS):
                    q = risks[a]-risks[b]
                    self.assertTrue(q.min() >= lo[j]-1.e-12 and q.max() <= hi[j]+1.e-12)


def replay(root, rows, refs, out):
    """Rebuild all lattice objectives directly by edge, outside the production reader."""
    contributions = np.zeros((16, 289, 7))
    coverage = np.zeros((16, 289))
    costs = np.zeros(10)
    for row in rows:
        pos = row["binding"]["position"]
        g = ORBITS.index(pos["orbit"])
        with np.load(root/"out"/pos["key"]/"pressure.npz", allow_pickle=False) as f:
            z = f["disc_m"].reshape(-1, 10, 289)
            valid = f["full"].reshape(-1, 289)
        for j, s in enumerate(row["spots"]):
            if s["common"]["disc_full"]:
                z[j, :, 144] = s["common"]["disc_m"]
        for edge in row["same_edges"]:
            a, b = edge["key_a"], edge["key_b"]
            i, j = pos["point_keys"].index(a), pos["point_keys"].index(b)
            inv = edge["inv_weight"]
            if refs[a] is None or refs[b] is None:
                costs += 5/inv
                continue
            good = valid[i] & valid[j]
            coverage[g] += good/inv
            c = np.where(good, np.minimum(5., abs(z[j]-z[i]-(refs[b]-refs[a])*.001)), 5.)
            costs += c[:, 144]/inv
            for q, (m, n) in enumerate(((2, 3), (2, 8), (7, 8), (9, 8), (3, 8), (6, 8), (1, 8))):
                contributions[g, :, q] += (c[m]-c[n])/inv
    np.testing.assert_allclose(out["nominal"]["risk_m"], costs, atol=1.e-12)
    np.testing.assert_allclose(out["nominal"]["gain_m"], contributions[:, 144].sum(axis=0), atol=1.e-12)
    for rad, z in out["radii"].items():
        inside = np.hypot(X, Y) <= float(rad)
        for mode in ("single_disk", "orbit_disk"):
            c = contributions if mode == "orbit_disk" else contributions.sum(axis=0, keepdims=True)
            cover = coverage if mode == "orbit_disk" else coverage.sum(axis=0, keepdims=True)
            for name, op in (("min", np.min), ("max", np.max)):
                node = z[mode]["service_nodes"][name]
                expected = op(c[:, inside], axis=1).sum(axis=0)
                np.testing.assert_allclose(node["gain_m"], expected, atol=1.e-12)
                for q, indices in enumerate(node["index"]):
                    assert len(indices) == len(c) and all(inside[indices])
                    idx = np.arange(len(c))
                    np.testing.assert_allclose(expected[q], c[idx, indices, q].sum(), atol=1.e-12)
                    np.testing.assert_allclose(node["weight"][q], cover[idx, indices].sum(), atol=1.e-12)


class PublicAPI(unittest.TestCase):
    def test_batch_and_rejections(self):
        with TemporaryDirectory(dir=HERE, prefix="synthetic-") as tmp:
            root = Path(tmp)
            rows, refs = artificial(root)
            first = rows[0]
            with self.assertRaises(ValueError):
                shift_summary(root, rows[:-1], refs)
            with self.assertRaises(ValueError):
                shift_summary(root, rows, {**refs, next(iter(refs)): False})
            for obj, k, bad in ((first["same_edges"][0], "inv_weight", 1),
                                (first["files"]["pressure.npz"], "sha256", "0"*64),
                                (first["files"]["pressure.npz"]["arrays"], "disc_m", "1"*64),
                                (first["spots"][0]["common"], "disc_m", [0.]*10),
                                (first["spots"][0]["pressure"]["3"], "nodes_full", 0)):
                old = obj[k]
                obj[k] = bad
                with self.assertRaises(ValueError):
                    shift_summary(root, rows, refs)
                obj[k] = old
            # Nonzero signed receipt-vs-node difference within the public tolerance.
            first["spots"][0]["common"]["disc_m"][2] += 5.e-7
            out = shift_summary(root/"out", rows, refs)
            self.assertLess(len(_encode(out)), 90000)
            replay(root, rows, refs, out)
            for radius, r in out["radii"].items():
                w = dict(zip(out["weight_fields"], r["weights"], strict=True))
                self.assertTrue(0 < w["core"] < w["nominal"] < w["reference"] < 1.)
                self.assertAlmostEqual(w["lost_nominal_to_core"], w["nominal"]-w["core"])
                # The artificial southern boundary is inclusive at -3 m.
                self.assertEqual(r["orbit_disk"]["max_lost_weight_nodes"] > 0, radius == "6")
                self.assertGreater(r["orbit_disk"]["max_recovered_weight_nodes"], 0)
                self.assertTrue(r["orbit_disk"]["service_node_reversal"][0])

    def test_no_reference(self):
        with TemporaryDirectory(dir=HERE, prefix="synthetic-") as tmp:
            root = Path(tmp)
            rows, refs = artificial(root, "full")
            out = shift_summary(root, rows, dict.fromkeys(refs))
            np.testing.assert_allclose(out["nominal"]["risk_m"], 5., atol=1.e-12)
            for r in out["radii"].values():
                for mode in ("single_disk", "orbit_disk"):
                    np.testing.assert_array_equal(r[mode]["service_outer_m"], np.zeros((2, 7)))
                    np.testing.assert_array_equal(r[mode]["latent_outer_m"], [[-5.]*7, [5.]*7])
                    self.assertFalse(any(r[mode]["service_node_reversal"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
