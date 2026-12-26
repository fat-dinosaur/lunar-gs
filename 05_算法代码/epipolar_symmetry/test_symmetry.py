"""Independent checks of the geometry, continuous null, derivatives and retained cases."""
import json
import math
import unittest

from analyze import decision, mm, read, single, subset, summary
from stimuli import (DIRS, HERE, PERIODS, PITCH, PRIMARY, bases, design, geometry, grid,
                     metadata, np, observations, radiance, region, waves)
from stress import digest, rms, unpack, verify


def gaussian(a):
    # Integer grid in the interior. Taps at distance 2 have zero weight.
    w = math.exp(-.5/.6**2)
    for d in (0, 1):
        a = (a+w*(np.roll(a, 1, axis=d)+np.roll(a, -1, axis=d)))/(1+2*w)
    return a


class Symmetry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        verify()
        cls.rows = read()
        cls.fd = read("derivatives.csv")
        cls.meta = metadata()
        cls.vec = bases(cls.meta)
        cls.specs = design()
        cls.cores = {k: unpack(v) for k, v in json.loads((HERE/"cores.json").read_bytes()).items()}

    def test_no_dropped_arms(self):
        self.assertEqual(len(self.specs), 620)
        self.assertEqual(len(self.rows), 620)
        self.assertEqual(len(self.fd), 144)
        self.assertEqual(len(self.cores), 96)
        self.assertEqual(len(read("pairs.csv")), 36)
        for i, (item, row) in enumerate(zip(self.specs, self.rows)):
            self.assertEqual(row["id"], f"S{i:03d}")
            for k, v in item.items():
                self.assertEqual(row[k], str(v))
        self.assertEqual(len(subset(self.rows, family="period")), len(PERIODS)*3*6)

    def test_geometry(self):
        self.assertEqual(self.meta, json.loads((HERE/"geometry.json").read_bytes())["meta"])
        for name, d in self.vec.items():
            if name in self.meta:
                v = self.meta[name]["views"]
                for x in v:
                    self.assertLess(np.linalg.det(x["J_px_per_m"]), 0)
                    np.testing.assert_allclose(np.array(x["J_px_per_m"]) @ x["slope"], x["b_px_per_m"],
                                               rtol=0, atol=1.e-13)
                self.assertGreater(d[0], 0)
                self.assertGreater(d[1], 0)
                self.assertLess(d[1], .1*d[0])
            else:
                self.assertAlmostEqual(np.linalg.norm(d), .8)

    def test_continuous_inverse(self):
        p = grid(48)
        for spec in self.specs:
            if spec["family"] != "main":
                continue
            e, n, slopes = geometry(spec, self.vec)
            self.assertAlmostEqual(float(e @ n), 0.)
            h = .4*np.sin(2*np.pi*(p@n)/11)
            for s in slopes:
                q = p+s*h[..., None]/PITCH
                back = q-s*(.4*np.sin(2*np.pi*(q@n)/11))[..., None]/PITCH
                np.testing.assert_allclose(back, p, rtol=0, atol=1.e-13)
                np.testing.assert_allclose(radiance(spec, q, e, n), radiance(spec, p, e, n),
                                           rtol=0, atol=1.e-13)
            self.assertLess(max(waves(spec)[0]), .16)

    def test_no_resampling(self):
        for i in range(4):
            def image(key, family):
                spec, = (s for s in self.specs if s["family"] == family and
                         s["axis"] == key and s["phase"] == i)
                return observations(spec, self.vec)[0]
            np.testing.assert_allclose(np.rot90(image("H", "main"), -1, (1, 2)), image("V", "main"),
                                       rtol=0, atol=1.e-14)
            for k in DIRS:
                np.testing.assert_array_equal(region(image(k, "large"), 48), image(k, "main"))
                np.testing.assert_array_equal(region(image(k, "mask")), region(image(k, "main")))

    def test_directional_derivative_split(self):
        for spec in self.specs:
            if spec["family"] != "main":
                continue
            j = spec["phase"]
            e, n, _ = geometry(spec, self.vec)
            c = observations(spec, self.vec)[0][0]
            v = np.cos(2*(2*np.pi*(grid(48)@n)/6.5+PRIMARY[j, 0]))
            pred = math.tanh(.25)/PITCH*(gaussian(c*v)-gaussian(c)*gaussian(v))
            common = rms(region(pred))
            grad = float(np.mean(region(pred)*region(gaussian(c)-c)))
            for eps in (.001, .0001):
                def meas(mode):
                    return single(self.fd, mode=mode, phase=j, eps_m=eps, axis=spec["axis"])
                full, depth, mass = (meas(k) for k in ("forward", "depth_only", "mass"))
                for r in (full, depth):
                    self.assertAlmostEqual(float(r["rms_shared_per_m"]), common, delta=1.e-9)
                    self.assertAlmostEqual(float(r["derivative_half_mse_per_m"]), grad, delta=1.e-10)
                self.assertLess(float(mass["rms_shared_per_m"]), 1.e-10)
                self.assertLess(float(depth["rms_opposite_per_m"]), 1.e-10)
                self.assertAlmostEqual(float(full["rms_opposite_per_m"]),
                                       float(mass["rms_opposite_per_m"]), delta=1.e-9)

    def test_original_and_controls(self):
        for row in self.rows:
            if row["id"] in self.cores:
                v = self.cores[row["id"]]
                self.assertAlmostEqual(float(v.std()), float(row["sd_m"]), delta=1.e-14)
                self.assertAlmostEqual(rms(v), float(row["rms_m"]), delta=1.e-14)
                main = single(self.rows, family="main", phase=row["phase"], axis=row["axis"])
                self.assertEqual(main["input_sha256"], row["input_sha256"])
            if row["family"] == "replica":
                self.assertLess(float(row["minus_main_full_max_m"]), 1.e-5)
            if row["family"] == "regularizer" or row["steps"] == "0":
                self.assertEqual(mm(row), 0.)

    def test_weak_signal(self):
        for axis in DIRS:
            zero = subset(self.rows, family="weak", signal=0., axis=axis)
            self.assertEqual(len(zero), 3)
            # The exact inverse changes operation order. Check each archived float64
            # hash first, then compare at the float32 precision consumed by _fit.
            images = []
            for row in zero:
                spec = self.specs[int(row["id"][1:])]
                imgs, s, err = observations(spec, self.vec)
                self.assertEqual(row["input_sha256"],
                                 digest(imgs.astype("<f8").tobytes()+s.astype("<f8").tobytes()))
                self.assertLess(err, 1.e-12)
                images.append(imgs)
            for x in images:
                self.assertLess(np.max(abs(x-images[0])), 1.e-12)
                np.testing.assert_array_equal(x.astype("<f4"), images[0].astype("<f4"))
            self.assertEqual(len({r["height_sha256"] for r in zero}), 1)
            for ratio in (.02, .1, .3, 1.):
                a, b = (single(self.rows, family="weak", signal=ratio, axis=axis, height=h) for h in (.4, -.4))
                self.assertGreater(float(a["pair_rms"]), 0.)
                self.assertEqual(a["pair_rms"], b["pair_rms"])
                pair = single(read("pairs.csv"), family="weak", signal=ratio, axis=axis)
                self.assertAlmostEqual((float(a["mean_m"])-float(b["mean_m"]))/.8,
                                       float(pair["odd_gain"]), delta=1.e-12)

    def test_denominator(self):
        # Fabricate both outcomes. A refusal or a threshold tie cannot pass.
        trial = [dict(r, core_valid="576", core_usable="576", sd_m="0.002" if r["family"] == "main" else "0")
                 for r in self.rows if r["family"] in ("main", "regularizer")]
        self.assertTrue(decision(trial)["primary"])
        single(trial, axis="D", family="main", phase=0)["core_usable"] = "575"
        self.assertTrue(decision(trial)["primary"])
        single(trial, axis="D", family="main", phase=1)["sd_m"] = "0.001"
        self.assertFalse(decision(trial)["primary"])

    def test_recalculate(self):
        for name, data in summary().items():
            self.assertEqual((HERE/name).read_bytes(), data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
