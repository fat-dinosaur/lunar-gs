"""Analytic controls. No imagery, terrain, SPICE, optimizer, or reconstruction inputs."""
import json
import unittest

from instrument import (CONFIG, HERE, SET, compand_code0, echo, jitter, np,
                        post_sample, presample, readout)


class AnalyticChecks(unittest.TestCase):
    def test_code0(self):
        codes, centers, widths = compand_code0()
        self.assertEqual(codes[[0, 31, 32, 135, 136, 542, 543, 2206, 2207, 4095]].tolist(),
                         [0, 15, 16, 41, 42, 92, 92, 196, 196, 255])
        self.assertEqual(widths.sum(), 4096)
        for j in (0, 41, 92, 196, 255):
            idx = np.flatnonzero(codes == j)
            self.assertEqual((idx[0]+idx[-1])/2, centers[j])

    def test_readout(self):
        def sample():
            return readout(np.linspace(0, 4095, 2500), np.random.default_rng(7))
        raw, encoded, dec = sample()
        self.assertTrue(np.all(raw >= 0) and np.all(raw <= 4095))
        self.assertEqual(encoded.dtype, np.uint8)
        self.assertTrue(np.array_equal(sample()[2], dec))
        with self.assertRaises(ValueError):
            readout([-1., 1.], np.random.default_rng(7))

    def test_alias(self):
        for sigma in CONFIG["psf_sigma_px"]:
            self.assertAlmostEqual(post_sample(0., sigma), 1.)
            self.assertAlmostEqual(post_sample(.75, sigma), post_sample(.25, sigma))
            self.assertGreater(post_sample(.75, sigma), presample(.75, False))
        for f in SET["response_cpp"]:
            for direction in False, True:
                x = presample(f, direction)
                self.assertLess(abs(x-presample(f, direction, 32)), .0002)
                self.assertLess(abs(x-presample(f, direction, 32)),
                                abs(x-presample(f, direction, 8)))

    def test_echo(self):
        a = np.zeros(32)
        a[6] = 1
        for d in SET["raw_echo_fraction"]:
            b = echo(a, d)
            self.assertEqual(b[6], 1.-d)
            self.assertEqual(b[8], d)
            self.assertEqual(b[0], 0)
            self.assertAlmostEqual(b.sum(), 1.)
            self.assertEqual(b[10], 0)

    def test_jitter(self):
        dt = .0011277190015
        t = dt*np.arange(400)
        for row in jitter(dt):
            x = SET["jitter_peak_px"]*np.sin(2*np.pi*row["hz"]*t+np.arange(8)[:, None]*np.pi/4)
            self.assertAlmostEqual(float(np.sqrt(x.var(axis=1).mean())),
                                   row["centered_phase_averaged_rms_px"])

    def test_estimation_boundary(self):
        saved = json.loads((HERE/"sensitivity.json").read_text(encoding="utf8"))
        self.assertEqual(len(saved["cases"]), 6)
        for record in saved["cases"].values():
            c = record["center"]
            # A pure line bias must be exactly absorbed by the fourth free column.
            self.assertAlmostEqual(c["unknown_line_height_per_coordinate_m"][3], 0.)
            for e in c["unknown_line_center_second_sample"]:
                self.assertLess(e["nonlinear_remaining_l2_px"], .001)
            self.assertLess(record["patch"]["worst_remaining_l2_px"], .001)
            for v in record["lighting"]["views"]:
                self.assertGreater(v["sunward_blocker_grade"], 1.05*record["lighting"]["planar_slope_bound"])


if __name__ == "__main__":
    unittest.main()
