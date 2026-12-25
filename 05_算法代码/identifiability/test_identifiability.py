"""Tests run only on public 1701 development scenes and analytic solver identities."""
import csv
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identifiability import INIT_MODES, initial, methods_for, run_pair, solve
from identifiability import metrics
from identifiability.development import generator, pins
from identifiability.phase import probe
from identifiability.solver import HERE, _Normalized, checksum, old, phase_model


class Identities(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = generator()
        cls.plane, cls.pit = cls.gen.pair(1701, 37., "null")

    def test_no_material_or_height_leak(self):
        self.assertTrue(np.array_equal(self.plane["image"], self.pit["image"]))
        self.assertGreater(np.max(abs(self.plane["height_m"]-self.pit["height_m"])), 1.99)
        solved = []
        class Guard(dict):
            def __getitem__(self, key):
                if key == "height_m" and len(solved) != 8:
                    raise AssertionError("reference read before all fits")
                return super().__getitem__(key)

        original = metrics.solve
        def traced(*args, **kwargs):
            solved.append(kwargs["method"])
            return original(*args, **kwargs)
        with patch.object(metrics, "solve", side_effect=traced):
            rows, pairs = run_pair(Guard(self.plane), Guard(self.pit), init_mode="plus", steps=0)
        self.assertEqual(len(rows), 12)
        self.assertEqual(len(pairs), 6)
        for r in pairs:
            self.assertEqual(r["response"], 0.)
            self.assertGreaterEqual(r["mean_mae_m"]+1.e-12, r["lower_mae_m"])
            self.assertGreaterEqual(r["mean_rmse_m"]+1.e-12, r["lower_rmse_m"])

    def test_opposite_perturbations(self):
        zero, plus, minus = [initial(57, 1.5, name) for name in INIT_MODES]
        self.assertFalse(zero.any())
        self.assertTrue(np.array_equal(plus, -minus))
        self.assertAlmostEqual(float(plus.mean()), 0.)
        self.assertAlmostEqual(metrics.rms(plus), .25)
        with self.assertRaises(ValueError):
            initial(57, 1.5, "oracle")

    def test_offsets_and_horizontal_only(self):
        image, slope = self.plane["image"], self.plane["slope"]
        z = initial(57, 1.5, "zero")
        self.assertNotIn("line", methods_for(slope))
        self.assertIn("line", methods_for(np.array([[.3, 0.], [-.3, 0.]])))
        with self.assertRaisesRegex(ValueError, "nonhorizontal"):
            solve(image, z, slope, 1.5, method="line", steps=0)
        with self.assertRaisesRegex(ValueError, "zero offsets"):
            solve(image, z, slope, 1.5, method="gs", offset_px=np.eye(2), steps=0)
        with self.assertRaisesRegex(ValueError, "phase"):
            solve(image, z, slope, 1.5, method="normalized", layer_intercept=.875, steps=0)

    def test_frozen_original(self):
        a = self.plane
        init = initial(57, 1.5, "minus")
        args = (a["image"], init, a["slope"], a["spacing_m"])
        before = old.refine(*args, steps=1)
        base = old._Splat
        for method in ("normalized", "inverse", "joint"):
            candidate = solve(*args, method=method, steps=1)
            for name in ("gain", "bias", "valid"):
                np.testing.assert_array_equal(candidate[name], before[name])
        gs = solve(*args, method="gs", steps=1)
        self.assertIs(old._Splat, base)
        np.testing.assert_array_equal(gs["height_m"], before["residual_m"])
        np.testing.assert_array_equal(gs["fitted"], before["fitted"])

    def test_single_sheet_and_phases(self):
        rows = probe()
        self.assertLess(max(r["signal"] for r in rows)-min(r["signal"] for r in rows), 1.e-13)
        self.assertEqual(rows[1]["derivative_per_m"], rows[-1]["derivative_per_m"])
        self.assertGreater(abs(rows[2]["derivative_per_m"]-rows[0]["derivative_per_m"]), 1.e-4)
        z = torch.zeros((13, 13), dtype=torch.float64)
        s = torch.tensor([[.36, 0.], [-.36, 0.]], dtype=torch.float64)
        have = torch.ones_like(z, dtype=torch.bool)
        gray = torch.arange(169, dtype=z.dtype).reshape(13, 13)/169.
        a = _Normalized(s, have, .6).render(z, gray)[0]
        b = phase_model(.5)(s, have, .6).render(z, gray)[0]
        torch.testing.assert_close(a, b, atol=1.e-13, rtol=0.)
        z = gray.clone()
        flat = torch.full_like(z, .5)
        for cls in (_Normalized, phase_model(.125), phase_model(.875)):
            fitted = cls(s, have, .6).render(z, flat)[0]
            torch.testing.assert_close(fitted, torch.full_like(fitted, .5), atol=1.e-9, rtol=0.)

    def test_logged_denominators(self):
        folder = HERE/"dev1701"
        ledger = json.loads((folder/"development.json").read_bytes())
        self.assertEqual(ledger["sources_sha256_lf"], pins())
        for name, expected in ledger["tables_sha256_lf"].items():
            self.assertEqual(checksum((folder/name).read_bytes()), expected)
        with (folder/"pairs.csv").open(encoding="utf8", newline="") as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 171)
        self.assertEqual(len({(r["kind"], r["angle_deg"], r["init"], r["method"])
                              for r in records}), 171)
        for r in records:
            self.assertTrue(r["angle_deg"] == "0.0" or r["method"] != "line")
            self.assertEqual(r["equal_images"] == "True", r["kind"] == "null")
            if r["kind"] == "null" or r["method"] in metrics.BASELINES:
                self.assertEqual(float(r["diff_rms_m"]), 0.)


if __name__ == "__main__":
    unittest.main()
