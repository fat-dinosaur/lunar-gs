"""Synthetic controls. No real image or kernel is opened."""
import argparse
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

import a11_coarse as api
from coarse_io import contain, policy, plan_view
from coarse_match import LOW, HIGH, START, Reject, match, quality


class Synthetic:
    """Analytic two-feature patch pair, unit correlation only at known heights."""
    def __init__(self, peaks):
        self.peaks = peaks
        self.calls = 0
        self.max_px = 0.
        self.seen = []

    def check_corners(self, h):
        pass

    def patches(self, heights, level):
        self.seen.extend(heights)
        self.calls += len(heights)
        scale = [4., 1.5, .6][level]
        w = np.ones(len(heights)) if not self.peaks else np.maximum.reduce(
            [np.exp(-((heights-p)/scale)**2) for p in self.peaks])
        if self.peaks:
            # Weaker stationary distractors, independent of the primary peak.
            for p in (-2050., -1750.):
                w = np.maximum(w, .45*np.exp(-((heights-p)/scale)**2))
        return 10+np.outer(w, [1., -1., 0., 0.])+np.outer(
            np.sqrt(1-w*w), [0., 0., 1., -1.])


class Controls(unittest.TestCase):
    def test_three_levels(self):
        left = Synthetic([])
        out = match([left, Synthetic([-1843.3])])
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["candidate_m"], -1843.3)
        self.assertEqual(left.seen[0], START)
        self.assertEqual(set(left.seen[:201]), set(range(LOW, HIGH+1, 2)))
        self.assertTrue(all(LOW <= h <= HIGH for h in left.seen))

    def test_multipeak_and_endpoint(self):
        for peaks, code in (([-2000., -1810.], "ambiguous"), ([LOW], "height_edge"),
                            ([HIGH], "height_edge")):
            self.assertEqual(match([Synthetic([]), Synthetic(peaks)])["status"], code)

    def test_quality(self):
        self.assertEqual(quality(START, .9, 0., .3, False), "low_texture")
        self.assertEqual(quality(START, .55, .2, .3, False), "poor_correlation")
        self.assertEqual(quality(START, .95, .2, .02, False), "ambiguous")
        self.assertEqual(quality(START, .95, .2, .2, True), "refinement_edge")
        self.assertEqual(quality(START, np.nan, .2, .2, False), "nonfinite")

    def test_protocol_closed(self):
        for role in ("west_lalt", "south_lola"):
            with self.assertRaises(PermissionError):
                policy(POLICY, role, None, None)
        with self.assertRaises(ValueError):
            policy(POLICY, "debug", None, None)

    def test_context_crossing(self):
        bounds = [0., .02, -.02, .02]
        u = [1., np.tan(np.deg2rad(.01)), 0.]
        contain(bounds, u, 5., "touch")
        with self.assertRaisesRegex(Reject, "touch"):
            contain(bounds, u, 400., "touch")

    def test_second_view_refuses_whole_block(self):
        cams = {prefix+"RC": Mock(pid=prefix+"RC") for prefix in api.P["scene_prefix"]}
        config = policy(POLICY, "fit", None, None)
        reader = api._Batch(".", cams, "fit", config)
        views = (dict(rect=[0, 0, 1, 1], box=[]), Reject("window_split"))
        with patch.object(api, "plan_view", side_effect=views), patch.object(api, "load_view") as read:
            result = reader.block(23.475, .655, camera="RC", side_m=80)
            self.assertEqual(result["status"], "window_split")
            self.assertEqual(result["n_ok"], 0)
            read.assert_not_called()

    def test_sensor_lines_and_observed_lines(self):
        cam = Mock(pid="synthetic", span=(0, 500), nl=500, pitch=.007, bore=1., k=0., f=700.)
        cam.project.return_value = (100., 100.)
        cam.pose.side_effect = lambda line: (np.array([1787400., 0., line-100.]),
                                             np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]))
        args = (cam, [np.zeros(3)], [0., 1., -1., 1.], 0.)
        nominal = plan_view(*args)
        shifted = plan_view(*args, line_bias=12)
        np.testing.assert_array_equal(np.subtract(shifted["rect"], nominal["rect"]), [0, 12, 0, 12])
        np.testing.assert_array_equal(shifted["poses"][0], nominal["poses"][0])
        self.assertGreater(shifted["box"][3], nominal["box"][3])
        cam.nl = 110
        with self.assertRaisesRegex(Reject, "science_frame"):
            plan_view(*args, line_bias=12)

    def test_unresolved_peak_does_not_become_confident(self):
        self.assertEqual(quality(START, .99, .1, 0., False), "ambiguous")

    def test_frozen_order(self):
        cfg = ([0., 1., 0., 1.], 10, [("RC", 23.475, .655, 80., 0.)])
        reader = api._Batch(".", {}, "fit", cfg)
        with self.assertRaises(PermissionError):
            reader.block(23.475, .655, camera="RC", side_m=40)


POLICY = Path(".")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-root", type=Path, required=True)
    POLICY = parser.parse_args().policy_root
    unittest.main(argv=["test_coarse.py"], verbosity=2)
