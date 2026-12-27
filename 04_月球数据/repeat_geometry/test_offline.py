"""Synthetic counterexamples and ancillary-only cross-checks. No network or image paths."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import checks
from audit import cross_epoch, shell_rows
from optics import check_optics
from pinned import HERE, SOURCE, R, require
from runtime import pair, sp, world, coordinates, locate, LABELS
from shells import grid, probe, mask_at, summary, stats


def compare_headers(path):
    """Optional independent27 summary from the same eight attached CDR labels."""
    require(path.name == "headers.csv", "header table required")
    data = path.read_bytes().replace(b"\r\n", b"\n")
    h = json.loads((HERE/"labels.json").read_text("ascii"))
    require(sha256(data).hexdigest() == h["headers_sha256"], "header table drift")
    cd = {}
    for row in csv.DictReader(data.decode("ascii").splitlines()):
        pid = row["pid"]
        if pid not in LABELS:
            continue
        require(pid not in cd and row["prefix_status"] == row["suffix_status"] == "206" and
                row["record_bytes"] == row["header_bytes"] == "5064" and
                row["label_records"] == "1" and row["image_record"] == "2" and
                row["bits"] == "16" and row["file_bytes"] == "528929736", "CDR layout")
        cd[pid] = dict(sha256=row["header_sha256"], ms=float(row["line_ms"]),
                       code=int(row["exposure_code"]))
    require(cd == LABELS, "different CDR summary")
    print("matched", len(cd), "attached CDR summaries", flush=True)


class Checks(unittest.TestCase):
    def test_projection_origin(self):
        for site, box in SOURCE["sites"].items():
            g = grid(site)
            self.assertEqual(tuple(g[52]), (0., 0., *box["center"]))
            dlon, dlat = np.deg2rad(g[-1, 2:]-g[0, 2:])
            self.assertAlmostEqual(R*dlon*np.cos(np.deg2rad(box["latitude"])), 1000., places=7)
            self.assertAlmostEqual(R*dlat, 5000., places=7)

    def test_same_counts_different_points(self):
        a, b = (1, 1, 0, 70., 0.), (2, 2, 0, 70., 0.)
        row = summary("test", "core", 0, [a, a, b, b])
        self.assertEqual((row["safe_A"], row["safe_B"], mask_at(row)), (1, 1, 0))

    def test_baseline_flip(self):
        x = (np.array([.2, .9]), [np.array([1., 0., 0.])])
        y = (-x[0], x[1])
        self.assertEqual(cross_epoch(x, y)["axis_deg"], 0.)
        self.assertIsNone(cross_epoch(x, None)["axis_deg"])

    def test_masks_are_not_guarantees(self):
        for site in SOURCE["sites"]:
            rows = shell_rows(site)
            support = stats(rows)["safe"]
            self.assertEqual(support["intersections"]["1000"]["count"], 105)
            self.assertEqual(support["intersections"]["11000"]["count"], 0)
            self.assertLess(support["wide_count"], 105)
            for r in rows:
                self.assertFalse(mask_at(r) & ~mask_at(r, "raw"))

    def test_fail_closed(self):
        with pair("primary", "A") as cams:
            c = next(iter(cams.values()))
            p = world(*coordinates("primary", 0, 0))
            self.assertTrue(checks.timing(cams, c)["ok"])
            with self.assertRaises(ValueError):
                with pair("primary", "B"):
                    pass
            with patch.object(c, "period", .000372*1.0045):
                self.assertFalse(checks.timing(cams, c)["ok"])
            with patch.object(c, "pitch", -c.pitch):
                self.assertFalse(check_optics(sp, c)["ok"])
            spans = checks.coverage(cams, c)
            a, b = c.et(-.5), c.et(c.nl-.5)
            spans[-85000] = [(a-1, a+.1), (a+.2, b+1)]
            with patch.object(checks, "coverage", return_value=spans):
                with self.assertRaisesRegex(ValueError, "gap"):
                    checks.timing(cams, c)
            with patch.object(c, "project", side_effect=ValueError):
                self.assertIsNone(locate(c, p))
            with patch.object(c, "project", return_value=(2000., 12000.)):
                self.assertIsNone(locate(c, -p))
            with patch.object(c, "project", return_value=(c.span[1]-.5, 12000.)):
                self.assertEqual(probe(c, [p], R)[:3], (0, 0, 0))
            for pad, expected in [(64., 1), (63.999, 0)]:
                with patch.object(c, "project", return_value=(c.span[0]-.5+pad, 12000.)):
                    self.assertEqual(probe(c, [p], R)[:3], (1, expected, 0))
        self.assertEqual(sp.ktotal("ALL"), 0)

    def test_scan_sign(self):
        # Finite test of the bracketing assumption for both radial end shells.
        # At each grid direction the in-camera x equation is affine in radius.
        for site in SOURCE["sites"]:
            for epoch in "AB":
                with pair(site, epoch) as cams:
                    for c in cams.values():
                        lines = np.linspace(-.5, c.nl-.5, 513)
                        obs, mat = map(np.asarray, zip(*(c.pose(v) for v in lines)))
                        for wide in (False, True):
                            lon, lat = grid(site, wide)[:, 2:].T
                            for h in ((0,) if wide else (-11000, 11000)):
                                x = world(lon, lat, h)
                                f = mat[:, :, 0]@x.T - np.sum(mat[:, :, 0]*obs, axis=1)[:, None]
                                self.assertTrue((f[0]*f[-1] < 0).all(), c.pid)
                                diff = np.diff(f, axis=0)
                                self.assertTrue((diff > 0).all() or (diff < 0).all(), c.pid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headers", type=Path)
    table = parser.parse_args().headers
    if table is not None:
        compare_headers(table)
    unittest.main(argv=["test_offline"], verbosity=2)
