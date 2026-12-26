"""Independent segment splits, exact counterexamples and development-only replay."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import paired_relief as scene
from audit_dev import DEV, GROUPS, report
from paired_relief.sensor import observe


def split_boxes(terrain, material, shifts):
    """Independent implementation: split each segment, no cumulative integral."""
    y = np.arange(33)[:, None]
    j = np.arange(768)
    x = j // 16
    result = []
    for sign, d in zip((-1, 1), shifts, strict=True):
        def edge(k):
            f = k - 16 * x
            return (128*k - 8*2048 + 16*d
                    + sign*((16-f)*terrain[:, x] + f*terrain[:, x+1]))

        left, right = edge(j), edge(j+1)
        width = right - left
        if not (112 <= width.min() <= width.max() <= 144):
            raise AssertionError("projected segment length")
        col, offset = np.divmod(left + 3072, 2048)
        first = np.minimum(width, 2048-offset)
        coverage = np.zeros((33, 35), dtype=np.int64)
        mass = np.zeros_like(coverage)
        for c, w in ((col, first), (col+1, width-first)):
            valid = (c >= 0) & (c < 35)
            index = (np.broadcast_to(y, c.shape)[valid], c[valid])
            np.add.at(coverage, index, w[valid])
            np.add.at(mass, index, (w*material)[valid])
        np.testing.assert_array_equal(coverage, 2048)
        result.append(mass)
    return np.stack(result)


def distances(dx, dy):
    disk = np.searchsorted(np.arange(64)**2, dx**2+dy**2, side="right") - 1
    return disk, np.maximum(abs(dx), abs(dy))


class PairedRelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = [(scene.generate(DEV, g), scene.witness(DEV, g), scene._components(DEV, g))
                   for g in GROUPS]

    def test_contract(self):
        for g, (scenes, boxes, _) in enumerate(self.dev):
            self.assertEqual([s["level"] for s in scenes], [
                "a_pit", "a_hill", "b_pit", "b_hill", "weak_pit", "weak_hill",
                "null_pit", "null_hill"])
            self.assertEqual(len(boxes), 8)
            for s, other in zip(scenes, scene.generate(DEV, g), strict=True):
                self.assertEqual(set(s), {"codes", "initial_m", "truth_m", "level", "metadata"})
                m = s["metadata"]
                self.assertEqual(m, json.loads(json.dumps(m, allow_nan=False)))
                self.assertEqual(m, other["metadata"])
                self.assertEqual(set(m), {"center_xy", "satellite_xy", "shape", "radius_m",
                    "cap_radius_m", "satellite_radius_m", "main_weight_64", "plane_64",
                    "shifts_128", "material"})
                for key in ("codes", "initial_m", "truth_m"):
                    a = s[key]
                    self.assertEqual(a.dtype, np.int32 if key == "codes" else np.float64)
                    self.assertEqual(a.shape, (2, 33, 33) if key == "codes" else (33, 33))
                    self.assertTrue(a.flags.c_contiguous and a.flags.owndata)
                    self.assertEqual(a.tobytes(), other[key].tobytes())
                self.assertTrue(0 <= s["codes"].min() <= s["codes"].max() <= 4096)
                for a in (s["initial_m"], s["truth_m"]):
                    self.assertTrue((a * 64 == np.rint(a * 64)).all())
                    self.assertLessEqual(abs(a).max(), 4)
                    self.assertLessEqual(abs(np.diff(a, axis=1)).max(), 1/4)

    def test_center_and_ring(self):
        x, y = np.meshgrid(np.arange(33), np.arange(33))
        for scenes, _, _ in self.dev:
            m = scenes[0]["metadata"]
            cx, cy = m["center_xy"]
            sx, sy = m["satellite_xy"]
            disk, square = distances(x-cx, y-cy)
            r = square if m["shape"] == "square" else disk
            side_disk, side_square = distances(x-sx, y-sy)
            r2 = side_disk if m["shape"] == "square" else side_square
            w = m["main_weight_64"]
            h = (w * np.maximum(0, m["radius_m"] - np.maximum(m["cap_radius_m"], r))
                 + (14-w) * np.maximum(0, m["satellite_radius_m"] - r2))
            b, p, q = m["plane_64"]
            z = (b + p*(x-16) + q*(y-16)) / 64
            core = (x-cx)**2 + (y-cy)**2 <= 4
            ring = (square >= 13) & (square <= 14)
            self.assertEqual((core.sum(), ring.sum()), (13, 216))
            self.assertEqual(z[core].mean(), z[ring].mean())
            self.assertGreaterEqual(h[core].min(), 80)
            self.assertEqual(h[ring].max(), 0)
            for index, s in enumerate(scenes):
                np.testing.assert_array_equal(s["initial_m"], z)
                sign = 1 if index % 2 else -1
                np.testing.assert_array_equal(s["truth_m"], z + sign * h / 64)

    def test_initial_only(self):
        x, y = np.meshgrid(np.arange(33), np.arange(33))
        for scenes, _, _ in self.dev:
            z = scenes[0]["initial_m"]
            # R037 subtracts the plane reconstructed from three corners.
            p = z[0, 0] + x * (z[0, -1]-z[0, 0])/32 + y * (z[-1, 0]-z[0, 0])/32
            self.assertTrue((z == p).all())
            for s in scenes:
                self.assertEqual(z.tobytes(), s["initial_m"].tobytes())
            for pit, hill in zip(scenes[::2], scenes[1::2], strict=True):
                a, b = pit["truth_m"], hill["truth_m"]
                np.testing.assert_array_equal(a + b, 2 * z)
                h = b-z
                self.assertGreater(h.max(), 0)
                for delta in (np.full_like(z, 1/64), np.sign(x-16)/2, -z):
                    pair_loss = (abs(z+delta-a) + abs(z+delta-b)) / 2
                    np.testing.assert_array_equal(pair_loss, np.maximum(h, abs(delta)))
                    harmed = (abs(z+delta-a) > h) | (abs(z+delta-b) > h)
                    np.testing.assert_array_equal(harmed, delta != 0)
            self.assertEqual(scenes[6]["codes"].tobytes(), scenes[7]["codes"].tobytes())

    def test_material_and_sensor(self):
        for scenes, boxes, (z, h, mats, shifts, noise, _) in self.dev:
            a, b, weak, null = mats
            for strong in (a, b):
                dist = np.minimum(strong, 4096-strong)
                self.assertTrue(((32 <= dist) & (dist <= 160) & (dist % 4 == 0)).all())
            for axis in (0, 1):
                self.assertTrue(np.diff(b > 2048, axis=axis).any())
            np.testing.assert_array_equal(4 * (weak-2048), a-2048)
            np.testing.assert_array_equal(null, 2048)
            for i, s in enumerate(scenes):
                terrain = z + (1 if i % 2 else -1) * h
                material = mats[i//2]
                independent = split_boxes(terrain, material, shifts)
                _, full = observe(terrain, material, shifts, noise)
                np.testing.assert_array_equal(independent, full)
                np.testing.assert_array_equal(boxes[i], independent[:, :, 1:-1])
                raw = sum(c * independent[:, :, j:j+33] for j, c in enumerate((1, 6, 1)))
                q, r = np.divmod(raw + noise*2048, 16384)
                expect = np.minimum(4096, np.maximum(0, q + (r >= 8192)))
                np.testing.assert_array_equal(s["codes"], expect)
                self.assertLessEqual(abs(expect*16384 - raw).max(), 16384)

    def test_invalid_inputs(self):
        for bad in [b"", bytearray(DEV), DEV[:-1]]:
            with self.assertRaises(ValueError):
                scene.generate(bad, 0)
        for bad in [-1, 2**64, False, 0.0]:
            with self.assertRaises(ValueError):
                scene.generate(DEV, bad)
        z, h, mats, shifts, noise, _ = self.dev[0][2]
        for args in [(z-h+1024, mats[0], shifts, noise), (z-2*h, mats[0], shifts, noise),
                     (z-h, mats[0]+4096, shifts, noise), (z-h, mats[0], [0, 1], noise),
                     (z-h, mats[0], shifts, noise+10)]:
            with self.assertRaises(ValueError):
                observe(*args)

    def test_development_projection(self):
        self.assertEqual(report(), (HERE / "dev.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
