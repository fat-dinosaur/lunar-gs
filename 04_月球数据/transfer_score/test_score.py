"""Unit tests plus optional cache-backed development-only smoke test."""
import argparse
from pathlib import Path
import unittest

from gb_score import Scorer, correlation, gb, metrics, np, open_scoring, sample_dn
from score_source import G, N, INDEX, ORDER, PLAN, matcher, sampled, single_cpu


class Checks(unittest.TestCase):
    def test_interpolate_and_refuse(self):
        y, x = np.indices((N, N))
        field = (x-y)*.1
        np.testing.assert_allclose(sampled(field), (INDEX[None, :]-INDEX[:, None])*.1, atol=1e-10)
        for value in (np.nan, 12.1):
            field[12, 12] = value
            with self.assertRaises(gb.TileRejected):
                sampled(field)
        with self.assertRaises(ValueError):
            sampled(np.zeros((63, 63)))

    def test_source_plane(self):
        class Pair:
            def uv(self, xyz, i, n, g):
                t = np.deg2rad([13., -13.][i])
                x, y, z = np.moveaxis(xyz, -1, 0)
                return np.stack((x*np.cos(t)-z*np.sin(t), y), -1)/g+(n-1)/2
        y, x = (np.indices((N, N))-(N-1)/2)*G
        images = []
        for deg in (13., -13.):
            t = np.deg2rad(deg)
            s = (x+3*np.sin(t))/np.cos(t)
            images.append(np.cos(s/1.9)+np.sin(s*1.12+y*.8)+.6*np.cos(s*.91-y*.21))
        h, _, _ = matcher(np.stack(images), Pair())
        self.assertLess(abs(np.median(sampled(h))-3), .51)
        self.assertTrue(np.isnan(h[0]).all())

    def test_no_clipping(self):
        raw = np.arange(40*48, dtype=np.int16).reshape(40, 48)
        uv = np.array([[26.5, 405.5]])
        self.assertAlmostEqual(sample_dn((400, raw), uv)[0], (26.5+48*5.5)/32767.)
        raw[6, 27] = -32768
        with self.assertRaisesRegex(gb.TileRejected, "invalid_dn"):
            sample_dn((400, raw), uv)
        with self.assertRaisesRegex(gb.TileRejected, "out_of_support"):
            sample_dn((400, raw), uv-100)

    def test_sign_and_no_realign(self):
        a = np.arange(121.).reshape(11, 11)
        self.assertAlmostEqual(correlation(a, a*1.5+2), 1.)
        self.assertAlmostEqual(correlation(a, -a), -1.)
        self.assertIsNone(correlation(a, a*0))
        views = {2:a, 3:np.roll(a, 4, axis=0)}
        self.assertLess(metrics(views)["ncc23"], .5)

    def test_out_of_domain(self):
        # Deliberately no cameras or image reader. Rejection must precede any access.
        obj = Scorer.__new__(Scorer)
        obj.cams = {}
        self.assertEqual(obj.score("not-a-development-site", np.zeros((64,64)))["status"],
                         "outside_development")


def smoke(local, shared):
    import csv
    from score_source import HERE, canonical
    with (HERE/"scores.csv").open(encoding="utf8", newline="") as f:
        table = list(csv.DictReader(f))
    if len(table) != len(ORDER)*len(PLAN["models"]):
        raise ValueError("lost rows")
    with open_scoring(local, shared=shared) as score:
        assert set(score._strips) == set(gb.PRIMARY)
        assert score.score("GB06", np.zeros((64,64)))["status"] == "ambiguous_peak"
        assert score.score("GB14", np.zeros((64,64)))["status"] == "boundary_peak"
        assert score.score("GB18", np.full((64,64), 15.))["status"] == "outside_height_support"
        assert set(score._strips) == set(gb.PRIMARY)
        for key in ("GB01", "GB18"):
            z = score.sources[key]["stereo"]
            locked = canonical(z)
            row, obs = score.score(key, z, return_observations=True)
            saved, = [r for r in table if r["model"]=="stereo" and r["site"]==key]
            np.testing.assert_allclose(row["ncc23"], float(saved["ncc23"]), atol=1e-8, rtol=0)
            assert locked == canonical(z) == row["sha256"] == saved["sha256"]
            # Cast actual native predictions back through the real target rays.
            for k in (2, 3):
                c = score.cams[gb.PIDS[k]]
                for i, j in [(0, 0), (5, 5), (10, 10)]:
                    point = obs["moon_m"][i, j]
                    ray = c.ray(*obs["native_px"][k][i, j])
                    assert np.linalg.norm(np.cross(point-ray.center, ray.direction)) < .001
    print("live development-only API passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shared", type=Path, default=Path("."))
    p.add_argument("--local", type=Path, default=Path("local"))
    p.add_argument("--live", action="store_true")
    args = p.parse_args()
    with single_cpu():
        suite = unittest.main(argv=["checks"], exit=False, verbosity=2)
        if not suite.result.wasSuccessful():
            raise SystemExit(1)
        if args.live:
            smoke(args.local, args.shared)
