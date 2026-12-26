"""只对允许的几何小表作内存失效注入，另测矩形内点和反经线。"""
import unittest

from batch import check_batch, tracks
from objects import load
from space import K, arc_box, delta
from windows import T, audit_windows, nearest_decimal_gap, read_points


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()
        cls.region, _, _, _, _ = check_batch(cls.d)
        cls.item = cls.d["public"]["checked"][0]
        cls.spec = cls.item["sides"]["RR"]
        cls.orbits = cls.spec["eligible"]
        cls.logs = {int(t["orbit"]): t for t in cls.d["tracks"] if t["rank"] == "3" and t["side"] == "RR"}

    def change(self, table, idx=0, **mods):
        d = dict(self.d)
        d[table] = list(d[table])
        d[table][idx] = dict(d[table][idx], **mods)
        return d

    def test_box_and_seam(self):
        self.assertEqual(arc_box((196, 22), (195, 197, 21, 23))[0], 0.)
        self.assertAlmostEqual(arc_box((0, 0), (179, 181, -2, 2))[1], 180*K/1000, places=7)
        dist, az = delta((359.99, 0), (.01, 0))
        self.assertAlmostEqual(dist, .02*K, places=6)
        self.assertAlmostEqual(az, 90.)

    def test_deduplication(self):
        idx = next(i for i, r in enumerate(self.d["discovery"]) if r["reason"] == "100km deduplication")
        fake = self.change("discovery", idx, ifpasp="NAC_IFPASP_85000S180000_1")
        with self.assertRaisesRegex(ValueError, "未找到百公里近邻"):
            check_batch(fake)

    def test_clock_duplication(self):
        fake = self.change("spots", 1, **self.d["spots"][0])
        with self.assertRaisesRegex(ValueError, "重复"):
            read_points(fake, self.region, self.orbits, self.logs)

    def test_clock_range(self):
        r = self.d["spots"][0]
        o, m, _, s = r["clock_key"].split("/")
        fake = self.change("spots", clock_key=f"{o}/{m}/4294967296/{s}")
        with self.assertRaisesRegex(ValueError, "键范围"):
            read_points(fake, self.region, self.orbits, self.logs)

    def test_reverse_tick_is_insufficient(self):
        # 2^21 × 10^10 是 2^31 的奇数倍，达到逆向检查的最大可能距离。
        self.assertEqual(nearest_decimal_gap(2**21), T//2)
        self.assertLess(T//2, 2150000000)

    def test_frame_split(self):
        fake = self.change("spots", 1, utc="2009-09-05T05:09:48.26644577")
        with self.assertRaisesRegex(ValueError, "同帧时钟"):
            read_points(fake, self.region, self.orbits, self.logs)

    def test_time_gap(self):
        fake = dict(self.d, spots=[dict(r) for r in self.d["spots"]])
        for r in fake["spots"]:
            if r["local_id"].startswith("1216/2/"):
                r["utc"] = "2009-10-02T12:13:36.34000000"
        with self.assertRaisesRegex(ValueError, "不连续"):
            read_points(fake, self.region, self.orbits, self.logs)

    def test_center_shift(self):
        fake = self.change("centers", move_m="1")
        with self.assertRaisesRegex(ValueError, "首可行"):
            audit_windows(fake, self.region, self.orbits)

    def test_bin_weight(self):
        fake = self.change("edges", weight_denominator="255")
        with self.assertRaisesRegex(ValueError, "权重分母"):
            audit_windows(fake, self.region, self.orbits)

    def test_missing_edge(self):
        fake = dict(self.d, edges=self.d["edges"][:-1])
        with self.assertRaisesRegex(ValueError, "缺边"):
            audit_windows(fake, self.region, self.orbits)

    def test_filter(self):
        idx = next(i for i, v in enumerate(self.d["tracks"]) if v["rank"] == "3" and
                   v["side"] == "RR" and v["reason"] == "eligible")
        fake = self.change("tracks", idx, north_m="499.999")
        with self.assertRaisesRegex(ValueError, "资格"):
            tracks(fake, self.item, "RR", self.spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
