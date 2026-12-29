"""纯内存夹具，手算期望值，不读任何实验数据。"""
import csv
import io
import runpy
import unittest
from itertools import product
from math import inf
from pathlib import Path
from unittest.mock import patch

audit = runpy.run_path(str(Path(__file__).with_name("check.py")))
stats = audit["stats"]
verify = audit["verify"]


def csv_text(records):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue()


def sample():
    cells, summaries = [], []
    for station, eye in product("ABC", ("left", "right")):
        # 每站眼 3 个强块分别止于整数、可算、R，另一个强块通过 X。其余低信号块全空。
        for k in range(414):
            cells.append(dict(station=station, eye=eye, i=k//23, j=k%23,
                              level="strong" if k < 4 else "low",
                              ix=-3 if k < 4 else "", iy=4 if k < 4 else "",
                              dx=-3 if k < 3 else "", dy=4 if k < 3 else "",
                              repeat=int(k < 2), passed=int(k == 0)))
        for level, total in (("all", 414), ("strong", 4), ("low", 410), ("mid", 0)):
            for group, m in (("integer", 4), ("calc", 3), ("R", 2), ("X", 1)):
                n = m if level in ("strong", "all") else 0
                if total == 0:
                    bounds = ("", "", "", "")
                elif level == "strong":
                    bounds = {1: (0, inf, 4.25, inf), 2: (2.5, inf, 5, inf),
                              3: (5, 5, 5, inf), 4: (5, 5, 5, 5)}[n]
                else:
                    bounds = (0, inf, 0, inf)
                summaries.append(dict(station=station, eye=eye, level=level, group=group,
                                      total=total, n=n, over1=n,
                                      dx50=-3 if n else "", dx95=-3 if n else "",
                                      dy50=4 if n else "", dy95=4 if n else "",
                                      r50=5 if n else "", r95=5 if n else "",
                                      ax95=3 if n else "", ay95=4 if n else "",
                                      lo50=bounds[0], hi50=bounds[1],
                                      lo95=bounds[2], hi95=bounds[3]))
    return cells, summaries


class Audit(unittest.TestCase):
    def test_exact_rank(self):
        self.assertEqual(stats(21, [(1, 0)]*20)["hi95"], 1)
        self.assertEqual(stats(20, [(1, 0)]*19)["hi95"], inf)
        self.assertEqual(stats(3, [(2, 0), (3, 0)])["hi50"], 3)

    def test_signed_and_norm(self):
        s = stats(4, [(-4, 0), (0, 1), (0, -1), (2, 0)])
        for k, v in dict(dx50=0, dy50=0, r50=1.5, dx95=1.7, ax95=3.7,
                         r95=3.7, over1=2).items():
            self.assertAlmostEqual(s[k], v)

    def test_tables(self):
        cells, sums = sample()

        def check(a, b):
            with patch.object(Path, "open", side_effect=[io.StringIO(csv_text(a)),
                                                        io.StringIO(csv_text(b))]):
                verify("cells.csv", "summary.csv")

        check(cells[::-1], sums[::-1])
        with self.assertRaises(ValueError):
            check(cells[:-1], sums)
        with self.assertRaises(ValueError):
            check(cells, sums[1:])
        for field, val in (("i", 18), ("j", 1), ("repeat", 0), ("dx", ""),
                           ("dy", "nan"), ("ix", -2.7), ("level", "low")):
            with self.subTest(cell=field), self.assertRaises(ValueError):
                check([dict(cells[0], **{field: val})]+cells[1:], sums)
        for field, val in (("group", "X"), ("total", 4), ("n", 3), ("r50", 5.000000002),
                           ("dx50", 3), ("lo95", 5), ("hi95", "nan"), ("over1", 1)):
            with self.subTest(summary=field), self.assertRaises(ValueError):
                check(cells, [dict(sums[0], **{field: val})]+sums[1:])


if __name__ == "__main__":
    unittest.main()
