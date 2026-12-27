"""只读回归与失效注入。所有变动仅在内存中。"""
import csv
import io
import unittest

from audit import evaluate, rows, verify
from schema import HEADERS, ROOT, N, encode


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {f: (ROOT / f).read_bytes() for f in HEADERS}

    def change(self, name, index, **updates):
        records = rows(self.data, name)
        records[index].update(updates)
        return dict(self.data, **{name: encode(name, [r.values() for r in records])})

    def test_verify_and_rates(self):
        out = io.StringIO()
        record = verify(rate_output=csv.writer(out))
        self.assertEqual(record["mc"]["failures"], 0)
        view = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertTrue(all(int(r["n"]) == N for r in view))
        self.assertEqual(len(view), 96*13+24*3+2)
        self.assertEqual(evaluate(self.data), evaluate(
            {k: v.replace(b"\n", b"\r\n") for k, v in self.data.items()}))

    def test_key_duplicate_or_dropped(self):
        for name in HEADERS:
            lines = self.data[name].splitlines(keepends=True)
            for bad in (lines[:-1], [*lines[:2], lines[1], *lines[3:]]):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    evaluate(dict(self.data, **{name: b"".join(bad)}))

    def test_denominator_and_cells(self):
        for damaged in (self.change("hits.csv", 0, n=N-1),
                        self.change("hits.csv", 1, fixed=N+1),
                        self.change("hits.csv", 2, pearson=0),
                        self.change("hits.csv", 2, changed=1),
                        self.change("hits.csv", 2, loss=1),
                        self.change("finite.csv", 1, p_comp="nan"),
                        self.change("limits.csv", 2, mills_lo=.98),
                        self.change("ranks.csv", 0, count=0)):
            with self.assertRaises(ValueError):
                evaluate(damaged)

    def test_independent_integral(self):
        # 主积分与互核列一同改动，仍须被标准库密度积分查出。
        with self.assertRaises(ValueError):
            evaluate(self.change("finite.csv", 12*6+2, p_comp=.18, p_comp_alt=.18))

    def test_marginal_budget_is_checked(self):
        with self.assertRaisesRegex(ValueError, "MC failures"):
            evaluate(self.change("hits.csv", 6, comp=0))


if __name__ == "__main__":
    unittest.main()
