"""Synthetic tests. No E021 attachment, formal observation or solver is needed."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from io import BytesIO
from zipfile import ZipFile
sys.path.insert(0, str(Path(__file__).resolve().parent))

from formal_stats import MAIN, T, ballots, center, decide, tick, window
import formal_input as src
from formal_input import BASES, NAMES, encode, sha


class Gates(unittest.TestCase):
    def setUp(self):
        # Strict threshold is a comparison on the sum, before division.
        self.n = 24
        self.zero = T*4
        self.widths = [self.n*T//8]*6
        for i in (2, 4):
            self.widths[i] += (self.n*T+999)//1000
        self.widths[1] = self.widths[2]+(self.n*T+199)//200
        self.counts = [18]*6
        self.errors = [self.zero//2-1]*6

    def vote(self):
        return decide(self.n, self.zero, self.counts, self.widths, self.errors)

    def test_thresholds(self):
        self.assertTrue(all(self.vote().values()))
        self.errors[-1] += 1
        self.assertEqual(self.vote()["h1_error"], 0)
        self.errors[-1] -= 1
        self.widths[5] += 1
        self.assertEqual(self.vote()["h1_width"], 0)
        self.assertEqual(self.vote()["h3"], 0)
        self.widths[5] -= 1
        self.widths[1] -= 1
        self.assertEqual(self.vote()["h2_width"], 0)
        self.widths[1] += 1
        self.counts[2] -= 1
        self.assertEqual(self.vote()["h2_sign"], 0)
        self.counts[5] -= 1
        self.assertEqual(self.vote()["h1"], 0)
        self.n = 23
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.vote()

    def test_marginals_are_not_votes(self):
        one = self.vote()
        fail = dict.fromkeys(one, 0)
        groups = [[one, one if g < 24 else fail, one if g >= 8 else fail] for g in range(32)]
        for res in ballots(groups).values():
            self.assertEqual((res["corner"], res["random"], res["both"]), (24, 24, 16))
            self.assertFalse(res["threshold_met"])
        for g in range(8):
            groups[g] = [fail, one, one]
        self.assertTrue(all(r["threshold_met"] for r in ballots(groups).values()))

    def test_stratum(self):
        self.assertEqual(len(MAIN), 24)
        self.assertTrue(all(m == 8 and BASES[b][2] == 2**-10 and
                            BASES[b][0] not in ("flat", "weak") for b, m in MAIN))

    def test_center_by_pairwise_differences(self):
        for n in (9, 17):
            for k in (-1, 1, 8):
                y = [.25+(i*i+1)/1024 for i in range(n)]
                z = [x+1/32+k*i/2048+(i % 3)*2**-48 for i, x in enumerate(y)]
                grad = [(F(y[i+1])-F(y[i-1]))/2 for i in range(1, n-1)]
                change = [F(z[i])-F(y[i]) for i in range(1, n-1)]
                pairs = [(a-b, x-w) for a, x in zip(grad, change) for b, w in zip(grad, change)]
                expected = sum(p*q for p, q in pairs)/sum(p*p for p, q in pairs)
                self.assertEqual(center(y, z), (float(max(-.5, min(.5, expected))), False))
        self.assertEqual(center([.2]*9, [.3]*9), (0, True))

    def test_no_direction_at_touch(self):
        proof = dict(interval=[0., .5], inflated=[-.5, .5], status="bounded",
                     gain=[.75, 1.25], mode="affine")
        body = dict.fromkeys(NAMES[:3], [0., .5])
        body.update(dual=proof, joint=[0., .5])
        y = [.25+i*i/1024 for i in range(9)]
        z = [t+i/256 for i, t in enumerate(y)]
        truth = (0, 0, 1, 4, "step", .125, 2**-10, 1280, 128, y, z)
        _, p = window(truth, body)
        self.assertEqual(p[2][-1], 0)
        self.assertEqual(p[3], (.5, 0, 0))
        body["joint"] = [.125, .5]
        with self.assertRaisesRegex(ValueError, "joint"):
            window(truth, body)
        with self.assertRaisesRegex(ValueError, "tick"):
            tick(2**-18)

    def test_id_line_binding(self):
        request = b"toy input"
        a, b = [encode({"input_sha256": sha(request), "v": i}) for i in range(2)]

        def load(stream, accepted):
            blob = BytesIO()
            with ZipFile(blob, "w") as z:
                z.writestr("predictions.jsonl", stream)
            proof = dict(asset="proofs21.zip", bytes=len(blob.getvalue()), zip_sha256=sha(blob.getvalue()),
                         jsonl_bytes=len(stream), jsonl_sha256=sha(stream))
            ids = ("00001", "00002")
            keys = ((0, 0, 4), (1, 0, 4))
            inventory = dict.fromkeys(keys, (request,))
            pins = dict(zip(ids, map(sha, accepted), strict=True))
            with patch.object(src, "Path") as path, patch.object(src, "IDS", ids), patch.object(
                    src, "bind", return_value=(inventory, keys, pins, proof)):
                path.return_value.open.return_value = blob
                return list(src.rows("memory", {}))

        self.assertEqual(len(load(a+a, [a, a])), 2)
        with self.assertRaisesRegex(ValueError, "wrong bytes"):
            load(b+a, [a, b])
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            load(a+b, [a, b])
        with self.assertRaisesRegex(ValueError, "extra row"):
            load(a+a+a, [a, a])


if __name__ == "__main__":
    unittest.main()
