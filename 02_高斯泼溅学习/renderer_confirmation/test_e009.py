"""Contract tests with constants, blank arrays and existing development identifiers only."""
import itertools
from pathlib import Path
import tempfile
import unittest

from common import (ARMS, BASE, CFG, DEV_KEY, Ed25519PrivateKey, FLOAT, SHAPE, TILE,
                    encoded, image_record, locked, np, put, sha, signature)
from analysis_e009 import METRICS, aggregate, block_summary, finite_ci, finite_tail, rates
from bundle import (LIMITS, header_base, inspect, map_hashes, pack, path_for, unpack)
from cryptography.exceptions import InvalidSignature
from custody import noise_number, records, validate_roster
from score import ledger_from, summarize_worlds


def constant_contrasts():
    return [dict(angle=a, diameter=d, changed=c, T=t, A=x, H=h) |
            {m: {"L": .02, "J": .01}.get(m, -.01) for m in METRICS}
            for a, d, c, t, x, h in itertools.product((4, 16), (8, 12), *[(0, 1)]*4)]


class Protocol(unittest.TestCase):
    def test_size_and_noise(self):
        self.assertEqual(len(ARMS), 20)
        self.assertEqual(len(set(ARMS)), 20)
        self.assertEqual(len(records([3, 9], "development")), 48)
        for bad in [[3, 3], [9, 3], [3, True], [3.0, 9], []]:
            with self.assertRaises(ValueError):
                validate_roster(bad, "development")
        self.assertEqual(noise_number(3, 12), 780)
        self.assertEqual((CFG["formal"]["high_exclusive"] << CFG["noise_shift"]).bit_length(), 37)
        self.assertEqual(len({noise_number(s, d) for s in (3, 9) for d in (8, 12)}), 4)

    def test_estimands(self):
        row = dict(pred_P=3., pred_M=2., pred_F=0., truth_P=1., truth_M=1., truth_F=0.,
                   mae_P=2., mae_M=0., mae_F=1.)
        summarize_worlds(row)
        self.assertEqual([row[k] for k in ("L", "J", "B", "paint", "MAE")], [1.]*5)
        row["pred_M"] = None
        summarize_worlds(row)
        self.assertIsNone(row["J"])
        self.assertIsNone(row["L"])

    def test_thresholds(self):
        d = constant_contrasts()
        self.assertEqual(block_summary(0, d, True)["success"], 1)
        bad = block_summary(0, d, False)
        self.assertEqual(bad["success"], 0)
        self.assertEqual(aggregate("development", [bad])["paired"], {})
        default = [r for r in d if (r["T"], r["A"], r["H"]) == (1, 0, 1)]
        for i, row in enumerate(default):
            row["L"] = 0 if i < 2 else .04
        self.assertEqual(block_summary(0, d, True)["success"], 1)
        default[2]["L"] = 0
        self.assertEqual(block_summary(0, d, True)["failure"], "L_wins")
        d = constant_contrasts()
        d[0]["abs_F"] = -.011
        self.assertEqual(block_summary(0, d, True)["failure"], "marginal_abs_F")
        for row in d:
            row["abs_F"] = 1.
        d[5]["abs_F"] = -8.
        self.assertEqual(block_summary(0, d, True)["failure"], "default_abs_F")

    def test_math_only(self):
        self.assertAlmostEqual(finite_tail(4, 2, 2, 2), 1/6)
        self.assertEqual(finite_ci(4, 2, 2), [.5, 1.])
        self.assertEqual(finite_ci(4, 2, 0), [0., .5])
        self.assertFalse(rates(40, 25)["reject"])
        result = rates(40, 26)
        self.assertTrue(result["reject"])
        self.assertAlmostEqual(result["iid_reference_p"], .0403452338759962)
        self.assertAlmostEqual(result["finite_p"], result["iid_reference_p"], places=6)
        self.assertEqual(rates(40, 0)["finite_p"], 1.)
        self.assertEqual(rates(40, 40)["finite_interval"][1], 1.)


class Transport(unittest.TestCase):
    def setUp(self):
        parent = BASE/"runs"
        parent.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=parent)
        self.addCleanup(tmp.cleanup)
        self.inbox, self.pred = Path(tmp.name)/"inbox", Path(tmp.name)/"pred"
        self.key = Ed25519PrivateKey.from_private_bytes(DEV_KEY)
        self.raw = np.zeros(TILE, dtype=FLOAT).tobytes()
        self.jobs = [image_record(sha(bytes([j])), 4, self.raw) for j in range(4)]
        for job in self.jobs:
            put(self.inbox/"frames"/(job["id"]+".bin"), self.raw)
        self.index = dict(study="E009", phase="development", freeze=locked(), jobs=self.jobs,
                          public_key=self.key.public_key().public_bytes_raw().hex())
        self.release = signature(self.index)
        self.maps = np.zeros(SHAPE, dtype=FLOAT)

    def mock(self, pos, *, drift=False, failure=False):
        head = header_base(self.release, self.jobs[pos], pos)
        head.update(start_sha=sha(b"fixture"), z0_sha=sha(self.maps[0, 0].tobytes()),
                    checks={k: 0. for k in LIMITS}, setup_ns=1, peak_bytes=1)
        grids = self.maps.copy()
        if drift:
            grids[16] = .125
        if failure:
            grids[0] = np.nan
        head["arms"] = [dict(status="numeric" if failure and not i else "ok", fit_ns=2,
                             maps=map_hashes(pair)) for i, pair in enumerate(grids)]
        return pack(self.key, head, grids)

    def test_signature_and_controls(self):
        args = (self.release, self.jobs[0], 0)
        public = self.key.public_key()
        packet = self.mock(0)
        unpack(public, packet, *args)
        unpack(public, self.mock(0, failure=True), *args)
        with self.assertRaises(InvalidSignature):
            unpack(public, packet[:-1]+b"1", *args)
        with self.assertRaises(ValueError):
            unpack(public, packet[:-50000], *args)
        with self.assertRaises(ValueError):
            unpack(public, packet, self.release, self.jobs[1], 0)
        with self.assertRaises(ValueError):
            unpack(public, self.mock(0, drift=True), *args)

    def test_recovery(self):
        check = lambda **kw: inspect(self.index, self.inbox, self.pred, **kw)
        self.assertEqual(check(resume=True), list(range(4)))
        put(path_for(self.pred, self.jobs[2]), self.mock(2))
        with self.assertRaises(ValueError):
            check(resume=True)
        put(path_for(self.pred, self.jobs[0]), self.mock(0))
        self.assertEqual(check(resume=True), [1, 3])
        with self.assertRaises(ValueError):
            check()
        put(path_for(self.pred, self.jobs[1]), self.mock(1, failure=True))
        put(path_for(self.pred, self.jobs[3]), self.mock(3))
        with self.assertRaises(ValueError):
            check()
        report = check(signing_key=self.key)
        self.assertEqual(check(), report)
        self.assertEqual(check(resume=True), [])
        self.assertEqual(report["numeric_failures"], 1)
        with self.assertRaises(ValueError):
            put(path_for(self.pred, self.jobs[0]), b"replace")
        put(self.pred/"surplus", b"x")
        with self.assertRaises(ValueError):
            check()

    def test_mapping(self):
        fields = {k: v for k, v in self.index.items() if k != "jobs"}
        ledger = fields | dict(seeds=[3, 9], rows=records([3, 9], "development"))
        ledger["rows"][0]["block"] ^= 1
        put(self.pred/"ledger.json", encoded(ledger))
        with self.assertRaises(ValueError):
            ledger_from(self.pred, fields | dict(private_commit=signature(ledger)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
