"""Synthetic journal faults and post-custody public verification. No private file access."""
from dataclasses import replace
import unittest
from unittest.mock import patch

from archive import digest, registry
from archive_index import assemble, public_index, verify_public


class PublicArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = registry()
        events = []
        for i, job in enumerate(cls.jobs):
            events.extend([dict(window=job.window, attempt=i+1, phase="begin", start=i*3, charge=job.size+1),
                           dict(window=job.window, attempt=i+1, phase="end", end=i*3+1, status=206,
                                sha256=digest(str(i).encode("ascii")))])
        cls.events = events
        cls.index, cls.requests = assemble(cls.jobs, events)

    def test_synthetic_integrity(self):
        records, summary = verify_public(self.jobs, self.index, self.requests)
        self.assertEqual(summary["charged_body_bytes"], 259840)
        r = records[self.jobs[-1].window]
        with patch("archive_index.verify", return_value=r.sha256) as verify:
            self.assertEqual(r.check_local(), r.sha256)
            verify.assert_called_once_with(r.job, r.sha256)
        with self.assertRaises(ValueError):
            assemble(self.jobs, self.events[:-1])
        with self.assertRaises(ValueError):
            verify_public(self.jobs, self.index, self.requests[:-1])

    def test_tampering(self):
        for name, val in [("sha256", "a"*63), ("file", "other.bin"), ("nbytes", 0),
                          ("first_record", 99), ("byte_end", 1234)]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify_public(self.jobs, [self.index[0] | {name:val}] + self.index[1:], self.requests)
        for name, val in [("min_gap_ms", 1499), ("attempt", 9), ("charge", 1), ("status", 200)]:
            bad = self.requests[:1] + [self.requests[1] | {name:val}] + self.requests[2:]
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify_public(self.jobs, self.index, bad)
        with self.assertRaises(ValueError):
            verify_public([replace(self.jobs[0], span=replace(self.jobs[0].span, first=1, last=1))] +
                          self.jobs[1:], self.index, self.requests)

    def test_retry_accounting(self):
        first = self.events[0]
        failure = dict(window=first["window"], attempt=1, phase="end", end=1, status=503,
                       failure="HTTP", retryable=True)
        later = []
        for e in self.events:
            t = "start" if e["phase"] == "begin" else "end"
            later.append(e | {t:e[t]+3, "attempt":e["attempt"]+1})
        index, attempts = assemble(self.jobs, [first, failure] + later)
        _, summary = verify_public(self.jobs, index, attempts)
        self.assertEqual(summary["failures"], 1)
        self.assertEqual(summary["charged_body_bytes"], 259840+self.jobs[0].size+1)

    def test_published_index(self):
        with patch("archive_index.verify", side_effect=AssertionError):
            records = public_index()
        self.assertEqual(len(records), 436)
        self.assertEqual(sum(r.job.size for r in records.values()), 259840)


if __name__ == "__main__":
    unittest.main()
