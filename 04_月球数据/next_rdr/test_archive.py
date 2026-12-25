"""Fabricated bodies only. Never read or write the private archive."""
from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import MagicMock, patch

from archive import Job, opaque, registry, replay, digest
from custody import Span
from pds import BASE


def window(n):
    return Job(f"77-2-{n}", Span(77, "LOLARDR_110350000", 3000, 11, 10+n),
               BASE+"data/lola_rdr/lro_no_04/lolardr_110350000.dat", '"abc"', "example")


def fake_http(job, blob, changes=None, code=206):
    http = MagicMock()
    response = MagicMock()
    http.get.return_value.__enter__.return_value = response
    response.status_code = code
    response.headers = {"Content-Length": str(job.size), "ETag": job.etag, "Last-Modified": job.modified,
                        "Content-Range": f"bytes 2560-{2559+job.size}/768000"} | (changes or {})
    stream = BytesIO(blob)
    response.raw.read.side_effect = lambda n, decode_content: stream.read(n)
    return http, response


class Sealing(unittest.TestCase):
    def test_exact_windows_no_decoder(self):
        for n in (1, 2, 3):
            job = window(n)
            blob = bytes(range(256))*n
            http, r = fake_http(job, blob)
            with patch("struct.unpack", side_effect=AssertionError), patch("struct.unpack_from", side_effect=AssertionError):
                value = opaque(http, job, {})
                self.assertEqual((value, digest(value)), (blob, digest(blob)))
            r.raw.read.assert_called_once_with(len(blob)+1, decode_content=False)
            kwargs = http.get.call_args.kwargs
            self.assertEqual(kwargs["headers"]["If-Match"], job.etag)
            self.assertEqual(kwargs["headers"]["Range"], f"bytes=2560-{2559+job.size}")
            self.assertTrue(kwargs["stream"])
            self.assertFalse(kwargs["allow_redirects"])
        with self.assertRaises(ValueError):
            window(4)
        with self.assertRaises(ValueError):
            replace(job, window="../escape")

    def test_header_rejection_precedes_read(self):
        job = window(1)
        for code, change in [(200, {}), (302, {}), (412, {}), (206, {"ETag": '"def"'}),
                             (206, {"Content-Range":"bytes 2560-2815/768001"}),
                             (206, {"Last-Modified":"new"}), (206, {"Content-Length":"257"})]:
            http, response = fake_http(job, bytes(job.size), change, code)
            with self.assertRaises(ValueError):
                opaque(http, job, {})
            response.raw.read.assert_not_called()
        for n in (255, 257):
            with self.assertRaises(ValueError):
                opaque(fake_http(job, bytes(n))[0], job, {})

    def test_recovery_and_caps(self):
        job = window(1)
        events = []
        for i in range(3):
            start = dict(window=job.window, phase="begin", attempt=i+1, charge=257, start=3*i)
            failure = dict(window=job.window, phase="end", attempt=i+1, end=3*i+1,
                           status=503, failure="HTTP", retryable=True)
            events.extend([start, failure])
        good = dict(window=job.window, phase="end", attempt=3, end=7, status=206, sha256="a"*64)
        done, tries, spent, _, _ = replay([job], events[:-1]+[good])
        self.assertEqual((done, tries, spent), ([good], 0, 770))
        self.assertEqual(replay([job], events[:-1], pending_ok=True)[-1], events[-2])
        for bad in [events[:-1], events + [start|{"attempt":4,"start":9}],
                    events[:-1]+[failure|{"retryable":False}], events[:-2]+[start|{"start":4.9}]]:
            with self.assertRaises(ValueError):
                replay([job], bad)
        with patch("archive.CAP", 769), self.assertRaises(ValueError):
            replay([job], events[:-1]+[good])

    def test_public_plan(self):
        jobs = registry()
        self.assertEqual((len(jobs), sum(x.size for x in jobs)), (436, 259840))
        self.assertEqual(len({x.window for x in jobs}), 436)


if __name__ == "__main__":
    unittest.main()
