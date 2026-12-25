"""Stage 3 offline tests. Injected in-memory response only, with no filesystem writes."""
from dataclasses import replace
from datetime import timedelta
from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from custody import Span
from pds import Product
from scan import check_history, decode, encode, query, read_projection
from test_custody import ORB, PRODUCT, T0, frame, window


class MockHTTP(unittest.TestCase):
    def setUp(self):
        self.product = Product(ORB, "data/lola_rdr/lro_no_04/" + PRODUCT.lower(), T0, T0+timedelta(hours=1))
        self.span = Span(ORB, PRODUCT, 3500, 121, 127)
        self.windows = (window(), window("B", 5, 1))
        self.body = b"".join(frame(i) for i in range(7))
        self.headers = {"Content-Length": "1792", "Content-Range": "bytes 30720-32511/896000"}
        self.response = SimpleNamespace(status_code=206, raw=BytesIO(self.body), headers=self.headers)

    def test_exact_request_with_fake_transport(self):
        getter = Mock(return_value=self.response)
        r = query(self.product, self.span, self.windows, getter)
        getter.assert_called_once()
        self.assertEqual(getter.call_args.args, (self.product.url("dat"),))
        kwargs = getter.call_args.kwargs
        self.assertTrue(kwargs["stream"])
        self.assertFalse(kwargs["allow_redirects"])
        self.assertEqual(kwargs["headers"]["Range"], "bytes=30720-32511")
        self.assertEqual(kwargs["headers"]["Accept-Encoding"], "identity")
        data = read_projection(r, self.span, self.windows)
        self.assertEqual(len(data), 12)
        raw = encode(data)
        self.assertEqual(decode(raw, self.windows), data)
        self.assertEqual(raw.splitlines()[0], b"window,clock_key,record,flag_u32,off_u16")
        for bad in [raw[:-1], raw+b"\n", raw.replace(b"77/", b"70/")]:
            with self.assertRaises(ValueError):
                decode(bad, self.windows)

    def test_fail_before_read_or_send(self):
        getter = Mock()
        with self.assertRaises(ValueError):
            query(self.product, replace(self.span, orbit=88), self.windows, getter)
        getter.assert_not_called()
        for status, change in [(302, {}), (200, {}), (206, {"Content-Length": "1791"}),
                               (206, {"Content-Encoding": "gzip"}),
                               (206, {"Content-Range": "bytes 30720-32511/896001"})]:
            r = SimpleNamespace(status_code=status, raw=BytesIO(self.body), headers=self.headers | change)
            with self.assertRaises(ValueError):
                read_projection(r, self.span, self.windows)
            self.assertEqual(r.raw.tell(), 0)

    def test_receipts(self):
        ok = dict(orbit=ORB, url=self.product.url("dat"), range=[30720, 32511], start=4, end=5,
                  charge=1792, status=206, projected_sha256="b"*64)
        failed = {**ok, "start": 0, "end": 1, "status": 503, "failure": "HTTP", "retryable": True}
        del failed["projected_sha256"]

        def replay(log, cap=5000, count=2):
            return check_history(log, {ORB:self.product}, {ORB:self.span}, cap, count, 1.5)

        with patch("scan.ORBITS", (ORB,)):
            done, counts, charge = replay([failed, ok])
            self.assertEqual((list(done), counts[ORB], charge), ([ORB], 2, 3584))
            for log in [[ok, ok], [failed, ok | {"start":2}], [ok | {"range":[0,1791]}],
                        [ok | {"url":self.product.url("lbl")}], [failed | {"retryable":False}]]:
                with self.assertRaises(ValueError):
                    replay(log)
            with self.assertRaises(ValueError):
                replay([failed, ok], cap=3584)
            with self.assertRaises(ValueError):
                replay([failed, ok], count=1)


if __name__ == "__main__":
    unittest.main()
