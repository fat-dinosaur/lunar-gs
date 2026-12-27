"""All byte sources and responses here are generated in memory, including file handles."""
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import stat
import struct
import sys
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from primary_reader import (PIDS, SCENES, SPECIAL, Window, interpolate, plan, read_local,
                            read_ranges, reader)
from primary_reader.spec import FILE_BYTES, scene


class Fabricated:
    """A tiny sparse byte oracle. No file, network session or giant array."""
    def __init__(self, pid=PIDS[0], codes=None):
        self.pid = pid
        self.codes = {} if codes is None else codes
        self.header = ("FAKE LABEL "+pid).encode().ljust(5064, b" ")
        self.spec = replace(scene(pid), header_sha256=sha256(self.header).hexdigest())
        self.requests, self.reads = [], []
        self.changed = False
        self.tweak = lambda r: None

    def word(self, row, col):
        return self.codes.get((row, col), (17*row+3*col) % 32000)

    def fetch(self, start, count):
        self.reads.append((start, count))
        if start == 0 and count == 5064:
            return self.header
        if start < 5064 or start % 2 or count % 2 or start+count > 528929736:
            raise AssertionError("invalid span")
        first = (start-5064)//2
        return b"".join(struct.pack("<h", self.word(*divmod(i, 5064)))
                        for i in range(first, first+count//2))

    @contextmanager
    def open_range(self, req):
        self.requests.append(req)
        start, stop = req.start, req.stop
        n = stop-start
        if req.headers != {"Range":f"bytes={start}-{stop-1}", "Accept-Encoding":"identity"}:
            raise AssertionError("request headers")

        def read(length, *, decode_content):
            if length != n or decode_content:
                raise AssertionError("read outside exact range")
            return self.fetch(start, length)

        response = SimpleNamespace(status_code=206, url=req.url, history=[],
            headers={"Content-Range": f"bytes {start}-{stop-1}/528929736",
                     "Content-Length": str(n), "ETag": '"synthetic-version"'},
            raw=SimpleNamespace(read=read))
        self.tweak(response)
        yield response

    def allow_test_label(self):
        def fake_record(pid):
            if pid != self.pid:
                raise AssertionError("unexpected PID")
            return self.spec
        return patch.object(reader, "scene", fake_record)

    def read(self, win, **kwargs):
        with self.allow_test_label():
            return read_ranges(self.pid, win, self.open_range, **kwargs)

    def read_virtual_file(self, win, *, size=528929736, seek_error=0, **kwargs):
        """Exercise the public local reader with a simulated seekable file descriptor."""
        def seek(i):
            self.position = i
            return i + seek_error

        def fstat(_):
            return SimpleNamespace(st_mode=stat.S_IFREG, st_size=size, st_ino=9, st_dev=1,
                                   st_mtime_ns=int(self.changed and len(self.reads) > 0))

        handle = SimpleNamespace(seek=seek, read=lambda n:self.fetch(self.position, n),
                                 fileno=lambda:123)
        with self.allow_test_label(), patch.object(Path, "open", return_value=nullcontext(handle)) as op, \
                patch.object(reader.os, "fstat", fstat):
            block = read_local(self.pid+".IMG", self.pid, win, **kwargs)
            op.assert_called_once_with("rb", buffering=0)
            return block


class ByteTests(TestCase):
    def test_origin_and_last_word(self):
        self.assertEqual(list(Window(0, 2, 24, 25).spans()), [(5112, 5114), (15240, 15242)])
        self.assertEqual(list(Window(0, 2).spans()), [(5064, 25320)])
        self.assertEqual(list(Window(52223, 52224, 5023, 5024).spans()), [(528929654, 528929656)])
        self.assertEqual(list(Window(52223, 52224, 5063, 5064).spans()), [(528929734, 528929736)])
        self.assertEqual(FILE_BYTES, 528929736)

    def test_bounds_types_and_limits(self):
        for args in [(-1, 3), (0, 52225), (4, 4), (3, 2), (0, 1, -1, 2), (0, 1, 3, 3),
                     (0, 1, 1, 5065), (True, 2), (0., 1), (0, np.bool_(True)), (0, 52224)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Window(*args)
        self.assertEqual(Window(np.int64(1), np.int32(3)).shape, (2, 5064))
        with self.assertRaises(ValueError):
            Window(0, 3).native(3, 7)

    def test_wrong_pid_or_path_rejected_before_open(self):
        w = Window(0, 1)
        with self.assertRaises(ValueError):
            list(plan("OTHER", w))
        with patch.object(Path, "open") as op, self.assertRaises(ValueError):
            read_local(PIDS[0]+".IMG", PIDS[1], w)
        op.assert_not_called()

    def test_label_refusal_before_payload(self):
        v = Fabricated()
        with self.assertRaisesRegex(ValueError, "label identity"):
            read_ranges(v.pid, Window(2, 4), v.open_range)
        self.assertEqual(v.reads, [(0, 5064)])

    def test_window_and_pair_identity(self):
        for pid in PIDS:
            for win in [Window(0, 3), Window(11, 15, 26, 60), Window(52222, 52224, 5015, 5064)]:
                r, f = Fabricated(pid), Fabricated(pid)
                a, b = r.read(win), f.read_virtual_file(win)
                self.assertEqual(r.requests, list(plan(pid, win)))
                self.assertEqual(r.reads, f.reads)
                self.assertEqual(a.pid, pid)
                self.assertTrue(all(z.url == SCENES[pid].img_url for z in r.requests))
                self.assertEqual(sum(n for _, n in r.reads), 5064+win.nbytes)
                self.assertEqual(a.packed_sha256, b.packed_sha256)
                values = [[f.word(i, j) for j in range(win.sample0, win.sample1)]
                          for i in range(win.line0, win.line1)]
                np.testing.assert_array_equal(a.raw, values)
                np.testing.assert_array_equal(a.signal, b.signal)
                np.testing.assert_array_equal(a.valid, b.valid)
                self.assertFalse(a.signal.flags.writeable or a.raw.flags.writeable or a.valid.flags.writeable)

    def test_record_stride_and_endian(self):
        w = Window(0, 2, 26, 28)
        r = Fabricated(codes={(0,26):0x1234, (0,27):-2, (1,26):0x7fff, (1,27):-32752})
        payload = bytes.fromhex("34 12 fe ff ff 7f 10 80")
        b = r.read(w, expected_sha256=sha256(payload).hexdigest())
        self.assertEqual(r.reads, [(0,5064), (5116,4), (15244,4)])
        np.testing.assert_array_equal(b.raw, [[4660, -2], [32767, -32752]])
        np.testing.assert_allclose(b.signal, b.raw/32767., atol=0., rtol=3e-15)
        self.assertEqual(b.raw.dtype.str, "<i2")

    def test_equal_length_bad_bytes_need_independent_hash(self):
        w = Window(0, 1, 40, 41)
        r = Fabricated(codes={(0,40):0x1234})
        actual = r.read(w)
        a = Fabricated(codes={(0,40):0x3412})
        self.assertTrue(a.read(w).valid.item())  # swapped yet plausible
        with self.assertRaisesRegex(ValueError,"digest"):
            a.read(w, expected_sha256=actual.packed_sha256)
        with self.assertRaisesRegex(ValueError,"digest"):
            r.read_virtual_file(Window(0, 1, 41, 42), expected_sha256=actual.packed_sha256)

    def test_every_signed_code(self):
        # 16 x 4096 unique int16 codes, all inside the conservative detector domain.
        r = Fabricated()
        r.word = lambda i, j: i*4096+j-100-32768
        b = r.read(Window(0,16,100,4196))
        expected = np.arange(-32768,32768).reshape(b.valid.shape)
        np.testing.assert_array_equal(b.raw, expected)
        self.assertEqual(set(SPECIAL), set(range(-32768,-32763)))
        np.testing.assert_array_equal(b.valid, expected >= -32752)
        self.assertEqual(b.valid.sum(),65520)
        self.assertTrue(np.isnan(b.signal[~b.valid]).all())
        np.testing.assert_allclose(b.signal[b.valid], expected[b.valid]/32767., atol=0., rtol=3e-15)
        self.assertTrue(b.valid[8,0] and b.signal[8,0] == 0.)

    def test_column_conventions(self):
        b = Fabricated().read(Window(0,1))
        for m, first, last in [(b.camera,24,5023), (b.imaging,25,5020), (b.interior,26,5017)]:
            np.testing.assert_array_equal(np.flatnonzero(m), np.arange(first, last+1))
        self.assertTrue(b.code_valid.all())
        np.testing.assert_array_equal(b.valid, b.interior)
        self.assertTrue(np.isnan(b.signal[0,[0,23,24,25,5018,5020,5021,5023,5024,5063]]).all())

    def test_local_short_changed_and_seek_failure(self):
        w = Window(3,4,26,52)
        for params in (dict(size=528929735), dict(size=528929737), dict(seek_error=1)):
            f = Fabricated()
            with self.assertRaises(ValueError):
                f.read_virtual_file(w, **params)
            self.assertEqual(f.reads, [])
        f = Fabricated()
        f.changed = True
        with self.assertRaisesRegex(ValueError,"changed"):
            f.read_virtual_file(w)

    def test_bad_response_before_read(self):
        w = Window(0,1,26,28)
        for bad in ({"Content-Range":"bytes 5117-5120/528929736"},
                    {"Content-Range":"bytes 5116-5119/528929735"},
                    {"Content-Range":"bytes 5115-5118/528929736"},
                    {"Content-Length":"3"}, {"Content-Encoding":"gzip"},
                    {"Content-Type":"multipart/byteranges"}, {"Transfer-Encoding":"chunked"},
                    {"ETag":'"changed"'}, {"content-length":"4"},
                    {"status_code":200}, {"status_code":302}, {"url":"wrong"}, {"history":[1]}):
            def tweak(resp):
                if len(r.requests) == 2:
                    for k, v in bad.items():
                        if k in ("url","history","status_code"):
                            setattr(resp,k,v)
                        else:
                            resp.headers[k] = v
            r = Fabricated()
            r.tweak = tweak
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                r.read(w)
            self.assertEqual(r.reads, [(0,5064)])

    def test_short_long_and_wrong_body_type(self):
        for malformed in (b"\x00", b"\x00"*3, bytearray(2), None):
            r = Fabricated()
            def tweak(resp):
                if len(r.requests) == 2:
                    resp.raw.read = lambda *a, **k: malformed
            r.tweak = tweak
            with self.assertRaisesRegex(ValueError, "short or long"):
                r.read(Window(1, 3, 26, 27))
            self.assertEqual(len(r.requests), 2)


class InterpolationTests(TestCase):
    def test_half_pixels_are_not_interpolation_support(self):
        b = Fabricated().read(Window(7,9))
        q = interpolate(b, [23.75,25.99,26,5017,5017.01,5023.49,26,26],
                        [7,7,7,8,7,7,6.999,8.001], valid=True)
        np.testing.assert_array_equal(q.valid,[False,False,True,True,False,False,False,False])
        self.assertTrue(np.isnan(q.signal[~q.valid]).all())

    def test_zero_weight_is_not_a_veto(self):
        b = Fabricated(codes={(10,32):-32768}).read(Window(10,12,31,33))
        s, v = b.window.native([0,1,.5,.5],[0,1,0,.5])
        q = interpolate(b,s,v,valid=True)
        np.testing.assert_array_equal(q.valid,[True,True,True,False])
        self.assertEqual(q.signal[2], b.signal[:,0].mean())
        self.assertTrue(np.isnan(q.signal[3]))
        self.assertFalse(interpolate(b, np.nextafter(31.,32.),10,valid=True).valid)

    def test_interior_weights_and_invalid_projections(self):
        b = Fabricated().read(Window(0,2,31,33))
        q = interpolate(b, [31.25,np.nan,np.inf,31], [.5,0.,1.,1.], valid=[True,True,True,False])
        self.assertAlmostEqual(q.signal[0],(31.25*3+.5*17)/32767.)
        self.assertTrue(np.isnan(q.signal[1:]).all())
        with self.assertRaises(ValueError):
            interpolate(b,31,0,valid=1)


if __name__ == "__main__":
    main()
