"""In-memory fixtures only. No scene, network, GPU or hidden calibration fields."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import 通用立体验证 as mb
from 通用立体验证 import access as a

FAKE = (b"cam0=[20 0 4; 0 20 3; 0 0 1]\ncam1=[20 0 5.25; 0 20 3; 0 0 1]\n"
        b"doffs=1.25\nbaseline=120\nwidth=9\nheight=7\n")


def png(mode="RGB", size=(9, 7)):
    data = BytesIO()
    Image.new(mode, size).save(data, "PNG")
    return data.getvalue()


class FakeResponse:
    def __init__(self, code=200, body=FAKE, **headers):
        self.status_code = code
        self.headers = headers
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, _):
        yield self._body


class Checks(unittest.TestCase):
    def test_geometry_prefix_only(self):
        valid, plain = a.camera_only(FAKE)
        self.assertEqual(valid.delta, 1.25)
        self.assertEqual(valid.principal(0), (3.5, 2.5))
        self.assertEqual(valid.principal(1), (4.75, 2.5))
        for suffix in (b"ignore=41\nbad_data\n", b"\xff\x00\n", b"cam0=malformed\n"):
            cam, kept = a.camera_only(FAKE.replace(b"\n", b"\r\n")+suffix)
            self.assertEqual((cam, kept), (valid, plain))
            self.assertNotEqual(a.digest(kept), a.digest(FAKE+suffix))
        self.assertEqual(plain, FAKE)
        self.assertEqual(tuple(v.split(b"=")[0].decode("ascii") for v in plain.splitlines()), a.KEYS)

    def test_refuse_bad_calibration(self):
        for bad in [FAKE[:32], b"bogus\n"+FAKE, FAKE+b"X"*8192,
                    FAKE.replace(b"=120", b"=0"), FAKE.replace(b"=120", b"=nan"),
                    FAKE.replace(b"1.25", b"-1.25"), FAKE.replace(b"0 20 3", b"0 20 4", 1),
                    FAKE.replace(b"20", b"21", 2), FAKE.replace(b"5.25", b"1e999"),
                    FAKE.replace(b"width=9", b"width=0"), FAKE.replace(b"0 0 1", b"0 1 1"),
                    FAKE.replace(b"20 0 4", b"20 1 4"), FAKE.replace(b"20 0 4", b"20 0 4 5"),
                    FAKE.replace(b"height=7", b"height=7 x=1")]:
            with self.assertRaises(ValueError):
                a.camera_only(bad)

    def test_endpoint_and_stage_boundary(self):
        for scene, name in a.ORDER:
            self.assertEqual(a.url(scene, name),
                             f"https://vision.middlebury.edu/stereo/data/scenes2014/datasets/{scene}/{name}")
        for name in ("../im0.png", "im0.png?x", "im1E.png", "all.zip", "disp0.pfm", "im1L.png"):
            self.assertRaises(ValueError, a.url, a.SCENES[0], name)
        for scene in ("", "../", "Adirondack-imperfect", "dummy"):
            self.assertRaises(ValueError, a.url, scene, "im0.png")
        with patch.object(mb, "pinned", side_effect=AssertionError("read attempt")):
            for scene in a.SCENES[1:]:
                self.assertRaises(ValueError, mb.load_development, None, scene=scene)

    def test_transfer_contract(self):
        for response in (FakeResponse(302), FakeResponse(403), FakeResponse(206), FakeResponse(404),
                         FakeResponse(body=b""), FakeResponse(**{"Content-Length": "17"}),
                         FakeResponse(**{"Content-Length": "10485760"}),
                         FakeResponse(**{"Content-Encoding": "gzip"}), FakeResponse(body=b"0"*8193)):
            with self.assertRaises(ValueError):
                a.bounded(response, a.FILES[0])
        self.assertEqual(a.bounded(FakeResponse(), a.FILES[0]), FAKE)

    def test_png_structure(self):
        cam = a.camera_only(FAKE)[0]
        raw = png()
        a.verify_png(raw, cam)
        for data in (b"PK\x03\x04", raw[:-1], raw+b"extra", png("L"), png(size=(7, 9)),
                     raw[:42]+bytes([raw[42]^1])+raw[43:]):
            with self.assertRaises((ValueError, OSError, SyntaxError)):
                a.verify_png(data, cam)

    def test_offline_replay_contract(self):
        # All bytes and names below are fixtures. No real cache or network access.
        from contextlib import redirect_stdout
        from io import StringIO
        import requests
        from tempfile import TemporaryDirectory

        raw = FAKE+b"skip-this-line\n"
        image = png()
        pins = {}
        for s, n in a.ORDER:
            full, subset = (raw, FAKE) if n == "calib.txt" else (image, image)
            pins[s, n] = dict(bytes=len(full), saved_bytes=len(subset),
                              sha256=a.digest(full), saved_sha256=a.digest(subset))
        missing = a.url(*a.ORDER[5])
        calls = []

        def send(session, endpoint, **opts):
            self.assertFalse(opts["allow_redirects"])
            self.assertTrue(opts["verify"])
            calls.append(endpoint)
            if endpoint == missing and calls.count(endpoint) == 1:
                raise requests.exceptions.ReadTimeout
            return FakeResponse(body=raw if endpoint.endswith(".txt") else image)

        parent = Path(__file__).resolve().parent
        with TemporaryDirectory(dir=parent, prefix="r366fixture_") as tmp, \
             patch.object(requests.Session, "get", send), patch.object(a, "pinned", return_value=pins), \
             patch.object(a.time, "sleep"), redirect_stdout(StringIO()):
            path = Path(tmp).resolve() / "MB14"
            self.assertTrue(path.is_relative_to(parent))
            self.assertTrue(a.fetch(path))
            self.assertFalse(a.fetch(path, remaining=True))
            self.assertTrue(a.fetch(path, retry_timeouts=True))
            self.assertRaises(ValueError, a.fetch, path, retry_timeouts=True)
            self.assertEqual(calls, [a.url(*k) for k in a.ORDER]+[missing])
            for s in a.SCENES:
                self.assertEqual((path/s/a.GEO).read_bytes(), FAKE)
                self.assertFalse((path/s/"calib.txt").exists())
                self.assertEqual(a.verify_scene(path, s).width, 9)
            bad = path/a.SCENES[0]/"im1.png"
            bad.write_bytes(b"!" + image[1:])
            self.assertRaises(ValueError, a.verify_scene, path, a.SCENES[0])

    def test_recovery_is_narrow(self):
        records = [dict(scene=s, name=n, state="ok") for s, n in a.ORDER]
        records[0]["state"] = "ReadTimeout"  # calibration cannot be retried here
        records[1].update(state="ReadTimeout", http=200)
        records[2].update(state="ValueError", http=404)
        records[4].update(state="ReadTimeout")
        records[8].update(state="ConnectTimeout")
        self.assertEqual(a.timed_out(records), [a.ORDER[4], a.ORDER[8]])
        records[5].update(state="ChunkedEncodingError", http=200)
        records[7].update(state="ChunkedEncodingError", http=200, bytes=321)
        self.assertEqual(a.timed_out(records), [a.ORDER[4], a.ORDER[5], a.ORDER[8]])
        self.assertRaises(ValueError, a.timed_out, records+[records[4]])
        self.assertRaises(ValueError, a.timed_out, records[:6])
        for r in records:
            r["state"] = "ok"
        self.assertRaises(ValueError, a.timed_out, records)


if __name__ == "__main__":
    unittest.main(verbosity=2)
