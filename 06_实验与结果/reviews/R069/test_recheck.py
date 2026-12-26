"""Offline R069 tests. No job, OUT directory, camera kernel, external label or asset path."""
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path, PurePosixPath
from types import SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for name in ("OMP", "OPENBLAS", "MKL", "BLIS", "NUMEXPR"):
    os.environ[name+"_NUM_THREADS"] = "1"
sys.path[:0] = [str(HERE), *(str(ROOT/k) for k in ("04_月球数据", "05_算法代码",
                "05_算法代码/aperture_stage", "05_算法代码/aperture_image"))]

import sensor_recheck as rc
import numpy as np
from geometry import Artificial, grid_classes, orbit
import sensor
import delivery


def product(index, **overrides):
    pid = rc.IDS[index]
    x = dict(PDS_VERSION_ID="PDS3", PRODUCT_ID=pid, RECORD_TYPE="FIXED_LENGTH", RECORD_BYTES=5064,
             LABEL_RECORDS=1, FILE_RECORDS=104449, DATA_SET_ID="LRO-L-LROC-3-CDR-V1.0",
             PRODUCT_TYPE="CDR", INSTRUMENT_ID="LROC", PRODUCT_VERSION_ID="v1.9",
             ORIGINAL_PRODUCT_ID="artificial", ORBIT_NUMBER=14225+2*index, FRAME_ID="RIGHT",
             CROSSTRACK_SUMMING=1, DATA_QUALITY_ID=0, LINE_EXPOSURE_DURATION="0.422933 <ms>",
             SAMPLE_TYPE="LSB_INTEGER", SAMPLE_BITS=16, LINE_SAMPLES=5064, LINES=52224,
             NULL=-32768, VALID_MINIMUM=-32752, SCALING_FACTOR="3.05185094759972E-5",
             UNIT='"I/F"', OFFSET=0)
    x["^IMAGE"] = 2
    timing = dict(spacecraft_clock_preroll_count="fake", spacecraft_clock_start_count="fake1",
                  spacecraft_clock_stop_count="fake2", line_code="3", line_exposure_code="4",
                  preroll_time="1901-01-01T00:00:00Z", start_date_time="1901-01-01T00:00:01Z",
                  stop_date_time="1901-01-01T00:00:02Z")
    for name in ("LRO:SPACECRAFT_CLOCK_PREROLL_COUNT", "SPACECRAFT_CLOCK_START_COUNT",
                 "SPACECRAFT_CLOCK_STOP_COUNT", "LRO:LINE_CODE", "LRO:LINE_EXPOSURE_CODE"):
        x[name] = timing[name.split(":")[-1].lower()]
    x.update(START_TIME=timing["start_date_time"], STOP_TIME=timing["stop_date_time"])
    x["LRO:PREROLL_TIME"] = timing["preroll_time"]
    x.update(overrides)
    raw = ("".join(f"{k} = {v}\r\n" for k, v in x.items() if v is not None)+"END").encode().ljust(5064)
    p = dict(id=pid, original_id="artificial", timing=timing, header_sha256=rc.sha(raw))
    return pid, raw, raw, p


class VirtualImage(BytesIO):
    def __init__(self, top, dn):
        super().__init__(dn.tobytes())
        self.offset = 5064+10128*top

    def seek(self, pos):
        if pos != self.offset:
            raise ValueError("incorrect byte address")
        super().seek(0)
        return self.offset


class Review(unittest.TestCase):
    def test_metadata(self):
        check = rc.header_checker(ROOT/rc.STAGE/"sensor.py")
        for i in (0, 1):
            report = rc.header(*product(i), check)
            self.assertEqual(report["explicit_units"], dict(UNIT="I/F"))
            report = rc.header(*product(i, OFFSET=None, UNIT=None), check)
            self.assertFalse(report["explicit_offset"] or report["explicit_units"])
            for change in (dict(OFFSET=1), dict(UNIT="m"), dict(NULL=0), dict(VALID_MINIMUM=-32750),
                           dict(SCALING_FACTOR="0.00003"), dict(SAMPLE_TYPE="MSB_INTEGER"),
                           dict(START_TIME="1901-01-01T00:00:02Z"), dict(LINES=52223)):
                self.assertRaises(ValueError, rc.header, *product(i, **change), check)
            pid, raw, label, p = product(i)
            self.assertRaises(ValueError, rc.header, pid, raw, product(1-i)[1], p, check)
            self.assertRaises(ValueError, rc.header, pid, raw[:-1], label, p, check)

    def test_scaled_if_exact_label(self):
        check = rc.header_checker(ROOT/rc.STAGE/"sensor.py")
        # Synthetic product, using only the unit, scale and channel settings reported by the owner.
        scaled = dict(UNIT='"Scaled I/F"', OFFSET=None, SCALING_FACTOR="3.05185094759972e-05",
                      **{"LRO:CHANNEL_A_OFFSET": 39, "LRO:CHANNEL_B_OFFSET": 77})
        for i in (0, 1):
            report = rc.header(*product(i, **scaled), check)
            self.assertEqual(report["explicit_units"], {"UNIT": "Scaled I/F"})
            self.assertFalse(report["explicit_offset"])
            for change in (dict(UNIT='"SCALED I/F"'), dict(UNIT='"scaled I/F"'),
                           dict(UNIT='"Scaled I/F "'), dict(UNIT='"Scaled  I/F"'),
                           dict(UNIT='"Scaled I/F extra"'), dict(UNIT='""Scaled I/F""'),
                           dict(UNIT="Scaled I/F"), dict(UNIT='"Scaled radiance"'),
                           dict(UNIT=None, UNITS='"Scaled I/F"'), dict(UNIT=None, SAMPLE_UNIT='"Scaled I/F"'),
                           dict(UNITS='"I/F"'), dict(SAMPLE_UNIT='"W"'), dict(OFFSET=39),
                           dict(VALUE_OFFSET=77), dict(SCALING_FACTOR="32767"), dict(SCALING_FACTOR="1"),
                           dict(SCALING_FACTOR="3.05185094759972001e-05"),
                           dict(SAMPLE_TYPE="MSB_INTEGER"), dict(PRODUCT_VERSION_ID="v1.1")):
                with self.subTest(scene=i, change=change):
                    self.assertRaises(ValueError, rc.header, *product(i, **(scaled | change)), check)

    def test_scaled_if_all_signed_codes(self):
        # Cover the entire signed domain once in science columns of a synthetic strip.
        dn = np.arange(-32768, 32768, dtype=np.int32)
        data = np.zeros((14, 5064), dtype="<i2")
        row, col = np.divmod(np.arange(dn.size), 5000)
        data[row, col+24] = dn
        result = sensor.to_if(data)[row, col+24]
        valid = dn >= -32752
        self.assertEqual(int(valid.sum()), 65520)
        self.assertTrue(np.isnan(result[~valid]).all())
        self.assertEqual(rc.SCALE, sensor.SCALE)
        self.assertNotEqual(rc.SCALE, 1/32767)
        reference = (dn[valid].astype(np.float64)/32767).astype("<f4")
        self.assertEqual(result[valid].tobytes(), reference.tobytes())

    def test_bounded_header_read(self):
        root = PurePosixPath("invented")
        assets, products, fs, reads = {}, [], {}, []

        class Prefix(BytesIO):
            def read(self, n=-1):
                if self.tell() != 0 or n != 5064:
                    raise AssertionError("past the attached header")
                reads.append(n)
                return super().read(n)

        for i in (0, 1):
            pid, raw, label, p = product(i)
            img, lbl = "local/eimmart_images/"+pid+".IMG", "local/eimmart_orbit/"+pid+".lbl"
            assets[img] = rc.sha(pid.encode())
            assets[lbl] = p["header_sha256"]
            products.append(dict(**p, bytes=528929736, image_sha256=assets[img]))
            fs[root/img] = NS(stat=lambda: NS(st_size=528929736),
                              open=lambda mode, buffering, buf=raw: Prefix(buf))
            fs[root/lbl] = NS(stat=lambda: NS(st_size=5064), read_bytes=lambda buf=label: buf)
        stage = NS(checked=lambda path, pin: products)
        job = dict(assets=assets, prediction={rc.PRODUCTS: rc.sha(rc.encode(products))})
        checker = rc.header_checker(ROOT/rc.STAGE/"sensor.py")
        with patch.object(rc, "safe", side_effect=fs.__getitem__), patch.object(rc, "header_checker", return_value=checker):
            report, _ = rc.headers(root, stage, job)
        self.assertEqual(reads, [5064, 5064])
        self.assertEqual(tuple(x["id"] for x in report), rc.IDS)

    def test_sealed_vs_private(self):
        import contract as c
        import prediction_stage as stage
        import observables as obs
        from test_image import two_spots, sensor as fake_info
        job_sha = "4"*64
        simulated = two_spots()
        site = simulated[0]["synthetic"]
        b = c.binding(site, job_sha)
        obs.layout.cache_clear()
        with patch.object(obs, "catalog", return_value=simulated):
            public, table = obs.summarize(site, {})
        obs.layout.cache_clear()
        files = {name: dict(sha256="d"*64, arrays=delivery.array_ids(v))
                 for name, v in (("maps.npz", {}), ("pressure.npz", table))}
        r = dict(binding=b, signature=c.sha(c.encode(b)), files=files, sensor=fake_info(), **public,
                 result=dict(status="no_overlap"), projected_images_sha256=None)
        raw = c.encode(r)
        self.assertEqual(rc.receipt(raw, site, job_sha, stage, rc.sha(raw)), fake_info())
        self.assertRaises(ValueError, rc.receipt, raw, site | dict(key="002"), job_sha, stage)
        self.assertRaises(ValueError, rc.receipt, raw, site, "5"*64, stage)
        r["sensor"]["finite"][0] -= 1
        self.assertRaisesRegex(ValueError, "changed private", rc.receipt, c.encode(r), site,
                               job_sha, stage, rc.sha(raw))

    def test_batch(self):
        Grid, _ = grid_classes()
        grid = Grid(48.3, 24.5)
        cams, streams, labels = {}, {}, {}
        site = dict(lon_E=48.3, lat_N=24.5)
        for i, pid in enumerate(rc.IDS):
            labels[pid] = dict(FRAME_ID="RIGHT", CROSSTRACK_SUMMING="1", PRODUCT_VERSION_ID="v1.9",
                               LINE_SAMPLES="5064", LINES="52224", LINE_EXPOSURE_DURATION="0.422933 <ms>")
            labels[pid]["LRO:SPACECRAFT_CLOCK_PREROLL_COUNT"] = "fake"
            backend = Artificial(grid.point, grid.axes, 1-2*i)
            cams[pid] = orbit.model(backend, labels).NAC(pid)
        projected = orbit.project(cams, 48.3, 24.5)
        for p in projected.values():
            p["reason"] = "ok"
        tops, hashes, counts = [], [], []
        for i, pid in enumerate(rc.IDS):
            top = round(projected[pid]["line"])-200
            tops.append(top)
            dn = (np.arange(400*5064).reshape(400, 5064)*31+i).astype("<i2")
            dn[0, 24] = -32768
            streams[pid] = VirtualImage(top, dn)
            actual = sensor.to_if(dn)
            hashes.append(delivery.identify(actual))
            counts.append(int(np.isfinite(actual).sum()))
            for k in (0, 51824):
                self.assertEqual(rc.strip(VirtualImage(k, dn), k), (hashes[-1], counts[-1]))
        info = dict(zero_height=projected, line0=tops, actual_line0=tops[:], strip_sha256=hashes, finite=counts)

        def project(cameras, lon, lat, h):
            self.assertEqual((lon, lat, h), (48.3, 24.5, 0.))
            return projected

        args = (site, cams, project, streams)
        self.assertLess(rc.inspect(info, *args), .002)
        shifted = deepcopy(info)
        shifted["line0"][0] += 1
        shifted["actual_line0"][0] += 1
        shifted["zero_height"][rc.IDS[0]]["line"] += 1
        self.assertRaisesRegex(ValueError, "wrong projection", rc.inspect, shifted, *args)
        self.assertRaisesRegex(ValueError, "strip identity", rc.inspect,
                               info | dict(strip_sha256=hashes[::-1]), *args)
        first = streams[rc.IDS[0]].getbuffer()
        first[100] ^= 1
        self.assertRaisesRegex(ValueError, "strip identity", rc.inspect, info, *args)
        first[100] ^= 1
        sites = [dict(**site, site=f"fake-{i}", key=f"{i:03}") for i in range(1, 365)]

        def records(s):
            return rc.encode([s["key"], "failed"]), info

        # Fast repetition for indexing. Both full-size strips independently checked above.
        known = {v: (hashes[j], counts[j]) for j, v in enumerate(streams.values())}
        with patch.object(rc, "strip", side_effect=lambda stream, top: known[stream]):
            result = rc.walk(sites, records, cams, project, streams, "a"*64)
            self.assertEqual(result["projections"], 728)
            for subset in (sites[::-1], sites[:-1], sites[:-1]+[sites[0]]):
                self.assertRaises(ValueError, rc.walk, subset, records, cams, project, streams, "a"*64)

    def test_half_and_writes(self):
        for x, expected in ((200.5, 0), (201.5, 2), (52023.5, 51824)):
            self.assertEqual(round(x)-200, expected)
        self.assertRaises(PermissionError, rc.readonly, "open", ("out", "w", os.O_WRONLY))
        self.assertRaises(PermissionError, rc.readonly, "os.rename", ("a", "b"))


if __name__ == "__main__":
    sys.addaudithook(rc.readonly)
    unittest.main(verbosity=2)
