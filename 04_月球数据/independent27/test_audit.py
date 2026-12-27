"""Offline destructive-input checks on in-memory copies, never the archive."""
from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import Mock

from attached import part, prefix
from audit import HERE, MARGIN, Obs, check_lines, footprint, read_csv, replay, rounded
from evidence import check_coverage, public_metadata, verify_pairs
from screen import dbf, frame


class GuardTests(TestCase):
    def setUp(self):
        self.rows,self.p,self.k = (read_csv(HERE/(tag+".csv")) for tag in ("observations","products","kernels"))
        self.record = json.loads((HERE/"audit.json").read_text("utf8"))

    def test_offline_geometry(self):
        out = replay(self.rows,self.p,self.k,self.record["search"]["exclusion_lookup"])
        self.assertEqual(rounded(out),self.record["audit"])
        for target in out["sites"].values():
            self.assertGreater(target["conditional_height_radius_m"],0)
            self.assertLess(target["conditional_clearance_with_1km_height_m"],0)
            self.assertLess(target["acute_axis_deg"],3)

    def test_shift_breaks_geometry(self):
        g = list(map(Obs,self.rows[:4]))
        w = footprint(g)
        self.assertGreater(min(check_lines(g,w)),1000*MARGIN)
        local,lonlat = frame(w["projection_origin"])
        for sign in (-1,1):
            shifted = deepcopy(w)
            shifted["rectangle"] = [lonlat((x+sign*.050,y)) for x,y in map(local,w["rectangle"])]
            with self.assertRaisesRegex(ValueError,"rectangle over edge"):
                check_lines(g,shifted)

    def test_same_source_across_pair(self):
        for p in self.p[2:4]:
            p["source_id"] = self.p[0]["source_id"]
        with self.assertRaisesRegex(ValueError,"collision"):
            verify_pairs(self.p,self.rows)

    def test_clock_mismatch(self):
        self.p[0]["clock_pre"] = self.p[-1]["clock_pre"]
        with self.assertRaisesRegex(ValueError,"clock_pre"):
            verify_pairs(self.p,self.rows)

    def test_coverage_stops_early(self):
        self.k[0]["stop_utc"] = self.k[0]["start_utc"]
        with self.assertRaisesRegex(ValueError,"time range"):
            check_coverage(self.k,self.p)

    def test_no_binary_fetch(self):
        for url in (self.p[0]["img"],self.k[0]["label_url"].replace(".lbl",".bc")):
            with self.assertRaisesRegex(ValueError,"metadata only"):
                public_metadata(url)
        with self.assertRaisesRegex(ValueError,"version changed"):
            list(dbf(b"not the pinned optical archive"))

    def test_no_raster_range(self):
        session = Mock()
        with self.assertRaisesRegex(ValueError,"header window only"):
            part(session,self.p[0]["img"],self.p[0]["file_bytes"],2048,5064)
        session.get.assert_not_called()

    def test_reject_bad_headers_before_read(self):
        session = Mock()
        fake = Mock()
        fake.raw.read.side_effect = AssertionError("read after wrong response")
        fake.headers = {"Content-Length":"2048","Content-Range":"bytes 0-2047/264467400"}
        session.get.return_value = Mock(__enter__=Mock(return_value=fake),__exit__=Mock(return_value=False))
        from unittest.mock import patch
        with patch("attached.time.sleep"):
            for status,cr in ((200,"bytes 0-2047/264467400"),(206,"bytes 1-2048/264467400")):
                fake.status_code = status
                fake.headers["Content-Range"] = cr
                with self.assertRaisesRegex(ValueError,"nonexact range"):
                    part(session,self.p[0]["img"],"264467400",0,2047)
            fake.raw.read.assert_not_called()

    def test_prefix_guard(self):
        p = self.p[0]
        label = ("PDS_VERSION_ID = PDS3\nRECORD_TYPE = FIXED_LENGTH\nRECORD_BYTES = 5064\n"
                 "LABEL_RECORDS = 1\n^IMAGE = 2\nFILE_RECORDS = 52225\n"
                 f"PRODUCT_ID = {p['pid']}\nORIGINAL_PRODUCT_ID = {p['source_id']}\n"
                 f"ORBIT_NUMBER = {p['orbit']}\n").encode("ascii").ljust(2048)
        prefix(p,label)
        with self.assertRaisesRegex(ValueError,"RECORD_BYTES"):
            prefix(p,label.replace(b"5064",b"2048"))


if __name__=="__main__":
    main()
