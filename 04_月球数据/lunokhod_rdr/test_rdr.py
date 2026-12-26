"""Offline invariants and synthetic field-access tests. Never opens the raw directory."""
import csv
import json
import struct
import unittest
from unittest.mock import patch

from freeze import HERE, contract, sha
from audit import selected_geometry, compare
from score_memory import read_radius_mm
from transport import multipart


def rows(name):
    with (HERE/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Published(unittest.TestCase):
    def test_no_gaps_or_surplus(self):
        win,points,k = contract()
        audit = json.loads((HERE/"audit.json").read_text("utf8"))
        for name in ("products.csv","archive.csv","key_index.csv"):
            self.assertEqual(sha((HERE/name).read_bytes().replace(b"\r\n",b"\n")),audit[name+"_sha256_lf"])
        index = {p["key"]:p for p in rows("key_index.csv")}
        self.assertEqual(index.keys(),points.keys())
        manifest = rows("archive.csv")
        actual = {(int(e["orbit"]),i) for e in manifest
                  for i in range(int(e["first_record"]),int(e["last_record"])+1)}
        expected = {(int(p["orbit"]),int(p["record"])) for p in points.values()}
        self.assertEqual(actual,expected)
        self.assertEqual((len(manifest),len(actual),len(index)),(219,612,1266))
        self.assertEqual(sum(int(e["bytes"]) for e in manifest),156672)
        lengths = {int(p["orbit"]):int(p["file_bytes"]) for p in rows("products.csv")}
        for w,t in zip(win,manifest):
            self.assertEqual(t["site"],w["site"])
            self.assertEqual(t["url"],k[w["orbit"]]["url"][:-4]+".dat")
            self.assertEqual(int(t["first_byte"]),w["byte_start"])
            self.assertEqual(int(t["last_byte"]),w["byte_end"])
            self.assertTrue(int(t["last_byte"])<lengths[w["orbit"]])
            self.assertRegex(t["sha256"],r"^[0-9a-f]{64}$")
            for key in w["point_keys"].split("|"):
                v = index[key]
                _,r,s = map(int,key.split("/"))
                self.assertEqual(v["file"],t["file"])
                self.assertEqual(int(v["record_in_file_0"]),r-w["first_record"])
                base = int(t["first_byte"])+int(v["met_offset_0"])
                self.assertEqual(base,256*(r-1))
                self.assertEqual(int(v["lon_offset_0"])-int(v["met_offset_0"]),40*s)
                self.assertEqual(int(v["lat_offset_0"])-int(v["met_offset_0"]),40*s+4)

    def test_access_plan(self):
        self.assertFalse(json.loads((HERE/"protocol.json").read_text("utf8"))["score_authorized"])
        self.assertFalse(json.loads((HERE/"audit.json").read_text("utf8"))["real_score_fields_read"])
        for name in ("freeze.py","acquire.py","transport.py","labels.py","audit.py"):
            self.assertNotIn("score_memory",(HERE/name).read_text("utf8"))


class Synthetic(unittest.TestCase):
    def test_only_clock_and_xy(self):
        buf = bytearray(b"\xaa"*768)
        for s in range(1,6):
            start = 512
            struct.pack_into("<iI",buf,start,700,2**32-7)
            struct.pack_into("<ii",buf,start+40*s,-250000001,79999999)
            with patch("struct.unpack_from",wraps=struct.unpack_from) as spy:
                self.assertEqual(selected_geometry(bytes(buf),start,s),(700,2**32-7,-250000001,79999999))
            self.assertEqual([(c.args[0],c.args[2]) for c in spy.call_args_list],
                             [("<iI",start),("<ii",start+40*s)])
        for start,spot in [(1,1),(-256,1),(768,1),(0,0),(0,6),(0,True)]:
            with self.assertRaises(ValueError):
                selected_geometry(bytes(buf),start,spot)

    def test_reject_wrong_key_or_position(self):
        p = dict(key="10/21/4",site="synthetic",orbit="10",record="21",spot="4",met="71",tick="101",
                 lon_e_deg="2.0000001",lat_n_deg="-3.0000001")
        w = dict(site="synthetic",point_keys=p["key"],orbit=10,first_record=20,last_record=21,
                 byte_start=19*256,nbytes=512)
        buf = bytearray(512)
        struct.pack_into("<iI",buf,256,71,101)
        struct.pack_into("<ii",buf,256+160,20000001,-30000001)
        self.assertEqual(compare(bytes(buf),w,p),256)
        for k,v in [("met","70"),("tick","102"),("lon_e_deg","2.0000000"),("lat_n_deg","-3.0"),
                    ("record","20"),("spot","3"),("key","10/21/3"),("site","other")]:
            with self.assertRaises(ValueError):
                compare(bytes(buf),w,{**p,k:v})
        with self.assertRaises(ValueError):
            compare(bytes(buf[:-1]),w,p)

    def test_single_value_synthetic_only(self):
        for s in range(1,6):
            # Independent one-based positions from the FMT.
            i = [49,89,129,169,209][s-1]-1
            buf = bytearray(b"\xcc"*256)
            token = 123456789+s
            buf[i:i+4] = token.to_bytes(4,"little",signed=True)
            with patch("struct.unpack_from",wraps=struct.unpack_from) as spy:
                self.assertEqual(read_radius_mm(bytes(buf),spot=s),token)
            spy.assert_called_once_with("<i",bytes(buf),i)
            for bad in [-1,-2,0]:
                buf[i:i+4] = bad.to_bytes(4,"little",signed=True)
                with self.assertRaises(ValueError):
                    read_radius_mm(bytes(buf),spot=s)
        for data,s in [(bytes(255),1),(bytes(512),1),(bytes(256),6),(bytes(256),True),(bytes(256),0),
                       (bytearray(256),1)]:
            with self.assertRaises(ValueError):
                read_radius_mm(data,spot=s)

    def test_multipart_boundaries(self):
        t = "multipart/byteranges; boundary=<demo>"
        spans = [(256,511),(2048,2303)]
        blobs = [b"\x00"*256,b"\xff"*256]
        body = b"".join(b"--<demo>\r\nContent-Type: application/octet\r\nContent-Range: bytes "+
                        f"{a}-{b}/2560".encode()+b"\r\n\r\n"+data+b"\r\n"
                        for (a,b),data in zip(spans,blobs))+b"--<demo>--\r\n"
        self.assertEqual(multipart(t,body,spans,2560),blobs)
        for altered in (body[:-5],body.replace(b"511",b"510"),body.replace(b"/2560",b"/2561"),body+b"x"):
            with self.assertRaises(ValueError):
                multipart(t,altered,spans,2560)
        with self.assertRaises(ValueError):
            multipart(t,body,list(reversed(spans)),2560)


if __name__=="__main__":
    unittest.main()
