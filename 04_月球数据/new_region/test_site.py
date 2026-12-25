"""Offline tests. No raw cache required."""
import csv
import io
import json
import math
import struct
import unittest

from shapely import Polygon, box
from screen import HERE, K, keep
from quality import projection, key
from gds import project, FIELDS, COLUMNS


class MockStream(io.BytesIO):
    def read(self, n, decode_content):
        return super().read(n)

    def stream(self, n, decode_content):
        while data := self.read(73, False):
            yield data


class Tests(unittest.TestCase):
    def test_binary_projection(self):
        data = bytearray(b"!"*512)
        struct.pack_into("<iI",data,256,12,2**31)
        struct.pack_into("<ii",data,256+200,-11,22)
        struct.pack_into("<I",data,256+236,1024)
        struct.pack_into("<H",data,256+240,77)
        select = projection({(12,2**31):[5]}, 100)
        out,size = select(MockStream(data),512)
        self.assertEqual(size,512)
        self.assertEqual(out.splitlines()[1:],[b"102,12,2147483648,5,-11,22,1024,77"])
        self.assertEqual(key(dict(met="12",sub="0.5000000000",spot="5")),(12,2**31,5))
        with self.assertRaises(ValueError):
            select(MockStream(data[:-1]),512)

    def test_csv_projection(self):
        data = bytearray(b"!"*322+b"\r\n")
        for i,(_,start,n) in FIELDS.items():
            data[start-1:start+n] = str(2 if i==12 else i).encode().rjust(n)+b","
        stream = b"Coordinated_Universal_Time,...\r\n"+bytes(data)
        out,size = project(MockStream(stream),len(stream))
        self.assertEqual(out,COLUMNS+b"\n1,2,3,11,2,14,15,23\n")
        self.assertEqual(size,len(stream))
        with self.assertRaises(ValueError):
            project(MockStream(stream[:-1]),len(stream))
        with self.assertRaises(ValueError):
            project(MockStream(stream),len(stream)-1)

    def test_published_geometry(self):
        regions = json.loads((HERE/"regions.json").read_text("utf8"))["sites"]
        def data(name):
            with (HERE/(name+".csv")).open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        tracks,checks,cameras = map(data,("tracks","checks","cameras"))
        self.assertEqual((len(regions),len(tracks),len(checks),len(cameras)),(2,28,28,8))
        self.assertEqual(sum(int(c["joined"]) for c in checks),86031)
        self.assertEqual(len({t["orbit"] for t in tracks}),28)
        self.assertTrue(all(int(c["reject_low"])==int(c["reject_tdc"])==0 for c in checks))
        for site in regions:
            lon,lat = site["center_lon_lat"]
            self.assertTrue(keep(lon,lat))
            ke = K*math.cos(math.radians(lat))
            self.assertEqual(site["preferred"],max(site["bands"],key=lambda s: site["bands"][s]["area"]))
            self.assertTrue(set(site["nac_orbits"]).isdisjoint(site["gds_all_orbits"]))
            self.assertEqual({p["pid"] for p in cameras if p["pid"] in site["cdr_ids"]},set(site["cdr_ids"]))
            for s,b in site["bands"].items():
                pts = [t for t in tracks if t["side"]==s and "NAC_DTM_"+t["site"]==site["dtm"]]
                self.assertEqual([int(t["orbit"]) for t in pts],b["orbits"])
                self.assertTrue(set(b["orbits"]).issubset(site["gds_all_orbits"]))
                self.assertGreaterEqual(len(pts),3)
                self.assertEqual(sum(int(t["frames"]) for t in pts),b["frames"])
                self.assertEqual(sum(int(t["spots"]) for t in pts),b["spots"])
                for t in pts:
                    self.assertGreaterEqual(int(t["frames"]),10)
                    self.assertGreaterEqual(float(t["north_span_km"]),.5)
                    self.assertLessEqual(float(t["off_max_deg"]),2)
                    self.assertEqual(sum(c["orbit"]==t["orbit"] for c in checks),1)
                poly = Polygon([((x-lon)*ke,(y-lat)*K) for x,y in b["lon_lat"]])
                self.assertAlmostEqual(poly.area,b["area"],places=7)
                w,n,e,south = b["rect_wnes"]
                self.assertTrue(poly.buffer(1e-8).covers(box((w-lon)*ke,(south-lat)*K,(e-lon)*ke,(n-lat)*K)))


if __name__=="__main__":
    unittest.main()
