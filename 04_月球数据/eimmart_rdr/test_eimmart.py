"""Offline. Only synthetic streams, in-memory fake responses and a private scratch folder."""
from dataclasses import replace
from datetime import datetime, timedelta
from io import BytesIO
from math import degrees
import struct
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from identity import C,P,LOCAL,ORBIT,digest
from ledger import Job,decode,GAP_NS,CAP,check_set,replay
from official import scan_line

DATE = datetime(2009,1,1)
PROD = P.Product(ORBIT[0],"data/lola_rdr/lro_test/lolardr_090010000",DATE,DATE+timedelta(hours=2))
ETAG,MOD = '"synthetic:0"',"Wed, 13 Aug 2014 23:49:52 GMT"


class Raw(BytesIO):
    def read(self,n,decode_content=False):
        assert not decode_content and n>=0
        return super().read(n)


class Reply:
    def __init__(self,job,raw):
        self.status_code=206
        self.url=job.url
        self.history=[]
        a,b=job.span.byte_range
        self.headers={"Content-Length":str(job.size),"Content-Range":f"bytes {a}-{b}/{job.span.rows*256}",
                      "ETag":ETAG,"Last-Modified":MOD}
        self.raw=Raw(raw)


def sample(frames=2,fill=0):
    o=ORBIT[0]
    site=f"{o}-10-{frames}"
    raw=bytearray([fill])*((frames+2)*256)
    pts=[]
    for j in range(frames+2):
        tick=j*150_000_000
        at=j*256
        struct.pack_into("<iI",raw,at,200,tick)
        if 1<=j<=frames:
            struct.pack_into("<H",raw,at+240,30)
            for k in (1,3,5):
                struct.pack_into("<ii",raw,at+40*k,657000000+k,240000000+j)
                struct.pack_into("<I",raw,at+40*k+36,0x100)
                pts.append(C.Point(site,o,9+j,DATE+timedelta(seconds=200,milliseconds=35*j),
                                   200,tick,k,657000000+k,240000000+j,0,degrees(30/20000)))
    w=C.Window(site,o,10,frames,tuple(pts))
    span=C.Span(o,PROD.name,9999,101,102+frames)
    return w,span,bytes(raw)


def jobs(n=2):
    w,s,body=sample(n)
    piece=replace(s,first=s.first+1,last=s.last-1)
    return (Job("scan",f"{s.orbit}.csv",PROD.url("dat"),256*s.count,s),
            Job("packets",w.site+".bin",PROD.url("dat"),256*n,piece,ETAG,MOD),body)


class Check(unittest.TestCase):
    def test_clock_projection(self):
        from handoff import _flags
        spots = [dict(clock_key="1168/200/2147483648/1",utc="t",lon_e="65.0",lat_n="24.1")]
        row = dict(utc="t",lon="65",lat="24.10",met="200",sub="0.5",spot="1",flag="0",off="1.3")
        self.assertEqual(_flags(spots,[row])[0]["off"],"1.3")
        for rows in ([],[row,row],[dict(row,utc="x")],[dict(row,lat="24.1000001")],
                     [dict(row,sub="0.5000000001")],[dict(row,spot="2")]):
            with self.assertRaises(ValueError):
                _flags(spots,rows)

    def test_fields(self):
        w,s,raw=sample()
        stream=BytesIO(raw)
        calls=[]
        unpack=struct.unpack
        def watch(fmt,b):
            calls.append((stream.tell()-len(b),fmt))
            return unpack(fmt,b)
        with patch.object(C.struct,"unpack",watch):
            result=C.project(stream,s,[w])
        want=[]
        for j in range(4):
            want.append((256*j,"<iI"))
            if j in (1,2):
                for k in (1,3,5):
                    want.extend([(256*j+40*k,"<ii"),(256*j+40*k+36,"<I")])
                want.append((256*j+240,"<H"))
        self.assertEqual(calls,want)
        self.assertEqual(result,C.project(BytesIO(sample(fill=173)[2]),s,[w]))
        self.assertEqual(C.seal_plan([w],{s.orbit:s},result)[w.site].byte_range,(101*256,103*256-1))

    def test_bad_projection(self):
        w,s,raw=sample()
        for index in (0,4,40,44,76,240):
            bad=bytearray(raw)
            bad[256+index]^=1
            with self.assertRaises(ValueError):
                C.project(BytesIO(bad),s,[w])
        bad=bytearray(raw)
        bad[256+77]=4
        for other in [raw[:-1],raw+b"?",bad,raw[:256]+raw[512:768]*2+raw[768:]]:
            with self.assertRaises(ValueError):
                C.project(BytesIO(other),s,[w])
        for q in [dict(flag=1),dict(spot=0),dict(off_deg=2.1),dict(met=201)]:
            with self.assertRaises(ValueError):
                C.frames([replace(w,points=(replace(w.points[0],**q),*w.points[1:]))])

    def test_pds(self):
        w,s,_=sample()
        fs=C.frames([w])[s.orbit]
        p=replace(s,first=4961,last=5741)
        row=dict(product_start=DATE.isoformat(),product=PROD.name,product_records=s.rows)
        self.assertEqual(scan_line(row,fs,p)["scan_records"],781)
        with self.assertRaises(ValueError):
            scan_line(row,fs,replace(p,last=p.last+1))
        with self.assertRaises(ValueError):
            Job("metadata","other",P.BASE+"other",1)
        with self.assertRaises(ValueError):
            Job("metadata","lolardr.fmt",P.FORMAT,1)

    def test_version_and_opacity(self):
        for n in (1,2,3):
            scan,j,raw=jobs(n)
            piece=raw[256:-256]
            with patch.object(C,"project",side_effect=AssertionError):
                self.assertEqual(decode(j,Reply(j,piece)),(piece,len(piece),ETAG,MOD))
            for h in ({"Content-Encoding":"gzip"},{"Transfer-Encoding":"chunked"},
                      {"ETag":'W/"xyz"'},{"ETag":'"xyz"'},{"Last-Modified":"x"},
                      {"Content-Type":"multipart/byteranges"},{"Content-Range":"bytes 0-1/2"},
                      {"Content-Length":"4"}):
                r=Reply(j,piece)
                r.headers.update(h)
                with self.assertRaises(ValueError):
                    decode(j,r)
                self.assertEqual(r.raw.tell(),0)
            for b in (piece[:-1],piece+b"?"):
                with self.assertRaises(ValueError):
                    decode(j,Reply(j,b))
            with self.assertRaises(ValueError):
                decode(scan,Reply(scan,raw))

    def test_ledger(self):
        scan,j,_=jobs()
        log=[]
        for i,job in enumerate((scan,j),1):
            start=i*(GAP_NS+1)
            log.extend([dict(attempt=i,phase="begin",start_ns=start,reserve=job.size+1,**job.spec()),
                        dict(attempt=i,phase="end",end_ns=start+1,status=206,charge=job.size,
                             sha256="b"*64,etag=ETAG,modified=MOD)])
        self.assertEqual(replay(log)[1],[scan.size,j.size])
        for bad in [log[:-1],[*log[:2],dict(log[2],start_ns=2*GAP_NS),log[3]],
                    [dict(log[0],size=CAP,reserve=CAP+1),*log[1:]],
                    [log[0],dict(log[1],charge=scan.size+1,failure="timeout")]]:
            with self.assertRaises(ValueError):
                replay(bad)

    def test_packet_directory(self):
        _,j,raw=jobs()
        LOCAL.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=LOCAL) as temp:
            root=Path(temp)
            folder=root/"packets"
            folder.mkdir()
            body=raw[256:-256]
            (folder/j.name).write_bytes(body)
            (root/"journal.jsonl").write_text("test")
            receipt={j.name:digest(body)}
            check_set(root,[j],receipt)
            with self.assertRaises(ValueError):
                check_set(root,[j],{j.name:"0"*64})
            (folder/"journal.jsonl").write_text("wrong")
            with self.assertRaises(ValueError):
                check_set(root,[j],receipt)


if __name__=="__main__":
    unittest.main()
