"""Full-cardinality synthetic batch. No actual nomination points, HTTP, or external data."""
from contextlib import redirect_stdout
from datetime import timedelta
from io import StringIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from identity import C, P, LOCAL, ORBIT, attach, table, need
from ledger import Book, GAP_NS
import ledger
from pipeline import scan, packets
from test_eimmart import DATE, ETAG, MOD, Raw


def artificial():
    spots,centers,flags=[],[],[]
    products,spans,data={},{},{}
    nw=nf=0
    for o in ORBIT:
        product=P.Product(o,f"data/lola_rdr/lro_test/lolardr_{o:09d}",DATE,DATE+timedelta(hours=1))
        products[o]=product
        block=bytearray()
        seq=0
        for _ in range(28):
            count=3 if nw<155 else 2
            nw+=1
            site=f"{o}-{seq}-{count}"
            centers.append(dict(window=site,orbit=o,first_seq=seq,frames=count))
            for j in range(count):
                row=bytearray([0xa5]*256)
                seconds,tick=divmod(seq*150_000_000,C.HZ)
                met=456000+o+seconds
                t=(DATE+timedelta(seconds=1,milliseconds=35*seq)).isoformat()
                struct.pack_into("<iI",row,0,met,tick)
                struct.pack_into("<H",row,240,0)
                for slot in range(1,4 if nf<158 else 5):
                    key=f"{o}/{met}/{tick}/{slot}"
                    local=f"{o}/{seq}/{slot}"
                    spots.append(dict(window=site,clock_key=key,local_id=local,utc=t,lon_e="11",lat_n="-9"))
                    flags.append(dict(clock_key=key,flag="0",off="0"))
                    struct.pack_into("<ii",row,slot*40,110000000,-90000000)
                    struct.pack_into("<I",row,slot*40+36,0)
                seq+=1
                nf+=1
                block.extend(row)
        spans[o]=C.Span(o,product.name,9999,101,100+seq)
        data[product.url("dat")]=bytes(block)
    need((nw,nf,len(spots))==(364,883,3374),"synthetic cardinalities")
    return spots,centers,flags,products,spans,data


class Server:
    def __init__(self,data):
        self.data=data
        self.requests=0

    def get(self,url,headers,timeout,allow_redirects,stream):
        self.requests+=1
        a,b=map(int,headers["Range"].removeprefix("bytes=").split("-"))
        source=self.data[url]
        payload=source[a-25600:b+1-25600]
        need(stream and not allow_redirects and headers["Accept-Encoding"]=="identity"
             and len(payload)==b-a+1 and (headers.get("If-Match")==ETAG if
             len(payload)<=768 else "If-Match" not in headers),"fake request")
        self.status_code=206
        self.url=url
        self.raw=Raw(payload)
        self.headers={"Content-Range":f"bytes {a}-{b}/{9999*256}","Content-Length":str(len(payload)),
                      "ETag":ETAG,"Last-Modified":MOD}
        self.history=[]
        return self

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self,*args):
        pass


class FullTest(unittest.TestCase):
    def test_synthetic_13(self):
        spots,centers,flags,products,spans,data=artificial()
        for wrong in [flags[:-1],flags[::-1],[dict(flags[0],flag="1"),*flags[1:]],
                      [dict(flags[0],off="2.01"),*flags[1:]]]:
            with self.assertRaises(ValueError):
                attach(spots,centers,wrong)
        windows=attach(spots,centers,flags)
        server=Server(data)
        LOCAL.mkdir(parents=True,exist_ok=True)
        fake_clock=iter(range(10**12,10**16,GAP_NS+100_000_000))
        with TemporaryDirectory(dir=LOCAL) as temporary,redirect_stdout(StringIO()), \
             patch.object(ledger,"LOCAL",Path(temporary)), \
             patch.object(ledger.time,"time_ns",lambda:next(fake_clock)):
            root=Path(temporary)
            with Book("scan") as book:
                book.session=server
                jobs,report=scan(book,spots,windows,products,spans)
                self.assertEqual(server.requests,13)
                self.assertEqual(len(table(report["matches.csv"])),3374)
                self.assertFalse((root/"packets").exists())
            with Book("packets") as book:
                book.session=server
                self.assertEqual(scan(book,spots,windows,products,spans),(jobs,report))
                saved=packets(book,jobs)
                self.assertEqual(len(table(saved["archive.csv"])),364)
                self.assertEqual(server.requests,377)
            files=list((root/"packets").iterdir())
            self.assertEqual({f.name for f in files},{j.name for j in jobs})
            self.assertEqual(sum(f.stat().st_size for f in files),226048)
            self.assertTrue((root/"journal.jsonl").is_file())
            with Book() as book:
                self.assertEqual(scan(book,spots,windows,products,spans),(jobs,report))
                self.assertEqual(packets(book,jobs),saved)
                self.assertIsNone(book.session)
            (root/"packets"/"journal.jsonl").write_text("test")
            with Book() as book:
                scan(book,spots,windows,products,spans)
                with self.assertRaises(ValueError):
                    packets(book,jobs)


if __name__=="__main__":
    unittest.main()
