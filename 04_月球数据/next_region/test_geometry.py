"""No network or cache needed. Synthetic stream, support, capacity and no pruning."""
import unittest
from collections import Counter
from fractions import Fraction
from screen import K
from gds import project,FIELDS,COLUMNS
from transport import gate
from scenes import HOST
from geometry import configure,endpoint
from decide import test_side as solve
from verify import export,az_verify
from shapely import box
from catalog import outside


class Stream:
    def __init__(self,data):
        self.data=data

    def stream(self,*args,**kwargs):
        for i in range(0,len(self.data),19):
            yield self.data[i:i+19]


class Tests(unittest.TestCase):
    def test_stream(self):
        row=bytearray(b"\xff"*322+b"\r\n")
        for _,i,n in FIELDS.values():
            row[i-1:i+n]=b"1".rjust(n)+b","
        payload=b"Coordinated_Universal_Time\r\n"+row
        out,size=project(Stream(payload),len(payload))
        self.assertEqual(out,COLUMNS+b"\n"+b",".join([b"1"]*8)+b"\n")
        self.assertEqual(size,len(payload))
        with self.assertRaises(ValueError):
            project(Stream(payload[:-1]),len(payload))

    def test_scope(self):
        prefix=HOST+"LROLRC_1014/DATA/ESM/2013015/NAC/"
        for suffix in ("M1112885551LC.IMG","X.DAT"):
            with self.assertRaises(ValueError):
                gate("bad",prefix+suffix,(0,5064),None)
        self.assertFalse(outside(301.848734,7.652245))
        self.assertTrue(outside(196.796934,22.053589,96))

    @staticmethod
    def fixture(n=8):
        r=dict(x=180,y=0)
        poly=box(-5,-5,5,5)
        b=dict(inner=poly,lon_lat=[(180+x/K,y/K) for x,y in list(poly.exterior.coords)[:-1]])
        configure(r,b)
        pools={}
        for j in range(n):
            ps=[]
            for i in range(13):
                for h in (0,1):
                    for s,(dx,dy) in enumerate([(0,0),(30,0),(0,30)],1):
                        x,y=endpoint(180,0,300*j+dx,250*i+dy+60*h)
                        ps.append(dict(spot=s,met=i,sub=h/32,utc=f"2010-01-{j+1:02}T00:00:{i:02}.{h}",
                                       lon=x,lat=y))
            pools[500+j]=ps
        return r,b,pools

    def test_full(self):
        for n in (8,9):
            r,b,pool=self.fixture(n)
            info={}
            data,ws=solve(r,b,pool,info)
            self.assertEqual(info["decision"],"exact" if n==8 else "all tracks")
            self.assertEqual(len(ws),13*n)
            self.assertGreater(az_verify(r,b,ws,data)["perimeter_lower_m"],0)
            centers,spots,edges=export(data,ws)
            self.assertEqual(len(spots),len(centers)*6)
            weights=Counter()
            for t in edges:
                weights[t["kind"],t["a"].split("/")[0]]+=Fraction(1,t["weight_denominator"])
            self.assertEqual(len(weights),2*n)
            self.assertEqual(set(weights.values()),{Fraction(1,n)})

    def test_no_subset(self):
        r,b,pool=self.fixture(9)
        pool[508]=pool[508][:66]
        info={}
        self.assertIsNone(solve(r,b,pool,info))
        self.assertEqual(info["capacity"]["508"]["max_north"],11)
        del pool[508]
        for p in pool[507]:
            p["lon"]-=300/(K*1000)
        self.assertIsNone(solve(r,b,pool,info))
        self.assertIn("cannot",info["decision"])
        del pool[507]
        self.assertIsNone(solve(r,b,pool,info))
        self.assertEqual(info["decision"],"fewer than 8")


if __name__=="__main__":
    unittest.main()
