"""Generated in memory. No fixtures, Git reads, actual rosters, files, or packet directories."""
from collections import Counter
from dataclasses import replace
from datetime import datetime,timedelta
from hashlib import sha256
from itertools import combinations
import struct
import unittest
from unittest.mock import patch

from . import prereg,extract
from . import registry as reg

OFFSETS=(48,88,128,168,208)


def csv_data(name,rows):
    return (reg.HEADERS[name]+"\n"+"".join(",".join(map(str,row))+"\n" for row in rows)).encode()


def fixture():
    windows,points,mappings,required,extra,same=[],[],[],[],[],[]
    total=0
    blocks,values={},[]
    for orbit in reg.ORBIT:
        seq=1_000_000
        idx=0
        for _ in range(28):
            n=3 if len(windows)<155 else 2
            name=f"{orbit}-{seq}-{n}"
            packet=bytearray([0xa5])*(n*256)
            first=201+idx
            by_frame=[]
            for j in range(n):
                off=256*j
                delta,tick=divmod(idx*150_000_000,2**32)
                met=555000+orbit+delta
                utc=(datetime(1901,1,1)+timedelta(milliseconds=35*idx)).isoformat()
                angle=idx%500
                struct.pack_into("<iI",packet,off,met,tick)
                struct.pack_into("<H",packet,off+240,angle)
                ids=[]
                for slot in ((1,2,3,4,5) if total<536 else (2,5)):
                    k=off+OFFSETS[slot-1]
                    lon=-50_000_000+slot
                    lat=-120_000_000+idx
                    flag=0x100
                    val=1_700_000_000+(len(points)*137)%997-500
                    struct.pack_into("<ii",packet,k-8,lon,lat)
                    struct.pack_into("<I",packet,k+28,flag)
                    packet[k:k+4]=val.to_bytes(4,"little",signed=True)
                    key=f"{orbit}/{seq+j}/{slot}"
                    ck=f"{orbit}/{met}/{tick}/{slot}"
                    ids.append(key)
                    points.append((name,key,ck,utc,f"{(lon+3600000000)/1e7:.7f}",f"{lat/1e7:.7f}"))
                    mappings.append((f"{orbit}/{first+j}/{slot}",name,key,ck,orbit,first+j,slot,j,flag,angle))
                    values.append(val)
                pairs=list(combinations(ids,2))
                if total<59:
                    pairs.pop()
                same.extend(("same",name,a,b,orbit) for a,b in pairs)
                by_frame.append(ids)
                idx+=1
                total+=1
            cross=[("cross",name,a,b,orbit) for x,y in combinations(by_frame,2) for a in x for b in y]
            required.append(cross[0])
            extra.extend(cross[1:])
            blocks[name]=bytes(packet)
            last=first+n-1
            windows.append((name,name+".bin",orbit,f"LOLARDR_{orbit:09d}",first,last,
                            256*(first-1),256*last-1,n*256,sha256(packet).hexdigest()))
            seq+=n
    edges=same+required+extra[:8179-len(required)]
    counts=Counter((k,o) for k,_,a,b,o in edges)
    detail=[(k,w,a,b,"25","15",1,13*counts[k,o]) for k,w,a,b,o in edges]
    tables={name:csv_data(name,rows) for name,rows in [
        ("archive.csv",windows),("spots.csv",points),("matches.csv",mappings),("edges.csv",detail)]}
    proof=dict(trial="E020",site="EIMMARTA",side="RR",geometry_commit=reg.GEOMETRY,
               custody_commit="a"*40,sha256_lf={n:sha256(v).hexdigest() for n,v in tables.items()})
    return proof,tables,blocks,values


def change(data,name,row,key,value):
    lines=data[name].decode().splitlines()
    col=lines[0].split(",").index(key)
    vals=lines[row].split(",")
    vals[col]=value
    lines[row]=",".join(vals)
    return data|{name:("\n".join(lines)+"\n").encode()}


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof,cls.tables,cls.blocks,cls.values=fixture()
        cls.inv={name+".bin":len(v) for name,v in cls.blocks.items()}
        cls.r=cls.prepare(cls.tables)
        cls.mask={p.local_id:True for p in cls.r.points}

    @classmethod
    def prepare(cls,tables):
        tokens={k:sha256(v).hexdigest() for k,v in tables.items()}
        with patch.object(reg,"HORIZONTAL",{k:tokens[k] for k in reg.HORIZONTAL}), \
             patch.object(reg,"CUSTODY",{k:tokens[k] for k in reg.CUSTODY}), \
             patch.object(reg,"CUSTODY_COMMIT",cls.proof["custody_commit"]):
            return prereg(cls.proof|{"sha256_lf":tokens},tables,cls.inv)

    def alternate(self,faults=(),override=None,shift=False):
        changed={name:bytearray(v) for name,v in self.blocks.items()}
        if shift or override:
            offsets={w:(i+1)*771 for i,w in enumerate(changed)}
            for i,p in enumerate(self.r.points):
                v=self.values[i]+(offsets[p.window] if shift else 0)
                v=(override or {}).get(i,v)
                struct.pack_into("<i",changed[p.window],p.base+OFFSETS[p.slot-1],v)
        for w,offset in faults:
            changed[w][offset]^=1
        batch={w:bytes(buf) for w,buf in changed.items()}
        synthetic=tuple((name,len(v),sha256(v).hexdigest()) for name,v in batch.items())
        return batch,replace(self.r,windows=synthetic)

    def test_prereg_ignores_no_extra_entry(self):
        self.assertEqual((len(self.inv),sum(self.inv.values()),len(self.r.points),len(self.r.edges)),
                         (364,226048,3374,13827))
        # No synthetic mode in the production signature. The actual horizontal pins reject this fixture.
        with self.assertRaisesRegex(ValueError,"prereg_identity"):
            prereg(self.proof,self.tables,self.inv)
        fixed=reg.expected_prereg()
        with self.assertRaisesRegex(ValueError,"digest_or_header"):
            prereg(fixed,self.tables,self.inv)
        for k in reg.HEADERS:
            changed=reg.expected_prereg()
            changed["sha256_lf"][k]="0"*64
            with self.assertRaisesRegex(ValueError,"_pins"):
                prereg(changed,self.tables,self.inv)
        self.assertEqual(fixed,reg.expected_prereg())
        fake={k:self.proof["sha256_lf"][k] for k in reg.HORIZONTAL}
        other={k:self.proof["sha256_lf"][k] for k in reg.CUSTODY}
        with patch.object(reg,"HORIZONTAL",fake),patch.object(reg,"CUSTODY",other), \
             patch.object(reg,"CUSTODY_COMMIT",self.proof["custody_commit"]), \
             patch("struct.unpack_from",side_effect=AssertionError):
            self.assertEqual(prereg(self.proof,self.tables,self.inv),self.r)
            for bad in (dict(trial="E014"),dict(trial="E014-C"),dict(side="LL"),
                        dict(site="JACKSONPK01"),dict(geometry_commit="c"*40),
                        dict(custody_commit="411c75d4ea2e1b737aa1ab6463e9c1b9cf85374a")):
                with self.assertRaises(ValueError):
                    prereg(self.proof|bad,self.tables,self.inv)
            short=self.inv.copy()
            filename,n=short.popitem()
            for inv in (short,short|{"journal.jsonl":n},self.inv|{"journal.jsonl":11},
                        short|{filename+".part":n},short|{filename:n+1},short|{filename:True},
                        short|{"dir/"+filename:n},short|{filename.upper():n}):
                with self.assertRaises(ValueError):
                    prereg(self.proof,self.tables,inv)
            for name in self.tables:
                with self.assertRaises(ValueError):
                    prereg(self.proof,self.tables|{name:self.tables[name]+b" "},self.inv)

    def test_public_relations_even_with_recomputed_test_hashes(self):
        for filename,k,v in [("archive.csv","byte_start","0"),("archive.csv","file","journal.jsonl"),
                             ("matches.csv","record_in_window_0","1"),("matches.csv","flag_u32","1024"),
                             ("matches.csv","off_u16","699"),("spots.csv","lon_e","0.00000001"),
                             ("edges.csv","kind","cross"),("edges.csv","weight_denominator","1")]:
            with self.subTest(k=k),self.assertRaises(ValueError):
                self.prepare(change(self.tables,filename,1,k,v))

    def test_all_hashes_before_any_decode(self):
        short=self.blocks.copy()
        name,data=short.popitem()
        mask=self.mask.copy()
        key,_=mask.popitem()
        with patch("struct.unpack_from",side_effect=AssertionError):
            for batch in (short,short|{"journal.jsonl":data},short|{name:data[1:]},
                          short|{name:bytearray(data)},short|{name:data[:-1]+bytes([data[-1]^1])}):
                with self.assertRaises(ValueError):
                    self.r.extract(batch,self.mask)
            for bad in (mask,self.mask|{key:1},self.mask|{key:None},self.mask|{"extra":True},[]):
                with self.assertRaises(ValueError):
                    self.r.extract(self.blocks,bad)

    def test_last_ineligible_identity_precedes_relative_access(self):
        orig=struct.unpack_from
        def guard(fmt,*args):
            self.assertNotEqual(fmt,"<i")
            return orig(fmt,*args)
        last=self.r.points[-1]
        k=OFFSETS[last.slot-1]
        for offset,reason in [(0,"clock"),(4,"clock"),(k-8,"position"),(k-4,"position"),
                              (k+28,"quality"),(240,"quality")]:
            batch,ref=self.alternate([(last.window,last.base+offset)])
            with patch("struct.unpack_from",new=guard),self.assertRaisesRegex(ValueError,reason):
                ref.extract(batch,self.mask|{last.local_id:False})

    def test_sparse_access_whitelist_and_in_memory(self):
        orig=struct.unpack_from
        seen,expected=[],[]
        def spy(fmt,buf,offset):
            seen.append((fmt,id(buf),offset))
            return orig(fmt,buf,offset)
        mask={p.local_id:i%3!=1 for i,p in enumerate(self.r.points)}
        for p in self.r.points:
            k=p.base+OFFSETS[p.slot-1]
            buf=id(self.blocks[p.window])
            expected.extend([("<iI",buf,p.base),("<ii",buf,k-8),("<I",buf,k+28),("<H",buf,p.base+240)])
        expected.extend(("<i",id(self.blocks[p.window]),p.base+OFFSETS[p.slot-1])
                        for p in self.r.points if mask[p.local_id])
        with patch("builtins.open",side_effect=AssertionError),patch("io.open",side_effect=AssertionError), \
             patch("socket.socket",side_effect=AssertionError),patch("subprocess.Popen",side_effect=AssertionError), \
             patch("struct.unpack_from",new=spy):
            ref=self.prepare(self.tables)
            self.assertEqual(seen,[])
            rows=extract(dict(reversed(self.blocks.items())),dict(reversed(mask.items())),registry=ref)
        self.assertEqual(seen,expected)
        zeros={}
        self.assertEqual(len(rows),3374)
        for p,v,x in zip(self.r.points,self.values,rows,strict=True):
            d=v-zeros.setdefault(p.window,v) if mask[p.local_id] else None
            self.assertEqual(x,dict(window=p.window,local_id=p.local_id,relative_mm=d,
                                    reason="prediction_missing" if d is None else ""))

    def test_no_eligible(self):
        orig=struct.unpack_from
        def guard(fmt,*args):
            self.assertNotEqual(fmt,"<i")
            return orig(fmt,*args)
        with patch("struct.unpack_from",new=guard):
            rows=self.r.extract(self.blocks,dict.fromkeys(self.mask,False))
        self.assertEqual(rows,[dict(window=p.window,local_id=p.local_id,relative_mm=None,
                                    reason="prediction_missing") for p in self.r.points])

    def test_every_edge_and_per_window_translation(self):
        rows=self.r.extract(self.blocks,self.mask)
        changed,ref=self.alternate(shift=True)
        self.assertEqual(rows,ref.extract(changed,self.mask))
        counts=Counter()
        self.assertTrue(all(type(x["relative_mm"]) is int for x in rows))
        for i,j in self.r.edges:
            counts[self.r.points[i].base==self.r.points[j].base]+=1
            self.assertEqual(rows[j]["relative_mm"]-rows[i]["relative_mm"],self.values[j]-self.values[i])
        self.assertEqual(counts,{True:5648,False:8179})

    def test_missing_valid_zero_and_extremes(self):
        v=1_700_000_001
        data=[-1,0,-2,-2**31,v,v+1,v-1,1,2**31-1,v]
        changed,ref=self.alternate(override=dict(enumerate(data)))
        rows=ref.extract(changed,self.mask)
        self.assertEqual([r["reason"] for r in rows[:4]],["radius_missing"]+["radius_nonpositive"]*3)
        self.assertEqual([r["relative_mm"] for r in rows[:10]],[None]*4+[0,1,-1,1-v,2**31-1-v,0])

    def test_skipped_anchor_singleton_and_empty_window(self):
        mask=dict.fromkeys(self.mask,False)
        mask[self.r.points[7].local_id]=True
        rows=self.r.extract(self.blocks,mask)
        self.assertEqual([i for i,x in enumerate(rows) if x["relative_mm"] is not None],[7])
        self.assertEqual(rows[7]["relative_mm"],0)


if __name__=="__main__":
    unittest.main()
