"""E022 synthetic chain only. No packet, ledger, seed or horizontal file is opened."""
from copy import deepcopy,copy
from contextlib import contextmanager
from hashlib import sha256
import json
import struct
import unittest
from unittest.mock import patch

from . import expected_prereg,extract,fingerprint,prereg
from . import source as src,preflight as pf,gate,synthetic as fake


def journal(events):
    return b"".join(json.dumps(row).encode()+b"\n" for row in events)


def simulated_chain(t):
    """Only a deliberately fabricated caller in this test, never a production approval builder."""
    review=dict(trial="E022",target_sha256=t["target_sha256"],review_contract_sha256=t["review_contract_sha256"],
                report_sha256="5"*64,windows=364,accepted=True)
    approval=dict(trial="E022",target_sha256=t["target_sha256"],review_sha256=fingerprint(review),
                  packet_set_sha256=t["packet_set_sha256"],authorized="one_fixed_relative_delivery")
    claim=dict(trial="E022",target_sha256=t["target_sha256"],approval_sha256=fingerprint(approval),
               packet_set_sha256=t["packet_set_sha256"],consumed=True)
    return dict(review=review,approval=approval,claim=claim,
                approval_sha256=fingerprint(approval),claim_sha256=fingerprint(claim))


@contextmanager
def artificial_pins(tables,manifest,tokens,files):
    def pins(obj,keys):
        return {k:sha256(obj[k]).hexdigest() for k in keys}
    with patch.object(src,"HORIZONTAL",pins(tables,src.HORIZONTAL)), \
         patch.object(src,"CUSTODY",pins(tables,src.CUSTODY)), \
         patch.object(gate,"FROZEN",pins(files,gate.FROZEN)), \
         patch.object(pf,"PLAN",sha256(manifest).hexdigest()),patch.object(pf,"LEDGERS",tokens):
        yield


class Artificial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables,cls.blocks,cls.values=fake.fixture()
        cls.inv={k+".bin":len(v) for k,v in cls.blocks.items()}
        cls.plan,cls.events,cls.tokens=fake.artificial_ledger(cls.tables)
        cls.files=fake.fake_files()
        cls.reg=fake.registration(cls.blocks)
        cls.windows=set(cls.blocks)
        cls.pts=cls.pre()._roster.points
        cls.mask={p.local_id:True for p in cls.pts}

    @classmethod
    def pre(cls,**changes):
        with artificial_pins(cls.tables,cls.plan,cls.tokens,cls.files):
            args=dict(proof=expected_prereg(),tables=cls.tables,inventory=cls.inv,
                      journal=journal(cls.events),manifest=cls.plan,files=cls.files)
            return prereg(**(args|changes))

    @classmethod
    def bound(cls,prep=None,mask=None,reg=None):
        p=prep if prep is not None else cls.pre()
        m=mask if mask is not None else cls.mask
        r=reg if reg is not None else cls.reg
        return p.bind(m,r,**simulated_chain(p.target(m,r)))

    def test_actual_pins_reject_fictitious_data(self):
        proof=expected_prereg()
        self.assertEqual((proof["trial"],proof["source_trial"]),("E022","E020"))
        with self.assertRaisesRegex(ValueError,"table_pin"):
            prereg(proof,self.tables,self.inv,journal=journal(self.events),manifest=self.plan,files=self.files)
        with artificial_pins(self.tables,self.plan,self.tokens,self.files):
            for update in [dict(trial="E020"),dict(source_trial="E022"),dict(side="LL"),
                           dict(site="JACKSONPK01"),dict(trial="E014"),dict(custody_commit="a"*40)]:
                with self.assertRaises(ValueError):
                    self.pre(proof=expected_prereg()|update)

    def test_exact_directory_and_manifest(self):
        short=self.inv.copy()
        name,n=short.popitem()
        for inventory in [short,short|{name:True},short|{name:n-1},short|{name.upper():n},
                          short|{"sub/"+name:n},short|{"journal.jsonl":n},self.inv|{"journal.jsonl":1}]:
            with self.assertRaises(ValueError):
                self.pre(inventory=inventory)
        with self.assertRaises(ValueError):
            self.pre(manifest=self.plan+b" ")
        with self.assertRaises(ValueError):
            self.pre(tables=self.tables|{"matches.csv":b"changed"})

    def test_ledger_and_aggregate(self):
        self.assertEqual(len(self.events),782)
        for i,k,v in [(0,"attempt",True),(1,"charge",26915),(2,"start_ns",4000000001-600000000),
                      (28,"range",[0,999]),(29,"sha256","7"*64),(54,"etag",'"other"'),
                      (55,"sha256","7"*64),(-2,"total",3001*256),(-1,"status",200)]:
            events=self.events.copy()
            events[i]=events[i]|{k:v}
            with self.subTest(i=i,k=k),self.assertRaises(ValueError):
                self.pre(journal=journal(events))
        original=journal(self.events)
        for x in (original[:-1],journal(self.events[:-2]),original.replace(b"{",b'{"attempt":1,',1)):
            with self.assertRaises(ValueError):
                self.pre(journal=x)
        # Public receipt projections cannot distinguish a shift of all timestamps.
        moved=[{k:(v+42 if k in ("start_ns","end_ns") else v) for k,v in x.items()} for x in self.events]
        one,other=self.pre(),self.pre(journal=journal(moved))
        self.assertEqual(one.packet_set_sha256,other.packet_set_sha256)
        self.assertNotEqual(one.preflight_sha256,other.preflight_sha256)
        self.assertNotEqual(one.target(self.mask,self.reg),other.target(self.mask,self.reg))

    def test_engine_closure(self):
        with artificial_pins(self.tables,self.plan,self.tokens,self.files):
            for name in self.files:
                with self.subTest(name=name),self.assertRaises(ValueError):
                    gate.source_lock({k:v for k,v in self.files.items() if k!=name})
            name=gate.ENGINE+"sources.json"
            for value in [{},{"upstream_sha256_lf":{}},
                          {"upstream_sha256_lf":{"05_算法代码/eimmart_pair/sources.json":"b"*64}}]:
                with self.assertRaises(ValueError):
                    gate.source_lock(self.files|{name:json.dumps(value).encode()})

    def test_pairs_including_rejected_first_peak(self):
        cases=self.reg["cases"]
        for side,key,value in [("old","chosen",dict(height_m=2.,bias_px=0.,score=.78,peak=4)),
                               ("new","status","other"),("old","input_sha256","9"*64),
                               ("old","error_m",40.01),("new","error_px",4.01),("new","support6",1),
                               ("new","common6",True),("new","error_m",float("nan"))]:
            rows=deepcopy(cases)
            rows[-1][side][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                gate.paired(rows,self.windows)
        rows=deepcopy(cases)
        for k in ("old","new"):
            rows[0][k].update(chosen=None,status="rejected",error_m=None,error_px=None,
                              common6=0,common=0,support6=False,support10=False)
        rows[0].update(gain6=0,loss6=0,gain10=0,loss10=0)
        with self.assertRaisesRegex(ValueError,"original_chosen"):
            gate.paired(rows,self.windows)
        for value in (40.,40.01):
            rows=deepcopy(cases)
            for k in ("old","new"):
                rows[0][k].update(error_m=value,status="rejected",common6=0,common=0,
                                  support6=False,support10=False)
            rows[0].update(gain6=0,loss6=0,gain10=0,loss10=0)
            if value==40.:
                self.assertEqual(gate.paired(rows,self.windows)["six"],[4,5])
            else:
                with self.assertRaisesRegex(ValueError,"dangerous_peak"):
                    gate.paired(rows,self.windows)

    def test_pool_order_and_window_disjointness(self):
        cases=self.reg["cases"]
        wrong=next(k for k in self.windows if k.startswith("7601-"))
        same=next(k for k in self.windows if k.startswith("3081-") and k not in {x["window"] for x in cases})
        for update in [dict(group="b"),dict(band=2),dict(window=wrong),
                       dict(window=cases[5]["window"]),dict(window=same),dict(gain6=4)]:
            with self.assertRaises(ValueError):
                gate.paired([cases[0]|update,*cases[1:]],self.windows)
        with self.assertRaises(ValueError):
            gate.paired(cases[:-1],self.windows)

    def test_two_gates_and_increase_boundary(self):
        p=self.pre()
        for n in (1,2):
            rows=deepcopy(self.reg["cases"])
            for j in (0,5)[:n]:
                rows[j]["new"].update(common6=13312,common=13311)
                rows[j].update(gain6=0,loss6=0,gain10=0,loss10=0)
            if n==1:
                result=gate.paired(rows,self.windows)
                self.assertEqual(result["strict_increases"],[9,9])
                self.assertEqual(result["ten"],[4,5])
            else:
                with self.assertRaisesRegex(ValueError,"six_gate"):
                    gate.paired(rows,self.windows)
        rows=deepcopy(self.reg["cases"])
        rows[-1]["new"].update(common=13310)
        rows[-1].update(gain10=0,loss10=1)
        r=self.reg|{"cases":rows}
        self.assertFalse(p.target(self.mask,r|{"scope":"six"})["admission"]["ten_passed"])
        with self.assertRaisesRegex(ValueError,"ten_gate"):
            p.target(self.mask,r)
        rows[-1]["new"]["common6"]=13311
        rows[-1].update(gain6=0,loss6=1)
        with self.assertRaisesRegex(ValueError,"six_gate"):
            p.target(self.mask,r)
        for indices in [(0,1),(0,5)]:
            x=deepcopy(self.reg["cases"])
            for i in indices:
                x[i]["new"].update(support6=False,support10=False)
            with self.assertRaises(ValueError):
                gate.paired(x,self.windows)

    def test_two_valid_counts_can_still_be_impossible(self):
        # Both domains still gain 2 net cells. Their separate counts admit
        # masks but not a nested pair of masks.
        for counts in (dict(gain6=4,loss6=2),dict(gain10=5,loss10=3)):
            rows=deepcopy(self.reg["cases"])
            rows[-1].update(counts)
            with self.assertRaisesRegex(ValueError,"nested_masks"):
                gate.paired(rows,self.windows)

    def test_no_old_trial_no_wrong_target_no_approval_replay(self):
        p=self.pre()
        self.assertFalse(hasattr(p,"extract"))
        for updates in (dict(trial="E020"),dict(engine="eimmart_pair"),dict(prediction_sha256="")):
            with self.assertRaises(ValueError):
                p.target(self.mask,self.reg|updates)
        target=p.target(self.mask,self.reg)
        self.assertEqual(target,p.target(dict(reversed(self.mask.items())),self.reg))
        for change in ["freeze_sha256","gate_sha256","prediction_sha256","review_contract_sha256"]:
            self.assertNotEqual(target,p.target(self.mask,self.reg|{change:"d"*64}))
        with self.assertRaises(ValueError):
            extract(self.blocks,self.mask,registry=p)
        for section,key,v in [("review","accepted",False),("review","windows",363),
                              ("review","trial","E020"),("approval","trial","E020"),
                              ("claim","trial","E020"),("review","report_sha256","8"*64),
                              ("approval","review_sha256","8"*64),("claim","consumed",1),
                              ("claim","packet_set_sha256","9"*64),("claim","target_sha256","a"*64)]:
            chain=simulated_chain(target)
            chain[section][key]=v
            with self.subTest(field=key),self.assertRaises(ValueError):
                self.pre().bind(self.mask,self.reg,**chain)
        for field in ("approval_sha256","claim_sha256"):
            with self.assertRaises(ValueError):
                self.pre().bind(self.mask,self.reg,**(simulated_chain(target)|{field:"0"*64}))
        with self.assertRaises(ValueError):
            p.bind(self.mask,self.reg|{"freeze_sha256":"7"*64},**simulated_chain(target))
        with self.assertRaisesRegex(ValueError,"already_bound"):
            self.bound(p)

    def test_terminal_failure_and_changed_mask(self):
        with patch("struct.unpack_from",side_effect=AssertionError):
            for m in [{},self.mask|{self.pts[0].local_id:1},self.mask|{self.pts[-1].local_id:False}]:
                ready=self.bound()
                with self.assertRaises(ValueError):
                    ready.extract(self.blocks,m)
                with self.assertRaisesRegex(ValueError,"spent"):
                    copy(ready).extract(self.blocks,self.mask)
            damaged=self.blocks.copy()
            name=next(reversed(damaged))
            damaged[name]=damaged[name][:-1]+b"\x00"
            ready=self.bound()
            with self.assertRaisesRegex(ValueError,"packet_integrity"):
                ready.extract(damaged,self.mask)
            with self.assertRaisesRegex(ValueError,"spent"):
                ready.extract(self.blocks,self.mask)

    def revised(self,changes):
        """Modify invented blocks, regenerate *all* the artificial source and receipt pins."""
        data={}
        for p,offset,fmt,v in changes:
            raw=data.setdefault(p.window,bytearray(self.blocks[p.window]))
            struct.pack_into(fmt,raw,p.base+offset,v)
        blocks=self.blocks|{k:bytes(v) for k,v in data.items()}
        rows=self.tables["archive.csv"].splitlines(keepends=True)
        for i,row in enumerate(rows[1:],1):
            name=row.split(b",",1)[0].decode("ascii")
            rows[i]=row.rsplit(b",",1)[0]+b","+sha256(blocks[name]).hexdigest().encode()+b"\n"
        tables=self.tables|{"archive.csv":b"".join(rows)}
        plan,events,pins=fake.artificial_ledger(tables)
        with artificial_pins(tables,plan,pins,self.files):
            prep=prereg(expected_prereg(),tables,self.inv,journal=journal(events),
                        manifest=plan,files=self.files)
        return prep,blocks

    def test_last_ineligible_blocks_every_value(self):
        p=self.pts[-1]
        at=fake.OFFSETS[p.slot-1]
        mask=self.mask|{p.local_id:False}
        original=struct.unpack_from

        def no_values(fmt,b,i):
            if fmt=="<i":
                self.fail("value before completion of horizontal checks")
            return original(fmt,b,i)

        for offset,fmt,v,why in [(0,"<i",0,"clock"),(4,"<I",1,"clock"),(at-8,"<i",-2**31,"position"),
                                 (at-4,"<i",11,"position"),(at+28,"<I",0,"quality"),
                                 (240,"<H",800,"quality")]:
            pre,blocks=self.revised([(p,offset,fmt,v)])
            bound=self.bound(pre,mask)
            with self.subTest(offset=offset),patch("struct.unpack_from",no_values),\
                 self.assertRaisesRegex(ValueError,why+"_identity"):
                bound.extract(blocks,mask)

    def test_access_trace_no_io_and_mask_fingerprint(self):
        permissions=[]
        original=struct.unpack_from

        def observe(fmt,b,i):
            permissions.append((fmt,id(b),i))
            return original(fmt,b,i)

        expected=[]
        for p in self.pts:
            k=id(self.blocks[p.window])
            off=p.base+fake.OFFSETS[p.slot-1]
            expected.extend([("<iI",k,p.base),("<ii",k,off-8),("<I",k,off+28),("<H",k,p.base+240)])
        for every in (0,13):
            permissions.clear()
            mask={p.local_id:bool(every and i%every==0) for i,p in enumerate(self.pts)}
            subset=[("<i",id(self.blocks[p.window]),p.base+fake.OFFSETS[p.slot-1])
                    for p in self.pts if mask[p.local_id]]
            ordered=[[k,mask[k]] for k in self.mask]
            identity=sha256(json.dumps(ordered,separators=(",",":")).encode()).hexdigest()
            with patch("builtins.open",side_effect=AssertionError),patch("io.open",side_effect=AssertionError),\
                 patch("socket.socket",side_effect=AssertionError),patch("subprocess.Popen",side_effect=AssertionError),\
                 patch("struct.unpack_from",observe):
                prep=self.pre()
                target=prep.target(dict(reversed(mask.items())),self.reg)
                self.assertEqual(target["eligible_sha256"],identity)
                self.assertEqual(target["eligible_count"],len(subset))
                ready=self.bound(prep,mask)
                self.assertEqual(ready.target_sha256,target["target_sha256"])
                rows=extract(self.blocks,mask,registry=ready)
            self.assertEqual(permissions,expected+subset)
            self.assertEqual(sum(r["relative_mm"] is not None for r in rows),len(subset))
            self.assertTrue(all((r["reason"]=="prediction_missing")==(
                not mask[r["local_id"]]) for r in rows))
            with self.assertRaisesRegex(ValueError,"spent"):
                ready.extract(self.blocks,mask)

    def test_per_window_and_directed_edges(self):
        prep=self.pre()
        rows=self.bound(prep).extract(self.blocks,self.mask)
        self.assertEqual(len(rows),3374)
        self.assertEqual(len(prep._roster.edges),13827)
        first={}
        changes=[]
        for i,(r,p,v) in enumerate(zip(rows,self.pts,self.values,strict=True)):
            zero=first.setdefault(p.window,v)
            self.assertEqual(r,dict(window=p.window,local_id=p.local_id,relative_mm=v-zero,reason=""))
            self.assertIs(type(r["relative_mm"]),int)
            changes.append((p,fake.OFFSETS[p.slot-1],"<i",v+len(first)*1000))
        self.assertEqual(len(first),364)
        for a,b in prep._roster.edges:
            self.assertEqual(rows[b]["relative_mm"]-rows[a]["relative_mm"],self.values[b]-self.values[a])
        shifted,blocks=self.revised(changes)
        self.assertNotEqual(shifted.packet_set_sha256,prep.packet_set_sha256)
        self.assertEqual(rows,self.bound(shifted).extract(blocks,self.mask))

    def test_missing_extreme_singleton_and_millimetre(self):
        samples=[-1,0,-2,-2**31,1_700_000_001,1_700_000_002,1_700_000_000,1,2**31-1]
        selected=self.pts[:len(samples)]
        self.assertEqual(len({p.window for p in selected}),1)
        prep,blocks=self.revised([(p,fake.OFFSETS[p.slot-1],"<i",v)
                                  for p,v in zip(selected,samples,strict=True)])
        mask={k:False for k in self.mask}
        for p in (*selected,self.pts[-1]):
            mask[p.local_id]=True
        rows=self.bound(prep,mask).extract(blocks,mask)
        self.assertEqual([r["reason"] for r in rows[:4]],["radius_missing"]+3*["radius_nonpositive"])
        self.assertEqual([r["relative_mm"] for r in rows[:9]],
                         [None]*4+[0,1,-1,-1_700_000_000,447_483_646])
        self.assertTrue(all(r["relative_mm"] is None for r in rows[9:-1]))
        self.assertEqual(rows[-1]["relative_mm"],0)

    def test_pair_nonempty_different_inputs_and_unknown_sources(self):
        rows=deepcopy(self.reg["cases"])
        for side in ("old","new"):
            rows[5][side]["input_sha256"]=rows[0][side]["input_sha256"]
        with self.assertRaisesRegex(ValueError,"image_reuse"):
            gate.paired(rows,self.windows)
        with self.assertRaisesRegex(ValueError,"source_set"):
            self.pre(files=self.files|{"05_算法代码/other/example.py":b"pass\n"})
        with artificial_pins(self.tables,self.plan,self.tokens,self.files):
            files=self.files.copy()
            name=gate.ENGINE+"sources.json"
            doc=json.loads(files[name])
            doc["upstream_sha256_lf"].pop(gate.OLD+"sources.json")
            files[name]=json.dumps(doc).encode()
            with patch.dict(gate.FROZEN,{name:sha256(files[name]).hexdigest()}),\
                 self.assertRaisesRegex(ValueError,"upstream_list"):
                gate.source_lock(files)


if __name__=="__main__":
    unittest.main()
