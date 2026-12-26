"""Only synthetic files in a new temporary child of this test's own directory."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import csv
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from aperture_delivery import expected_prereg,fingerprint
from aperture_delivery import synthetic as fake
from aperture_delivery.test_delivery import artificial_pins,journal,simulated_chain

from . import location_id,preflight,trust
from . import transport as impl
from .filesystem import plain


def public_files():
    """Synthetic dependency closure with the production cardinality."""
    files=fake.fake_files()
    key="05_算法代码/aperture_pair/sources.json"
    doc=json.loads(files[key])
    for i in range(51-len(files)):
        name=f"04_月球数据/invented/aux{i}.py"
        files[name]=f"fixture={i}\n".encode()
        doc["sha256_lf"][name]=sha256(files[name]).hexdigest()
    files[key]=json.dumps(doc).encode()
    return files


def approvals(ticket):
    t=ticket.target
    links=simulated_chain(t)
    links.pop("claim")
    return dict(target_sha256=t["target_sha256"],snapshot_sha256=ticket.snapshot_sha256,**links)


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables,cls.blocks,cls.values=fake.fixture()
        cls.plan,events,cls.tokens=fake.artificial_ledger(cls.tables)
        cls.events=journal(events)
        cls.files=public_files()
        cls.published=cls.files|{k:cls.tables[v] for k,v in impl._FIELDS.items()}|{impl._PLAN:cls.plan}
        reader=csv.DictReader(io.StringIO(cls.tables["spots.csv"].decode("ascii")))
        cls.mask={r["local_id"]:i%3!=1 for i,r in enumerate(reader)}
        cls.reg=fake.registration(cls.blocks)
        cls.script=Path(__file__).resolve(strict=True)
        cls.script_sha=sha256(cls.script.read_bytes()).hexdigest()

    def setUp(self):
        # Only generate fresh artifacts below the new component, never reuse a directory.
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.script.parent)))
        self.local=self.root/"artificial"/"local"/"eimmart_rdr"
        self.folder=self.local/"packets"
        self.folder.mkdir(parents=True)
        for d in ("metadata","scan","staging"):
            (self.local/d).mkdir()
        (self.local/"metadata"/"artificial.fmt").write_bytes(b"invented")
        (self.local/"scan"/"0000.csv").write_bytes(b"invented")
        (self.local/"journal.jsonl").write_bytes(self.events)
        for k,v in self.blocks.items():
            (self.folder/(k+".bin")).write_bytes(v)
        self.first=self.folder/(next(iter(self.blocks))+".bin")
        self.last=self.folder/(next(reversed(self.blocks))+".bin")
        self.enterContext(artificial_pins(self.tables,self.plan,self.tokens,self.files))
        self.enterContext(patch.dict(sys.modules,{"__main__":sys.modules[__name__]}))
        self.enterContext(patch.object(trust,"CONTROLLER_SHA256",self.script_sha))
        self.args=dict(published=self.published,proof=expected_prereg(),eligible=self.mask,
                       registration=self.reg,local_sha256=location_id(self.local),
                       freeze_sha256=self.reg["freeze_sha256"])
        self.marker=self.local/("claimed-"+sha256(self.tables["archive.csv"]).hexdigest()+".json")

    def pre(self,**opts):
        return preflight(self.local,**(self.args|opts))

    @contextmanager
    def no_packets(self):
        real=os.open

        def trace(name,*a,**kw):
            path=Path(name)
            self.assertIn(path,(self.script,self.local/"journal.jsonl",self.marker,self.local))
            return real(name,*a,**kw)

        with patch("os.open",trace):
            yield

    def test_disabled_wrong_entry_and_wrong_pin(self):
        with patch.object(trust,"CONTROLLER_SHA256",None),\
             patch.object(Path,"lstat",side_effect=AssertionError),\
             patch("os.listdir",side_effect=AssertionError),patch("os.open",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"controller_disabled"):
                self.pre()
            self.assertEqual(self.args["local_sha256"],location_id(self.local))
        with self.no_packets():
            with patch.dict(sys.modules,{"__main__":fake}),self.assertRaisesRegex(ValueError,"direct_controller"):
                self.pre()
            with patch.object(trust,"CONTROLLER_SHA256","a"*64),self.assertRaisesRegex(ValueError,"controller_pin"):
                self.pre()
            for k in ("local_sha256","freeze_sha256"):
                with self.assertRaises(ValueError):
                    self.pre(**{k:"8"*64})
            for path in (self.folder,self.local.parent):
                with self.assertRaises(ValueError):
                    preflight(path,**(self.args|dict(local_sha256=location_id(path))))
            for path in (Path("packets"),self.local/".."/"eimmart_rdr",str(self.local)):
                with self.assertRaises(ValueError):
                    location_id(path)
        self.assertFalse(self.marker.exists())

    def test_preflight_read_order_and_once(self):
        real_open,real_sync=os.open,os.fsync
        trace=[]

        def tracked(path,flags,*a,**kw):
            p=Path(path)
            trace.append((p,flags))
            if p.parent==self.folder:
                self.assertIn("sync",trace)
                self.assertIn((self.marker,impl._READ),trace)
                self.assertTrue(self.marker.is_file())
            else:
                self.assertIn(p,(self.script,self.local/"journal.jsonl",self.marker,self.local))
            return real_open(path,flags,*a,**kw)

        def sync(fd):
            real_sync(fd)
            trace.append("sync")

        with patch("os.open",tracked),patch("os.fsync",sync):
            t=self.pre()
            self.assertEqual([p for p,f in trace],[self.script,self.local/"journal.jsonl"])
            self.assertEqual(len(t.inventory),364)
            self.assertEqual(sum(t.inventory.values()),226048)
            self.assertEqual(t.target["eligible_count"],sum(self.mask.values()))
            self.assertNotIn("journal.jsonl",t.inventory)
            t.inventory.clear()
            t.target["admission"].clear()
            opts=approvals(t)
            rows=t.deliver(**opts)
            self.assertEqual(len(rows),3374)
            self.assertEqual(list(self.mask),[r["local_id"] for r in rows])
            anchors={}
            for r,v,ok in zip(rows,self.values,self.mask.values(),strict=True):
                self.assertEqual(set(r),{"local_id","window","relative_mm","reason"})
                self.assertEqual(r["relative_mm"],v-anchors.setdefault(r["window"],v) if ok else None)
                self.assertEqual(r["reason"],"" if ok else "prediction_missing")
            with self.assertRaisesRegex(ValueError,"spent_ticket"):
                t.deliver(**opts)
        files=[item[0].name for item in trace if item!="sync" and item[0].parent==self.folder]
        self.assertEqual(files,sorted(t.inventory))
        raw=self.marker.read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),opts["claim_sha256"])
        self.assertEqual(fingerprint(json.loads(raw)),opts["claim_sha256"])
        self.assertEqual(json.loads(raw),simulated_chain(t.target)["claim"])

    def test_published_is_exact_and_never_falls_back(self):
        key="04_月球数据/eimmart_rdr/archive.csv"
        missing=self.published.copy()
        del missing[key]
        with self.no_packets():
            for value in (missing,missing|{"archive.csv":b"junk"},missing|{key:b"junk"},
                          self.published|{"journal.jsonl":self.events},self.local):
                with self.assertRaises(ValueError):
                    self.pre(published=value)
        self.assertFalse(self.marker.exists())

    def test_directory_scope_and_failed_transfers(self):
        with self.no_packets():
            for bad in (self.folder/"journal.jsonl",self.folder/".tmp",self.local/"running.lock",
                        self.local/"staging"/"incomplete.part"):
                bad.write_bytes(b"")
                try:
                    with self.assertRaises(ValueError):
                        self.pre()
                finally:
                    # Only our newly invented negative fixture, never a created delivery claim.
                    bad.unlink()
            self.last.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError,"packet_inventory"):
                self.pre()
            self.last.unlink()
            with self.assertRaises(ValueError):
                self.pre()
            self.last.mkdir()
            with self.assertRaisesRegex(ValueError,"unsafe_file"):
                self.pre()

    def test_link_and_redirected_identity(self):
        self.assertFalse(plain(SimpleNamespace(st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)))
        alias=self.root/"artificial-link"
        with self.no_packets():
            for source in (self.first,self.local/"journal.jsonl"):
                os.link(source,alias)
                try:
                    with self.assertRaisesRegex(ValueError,"unsafe_file"):
                        self.pre()
                finally:
                    alias.unlink()
        self.assertFalse(self.marker.exists())

    def test_approval_mismatches_precede_claim(self):
        with self.no_packets():
            for key in ("target_sha256","snapshot_sha256","approval_sha256","claim_sha256",
                        "review","approval","controller"):
                t=self.pre()
                opts=approvals(t)
                if key=="review":
                    opts[key]["accepted"]=False
                elif key=="approval":
                    opts[key]["trial"]="E020"
                elif key!="controller":
                    opts[key]="b"*64
                pin=self.script_sha if key!="controller" else None
                with self.subTest(k=key),patch.object(trust,"CONTROLLER_SHA256",pin),\
                     self.assertRaises(ValueError):
                    t.deliver(**opts)
                self.assertFalse(self.marker.exists())
                with self.assertRaisesRegex(ValueError,"spent_ticket"):
                    t.deliver(**approvals(t))

    def test_same_contents_replaced_after_target(self):
        with self.no_packets():
            t=self.pre()
            shadow=self.root/"artificial-shadow"
            self.last.rename(shadow)
            self.last.write_bytes(self.blocks[self.last.stem])
            self.assertNotEqual(t.snapshot_sha256,self.pre().snapshot_sha256)
            with self.assertRaisesRegex(ValueError,"custody_changed"):
                t.deliver(**approvals(t))
            self.assertFalse(self.marker.exists())

    def test_preexisting_empty_marker(self):
        self.marker.touch(exist_ok=False)
        with self.no_packets(),self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
            self.pre()
        self.assertEqual(self.marker.stat().st_size,0)

    def test_stale_second_controller_and_fresh_preflight(self):
        t,u=self.pre(),self.pre()
        self.assertEqual(t.target,u.target)
        self.assertEqual(t.snapshot_sha256,u.snapshot_sha256)
        t.deliver(**approvals(t))
        with self.no_packets():
            for action in (lambda:u.deliver(**approvals(u)),self.pre):
                with self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
                    action()
        self.assertEqual(sha256(self.marker.read_bytes()).hexdigest(),approvals(t)["claim_sha256"])

    def test_other_process_wins_exclusive_create(self):
        t=self.pre()
        real=os.open

        def win(path,flags,*args,**kw):
            p=Path(path)
            self.assertNotEqual(p.parent,self.folder)
            if p==self.marker and flags&os.O_CREAT:
                self.assertTrue(flags&os.O_EXCL)
                with p.open("xb") as f:
                    f.write(b"earlier artificial claim")
            return real(path,flags,*args,**kw)

        with patch("os.open",win),self.assertRaises(FileExistsError):
            t.deliver(**approvals(t))
        self.assertEqual(self.marker.read_bytes(),b"earlier artificial claim")

    def test_sync_failure_consumes_without_package_io(self):
        t=self.pre()
        with self.no_packets(),patch("os.fsync",side_effect=OSError("sync failure")),\
             self.assertRaisesRegex(OSError,"sync failure"):
            t.deliver(**approvals(t))
        self.assertTrue(self.marker.is_file())
        with self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
            self.pre()

    def test_replaced_after_claim_stops_before_any_packet(self):
        t=self.pre()
        read=os.read

        def swap(fd,size):
            data=read(fd,size)
            if data.startswith(b'{"approval_sha256":'):
                self.last.rename(self.root/"original-artificial")
                self.last.write_bytes(self.blocks[self.last.stem])
            return data

        with self.no_packets(),patch("os.read",swap),\
             self.assertRaisesRegex(ValueError,"changed_after_claim"):
            t.deliver(**approvals(t))
        self.assertTrue(self.marker.exists())

    def test_short_claim_write_stays_spent(self):
        t=self.pre()
        write=os.write

        def short(fd,buf):
            return write(fd,buf[:1])

        with self.no_packets(),patch("os.write",short),self.assertRaisesRegex(ValueError,"incomplete_claim"):
            t.deliver(**approvals(t))
        self.assertEqual(self.marker.read_bytes(),b"{")
        with self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
            self.pre()

    def test_journal_or_files_added_after_review(self):
        for path in (self.folder/"journal.jsonl",self.local/"running.lock"):
            with self.no_packets():
                t=self.pre()
                path.write_bytes(b"invented extra file")
                try:
                    with self.assertRaises(ValueError):
                        t.deliver(**approvals(t))
                finally:
                    path.unlink()
                self.assertFalse(self.marker.exists())
        with self.no_packets():
            t=self.pre()
            (self.local/"journal.jsonl").write_bytes(self.events+b"\n")
            with self.assertRaisesRegex(ValueError,"custody_changed"):
                t.deliver(**approvals(t))
            self.assertFalse(self.marker.exists())

    def test_interrupted_packet_read_no_retry(self):
        t=self.pre()
        read=os.read
        packets=[]

        def short(fd,size):
            data=read(fd,size)
            if size in (257,513,769):
                packets.append(size)
                if len(packets)==2:
                    return data[:-1]
            return data

        with patch("os.read",short),patch("struct.unpack_from",side_effect=AssertionError),\
             self.assertRaisesRegex(ValueError,"packet_read_identity"):
            t.deliver(**approvals(t))
        self.assertEqual(len(packets),2)
        self.assertTrue(self.marker.exists())
        with self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
            self.pre()

    def test_integrity_failure_stays_consumed(self):
        # Same length, bad final hash already present at preflight.
        self.last.write_bytes(b"!"*self.last.stat().st_size)
        t=self.pre()
        with patch("struct.unpack_from",side_effect=AssertionError),\
             self.assertRaisesRegex(ValueError,"packet_integrity"):
            t.deliver(**approvals(t))
        self.assertTrue(self.marker.exists())
        with self.assertRaisesRegex(ValueError,"existing_or_changed_claim"):
            self.pre()


if __name__=="__main__":
    unittest.main()
