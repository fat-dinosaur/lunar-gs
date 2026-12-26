"""A single controller, a single folder snapshot and a single irreversible E022 claim."""
from copy import deepcopy
from hashlib import sha256
import json
import os
import sys
from threading import Lock

from aperture_delivery import expected_prereg,fingerprint,prereg
from aperture_delivery.gate import source_lock
from aperture_delivery.chain import links
from aperture_delivery.preflight import token
from aperture_delivery.source import need
from .filesystem import _READ,controller,location_id,snapshot,stamp,text_bytes

_FIELDS={"04_月球数据/eimmart_region/"+n:n for n in ("spots.csv","edges.csv")}
_FIELDS.update({"04_月球数据/eimmart_rdr/"+n:n for n in ("matches.csv","archive.csv")})
_PLAN="04_月球数据/eimmart_rdr/archive_plan.csv"


def _partition(published):
    need(type(published) is dict and len(published)==56 and
         all(type(k) is str and type(v) is bytes for k,v in published.items())
         and _FIELDS.keys()<=published.keys() and _PLAN in published,"published_set")
    sources=published.copy()
    tables={name:sources.pop(key) for key,name in _FIELDS.items()}
    manifest=sources.pop(_PLAN)
    return tables,manifest,sources


def preflight(local,*,published,proof,eligible,registration,local_sha256,freeze_sha256):
    """Metadata only. No file inside packets is opened, no marker is created."""
    entry=controller(sys._getframe(1))
    need(location_id(local)==token(local_sha256),"local_pin")
    need(type(registration) is dict and registration.get("freeze_sha256")==token(freeze_sha256),
         "freeze_pin")
    tables,manifest,files=_partition(published)
    # Reject wrong public inputs before consulting the custody folder.
    need(type(proof) is dict and proof==expected_prereg(),"prereg_identity")
    source_lock(files)
    need(all(sha256(raw).hexdigest()==proof["sha256_lf"][name] for name,raw in tables.items())
         and sha256(manifest).hexdigest()==proof["manifest_sha256_lf"],"published_pins")
    before=snapshot(local)
    journal=text_bytes(local/"journal.jsonl",before.journal,"journal")
    prepared=prereg(proof,tables,before.inventory(),journal=journal,manifest=manifest,files=files)
    mask,reg=deepcopy(eligible),deepcopy(registration)
    target=prepared.target(mask,reg)
    need(snapshot(local)==before,"preflight_changed")
    return _Ticket(local,entry,before,prepared,mask,reg,target)


class _Ticket:
    __slots__=("_local","_entry","_before","_prepared","_mask","_reg","_target","_once")

    def __init__(self,local,entry,before,prepared,mask,reg,target):
        self._local,self._entry,self._before,self._prepared=local,entry,before,prepared
        self._mask,self._reg,self._target=mask,reg,target
        self._once=Lock()

    @property
    def target(self):
        return deepcopy(self._target)

    @property
    def inventory(self):
        return self._before.inventory()

    @property
    def snapshot_sha256(self):
        return self._before.identity(location_id(self._local),self._target["target_sha256"])

    def deliver(self,*,review,approval,target_sha256,snapshot_sha256,approval_sha256,claim_sha256):
        """The only packet I/O. A failed attempt never reopens a file or rolls a claim back."""
        need(self._once.acquire(False),"spent_ticket")
        need(controller(sys._getframe(1))==self._entry,"controller_changed")
        local=self._local
        target=self._prepared.target(self._mask,self._reg)
        need(target==self._target and target["target_sha256"]==token(target_sha256)
             and self.snapshot_sha256==token(snapshot_sha256),"target_or_snapshot")
        claim=dict(trial="E022",target_sha256=target_sha256,packet_set_sha256=target["packet_set_sha256"],
                   approval_sha256=token(approval_sha256),consumed=True)
        review,approval=deepcopy(review),deepcopy(approval)
        links(target,review,approval,claim,approval_sha256,claim_sha256)
        need(snapshot(local)==self._before,"custody_changed")

        # No standalone claim API. CREATE_NEW below spends the batch even on failure.
        name="claimed-"+token(claim["packet_set_sha256"])+".json"
        path=local/name
        raw=json.dumps(claim,sort_keys=True,separators=(",",":"),allow_nan=False,
                       ensure_ascii=False).encode("utf8")
        need(sha256(raw).hexdigest()==token(claim_sha256),"claim_serialization")
        flags=os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,"O_BINARY",0) | getattr(os,"O_NOFOLLOW",0)
        fd=os.open(path,flags,0o600)
        try:
            key=stamp(os.fstat(fd))[:2]
            need(os.write(fd,raw)==len(raw),"incomplete_claim")
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.name=="posix":
            d=os.open(local,os.O_RDONLY|os.O_DIRECTORY)
            try:
                os.fsync(d)
            finally:
                os.close(d)
        ident=stamp(path.lstat())
        need(ident[:3]==(*key,len(raw)),"claim_identity")
        fd=os.open(path,_READ)
        try:
            need(stamp(os.fstat(fd))==ident and os.read(fd,len(raw)+1)==raw
                 and stamp(path.lstat())==ident,"claim_readback")
        finally:
            os.close(fd)
        owner=name,ident

        ready=self._prepared.bind(self._mask,self._reg,review=review,approval=approval,claim=claim,
                                  approval_sha256=approval_sha256,claim_sha256=claim_sha256)
        need(ready.target_sha256==target_sha256 and snapshot(local,owner)==self._before,
             "changed_after_claim")

        blocks={}
        try:
            for name,identity in self._before.entries:
                path=local/"packets"/name
                need(stamp(path.lstat())==identity,"packet_replaced")
                fd=os.open(path,_READ)
                try:
                    need(stamp(os.fstat(fd))==identity==stamp(path.lstat()),"packet_open_identity")
                    data=os.read(fd,identity[2]+1)
                    need(len(data)==identity[2] and stamp(os.fstat(fd))==identity==stamp(path.lstat()),
                         "packet_read_identity")
                    blocks[name.removesuffix(".bin")]=data
                finally:
                    os.close(fd)
            need(snapshot(local,owner)==self._before,"changed_during_read")
            return ready.extract(blocks,self._mask)
        finally:
            blocks.clear()
