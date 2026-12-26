"""Local names and stat identities. No packet reader and no implicit source discovery."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat
import sys

from aperture_delivery import fingerprint
from aperture_delivery.preflight import token
from aperture_delivery.source import need
from . import trust

_NATIVE=type(Path())
_READ=os.O_RDONLY | getattr(os,"O_BINARY",0) | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0)


def location_id(local):
    """Lexical operation only. The expected digest must come from the approved controller."""
    need(type(local) is _NATIVE and local.is_absolute() and len(local.parts)>1 and
         not local.anchor.startswith(("//","\\\\")) and
         all(p not in (".","..") and not p.endswith((" ",".")) and ":" not in p
             for p in local.parts[1:]),"absolute_local_path")
    return fingerprint({"local":local.as_posix()})


def plain(s):
    return not getattr(s,"st_file_attributes",0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


def directory(path):
    s=path.lstat()
    need(plain(s) and stat.S_ISDIR(s.st_mode) and s.st_ino,"unsafe_directory")
    return s.st_dev,s.st_ino


def canonical(path):
    location_id(path)
    for parent in reversed(path.parents):
        directory(parent)
    directory(path)
    need(str(path.resolve(strict=True))==str(path),"directory_alias")


def stamp(s):
    need(plain(s) and stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_ino,"unsafe_file")
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns


def text_bytes(path,expected,role):
    need(trust.CONTROLLER_SHA256 is not None,"controller_disabled")
    need((role=="journal" and path.name=="journal.jsonl" and 10_000<expected[2]<2_000_000)
         or (role=="controller" and path.suffix==".py" and 0<expected[2]<8_000_000),"text_role")
    fd=os.open(path,_READ)
    try:
        need(stamp(os.fstat(fd))==expected==stamp(path.lstat()),"text_identity")
        raw=os.read(fd,expected[2]+1)
        need(len(raw)==expected[2] and stamp(os.fstat(fd))==expected==stamp(path.lstat()),"text_changed")
        return raw
    finally:
        os.close(fd)


def controller(caller):
    pin=trust.CONTROLLER_SHA256
    need(pin is not None,"controller_disabled")
    token(pin)
    main=sys.modules["__main__"]
    need(caller.f_globals is vars(main) and type(getattr(main,"__file__",None)) is str,
         "direct_controller_required")
    path=Path(main.__file__)
    need(path.is_absolute() and path.suffix==".py" and Path(caller.f_code.co_filename)==path,
         "controller_source")
    canonical(path.parent)
    data=text_bytes(path,stamp(path.lstat()),"controller")
    need(sha256(data).hexdigest()==pin,"controller_pin")
    return pin


@dataclass(frozen=True,slots=True)
class Snapshot:
    root: tuple
    packet_dir: tuple
    journal: tuple
    entries: tuple

    def inventory(self):
        return {name:s[2] for name,s in self.entries}

    def identity(self,location,target):
        return fingerprint(dict(local_sha256=location,target_sha256=target,root=self.root,
                                packet_dir=self.packet_dir,journal=self.journal,entries=self.entries))


def snapshot(local,owner=None):
    """Look only at names and identities. Never glob a subset or parse files here."""
    need(trust.CONTROLLER_SHA256 is not None,"controller_disabled")
    canonical(local)
    root=directory(local)
    names=os.listdir(local)
    parent=set(names)
    need(all(s==s.lower() for s in names if s.lower() in
             {"metadata","scan","staging","packets","journal.jsonl"}),"custody_case")
    need({"packets","journal.jsonl"}<=parent and "running.lock" not in {s.lower() for s in parent},
         "custody_layout_or_running")
    claimed={s for s in parent if s.lower().startswith("claimed-")}
    need(claimed==({owner[0]} if owner else set()),"existing_or_changed_claim")
    if owner:
        need(stamp((local/owner[0]).lstat())==owner[1],"claim_changed")
    if "staging" in parent:
        directory(local/"staging")
        need(not os.listdir(local/"staging"),"unfinished_transfer")
    for item in ("metadata","scan"):
        if item in parent:
            directory(local/item)
    journal=stamp((local/"journal.jsonl").lstat())
    folder=local/"packets"
    folder_id=directory(folder)
    names=os.listdir(folder)
    need(len(names)==364 and len(set(names))==364,"packet_directory_count")
    entries=tuple((name,stamp((folder/name).lstat())) for name in sorted(names))
    need(len({s[:2] for _,s in entries})==364,"duplicate_identity")
    need(folder_id==directory(folder) and root==directory(local),"swapped_directory")
    return Snapshot(root,folder_id,journal,entries)
