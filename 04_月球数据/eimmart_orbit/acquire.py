"""Serial, precharged metadata and kernel transfers only."""
import contextlib
import csv
import hashlib
import os
from pathlib import Path
import shutil
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

from contract import CACHE, PIDS, PLAN, REF, check, digest, frozen, locked, reuse

NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/"
RSS = "https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/"
TOTAL = 5064*(1+2*52224)
tx = reuse("transfer","xml_geometry charges log session request validate_head archive",
           os=os, contextlib=contextlib, ET=ET, urlsplit=urlsplit, time=time,
           LEDGER=CACHE/"charges.jsonl", BUDGET=PLAN["transfer"]["strict_upper_bytes"],
           TABLE=NAIF+"index/checksum.tab", TOTAL=TOTAL)
kern = reuse("acquire","checksum large", hashlib=hashlib, request=tx.request)


def cost():
    return sum(e.get("charge",0) for e in tx.charges())


def common():
    rows = [r for r in csv.DictReader(frozen(REF/"inputs.csv").splitlines())
            if r["solution"]=="both" and r["kind"] not in ("label","ck")]
    check(len(rows)==9, "common kernels")
    return rows


def prepare(s, hashes):
    for row in common():
        name = row["file"]
        target = CACHE / name
        if not target.exists():
            path = CACHE.with_name("next_orbit") / name
            check(path.resolve()==path and digest(path)==row["sha256"], name)
            shutil.copyfile(path,target)
        check(digest(target)==row["sha256"], name)
        kern.checksum(target,hashes[row["url"].removeprefix(NAIF)])
    for cam in locked()[1]:
        pid = cam["pid"]
        check(cam["cdr"].endswith("/"+pid+".IMG"), pid)
        reuse("acquire","labels", CDR=cam["cdr"].rsplit("/",1)[0]+"/", PIDS=(pid,),
              TOTAL=TOTAL, request=tx.request, xml_geometry=tx.xml_geometry,
              validate_head=tx.validate_head).labels(s)


GRAIL = "lro_sm_25_grgm900c_l600.bsp"
REGULAR = "lrorg_2012168_2012260_v01.bsp"
HEADS = {"v07":"lrolc_2012213_2012245_v07.bc","v06":"lrolc_2012182_2012214_v06.bc"}
BUSES = ["lrosc_2012203_2012214_{}.bc", "lrosc_2012214_2012224_{}.bc"]


def kernel_url(name):
    if name == GRAIL:
        return RSS+name
    check(name in (REGULAR,*HEADS.values(),*(p.format(t) for p in BUSES for t in ("v01","v02"))),
          "not a registered kernel")
    return NAIF+"data/"+("ck/" if name.endswith(".bc") else "spk/")+name


def component(s, name, start, n, total, path):
    if not path.exists():
        check(s is not None, "missing CK part")
        buf = tx.request(s, kernel_url(name), n, start, total)
        check(isinstance(buf,bytes) and len(buf)==n, "incomplete range")
        path.write_bytes(buf)
    check(path.stat().st_size==n and path.resolve()==path, "cache slice")
    return path.read_bytes()


def header(s, name, hashes):
    url = kernel_url(name)
    path = CACHE/name
    lbl = path.with_suffix(".lbl")
    if not lbl.exists():
        check(s is not None, "missing label")
        lbl.write_bytes(tx.request(s, url.rsplit(".",1)[0]+".lbl",65536))
    if name != GRAIL:
        kern.checksum(lbl,hashes[url.removeprefix(NAIF).rsplit(".",1)[0]+".lbl"])
    check(name.lower() in lbl.read_text("ascii").lower(), "label mismatch")
    size, first = CACHE/(name+".len"), CACHE/(name+".first")
    if not first.exists():
        check(s is not None, "missing DAF header")
        buf,n = tx.request(s,url,1024,0)
        size.write_text(str(n),encoding="ascii")
        first.write_bytes(buf)
    rec = first.read_bytes()
    check(len(rec)==1024 and rec.startswith(b"DAF/CK" if name.endswith(".bc") else b"DAF/SPK"),
          "kernel type "+name)
    return int(size.read_text("ascii")), rec


def complete(s, name, hashes):
    n, rec = header(s,name,hashes)
    path = CACHE/name
    if not path.exists():
        kern.large(s,kernel_url(name),path,n)
    with path.open("rb") as f:
        check(f.read(1024)==rec and path.stat().st_size==n, "DAF prefix")
    if name != GRAIL:
        kern.checksum(path, hashes[kernel_url(name).removeprefix(NAIF)])
    print(name, "complete", cost(),flush=True)


if __name__ == "__main__":
    with tx.session() as s:
        hashes = tx.archive(s)
        prepare(s,hashes)
        for name in (HEADS["v07"],REGULAR,GRAIL,HEADS["v06"]):
            complete(s,name,hashes)
        from platform_ck import assemble
        for version in ("v02","v01"):
            assemble(s,hashes,version)
        print(cost())
