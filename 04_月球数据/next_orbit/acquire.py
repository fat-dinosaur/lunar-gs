"""Download only E014's two header ranges and approved ancillary files."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import shutil

from reference import CACHE, PIDS, check, digest, pinned
from transfer import CDR, NAIF, TOTAL, archive, charges, request, session, validate_head, xml_geometry

BUS = "lrosc_2013011_2013021_{}.bc"
REUSE = ("lro_es_04_grgm900c_l600.bsp", "lrolc_2012366_2013032_v09.bc")


def manifest():
    included = []
    for row in csv.DictReader(io.StringIO(pinned("kernels"))):
        if row["pool"] == "orbit" and row["kind"] != "iak" or row["file"] in REUSE or row["solution"] == "regular":
            included.append(row)
    check(len(included) == 12, "unexpected E008 manifest")
    return included


def checksum(path, expected):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "md5").hexdigest() == expected, "NAIF mismatch "+path.name)


def large(s, url, path, n):
    part = CACHE/(path.name+".part")
    offset = part.stat().st_size if part.exists() else 0
    check(not part.is_symlink() and offset <= n, "invalid partial")
    while offset < n:
        count = min(n-offset, 16*1024**2)
        block = request(s, url, count, offset, n)
        check(offset > 0 or block.startswith((b"DAF/CK", b"DAF/SPK")), "not a binary kernel")
        with part.open("ab") as f:
            f.write(block)
        offset += len(block)
        print(path.name, offset, n, flush=True)
    part.rename(path)


def bus(s, hashes, version):
    filename = BUS.format(version)
    url = NAIF+"data/ck/"+filename
    path = CACHE/filename
    if not path.exists():
        info = CACHE/(filename+".len")
        if not info.exists():
            buf, n = request(s, url, 1024, 0)
            check(buf.startswith(b"DAF/CK"), "bad CK magic")
            info.write_text(str(n), encoding="ascii")
        large(s, url, path, int(info.read_text(encoding="ascii")))
    checksum(path, hashes["data/ck/"+filename])
    print(path.name, "MD5 verified", flush=True)


def labels(s):
    for pid in PIDS:
        xml, head, lbl = [CACHE/(pid+suffix) for suffix in (".xml", ".head", ".lbl")]
        if not xml.exists():
            buf = request(s, CDR+pid+".xml", 65536)
            check(buf.startswith(b"<?xml"), "unexpected XML")
            xml.write_bytes(buf)
        xml_geometry(pid)
        if not lbl.exists():
            if not head.exists():
                buf = request(s, CDR+pid+".IMG", 2048, 0, TOTAL)
                validate_head(buf, pid)
                head.write_bytes(buf)
            tail = request(s, CDR+pid+".IMG", 3016, 2048, TOTAL)
            check(tail.rstrip().endswith(b"END"), "bad label end")
            lbl.write_bytes(head.read_bytes()+tail)
        print(pid, "metadata only", flush=True)


def dependencies(s, hashes, reuse):
    for row in manifest():
        name, n, url = row["file"], int(row["bytes"]), row["url"]
        path = CACHE/name
        if not path.exists() and name in REUSE and reuse is not None:
            parent = Path(reuse).resolve()
            check(parent.name == "lunokhod_orbit" and parent.parent.name == "local", "invalid cache name")
            source = parent/name
            if source.exists():
                check(not source.is_symlink() and digest(source) == row["sha256"], "unapproved kernel")
                shutil.copyfile(source, path)
        if not path.exists():
            if n > 4*1024**2:
                large(s, url, path, n)
            else:
                buf = request(s, url, n)
                check(len(buf) == n, name)
                path.write_bytes(buf)
        check(digest(path) == row["sha256"], "E008 mismatch "+name)
        if url.startswith(NAIF):
            checksum(path, hashes[url.removeprefix(NAIF)])
        print(name, "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", choices=["bus", "old", "labels", "dependencies", "all"], default="all")
    p.add_argument("--reuse", type=Path)
    args = p.parse_args()
    with session() as s:
        hashes = archive(s)
        if args.group in ("bus", "all"):
            bus(s, hashes, "v02")
        if args.group in ("labels", "all"):
            labels(s)
        if args.group in ("dependencies", "all"):
            dependencies(s, hashes, args.reuse)
        if args.group in ("old", "all"):
            bus(s, hashes, "v01")
        print("charges", sum(e.get("charge", 0) for e in charges()))
