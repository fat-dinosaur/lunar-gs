"""Re-fetch the Giordano Bruno pilot. Without --download only hash the local inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen
from http.client import HTTPException
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "local" / "transfer"
VIEWS = ["M159284852RC", "M159291638RC", "M143940484RC", "M143947267RC"]
A = "NAC_DTM_GIORDNBRNO5"
B = "NAC_IFPASP_35882N102559_1"
C = "NAC_IFPASP_35795N102569_1"
DTM = A + "_E359N1026.IMG"
CONF = A + "_CONF.IMG"


def write_csv(name, rows):
    with (HERE/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(name):
    with (HERE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def pds(name):
    return ET.parse((DATA/name).with_suffix(".xml"))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def check(path, item):
    require(path.stat().st_size == int(item["bytes"]) and digest(path) == item["sha256"], path)


def retrieve(item, path, remaining):
    # Only HTTP byte ranges for rasters. Never fall back to reading whole CDRs.
    tmp = path.with_name(path.name+".part")
    size = int(item["bytes"])
    start = int(item["first_byte"] or 0)
    pos = tmp.stat().st_size if tmp.exists() else 0
    fails = 0
    while pos < size:
        ranged = bool(item["first_byte"])
        if not ranged:
            pos = 0
        length = min(4194304, size-pos) if ranged else size
        lo, hi = start+pos, start+pos+length-1
        hdr = {"Accept-Encoding": "identity"}
        if ranged:
            hdr["Range"] = f"bytes={lo}-{hi}"
        require(length <= remaining, "Download budget exhausted")
        try:
            with urlopen(Request(item["url"], headers=hdr), timeout=30) as resp:
                if ranged:
                    require(resp.status == 206 and resp.headers.get("Content-Range") ==
                            f"bytes {lo}-{hi}/{item['source_bytes']}", "Wrong byte range")
                else:
                    require(resp.status == 200, "Expected complete metadata")
                if resp.headers.get("Content-Length"):
                    require(int(resp.headers["Content-Length"]) == length, "Wrong response size")
                with tmp.open("ab" if ranged else "wb") as f:
                    while pos < hi+1-start:
                        b = resp.read(min(65536, hi+1-start-pos))
                        if not b:
                            raise OSError("short read")
                        f.write(b)
                        pos += len(b)
                        remaining -= len(b)
            fails = 0
        except (OSError, HTTPException):
            fails += 1
            if fails > 8:
                raise
            time.sleep(min(8, fails))
    check(tmp, item)
    tmp.rename(path)
    return remaining


def verify(download=False):
    items = read_csv("downloads.csv")
    DATA.mkdir(exist_ok=True, parents=True)
    remaining = 990_000_000
    for item in items:
        path = DATA/item["name"]
        require(path.parent == DATA and item["url"].startswith(
            ("https://pds.mcp.nasa.gov/", "https://data.lroc.im-ldi.com/")), "Unexpected source")
        if download and not path.exists():
            remaining = retrieve(item, path, remaining)
        else:
            check(path, item)
    for name in (DTM, CONF):
        xml = pds(name)
        require(xml.findtext(".//{*}file_name") == name and
                int(xml.findtext(".//{*}file_size")) == (DATA/name).stat().st_size and
                xml.findtext(".//{*}md5_checksum") == digest(DATA/name, "md5"), name)
    print(len(items), "files verified,", sum(int(r["bytes"]) for r in items), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    verify(parser.parse_args().download)
