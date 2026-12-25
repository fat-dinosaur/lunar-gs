"""Fetch only the two PDS3 headers and four selected SPICE kernels, serially."""
import csv
import hashlib
from pathlib import Path
import time
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "local/lalt_orbit"
PIDS = ("M1115627847LC", "M1115656261LC")
LROC = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/2013047/NAC/"
NAIF = "https://naif.jpl.nasa.gov/pub/naif/pds/data/lro-l-spice-6-v1.0/lrosp_1000/data/"
GRAIL = "https://pds-geosciences.wustl.edu/lro/lro-l-rss-1-tracking-v1/lrors_0001/data/spk/"
FILES = {
    "lrosc_2013042_2013052_v02.bc": (NAIF+"ck/", 553940992),
    "lrolc_2013031_2013060_v08.bc": (NAIF+"ck/", 14453760),
    "lro_es_05_grgm900c_l600.bsp": (GRAIL, 32780288),
    "lrorg_2012350_2013074_v01.bsp": (NAIF+"spk/", 7601152),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def section(session, url, first, stop, total):
    import requests
    span = f"{first}-{stop-1}"
    for attempt in range(3):
        time.sleep(1.5 if attempt == 0 else 6.*attempt)
        try:
            with session.get(url, headers={"Range": "bytes="+span, "Accept-Encoding": "identity"},
                             timeout=(15, 100), stream=True) as r:
                if r.status_code in (502, 503, 504) and attempt < 2:
                    continue
                check(r.status_code == 206 and r.headers.get("Content-Range") == f"bytes {span}/{total}"
                      and r.headers.get("Content-Encoding", "identity") == "identity", "range refused")
                # Header reads stop exactly at the last known PDS3 label byte.
                b = r.raw.read(stop-first)
                if len(b) == stop-first:
                    return b
        except (requests.ConnectionError, requests.Timeout, OSError) as exc:
            if attempt == 2:
                raise exc
    raise IOError("truncated range")


def fetch_labels(s):
    for pid in PIDS:
        xml, lbl = CACHE / (pid+".xml"), CACHE / (pid+".lbl")
        if not xml.exists():
            time.sleep(1.5)
            with s.get(LROC+xml.name, headers={"Accept-Encoding": "identity"}, timeout=40,
                       stream=True) as r:
                r.raise_for_status()
                xml.write_bytes(r.raw.read(65536))
        root = ET.parse(xml).getroot()
        check(root.findtext(".//{*}file_name") == pid+".IMG"
              and root.findtext(".//{*}Header/{*}object_length") == "5064"
              and root.findtext(".//{*}Array_2D_Image/{*}offset") == "5064"
              and root.findtext(".//{*}file_size") == "528929736", "unexpected PDS layout")
        if not lbl.exists():
            header = section(s, LROC+pid+".IMG", 0, 5064, 528929736)
            check(header.rstrip().endswith(b"END"), "bad attached label")
            lbl.write_bytes(header)
        print(pid, "labels available", flush=True)


def fetch_files(s):
    for name, (base, size) in FILES.items():
        path = CACHE / name
        if path.exists():
            check(path.stat().st_size == size, name)
            continue
        tmp = CACHE / (name+".part")
        offset = tmp.stat().st_size if tmp.exists() else 0
        check(offset <= size, name)
        while offset < size:
            stop = min(size, offset+16*1024*1024)
            b = section(s, base+name, offset, stop, size)
            if offset == 0:
                check(b.startswith((b"DAF/CK", b"DAF/SPK")), "bad DAF format")
            with tmp.open("ab") as out:
                out.write(b)
            offset = stop
            print(name, offset, size, flush=True)
        tmp.rename(path)


if __name__ == "__main__":
    import requests
    CACHE.mkdir(exist_ok=True, parents=True)
    with requests.Session() as s:
        fetch_labels(s)
        fetch_files(s)
    if (HERE / "inputs.csv").exists():
        with (HERE / "inputs.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["pool"] == "local":
                    check(digest(CACHE / row["file"]) == row["sha256"], row["file"])
