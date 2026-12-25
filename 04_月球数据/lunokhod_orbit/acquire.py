"""Serial fetch of E008 kernels, XML and precisely 5064 header bytes per CDR."""
import csv
from pathlib import Path
import sys
import time
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT/"local/lunokhod_orbit"
sys.path.insert(0, str(HERE.parent))
from lalt_orbit.acquire import GRAIL, NAIF, check, digest, section

PIDS = ("M1113965174RC", "M1113986482RC")
BASE = "https://pds.lroc.im-ldi.com/data/LRO-L-LROC-3-CDR-V1.0/LROLRC_1014/DATA/ESM/"
FILES = {
    "lro_es_04_grgm900c_l600.bsp": (GRAIL, 34098176),
    "lrolc_2012366_2013032_v09.bc": (NAIF+"ck/", 15422464),
    "lrosc_2013021_2013032_v02.bc": (NAIF+"ck/", 609334272),
    "lrosc_2013021_2013032_v01.bc": (NAIF+"ck/", 304602112),
}


def labels(s):
    for day, pid in enumerate(PIDS, 27):
        stem = BASE+f"2013{day:03d}/NAC/"+pid
        xml, header = CACHE/(pid+".xml"), CACHE/(pid+".lbl")
        if not xml.exists():
            time.sleep(1.5)
            with s.get(stem+".xml", stream=True, headers={"Accept-Encoding": "identity"}, timeout=30) as r:
                r.raise_for_status()
                xml.write_bytes(r.raw.read(65536))
        root = ET.parse(xml).getroot()
        check(root.findtext(".//{*}file_name") == pid+".IMG"
              and root.findtext(".//{*}Header/{*}object_length") == "5064"
              and root.findtext(".//{*}Array_2D_Image/{*}offset") == "5064"
              and root.findtext(".//{*}file_size") == "528929736", "unexpected PDS layout")
        if not header.exists():
            b = section(s, stem+".IMG", 0, 5064, 528929736)
            check(b.rstrip().endswith(b"END"), "unexpected attached label")
            header.write_bytes(b)


def fetch(s):
    labels(s)
    for name, (base, size) in FILES.items():
        path = CACHE/name
        if path.exists():
            check(path.stat().st_size == size, name)
            continue
        tmp = path.with_suffix(path.suffix+".part")
        pos = tmp.stat().st_size if tmp.exists() else 0
        check(pos <= size, "oversized file")
        while pos < size:
            stop = min(size, pos+16*1024*1024)
            b = section(s, base+name, pos, stop, size)
            check(pos > 0 or b.startswith((b"DAF/CK", b"DAF/SPK")), "bad file")
            with tmp.open("ab") as f:
                f.write(b)
            pos = stop
            print(name, pos, size, flush=True)
        tmp.rename(path)


if __name__ == "__main__":
    import requests
    CACHE.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        fetch(session)
    if (HERE/"inputs.csv").exists():
        with (HERE/"inputs.csv").open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if r["pool"] == "local":
                    check(digest(CACHE/r["file"]) == r["sha256"], r["file"])
