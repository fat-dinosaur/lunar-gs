"""Byte-only acquisition for the two E008 images. No image decoder."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import requests

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[1] / "local" / "lunokhod_images"
sys.path.insert(0, str(HERE.parent / "imagery"))
import fetch_nac as archive  # noqa: E402

IDS = {"M1113965174RC": ("2013027", "c3941c3c00e5a6f37308143b6268f9f6"),
       "M1113986482RC": ("2013028", "579818219d1fe25d157156633050f4b2")}


def digest(path, algo="sha256"):
    with path.open("rb") as s:
        return hashlib.file_digest(s, algo).hexdigest()


def fetch(pid, records, online):
    date, md5 = IDS[pid]
    root = archive.MCP+f"LROLRC_1014/DATA/ESM/{date}/NAC/"
    img = DEST/(pid+".IMG")
    xml = DEST/(pid+".xml")
    part = DEST/(pid+".IMG.part")
    with requests.Session() as s:
        if online:
            archive.meta(s, root+xml.name, xml)
        size, actual = archive.xml_info(xml)
        if digest(xml) != records[xml.name] or size != 528929736 or actual != md5:
            raise ValueError("metadata mismatch")
        if online and not img.is_file():
            archive.download(s, root+img.name, part, size)
        path = img if img.is_file() or not online else part
        if path.stat().st_size != size or digest(path, "md5") != md5:
            raise ValueError("PDS4 checksum mismatch")
        with path.open("rb") as f:
            if hashlib.sha256(f.read(5064)).hexdigest() != records[pid+".lbl"]:
                raise ValueError("attached label changed")
        sha = digest(path)
        if path == part:
            part.rename(img)
    return dict(id=pid, url=root+img.name, label_sha256=records[xml.name], bytes=size,
                archive_md5=md5, image_sha256=sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with (HERE.parent/"lunokhod_orbit/inputs.csv").open(encoding="utf8", newline="") as f:
        records = {r["file"]: r["sha256"] for r in csv.DictReader(f)}
    listing = [fetch(pid, records, not args.offline) for pid in IDS]
    ref = HERE/"products.json"
    if ref.is_file() and listing != json.loads(ref.read_text(encoding="utf8")):
        raise ValueError("different product")
    (DEST/"products.json").write_text(json.dumps(listing, indent=2)+"\n", "utf8", newline="\n")
    print("Verified", len(listing), "sealed products")
