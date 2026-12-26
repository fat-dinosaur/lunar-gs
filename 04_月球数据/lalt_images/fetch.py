"""Acquire the two sealed PDS4 products. No image or altimetry decoder."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "imagery"))
import fetch_nac as archive  # noqa: E402

BASE = archive.MCP + "LROLRC_1014/DATA/ESM/2013047/NAC/"
SOURCE = {
    "M1115627847LC": ("0aa7e9899d0ce4bd321b0344609bd314ff9f8197be9cfe5bc294e4d72283ce8a",
                      "df92548e02961c6b05c742aa7070f007"),
    "M1115656261LC": ("1624daa75a2fec0a3a550eb2d588fbad7b7c1e8cab7eadc9d8054eeb5c712f61",
                      "750ef41f6b9e0eab7c970290555eb0c6"),
}
SIZE = 528929736
DEST = ROOT / "local" / "lalt_images"


def digest(path, algo="sha256"):
    with path.open("rb") as src:
        return hashlib.file_digest(src, algo).hexdigest()


def verify(pid, online):
    xml = DEST / f"{pid}.xml"
    img = DEST / f"{pid}.IMG"
    partial = DEST / f"{pid}.IMG.part"
    sha_xml, md5 = SOURCE[pid]
    with requests.Session() as s:
        if online:
            archive.meta(s, BASE + xml.name, xml)
        if digest(xml) != sha_xml or archive.xml_info(xml) != (SIZE, md5):
            raise ValueError("PDS4 label mismatch " + pid)
        if not img.is_file() and online:
            archive.download(s, BASE + img.name, partial, SIZE)
        src = img if img.is_file() or not online else partial
        if src.stat().st_size != SIZE or digest(src, "md5") != md5:
            raise ValueError("PDS4 payload mismatch " + pid)
        sha_img = digest(src)
        if src == partial:
            partial.rename(img)
    return {"id": pid, "url": BASE + img.name, "label_sha256": sha_xml,
            "bytes": SIZE, "archive_md5": md5, "image_sha256": sha_img}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    listing = [verify(pid, not args.offline) for pid in SOURCE]
    recorded = HERE / "products.json"
    if recorded.is_file() and listing != json.loads(recorded.read_text("utf-8")):
        raise ValueError("product drift")
    (DEST / "products.json").write_text(json.dumps(listing, indent=2) + "\n",
                                        encoding="utf-8", newline="\n")
    print("Verified", len(listing), "opaque image products")
