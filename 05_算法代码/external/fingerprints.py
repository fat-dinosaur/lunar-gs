"""E007 source identity gate. Only hashes, label/header format, and public UT/xy."""
from dataclasses import asdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "04_月球数据"
sys.path.insert(0, str(DATA))
import lalt_score_io as decoder  # noqa: E402

INDEX = DATA / "lalt_orbit/track_windows.csv"
DAY_ORDER = ("20080312", "20080629", "20080326")
COLUMNS = ("date", "row", "utc", "lon_E", "lat_N")


def roster():
    content = INDEX.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != decoder.INDEX_SHA256:
        raise ValueError("source index changed")
    rows = csv.DictReader(content.decode("utf8").splitlines())
    return decoder.public_keys(tuple(tuple(d[k] for k in COLUMNS) for d in rows))


def ts_fingerprints():
    ref = ROOT / "local/lalt_sites"
    raw = ROOT / "local/lalt_raw"
    downloads = {r["day"]: r for r in map(json.loads,
                 (ref/"binary_transfers.jsonl").read_text("utf8").splitlines())}
    listing = []
    for day in DAY_ORDER:
        product = "LALT_LGT_TS_"+day
        label = (ref/(day+".lbl")).read_bytes()
        n = decoder.validate_label(day, label)
        path = raw/(product+".TAB")
        size = path.stat().st_size
        if size != 162*(n+1) or size != downloads[day]["bytes"]:
            raise ValueError("size")
        # Only file-level hashes and the 162-byte header. No fields from any data row.
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != downloads[day]["sha256"] or sha != (raw/(path.name+".sha256")).read_text().strip():
            raise ValueError("delivery differs from the sealed body")
        with path.open("rb") as stream:
            head = stream.read(162)
        if not (head.endswith(b"\r\n") and all(32 <= c <= 126 for c in head[:160])
                and re.search(rb"[A-Za-z]", head[:160]) and not re.search(rb"\d{4}-\d\d-\d\dT", head)):
            raise ValueError("header layout")
        source = decoder.Source(day, product, size, sha, hashlib.sha256(head).hexdigest())
        listing.append({"source": asdict(source), "url": downloads[day]["url"],
                        "label_sha256": hashlib.sha256(label).hexdigest()})
    return listing


if __name__ == "__main__":
    index = roster()
    listing = ts_fingerprints()
    saved = HERE/"ts_identity.json"
    if saved.exists() and json.loads(saved.read_text("utf8")) != listing:
        raise ValueError("changed source identity")
    dst = ROOT/"local/external/E007"
    dst.mkdir(parents=True, exist_ok=True)
    (dst/"ts_identity.json").write_text(json.dumps(listing, indent=2)+"\n", "utf8", newline="\n")
    print("Positions", len(index), "labels", len(listing), "science rows decoded", 0)
