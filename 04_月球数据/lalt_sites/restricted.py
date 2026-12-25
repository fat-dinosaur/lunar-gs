"""Restricted geometry reader for the six preselected daily tables.

Never convert a record, header, or chunk into text. Keep original bytes
and digests in local/lalt_raw. Only time, longitude and latitude leave it.
"""
import hashlib
import json
import math
from pathlib import Path
import time

from fetch import BUDGET, CACHE, LOG, SESSION
from positions import label


RAW = CACHE.parent / "lalt_raw"
DATES = ("20080312", "20080629", "20080326", "20080405", "20080127", "20080322")
WIDTH = 162
HISTORY = CACHE / "binary_transfers.jsonl"


def fields(row):
    if len(row) != WIDTH:
        raise ValueError("wrong record width")
    utc = row[10:34].decode("ascii").strip()
    x = float(row[34:46].decode("ascii").strip())
    y = float(row[46:58].decode("ascii").strip())
    if not utc or not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("missing geometry")
    return utc, x, y


def iter_points(stream, count):
    if len(stream.read(WIDTH)) != WIDTH:
        raise ValueError("missing header")
    for row_index in range(1, count+1):
        raw = stream.read(WIDTH)
        utc, lon, lat = fields(raw)
        if -180. <= lon <= 360. and -90. <= lat <= 90.:
            yield row_index, utc, lon % 360., lat
    if stream.read(1):
        raise ValueError("unexpected extra record")


def access(date):
    if date not in DATES:
        raise ValueError("day outside frozen selection")
    url, count = label(date)
    expected = WIDTH*(count+1)
    key = url.split("/")[-1]
    header = json.loads((CACHE / (key+".head.json")).read_bytes())
    if (header["url"] != url or header["status"] != 200
            or int(header["length"]) != expected or header["ranges"] != "none"):
        raise ValueError("metadata precondition failed")
    RAW.mkdir(exist_ok=True)
    path = RAW / key
    sha = RAW / (key+".sha256")
    if path.exists():
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if path.stat().st_size != expected or digest != sha.read_text().strip():
            raise ValueError("stored binary checksum mismatch")
        return path, count

    records = [json.loads(line) for p in (LOG, HISTORY) if p.exists()
               for line in p.read_text().splitlines()]
    # Account conservatively for a rejected range response as one full file.
    usage = sum(r["bytes"] for r in records)+13_000_000
    if usage+expected > BUDGET:
        raise RuntimeError("metadata and binary transfer budget")
    time.sleep(1.2)
    total = 0
    digest = hashlib.sha256()
    try:
        with SESSION.get(url, stream=True, allow_redirects=False, timeout=(15, 60)) as resp:
            if (resp.status_code != 200 or int(resp.headers.get("Content-Length", -1)) != expected
                    or resp.headers.get("Content-Encoding", "identity").lower() != "identity"):
                raise ValueError("unexpected daily object")
            with path.open("xb") as out:
                for block in resp.iter_content(65_536):
                    total += len(block)
                    if total > expected:
                        raise ValueError("overlong daily object")
                    digest.update(block)
                    out.write(block)
        if total != expected:
            raise ValueError("incomplete daily object")
        with sha.open("x", encoding="ascii") as out:
            out.write(digest.hexdigest()+"\n")
    finally:
        record = dict(day=date, bytes=total, url=url, end=time.time(), sha256=digest.hexdigest())
        with HISTORY.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record)+"\n")
    return path, count


def positions(date):
    path, count = access(date)
    with path.open("rb") as stream:
        yield from iter_points(stream, count)


if __name__ == "__main__":
    for date in DATES:
        print(date, sum(1 for _ in positions(date)), "coordinate records", flush=True)
