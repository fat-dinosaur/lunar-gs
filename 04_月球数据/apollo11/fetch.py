"""Fetch only the Apollo 11 audit manifest. Offline verification is the default."""
import argparse
import hashlib
import json
from http.client import HTTPException
from pathlib import Path
import time
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local" / "a11"
MANIFEST = HERE / "manifest.json"
LIMIT = 6_000_000_000
BLOCK = 8 * 1024**2


def check_file(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Size mismatch: {path.name}")
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            sha.update(chunk)
            md5.update(chunk)
    if entry.get("pds_md5", md5.hexdigest()) != md5.hexdigest():
        raise ValueError(f"PDS MD5 mismatch: {path.name}")
    if sha.hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path.name}")


def download(entry, path, bases):
    """Resume an interrupted HTTP range transfer and publish only verified bytes."""
    tmp = path.with_name(path.name + ".part")
    total = entry["bytes"]
    start = tmp.stat().st_size if tmp.exists() else 0
    if start > total:
        raise ValueError(f"Unexpected oversized partial file: {tmp.name}")
    failures = 0
    while start < total:
        end = min(start + BLOCK, total) - 1
        url = bases[(failures // 2) % len(bases)] + entry["path"]
        headers = {"Accept-Encoding": "identity"}
        if start or end + 1 < total:
            headers["Range"] = f"bytes={start}-{end}"
        try:
            with urlopen(Request(url, headers=headers), timeout=40) as response:
                if response.status == 206:
                    if response.getheader("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise OSError("Invalid Content-Range")
                elif response.status != 200 or start or end + 1 != total:
                    raise OSError("Server ignored range request")
                data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Incomplete or oversized response")
        except (HTTPException, OSError) as exc:
            failures += 1
            if failures >= 6:
                raise
            print(f"{path.name} at {start}: {exc}, retry {failures}", flush=True)
            time.sleep(failures)
            continue
        with tmp.open("ab") as out:
            out.write(data)
        failures = 0
        start += len(data)
        print(f"{path.name} {start}/{total}", flush=True)
    check_file(tmp, entry)
    tmp.rename(path)


def check_xml(path, entry):
    root = ET.parse(path.with_suffix(".xml"))
    actual = [root.findtext(".//{*}" + key) for key in ("file_name", "file_size", "md5_checksum")]
    if actual != [path.name, str(entry["bytes"]), entry["pds_md5"]]:
        raise ValueError(f"Manifest disagrees with PDS4 label: {path.name}")


def verify(fetch=False):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["files"]
    CACHE.mkdir(parents=True, exist_ok=True)
    if fetch:
        used = sum(f.stat().st_size for f in CACHE.parent.rglob("*") if f.is_file())
        needed = sum(e["bytes"] for e in entries if not (CACHE / Path(e["path"]).name).exists())
        if used + needed > LIMIT:
            raise OSError("Cache budget exceeded")
    for e in entries:
        path = CACHE / Path(e["path"]).name
        if fetch and not path.exists():
            download(e, path, manifest["bases"])
        else:
            check_file(path, e)
    for e in entries:
        if "pds_md5" in e:
            check_xml(CACHE / Path(e["path"]).name, e)
    print(f"Verified {len(entries)} files, {sum(e['bytes'] for e in entries)} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing files")
    verify(parser.parse_args().download)
