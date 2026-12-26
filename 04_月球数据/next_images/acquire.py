"""Opt-in serial archive transfer. The committed Git gate precedes every network session."""
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal
import io
import json
import math
import os
import sys
import time

import requests

from eligibility import gate, committed
from sealed import (PIDS, HERE, DEST, MAXXML, HEADER, archive, bounded, cache, check, encode, hashes,
                    labels, prefix, sha, xml_info)

LIMIT = 1_500_000_000
RESERVE = 65536
BLOCK = 32*1024*1024
WAIT = 1.65


def plan_charge(total, wanted):
    check(0 < wanted <= BLOCK and 0 <= total <= LIMIT-wanted-RESERVE, "transfer budget")
    return wanted+RESERVE


@contextmanager
def exclusive():
    import msvcrt
    path = cache("transfer.lock")
    DEST.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class Ledger:
    def __init__(self):
        self.log = cache("transfer.jsonl")
        self.used = 0
        self.serial = 0
        if self.log.exists():
            for line in self.log.read_bytes().splitlines(keepends=True):
                check(line.endswith(b"\n"), "partial ledger entry")
                row = json.loads(line)
                if row["event"] == "reserve":
                    cost = plan_charge(self.used, row["wanted"])
                    self.used += cost
                    self.serial += 1
                    check(self.used == row["total"] and cost == row["charge"], "ledger charges")
                check(self.serial == row["request"], "ledger sequence")
        else:
            check(not any(cache(k+ext).exists() for k in PIDS for ext in (".xml", ".lbl", ".IMG", ".IMG.part")),
                  "orphan cache")

    def add(self, event, **data):
        row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, request=self.serial, **data)
        with self.log.open("ab", buffering=0) as f:
            buf = (json.dumps(row, sort_keys=True)+"\n").encode()
            check(f.write(buf) == len(buf), "ledger write")
            os.fsync(f.fileno())

    def reserve(self, pid, ext, start, wanted):
        cost = plan_charge(self.used, wanted)
        self.serial += 1
        self.used += cost
        self.add("reserve", pid=pid, ext=ext, start=start, wanted=wanted, charge=cost, total=self.used)
        print(self.serial, pid+ext, start, wanted, "reserved total", self.used, flush=True)


class Transient(Exception):
    pass


def receive(response, stream, start, wanted, size):
    if response.status_code in (408, 429, 500, 502, 503, 504):
        raise Transient("temporary HTTP status")
    check(response.status_code == (200 if start is None else 206), "HTTP status")
    check(response.headers.get("Content-Encoding", "identity").lower() == "identity", "encoded response")
    if start is not None:
        expected = f"bytes {start}-{start+wanted-1}/{size}"
        check(response.headers.get("Content-Range") == expected, "wrong byte range")
    length = response.headers.get("Content-Length")
    if length is not None:
        check(0 < int(length) <= wanted and (start is None or int(length) == wanted), "length mismatch")
    n = 0
    for block in response.iter_content(64*1024):
        check(n+len(block) <= wanted, "oversize response")
        check(stream.write(block) == len(block), "short write")
        n += len(block)
    if not n or (start is not None and n != wanted) or (length and n != int(length)):
        raise Transient("incomplete body")


def request(session, ledger, pid, stream, start=None, end=None, size=None):
    ext = ".xml" if start is None else ".IMG"
    url = archive(pid, ext)
    base = stream.tell()
    # Memory buffers for the metadata only. A partially received archive remains on disk.
    for attempt in range(3):
        if isinstance(stream, io.BytesIO):
            stream.seek(base)
            stream.truncate()
        offset = None if start is None else start+stream.tell()-base
        wanted = MAXXML if offset is None else end-offset
        check(offset is None or 0 <= offset < end <= size, "range bounds")
        headers = {"Accept-Encoding": "identity"}
        if offset is not None:
            headers["Range"] = f"bytes={offset}-{end-1}"
        time.sleep(WAIT if attempt == 0 else 10*attempt)
        session.cookies.clear()
        ledger.reserve(pid, ext, offset, wanted)
        before = stream.tell()
        status = None
        try:
            with session.get(url, stream=True, timeout=(25, 90), allow_redirects=False, headers=headers) as response:
                status = response.status_code
                receive(response, stream, offset, wanted, size)
            stream.flush()
        except BaseException as exc:
            ledger.add("failure", status=status, written=stream.tell()-before, reason=type(exc).__name__,
                       detail=str(exc) if type(exc) in (ValueError, Transient) else "")
            if (attempt == 2 or not isinstance(exc, (Transient, requests.RequestException))
                    or stream.tell()-before >= wanted):
                raise
        else:
            ledger.add("received", status=status, written=stream.tell()-before)
            return


def new_file(path, raw):
    with path.open("xb") as f:
        check(f.write(raw) == len(raw), "incomplete file")


def exposure_matches(xml_ms, camera_ms):
    # The XML is a decimal serialization of binary arithmetic in ms.
    # Keep the native six-place value exact and tolerate at most 2 binary64 ULPs in the XML.
    return (Decimal(xml_ms).quantize(Decimal("0.000001")) == Decimal(camera_ms)
            and abs(Decimal(xml_ms)-Decimal(camera_ms)) <= 2*Decimal.from_float(math.ulp(float(camera_ms))))


def agree(info, row):
    t = info["timing"]
    check(info["version"] == row["version"] and info["frame"] == row["frame"]
          and info["url"] == row["cdr"] and info["orbit"] == int(row["orbit"])
          and info["samples"] == int(row["width"]) and info["lines"] == int(row["lines"])
          and t["spacecraft_clock_preroll_count"] == row["sclk"]
          and exposure_matches(t["line_exposure_duration"], row["label_ms"]), "camera mismatch")
    for key in ("start", "stop"):
        check(datetime.fromisoformat(t[key+"_date_time"]) == datetime.fromisoformat(row[key]).replace(tzinfo=timezone.utc),
              "camera "+key+" time")


def metadata(session, ledger, pid, row):
    xml, lbl = cache(pid+".xml"), cache(pid+".lbl")
    if not xml.exists():
        buf = io.BytesIO()
        request(session, ledger, pid, buf)
        new_file(xml, buf.getvalue())
    raw = bounded(xml.name, MAXXML)
    info = xml_info(pid, raw)
    agree(info, row)
    if not lbl.exists():
        head = io.BytesIO()
        request(session, ledger, pid, head, 0, 2048, info["bytes"])
        new_file(lbl, head.getvalue())
    first = bounded(lbl.name, HEADER)
    check(len(first) in (2048, HEADER), "incomplete label")
    prefix(pid, first[:2048])
    if len(first) == 2048:
        tail = io.BytesIO()
        request(session, ledger, pid, tail, 2048, HEADER, info["bytes"])
        with lbl.open("ab") as f:
            check(f.write(tail.getvalue()) == HEADER-2048, "label write")
    label = bounded(lbl.name, HEADER)
    info = labels(pid, raw, label)
    ledger.add("labels_verified", pid=pid, xml=sha(raw), header=sha(label), size=info["bytes"])
    return info, label


def full(session, ledger, info, label):
    pid, size = info["id"], info["bytes"]
    part, final = cache(pid+".IMG.part"), cache(pid+".IMG")
    check(not (part.exists() and final.exists()), "ambiguous product")
    if not final.exists():
        if not part.exists():
            new_file(part, label)
        check(HEADER <= part.stat().st_size <= size, "partial length")
        with part.open("a+b") as f:
            f.seek(0)
            check(f.read(HEADER) == label, "partial header mismatch")
            f.seek(0, 2)
            while (start := f.tell()) < size:
                request(session, ledger, pid, f, start, min(size, start+BLOCK), size)
            os.fsync(f.fileno())
    with (final if final.exists() else part).open("rb") as f:
        info["image_sha256"] = hashes(f, info, label)
    if part.exists():
        part.rename(final)
    ledger.add("verified", pid=pid, sha256=info["image_sha256"], size=size)
    print(pid, "verified", size, info["image_sha256"], flush=True)
    return info


def acquire():
    report = gate()
    check(committed("eligibility.json") == encode(report), "gate changed or not committed")
    with exclusive():
        ledger = Ledger()
        ledger.add("start", eligibility=sha(encode(report)))
        try:
            with requests.Session() as session:
                session.trust_env = False
                session.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))
                items = [metadata(session, ledger, pid, report["cameras"][pid]) for pid in PIDS]
                products = [full(session, ledger, info, label) for info, label in items]
            manifest = HERE/"products.json"
            if manifest.exists():
                check(manifest.read_bytes() == encode(products), "manifest mismatch")
            else:
                new_file(manifest, encode(products))
            ledger.add("complete", products=sha(encode(products)), total=ledger.used)
        except BaseException as exc:
            ledger.add("halt", reason=type(exc).__name__, detail=str(exc) if type(exc) is ValueError else "")
            raise


if __name__ == "__main__":
    check(sys.argv[1:] == ["--fetch"], "explicit --fetch required")
    acquire()
