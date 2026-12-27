"""Explicit, serialized downloads of whitelisted public ancillary data only."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import time

from pinned import CACHE, TABLE, COMMON, DAYS, FILES, KERNELS, METADATA, archive, require, digest

ALLOWED = {**FILES, **{k: v[0] for k, v in METADATA.items()},
           **{k: v["url"] for k, v in COMMON.items()}}
LOG = CACHE/"requests.jsonl"
BUDGET = 399_000_000  # hold back 1 MB for three public label lookups


def ledger():
    return [json.loads(r) for r in LOG.read_text("ascii").splitlines()] if LOG.exists() else []


def log(**kwargs):
    with LOG.open("a", encoding="ascii") as f:
        f.write(json.dumps(kwargs)+"\n")


@contextlib.contextmanager
def session():
    import requests
    CACHE.mkdir(parents=True, exist_ok=True)
    lock = CACHE/"active.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        with requests.Session() as s:
            yield s
    finally:
        lock.unlink()


def get(s, name, size, offset=None, total=None):
    url = ALLOWED[name]
    require(0 < size <= 20_000_000 and not url.lower().endswith(".img"), "forbidden resource")
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        span = f"bytes={offset}-{offset+size-1}"
        headers["Range"] = span
    for attempt in range(2):
        time.sleep(1.58+attempt*2)
        charge = size+65536
        used = sum(r.get("charge", 0) for r in ledger())
        require(used+charge < BUDGET, "transfer ceiling")
        log(name=name, start=offset, size=size, charge=charge, time=time.time())
        status = 0
        try:
            with s.get(url, stream=True, timeout=(15, 75), allow_redirects=False, headers=headers) as r:
                status = r.status_code
                if status in (429, 502, 503, 504):
                    raise OSError("temporary response")
                require(r.headers.get("Content-Encoding", "identity") == "identity", "encoding")
                if offset is None:
                    require(status == 200 and name not in FILES, f"bad full response {status}")
                else:
                    actual = r.headers.get("Content-Range", "")
                    require(status == 206 and actual.startswith(span.replace("=", " ")+"/"),
                            f"bad range {status} {actual}")
                    length = int(actual.split("/")[-1])
                    require(length % 1024 == 0 and offset+size <= length and
                            (length == total or (total is None and offset == 0 and size == 1024)),
                            "inconsistent file length")
                n = int(r.headers.get("Content-Length", size))
                require(0 < n <= size and (offset is None or n == size), "length")
                b = r.raw.read(n)
                if (offset is not None or "Content-Length" in r.headers) and len(b) != n:
                    raise OSError("incomplete response")
            log(status=status, received=len(b), end=time.time())
            return b, (length if offset is not None else len(b))
        except Exception as exc:
            log(status=status, error=type(exc).__name__, end=time.time())
            if isinstance(exc, ValueError) or attempt:
                raise


def piece(s, name, offset, n, total, repeat=False):
    path = CACHE/f"{name}.{offset}.{n}{'.repeat' if repeat else ''}"
    if not path.exists():
        require(s is not None, "missing range " + path.name)
        path.write_bytes(get(s, name, n, offset, total)[0])
    require(path.resolve() == path and path.stat().st_size == n, "range path")
    return path


def header(s, name):
    head, length = CACHE/(name+".first"), CACHE/(name+".length")
    if not head.exists():
        require(s is not None, "missing header " + name)
        data, n = get(s, name, 1024, 0)
        require(data.startswith(b"DAF/CK" if name.endswith(".bc") else b"DAF/SPK"), "kernel type")
        length.write_text(str(n), encoding="ascii")
        head.write_bytes(data)
    n = int(length.read_text("ascii"))
    require(head.stat().st_size == 1024 and n > 1024 and n % 1024 == 0, "DAF header")
    return head.read_bytes(), n


def full(s, name, expected):
    require(name.startswith(("lrorg_", "lrolc_")), "no full platform kernels")
    first, size = header(s, name)
    path = CACHE/name
    if not path.exists():
        require(s is not None and size < 40_000_000, "missing or oversized kernel")
        parts = [piece(s, name, i, min(12_000_000, size-i), size)
                 for i in range(0, size, 12_000_000)]
        with path.open("xb") as f:
            for part in parts:
                f.write(part.read_bytes())
        require(digest(path, "md5") == expected, "incomplete kernel")
        for part in parts:
            part.unlink()
    with path.open("rb") as f:
        require(path.stat().st_size == size and f.read(1024) == first and
                digest(path, "md5") == expected, "full kernel " + name)


def prepare(s, reuse):
    for name, (url, sha) in METADATA.items():
        dst = CACHE/name
        if not dst.exists():
            dst.write_bytes(get(s, name, 1_048_576 if url == TABLE else 65536)[0])
        require(digest(dst) == sha, "metadata mismatch " + name)
    for name, record in COMMON.items():
        dst = CACHE/name
        if not dst.exists():
            if reuse:
                src = Path(reuse).resolve()/name
                require(digest(src) == record["sha256"], "public reuse " + name)
                dst.write_bytes(src.read_bytes())
            else:
                dst.write_bytes(get(s, name, int(record["bytes"]))[0])
    return archive()


def report():
    events = ledger()
    req, res = events[::2], events[1::2]
    require(len(req) == len(res) > 0 and all(r["name"] in ALLOWED for r in req), "ledger")
    gap = min((r["time"]-prev["end"] for r, prev in zip(req[1:], res)), default=None)
    cost = sum(r["charge"] for r in req)
    require((gap is None or gap >= 1.5) and cost < BUDGET, "serial transfer")
    return dict(requests=len(req), precharged_bytes=cost, failed=sum("error" in r for r in res),
                received_ok_bytes=sum(r.get("received", 0) for r in res), min_gap_s=gap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--stage", choices=("metadata", "header", "whole", "report"), required=True)
    args = parser.parse_args()
    if args.stage != "report":
        with session() as s:
            expected = prepare(s, args.reuse)
            if args.stage != "metadata":
                for day in DAYS:
                    for kind in ("lrorg", "lrolc", "lrosc"):
                        name = KERNELS[day][kind][0]
                        if args.stage == "whole" and kind != "lrosc":
                            full(s, name, expected[name])
                        print(name, header(s, name)[1], flush=True)
    print(report())
