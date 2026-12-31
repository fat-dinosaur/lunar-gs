"""R391. No external request on import or replay. Only one fixed source and one cache."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys
import time
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit391 import HERE, DELTA, MAN, np, sha, read, require, plain

URL = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/Adirondack-perfect/disp0.pfm"
CAP = 23*1024*1024
RATE = 2*1024*1024
FILE = "disp0.pfm"
LOG = "access.jsonl"
PROGRAMS = ("PLAN.md", "audit391.py", "single391.py", "judge391.py", "checks391.py",
            "seal.json", "proof.json", "proof391.py", "AUDIT.md")


def parse(blob, *, size=(2880, 1988), crop=(1184, 802, 1696, 1186)):
    stream = BytesIO(blob)
    def line():
        raw = stream.readline(80)
        require(raw.endswith(b"\n"), "PFM header line")
        return raw.strip()
    require(line() == b"Pf", "single plane")
    dims = line()
    require(re.fullmatch(rb"[0-9]+[ \t]+[0-9]+", dims)
            and tuple(map(int, dims.split())) == size, "PFM width height")
    scale = float(line())
    require(np.isfinite(scale) and scale != 0, "scale")
    w, h = size
    start = stream.tell()
    require(len(blob) == start+4*w*h, "PFM length")
    x, y, stop, last = crop
    require(0 <= x < stop <= w and 0 <= y < last <= h, "crop")
    # Negative row stride. Only materialize the permitted rectangle, no resize.
    d = np.ndarray((last-y, stop-x), dtype="<f4" if scale < 0 else ">f4",
                   buffer=blob, offset=start+4*((h-1-y)*w+x), strides=(-4*w, 4)).astype(float)
    info = dict(size=list(size), scale=scale, header=start, bytes=len(blob),
                sha256=sha256(blob).hexdigest(), plus_inf=int(np.isposinf(d).sum()),
                minus_inf=int(np.isneginf(d).sum()), nan=int(np.isnan(d).sum()),
                nonpositive_D=int(((d <= -DELTA) & np.isfinite(d)).sum()))
    require(not any(info[k] for k in ("minus_inf", "nan", "nonpositive_D")),
            "PFM anomaly "+str(info))
    d[np.isposinf(d)] = np.nan
    require(np.isfinite(d).any(), "no reference")
    return d, info


def permission():
    doc = read(HERE/"release.json")
    require(doc["file"] == URL and doc["approved"] is True and doc["manifest"] == MAN
            and doc["lock"] == {f: sha(HERE/f) for f in PROGRAMS}
            and doc["independent"] and all(sha(HERE/"independent"/f) == pin
                                            for f, pin in doc["independent"].items()), "release")


def local(cache):
    require(cache.name == "R391" and cache.parent.name == "通用立体开发"
            and cache.parent.parent.name == "04_训练输出"
            and cache.parent.parent.parent.name == "local", "cache")
    for p in [cache, *list(cache.parents)[:3]]:
        plain(p)


def cached(cache):
    permission()
    local(cache)
    f = plain(cache/FILE)
    require(f.is_file() and f.stat().st_size <= CAP and f.stat().st_nlink == 1, "single original")
    d, info = parse(f.read_bytes())
    if plain(cache/LOG).exists():
        log = [json.loads(line) for line in (cache/LOG).read_text("utf8").splitlines()]
        require(1 <= len(log) <= 2 and log[-1]["state"] == "ok"
                and log[-1]["sha256"] == info["sha256"] and log[-1]["url"] == URL, "receipt")
    pin = HERE/"receipt.json"
    if pin.exists():
        require(read(pin) == info, "official bytes changed")
    return d, info


def bounded(response, record):
    require(response.status_code == 200, "HTTP status")
    h = response.headers
    require(h.get("Content-Encoding", "identity").lower() == "identity", "encoding")
    length = int(h["Content-Length"]) if "Content-Length" in h else None
    require(length is None or 0 < length <= CAP, "body size")
    start = time.monotonic()
    blob = bytearray()
    for packet in response.iter_content(65536):
        require(len(blob)+len(packet) <= CAP, "stream size")
        blob.extend(packet)
        record["bytes"] = len(blob)
        time.sleep(max(0., len(blob)/RATE-(time.monotonic()-start)))
    require(len(blob) and length in (None, len(blob)), "truncated")
    return bytes(blob)


def acquire(cache):
    import requests
    permission()
    local(cache)
    require(cache.parent.resolve() == (HERE.parents[4]/"04_训练输出"/"通用立体开发").resolve(),
            "not the authorized local project cache")
    if plain(cache/FILE).exists():
        return cached(cache)[1]
    require(not (HERE/"receipt.json").exists(), "already obtained, no second download")
    cache.mkdir(exist_ok=True)
    require(not any(cache.iterdir()), "nonempty cache, stop")
    with (cache/LOG).open("x", encoding="utf8", newline="\n") as log:
        for i, timeout in enumerate((35, 90)):
            if i:
                time.sleep(2.1)
            record = dict(url=URL, attempt=i+1, bytes=0)
            start = time.monotonic()
            retry = False
            try:
                with requests.get(URL, timeout=(12, timeout), verify=True, allow_redirects=False,
                                  stream=True, headers={"Accept-Encoding": "identity"}) as response:
                    record["http"] = response.status_code
                    blob = bounded(response, record)
                info = parse(blob)[1]
                with (cache/FILE).open("xb") as f:
                    f.write(blob)
                    f.flush()
                    os.fsync(f.fileno())
                record.update(state="ok", sha256=info["sha256"])
            except Exception as exc:
                record["state"] = type(exc).__name__
                retry = (i == 0 and (("http" not in record and isinstance(exc, requests.Timeout))
                         or (record.get("http") == 200 and isinstance(exc, (
                             requests.exceptions.ChunkedEncodingError, requests.ReadTimeout,
                             requests.ConnectionError)) and not isinstance(exc, requests.exceptions.SSLError))))
                if not retry:
                    raise
            finally:
                record["seconds"] = round(time.monotonic()-start, 3)
                log.write(json.dumps(record, sort_keys=True)+"\n")
                log.flush()
                print({k: v for k, v in record.items() if k != "url"}, flush=True)
            if not retry:
                break
    return cached(cache)[1]


if __name__ == "__main__":
    from audit391 import save
    if len(sys.argv) != 3 or sys.argv[1] != "receive":
        raise SystemExit("single391.py receive CACHE")
    info = acquire(Path(sys.argv[2]))
    if not (HERE/"receipt.json").exists():
        save(HERE/"receipt.json", info)
    print("PFM receipt", info)
