"""R366 restricted official fetch and local verification. No PFM or archive reader."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
import time

from PIL import Image

SCENES = ("Adirondack-perfect", "Pipes-perfect", "Motorcycle-perfect")
FILES = ("calib.txt", "im0.png", "im1.png")
KEYS = ("cam0", "cam1", "doffs", "baseline", "width", "height")
ROOT = "https://vision.middlebury.edu/stereo/data/scenes2014/datasets/"
MANIFEST = Path(__file__).resolve().parents[2] / "06_实验与结果/reviews/R366/manifest.json"
GEO = "calib.geometry.txt"
MIB = 1024**2
LIMIT = {"calib.txt": 8192, "im0.png": 32*MIB, "im1.png": 32*MIB}
RATE = 2*MIB  # bytes/s, maximum average including transfer time
ORDER = [(s, f) for s in SCENES for f in FILES]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def url(scene, name):
    require((scene, name) in ORDER, "not an authorized input")
    return ROOT + scene + "/" + name


def filename(name):
    require(name in FILES, "unexpected file")
    return GEO if name == FILES[0] else name


def local(root, scene, name):
    url(scene, name)
    root = Path(root)
    folder = root / scene
    dest = folder / filename(name)
    require(not any(p.is_symlink() or p.is_junction() for p in (root, folder, dest)),
            "links and junctions not supported")
    return dest


@dataclass(frozen=True)
class Camera:
    """Raw K parameters as printed. principal() converts them to the integer-center axis."""
    width: int
    height: int
    f: float
    cx0: float
    cx1: float
    cy: float
    baseline_mm: float
    doffs: float
    first_center: float = 0.  # synthetic K in index units unless explicitly tagged

    def __post_init__(self):
        require(type(self.first_center) in (int, float) and self.first_center in (0., .5),
                "unsupported first pixel origin")
        require(all(type(v) is int and 1 < v <= 8192 for v in (self.width, self.height))
                and self.width*self.height <= 16_000_000, "unsupported image size")
        vals = (self.f, self.cx0, self.cx1, self.cy, self.baseline_mm, self.doffs)
        require(all(type(x) in (int, float) and isfinite(x) for x in vals), "nonfinite camera")
        require(0 < self.f and 0 < self.baseline_mm, "f and baseline must be positive")
        # File values can be printed to three independent decimal places.
        require(abs(self.delta-self.doffs) <= .002, "doffs does not match cx1-cx0")

    def principal(self, eye):
        require(eye in (0, 1), "eye")
        return (self.cx0 if eye == 0 else self.cx1)-self.first_center, self.cy-self.first_center

    @property
    def delta(self):
        return self.cx1-self.cx0


def number(s):
    require(re.fullmatch(rb"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s),
            "bad scalar")
    a = float(s)
    require(isfinite(a), "nonfinite scalar")
    return a


def matrix(s):
    require(s.startswith(b"[") and s.endswith(b"]"), "bad matrix syntax")
    rows = [[number(v) for v in row.split()] for row in s[1:-1].split(b";")]
    require(len(rows) == 3 and all(len(r) == 3 for r in rows), "bad matrix size")
    x, y, z = rows
    require(z == [0, 0, 1] and x[1] == y[0] == 0 and x[0] == y[1],
            "only rectified square-pixel cameras")
    return x[0], x[2], y[2]


def camera_only(raw):
    """Parse exactly the published six-line prefix. Do not tokenize or store any suffix."""
    require(type(raw) is bytes and 0 < len(raw) <= LIMIT[FILES[0]], "bad calibration length")
    stream = BytesIO(raw)
    values = {}
    clean = bytearray()
    for key in KEYS:
        line = stream.readline(1024)
        require(len(line) < 1024, "calibration line too long")
        k, sep, v = line.strip().partition(b"=")
        require(k.strip() == key.encode("ascii") and sep, "unexpected calibration prefix")
        values[key] = v.strip()
        clean.extend(key.encode("ascii") + b"=" + v.strip() + b"\n")
    f, cx0, cy = matrix(values["cam0"])
    f1, cx1, cy1 = matrix(values["cam1"])
    require((f, cy) == (f1, cy1), "nonrectified or different focal lengths")
    require(all(re.fullmatch(rb"[0-9]+", values[k]) for k in KEYS[4:]), "bad raster size")
    cam = Camera(int(values["width"]), int(values["height"]), f, cx0, cx1, cy,
                 number(values["baseline"]), number(values["doffs"]), first_center=.5)
    return cam, bytes(clean)


def verify_png(raw, cam):
    """Read header and verify PNG chunks without creating a decoded image."""
    require(raw.startswith(b"\x89PNG\r\n\x1a\n") and raw.endswith(b"\0\0\0\0IEND\xaeB\x60\x82"),
            "not one complete PNG")
    require(raw[12:16] == b"IHDR" and raw[24:26] == b"\x08\x02", "expected RGB8")
    with Image.open(BytesIO(raw), formats=("PNG",)) as im:
        require(im.size == (cam.width, cam.height) and im.mode == "RGB" and
                not getattr(im, "is_animated", False), "camera and PNG differ")
        im.verify()


def bounded(response, name):
    require(name in FILES and response.status_code == 200, "HTTP status not 200")
    hdr = response.headers
    require(hdr.get("Content-Encoding", "identity").lower() == "identity", "unexpected encoding")
    expected = int(hdr["Content-Length"]) if "Content-Length" in hdr else None
    require(expected is None or 0 < expected <= LIMIT[name], "length outside budget")
    started = time.monotonic()
    payload = bytearray()
    for chunk in response.iter_content(64*1024):
        require(len(payload)+len(chunk) <= LIMIT[name], "stream exceeds size limit")
        payload.extend(chunk)
        delay = len(payload)/RATE - (time.monotonic()-started)
        if delay > 0:
            time.sleep(delay)
    require(len(payload) and expected in (None, len(payload)), "incomplete transfer")
    return bytes(payload)


def digest(raw):
    return sha256(raw).hexdigest()


def pinned():
    data = json.loads(MANIFEST.read_text(encoding="utf8"))
    require(data["base"] == ROOT and data["protocol"] == "R366.1", "manifest identity")
    records = data["requests"]
    require([(v["scene"], v["name"]) for v in records] == ORDER, "manifest scope")
    for v in records:
        require(v["state"] == "ok" and v["http"] == 200, "manifest incomplete")
        for k in ("sha256", "saved_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", v[k]), "invalid digest")
        require(0 < v["saved_bytes"] <= v["bytes"] <= LIMIT[v["name"]], "manifest length")
        if v["name"] != FILES[0]:
            require(v["sha256"] == v["saved_sha256"] and v["bytes"] == v["saved_bytes"],
                    "image data must not be modified")
    return {(v["scene"], v["name"]): v for v in records}


def checked_bytes(root, scene, name, pins):
    path = local(root, scene, name)
    entry = pins.get((scene, name))
    require(entry is not None and path.is_file(), "no recorded file")
    require(path.stat().st_size == entry["saved_bytes"] <= LIMIT[name], "size mismatch")
    raw = path.read_bytes()
    require(digest(raw) == entry["saved_sha256"], "local hash mismatch")
    return raw


def verify_scene(root, scene, pins=None):
    pins = pinned() if pins is None else pins
    geo = checked_bytes(root, scene, FILES[0], pins)
    cam, prefix = camera_only(geo)
    require(geo == prefix, "local calibration must have only the six fields")
    for name in FILES[1:]:
        verify_png(checked_bytes(root, scene, name, pins), cam)
    return cam


def timed_out(records):
    """R366 RECOVERY. One same-URL retry of a timed-out or interrupted PNG."""
    keys = [(v["scene"], v["name"]) for v in records]
    require(keys == ORDER, "need exactly one full initial pass")
    todo = [key for key, v in zip(keys, records, strict=True)
            if key[1] != FILES[0] and "bytes" not in v and (
                (v["state"] in ("ReadTimeout", "ConnectTimeout") and "http" not in v)
                or (v["state"] == "ChunkedEncodingError" and v.get("http") == 200))]
    require(todo, "nothing eligible for retry")
    return todo


def fetch(root, *, remaining=False, retry_timeouts=False):
    """One serial, append-only acquisition into a new, explicitly supplied MB14 directory."""
    import requests

    root = Path(root)
    require(root.name == "MB14", "expected MB14 directory")
    locked = pinned()  # after the initial acquisition, replays must match the public manifest
    request_log = root / "access.jsonl"
    require(not (remaining and retry_timeouts), "choose one phase")
    todo = None
    if retry_timeouts:
        require(not any(p.is_symlink() or p.is_junction() for p in (root, request_log)),
                "linked log")
        records = [json.loads(line) for line in request_log.read_text("utf8").splitlines()]
        todo = timed_out(records)
        require(all(not local(root, s, f).exists() for s, f in todo), "no overwrite")
    elif remaining:
        require(not any(p.is_symlink() or p.is_junction() for p in (root, request_log)),
                "linked log")
        records = [json.loads(line) for line in request_log.read_text("utf8").splitlines()]
        require([(v["scene"], v["name"]) for v in records] == ORDER[:3]
                and all(v["state"] == "ok" for v in records), "need only complete first pair")
        verify_scene(root, SCENES[0], locked)
        require(not any((root/s).exists() for s in SCENES[1:]), "no overwrite")
    else:
        root.mkdir(parents=True, exist_ok=False)
    continuing = remaining or retry_timeouts
    count = int(continuing)
    had_error = False
    with requests.Session() as session, request_log.open("a" if continuing else "x", encoding="utf8", newline="\n") as log:
        session.headers.update({"Accept-Encoding": "identity"})
        scenes = SCENES if retry_timeouts else SCENES[1:] if remaining else SCENES[:1]
        for scene in scenes:
            cam = None
            for name in FILES:
                if todo is not None:
                    if (scene, name) not in todo:
                        continue
                    geo = checked_bytes(root, scene, FILES[0], locked)
                    cam, subset = camera_only(geo)
                    require(geo == subset, "expected sanitized geometry")
                path = local(root, scene, name)
                record = {"scene": scene, "name": name}
                if name != FILES[0] and cam is None:
                    record["state"] = "missing_geometry"
                else:
                    if count:
                        time.sleep(2.0)
                    count += 1
                    endpoint = url(scene, name)
                    record["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    try:
                        with session.get(endpoint, stream=True, timeout=(12, 90 if retry_timeouts else 35),
                                         allow_redirects=False, verify=True) as r:
                            record["http"] = r.status_code
                            raw = bounded(r, name)
                        record.update(bytes=len(raw), sha256=digest(raw))
                        if name == FILES[0]:
                            cam, saved = camera_only(raw)
                        else:
                            verify_png(raw, cam)
                            saved = raw
                        record.update(saved_bytes=len(saved), saved_sha256=digest(saved))
                        require(all(record[k] == locked[scene, name][k] for k in
                                    ("bytes", "sha256", "saved_bytes", "saved_sha256")),
                                "different from frozen source")
                        path.parent.mkdir(exist_ok=True)
                        with path.open("xb") as f:
                            f.write(saved)
                        record["state"] = "ok"
                    except Exception as exc:
                        # Record only the class (and status above), never server bodies or secrets.
                        record["state"] = type(exc).__name__
                        if name == FILES[0]:
                            cam = None
                log.write(json.dumps(record, sort_keys=True)+"\n")
                log.flush()
                print(scene, name, record["state"], record.get("http"), record.get("bytes"), flush=True)
                had_error |= record["state"] != "ok"
    return not had_error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("fetch", "verify"))
    p.add_argument("cache", type=Path)
    p.add_argument("--remaining", action="store_true", help="fetch second and third only after first")
    p.add_argument("--retry-timeouts", action="store_true", help="RECOVERY.md: once for approved transfer failures")
    args = p.parse_args()
    if args.operation == "fetch":
        if not fetch(args.cache, remaining=args.remaining, retry_timeouts=args.retry_timeouts):
            raise SystemExit("One or more files unavailable. See local access.jsonl.")
    else:
        if args.remaining or args.retry_timeouts:
            p.error("phase options only for fetch")
        pins = pinned()
        for scene in SCENES:
            print(scene, asdict(verify_scene(args.cache, scene, pins)))


if __name__ == "__main__":
    main()
