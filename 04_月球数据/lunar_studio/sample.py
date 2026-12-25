"""Read a named public StereoLunar sample from two verified HTTP ranges."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / "local/lunar_studio"
PLAN = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def part(desc, fetch):
    """Only accept the exact interval and hash. Never retry as a full download."""
    path = CACHE / desc["file"]
    first, last = desc["first"], desc["last"]
    count = last - first + 1
    if path.exists():
        if path.stat().st_size != count:
            raise ValueError(f"bad length for {path.name}")
        block = path.read_bytes()
    elif fetch:
        requested = f"{first}-{last}"
        request = Request(PLAN["archive_url"], headers={
            "Range": "bytes=" + requested, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as reply:
            expected = f'bytes {requested}/{PLAN["archive_bytes"]}'
            if reply.status != 206 or reply.headers.get("Content-Range") != expected:
                raise ValueError("server did not supply the requested byte range")
            block = reply.read(count + 1)
    else:
        raise FileNotFoundError("missing sample, first use --fetch")
    if len(block) != count or sha256(block).hexdigest() != desc["sha256"]:
        raise ValueError(f"invalid cache or transfer: {path.name}")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(block)
    return block


class PartialZip:
    """Seekable view for ZipFile. The missing 4 GB middle cannot be read."""

    def __init__(self, fetch):
        self.blocks = {d["first"]: part(d, fetch) for d in PLAN["ranges"]}
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, PLAN["archive_bytes"])[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            size = PLAN["archive_bytes"] - self.pos
        for start, block in self.blocks.items():
            i = self.pos - start
            if 0 <= i and i + size <= len(block):
                self.pos += size
                return block[i:i+size]
        raise ValueError("attempt to access uncached archive region")


@dataclass(frozen=True)
class Camera:
    K: np.ndarray
    R: np.ndarray  # camera to world
    C: np.ndarray  # position in world coordinates, m

    @classmethod
    def read(cls, raw):
        with np.load(BytesIO(raw), allow_pickle=False) as f:
            k = np.asarray(f["intrinsics"], dtype=float)
            pose = np.asarray(f["cam2world"], dtype=float)
        if k.shape != (3, 3) or pose.shape != (4, 4) or not (
                np.isfinite(k).all() and np.isfinite(pose).all()
                and k[0, 0] > 0 and k[1, 1] > 0 and k[0, 1] == k[1, 0] == 0
                and np.array_equal(k[2], [0, 0, 1])
                and np.array_equal(pose[3], [0, 0, 0, 1])):
            raise ValueError("invalid calibration")
        r = pose[:3, :3]
        if np.linalg.det(r) <= 0 or np.linalg.norm(r @ r.T - np.eye(3)) > 1e-5:
            raise ValueError("improper rotation")
        return cls(k, r, pose[:3, 3])

    def directions(self, uv, offset=0.5):
        q = (uv + offset - self.K[:2, 2]) / self.K.diagonal()[:2]
        return np.concatenate([q, np.ones_like(q[..., :1])], axis=-1) @ self.R.T

    def project(self, xyz, offset=0.5):
        cam = (xyz - self.C) @ self.R
        uv = cam[..., :2] / cam[..., 2:] * self.K.diagonal()[:2] + self.K[:2, 2]
        return uv - offset, cam


def load(fetch=False):
    """Return cameras, grayscale exposures and renderer references separately."""
    with ZipFile(PartialZip(fetch)) as z:
        def read(i, ext):
            name = f"oblique/im_{i:05d}.{ext}"
            if z.getinfo(name).file_size > 1_000_000:
                raise ValueError("unexpected member size")
            return z.read(name)  # also verifies the CRC, no path extraction

        meta, depth, photos = ([read(i, ext) for i in range(6)]
                               for ext in ("npz", "exr", "jpg"))
    for group in (meta, depth):
        if group != group[:2] * 3 or group[0] == group[1]:
            raise ValueError("expected two distinct views repeated three times")
    if len(set(photos)) != 6:
        raise ValueError("repeated image")
    cameras = tuple(Camera.read(m) for m in meta[:2])
    # The exact sample has one Y channel, pixel type 1 = HALF, 1x1 sampling.
    half_y = b"channels\0chlist\0\x13\0\0\0Y\0\x01\0\0\0"
    if not all(half_y in b[:64] for b in depth[:2]):
        raise ValueError("unexpected EXR encoding")
    # Only decode already hash-pinned bytes. Scope the OpenCV flag to this process.
    old = os.environ.get("OPENCV_IO_ENABLE_OPENEXR")
    try:
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        import cv2
        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)

        def decode(b, mode):
            data = cv2.imdecode(np.frombuffer(b, np.uint8), mode)
            if data is None or data.shape != (512, 512):
                raise ValueError("unexpected dimensions")
            return data.astype(float)

        refs = [decode(b, cv2.IMREAD_UNCHANGED) for b in depth[:2]]
        views = [np.stack([decode(b, cv2.IMREAD_GRAYSCALE) for b in photos[i::2]],
                          axis=-1) for i in (0, 1)]
    finally:
        if old is None:
            os.environ.pop("OPENCV_IO_ENABLE_OPENEXR", None)
        else:
            os.environ["OPENCV_IO_ENABLE_OPENEXR"] = old
    return cameras, views, [np.where(np.isfinite(d) & (d > 0), d, np.nan) for d in refs]
