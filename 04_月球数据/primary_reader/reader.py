"""Native NAC CDR windows. Never opens a network connection by itself."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat

import numpy as np

from .spec import (ARRAY_OFFSET, CAMERA, FILE_BYTES, IMAGING, INTERIOR, LINES,
                   LINE_BYTES, SAMPLES, SCALE, VALID_MIN, require, scene)

MAX_PACKED_BYTES = 16 * 1024**2


def _integer(value):
    require(isinstance(value, (int, np.integer)) and not isinstance(value, bool),
            "integer index required")
    return int(value)


@dataclass(frozen=True)
class Window:
    """Half-open, zero-based native line and sample limits, in array order."""
    line0: int
    line1: int
    sample0: int = 0
    sample1: int = SAMPLES

    def __post_init__(self):
        for field in ("line0", "line1", "sample0", "sample1"):
            object.__setattr__(self, field, _integer(getattr(self, field)))
        require(0 <= self.line0 < self.line1 <= LINES, "line bounds")
        require(0 <= self.sample0 < self.sample1 <= SAMPLES, "sample bounds")
        require(self.nbytes <= MAX_PACKED_BYTES, "split into smaller windows")

    @property
    def shape(self):
        return self.line1 - self.line0, self.sample1 - self.sample0

    @property
    def nbytes(self):
        h, w = self.shape
        return h * w * 2

    def native(self, row, col):
        """Patch (row, col) -> camera (sample, line), no mirror or half-pixel shift."""
        r, c = np.broadcast_arrays(np.asarray(row, dtype=float), np.asarray(col, dtype=float))
        h, w = self.shape
        require(np.all((r >= 0) & (r <= h-1) & (c >= 0) & (c <= w-1)), "outside window centres")
        return self.sample0 + c, self.line0 + r

    def spans(self):
        """Disjoint [start, stop) byte intervals. No silent reads between narrow rows."""
        offset = ARRAY_OFFSET + self.line0 * LINE_BYTES + self.sample0 * 2
        if self.shape[1] == SAMPLES:
            yield offset, offset + self.nbytes
        else:
            for row in range(self.shape[0]):
                pos = offset + row * LINE_BYTES
                yield pos, pos + 2 * self.shape[1]


@dataclass(frozen=True, eq=False)
class Block:
    pid: str
    window: Window
    raw: np.ndarray              # signed DN including every exceptional value
    valid: np.ndarray            # code_valid & INTERIOR
    signal: np.ndarray           # calibrated dimensionless I/F, NaN outside valid
    packed_sha256: str           # tight row-major byte concatenation, not file MD5

    @property
    def code_valid(self):
        return self.raw >= VALID_MIN

    def _columns(self, span):
        samples = np.arange(self.window.sample0, self.window.sample1)
        return np.broadcast_to((samples >= span[0]) & (samples < span[1]), self.raw.shape)

    @property
    def camera(self):
        return self._columns(CAMERA)

    @property
    def imaging(self):
        return self._columns(IMAGING)

    @property
    def interior(self):
        return self._columns(INTERIOR)


def _check_window(window):
    require(type(window) is Window, "expected a native Window")


def _decode(pid, window, payload, expected_sha256):
    require(type(payload) is bytes and len(payload) == window.nbytes, "packed byte count")
    digest = sha256(payload).hexdigest()
    if expected_sha256 is not None:
        require(digest == expected_sha256, "packed window digest")
    raw = np.frombuffer(payload, dtype="<i2").reshape(window.shape)
    valid = raw >= VALID_MIN
    cols = np.arange(window.sample0, window.sample1)
    valid &= (cols >= INTERIOR[0]) & (cols < INTERIOR[1])
    signal = np.multiply(raw, SCALE, dtype=np.float64)
    signal[~valid] = np.nan
    valid.flags.writeable = signal.flags.writeable = False
    return Block(pid, window, raw, valid, signal, digest)


def _read(spec, window, take, expected_sha256):
    header = take(0, ARRAY_OFFSET)
    require(type(header) is bytes and len(header) == ARRAY_OFFSET and
            sha256(header).hexdigest() == spec.header_sha256, "attached label identity")

    def parts():
        for start, stop in window.spans():
            require(ARRAY_OFFSET <= start < stop <= FILE_BYTES, "range bounds")
            part = take(start, stop)
            require(type(part) is bytes and len(part) == stop-start, "short or long read")
            yield part
    return _decode(spec.pid, window, b"".join(parts()), expected_sha256)


def _stamp(handle):
    s = os.fstat(handle.fileno())
    require(stat.S_ISREG(s.st_mode) and s.st_size == FILE_BYTES, "not a complete regular CDR")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def read_local(path, pid, window, *, expected_sha256=None):
    """Read exactly the pinned attached header and requested bytes of a supplied local file."""
    spec = scene(pid)
    _check_window(window)
    path = Path(path)
    require(path.name == pid + ".IMG", "file name and PID differ")
    with path.open("rb", buffering=0) as handle:
        before = _stamp(handle)

        def take(start, stop):
            require(handle.seek(start) == start, "seek mismatch")
            return handle.read(stop-start)

        block = _read(spec, window, take, expected_sha256)
        require(_stamp(handle) == before, "file changed during read")
    return block


@dataclass(frozen=True)
class Request:
    """What a future authorised streaming transport must send. stop is exclusive."""
    url: str
    start: int
    stop: int

    @property
    def headers(self):
        return {"Range": f"bytes={self.start}-{self.stop-1}", "Accept-Encoding": "identity"}


def plan(pid, window):
    """Dry-run sequence including one attached label. Never requests a URL."""
    spec = scene(pid)
    _check_window(window)
    yield Request(spec.img_url, 0, ARRAY_OFFSET)
    for start, stop in window.spans():
        yield Request(spec.img_url, start, stop)


def read_ranges(pid, window, open_range, *, expected_sha256=None):
    """Inject a streamed, no-redirect response context manager. No network default.

    open_range(Request) must not prefetch bodies. A response has requests-style
    status_code, url, history, headers and raw.read(n, decode_content=False).
    """
    spec = scene(pid)
    _check_window(window)
    validators = None

    def take(start, stop):
        nonlocal validators
        req = Request(spec.img_url, start, stop)
        with open_range(req) as resp:
            require(resp.status_code == 206 and resp.url == req.url and not resp.history,
                    "require exact URL, no redirects, status 206")
            h = {k.lower(): v for k, v in resp.headers.items()}
            require(len(h) == len(resp.headers) and
                    h.get("content-range") == f"bytes {start}-{stop-1}/{FILE_BYTES}" and
                    h.get("content-length") == str(stop-start) and
                    h.get("content-encoding", "identity").lower() == "identity" and
                    "transfer-encoding" not in h and
                    not h.get("content-type", "").lower().startswith("multipart/"),
                    "inexact or encoded range")
            identity = h.get("etag"), h.get("last-modified")
            require(validators is None or validators == identity, "response version changed")
            validators = identity
            return resp.raw.read(stop-start, decode_content=False)

    return _read(spec, window, take, expected_sha256)
