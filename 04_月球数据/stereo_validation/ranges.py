"""Index a fixed StereoLunar v2 sample and verify its byte ranges without extracting a ZIP."""
import argparse
from collections import Counter
from hashlib import sha256
from http.client import IncompleteRead
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "local/stereo_validation"
ARCHIVES = {
    "oblique": (4192186371, 7361944, "51987b0238105e5feddf9b41546ffdc0ede3a1a8466d9c3daa8361dac11cdf21"),
    "nadir": (3732503007, 8388608, "3086390e2a7c8753126a6f8f1dfa5b49180b33cc176f1b0a45043328253d49c9"),
    "dynamic": (3493396868, 8388608, "b495e71f921b3756606b1ab760f173a5ff58a4af4e0ba4172505c3ee55a470af"),
}
BASE = "https://zenodo.org/records/21133765/files/"
MANIFEST = HERE / "ranges.json"


def digest(data):
    return sha256(data).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Sparse:
    """Only cached intervals are readable. Header offsets stay absolute for ZIP64."""

    def __init__(self, name, tail):
        self.size = ARCHIVES[name][0]
        self.blocks = {self.size-len(tail): tail}
        self.pos = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, n, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + n
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        for off, b in self.blocks.items():
            i = self.pos - off
            if 0 <= i and i+n <= len(b):
                self.pos += n
                return b[i:i+n]
        raise ValueError("uncached bytes")


def block(name, start, stop, expected, fetch, tail=False):
    path = CACHE / (f"{name}.idx" if tail else f"{name}-{start}-{stop}.part")
    if not path.exists():
        if not fetch:
            raise FileNotFoundError("Missing local input. See README for --fetch.")
        length = stop-start
        if not 0 <= start < stop <= ARCHIVES[name][0] or length > 9_000_000:
            raise ValueError("range out of bounds")
        url = BASE + name + ".zip?download=1"
        interval = f"{start}-{stop-1}"
        req = Request(url, headers={"Range": "bytes="+interval, "Accept-Encoding": "identity"})
        for attempt in range(2):
            print(name, interval, "attempt", attempt+1, flush=True)
            time.sleep(8 if attempt else 2.5)
            try:
                with urlopen(req, timeout=60) as r:
                    target = f"bytes {interval}/{ARCHIVES[name][0]}"
                    if r.status != 206 or r.headers.get("Content-Range") != target:
                        raise ValueError("missing exact HTTP range")
                    data = r.read(length+1)
                    if len(data) != length:
                        raise IncompleteRead(b"", length)
                break
            except HTTPError as e:
                if e.code < 500 or attempt:
                    raise
            except (URLError, ConnectionError, TimeoutError, IncompleteRead):
                if attempt:
                    raise
        if expected and digest(data) != expected:
            raise ValueError("transfer hash mismatch")
        CACHE.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    raw = path.read_bytes()
    if len(raw) != stop-start or (expected and digest(raw) != expected):
        raise ValueError("cache mismatch")
    return raw


def member(name, idx, ext):
    return f"{name}/im_{idx:05d}.{ext}"


def overview(name, z):
    files = z.infolist()
    nums = sorted(int(m[1]) for a in files
                  if (m := re.fullmatch(name+r"/im_(\d{5})\.npz", a.filename)))
    if nums != list(range(len(nums))) or len(nums) % 2:
        raise ValueError("unexpected indices")
    for i in nums:
        z.getinfo(member(name, i, "jpg"))

    def key(i):
        return tuple(z.getinfo(member(name, j, ext)).CRC
                     for j in (i, i+1) for ext in ("npz", "exr"))

    groups = {}
    for i in nums[::2]:
        groups.setdefault(key(i), []).append(i)
    counts = Counter(len(v) for v in groups.values())
    ids = [v[0] for v in groups.values() if name != "oblique" or min(v) >= 6]
    end = {a.header_offset: b.header_offset for a, b in zip(files, files[1:])}
    spans = []
    for j in range(9):
        k = (2*j+1)*len(ids)//18
        picked = ids[k:k+2]
        offsets = [z.getinfo(member(name, i+s, ext)).header_offset
                   for i in picked for s in (0, 1) for ext in ("npz", "exr")]
        spans.append(dict(even_ids=picked, start=min(offsets), stop=end[max(offsets)]))
    return dict(views=len(nums), pairs=len(nums)//2, crc_keys=len(groups),
                multiplicity={str(k): v for k, v in sorted(counts.items())},
                selected=spans)


def read(fetch=False, enroll=False):
    """The published range manifest is required after initial sampling."""
    pin = {} if enroll else json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not enroll and set(pin) != set(ARCHIVES):
        raise ValueError("archive set mismatch")
    tables = {}
    packs = {}
    for name, (size, n, h) in ARCHIVES.items():
        tail = block(name, size-n, size, h, fetch, True)
        view = Sparse(name, tail)
        z = ZipFile(view)
        packs[name] = (view, z)
        tables[name] = overview(name, z)
    total = sum(a["stop"] - a["start"] for t in tables.values() for a in t["selected"])
    total += sum(a[1] for a in ARCHIVES.values())
    if total > 140_000_000:
        raise ValueError("download budget exceeded")
    print("Logical bytes incl. catalogs:", total, flush=True)
    for j in range(9):
        for name in ARCHIVES:
            view, z = packs[name]
            a = tables[name]["selected"][j]
            start, stop = a["start"], a["stop"]
            expected = None if enroll else pin[name]["selected"][j]["sha256"]
            data = block(name, start, stop, expected, fetch)
            a["sha256"] = digest(data)
            view.blocks[start] = data
            for i in a["even_ids"]:
                for s in (0, 1):
                    for ext in ("npz", "exr"):
                        info = z.getinfo(member(name, i+s, ext))
                        if info.file_size > (16_384 if ext == "npz" else 1_500_000):
                            raise ValueError("excessive member size")
                        z.read(info)  # central-directory CRC
    if not enroll and tables != pin:
        raise ValueError("sample selection mismatch")
    return tables, packs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--enroll", action="store_true", help="first collection only, writes local/ranges.json")
    args = p.parse_args()
    result, _ = read(args.fetch, args.enroll)
    if args.enroll:
        save(CACHE.parent / "ranges.json", result)
    print("OK")
