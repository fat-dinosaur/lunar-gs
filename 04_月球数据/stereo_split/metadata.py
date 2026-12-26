"""Index only NPZ members in an audited prefix. Pure camera blocks, no pixels."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "stereo_benchmark"
sys.path.insert(0, str(PRIOR))
from inputs import Camera, ROOT, np, norm, ranges, save
from reserve import queue

CACHE = ROOT / "local/stereo_split"
BATCH = "nadir"
LIMIT = 36


def directory(name):
    size, n, h = ranges.ARCHIVES[name]
    tail = ranges.block(name, size-n, size, h, False, True)
    return ZipFile(ranges.Sparse(name, tail))


def plan():
    items = list(queue())
    encoding = "\n".join(f"{label} {','.join(map(str, ids))}" for label, ids in items).encode()
    check = json.loads((PRIOR / "queue.json").read_text(encoding="utf-8"))
    if ranges.digest(encoding) != check["sha256"] or len(items) != check["labels"]:
        raise ValueError("candidate queue differs")
    prefix, census = [], []
    for j, (label, ids) in enumerate(items, start=1):
        entry = dict(rank=j, label=label, even_ids=ids)
        if j <= 15:
            prefix.append(entry)
        if label.startswith("nadir/") and max(ids) < 599:
            census.append(entry)
    if len(census) != 100 or any(len([e for e in prefix if e["label"].startswith(s+"/")]) != 5
                                 for s in ranges.ARCHIVES):
        raise ValueError("predeclared strata differ")
    with directory(BATCH) as z:
        start, stop = interval(z, BATCH, range(600))
    return dict(queue_sha256=check["sha256"], census_interval=[start, stop], prefix=prefix, census=census)


def interval(z, name, indices):
    if not indices:
        raise ValueError("empty range")
    parts = [z.getinfo(ranges.member(name, i, "npz")) for i in indices]
    if any(x.file_size > 16384 or x.compress_size > 8192 or x.is_dir()
           or x.flag_bits & 1 or not x.filename.endswith(".npz") for x in parts):
        raise ValueError("unexpected NPZ member")
    if any(a._end_offset != b.header_offset for a, b in zip(parts, parts[1:])):
        raise ValueError("sparse request spans another member")
    for a in parts:
        # Small bounded ZIP metadata overhead. Any adjacent pixel member is excluded.
        if not 30 <= a._end_offset-a.header_offset-a.compress_size <= 256:
            raise ValueError("unexpected ZIP record length")
    return parts[0].header_offset, parts[-1]._end_offset


def decode(z, name, i):
    filename = ranges.member(name, i, "npz")
    raw = z.read(filename)  # also checks each outer CRC
    with ZipFile(BytesIO(raw)) as f:
        if sorted(f.namelist()) != ["cam2world.npy", "intrinsics.npy"] or any(
                a.file_size > 4096 for a in f.infolist()):
            raise ValueError("unexpected camera fields")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        K, T = [np.asarray(f[k], float) for k in ("intrinsics", "cam2world")]
    if (T.shape != (4, 4) or K.shape != (3, 3) or not np.isfinite(T).all()
            or not np.allclose(K, [[618.038696, 0, 256], [0, 618.038696, 256], [0, 0, 1]])
            or not np.array_equal(T[3], [0., 0., 0., 1.]) or np.linalg.det(T[:3, :3]) <= 0
            or norm((T[:3, :3].T@T[:3, :3]-np.eye(3)).ravel()) > 1e-5):
        raise ValueError("unrecognized camera")
    return Camera(K, T[:3, :3], T[:3, 3])


class Archive:
    def __init__(self, fetch=False):
        design = json.loads((HERE / "design.json").read_text(encoding="utf-8"))
        if design != plan():
            raise ValueError("design mismatch")
        self.design = design
        self.z = {s: directory(s) for s in ranges.ARCHIVES}
        self.fetch = fetch
        self.count = 0
        self.used = {}
        self.allowed = {(BATCH, tuple(range(600)))}
        for row in design["prefix"]:
            name = row["label"].split("/")[0]
            self.allowed.update((name, (i+j,)) for i in row["even_ids"] for j in (0, 1))
        pin = HERE / "intervals.json"
        self.pins = json.loads(pin.read_text(encoding="utf-8")) if pin.exists() else None

    def get(self, name, indices):
        indices = tuple(indices)
        if (name, indices) not in self.allowed:
            raise ValueError("unplanned read")
        z = self.z[name]
        start, stop = interval(z, name, indices)
        filename = f"{name}-{start}-{stop}.part"
        path = CACHE / filename
        if not path.exists():
            if not self.fetch:
                raise FileNotFoundError(filename)
            if self.count >= LIMIT:
                raise RuntimeError("request cap, keep previous intervals")
            if sum(f.stat().st_size for f in CACHE.glob("*.part"))+stop-start > 1_000_000:
                raise RuntimeError("cache cap")
            span = f"{start}-{stop-1}"
            req = Request(ranges.BASE+name+".zip?download=1",
                          headers={"Range": "bytes="+span, "Accept-Encoding": "identity"})
            print(name, span, "NPZ only", flush=True)
            time.sleep(5)
            self.count += 1
            with urlopen(req, timeout=55) as r:
                expected = f"bytes {span}/{ranges.ARCHIVES[name][0]}"
                if (r.status != 206 or r.headers.get("Content-Range") != expected
                        or r.headers.get("Content-Encoding", "identity") != "identity"):
                    raise ValueError("missing exact interval")
                b = r.read(stop-start+1)
        else:
            b = path.read_bytes()
        h = ranges.digest(b)
        if len(b) != stop-start or (self.pins is not None and self.pins.get(filename) != h):
            raise ValueError("interval integrity failure")
        z.fp.blocks[start] = b
        result = [decode(z, name, i) for i in indices]
        self.used[filename] = h
        if not path.exists():
            CACHE.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b)
        return result


if __name__ == "__main__":
    save(CACHE / "design.json", plan())
