"""Read only R384, R387 and R401. No reference or candidate generation."""
import os
from pathlib import Path
import sys
import json
import hashlib
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
import psutil
proc = psutil.Process()
proc.cpu_affinity(proc.cpu_affinity()[:1])
HERE = Path(__file__).resolve().parent
PUB, BASE = HERE.parent, HERE.parents[2]
A, B = PUB/"R401", PUB/"R391"
SRC = BASE/"05_算法代码/ellipsoid_gs"
sys.path.insert(0, str(B))
from audit391 import (np, require, load, read, sha, save, digest, plain, calibration,
                      CROP, SHAPE, BAND, F, BM, CX, CY, DELTA, FB, MAN, INDEX)
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

LOCK = "6b7113314a9f753b7c815304d6bacfaa439cc09ee65012f6971cccd564c93f8c"
MANIFEST = "6263a3d56b4f9e42a585bdf4f83dc3b8f30f000ba7da32e9bf2b0bd747f7f51d"
ROLES = ("old", "row", "classic", "free", "photo", "open", "plane", "group", "pin",
         "no_anchor", "strict")
FULL = set(ROLES)-{"old", "strict"}
FILTERS = {"main": .30, "small": 1/64}
KEYS = ("xyz", "scale", "quat", "alpha", "gray", "id", "parent", "born")
GATES = ("half", "native")
EYES = ("left", "right")


def bands(role):
    return tuple(FILTERS) if role in ("pin", "group") else ("main",)


def memory():
    require(len(proc.cpu_affinity()) == 1, "one CPU")
    size = proc.memory_info()
    value = getattr(size, "peak_wset", size.rss)
    require(value < 1536*1024**2, "resident budget")
    return value


def files():
    paths = ["camera.json", "common.npz", "peaks.npz", "native.npz", "outcome.json"]
    for role in ROLES:
        paths.extend(role+"/"+f for f in ("check.json", "direct.npz", "seed.npz"))
        paths.extend(f"{role}/{b}_{e}.npz" for b in bands(role) for e in EYES)
    return paths


def lf(p):
    return hashlib.sha256(plain(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def versions():
    require(lf(A/"lock.json") == LOCK and sha(A/"manifest.json") == MANIFEST, "lock")
    src = read(A/"lock.json")["lf_sha256"]
    require(len(src) == 20, "source count")
    for name, pin in src.items():
        require(lf(BASE/name) == pin, "source "+name)
    require(sha(B/"receipt.json") == "6d1121a4e37578553aff9538d0879f33d82dac88e3b61df9f58a206b028d960c",
            "R391 public receipt")
    for name in ("audit391.py", "judge391.py", "single391.py"):
        require(sha(B/name) == read(B/"release.json")["lock"][name], "R391 "+name)
    require(sha(PUB/"R384/support.json") == INDEX and sha(PUB/"R387/manifest.json") == MAN,
            "legacy lock")
    return len(src)


def attest(root):
    nsrc = versions()
    repo = plain(root/"R401")
    m = read(A/"manifest.json")
    require(sha(repo/"manifest.json") == MANIFEST and m["freeze_sha256"] == LOCK
            and m["study"] == "R401" and set(m["files"]) == set(files()), "delivery list")
    total = 0
    for role in ROLES:
        plain(repo/role)
    for name in files():
        p = repo/name
        require(sha(p) == m["files"][name], "delivery "+name)
        total += p.stat().st_size
    record = read(repo/"outcome.json")
    require(record == read(A/"outcome.json") and record["freeze_sha256"] == LOCK
            and set(record["role"]) == set(ROLES), "public result")
    cam = read(repo/"camera.json")
    require(cam == record["input"] and cam["core"] == [1184, 34, 1696, 418]
            and cam["band_y"] == 768 and abs(cam["offset_px"]-DELTA) < 1e-10, "coordinates")
    index = read(PUB/"R384/support.json")
    legacy = read(PUB/"R387/manifest.json")
    require(sha(plain(root/"R387")/"manifest.json") == MAN
            and legacy["inputs"] == cam["input_hashes"], "shared input")
    selected = {}
    for stem, keys in (("inputs", ("gray8", "core", "rig", "origins")), ("proposals", ("code16", "D"))):
        file = plain(root/"R384")/(stem+".npz")
        require(sha(file) == legacy["inputs"][stem] == index[stem]["sha256"], "R384 "+stem)
        for key, v in load(file, keys).items():
            require(digest(v) == index[stem]["arrays"][key]["sha256"], "input "+key)
            selected[key] = v
    for name in ("native.npz", "camera.json", "nearest/providers.npz", "row/providers.npz"):
        f = root/"R387"/name
        plain(f.parent)
        require(sha(f) == legacy["files"][name], "legacy "+name)
    require(read(root/"R387/camera.json") == cam, "legacy camera")
    d, loss, prior = calibration(selected, cam["camera"], repo)
    other = load(root/"R387/native.npz")
    require(all(np.array_equal(other[k], v, equal_nan=True)
                for k, v in load(repo/"native.npz").items()), "legacy axis")
    valid = np.isfinite(d)
    require(valid.sum() == 50836 and loss.sum((1, 2)).tolist() == [196608, 724608]
            and prior.sum((1, 2)).tolist() == [50836, 47823], "original support")
    old = selected["D"]
    near, row = (load(root/"R387"/key/"providers.npz")["source"] for key in ("nearest", "row"))
    require(valid.ravel()[near].all() and valid.ravel()[row].all(), "legacy providers")
    same = old.ravel()[near] == old.ravel()[row]
    gray = selected["gray8"][0]
    high = (maximum_filter(gray, 5)-minimum_filter(gray, 5))[CROP] >= 40
    dist = distance_transform_edt(~valid)
    layers = dict(old=valid, near=dist <= 4., same=same, high=high,
                  contrast=abs(gray[CROP][:, 4:].astype(int)-gray[CROP][:, :-4]) >= 40)
    require({k: digest(v) for k, v in layers.items()} == read(B/"seal.json")["layers"], "old layers")
    require(record["domains"] == dict(O=50836, H=145772, near=int((~valid & layers["near"]).sum()),
                                      far=int((~valid & ~layers["near"]).sum())), "domains")
    check = dict(pins=nsrc, manifest=MANIFEST, freeze=LOCK, files=len(m["files"]), bytes=total,
                 native_sha256=m["files"]["native.npz"], O=int(valid.sum()), H=int((~valid).sum()),
                 layers={k: digest(v) for k, v in layers.items()})
    return check, record, selected, loss, prior, layers, dist


def job(root, mode, function):
    """Exclusive local run record. Leave the first failing gate in place."""
    require(root.name == "通用立体开发" and root.parent.name == "04_训练输出"
            and root.parent.parent.name == "local", "root")
    for path in (root, root.parent, root.parent.parent):
        plain(path)
    out = plain(root/"R402")
    if mode == "identity":
        out.mkdir()
    else:
        require(out.is_dir(), "first check identities")
    started = time.perf_counter()
    event = dict(stage=mode)
    with (out/(mode+".jsonl")).open("x", encoding="utf8", newline="\n") as log:
        def write(state):
            log.write(json.dumps(dict(**event, state=state, elapsed=round(time.perf_counter()-started, 4),
                                      peak=int(proc.memory_info().peak_wset)), sort_keys=True)+"\n")
            log.flush()
        write("start")
        try:
            function(root, out, event)
            memory()
        except BaseException as exc:
            write(type(exc).__name__)
            raise
        write("ok")
        print(mode, "OK", round(time.perf_counter()-started, 3), memory(), flush=True)


def identity(root, out, event):
    event["gate"] = "locks"
    check = attest(root)[0]
    print(check["files"], "files", check["bytes"], "bytes", check["pins"], "source pins")
    save(out/"identity.json", check)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("lock402.py ROOT")
    job(Path(sys.argv[1]), "identity", identity)
