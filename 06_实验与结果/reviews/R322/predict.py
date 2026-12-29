"""R322 只运行影像侧。--seal 只用一次，缺省重算比对，--check 只验签。"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import io
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = HERE.parents[1] / "records"
CACHE = ROOT / "local/r322"
IMAGE = ROOT.parent / "dec29-polar/local/polar/run"
LAB = ROOT.parent / "dec29-lab/local"
SEAL = HERE / "seal.json"
SOURCES = ("PLAN.md", "build.ps1", "profile.cpp", "predict.py", "check.py", "direct.py")
TOPS = tuple(range(80, 1041, 192))
LIGHT = ("30", "270")
ARMS = ("E", "U", "G")


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def locked(path, key):
    require(sha(path) == key, "hash " + path.name)
    return np.load(path, allow_pickle=False)


def indices():
    return {n: read(REC / f"E0{n}/predictions.json") for n in (42, 59, 60)}


def config():
    return dict(source={k: digest(HERE / k) for k in SOURCES},
                upstream={f"E0{n}": digest(REC / f"E0{n}/predictions.json") for n in (42, 59, 60)},
                numpy=np.__version__, arms=list(ARMS), tops=list(TOPS))


def images(site, index):
    shape = (2, 1216, 1936)
    left, right = (np.empty(shape) for _ in range(2))
    vl, vr = (np.empty(shape, np.uint8) for _ in range(2))
    for i, light in enumerate(LIGHT):
        key = site + "_" + light
        with locked(IMAGE / f"inputs/{key}.npz", index[42]["views"][key]["input_sha256"]) as src:
            for field, im, ok in (("left", left, vl), ("right", right, vr)):
                a = src[field]
                require(a.dtype.kind in "ui" and 0 <= a.min() <= a.max() <= 4095 and
                        a.shape == shape[1:], "12 bit")
                im[i] = np.sqrt(a.astype(float)/4095.)
                ok[i] = src["valid_" + field].astype(bool)
    return left, right, vl, vr


def old(index, n, site, top):
    name = f"{site}_{top}.npz"
    return locked(LAB / f"e{n}/run" / name, index[n]["stations"][site]["files"][name])


def anchor(index, site, top):
    with old(index, 59, site, top) as f:
        d = np.fmax(f["d0"], f["d1"]).astype(float)
    with old(index, 60, site, top) as f:
        require(d.shape == (64, 1936) and np.array_equal(d, f["N0"], equal_nan=True), "N0")
    return d


def engine():
    b = CACHE / "bin"
    require((b/"built.txt").read_text().strip().lower() == sha(HERE/"profile.cpp"), "rebuild")
    dll = ct.CDLL(str(b/"profile.dll"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C", "ALIGNED"))
    ui = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C", "ALIGNED"))
    dll.fit.argtypes = [ct.c_int]*4 + [ptr, ptr, ui, ui, ptr, ptr, ui]
    dll.fit.restype = None
    dll.probe.argtypes = [ct.c_int]*4 + [ct.c_double, ptr, ptr, ui, ptr, ptr]
    dll.probe.restype = ct.c_int
    return dll


def refine(dll, images4, d, y0):
    """输入两灯左右图和有效矩形 [2,H,W]，d 是从 y0 开始的 NaN 可缺条带。"""
    left, right, vl, vr = images4
    lights, h, w = left.shape
    require(lights == 2 and h*w < 2**29 and all(v.shape == left.shape for v in images4), "image")
    require(d.ndim == 2 and d.shape[1] == w and type(y0) is int and
            0 <= y0 <= h-d.shape[0] and not np.isinf(d).any(), "band")
    pred = np.empty((3, *d.shape))
    info = np.empty((4, *d.shape), np.uint8)
    dll.fit(w, h, y0, d.shape[0], left, right, vl, vr, d, pred, info)
    live = np.isfinite(d)
    require((np.isfinite(pred) == live).all() and (abs(pred[:, live]-d[live]) <= .8+1e-12).all(),
            "budget or support")
    use = live & (info[0] != 3)
    require((pred[:, use] == pred[0, use]).all() and
            not np.any(info[1:] & 32), "single lamp or solver")
    return dict(zip(ARMS, pred, strict=True), info=info)


def verify():
    lock = read(SEAL)
    require(config() == lock["config"], "source change")
    for s in "ABC":
        for t in TOPS:
            name = f"{s}_{t}.npz"
            require(sha(CACHE / name) == lock["files"][name]["sha256"], name)
    return lock


def run(seal=False):
    dll, index = engine(), indices()
    data = dict(config=config(), files={})
    if seal:
        require(not SEAL.exists() and not list(CACHE.glob("*.npz")), "need fresh directory")
    else:
        prev = read(SEAL)
        require(prev["config"] == data["config"], "source change")
    start = time.perf_counter()
    for site in "ABC":
        imgs = images(site, index)
        for top in TOPS:
            d = anchor(index, site, top)
            name = f"{site}_{top}.npz"
            t0 = time.perf_counter()
            pred = refine(dll, imgs, d, top+16)
            sec = time.perf_counter()-t0
            path = CACHE / name
            buf = io.BytesIO()
            np.savez(buf, **pred)
            meta = dict(sha256=hashlib.sha256(buf.getbuffer()).hexdigest(), n=int(np.isfinite(d).sum()),
                        lamps=np.bincount(pred["info"][0][np.isfinite(d)], minlength=4).tolist())
            data["files"][name] = meta
            if not seal:
                require(prev["files"][name] == meta, "prediction drift "+name)
            if not path.exists():
                with path.open("xb") as f:
                    f.write(buf.getbuffer())
            require(sha(path) == meta["sha256"], "cache differs "+name)
            print(name, meta["n"], meta["lamps"], f"{sec:.3f}s", flush=True)
        del imgs
    if seal:
        SEAL.write_text(json.dumps(data, indent=1)+"\n", encoding="utf-8", newline="\n")
    require(verify() == data, "seal")
    print("verified", round(time.perf_counter()-start, 3), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seal", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print("sealed files", len(verify()["files"]))
    else:
        run(args.seal)
