"""E048. Fetch only locked members, seal E042-format inputs, or verify hashes offline."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import zlib

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"

import requests

from ranges import (CACHE, CAL, DATA, NAMES, ROOT, TERRAINS, VIEWS, read,
                    require, sha, take, write)

POLAR = Path(__file__).resolve().parents[1] / "polar"
PIN = {
    "ranges.json": "85edb1c8fe7d1c7ac5559c94aeddc57d85db7c2e4155194ec2a14650fd86469b",
    "geometry.py": "22d1ac7df671ef4d2d389a267c0a5e1ac10c9ddabeaf4e15f53869a4bae7bfbd",
    "stereo.py": "f91a05cf5ee2e6f78619b802151457ec0564ae9dc5e5714dc148c989996bfdf8",
    "fetch.py": "2d9c5a6459d0aa6f8f1a642f1e54ffee9a126290d3d926abee5b9e5163ef1a71",
}
RAW = tuple("raw/" + name for name in NAMES)
PACKS = tuple(f"run/{part}/{key}.npz" for part in ("inputs", "predictions") for key in VIEWS)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(names):
    return {
        f"{t}/{name}": {"bytes": (CACHE / t / name).stat().st_size, "sha256": digest(CACHE / t / name)}
        for t in TERRAINS for name in names
    }


def compare(obj, name):
    lock = DATA / name
    if lock.is_file():
        require(obj == read(lock), "signature mismatch " + name)
    target = CACHE / name
    if target.is_file():
        require(obj == read(target), "local signature mismatch " + name)
    else:
        write(target, obj)


def inflate(packed, entry):
    decoder = zlib.decompressobj(-15)
    data = decoder.decompress(packed, entry["size"] + 1)
    require(decoder.eof and not decoder.unused_data and len(data) == entry["size"], "DEFLATE length")
    require(f"{zlib.crc32(data):08x}" == entry["crc32"], "CRC32")
    return data


def fetch():
    records = read(DATA / "ranges.json")
    old = DATA / "raw.json"
    expected = read(old) if old.exists() else {}
    with requests.Session() as session:
        for terrain in TERRAINS:
            record = records[terrain]
            folder = CACHE / terrain / "raw"
            folder.mkdir(exist_ok=True, parents=True)
            for name in NAMES:
                path = folder / name
                entry = record["entries"][name]
                if path.exists():
                    data = path.read_bytes()
                    require(len(data) == entry["size"] and f"{zlib.crc32(data):08x}" == entry["crc32"],
                            "cached member mismatch")
                else:
                    packed, _ = take(session, terrain, entry["compressed"], entry["start"], record["version"])
                    data = inflate(packed, entry)
                if expected:
                    require(sha(data) == expected[f"{terrain}/raw/{name}"]["sha256"], "member mismatch")
                if not path.exists():
                    with path.open("xb") as fp:
                        fp.write(data)
            print(terrain, "members OK", flush=True)
    compare(inventory(RAW), "raw.json")


def prepare():
    require(inventory(RAW) == read(DATA / "raw.json"), "raw inputs changed")
    sys.path.insert(0, str(POLAR))
    from geometry import rig_from_file, roi
    from stereo import gray8, predict, rectify
    import numpy as np

    # Pass ASCII paths to imread even if the Windows checkout path is non-ASCII.
    os.chdir(ROOT)
    for terrain in TERRAINS:
        folder = (CACHE / terrain).relative_to(ROOT)
        raw, run = folder / "raw", folder / "run"
        require(not run.exists(), "use a fresh run directory")
        (run / "inputs").mkdir(parents=True)
        (run / "predictions").mkdir()
        rig = rig_from_file(raw / CAL)
        fb = rig.K[0, 0] * rig.baseline_m
        for key in VIEWS:
            left, vl = rectify(rig, 0, raw / f"{key}_L.png")
            right, vr = rectify(rig, 1, raw / f"{key}_R.png")
            np.savez(run / "inputs" / f"{key}.npz", left=left, right=right, K=rig.K,
                     baseline_m=rig.baseline_m, valid_left=vl, valid_right=vr, roi=roi())
            d, z = predict(gray8(left), gray8(right), vl, vr, fb)
            np.savez(run / "predictions" / f"{key}.npz", disparity_px=d, depth_m=z)
        print(terrain, "sealed", flush=True)
    compare(inventory(PACKS), "packs.json")


def verify():
    for names, name in ((RAW, "raw.json"), (PACKS, "packs.json")):
        require(inventory(names) == read(DATA / name), "hash mismatch " + name)
    print("E048 signatures OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = {"fetch": fetch, "prepare": prepare, "verify": verify}
    parser.add_argument("task", choices=tasks)
    args = parser.parse_args()
    for name, expected in PIN.items():
        source = DATA if name.endswith(".json") else POLAR
        require(digest(source / name) == expected, "unrecognized source " + name)
    tasks[args.task]()


if __name__ == "__main__":
    main()
