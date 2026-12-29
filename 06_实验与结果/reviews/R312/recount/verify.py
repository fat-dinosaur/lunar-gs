"""只验 T。两个目录参数分别指向封盘预测与 POLAR T11 根。"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from recount import station, totals, require

HERE = Path(__file__).resolve().parent
RECORDS = HERE.parents[2] / "records"
sys.path.insert(0, str(HERE.parents[1] / "R278"))
import terrain278

TOPS = list(range(80, 1100, 192))
X = slice(400, 1904)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def checked(file, digest):
    with file.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, file.name)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as obj:
            yield obj


def crop(image, dtype=np.float64):
    require(image.shape == (1216, 1936), "image dimensions")
    return np.stack([image[i+16:i+80, X] for i in TOPS], dtype=dtype)


def bands(packed, key):
    a = packed[key]
    require(a.dtype == np.float64 and a.shape == (6, 64, 1936), key)
    return a


def check_site(site, pred, polar, lock, views, truth_digest):
    raw, factors = [], []
    name = site + ".npz"
    with checked(pred / name, lock["sha256"]) as pack:
        full = bands(pack, "T")
        require(np.isfinite(full).sum() == lock["finite_bands"]["T"], "finite")
        t = full[..., X].copy()
        del full
        for idx, light in enumerate(("30", "270")):
            key = f"{site}_{light}"
            filename = key + ".npz"
            with checked(polar / "run/inputs" / filename, views[key]["input_sha256"]) as src:
                factors.append(float(src["K"][0, 0]) * float(src["baseline_m"].item()))
            with checked(polar / "run/predictions" / filename, views[key]["sgbm_sha256"]) as old:
                d = crop(old["disparity_px"])
                z = crop(old["depth_m"])
                require(np.array_equal(d, bands(pack, f"d{idx}")[..., X], equal_nan=True), key)
                raw.append((d, z))
    require(factors[0] == factors[1], "inconsistent fb")
    with checked(polar / "eval" / name, truth_digest) as info:
        q = crop(info["q"], bool)
        ref_disp = crop(info["disparity_px"])
        ref_depth = crop(info["depth_m"])
    first, second = terrain278.labels(site)
    lower = crop(first == terrain278.T, bool) & crop(second == terrain278.T, bool)
    del first, second
    return station(q, lower, ref_disp, ref_depth, factors[0], t, *raw)


def run(pred, polar):
    lock = read(HERE.parent / "predictions.json")
    require(lock["tops"] == TOPS and "T" in lock["methods"], "forecast bands")
    views = read(RECORDS / "E044/predictions.json")["views"]
    ref = read(RECORDS / "E042/scores.json")
    sites = {s: check_site(s, pred, polar, lock["stations"][s], views, ref[s]["reference_sha256"])
             for s in "ABC"}
    return dict(summary=totals(sites), stations=sites)


if __name__ == "__main__":
    report = run(*map(Path, sys.argv[1:]))
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = HERE / "independent.json"
    if path.exists():
        require(path.read_text("utf-8") == output, "inconsistent replay")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(output)
    print(output)
