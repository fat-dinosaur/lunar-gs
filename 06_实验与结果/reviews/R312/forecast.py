"""Forecast phase. Read only E042 raw S and photos covered by the E044 commitments."""
import hashlib
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np
from fusion import METHODS, combine, energy, layout, need

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
REC = EXP / "records"
TOPS = (80, 272, 464, 656, 848, 1040)
ROWS = np.concatenate([np.arange(i+16, i+80) for i in TOPS])
SHAPE = (1216, 1936)
VIEWS = REC / "E044/predictions.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(obj, fp, indent=1, sort_keys=True, allow_nan=False, ensure_ascii=False)
        fp.write("\n")


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def verified(path, digest):
    need(sha(path) == digest, "hash "+path.name)
    return np.load(path, allow_pickle=False)


def recipe():
    return {p.relative_to(EXP).as_posix(): sha(p) for p in
            (HERE/"PLAN.md", HERE/"fusion.py", HERE/"forecast.py", HERE/"test_fusion.py",
             VIEWS, EXP/"protocols/E059_同位互补.md")}


def observe(run, key):
    view = read(VIEWS)["views"][key]
    with verified(run/"predictions"/(key+".npz"), view["sgbm_sha256"]) as s:
        d = s["disparity_px"].astype(float)
    with verified(run/"inputs"/(key+".npz"), view["input_sha256"]) as f:
        photo = np.sqrt(np.stack([f["left"], f["right"]]).astype(np.float32)/4095.)
        ok = np.stack([f["valid_left"], f["valid_right"]]).astype(bool)
    need(d.shape == SHAPE and photo.shape == ok.shape == (2, *SHAPE), "extent")
    valid = np.isfinite(d)
    need(np.all(~valid | ok[0]) and np.all((d[valid] >= 64) & (d[valid] < 368))
         and not np.isinf(d).any(), "raw")
    en, win = energy(photo, ok, d, ROWS)
    return d, en, win


def station(run, s, out):
    a, e0, win0 = observe(run, s+"_30")
    b, e1, win1 = observe(run, s+"_270")
    whole, info = layout(a, b)
    data = {key: value[ROWS] for key, value in whole.items()}
    del whole
    a, b = a[ROWS], b[ROWS]
    answers = combine(a, b, e0, e1, data)
    data.update(d0=a, d1=b, win0=win0, win1=win1, e0=e0, e1=e1, **answers)
    shape = (len(TOPS), 64, SHAPE[1])
    path = out/(s+".npz")
    np.savez(path, **{k: val.reshape(shape) for k, val in data.items()})
    return {"sha256": sha(path), "topology_full_image": info,
            "finite_bands": {k: int(np.isfinite(v).sum()) for k, v in answers.items()}}


def generate(run, out):
    out.mkdir(parents=True, exist_ok=False)
    lock = dict(schema="R312.1", code=recipe(), methods=list(METHODS), tops=list(TOPS),
                numpy=np.__version__, opencv=cv.__version__, stations={})
    for s in "ABC":
        lock["stations"][s] = station(run, s, out)
        print("sealed", s, flush=True)
    need(lock["code"] == recipe(), "recipe changed")
    write(out/"predictions.json", lock)
    print(sha(out/"predictions.json"))


def check(out):
    lock = read(HERE/"predictions.json")
    need(read(out/"predictions.json") == lock and lock["code"] == recipe(), "recipe mismatch")
    need(lock["methods"] == list(METHODS) and lock["tops"] == list(TOPS), "methods mismatch")
    for s in "ABC":
        need(sha(out/(s+".npz")) == lock["stations"][s]["sha256"], "unsealed "+s)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("forecast.py E042_RUN FRESH_PRED")
    generate(*map(Path, sys.argv[1:]))
