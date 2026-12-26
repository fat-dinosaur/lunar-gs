"""E024 forward process. Only two anonymous arrays reach the estimator."""
import argparse
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZIP_STORED

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

PACKAGES = ("01_基础知识", "04_月球数据", "05_算法代码")
if __name__ == "__main__":
    code = Path(__file__).absolute().parent
    if not (sys.flags.isolated and sys.dont_write_bytecode and code.name == "code"
            and Path.cwd() == code.parent):
        raise SystemExit("use python -I -B code/predict24.py inside isolated work/")
    sys.path[:0] = [str(code), *(str(code / name) for name in PACKAGES)]

import numpy as np
from paired_batch import verify_inputs
from paired_batch.public import archive, directory, encode, inventory, read, require, sha
from model24 import METHODS, MAPS, infer, ticks, certificate

LIMIT = 128 * 1024


def put(path, data):
    """Write once. An interrupted prefix is resumable only for the same bytes."""
    directory(path.parent, new=not path.parent.exists())
    path.parent.mkdir(parents=True, exist_ok=True)
    directory(path.parent)
    tmp = path.with_name(path.name + ".part")
    if os.path.lexists(path):
        require(not os.path.lexists(tmp) and read(path, len(data)) == data, "replay differs")
        return
    prefix = read(tmp, len(data)) if os.path.lexists(tmp) else None
    require(data.startswith(prefix or b""), "partial output mismatch")
    with tmp.open("xb" if prefix is None else "ab") as stream:
        stream.write(data[len(prefix or b""):])
    require(read(tmp, len(data)) == data and not os.path.lexists(path), "failed write")
    tmp.rename(path)
    require(read(path, len(data)) == data, "publish mismatch")


def source(root):
    result = {}

    def visit(folder):
        for path in directory(folder).iterdir():
            name = path.relative_to(root).as_posix()
            if path.is_dir():
                visit(path)
            else:
                require(path.suffix == ".py", "unexpected code file")
                result[name] = sha(read(path, 1024 * 1024))

    visit(root / "code")
    return result


def job_bytes(dev, image_pin, prediction, freeze, commitment):
    require((commitment is None) if dev else re.fullmatch("[0-9a-f]{64}", commitment), "seed binding")
    return encode(dict(schema="E024.isolated.1", dev=dev, image_pin=image_pin,
                       prediction=prediction, freeze_sha256=freeze, commitment_sha256=commitment,
                       constructed_nonempty=True))


def verify(root, pin):
    directory(root)
    raw = read(root / "job.json", LIMIT)
    require(sha(raw) == pin, "wrong job pin")
    job = json.loads(raw)
    dev, frozen = job["dev"], job["freeze_sha256"]
    require(type(dev) is bool and re.fullmatch("[a-f0-9]{64}", frozen)
            and raw == job_bytes(dev, job["image_pin"], source(root), frozen, job["commitment_sha256"]), "job or code mismatch")
    keys = verify_inputs(root / "images", job["image_pin"], dev=dev)
    require({p.name for p in root.iterdir()} <= {"images", "job.json", "code", "output",
            "prediction.json", "prediction.json.part"}, "unexpected predictor inputs")
    files = {k + ".npz" for k in keys}
    if os.path.lexists(root / "output"):
        for p in directory(root / "output").iterdir():
            require(p.name.removesuffix(".part") in files and p.is_file(), "extra prediction")
            read(p, LIMIT)
            if p.name.endswith(".part"):
                require(not os.path.lexists(p.with_suffix("")), "stale partial")
    return job, json.loads(read(root / "images/manifest.json", LIMIT))


def load_data(path, pin):
    raw = read(path, LIMIT)
    require(sha(raw) == pin, "input changed")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        return f["codes"], f["initial_m"]


def pack(result):
    cert = encode(certificate(result))
    return archive(cert=np.frombuffer(cert, np.uint8), **result.maps)


def fraction(maps, name, r):
    require(set(r) == {"caps", "worst", "fraction"} and type(r["caps"]) is list, "certificate keys")
    z = ticks(maps["initial"])
    v = (ticks(maps[name])-z).reshape(33, 33)
    y, x = np.indices(v.shape)
    seen, ratios = {}, []
    for item in r["caps"]:
        require(type(item) is list and len(item) == 4 and all(type(t) is int for t in item),
                "branch layout")
        s, cx, cy, cap = item
        key = (s, cx, cy)
        require(s in (-1, 1) and cx in range(14, 19) and cy in range(14, 19)
                and key not in seen and 0 <= cap <= 13*8*256, "branch")
        seen[key] = cap
        radius = np.maximum(abs(x-cx), abs(y-cy))
        num = s*int(v[(x-cx)**2+(y-cy)**2 <= 4].sum())
        require(not v[radius >= 13].any() and (s*v >= 0).all() and 0 <= num <= cap,
                "invalid sealed motion")
        if cap:
            ratios.append((Fraction(num, cap), key))
        else:
            require(not v.any(), "motion with zero cap")
    require(ratios and list(seen) == sorted(seen), "empty or unordered support")
    value, key = min(ratios)
    require(encode(r) == encode(dict(caps=r["caps"], worst=list(key),
                                     fraction=list(value.as_integer_ratio()))), "bad minimum")
    return value, seen


def output(raw):
    with ZipFile(BytesIO(raw)) as z:
        require(len(raw) <= LIMIT and z.namelist() == sorted(k+".npy" for k in (*MAPS, "cert"))
                and all(i.compress_type == ZIP_STORED and i.file_size == i.compress_size <= LIMIT
                        for i in z.infolist()), "prediction layout")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        maps, c = {k: f[k] for k in MAPS}, f["cert"]
    for name, a in maps.items():
        ticks(a, 5 if name.startswith("zero_") else 4)
    require((maps["lower"] <= maps["upper"]).all() and (maps["zero_lower"] <= maps["zero_upper"]).all()
            and maps["soft"].tobytes() == maps["shift_fixed"].tobytes()
            and c.ndim == 1 and c.dtype == np.uint8 and archive(cert=c, **maps) == raw, "bad maps")
    meta = json.loads(c.tobytes())
    require(encode(meta) == c.tobytes() and set(meta) == {"schema", "unit", "methods", "domains",
            "linked_sha256", "zero_sha256", "n_gaps"} and meta["schema"] == "E024.cert.1"
            and meta["unit"] == 256 and set(meta["methods"]) == set(METHODS)
            and set(meta["domains"]) == {"soft", "holes", "shift"}
            and type(meta["n_gaps"]) is int and meta["n_gaps"] >= 0, "bad certificate schema")
    domains = meta["domains"]
    for d in domains.values():
        require(set(d) == {"n", "sha256"} and type(d["n"]) is int, "domain schema")
    for h in (meta["linked_sha256"], meta["zero_sha256"], *(v["sha256"] for v in domains.values())):
        require(re.fullmatch("[0-9a-f]{64}", h), "missing support digest")
    (a, orig), (b, post), (c, new) = [fraction(maps, n, meta["methods"][n]) for n in METHODS]
    require(a <= b <= c and post == new and len(orig) == domains["soft"]["n"] and
            len(new) == domains["shift"]["n"] and len(new) <= domains["holes"]["n"] <= len(orig)
            and all(k in orig and v <= orig[k] for k, v in new.items()), "non-nested")
    return maps, meta


def shard(keys, first, last):
    last = len(keys) if last is None else last
    require(type(first) == type(last) == int and 1 <= first <= last <= len(keys), "invalid range")
    return list(keys.items())[first-1:last]


def solve(root, pin, first=1, last=None):
    job, keys = verify(root, pin)
    require(not any(os.path.lexists(root / f) for f in ("prediction.json", "prediction.json.part")),
            "already sealing or sealed")
    for i, (k, digest) in enumerate(shard(keys, first, last), first):
        codes, initial = load_data(root / "images" / (k + ".npz"), digest)
        raw = pack(infer(codes, initial))
        require(sha(archive(codes=codes, initial_m=initial)) == digest, "mutated input")
        output(raw)
        put(root / "output" / (k + ".npz"), raw)
        if i % 16 == 0:
            print("saved", i, flush=True)
    require(source(root) == job["prediction"], "code changed")


def ledger(root, pin):
    job, keys = verify(root, pin)
    dest = directory(root / "output")
    inventory(dest, [k + ".npz" for k in keys])
    entries, by_input = {}, {}
    for k, digest in keys.items():
        raw = read(dest / (k + ".npz"), LIMIT)
        maps, _ = output(raw)
        _, initial = load_data(root / "images" / (k + ".npz"), digest)
        require(maps["initial"].tobytes() == initial.tobytes(), "wrong initial")
        entries[k] = sha(raw)
        previous = by_input.setdefault(digest, k)
        if previous != k:
            require(read(dest / (previous + ".npz"), LIMIT) == raw, "identical input mismatch")
    return encode(dict(schema="E024.prediction.1", job_sha256=pin, image_sha256=job["image_pin"],
                       freeze_sha256=job["freeze_sha256"], commitment_sha256=job["commitment_sha256"],
                       dev=job["dev"], predictions=entries))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("pin")
    p.add_argument("action", choices=("predict", "seal", "verify"))
    p.add_argument("--first", type=int)
    p.add_argument("--last", type=int)
    args = p.parse_args()
    root = Path.cwd()
    if args.action == "predict":
        solve(root, args.pin, 1 if args.first is None else args.first, args.last)
    else:
        require(args.first is args.last is None, "whole batch only")
        raw = ledger(root, args.pin)
        path = root / "prediction.json"
        if args.action == "seal":
            put(path, raw)
        require(read(path, LIMIT) == raw and not (root / "prediction.json.part").exists(), "bad seal")
        print("prediction", sha(raw))


if __name__ == "__main__":
    main()
