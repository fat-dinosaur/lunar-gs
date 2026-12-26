"""E019 forward process. Only two anonymous arrays reach the estimator."""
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
        raise SystemExit("use python -I -B code/predict19.py inside isolated work/")
    sys.path[:0] = [str(code / name) for name in PACKAGES]

import numpy as np
from paired_batch import verify_inputs
from paired_batch.public import archive, directory, encode, inventory, read, require, sha
from shape_continuum import estimate as continuous
from shape_evidence import estimate as discrete
from shape_evidence.outer import outer
from shape_evidence.support import INNER, RING, ticks

METHODS = ("soft", "trend", "direct1", "registered")
MAPS = ("initial", "lower", "upper", *METHODS)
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


def job_bytes(dev, image_pin, prediction, freeze):
    return encode(dict(schema="E019.isolated.1", dev=dev, image_pin=image_pin,
                       prediction=prediction, freeze_sha256=freeze, constructed_nonempty=True))


def verify(root, pin):
    directory(root)
    raw = read(root / "job.json", LIMIT)
    require(sha(raw) == pin, "wrong job pin")
    job = json.loads(raw)
    dev, frozen = job["dev"], job["freeze_sha256"]
    require(type(dev) is bool and re.fullmatch("[a-f0-9]{64}", frozen)
            and raw == job_bytes(dev, job["image_pin"], source(root), frozen), "job or code mismatch")
    keys = verify_inputs(root / "images", job["image_pin"], dev=dev)
    require({p.name for p in root.iterdir()} <= {"images", "job.json", "code", "output",
            "prediction.json", "prediction.json.part"}, "unexpected predictor inputs")
    files = {k + ".npz" for k in keys}
    if os.path.lexists(root / "output"):
        for p in directory(root / "output").iterdir():
            require(p.name.removesuffix(".part") in files, "extra prediction")
    return job, json.loads(read(root / "images/manifest.json", LIMIT))


def load_data(path, pin):
    raw = read(path, LIMIT)
    require(sha(raw) == pin, "input changed")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        return f["codes"], f["initial_m"]


def infer(codes, initial):
    """One common tight hull, no interval holes. No batch index or labels."""
    lo, hi = outer(codes).envelope_m()
    records = {m: continuous(initial, lo, hi, family=m) for m in ("soft", "trend")}
    records["direct1"] = discrete(initial, lo, hi, family="box")
    records["registered"] = discrete(initial, lo, hi, family="registered")
    return lo, hi, records


def explain(record):
    s = record.support
    f = record.guaranteed_fraction
    require(record.certified_optimum and (f is None or 0 <= f <= 1), "invalid certificate")
    return dict(family=record.family, signs=record.signs, centers_xy=record.centers_xy,
                halves=record.halves, candidates=record.candidates,
                caps=[[sign, k, cap] for (sign, k), cap in sorted(s.branches.items())],
                fraction=None if f is None else [f.numerator, f.denominator],
                mask_sha256=None if s.mask is None else sha(archive(mask=s.mask)),
                support_sha256=sha(archive(low=s.low, high=s.high, dl=s.dl, dh=s.dh)))


def pack(initial, lo, hi, records):
    cert = encode({m: explain(records[m]) for m in METHODS})
    return archive(initial=initial, lower=lo, upper=hi, cert=np.frombuffer(cert, np.uint8),
                   **{m: records[m].height_m for m in METHODS})


def check_ratio(initial, estimate, record):
    """Reject a false fraction at sealing, without the true center or any label."""
    caps = record["caps"]
    v = ticks(estimate)-ticks(initial)
    seen, ratios = set(), []
    for sign, k, cap in caps:
        require(all(type(x) is int for x in (sign, k, cap)) and sign in (-1, 1)
                and 0 <= k < len(INNER) and (sign, k) not in seen, "invalid branch")
        seen.add((sign, k))
        num = sign*int(v[INNER[k]].sum())
        require(not v[RING[k]].any() and 0 <= num <= cap, "invalid sealed motion")
        if cap:
            ratios.append(Fraction(num, cap))
    require(ratios and min(ratios) == Fraction(*record["fraction"]), "incorrect sealed ratio")


def output(raw):
    with ZipFile(BytesIO(raw)) as z:
        require(len(raw) <= LIMIT and z.namelist() == sorted(k+".npy" for k in (*MAPS, "cert"))
                and all(i.compress_type == ZIP_STORED and i.file_size == i.compress_size <= LIMIT
                        for i in z.infolist()), "prediction layout")
    with np.load(BytesIO(raw), allow_pickle=False) as f:
        maps, c = {k: f[k] for k in MAPS}, f["cert"]
    for a in maps.values():
        ticks(a)
    require((maps["lower"] <= maps["upper"]).all() and c.ndim == 1 and c.dtype == np.uint8
            and archive(cert=c, **maps) == raw, "noncanonical output")
    cert = json.loads(c.tobytes())
    require(set(cert) == set(METHODS) and encode(cert) == c.tobytes(), "certificate layout")
    for m in METHODS:
        r = cert[m]
        require(r["family"] == ("box" if m == "direct1" else m), "wrong method")
        pair = r["fraction"]
        if m == "direct1":
            require(pair is None and not r["caps"], "box has no center certificate")
        else:
            require(r["caps"] and type(pair) is list and len(pair) == 2
                    and all(type(x) is int for x in pair) and 0 <= pair[0] <= pair[1]
                    and pair[1] > 0 and Fraction(*pair).as_integer_ratio() == tuple(pair),
                    "invalid certificate ratio")
            check_ratio(maps["initial"], maps[m], r)
    return maps, cert


def solve(root, pin):
    job, keys = verify(root, pin)
    require(not any(os.path.lexists(root / f) for f in ("prediction.json", "prediction.json.part")),
            "already sealing or sealed")
    for i, (k, digest) in enumerate(keys.items(), start=1):
        codes, initial = load_data(root / "images" / (k + ".npz"), digest)
        raw = pack(initial, *infer(codes, initial))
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
        require(by_input.setdefault(digest, entries[k]) == entries[k], "identical input mismatch")
    return encode(dict(schema="E019.prediction.1", job_sha256=pin, image_sha256=job["image_pin"],
                       freeze_sha256=job["freeze_sha256"], dev=job["dev"], predictions=entries))


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("pin")
    p.add_argument("action", choices=("predict", "seal", "verify"))
    args = p.parse_args()
    root = Path.cwd()
    if args.action == "predict":
        solve(root, args.pin)
    else:
        raw = ledger(root, args.pin)
        path = root / "prediction.json"
        if args.action == "seal":
            put(path, raw)
        require(read(path, LIMIT) == raw and not (root / "prediction.json.part").exists(), "bad seal")
        print("prediction", sha(raw))


if __name__ == "__main__":
    main()
