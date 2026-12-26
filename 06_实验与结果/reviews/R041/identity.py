"""R041. Strict byte identities and geometry-only station roster, no project imports."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import zipfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_info

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE/"pins.json").read_bytes())
GEO = ["04_月球数据/next_region/"+n+".csv" for n in ("centers", "spots", "edges")]
IDS = [f"{n:03d}" for n in range(1, 437)]
NAMES = {k+".json" for k in IDS} | {"prediction.json"}
VIEWS = ["M1112885551RC", "M1112899753RC"]
METHODS = ["plane", "stereo", "prior", "gs", "inverse", "joint", "traditional",
           "p_direct", "p_gs", "p_inverse"]
DOMAINS = ["common", "fixed", "common6"]
SCHEMA = "E014.image-only.1"
AXIS = [i*.75 for i in range(-8, 9)]
N, MID, GSD = 129, 64, 1.5


def check(ok, message):
    if not ok:
        raise ValueError(message)


check(all(row["num_threads"] == 1 for row in threadpool_info()), "single CPU required")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value, n=64):
    check(type(value) is str and re.fullmatch("[0-9a-f]{%d}" % n, value), "digest format")
    return value


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def decode(raw):
    value = json.loads(raw.decode("utf-8"))
    check(encode(value) == raw, "noncanonical JSON, duplicate key or nonfinite")
    return value


def exact(value, target, label):
    check(encode(value) == encode(target), label)


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def expected_binding(position, job):
    return dict(job_sha256=job, role="evaluation", schema=SCHEMA, position=position,
                axes=["south", "east"], shape=[N, N], step_m=GSD, frame="MOON_ME_DE421",
                reference_radius_m=1737400, height_unit="m", kernel="P1-uniform-disc",
                pressure_radii_m=[3, 6], pressure_axis_m=AXIS, diameter_m=5.,
                pids=VIEWS, methods=METHODS, masks=DOMAINS)


PINSET = "6f11dab580117af1d36adf85199b1322ca676397b403b5b9aaab41e099a319aa"
PACKAGES = {"numpy", "scipy", "torch", "opencv-python", "opencv-python-headless",
            "opencv-contrib-python", "threadpoolctl"}
GATE_DIGESTS = {"summary_sha256", "prediction_sha256"}


def check_job(job, expected):
    check(type(job) is dict and sha(encode(job)) == pin(expected), "external job commitment")
    check(set(job) == {"schema", "freeze_sha256", "prediction", "assets", "environment", "gate"}
          and job["schema"] == SCHEMA, "job schema")
    pin(job["freeze_sha256"])
    check(type(job["gate"]) is dict and set(job["gate"]) == GATE_DIGESTS, "job gate fields")
    for field in GATE_DIGESTS:
        pin(job["gate"][field])
    env = job["environment"]
    check(set(env) == {"system", "machine", "python", "packages", "spiceypy", "device",
                       "threads_per_process"} and env["device"] == "cpu"
          and type(env["threads_per_process"]) is int and env["threads_per_process"] == 1
          and env["spiceypy"] == "8.4.0", "job CPU or SPICE")
    def text(value):
        return type(value) is str and bool(value.strip())
    check(all(text(env[k]) for k in ("system", "machine", "python")) and
          set(env["packages"]) == PACKAGES and all(text(v) or (k.startswith("opencv-") and v is None)
          for k, v in env["packages"].items()), "job environment")
    check(sha(encode(PINS)) == PINSET, "unregistered R041 pin set")
    check(job["prediction"] == PINS["files"] and len(job["prediction"]) == 72, "source allowlist")
    check(job["assets"] == PINS["inputs"] and len(job["assets"]) == 28, "asset pair and input allowlist")
    return dict(revision=PINS["image"], source_count=72, asset_count=28,
                prediction_sources_sha256=sha(encode(job["prediction"])),
                assets_sha256=sha(encode(job["assets"])), gate=job["gate"],
                environment=env, summary_content_checked=False, assets_opened=False)


def manifest(raw, expected, job, stations):
    check(sha(raw) == pin(expected), "external prediction commitment")
    obj = decode(raw)
    check(set(obj) == {"schema", "job", "job_sha256", "records"} and obj["schema"] == SCHEMA,
          "manifest schema")
    check(obj["job_sha256"] == pin(job), "manifest job mismatch")
    provenance = check_job(obj["job"], job)
    records = obj["records"]
    check(type(records) is list and len(records) == len(stations) > 0, "receipt count")
    for rec, station in zip(records, stations, strict=True):
        p = station["position"]
        check(set(rec) == {"site", "key", "status", "receipt_sha256"} and
              (rec["key"], rec["site"]) == (p["key"], p["site"]), "station order")
        pin(rec["receipt_sha256"])
    check(len({r["receipt_sha256"] for r in records}) == len(records), "duplicate receipt")
    return obj, provenance


def sensor(info, seen):
    check(set(info) == {"finite", "line0", "actual_line0", "strip_sha256", "zero_height"}
          and set(info["zero_height"]) == set(VIEWS), "sensor metadata")
    starts = []
    for pid, total, sig in zip(VIEWS, info["finite"], info["strip_sha256"], strict=True):
        h = info["zero_height"][pid]
        check(set(h) == {"sample", "line", "inside", "reason"} and h["inside"] is True and
              h["reason"] == "ok" and finite(h["sample"]) and
              finite(h["line"]) and 23.5 <= h["sample"] < 5023.5, "zero-height metadata")
        start = round(h["line"])-200
        check(0 <= start <= 51824 and type(total) is int and 0 <= total <= 2000000, "crop limits")
        starts.append(start)
        value = total, pin(sig)
        check(seen.setdefault((pid, start), value) == value, "same strip, conflicting identity")
    for field in ("line0", "actual_line0"):
        exact(info[field], starts, "native origins")


def specification(ok, keys):
    grid = (N, N)
    fields = {k: (grid, "<f8") for k in METHODS+["peak", "raw", "gap", "residual_init_m"]}
    fields.update(slopes=((2, N, N, 2), "<f8"), plane_offset_es=((3,), "<f8"))
    for k in METHODS[2:6]:
        fields[k+"_coverage"] = (grid, "<f4")
    flags = DOMAINS+[m+"_inside" for m in METHODS[1:]]+[m+"_"+f for m in METHODS[2:6]
                                                      for f in ("valid", "usable")]
    fields.update({f: (grid, "|b1") for f in flags})
    n = len(keys)
    table = dict(key=((n,), np.asarray(keys).dtype.str), axis_m=((17,), "<f8"),
                 disc_m=((n, 10, 17, 17), "<f8"), full=((n, 17, 17), "|b1"))
    return {"maps.npz": fields if ok else {}, "pressure.npz": table}


def array_digest(a):
    return sha(encode([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))


def unpack(raw, ledger, spec):
    check(set(ledger) == {"sha256", "arrays"} and sha(raw) == ledger["sha256"] and
          set(ledger["arrays"]) == set(spec), "NPZ identity")
    results = {}
    limit = 2_000_000 if "disc_m" in spec else 12_000_000
    check(len(raw) < limit, "archive size")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        check(sorted(archive.namelist()) == sorted(n+".npy" for n in spec), "NPZ inventory")
        check(sum(entry.file_size for entry in archive.infolist()) < limit, "expanded archive size")
        for name, (shape, dtype) in spec.items():
            part = archive.getinfo(name+".npy")
            allowed = (dtype,) if isinstance(dtype, str) else dtype
            check(0 < part.file_size <= math.prod(shape)*max(np.dtype(d).itemsize for d in allowed)+4096,
                  "NPY size")
            f = io.BytesIO(archive.read(part))
            check(np.lib.format.read_magic(f) == (1, 0), "NPY signature")
            dims, fortran, kind = np.lib.format.read_array_header_1_0(f)
            check(shape == dims and kind.str in allowed and not kind.hasobject, name+" dtype or shape")
            size = math.prod(shape)*kind.itemsize
            body = f.read()
            check(len(body) == size and (kind.str != "|b1" or max(body) <= 1), "NPY body")
            a = np.frombuffer(body, dtype=kind).reshape(shape, order="F" if fortran else "C")
            check(array_digest(a) == ledger["arrays"][name] and
                  (kind.kind != "f" or not np.isinf(a).any()), name+" bad array")
            results[name] = a
    return results
