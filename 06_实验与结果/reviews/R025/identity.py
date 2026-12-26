"""R025. Strict byte identities and geometry-only station roster, no project imports."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import zipfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from threadpoolctl import threadpool_info

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE/"pins.json").read_bytes())
SITE = "04_月球数据/lunokhod_sites/"
GEO = [SITE+n+".csv" for n in ("centers", "points", "edges")]+["04_月球数据/lunokhod_orbit/station_windows.csv"]
RUN = "local/external/E008/image_run"
PUBLIC = "06_实验与结果/replication/E008_predictions"
PROTOCOL = "06_实验与结果/protocols/E008.json"
NOTES = "05_算法代码/double_right_image/PROTOCOL.md"
IDS = [f"{n:03d}" for n in range(1, 220)]
NAMES = {k+".json" for k in IDS} | {"prediction.json"}
VIEWS = ["M1113965174RC", "M1113986482RC"]
METHODS = ["plane", "stereo", "prior", "gs", "inverse", "joint"]
DOMAINS = ["common", "fixed"]
SCHEMA = "E008.image-only.1"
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


def run_git(root, *args):
    return subprocess.check_output(["git", "--no-replace-objects", "--no-lazy-fetch", *args], cwd=root)


def roster(root, revision):
    """Read only four hash-pinned public CSV objects. No files from the working tree."""
    hashes = {}
    def rows(name):
        check(name in GEO, "forbidden geometry")
        raw = run_git(root, "cat-file", "blob", pin(revision, 40)+":"+name).replace(b"\r\n", b"\n")
        hashes[name] = sha(raw)
        check(hashes[name] == PINS["sources"][name], "public geometry changed")
        return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))

    stations, seen, orbits = {}, set(), set()
    for no, r in zip(IDS, rows(GEO[0]), strict=True):
        site, orbit = r["site"], int(r["orbit"])
        check(site not in stations, "duplicate station")
        keys = r["point_keys"].split("|")
        check(len(keys) == len(set(keys)) == int(r["point_count"]), "declared beams")
        pos = dict(key=no, site=site, orbit=orbit, frames=int(r["frames"]), lon_E=float(r["lon_e_deg"]),
                   lat_N=float(r["lat_n_deg"]), point_keys=keys, same_edges=int(r["same_edges"]))
        stations[site] = dict(position=pos, beams={}, edges=[])
        orbits.add(orbit)
    for r in rows(GEO[1]):
        s = stations[r["site"]]
        pos, k = s["position"], r["key"]
        rec, index = int(r["record"]), int(r["spot"])
        check(k not in seen and k in pos["point_keys"] and k == f"{pos['orbit']}/{rec}/{index}"
              and pos["orbit"] == int(r["orbit"]) and min(rec, index) > 0, "beam identity")
        seen.add(k)
        lon, lat = float(r["lon_e_deg"]), float(r["lat_n_deg"])
        east = math.radians((lon-pos["lon_E"]+180) % 360-180)*1737400*math.cos(math.radians(pos["lat_N"]))
        south = math.radians(pos["lat_N"]-lat)*1737400
        # The CSV records a spherical log, the receipts use a local equirectangular chart.
        a, b, u = map(math.radians, (lat, pos["lat_N"], lon-pos["lon_E"]))
        x = math.cos(a)*math.sin(u)
        y = math.sin(b)*math.cos(a)*math.cos(u)-math.cos(b)*math.sin(a)
        scale = math.hypot(x, y)
        factor = 1737400*(math.asin(scale)/scale if scale else 1.)
        check(abs(x*factor-float(r["east_m"])) < 2e-6 and abs(y*factor-float(r["south_m"])) < 2e-6 and
              max(abs(east), abs(south))+8.500001 < 96, "station grid")
        s["beams"][k] = dict(key=k, record=rec, spot=index, lon_E=lon, lat_N=lat, es_m=[east, south])
    for r in rows(GEO[2]):
        if r["kind"] != "same":
            continue
        s = stations[r["site"]]
        a, b = [s["beams"][r["key_"+k]] for k in "ab"]
        length = math.dist(a["es_m"], b["es_m"])
        inv = int(r["inv_weight"])
        check(a["record"] == b["record"] and a["spot"] < b["spot"] and int(r["delta_record"]) == 0
              and 20 <= length <= 100 and inv > 0 and abs(inv*float(r["weight"])-1) < 1e-10,
              "same-frame pair")
        s["edges"].append(dict(key_a=a["key"], key_b=b["key"], bin15=int(r["bin15"]),
                               inv_weight=inv, baseline_m=length))
    for r in rows(GEO[3]):
        s = stations[r["site"]]
        p = s["position"]
        check("h0" not in s and p["orbit"] == int(r["orbit"]) and
              (p["lon_E"], p["lat_N"]) == (float(r["lon_e_deg"]), float(r["lat_n_deg"])) and
              r["zero_visible"] == r["stable_64"] == "1", "h0 station")
        s["h0"] = [(float(r["s"+i]), float(r["l"+i])) for i in "12"]
        s["bounds"] = json.loads(r["windows_64_m"])
    frames, edges = 0, 0
    for s in stations.values():
        p, b, pairs = s["position"], s["beams"], s["edges"]
        pairs.sort(key=lambda e: b[e["key_a"]]["record"])
        check("h0" in s and set(b) == set(p["point_keys"]) and
              {q for e in pairs for q in (e["key_a"], e["key_b"])} == set(b) and
              len({q["record"] for q in b.values()}) == p["frames"] and
              len({(e["key_a"], e["key_b"]) for e in pairs}) == len(pairs) == p["same_edges"],
              "incomplete local roster")
        frames += p["frames"]
        edges += len(pairs)
    check((len(stations), len(orbits), frames, len(seen), edges) == (219, 8, 612, 1266, 696), "roster")
    return list(stations.values()), hashes


def expected_binding(position, job):
    return dict(job_sha256=job, role="evaluation", schema=SCHEMA, position=position,
                axes=["south", "east"], shape=[N, N], step_m=GSD, frame="MOON_ME_DE421",
                reference_radius_m=1737400, height_unit="m", kernel="P1-uniform-disc",
                pressure_radii_m=[3, 6], pressure_axis_m=AXIS, diameter_m=5.,
                pids=VIEWS, methods=METHODS, masks=DOMAINS)


def check_job(job):
    check(set(job) == {"schema", "freeze_sha256", "prediction", "assets", "gate", "environment"}
          and job["schema"] == SCHEMA, "job")
    pin(job["freeze_sha256"])
    check(set(job["gate"]) == {"summary_sha256", "prediction_sha256"}, "gate keys")
    env = job["environment"]
    check(set(env) == {"system", "machine", "python", "packages", "spiceypy", "device", "threads_per_process"}
          and env["device"] == "cpu" and type(env["threads_per_process"]) is int
          and env["threads_per_process"] == 1 and env["spiceypy"] == "8.4.0", "environment")
    check(set(env["packages"]) == {"numpy", "scipy", "torch", "threadpoolctl", "opencv-python",
          "opencv-python-headless", "opencv-contrib-python"} and
          all(type(env["packages"][k]) is str for k in ("numpy", "scipy", "torch", "threadpoolctl")),
          "runtime packages")
    src, assets = job["prediction"], job["assets"]
    for val in [*job["gate"].values(), *src.values(), *assets.values()]:
        pin(val)
    check(set(src) == set(PINS["sources"]) | {PROTOCOL, NOTES} and
          all(src[k] == v for k, v in PINS["sources"].items()), "prediction sources changed")
    known = PINS["spice"] | PINS["orbit"]
    check(set(assets) == set(known) | {"local/lunokhod_images/"+p+".IMG" for p in VIEWS}
          and all(assets[k] == v for k, v in known.items()), "asset declarations")
    return sha(encode(job))


def manifest(raw, expected, stations):
    check(sha(raw) == pin(expected), "external commitment")
    obj = decode(raw)
    check(set(obj) == {"schema", "job", "job_sha256", "records"} and obj["schema"] == SCHEMA, "manifest")
    check(check_job(obj["job"]) == obj["job_sha256"], "job commitment")
    records = obj["records"]
    check(type(records) is list and len(records) == len(stations) == len(IDS), "219 receipts required")
    for rec, station in zip(records, stations, strict=True):
        p = station["position"]
        check(set(rec) == {"site", "key", "status", "receipt_sha256"} and
              (rec["key"], rec["site"]) == (p["key"], p["site"]), "station order")
        pin(rec["receipt_sha256"])
    check(len({r["receipt_sha256"] for r in records}) == len(records), "duplicate receipt")
    return obj


def sensor(info, station, seen):
    check(set(info) == {"finite", "line0", "actual_line0", "strip_sha256", "zero_height"}
          and set(info["zero_height"]) == set(VIEWS), "sensor metadata")
    starts = [round(q[1])-200 for q in station["h0"]]
    for field in ("line0", "actual_line0"):
        exact(info[field], starts, "native origins")
    for i, (pid, total, sig) in enumerate(zip(VIEWS, info["finite"], info["strip_sha256"], strict=True)):
        h = info["zero_height"][pid]
        x, y = station["h0"][i]
        check(set(h) == {"sample", "line", "inside", "reason"} and h["inside"] is True and
              h["reason"] == "ok" and finite(h["sample"]) and finite(h["line"]) and
              abs(h["sample"]-x) < 1e-4 and abs(h["line"]-y) < 1e-4 and
              round(h["line"])-200 == starts[i] and 0 <= starts[i] <= 51824 and
              23.5 <= h["sample"] < 5023.5 and type(total) is int and 0 <= total <= 2000000,
              "zero-height projection or crop")
        v = (total, pin(sig))
        check(seen.setdefault((pid, starts[i]), v) == v, "conflicting strip digests")


def specification(ok, keys):
    grid = (N, N)
    fields = {k: (grid, "<f8") for k in METHODS+["peak", "raw", "gap", "residual_init_m"]}
    fields.update(slopes=((2, N, N, 2), "<f8"), plane_offset_es=((3,), "<f8"))
    for k in METHODS[2:]:
        fields[k+"_coverage"] = (grid, "<f4")
    flags = DOMAINS+[m+"_inside" for m in METHODS[1:]]+[m+"_"+f for m in METHODS[2:]
                                                      for f in ("valid", "usable")]
    fields.update({f: (grid, "|b1") for f in flags})
    n = len(keys)
    table = dict(key=((n,), np.asarray(keys).dtype.str), axis_m=((17,), "<f8"),
                 disc_m=((n, 6, 17, 17), "<f8"), full=((n, 17, 17), "|b1"))
    return {"maps.npz": fields if ok else {}, "pressure.npz": table}


def array_digest(a):
    return sha(encode([a.dtype.str, list(a.shape)])+a.tobytes(order="C"))


def unpack(raw, ledger, spec):
    check(set(ledger) == {"sha256", "arrays"} and sha(raw) == ledger["sha256"] and
          set(ledger["arrays"]) == set(spec), "NPZ identity")
    results = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        check(sorted(archive.namelist()) == sorted(n+".npy" for n in spec), "NPZ inventory")
        for name, (shape, dtype) in spec.items():
            part = archive.getinfo(name+".npy")
            size = math.prod(shape)*np.dtype(dtype).itemsize
            check(size < part.file_size <= size+4096, "NPY size")
            f = io.BytesIO(archive.read(part))
            check(np.lib.format.read_magic(f) == (1, 0), "NPY signature")
            dims, fortran, kind = np.lib.format.read_array_header_1_0(f)
            check(shape == dims and dtype == kind.str and not kind.hasobject, name+" dtype or shape")
            body = f.read()
            check(len(body) == size and (dtype != "|b1" or max(body) <= 1), "NPY body")
            a = np.frombuffer(body, dtype=dtype).reshape(shape, order="F" if fortran else "C")
            check(array_digest(a) == ledger["arrays"][name] and
                  (kind.kind != "f" or not np.isinf(a).any()), name+" bad array")
            results[name] = a
    return results
