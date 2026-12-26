"""Recompute StereoLunar camera and depth diagnostics single-threaded, without network."""
import argparse
from collections import Counter
from csv import DictWriter
from io import BytesIO, StringIO
import json
import os

import struct
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np
from geometry import CASES, evaluate, make_frame
from ranges import ARCHIVES, CACHE, HERE, digest, member, read

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
# Fingerprints of the existing, excluded pilot's cam2world only. No pilot data read here.
PILOT = {"4c565c93ccdc25ae76bd0520febf37502b366e10ece8af136eafc42b2e6696be",
         "a1a458cf6be565f647b2d5f02bd5b1b425161e9d30610f3898f9029184e0839d"}


def decode(z, name, i):
    meta = z.read(member(name, i, "npz"))
    with ZipFile(BytesIO(meta)) as npz:
        if sorted(npz.namelist()) != ["cam2world.npy", "intrinsics.npy"] or any(
                a.file_size > 4096 for a in npz.infolist()):
            raise ValueError("unrecognized NPZ")
    with np.load(BytesIO(meta), allow_pickle=False) as f:
        K, T = f["intrinsics"], f["cam2world"]
    b = z.read(member(name, i, "exr"))
    if not b.startswith(b"v/1\x01\x02\x00\x00\x00channels\0chlist\0\x13\0\0\0Y\0"):
        raise ValueError("unrecognized EXR header")
    typ, _, sx, sy = struct.unpack_from("<IIII", b, 30)
    if typ not in (1, 2) or (sx, sy) != (1, 1) or b[46] != 0:
        raise ValueError("unrecognized EXR sampling")
    for attr in (b"dataWindow", b"displayWindow"):
        expected = attr + b"\0box2i\0" + struct.pack("<iiiii", 16, 0, 0, 511, 511)
        if expected not in b[:256]:
            raise ValueError("nonstandard EXR window")
    d = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if d is None or d.shape != (512, 512) or d.dtype != np.float32:
        raise ValueError("EXR decode failed")
    frame = make_frame(K, T, d, np.float16 if typ == 1 else np.float32)
    fingerprint = digest(np.round(frame.T.astype("<f8"), 6).tobytes())
    stat = dict(pose_hash=fingerprint, exr_type=typ, pose_type=str(T.dtype), K_type=str(K.dtype),
                fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]),
                rot_error=float(np.linalg.norm(frame.T[:3, :3].T@frame.T[:3, :3]-np.eye(3))),
                inf=int(np.isinf(d).sum()), nan=int(np.isnan(d).sum()), nonpos=int((d <= 0).sum()),
                median_m=float(np.nanmedian(frame.d)), min_step_m=float(np.nanmin(frame.step)),
                max_step_m=float(np.nanmax(frame.step)))
    return frame, stat


def average(a, b):
    return None if a is None or b is None else (a+b)/2


def classify(left, right, n):
    if n < 1024:
        return "insufficient", "insufficient"
    error = {k: average(left[k], right[k]) for k in CASES}
    z, d = min(error["Z05"], error["Z0"]), min(error["D05"], error["D0"])
    verdict = "Z" if z < d and 2*z <= d else "D" if d < z and 2*d <= z else "weak"
    half, zero = error["Z05"], error["Z0"]
    center = "0.5" if half < zero and half <= .9*zero else (
        "0" if zero < half and zero <= .9*half else "weak")
    return verdict, center


def group_summary(rows, subset):
    result = {"keys": len(rows)}
    if not rows:
        return result
    for key in subset:
        v = [r[key] for r in rows if r[key] is not None]
        result[key] = None if not v else float(np.median(v))
    for key in ("verdict", "center_Z", "negative"):
        result[key] = dict(Counter(r[key] for r in rows))
    return result


def summarize_tests(tests):
    groups = {}
    for t in tests:
        groups.setdefault(t["test"], {}).setdefault(t["key"], []).append(t)
    out = {}
    for label, pairs in groups.items():
        choices = Counter()
        winners = Counter()
        centers = Counter()
        records = []
        support = 0
        for a, b in pairs.values():
            support += a["n"] + b["n"]
            if min(a["n"], b["n"]) < 1024:
                choices["insufficient"] += 1
                continue
            keys = [k for k in a if k not in ("key", "direction", "test", "n")]
            row = {k: average(a[k], b[k]) for k in keys}
            records.append(row)
            if label == "negative":
                choices["worse" if row["reversed"] > row["Z05"] else "no_increase"] += 1
            else:
                verdict, center = classify(a, b, min(a["n"], b["n"]))
                choices[verdict] += 1
                centers[center] += 1
            if label == "centers":
                winners[min((k for k in row if k.startswith("Z")), key=row.get)] += 1
        median = {k: float(np.median([r[k] for r in records])) for k in records[0]} if records else {}
        out[label] = dict(support=support, verdict=dict(choices), center_Z=dict(centers),
                          median=median, lowest_Z=dict(winners))
    return out


def audit():
    tables, packs = read()
    rows, per_view, primary, tests = [], [], [], []
    seen = set()
    for name in ARCHIVES:
        z = packs[name][1]
        for span in tables[name]["selected"]:
            for i in span["even_ids"]:
                label = f"{name}/{i:05d}"
                (a, m), (b, n) = [decode(z, name, i+s) for s in (0, 1)]
                pair = frozenset((m["pose_hash"], n["pose_hash"]))
                if len(pair) != 2 or pair & PILOT or pair in seen:
                    raise ValueError(f"reused pose pair {label}")
                seen.add(pair)
                per_view.extend([dict(key=label, side=side, **data)
                                 for side, data in zip("LR", (m, n))])
                ca, cb = a.T[:3, 3], b.T[:3, 3]
                alt = float((np.linalg.norm(ca)+np.linalg.norm(cb))/2 - 1737400)
                bin_id = "low" if alt < 10000 else "mid" if alt < 20000 else "high"
                main, sensitivity = [], []
                for direction, source, target in [("LR", a, b), ("RL", b, a)]:
                    values = evaluate(source, target)
                    s = values.pop("sensitivity")
                    # half_up means the LEFT camera is perturbed upwards in both directions.
                    if direction == "RL":
                        s["half_up"], s["half_down"] = s["half_down"], s["half_up"]
                    sensitivity.append(s)
                    for test, data in s.items():
                        tests.append(dict(key=label, direction=direction, test=test, **data))
                    main.append(values)
                    for model, stats in values["main"].items():
                        primary.append(dict(key=label, direction=direction, model=model,
                                            attempted=values["n"], source_invalid=values["source_invalid"],
                                            own=values["own"][model], common=values["common"],
                                            behind_Z05=values["behind"], ahead_Z05=values["ahead"],
                                            z05_ulp=values["z05_ulp"], **(stats or {})))
                left, right = main
                count = min(left["common"], right["common"])
                metrics = [{k: (d or {}).get("abs_m") for k, d in v["main"].items()} for v in main]
                verdict, center = classify(*metrics, count)
                rev, base = [average(*(s["negative"][k] for s in sensitivity))
                             for k in ("reversed", "Z05")]
                bad = "empty" if rev is None else "worse" if rev > base else "no_increase"
                row = dict(key=label, trajectory=name, band=bin_id, alt_m=alt,
                           baseline_m=float(np.linalg.norm(ca-cb)), min_common=count,
                           common_lr=left["common"], common_rl=right["common"],
                           verdict=verdict, center_Z=center, negative=bad, reverse_m=rev, control_m=base)
                for k in CASES:
                    row[k] = average(*(d[k] for d in metrics))
                for k in ("p95_m", "roundtrip_px", "p95_px"):
                    row["Z05_"+k] = average(*[(v["main"]["Z05"] or {}).get(k) for v in main])
                row["z05_ulp"] = average(left["z05_ulp"], right["z05_ulp"])
                rows.append(row)
        print(name, "done", flush=True)
    good = [r for r in rows if r["verdict"] != "insufficient"]
    fields = list(CASES)+["min_common", "Z05_p95_m", "Z05_roundtrip_px", "Z05_p95_px", "z05_ulp"]
    groups = {"all": group_summary(good, fields)}
    for key, values in (("trajectory", ARCHIVES), ("band", ["low", "mid", "high"])):
        for val in values:
            groups[val] = group_summary([r for r in good if r[key] == val], fields)
    groups["sensitivity"] = summarize_tests(tests)
    groups["all"]["planned"] = len(rows)
    for col in ("behind_Z05", "ahead_Z05"):
        groups["all"][col] = sum(r[col] for r in primary if r["model"] == "Z05")
    groups["all"]["smallest_support"] = min(r["min_common"] for r in rows)
    groups["all"]["smallest_D_to_Z_ratio"] = min(
        min(r["D0"], r["D05"])/min(r["Z0"], r["Z05"]) for r in good if min(r["Z0"], r["Z05"]) > 0)
    groups["all"]["unique_poses"] = len({m["pose_hash"] for m in per_view})
    groups["all"]["min_alt_m"] = min(r["alt_m"] for r in rows)
    groups["all"]["max_alt_m"] = max(r["alt_m"] for r in rows)
    groups["all"]["invalid_pixels"] = sum(m["inf"]+m["nan"]+m["nonpos"] for m in per_view)
    groups["all"]["common_counts"] = sum(r["common_lr"]+r["common_rl"] for r in rows)
    gates = len(good) >= 30 and all(groups[k]["keys"] >= 8 for k in ARCHIVES)
    for field, value in (("verdict", "Z"), ("verdict", "D"), ("center_Z", "0.5"), ("center_Z", "0")):
        groups[field+"_"+value+"_passes"] = gates and all(
            groups[k][field].get(value, 0) >= .8*groups[k]["keys"] for k in ARCHIVES)
    return {"pairs.csv": rows, "directions.csv": primary, "sensitivity.csv": tests,
            "views.csv": per_view, "summary.json": groups}


def render(data):
    if isinstance(data, dict):
        return json.dumps(data, allow_nan=False, indent=2, sort_keys=True)+"\n"
    out = StringIO()
    keys = dict.fromkeys(k for row in data for k in row)
    writer = DictWriter(out, fieldnames=keys, lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--verify", action="store_true", help="Compare to the committed tables.")
    args = cli.parse_args()
    products = audit()
    print(render(products["summary.json"]))
    for name, records in products.items():
        data = render(records)
        if args.verify:
            if data != (HERE / name).read_text(encoding="utf-8"):
                raise ValueError("different results for "+name)
        else:
            (CACHE / name).write_text(data, encoding="utf-8", newline="\n")
    print("OK")
