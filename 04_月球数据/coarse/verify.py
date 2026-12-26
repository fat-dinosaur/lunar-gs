"""Replay the frozen fit-only blocks. Timing is recorded, never used as a gate."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import platform
import time

import numpy as np
import scipy
import spiceypy

from a11_coarse import P, open_coarse, bundle_sha256
from coarse_io import CORRECTION, HERE, sha, sources


def encode(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                            lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".11g") if isinstance(v, float) else v for k, v in row.items()})
    return f.getvalue()


def run(local, policy_root):
    if (sha((HERE/"plan.json").read_bytes()) !=
            "401ea84b507be481e5b17d8d6c3cd0cd41fe9c421e3008decbd5e3a40e8d8922"
            or sha((HERE/"line_diagnostic.csv").read_bytes()) != CORRECTION["line_diagnostic_sha256"]):
        raise RuntimeError("development plan or diagnostic changed")
    start = time.perf_counter()
    blocks, cells, times, windows = [], [], [], []
    with open_coarse(local, policy_root=policy_root) as reader:
        setup = time.perf_counter()-start
        for key, cam, lon, lat, size in P["blocks"]:
            r = reader.block(lon, lat, camera=cam, side_m=size)
            common = sum("sha256" in w for w in r["windows"]) == 2
            n = r["n_axis"]**2
            times.append(dict(id=key, seconds=round(r["seconds"], 4)))
            blocks.append(dict(id=key, camera=cam, side_m=size, lon_deg=lon, lat_deg=lat,
                               status=r["status"], eligible=int(common), planned=n, accepted=r["n_ok"],
                               reason=json.dumps(r.get("details", ""), ensure_ascii=False) if
                               "details" in r else ""))
            print(key, r["status"], r["n_ok"], "/", n, times[-1]["seconds"], flush=True)
            if not common and any("sha256" in w for w in r["windows"]):
                raise AssertionError("partial raw coverage")
            for w in r["windows"]:
                windows.append(dict(id=key, pid=w["pid"], rect=json.dumps(w["rect"]),
                                    box=json.dumps([round(x, 10) for x in w["box"]]),
                                    sha256=w.get("sha256", "")))
            for c in r["cells"]:
                row = {k: v for k, v in c.items() if k not in ("images", "model", "pair", "details")}
                if "details" in c:
                    row["details"] = json.dumps(c["details"], ensure_ascii=False)
                if c["status"] == "ok":
                    images = c["images"]
                    if (not common or images.shape != (2, 64, 64) or images.dtype != np.float32
                            or not np.isfinite(images).all() or len(c["model"]["poses"]) != 2
                            or not -2088 <= c["height_m"] <= -1712):
                        raise AssertionError("invalid local inputs")
                    np.testing.assert_allclose(np.linalg.norm(c["model"]["origin_m"]),
                                               1737400+c["height_m"], atol=1.e-8, rtol=0)
                    poses = c["model"]["poses"]
                    np.testing.assert_allclose(c["pair"].b[:, 1], [p["line"] for p in poses],
                                               atol=1.e-8, rtol=0)
                    for p in poses:
                        if p["line"]-p["sensor_line"] != p["line_offset_px"]:
                            raise AssertionError("raw line mismatch")
                    row["image_sha256"] = sha(images.tobytes())
                elif "height_m" in c or "images" in c:
                    raise AssertionError("rejected cell retained a prediction")
                cells.append(dict(id=key, **row))
    tables = {"blocks.csv": encode(blocks), "cells.csv": encode(cells), "windows.csv": encode(windows)}
    summary = dict(id=CORRECTION["id"], role="fit", bundle_sha256=bundle_sha256(), sources=sources(),
                   results={k: sha(v.encode()) for k, v in tables.items()},
                   packages=dict(python=platform.python_version(), scipy=scipy.__version__,
                                 numpy=np.__version__, spiceypy=spiceypy.__version__,
                                 cspice=spiceypy.tkvrsn("TOOLKIT")))
    for cam in P["sides"]:
        b = [x for x in blocks if x["camera"] == cam]
        ids = [x["id"] for x in b]
        c = [x for x in cells if x["id"] in ids]
        summary[cam] = dict(blocks=len(b), eligible=sum(x["eligible"] for x in b),
                            planned=sum(x["planned"] for x in b),
                            attempted=sum(x["planned"]*x["eligible"] for x in b),
                            cell_status=Counter(x["status"] for x in c))
        print(cam, summary[cam])
    tables["verification.json"] = json.dumps(summary, indent=2, ensure_ascii=False,
                                              allow_nan=False, sort_keys=True)+"\n"
    return tables, encode([dict(id="setup", seconds=round(setup, 4))]+times)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--policy-root", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result, timing = run(args.local, args.policy_root)
    if args.write:
        result["timing.csv"] = timing
    for name, value in result.items():
        if args.write:
            (HERE/name).write_text(value, encoding="utf-8", newline="\n")
        elif (HERE/name).read_bytes() != value.encode():
            raise SystemExit("replay mismatch "+name)
    print("Replayed all frozen fit blocks")
