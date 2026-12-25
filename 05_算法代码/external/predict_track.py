"""E007. One-way image prediction in the staged working directory."""
import argparse
import platform
import time

import numpy as np
import scipy
import torch

from model import METHODS, UPDATES, orbit
from guarded import solve_pair, orientation
from sensor import positions, strips_at, load_images
from footprints import footprint
from prediction_stage import check_stage
from storage import ROOT, array_hash, encoded, load, read_case, save, sha, store_case
from witness import independent_route
from support_checks import proxy, diagnostic_support, stress, interpolated

OUT = ROOT/"out"
DOMAINS = ("common", "fixed")


def audit_arrays(a):
    if not a:
        return
    if a["plane"].shape != (97, 97) or not np.isfinite(a["plane"]).all():
        raise ValueError("plane domain")
    good = np.isfinite(a["stereo"])
    fixed = good & a["gs_valid"]
    common = good.copy()
    for m in ("stereo", *UPDATES):
        if not np.array_equal(np.isfinite(a[m]), good):
            raise ValueError("unequal numerical domain")
        if m in UPDATES:
            if (not np.array_equal(a["gs_valid"], a[m+"_valid"]) or
                    (a[m+"_usable"] & ~a[m+"_valid"]).any() or
                    np.any(np.abs(a[m][good]-a["stereo"][good]) > 2.501)):
                raise ValueError("asymmetric method support")
            common &= a[m+"_usable"]
        ok = orientation(a[m], a["plane"], a["slopes"])
        if not np.array_equal(a[m+"_inside"], ok):
            raise ValueError("image domain")
        common &= ok
    if not np.array_equal(fixed, a["fixed"]) or not np.array_equal(common, a["common"]):
        raise ValueError("incorrect masks")


def reduce_maps(a, lon, lat):
    audit_arrays(a)
    if not a:
        return {}
    out = {}
    for m in DOMAINS:
        out[m] = {k: footprint(a[k], a[m], lon, lat) for k in METHODS}
        for field in ("nominal30", "nominal40", "nominal50", "guard40", "n", "clearance_m"):
            if len({v[field] for v in out[m].values()}) != 1:
                raise ValueError("unequal comparison aperture")
    for k in METHODS:
        r = out["common"][k]
        r["disks"] = stress(a[k], a["common"], r)
    return out


def binding(item, job, sequence):
    return dict(id="E007", stage="image-only", role="evaluation", sequence=sequence,
                position=item, job_sha256=job, frame="MOON_ME_DE421", reference_radius_m=1737400,
                shape=[97, 97], axes=["south", "east"], step_m=2, height_unit="m",
                methods=list(METHODS), masks=list(DOMAINS))


def calculate(cams, imgs, item):
    lon, lat = float(item["lon_E"]), float(item["lat_N"])
    pair = strips_at(cams, lon, lat, imgs)
    indicators = proxy(cams, pair, lon, lat)
    result, maps = solve_pair(cams, lon, lat, pair)
    result = independent_route(cams, lon, lat, pair, result)
    result.update(line0=[st.top for st in pair], strip_hashes=[array_hash(st.data) for st in pair],
                  views=list(orbit.PIDS), finite=[int(np.isfinite(st.data).sum()) for st in pair])
    result["estimands"] = reduce_maps(maps, lon, lat)
    result["native_support"] = diagnostic_support(maps, lon, lat)
    result["h0_proxy"] = indicators
    result["interpolated"] = interpolated(cams, pair, lon, lat, result)
    return result, maps


def run(job, worker, workers):
    if not 0 <= worker < workers <= 6:
        raise ValueError("worker assignment")
    check_stage(job)
    items = positions()
    images = load_images()
    with orbit.pair() as cams:
        for i in range(worker, len(items), workers):
            t = time.perf_counter()
            key = f"{i+1:03d}"
            sig = sha(encoded(binding(items[i], job, i+1)))
            if (OUT/key/"receipt.json").is_file():
                read_case(OUT, key, sig)
                status = "verified"
            else:
                result, a = calculate(cams, images, items[i])
                store_case(OUT, key, sig, result, a)
                read_case(OUT, key, sig)
                status = "saved"
            print(key, status, round(time.perf_counter()-t, 3), flush=True)


def seal(job):
    check_stage(job)
    records = []
    for i, item in enumerate(positions(), start=1):
        b = binding(item, job, i)
        key = f"{i:03d}"
        receipt, a = read_case(OUT, key, sha(encoded(b)))
        result = receipt["result"]
        estimates = reduce_maps(a, float(item["lon_E"]), float(item["lat_N"]))
        if encoded(estimates) != encoded(result["estimands"]):
            raise ValueError("changed footprint summaries")
        if diagnostic_support(a, float(item["lon_E"]), float(item["lat_N"])) != result["native_support"]:
            raise ValueError("changed native support")
        records.append(dict(binding=b, receipt_sha256=sha(encoded(receipt)),
                            status=result["status"], masks={k: receipt["maps"].get(k) for k in DOMAINS}))
        # Per-site signed summaries include all hypotheses and all mask failures.
        save(OUT/"sealed"/(key+".json"), encoded(receipt))
    info = dict(python=platform.python_version(), platform=platform.system(), numpy=np.__version__,
                scipy=scipy.__version__, torch=torch.__version__)
    ledger = dict(job=load(ROOT/"job.json"), environment=info, records=records)
    save(OUT/"sealed/prediction.json", encoded(ledger))
    print(len(records), "prediction commitment", sha(encoded(ledger)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_sha256")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict")
    p.add_argument("worker", type=int)
    p.add_argument("workers", type=int)
    sub.add_parser("seal")
    o = parser.parse_args()
    if o.command == "predict":
        run(o.job_sha256, o.worker, o.workers)
    else:
        seal(o.job_sha256)
