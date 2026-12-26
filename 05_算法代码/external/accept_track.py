"""Public verifier for the image predictions. Does not access the measurement archives."""
import csv
import io
import re

import numpy as np
from storage import ROOT, EX, digest, encoded, load, sha
from prediction_stage import LOCK, inputs, source_list
from compare_track import METHODS, READINGS

PUBLISHED = EX/"replication/E007_predictions"
WITNESS = EX/"reviews/R022/witness.json"
POST = EX/"replication/E007_release"
COLUMNS = ("date","row","utc","lon_E","lat_N")
TRACK = ROOT/"04_月球数据/lalt_orbit/track_windows.csv"
STATES = {"ok","no_overlap","no_refinement","height_limit","line_limit","weak","ambiguous",
          "no_competitor","conflict","unresolved_competition","local_competitor",
          "plane_support","steep_or_unstable_plane","no_clean_winners","singular_plane",
          "nonfinite_motion","no_match","empty crop"}


def registered():
    f = csv.DictReader(io.StringIO(TRACK.read_text("utf-8")))
    return [{k: r[k] for k in COLUMNS} for r in f]


def hash64(s):
    return isinstance(s,str) and re.fullmatch("[a-f0-9]{64}",s) is not None


def values(record):
    a = record["result"]
    if (a.get("status") not in STATES
            or a.get("h0_proxy",{}).get("category") not in {"partial","dim","low_contrast","other"}
            or a.get("sparse",{}).get("comparison") not in {"consistent","conflict","unavailable"}):
        raise ValueError("missing or invalid delivery diagnostics")
    estimates, arrays = a["estimands"], record["maps"]
    ok = a["status"] == "ok"
    if ok != bool(estimates) or ok != bool(arrays):
        raise ValueError("status and supplied predictions")
    if not all(map(hash64, arrays.values())):
        raise ValueError("invalid array digest")
    if not ok:
        if a["native_support"]:
            raise ValueError("unexpected support")
        return
    if (set(estimates) != {"common","fixed"} or
            not set(METHODS).union(estimates, {"slopes", "images"}) <= set(arrays) or
            set(a["native_support"]) != set(METHODS)):
        raise ValueError("incomplete control set")
    if not all(type(r.get("nominal40")) is bool for r in a["native_support"].values()):
        raise ValueError("missing per-method support")
    for mask, scores in estimates.items():
        if (set(scores) != set(METHODS) or type(a["counts"][mask]) is not int
                or not 0 <= a["counts"][mask] <= 9409):
            raise ValueError("asymmetric comparison")
        for k, r in scores.items():
            if type(r["n"]) is not int or r["n"] != a["counts"][mask]:
                raise ValueError("common mask count")
            c = r["clearance_m"]
            if type(c) not in (float,int) or not 0 <= c <= 96:
                raise ValueError("invalid mask distance")
            for d in (30,40,50):
                if r[f"nominal{d}"] is not (c > .75*d+2.e-9*2**.5):
                    raise ValueError("inconsistent nominal aperture")
            if r["guard40"] is not (c > 80.+2.e-9*2**.5):
                raise ValueError("inconsistent protected aperture")
            if r["n"] == 0 and (c > 0 or r["center_m"] is not None):
                raise ValueError("empty support")
            for name in READINGS:
                v = r[name]
                if v is not None and (type(v) not in (float,int) or not np.isfinite(v)):
                    raise ValueError("nonfinite reduced product")
                if name != "center_m" and r["nominal"+name[1:3]] != (v is not None):
                    raise ValueError("incomplete diameter")
            if mask == "common":
                p = r["disks"]
                if r["guard40"] != (p is not None):
                    raise ValueError("pressure mask")
                if p is not None and (np.shape(p) != (3,17) or not np.isfinite(p).all()
                                      or abs(p[1][0]-r["d40_m"]) > 1.e-8):
                    raise ValueError("disk grid")
        for k in (*READINGS, "clearance_m", "guard40"):
            if len({r[k] is not None if k in READINGS else r[k] for r in scores.values()}) != 1:
                raise ValueError("support discrepancy")


def verify(commitment, folder=PUBLISHED):
    if not hash64(commitment) or digest(folder/"prediction.json") != commitment:
        raise ValueError("wrong prediction index")
    index = load(folder/"prediction.json")
    if digest(folder/"prediction.json") != sha(encoded(index)):
        raise ValueError("non-canonical index")
    job = index["job"]
    frozen = load(LOCK)
    if (frozen["id"] != "E007" or job["freeze_sha256"] != digest(LOCK) or job["assets"] != inputs()
            or sha(encoded(job["assets"])) != frozen["asset_set_sha256"]
            or job["prediction"] != source_list(ROOT) or job["prediction"] != frozen["prediction"]):
        raise ValueError("wrong stage identity or programming dependencies")
    for path, expected in frozen["scoring"].items():
        if digest(ROOT/path) != expected:
            raise ValueError("score dependency changed")
    if len(index["records"]) != 154:
        raise ValueError("denominator")
    required = {"prediction.json"} | {f"{i:03d}.json" for i in range(1,155)}
    if set(p.name for p in folder.iterdir()) != required:
        raise ValueError("unexpected receipt set")
    entries = []
    job_id = sha(encoded(job))
    for i, (rec, pos) in enumerate(zip(index["records"], registered(), strict=True), start=1):
        key = f"{i:03d}"
        b = dict(id="E007", stage="image-only", role="evaluation", sequence=i,
                 position=pos, job_sha256=job_id, frame="MOON_ME_DE421", reference_radius_m=1737400,
                 shape=[97,97], axes=["south","east"], step_m=2, height_unit="m",
                 methods=list(METHODS), masks=["common","fixed"])
        if rec["binding"] != b:
            raise ValueError("wrong binding")
        p = folder/(key+".json")
        obj = load(p)
        if (digest(p) != rec["receipt_sha256"] or sha(encoded(obj)) != rec["receipt_sha256"]
                or obj["key"] != key or obj["signature"] != sha(encoded(b))
                or obj["result"]["status"] != rec["status"] or
                rec["masks"] != {k:obj["maps"].get(k) for k in ("common","fixed")}):
            raise ValueError("wrong site payload")
        values(obj)
        entries.append((b, obj["result"]))
    return entries, job_id


def witness(commitment, job):
    w = load(WITNESS)
    if (w["study"] != "E007" or w["approved"] is not True or w["n"] != 154
            or w["job_sha256"] != job or w["prediction_sha256"] != commitment
            or w["freeze_sha256"] != digest(LOCK) or not re.fullmatch("[0-9a-f]{40}", w["revision"])):
        raise ValueError("invalid witness")
    return w
