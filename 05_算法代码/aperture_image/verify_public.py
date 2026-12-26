"""Offline receipt/pressure inventory and D5 support only. No solver, camera or laser data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
from io import BytesIO, StringIO
import math
from pathlib import Path
from zipfile import ZipFile

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contract as c

c.require(c.HERE == Path(__file__).resolve().parent, "wrong image contract")
REGION = "04_月球数据/eimmart_region/"
HORIZONTAL = ("centers.csv", "spots.csv", "edges.csv")
STATES = ("refused", "fixed_missing", "lost_at_six", "lost_at_ten", "full_ten")


def read_geometry(job):
    out = []
    for name in HORIZONTAL:
        key = REGION+name
        raw = c.clean(c.ROOT/key).read_bytes()
        c.require(c.sha(raw) == c.pin(job["prediction"][key]), "unbound geometry "+name)
        out.append(list(csv.DictReader(StringIO(raw.decode("utf-8-sig")))))
    return out


def pressure(root, receipt):
    """Check the signed compressed bytes, each decoded array and all public node counts."""
    import numpy as np

    pos = receipt["binding"]["position"]
    path = c.clean(Path(root)/pos["key"]/"pressure.npz")
    c.require(path.stat().st_size < 2_000_000, "oversized pressure file")
    raw = path.read_bytes()
    record = receipt["files"]["pressure.npz"]
    c.require(c.sha(raw) == record["sha256"], "changed pressure file")
    fields = {"key", "axis_m", "disc_m", "full"}
    with ZipFile(BytesIO(raw)) as archive:
        items = archive.infolist()
        c.require(len(items) == len(fields) and {x.filename for x in items} ==
                  {k+".npy" for k in fields} and sum(x.file_size for x in items) < 2_000_000,
                  "pressure archive inventory")
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        data = {k: archive[k] for k in fields}
    for name, a in data.items():
        h = hashlib.sha256(c.encode([a.dtype.str, list(a.shape)]))
        h.update(a.tobytes(order="C"))
        c.require(h.hexdigest() == record["arrays"][name], "array changed "+name)
    z, valid = data["disc_m"], data["full"]
    n = len(pos["point_keys"])
    c.require(data["key"].tolist() == pos["point_keys"] and
              data["axis_m"].tolist() == receipt["binding"]["pressure_axis_m"] and
              valid.shape == (n, 17, 17) and valid.dtype.kind == "b" and
              z.shape == (n, 10, 17, 17) and z.dtype == np.dtype("<f8") and
              np.all(np.where(valid[:, None], np.isfinite(z), np.isnan(z))),
              "bad pressure axes, shape or support")
    for i, spot in enumerate(receipt["spots"]):
        common = spot["common"]
        c.require(valid[i, 8, 8] == common["disc_full"], "changed nominal node support")
        if common["disc_full"]:
            c.require(np.max(abs(z[i, :, 8, 8]-common["disc_m"])) <= 1.e-6, "changed nominal disk")
        for p in spot["pressure"].values():
            u, v = p["slice"]
            c.require(int(valid[i, u:v, u:v].sum()) == p["nodes_full"], "wrong node count")
    return data


def state(ok, endpoints):
    if not ok:
        return "refused"
    for domain, missing in (("fixed", "fixed_missing"), ("common6", "lost_at_six"),
                            ("common", "lost_at_ten")):
        if not all(x[domain]["disc_full"] for x in endpoints):
            return missing
    return "full_ten"


def support(manifest, rows, pressure_root=None):
    centers, spots, edges = read_geometry(manifest["job"])
    coords, same = defaultdict(dict), defaultdict(dict)
    for x in spots:
        coords[x["window"]][x["local_id"]] = (float(x["lon_e"]), float(x["lat_n"]))
    for e in edges:
        if e["kind"] == "same":
            same[e["window"]][e["a"], e["b"]] = (int(e["bin15"]), int(e["weight_denominator"]))
    counts, weights = defaultdict(Counter), defaultdict(Counter)
    reasons = Counter()
    for key, r, published in zip(c.KEYS, rows, centers, strict=True):
        pos = r["binding"]["position"]
        site, orbit = published["window"], int(published["orbit"])
        lon, lat = float(published["lon_e"]), float(published["lat_n"])
        c.require(pos == dict(key=key, site=site, orbit=orbit, lon_E=lon, lat_N=lat,
                              frames=int(published["frames"]), same_edges=int(published["same"]),
                              point_keys=list(coords[site])), "changed horizontal window")
        actual = {(e["key_a"], e["key_b"]): (e["bin15"], e["inv_weight"]) for e in r["same_edges"]}
        c.require(actual == same[site], "wrong comparison edges")
        ok = r["result"]["status"] == "ok"
        by_key = {spot["key"]: spot for spot in r["spots"]}
        for name, spot in by_key.items():
            x, y = coords[site][name]
            east = math.radians(x-lon)*1737400*math.cos(math.radians(lat))
            south = math.radians(lat-y)*1737400
            c.require((x, y) == (spot["lon_E"], spot["lat_N"]) and
                      math.dist((east, south), spot["es_m"]) < 1.e-7, "wrong spot projection")
            counts[orbit, "spots"][state(ok, [spot])] += 1
            reasons[spot["common"]["reason"] or "full"] += 1
        for e in r["same_edges"]:
            endpoints = [by_key[e[k]] for k in ("key_a", "key_b")]
            baseline = math.dist(*(x["es_m"] for x in endpoints))
            c.require(abs(baseline-e["baseline_m"]) < 1.e-8, "wrong edge length")
            category = state(ok, endpoints)
            counts[orbit, "same"][category] += 1
            weights[orbit][category] += Fraction(1, e["inv_weight"])
        if pressure_root is not None:
            pressure(pressure_root, r)
    c.require(len(weights) == c.TRACKS and all(x.total() == Fraction(1, c.TRACKS) for x in weights.values()),
              "wrong original track weight")

    def report(selected):
        def total(group):
            return {k: sum(counts[o, group][k] for o in selected) for k in STATES}
        mass = {k: float(sum(weights[o][k] for o in selected)) for k in STATES}
        return dict(spots=total("spots"), same=total("same"), same_original_weight=mass)

    return dict(pressure_checked=pressure_root is not None, common_disc_reasons=dict(reasons),
                all_tracks=report(weights), by_track={str(o): report([o]) for o in sorted(weights)})


def verify(sealed, prediction_sha256, job_sha256, freeze_sha256, pressure_root=None):
    """Run the independent E022 release check before any optional pressure arrays."""
    stage = c.HERE.parent/"aperture_stage"
    sys.path.insert(0, str(stage))
    try:
        import prediction_stage as release
    finally:
        sys.path.pop(0)
    c.require(Path(release.__file__).resolve() == stage/"prediction_stage.py" and release.ROOT == c.ROOT,
              "wrong release verifier")
    manifest, rows = c.read_seal(sealed, prediction_sha256)
    c.require(manifest["job_sha256"] == c.pin(job_sha256), "wrong job commitment")
    eligible = release.verify_release(manifest["job"], job_sha256, freeze_sha256)
    return dict(eligibility=eligible, **support(manifest, rows, pressure_root))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("sealed", type=Path)
    parser.add_argument("prediction_sha256")
    parser.add_argument("job_sha256")
    parser.add_argument("freeze_sha256")
    parser.add_argument("--pressure-root", type=Path)
    args = parser.parse_args()
    print(c.encode(verify(args.sealed, args.prediction_sha256, args.job_sha256,
                          args.freeze_sha256, args.pressure_root)).decode().rstrip())
