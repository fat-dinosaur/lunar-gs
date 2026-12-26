"""E020 预测封装与独立复验。沿用 double_right_blind 的字节格式和角色隔离。"""
from __future__ import annotations

from argparse import ArgumentParser
import csv
import hashlib
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import nominal as geometry
    from .nominal import DATA, GSD, HERE, Layout, N, PROJECT, REGION
else:
    import nominal as geometry
    from nominal import DATA, GSD, HERE, Layout, N, PROJECT, REGION

SCHEMA = "E020.double-right.synthetic.1"
PIDS = ("M1098408548RC", "M1098422839RC")
SIX = ("plane", "stereo", "prior", "gs", "inverse", "joint")
EXTRA = ("traditional", "p_direct", "p_gs", "p_inverse")
METHODS = SIX + EXTRA
UPDATES = SIX[2:]
DOMAINS = {"fixed": SIX, "common6": SIX, "common": METHODS}
IDS = {"dev": ("1",), "test": tuple("12345")}
DEV_WINDOW = "9686-279-3"  # eimmart_sim/plan.json
BANDS = (23.59, 23.80, 24.01, 24.22, 24.43, 24.64)
# Mirrors eimmart_sim/camera.py without importing the owner-side selection code.
INPUTS_SHA_LF = "3cfceabfe66f7a20c9121eb679b54e7cd4ec915a781feaa52189610302e616b7"
WINDOWS_SHA = "3b1a2b0ba60d60e918ba1c5877079493eba73f2f4e13979befc5b90fc7ea8fac"
BOOL = (set(DOMAINS) | {k+"_inside" for k in METHODS[1:]} |
        {k+"_"+what for k in UPDATES for what in ("valid", "usable")})
MAPS = (BOOL | set(METHODS) | {k+"_coverage" for k in UPDATES} |
        {"gap", "images", "peak", "plane_offset_es", "raw", "residual_init_m", "slopes"})


def require(test, reason):
    if not test:
        raise ValueError(reason)


def encode(obj):
    def scalar(v):
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    return (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True,
                       allow_nan=False, default=scalar)+"\n").encode("utf-8")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def identify(array):
    a = np.ascontiguousarray(array)
    require(not a.dtype.hasobject, "object array")
    h = hashlib.sha256(encode([a.dtype.str, list(a.shape)]))
    h.update(a.tobytes(order="C"))
    return h.hexdigest()


def array_ids(arrays):
    return {k: identify(v) for k, v in arrays.items()}


def sources():
    """Bind actual merged sources, without importing runtime or enumerating any case directory."""
    alg = HERE.parent
    pair = alg/"eimmart_pair"
    orbit = DATA/"eimmart_orbit"
    pins = json.loads((pair/"sources.json").read_bytes())["sha256_lf"]
    camera = json.loads((pair/"camera_sources.json").read_bytes())["sha256_lf"]
    require(pins and "04_月球数据/eimmart_orbit/runtime.py" in camera, "missing E020 dependency pins")
    require(all(k not in pins or pins[k] == h for k,h in camera.items()), "inconsistent pins")
    pins.update(camera)
    files = {pair/"__init__.py", pair/"target.py", pair/"INTERFACE.md",
             PROJECT/"06_实验与结果/protocols/E020.json", DATA/"eimmart_sim/plan.json",
             orbit/"runtime.py", orbit/"contract.py", orbit/"support.py", orbit/"station_windows.csv",
             orbit/"inputs.csv", orbit/"segments.json", orbit/"station_summary.json",
             DATA/"next_orbit/plan.json", DATA/"next_orbit/inputs.py",
             DATA/"next_orbit/reference.py", DATA/"next_orbit/runtime.py",
             DATA/"reiner_orbit/runtime.py", DATA/"orbit/pushbroom.py",
             *(REGION/f for f in ("centers.csv", "spots.csv", "edges.csv", "cameras.csv",
                                   "audit.json", "exclusion.json")),
             *(HERE/f for f in ("predict.py", "seals.py", "gate.py", "score.py", "nominal.py"))}
    for folder in (pair, orbit, DATA/"beam_group", DATA/"laser_support"):
        files.update(folder.glob("*.py"))
        for name in ("sources.json", "camera_sources.json", "INTERFACE.md"):
            if (folder/name).is_file():
                files.add(folder/name)
    for rel in pins:
        p = regular(PROJECT/rel)
        require((p.is_relative_to(DATA) or p.is_relative_to(alg)) and p.suffix == ".py",
                "unexpected source pin")
        files.add(p)
    digests = {p.relative_to(PROJECT).as_posix(): sha(regular(p).read_bytes().replace(b"\r\n", b"\n"))
               for p in sorted(files)}
    require(all(digests[r] == h for r, h in pins.items()), "solver dependency drift")
    require(digests["04_月球数据/eimmart_orbit/inputs.csv"] == INPUTS_SHA_LF
            and sha((orbit/"station_windows.csv").read_bytes()) == WINDOWS_SHA, "wrong E020 manifest")
    plan = json.loads((DATA/"eimmart_sim/plan.json").read_bytes())
    spec = json.loads((PROJECT/"06_实验与结果/protocols/E020.json").read_bytes())
    require(plan["development_site"] == DEV_WINDOW and tuple(plan["camera"]) == PIDS
            and plan["held_count"] == len(IDS["test"]) == 5
            and tuple(plan["stations"]["latitude_edges_deg"]) == BANDS
            and plan["stations"]["height_interval_m"] == [-4300, 3450]
            and plan["stations"]["inset_px"] == 64
            and plan["stations"]["sha256"] == digests["04_月球数据/eimmart_region/centers.csv"]
            and spec["id"] == "E020" and spec["location"] == "EIMMARTA"
            and tuple(spec["roles"]["evaluation"][:2]) == PIDS
            and tuple(spec["methods"]) == METHODS and tuple(spec["orbits"]) == geometry.ORBITS
            and (spec["required_orbits"], spec["sites"], spec["frames"], spec["beams"],
                 spec["same"], spec["cross"]) == geometry.COUNTS
            and spec["grid"] == [N, N] and spec["step_m"] == GSD and spec["nominal_disk_m"] == 5,
            "E020 plans disagree with implementation")
    return digests


def regular(path):
    """Check the literal path as supplied, including every parent component."""
    p = Path(path).absolute()
    require(".." not in p.parts, "parent traversal")
    for part in (*reversed(p.parents), p):
        require(not part.is_symlink() and not part.is_junction(), "linked path")
    return p.resolve()


def separate(*paths):
    for i, a in enumerate(paths):
        for b in paths[i+1:]:
            require(not (a.is_relative_to(b) or b.is_relative_to(a)), "overlapping roles")


def inventory(root, names):
    require(root.is_dir() and {p.name for p in root.iterdir()} == set(names),
            "incomplete or extra entries in "+str(root))
    for name in names:
        regular(root/name)


def role_paths(root, split, filename):
    require(split in IDS, "unknown role")
    if split == "dev":
        inventory(root, [filename])
        return {"1": regular(root/filename)}
    inventory(root, IDS[split])
    for k in IDS[split]:
        inventory(root/k, [filename])
    return {k: root/k/filename for k in IDS[split]}


def read_bytes(path, limit):
    require(path.is_file() and path.stat().st_nlink == 1 and path.stat().st_size <= limit,
            "missing, linked or oversized "+path.name)
    return path.read_bytes()


def write_new(path, raw):
    with path.open("xb") as stream:
        stream.write(raw)
    return sha(raw)


def checked_json(path, expected):
    data = read_bytes(path, 8_000_000)
    require(sha(data) == expected, "digest mismatch "+path.name)
    entry = json.loads(data)
    require(isinstance(entry, dict) and encode(entry) == data, "noncanonical JSON")
    return entry


def unpack(data, names, limit):
    buf = BytesIO(data)
    with ZipFile(buf) as z:
        records = z.infolist()
        require(len(records) == len(names) and
                {e.filename for e in records} == {n+".npy" for n in names} and
                sum(e.file_size for e in records) <= limit, "wrong NPZ inventory")
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as z:
        return {k: z[k] for k in sorted(names)}


def packed(arrays):
    buf = BytesIO()
    np.savez(buf, **{k: arrays[k] for k in sorted(arrays)})
    return buf.getvalue()


def scalar(a):
    require(a.ndim == 0 and a.dtype.kind in "fiu" and np.isfinite(a), "expected finite scalar")
    return float(a)


def eligible_windows(rows):
    """Rebuild the 64-px eligibility set without a camera or the private selection."""
    centers, _, _ = geometry.catalog()
    selected = {}
    for key, row in zip(centers, rows, strict=True):
        require(None not in row and row["site"] == key and str(row["orbit"]) == key.split("-")[0]
                and (float(row["lon_e_deg"]), float(row["lat_n_deg"])) == centers[key][:2]
                and row["stable_64"] == "1" and row["interpolated"] == "checked",
                "unverified camera window or station order")
        ranges = json.loads(row["windows_64_m"])
        require(isinstance(ranges, list), "invalid window collection")
        prev = -float("inf")
        for pair in ranges:
            require(isinstance(pair, list) and len(pair) == 2
                    and all(type(x) in (int, float) and isfinite(x) and abs(x) <= 11000 for x in pair)
                    and prev < pair[0] < pair[1], "invalid window interval")
            prev = pair[1]
        if len(ranges) == 1 and ranges[0][0] < -4300 and ranges[0][1] > 3450:
            selected[key] = ranges
    require(DEV_WINDOW in selected, "development support")
    return selected


def windows():
    path = regular(DATA/"eimmart_orbit/station_windows.csv")
    data = path.read_bytes()
    require(sha(data) == WINDOWS_SHA, "unregistered station table")
    reader = csv.DictReader(data.decode("utf-8-sig").splitlines())
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "camera table schema")
    return eligible_windows(reader)


def geometry_valid(meta, layout, eligible):
    require(layout.window in eligible, "unqualified station")
    item = meta["sparse_geometry"]
    require(item["stable_64"] is True and item["interpolated"] == "checked"
            and item["windows_64_m"] == eligible[layout.window], "unverified sparse bounds")


def binding_valid(meta, split, key, seen):
    require(meta["split"] == split and meta["key"] == key and
            meta["pids"] == list(PIDS) and meta["step_m"] == GSD and
            0 <= meta["lon_E"] < 360 and -90 < meta["lat_N"] < 90 and
            len(meta["line0"]) == 2 and all(type(x) is int and 0 <= x <= 51824
                                         for x in meta["line0"]), "case binding mismatch")
    views = tuple(meta["strip_ids"])
    file_id = meta["image_sha256"]
    require(len(views) == 2 and all(re.fullmatch("[0-9a-f]{64}", h)
                                   for h in (*views, file_id)), "invalid image identity")
    require(file_id not in seen and views not in seen,
            "repeated input or camera strip")
    seen.update((file_id, views))
    layout = Layout(meta["lon_E"], meta["lat_N"])
    require((meta["lon_E"], meta["lat_N"]) == geometry.catalog()[0][layout.window][:2],
            "station coordinate mismatch")
    orbit = layout.window.split("-")[0]
    if split == "dev":
        require(layout.window == DEV_WINDOW, "wrong development window")
    else:
        require(orbit != DEV_WINDOW.split("-")[0] and orbit not in seen,
                "development or repeated orbit")
        bands = [j for j, (a, b) in enumerate(zip(BANDS, BANDS[1:])) if a <= meta["lat_N"] < b]
        require(len(bands) == 1 and bands[0] not in seen, "outside or repeated latitude band")
        seen.add(bands[0])
        seen.add(orbit)
    return layout


def before_orientation(maps, domain="common6"):
    a = np.logical_and.reduce([np.isfinite(maps["stereo"])] +
                              [maps[k+"_usable"] for k in UPDATES])
    if domain == "common":
        for k in EXTRA:
            a &= np.isfinite(maps[k])
    return a


def check_maps(arrays, result):
    ok = result["status"] == "ok"
    require(set(arrays) == (MAPS if ok else set()), "prediction inventory")
    require(isinstance(result["status"], str) and result["status"] and result["sparse"]["status"] and
            set(result["modes"]) == {"intensity", "balanced"} and
            (not ok or result["chosen"] is not None), "missing solver diagnostics")
    q = result["chosen"]
    if q is not None:
        ranked = result["modes"]["balanced"]["refined"]
        require(ranked and q == ranked[0] and all(type(q[k]) in (float, int) and np.isfinite(q[k])
                for k in ("height_m", "bias_px", "score")), "inconsistent selected peak")
    if not ok:
        return
    shapes = {"images": (2, N, N), "slopes": (2, N, N, 2), "plane_offset_es": (3,)}
    for k, a in arrays.items():
        require(a.shape == shapes.get(k, (N, N)) and a.dtype.kind == ("b" if k in BOOL else "f"),
                "invalid shape or dtype "+k)
    stereo = np.isfinite(arrays["stereo"])
    valid = arrays["gs_valid"]
    counts = {"stereo": int(stereo.sum())}
    for k in UPDATES:
        require(np.array_equal(stereo, np.isfinite(arrays[k])) and
                np.array_equal(valid, arrays[k+"_valid"]) and
                not (arrays[k+"_usable"] & ~valid).any(), "inconsistent refinement support")
        counts[k] = int(arrays[k+"_usable"].sum())
    six = before_orientation(arrays)
    for k in SIX[1:]:
        six &= arrays[k+"_inside"]
        counts[k+"_inside"] = int(arrays[k+"_inside"].sum())
    common = six.copy()
    for k in EXTRA:
        finite = np.isfinite(arrays[k])
        require(not np.isinf(arrays[k]).any() and not (finite & ~stereo).any(),
                "extra height outside initial support")
        require(not np.any(abs(arrays[k][finite]-arrays["stereo"][finite]) > 2.501),
                "extra height outside solver trust region")
        common &= finite & arrays[k+"_inside"]
    fixed = stereo & valid
    for name, expected in (("fixed", fixed), ("common6", six), ("common", common)):
        require(np.array_equal(arrays[name], expected), "mask reconstruction failed "+name)
        require(all(np.isfinite(arrays[k][expected]).all() for k in DOMAINS[name]),
                "nonfinite height on "+name)
    counts.update(fixed=int(fixed.sum()), common=int(common.sum()))
    require(result["counts"] == counts, "mask counts changed")


def nominal(layout, maps):
    if not maps:
        return {}
    return {domain: {k: layout.apply(maps[k], maps[domain]) for k in methods}
            for domain, methods in DOMAINS.items()}


def store_case(root, meta, result, maps, layout):
    result = json.loads(encode(result))
    check_maps(maps, result)
    path = root/meta["key"]
    path.mkdir()
    receipt = dict(binding=meta, signature=sha(encode(meta)), result=result,
                   maps_sha256=write_new(path/"maps.npz", packed(maps)),
                   arrays=array_ids(maps), nominal=nominal(layout, maps))
    return dict(key=meta["key"], signature=receipt["signature"],
                receipt_sha256=write_new(path/"receipt.json", encode(receipt)))


def header(split, code, cases):
    return dict(schema=SCHEMA, split=split, methods=list(METHODS), n=len(IDS[split]),
                sources_sha256_lf=code, cases=cases)


def verify(root, split, commitment):
    """Load every committed prediction into memory before the label stage."""
    root, commitment = regular(root), regular(commitment)
    separate(root, commitment)
    require(commitment.suffix.lower() in {".sha256", ".txt"}, "expected digest file")
    raw = read_bytes(commitment, 66)
    require(re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", raw), "expected one independent SHA256")
    pin = raw[:64].decode("ascii")
    code = sources()
    keys = IDS[split]
    inventory(root, ("prediction.json", *keys))
    h = checked_json(root/"prediction.json", pin)
    cases = h["cases"]
    require([c["key"] for c in cases] == list(keys) and h == header(split, code, cases),
            "wrong role, order, cardinality, methods or sources")
    verified = []
    seen = set()
    eligible = windows()
    for case in cases:
        path = root/case["key"]
        inventory(path, ("receipt.json", "maps.npz"))
        r = checked_json(path/"receipt.json", case["receipt_sha256"])
        require(case["signature"] == r["signature"] == sha(encode(r["binding"])),
                "broken image binding")
        layout = binding_valid(r["binding"], split, case["key"], seen)
        geometry_valid(r["binding"], layout, eligible)
        blob = read_bytes(path/"maps.npz", 16_000_000)
        require(sha(blob) == r["maps_sha256"], "map bytes changed")
        names = MAPS if r["result"]["status"] == "ok" else set()
        arrays = unpack(blob, names, 16_000_000)
        require(array_ids(arrays) == r["arrays"], "map identities changed")
        check_maps(arrays, r["result"])
        require(encode(nominal(layout, arrays)) == encode(r["nominal"]), "nominal replay changed")
        verified.append((r, arrays, layout))
    require(code == sources(), "source changed during verification")
    return pin, verified


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=IDS)
    ap.add_argument("--predictions", "--package", type=Path, required=True)
    ap.add_argument("--commitment", type=Path, required=True)
    args = ap.parse_args()
    digest, cases = verify(args.predictions, args.split, args.commitment)
    print(json.dumps(dict(prediction_sha256=digest, verified=len(cases))))
