"""E008 deterministic artifact contract. This module has no label reader."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from nominal import GSD, HERE, Layout, N, PROJECT, SHARED

SCHEMA = "E008.double-right.synthetic.1"
PIDS = ("M1113965174RC", "M1113986482RC")
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
UPDATES = METHODS[2:]
MASKS = ("common", "fixed")
IDS = {"dev": ("1",), "test": tuple("12345")}
IMAGE_SHA = "86c0b64174edcb043e47aeae5136f555b0f252d12561a49dcf8687bb3c8270c7"
DEPS = json.loads((HERE/"dependencies.json").read_text(encoding="utf-8"))
BOOL = (set(MASKS) | {k+"_inside" for k in METHODS[1:]} |
        {k+"_"+what for k in UPDATES for what in ("valid", "usable")})
MAPS = (BOOL | set(METHODS) | {k+"_coverage" for k in UPDATES} |
        {"gap", "images", "peak", "plane_offset_es", "raw", "residual_init_m", "slopes"})
SOURCE = ("PROTOCOL.md", "dependencies.json", "geometry_preflight.json", "nominal.py",
          "seals.py", "predict.py", "score.py")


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
    def norm(path):
        return sha(path.read_bytes().replace(b"\r\n", b"\n"))
    for name, pin in DEPS["sha256_lf"].items():
        root = SHARED if name.startswith("04_") else PROJECT
        require(norm(root/name) == pin, "dependency changed "+name)
    nested = json.loads((HERE.parent/"double_right/sources.json").read_text(encoding="utf-8"))
    for name, pin in nested["sha256_lf"].items():
        require(norm(SHARED/name) == pin, "solver dependency changed "+name)
    return {name: norm(HERE/name) for name in SOURCE}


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
    if split == "dev":
        # No directory enumeration: only the authorized named development file.
        return {"1": regular(root/filename)}
    inventory(root, IDS[split])
    for k in IDS[split]:
        inventory(root/k, [filename])
    return {k: root/k/filename for k in IDS[split]}


def read_bytes(path, limit):
    require(path.is_file() and path.stat().st_size <= limit, "missing or oversized "+path.name)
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


def binding_valid(meta, split, key, seen):
    require(meta["split"] == split and meta["key"] == key and
            meta["pids"] == list(PIDS) and meta["step_m"] == GSD and
            len(meta["line0"]) == 2 and all(type(x) is int and 0 <= x <= 51824
                                         for x in meta["line0"]), "case binding mismatch")
    views = tuple(meta["strip_ids"])
    file_id = meta["image_sha256"]
    require(len(views) == 2 and all(re.fullmatch("[0-9a-f]{64}", h)
                                   for h in (*views, file_id)), "invalid image identity")
    if split == "dev":
        require(file_id == IMAGE_SHA and list(views) == DEPS["dev_array_ids"],
                "wrong development case")
    else:
        require(file_id != IMAGE_SHA and not set(views).intersection(DEPS["dev_array_ids"]),
                "development leakage")
    require(file_id not in seen and views not in seen, "repeated scene")
    seen.update((file_id, views))
    return Layout(meta["lon_E"], meta["lat_N"])


def before_orientation(maps):
    return np.logical_and.reduce([np.isfinite(maps["stereo"])] +
                                 [maps[k+"_usable"] for k in UPDATES])


def check_maps(arrays, result):
    ok = result["status"] == "ok"
    require(set(arrays) == (MAPS if ok else set()), "prediction inventory")
    require(set(result["modes"]) == {"intensity", "balanced"} and
            result["sparse"]["status"] and (not ok or result["chosen"] is not None),
            "missing solver diagnostics")
    q = result["chosen"]
    if q is not None:
        require(q == result["modes"]["balanced"]["refined"][0] and
                np.isfinite([q["height_m"], q["bias_px"], q["score"]]).all(),
                "inconsistent selected peak")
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
    common = before_orientation(arrays)
    for k in METHODS[1:]:
        common &= arrays[k+"_inside"]
        counts[k+"_inside"] = int(arrays[k+"_inside"].sum())
    fixed = stereo & valid
    require(np.array_equal(arrays["fixed"], fixed) and np.array_equal(arrays["common"], common),
            "mask reconstruction failed")
    counts.update(fixed=int(fixed.sum()), common=int(common.sum()))
    require(result["counts"] == counts, "mask counts changed")
    require(all(np.isfinite(arrays[k][fixed | common]).all() for k in METHODS),
            "nonfinite height on a scored domain")


def nominal(layout, maps):
    if not maps:
        return {}
    return {k: layout.apply(maps[k], maps["common"]) for k in METHODS}


def store_case(root, meta, result, maps, layout):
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
    separate(root, commitment)
    require(commitment.suffix.lower() in {".sha256", ".txt"}, "expected digest file")
    raw = read_bytes(commitment, 66)
    require(re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", raw), "expected one independent SHA256")
    pin = raw[:64].decode("ascii")
    keys = IDS[split]
    inventory(root, ("prediction.json", *keys))
    h = checked_json(root/"prediction.json", pin)
    cases = h["cases"]
    require([c["key"] for c in cases] == list(keys) and h == header(split, sources(), cases),
            "wrong role, order, cardinality, methods or sources")
    verified = []
    seen = set()
    for case in cases:
        path = root/case["key"]
        inventory(path, ("receipt.json", "maps.npz"))
        r = checked_json(path/"receipt.json", case["receipt_sha256"])
        require(case["signature"] == r["signature"] == sha(encode(r["binding"])),
                "broken image binding")
        layout = binding_valid(r["binding"], split, case["key"], seen)
        blob = read_bytes(path/"maps.npz", 16_000_000)
        require(sha(blob) == r["maps_sha256"], "map bytes changed")
        names = MAPS if r["result"]["status"] == "ok" else set()
        arrays = unpack(blob, names, 16_000_000)
        require(array_ids(arrays) == r["arrays"], "map identities changed")
        check_maps(arrays, r["result"])
        require(encode(nominal(layout, arrays)) == encode(r["nominal"]), "nominal replay changed")
        verified.append((r, arrays, layout))
    return pin, verified
