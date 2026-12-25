"""Public E008 receipt contract. Reading a sealed directory needs only the standard library."""
from pathlib import Path
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = "E008.image-only.1"
ARTIFICIAL = "E008.double-right.synthetic.1"
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint")
MASKS = ("common", "fixed")
PIDS = ("M1113965174RC", "M1113986482RC")
COUNT = 219
KEYS = tuple(f"{i:03d}" for i in range(1, COUNT+1))
MAP_FILES = {"receipt.json", "maps.npz", "pressure.npz"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(obj):
    def scalar(a):
        if type(a).__module__ == "numpy" and a.ndim == 0:
            return a.item()
        raise TypeError(type(a).__name__)
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2,
                       default=scalar)+"\n").encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA256")
    return value


def clean(path):
    path = Path(path).absolute()
    require(".." not in path.parts, "path traversal")
    for name in (*reversed(path.parents), path):
        require(not name.is_symlink() and not name.is_junction(), "linked path")
    return path.resolve()


def file_digest(path):
    with clean(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(path, names):
    require(path.is_dir() and {p.name for p in path.iterdir()} == set(names),
            "inventory mismatch "+str(path))
    for name in names:
        clean(path/name)


def checked(path, expected, limit=2_000_000, canonical=True):
    path = clean(path)
    require(path.stat().st_size < limit, "oversized record")
    raw = path.read_bytes()
    require(sha(raw) == pin(expected), "changed "+path.name)
    data = json.loads(raw)
    require(not canonical or encode(data) == raw, "noncanonical JSON")
    return data


def write(path, raw):
    with path.open("xb") as f:
        f.write(raw)
    return sha(raw)


def binding(station, job, role="evaluation"):
    return dict(schema=SCHEMA, role=role, job_sha256=pin(job), position=station,
                methods=list(METHODS), masks=list(MASKS), pids=list(PIDS),
                frame="MOON_ME_DE421", reference_radius_m=1737400, height_unit="m",
                shape=[129, 129], axes=["south", "east"], step_m=1.5,
                kernel="P1-uniform-disc", diameter_m=5., pressure_radii_m=[3, 6],
                pressure_axis_m=[.75*i for i in range(-8, 9)])


def verify_receipt(r, b):
    require(r["binding"] == b and r["signature"] == sha(encode(b)), "wrong station binding")
    require(list(METHODS) == b["methods"] and list(MASKS) == b["masks"], "methods changed")
    require([spot["key"] for spot in r["spots"]] == b["position"]["point_keys"],
            "missing or reordered beams")
    for name in ("maps.npz", "pressure.npz"):
        pin(r["files"][name]["sha256"])


def read_seal(directory, prediction_sha256):
    """Verify all public records before returning a list. No raw input or NPZ reads."""
    base = clean(directory)
    inventory(base, ["prediction.json", *(key+".json" for key in KEYS)])
    manifest = checked(base/"prediction.json", prediction_sha256)
    require(manifest["schema"] == SCHEMA and [x["key"] for x in manifest["records"]] == list(KEYS),
            "incomplete prediction ledger")
    job = manifest["job_sha256"]
    require(sha(encode(manifest["job"])) == pin(job), "wrong frozen job")
    rows, sites, spots = [], set(), set()
    for entry in manifest["records"]:
        r = checked(base/(entry["key"]+".json"), entry["receipt_sha256"])
        station = r["binding"]["position"]
        verify_receipt(r, binding(station, job))
        require(station["key"] == entry["key"] and station["site"] == entry["site"] and
                r["result"]["status"] == entry["status"], "ledger mismatch")
        sites.add(station["site"])
        spots.update(station["point_keys"])
        rows.append(r)
    require(len(sites) == COUNT and len(spots) == 1266, "wrong station or beam inventory")
    return manifest, rows
