"""Public E022 receipt contract. Reading a sealed directory needs only the standard library."""
from pathlib import Path
import hashlib
import json
import math
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCHEMA = "E022.image-only.1"
ARTIFICIAL = "E022.paired.synthetic.1"
METHODS = ("plane", "stereo", "prior", "gs", "inverse", "joint",
           "traditional", "p_direct", "p_gs", "p_inverse")
MASKS = ("common", "fixed", "common6")
SIZES = {"common": 10, "fixed": 10, "common6": 6}
PIDS = ("M1098408548RC", "M1098422839RC")
COUNT = 364
TRACKS = 13
BEAMS, FRAMES, SAME, CROSS = 3374, 883, 5648, 8179
KEYS = tuple(f"{i:03d}" for i in range(1, COUNT+1))
MAP_FILES = {"receipt.json", "maps.npz", "pressure.npz"}
PROTOCOL = "06_实验与结果/protocols/E022.json"
PROTOCOL_CANONICAL = "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f"
GATE_DIGESTS = {"summary_sha256", "prediction_sha256"}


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
    if path.is_file():
        require(path.stat().st_nlink == 1, "linked file")
    return path.resolve()


def file_digest(path):
    with clean(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(path, names):
    require(path.is_dir() and {p.name for p in path.iterdir()} == set(names),
            "inventory mismatch "+str(path))
    for name in names:
        require(clean(path/name).is_file(), "expected a regular file")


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


def authorize(data, protocol_sha256, summary_sha256):
    """An explicit, owner-issued grant for this exact protocol and synthetic report."""
    expect = dict(id="E022", scope="image_run", approved=True,
                  protocol_sha256=pin(protocol_sha256), summary_sha256=pin(summary_sha256))
    require(encode(data) == encode(expect), "missing or mismatched E022 authorization")


def verify_job(job):
    """Structural check. The verifier also checks the external lock and recomputes admission."""
    require(set(job) == {"schema", "gate", "eligibility", "authorization", "freeze_sha256", "prediction",
                         "assets", "environment"} and job["schema"] == SCHEMA
            and set(job["gate"]) == GATE_DIGESTS, "wrong E022 job")
    require(set(job["eligibility"]) == {"common6", "common"}
            and job["eligibility"]["common6"] is True and type(job["eligibility"]["common"]) is bool,
            "invalid E022 domain eligibility")
    for h in (job["freeze_sha256"], *job["gate"].values()):
        pin(h)
    paths = job["prediction"]
    require(PROTOCOL in paths and "05_算法代码/aperture_pair/solver.py" in paths
            and "05_算法代码/aperture_image/contract.py" in paths
            and all(name.startswith(("04_月球数据/", "05_算法代码/")) or name == PROTOCOL
                    for name in paths), "wrong E022 prediction sources")
    require(paths[PROTOCOL] == PROTOCOL_CANONICAL, "unregistered protocol")
    authorize(job["authorization"], paths[PROTOCOL], job["gate"]["summary_sha256"])


def binding(station, job, role="evaluation"):
    return dict(schema=SCHEMA, role=role, job_sha256=pin(job), position=station,
                methods=list(METHODS), masks=list(MASKS), pids=list(PIDS),
                frame="MOON_ME_DE421", reference_radius_m=1737400, height_unit="m",
                shape=[129, 129], axes=["south", "east"], step_m=1.5,
                kernel="P1-uniform-disc", diameter_m=5., pressure_radii_m=[3, 6],
                pressure_axis_m=[.75*i for i in range(-8, 9)])


def vector(values, n, full):
    require(type(full) is bool and len(values) == n, "invalid support or length")
    if full:
        require(all(type(x) in (int, float) and math.isfinite(x) for x in values),
                "missing or nonfinite value")
    else:
        require(all(x is None for x in values), "substitution on missing support")


def verify_receipt(r, b):
    require(b.get("schema") == SCHEMA and encode(b) == encode(binding(
        b["position"], b["job_sha256"], b["role"])), "wrong E022 binding")
    require(encode(r["binding"]) == encode(b) and r["signature"] == sha(encode(b)),
            "wrong station binding")
    require(list(METHODS) == b["methods"] and list(MASKS) == b["masks"], "methods changed")
    pos = b["position"]
    keys = pos["point_keys"]
    require([spot["key"] for spot in r["spots"]] == keys and len(set(keys)) == len(keys),
            "missing, duplicated or reordered beams")
    ok = r["result"]["status"] == "ok"
    if ok:
        pin(r["projected_images_sha256"])
    else:
        require(r["projected_images_sha256"] is None, "nonempty rejected image")
    require(set(r["files"]) == {"maps.npz", "pressure.npz"}, "wrong private file list")
    for record in r["files"].values():
        pin(record["sha256"])
        for digest in record["arrays"].values():
            pin(digest)
    centers = r["center"]
    counts = [centers[d]["n"] for d in ("common", "common6", "fixed")]
    require(0 <= counts[0] <= counts[1] <= counts[2] <= 129**2 and (ok or not counts[2]),
            "inconsistent domain counts")
    for d, n in SIZES.items():
        center = centers[d]
        require(center["fraction"] == center["n"]/129**2, "domain fraction")
        for field in ("point_m", "disc_m"):
            full = center[field][0] is not None
            require(not full or center["n"] > 0, "empty center domain")
            vector(center[field], n, full)
    for spot in r["spots"]:
        require(spot["key"] == f'{pos["orbit"]}/{spot["record"]}/{spot["spot"]}',
                "wrong frame identity")
        for field in ("point", "disc"):
            support = [spot[d][field+"_full"] for d in ("common", "common6", "fixed")]
            require(support[0] <= support[1] <= support[2] and (ok or not support[2]),
                    "non-nested beam support")
            for d, n in SIZES.items():
                x = spot[d]
                vector(x[field+"_m"], n, x[field+"_full"])
                require(x["disc_full"] <= x["point_full"] and
                        (x["reason"] == "") == x["disc_full"] and
                        (centers[d]["n"] or not x["point_full"]), "invalid beam support")
        for radius, start, stop in (("3", 4, 13), ("6", 0, 17)):
            p = spot["pressure"][radius]
            nodes = (stop-start)**2
            require(p["slice"] == [start, stop] and 0 <= p["nodes_full"] <= nodes and
                    p["box_full"] <= p["circle_full"] <= spot["common"]["disc_full"] and
                    (not p["box_full"] or p["nodes_full"] == nodes), "wrong pressure support")
            for bound in ("interpolation_m", "numerical_m"):
                if p["box_full"]:
                    vector(p[bound], len(METHODS), True)
                    require(min(p[bound]) >= 0., "negative pressure bound")
                else:
                    require(p[bound] is None, "unexpected pressure bound")
    pairs = set()
    for e in r["same_edges"]:
        a, z = e["key_a"], e["key_b"]
        require(a in keys and z in keys and a < z and a.rsplit("/", 1)[0] == z.rsplit("/", 1)[0]
                and (a, z) not in pairs and 0 <= e["bin15"] < 12 and e["inv_weight"] > 0,
                "invalid same-frame edge")
        pairs.add((a, z))
    require(len(pairs) == pos["same_edges"], "edge count")


def read_seal(directory, prediction_sha256):
    """Verify all public records before returning a list. No raw input or NPZ reads."""
    base = clean(directory)
    inventory(base, ["prediction.json", *(key+".json" for key in KEYS)])
    manifest = checked(base/"prediction.json", prediction_sha256)
    require(manifest["schema"] == SCHEMA and [x["key"] for x in manifest["records"]] == list(KEYS),
            "incomplete prediction ledger")
    job = manifest["job_sha256"]
    require(sha(encode(manifest["job"])) == pin(job), "wrong frozen job")
    verify_job(manifest["job"])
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
    positions = [r["binding"]["position"] for r in rows]
    require(len(sites) == COUNT and len({p["orbit"] for p in positions}) == TRACKS and
            len(spots) == sum(len(p["point_keys"]) for p in positions) == BEAMS and
            sum(p["frames"] for p in positions) == FRAMES and
            sum(p["same_edges"] for p in positions) == SAME, "wrong public inventory")
    return manifest, rows
