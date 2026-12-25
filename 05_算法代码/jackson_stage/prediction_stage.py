"""Offline, copy-only E014 stage. Inventory never resolves local asset locations."""
from argparse import ArgumentParser
import csv
import hashlib
import importlib.metadata as metadata
import io
import json
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE_CODE = HERE.parent/"jackson_image"
if str(IMAGE_CODE) not in sys.path:
    sys.path.insert(0, str(IMAGE_CODE))

DATA = "04_月球数据/"
CODE = "05_算法代码/jackson_stage/"
JOB = "local/external/E014/image_run"
LOCK = "06_实验与结果/protocols/E014_sources.json"
PROTOCOL = "06_实验与结果/protocols/E014.json"
SUMMARY = "06_实验与结果/replication/E014_phantoms/report/summary.json"
SCHEMA = "E014.image-only.1"
ARTIFICIAL = "E014.JACKSONPK01.double-right.synthetic.1"
PIDS = ("M1112885551RC", "M1112899753RC")
GATE_FIELDS = {"summary", "summary_sha256", "prediction_sha256"}
GATE_DIGESTS = GATE_FIELDS-{"summary"}
NAMES = ("INTERFACE.md", "history.py", "prediction_stage.py", "sensor.py", "whitelist.json")
KEYS = {f"{i:03d}" for i in range(1, 437)}
PACKAGE = "local/pkg/Lib/site-packages/spiceypy/"
GROUPS = ("local/next_images/", "local/next_orbit/", PACKAGE)
PINS_SHA = "e3efe959ae53f45a5d2614fe750b66dc0050939995aa866896b630c846b422ac"


def require(value, reason):
    if not value:
        raise ValueError(reason)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(s):
    require(type(s) is str and re.fullmatch("[a-f0-9]{64}", s), "invalid SHA-256")
    return s


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()


def unique(pairs):
    out = dict(pairs)
    require(len(pairs) == len(out), "duplicate JSON key")
    return out


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: require(False, "nonfinite"))


def clean(path):
    """Reject links at every level, including Windows reparse points and aliases."""
    p = Path(path)
    require(p.is_absolute() and ".." not in p.parts and not p.anchor.startswith("\\\\")
            and not any(":" in part or part.endswith((" ", ".")) for part in p.parts[1:]), "unsafe local path")
    for entry in (*reversed(p.parents), p):
        try:
            st = entry.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(st.st_mode) and not getattr(st, "st_file_attributes", 0) & 0x400,
                "linked path")
        require(stat.S_ISDIR(st.st_mode) or (stat.S_ISREG(st.st_mode) and st.st_nlink == 1),
                "not a regular private copy")
    return p


def relative(name):
    p = PurePosixPath(name)
    require(p.parts and not p.is_absolute() and p.as_posix() == name and ".." not in p.parts
            and ":" not in name and "\\" not in name and all(not s.endswith((".", " ")) for s in p.parts),
            "invalid relative filename")
    return name


def digest(path):
    with clean(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected, limit=2_000_000, canonical=False):
    pin(expected)
    with clean(path).open("rb") as f:
        raw = f.read(limit+1)
    require(len(raw) <= limit and sha(raw) == expected, "wrong file or digest "+path.name)
    obj = parse(raw)
    require(not canonical or encode(obj) == raw, "noncanonical JSON")
    return obj


PINS = checked(HERE/"whitelist.json", PINS_SHA, canonical=True)
_ADMITTED = None


def snapshot_module():
    if __package__:
        from . import history
    else:
        import history
    require(Path(history.__file__).resolve() == HERE/"history.py", "unexpected snapshot module")
    return history


def prepare_sensor():
    """Called only on the isolated sensor import, before SpiceyPy or the camera runtime."""
    require(_ADMITTED == ROOT == Path.cwd() and ROOT.parts[-4:] == tuple(JOB.split("/")),
            "check the signed job before importing the sensor")
    for name, expected in PINS["inputs"].items():
        if name.startswith(PACKAGE):
            require(digest(ROOT/name) == expected, "runtime changed before import")
    snapshot_module().install(ROOT, PINS)


def inventory():
    names = [*PINS["fixed"], *PINS["at_freeze"], PROTOCOL, *(CODE+n for n in NAMES)]
    require(len(names) == len({relative(x).casefold() for x in names})
            and all(x.startswith((DATA, "05_算法代码/")) or x == PROTOCOL for x in names),
            "duplicate or nonpublic entry")
    return sorted(names)


def source_list(root):
    src = {p: digest(root/p) for p in inventory()}
    require(all(src[name] == expected for name, expected in PINS["fixed"].items()), "changed fixed source")
    require(src[CODE+"whitelist.json"] == PINS_SHA, "whitelist changed")
    for manifest in ("sources.json", "camera_sources.json"):
        pair = parse(clean(root/"05_算法代码/jackson_pair"/manifest).read_bytes())
        require(pair["sha256_lf"] and all(src.get(name) == pin(h) for name, h in pair["sha256_lf"].items()),
                "missing or changed solver dependency "+manifest)
    return src


def inputs(root):
    """Rebuild exact primary paths from public manifests. Never stat or hash a local input."""
    def read(rel):
        raw = clean(root/rel).read_bytes()
        require(sha(raw) == PINS["fixed"][rel], "changed public input manifest")
        return raw

    expected = PINS["inputs"]
    roster = {name: pin(h) for name, h in expected.items() if name.startswith(PACKAGE)}
    require(len(roster) == 10, "unexpected runtime")
    table = read(DATA+"next_orbit/inputs.csv").decode("utf-8-sig")
    for row in csv.DictReader(io.StringIO(table)):
        if row["solution"] not in ("both", "grail", "v02"):
            continue
        name = relative(row["file"])
        path = "local/next_orbit/"+name
        require("/" not in name and path not in roster and int(row["bytes"]) > 0, "invalid orbit input")
        roster[path] = pin(row["sha256"])
    rows = parse(read(DATA+"next_images/products.json"))
    require(tuple(row["id"] for row in rows) == PIDS and len(roster) == 26, "wrong primary roster")
    for row, orbit in zip(rows, (16254, 16256), strict=True):
        pid = row["id"]
        require(row["orbit"] == orbit and row["frame"] == "RIGHT" and row["version"] == "v1.9"
                and row["bytes"] == 528929736 and row["samples"] == row["header_bytes"] == 5064
                and row["lines"] == 52224 and roster["local/next_orbit/"+pid+".xml"] == row["label_sha256"]
                and roster["local/next_orbit/"+pid+".lbl"] == row["header_sha256"], "CDR identity")
        roster["local/next_images/"+pid+".IMG"] = pin(row["image_sha256"])
    require(roster == expected and len(roster) == len({relative(p).casefold() for p in roster}) == 28,
            "input whitelist mismatch")
    return dict(sorted(roster.items()))


def environment():
    versions = {}
    for name in ("numpy", "scipy", "torch", "opencv-python", "opencv-python-headless",
                 "opencv-contrib-python", "threadpoolctl"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return dict(system=platform.system(), machine=platform.machine(), python=platform.python_version(),
                packages=versions, spiceypy="8.4.0", device="cpu", threads_per_process=1)


def summary_location(name):
    """The owner binds exactly one dedicated summary in the external freeze."""
    parts = PurePosixPath(relative(name)).parts
    require(parts[-1] == "summary.json" and
            ((len(parts) >= 4 and parts[:2] == ("06_实验与结果", "replication"))
             or (len(parts) >= 3 and parts[0] == "local" and parts[1].casefold() != "worktrees"))
            and any(part.lower().startswith("e014") for part in parts[1:-1]), "wrong E014 gate location")
    return name


def passage(gate, report):
    require(set(gate) == GATE_FIELDS, "wrong E014 gate fields")
    summary_location(gate["summary"])
    for k in GATE_DIGESTS:
        pin(gate[k])
    require(report["schema"] == ARTIFICIAL and report["split"] == "test" and report["primary"] == "common6"
            and type(report["n"]) is int and report["n"] == 5
            and type(report["qualified"]) is int and 4 <= report["qualified"] <= 5
            and type(report["dangerous"]) is int and report["dangerous"] == 0
            and report["proceed"] is True and report["prediction_sha256"] == gate["prediction_sha256"],
            "E014 synthetic admission denied")
    # Extension results are checked for internal consistency only, never used as a second threshold.
    ten = report["qualified10"]
    require(type(ten) is int and 0 <= ten <= report["qualified"]
            and type(report["extension_losses"]) is int
            and report["extension_losses"] == report["qualified"]-ten
            and report["extension_pass"] is (ten >= 4), "inconsistent extension fields")
    require(set(report["artifacts"]) == {"cases", "methods", "edges", "sectors", "bearings"},
            "incomplete E014 artifact commitments")
    for h in report["artifacts"].values():
        pin(h)


def admission(root, freeze_digest):
    """One external SHA-256 for the controller-issued lock, public inputs, and one synthetic summary."""
    lock = checked(root/LOCK, freeze_digest, 8_000_000)
    require(lock["id"] == "E014" and set(lock) in (
        {"id", "prediction", "gate", "assets_sha256"}, {"id", "prediction", "gate", "assets_sha256", "scoring"}),
        "wrong lock schema")
    src = source_list(root)
    require(lock["prediction"] == src and pin(lock["assets_sha256"]) == sha(encode(inputs(root))),
            "incomplete or changed freeze")
    gate = lock["gate"]
    require(set(gate) == GATE_FIELDS, "unauthorized gate fields")
    report = checked(root/summary_location(gate["summary"]), gate["summary_sha256"], 100_000)
    passage(gate, report)
    return src, {k: gate[k] for k in GATE_DIGESTS}


def copy_one(source, target, expected):
    pin(expected)
    clean(target).parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with clean(source).open("rb") as src, clean(target).open("xb") as dst:
        while data := src.read(4*1024*1024):
            h.update(data)
            require(dst.write(data) == len(data), "short write")
    require(h.hexdigest() == expected == digest(target), "copy mismatch "+target.name)


def output_scan(folder):
    """Allow concurrent atomic .part publication but no linked files or unregistered names."""
    allowed = {"maps.npz", "pressure.npz", "receipt.json"}
    sealed = {k+".json" for k in KEYS} | {"prediction.json"}
    for d in folder.iterdir():
        require(d.name in KEYS | {"sealed"} and clean(d).is_dir(), "unexpected output directory")
        for p in d.iterdir():
            require(p.name.removesuffix(".part") in (sealed if d.name == "sealed" else allowed),
                    "unexpected output file")
            try:
                require(stat.S_ISREG(clean(p).lstat().st_mode), "unexpected output object")
            except FileNotFoundError:
                if not p.name.endswith(".part"):
                    raise


def scan(root, allowed, *, complete):
    """No directory expansion outside the newly created job."""
    possible = {a.as_posix() for name in allowed for a in PurePosixPath(name).parents}
    seen = set()

    def walk(folder):
        for p in folder.iterdir():
            name = p.relative_to(root).as_posix()
            if clean(p).is_dir():
                if name == "out":
                    output_scan(p)
                else:
                    require(name in possible, "unknown directory "+name)
                    walk(p)
            else:
                require(name in allowed, "unexpected file "+name)
                seen.add(name)
    walk(clean(root))
    required = allowed if complete else {x for x in allowed if not x.startswith("local/")}
    require(required <= seen, "incomplete job")


def stage(freeze_digest, *, images, orbit, spice=None):
    """Only the controller supplies verified absolute source directories; none enter the receipt."""
    root = ROOT
    require(Path.cwd() == clean(root) and root.parts[-4:] != tuple(JOB.split("/")), "wrong launch directory")
    src, gate = admission(root, freeze_digest)
    assets = inputs(root)
    snapshot_module().verify_checkout(root, PINS)
    # No asset resolution, probing or copying occurs until admission has fully passed.
    roots = dict(zip(GROUPS, (images, orbit, root/PACKAGE if spice is None else spice), strict=True))
    paths = {}
    for name in assets:
        prefix, = [k for k in roots if name.startswith(k)]
        selected = clean(roots[prefix])
        paths[name] = clean(selected/relative(name[len(prefix):]))
        require(paths[name].is_file(), "missing input "+name)
    job = clean(root/JOB)
    job.mkdir(exist_ok=False, parents=True)
    for name, expected in src.items():
        copy_one(root/name, job/name, expected)
    for name, expected in assets.items():
        copy_one(paths[name], job/name, expected)
    record = dict(schema=SCHEMA, freeze_sha256=freeze_digest, gate=gate, prediction=src,
                  assets=assets, environment=environment())
    require(not (job/"out").exists() and src == source_list(job) and assets == inputs(job),
            "changed staged manifest")
    scan(job, set(src) | set(assets), complete=True)
    payload = encode(record)
    with clean(job/"job.json").open("xb") as f:
        require(f.write(payload) == len(payload), "job write")
    require(digest(job/"job.json") == sha(payload), "job digest")
    return sha(payload)


def check_stage(job_sha256, *, for_prediction=False):
    global _ADMITTED
    _ADMITTED = None
    root = ROOT
    require(Path.cwd() == clean(root) and root.parts[-4:] == tuple(JOB.split("/"))
            and type(for_prediction) is bool, "wrong job directory or check mode")
    job = checked(root/"job.json", job_sha256, canonical=True)
    require(set(job) == {"schema", "gate", "freeze_sha256", "prediction", "assets", "environment"}
            and job["schema"] == SCHEMA and set(job["gate"]) == GATE_DIGESTS
            and job["prediction"] == source_list(root) and job["assets"] == inputs(root), "job bindings")
    for h in (job["freeze_sha256"], *job["gate"].values()):
        pin(h)
    scan(root, {"job.json", *job["prediction"], *job["assets"]}, complete=for_prediction)
    if for_prediction:
        require(job["environment"] == environment(), "runtime environment changed")
        for name, expected in job["assets"].items():
            require(digest(root/name) == expected, "asset mismatch "+name)
    _ADMITTED = root
    return job


def preview(root):
    """List public gaps while integration is pending. Never issue a lock or probe a supplied path."""
    missing = []
    files = {}
    for name in inventory():
        if not clean(root/name).is_file():
            missing.append(name)
        else:
            files[name] = digest(root/name)
            if name in PINS["fixed"]:
                require(files[name] == PINS["fixed"][name], "changed source "+name)
    if not missing:
        require(inputs(root) == PINS["inputs"] and files == source_list(root), "preview mismatch")
    return dict(prediction=files if not missing else None, missing=missing, present_sha256=files,
                assets_sha256=sha(encode(PINS["inputs"])), assets=PINS["inputs"])


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "urllib.Request", "socket.sendto"}:
        raise RuntimeError("offline packaging only")


if __name__ == "__main__":
    sys.addaudithook(offline)
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("inventory")
    prep = commands.add_parser("stage", allow_abbrev=False)
    prep.add_argument("freeze_sha256")
    prep.add_argument("--images", type=Path, required=True)
    prep.add_argument("--orbit", type=Path, required=True)
    prep.add_argument("--spice", type=Path)
    args = parser.parse_args()
    if args.action == "inventory":
        print(json.dumps(preview(ROOT), ensure_ascii=True, sort_keys=True))
    else:
        print(stage(args.freeze_sha256, images=args.images, orbit=args.orbit, spice=args.spice))
